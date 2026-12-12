"""Build paper-disjoint multilingual funding-extraction training, validation, and benchmark splits.

Supports two reproducible modes with zero cross-split identity or normalized-text overlap:
1. Hub-only mode (default when `--topup-dir` is omitted): builds the 19-language splits and
   5 frozen extraction suites (`degraded/test`, `with_context/test`, `bare/test`,
   `bare/arxiv_test`, `degraded_openalex/test`) plus the 470-paper `award_ownership`
   benchmark directly from the pinned Hugging Face datasets.
2. Full 24-language top-up mode (`--topup-dir <path>` or `FUNDING_TOPUP_DIR`): locks every
   base split and frozen benchmark byte-for-byte, then layers in the 171 Astra-reviewed
   negatives, the 3,214 newly verified 20-language OpenAlex `frame == "U"` works
   (holding out a stratified ~20% per-language `topup_multilingual` benchmark suite and
   routing ~80% into SFT/GRPO train and validation with 1x balanced script-aware degradation),
   107 newly verified multilingual `reason == "negative"` controls, and calibrated SFT
   synthetic groups (`1,800` train / `160` eval, with `0%` synthetic in GRPO).
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.util
import json
import os
import random
import re
import subprocess
import sys
import unicodedata
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen

from huggingface_hub import hf_hub_download

import make_variants

HERE = Path(__file__).resolve().parent
REPO = "cometadata/funding-entity-extraction-dataset-mix-multi-format-multilingual"
REVISION = "801a3651ff01129f98bde857129795ec263cde9f"
UPSTREAM_REPO = "cometadata/funding-extraction-artifact-data-mix-grpo-mixed-reward"
UPSTREAM_REVISION = "b76b5da96b5d6360480cec12772141eef5c3050e"

DEFAULT_ROOT = HERE / ".cache" / "multilingual" / REVISION
DEFAULT_HUB_CACHE = DEFAULT_ROOT / "hub"
DEFAULT_SPLITS = DEFAULT_ROOT / "splits"

BASE_HUB_TESTS = (
    "degraded/test",
    "with_context/test",
    "bare/test",
    "bare/arxiv_test",
)
FROZEN_TESTS = (
    *BASE_HUB_TESTS,
    "degraded_openalex/test",
)
TOPUP_TESTS = (
    "topup_multilingual/bare_test",
    "topup_multilingual/with_context_test",
    "topup_multilingual/degraded_test",
)
ALL_TESTS = (*FROZEN_TESTS, *TOPUP_TESTS)

HUB_TRAIN_SUITES = (
    "degraded/train",
    "with_context/train",
    "degraded/synthetic",
    "with_context/synthetic",
    "bare/synthetic",
)

BASE_SYNTH_SFT_GROUPS = 1100
BASE_SYNTH_EVAL_GROUPS = 100
TOPUP_SYNTH_SFT_GROUPS = 1800
TOPUP_SYNTH_EVAL_GROUPS = 160
MAX_NEIGHBOR_SIDE_CHARS = 20000
SEED = 42

SOURCE_PRIORITY = {
    "single_pass_bank": 4,
    "single_pass_ownership": 4,
    "assignment_training": 3,
    "assignment_swaps": 3,
    "openalex_non_english": 2,
    "openalex_published_en": 2,
    "verified_negative_en": 2,
    "verified_negative_non_en": 2,
    "legacy_preprint": 1,
    "legacy_synthetic": 0,
}


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def records(path: Path) -> list[dict]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_lines(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8") as stream:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False, separators=(",", ":")), file=stream)
    temp.replace(path)


def test_name(suite: str) -> str:
    return suite.replace("/", "_") + ".jsonl"


def normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def canonicalize_funders(funders: list | None) -> list[dict]:
    """Canonicalize funder and award keys to match SYSTEM_PROMPT (`award_ids`, `funding_scheme`, `award_title`)."""
    out: list[dict] = []
    for funder in funders or []:
        if not isinstance(funder, dict):
            continue
        awards = []
        for award in funder.get("awards") or []:
            if not isinstance(award, dict):
                continue
            awards.append({
                "award_ids": list(award.get("award_ids") or []),
                "funding_scheme": list(award.get("funding_scheme") or []),
                "award_title": list(award.get("award_title") or []),
            })
        out.append({"funder_name": funder.get("funder_name"), "awards": awards})
    return out


def stable_seed(*parts) -> int:
    digest = hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % (2**31 - 1)


def make_degraded_row(row: dict, rep_name: str, suffix: str) -> dict:
    lang = row.get("statement_language")
    lang_hint = lang if lang and lang != "other" else None
    key = row.get("openalex_id") or row.get("doi") or row.get("id") or row["row_key"]
    seed = stable_seed(20261201, suffix, key, row["row_key"])
    degraded_text, aug = make_variants.make_degraded(row["funding_statement"], seed, lang_hint)
    return dict(
        row,
        row_key=f"{rep_name}/{row['row_key']}",
        funding_statement=degraded_text,
        original=row.get("original") or row["funding_statement"],
        representation=rep_name,
        augmentation=aug,
    )


def hub_identities(row: dict):
    for key in ("id", "doi", "openalex_id", "original", "funding_statement"):
        if value := row.get(key):
            norm_val = normalize(str(value))
            if key in ("original", "funding_statement"):
                yield "text", norm_val
            elif key == "doi":
                yield key, norm_val.removeprefix("https://doi.org/")
            else:
                yield key, norm_val


def identities(row: dict):
    for key in ("id", "doi", "source_doi", "openalex_id", "pmcid", "original", "funding_statement"):
        if value := row.get(key):
            norm_val = normalize(str(value))
            if key in ("original", "funding_statement"):
                yield "text", norm_val
            elif key in ("doi", "source_doi"):
                yield "doi", norm_val.removeprefix("https://doi.org/")
            else:
                yield key, norm_val


def extended_identities(row: dict):
    yield from identities(row)
    for extra_key in ("work_id", "candidate_text", "full_text"):
        if val := row.get(extra_key):
            norm_val = normalize(str(val))
            if extra_key == "work_id":
                yield "openalex_id", norm_val.removeprefix("https://openalex.org/")
            else:
                yield "text", norm_val


def trim_neighbor_side(text: str | None, max_chars: int, keep: str) -> tuple[str, bool]:
    """Keep paragraphs nearest the funding statement when an unsplit TEI neighbor exceeds `max_chars`."""
    raw = (text or "").strip()
    if len(raw) <= max_chars:
        return raw, False
    paras = make_variants.paragraphs(raw)
    if keep == "tail":
        chosen = make_variants.take_tail(paras, max_chars)
        joined = "\n\n".join(chosen).strip()
        if not joined or len(joined) > int(max_chars * 1.2):
            cut = raw[-max_chars:]
            match = re.search(r"\s+", cut)
            joined = cut[match.end() :].strip() if match and match.end() < max_chars // 4 else cut.strip()
        return joined, True
    if keep == "head":
        chosen = make_variants.take_head(paras, max_chars)
        joined = "\n\n".join(chosen).strip()
        if not joined or len(joined) > int(max_chars * 1.2):
            cut = raw[:max_chars]
            idx = cut.rfind(" ")
            joined = cut[:idx].strip() if idx > max_chars * 3 // 4 else cut.strip()
        return joined, True
    raise ValueError(f"Unknown keep side: {keep}")


def build_topup_full_text(record: dict, max_side_chars: int = MAX_NEIGHBOR_SIDE_CHARS) -> tuple[str, bool]:
    stmt = record["funding_statement"]
    before, trimmed_b = trim_neighbor_side(record.get("context_before"), max_side_chars, "tail")
    after, trimmed_a = trim_neighbor_side(record.get("context_after"), max_side_chars, "head")
    full_text = "\n\n".join(t for t in (before, stmt, after) if t)
    if stmt not in full_text:
        raise ValueError(f"Statement not preserved inside full_text for {record['id']}")
    return full_text, (trimmed_b or trimmed_a)


def fetch_hub_file(
    filename: str,
    *,
    repo: str = REPO,
    revision: str = REVISION,
    hub_cache_dir: Path = DEFAULT_HUB_CACHE,
) -> Path:
    return Path(
        hf_hub_download(
            repo,
            filename=filename,
            repo_type="dataset",
            revision=revision,
            cache_dir=hub_cache_dir,
        )
    )


def example(raw: dict, suite: str, line: int) -> dict:
    text = raw["full_text"] if suite.startswith("with_context/") else raw["funding_statement"]
    if not isinstance(text, str) or not text.strip() or not isinstance(raw["funders"], list):
        raise ValueError(f"Invalid extraction record at {suite}/{line}")
    return dict(
        row_key=f"{suite}/{line}",
        funding_statement=text,
        funders=raw["funders"],
        original=raw.get("original") or raw["funding_statement"],
        id=raw.get("id"),
        doi=raw.get("doi"),
        openalex_id=raw.get("openalex_id"),
        source=raw["source"],
        statement_language=raw["statement_language"],
        representation=suite,
    )


def load_hub_suite(
    suite: str,
    *,
    repo: str = REPO,
    revision: str = REVISION,
    hub_cache_dir: Path = DEFAULT_HUB_CACHE,
) -> list[dict]:
    collection, split = suite.split("/")
    if collection == "degraded" and split in ("train", "test"):
        path = f"data/multilingual/{split}.jsonl"
    else:
        path = f"data/{suite}.jsonl.gz"
    fetched = fetch_hub_file(path, repo=repo, revision=revision, hub_cache_dir=hub_cache_dir)
    return [example(row, suite, i) for i, row in enumerate(records(fetched), 1)]


def load_assignment_examples(
    *,
    repo: str = REPO,
    revision: str = REVISION,
    hub_cache_dir: Path = DEFAULT_HUB_CACHE,
) -> list[dict]:
    """Recover the two published training-only assignment edit sets via the dataset's verified helpers."""
    upstream = fetch_hub_file(
        "data/full/train.jsonl",
        repo=UPSTREAM_REPO,
        revision=UPSTREAM_REVISION,
        hub_cache_dir=hub_cache_dir,
    )
    sources = records(upstream)
    out: list[dict] = []
    with TemporaryDirectory() as work:
        for kind, helper in (
            ("assignment_training", "resolve_assignment_data"),
            ("assignment_swaps", "reconstruct_assignment_swaps"),
        ):
            recipes = fetch_hub_file(
                f"data/{kind}/train.jsonl", repo=repo, revision=revision, hub_cache_dir=hub_cache_dir
            )
            tool = fetch_hub_file(
                f"tools/{helper}.py", repo=repo, revision=revision, hub_cache_dir=hub_cache_dir
            )
            output = Path(work) / f"{kind}.jsonl"
            args = ["--output", str(output)] if kind == "assignment_training" else [str(output)]
            subprocess.run(
                [sys.executable, str(tool), str(recipes), *args, "--source-file", str(upstream)],
                check=True,
            )
            recipe_rows = records(recipes)
            recovered = records(output)
            if kind == "assignment_training":
                pairs = [(r["source"]["row_index"], recovered[2 * i : 2 * i + 2]) for i, r in enumerate(recipe_rows)]
            else:
                pairs = [
                    (r["source_line"] - 1, [p["original"], p["edited"]])
                    for r, p in zip(recipe_rows, recovered, strict=True)
                ]
            for i, (source_index, variants) in enumerate(pairs):
                src = sources[source_index]
                for j, variant in enumerate(variants):
                    raw = dict(src, **{k: variant[k] for k in ("funders", "funding_statement")})
                    raw.update(source=kind, statement_language="en")
                    out.append(example(raw, f"{kind}/train", i * 2 + j + 1))
    return out


def load_frozen_test_suites(
    *,
    repo: str = REPO,
    revision: str = REVISION,
    hub_cache_dir: Path = DEFAULT_HUB_CACHE,
) -> dict[str, list[dict]]:
    suites = {
        suite: load_hub_suite(suite, repo=repo, revision=revision, hub_cache_dir=hub_cache_dir)
        for suite in BASE_HUB_TESTS
    }
    oa_test = [
        r
        for r in suites["bare/test"]
        if r.get("source") in ("openalex_published_en", "openalex_non_english")
    ]
    suites["degraded_openalex/test"] = [
        make_degraded_row(r, "degraded_openalex/test", "test_degraded") for r in oa_test
    ]
    return suites


def load_ownership_benchmark(
    *,
    ownership_dir: Path | None = None,
    recover_jats: bool = True,
    repo: str = REPO,
    revision: str = REVISION,
    hub_cache_dir: Path = DEFAULT_HUB_CACHE,
) -> list[dict]:
    """Load the 470-paper focal award-ownership benchmark and verify excerpt SHA-256 digests."""
    if ownership_dir is not None:
        rows: list[dict] = []
        for fn in ("test_shared.jsonl", "test_single_owner.jsonl"):
            rows.extend(records(ownership_dir / fn))
    else:
        rows = []
        for fn in ("test_shared.jsonl", "test_single_owner.jsonl"):
            fetched = fetch_hub_file(
                f"data/award_ownership/{fn}",
                repo=repo,
                revision=revision,
                hub_cache_dir=hub_cache_dir,
            )
            rows.extend(records(fetched))

    missing = [r for r in rows if not r.get("funding_statement")]
    if missing and recover_jats:
        tool_path = fetch_hub_file(
            "tools/recover_ownership.py", repo=repo, revision=revision, hub_cache_dir=hub_cache_dir
        )
        spec = importlib.util.spec_from_file_location("recover_ownership", tool_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        jats_cache = hub_cache_dir / "ownership_jats"
        jats_cache.mkdir(parents=True, exist_ok=True)
        for row in missing:
            cache_file = jats_cache / f"{row['id']}.txt"
            if cache_file.is_file():
                excerpt = cache_file.read_text(encoding="utf-8")
            else:
                jats_url = row.get("source_jats_url")
                if not jats_url:
                    raise ValueError(
                        f"Ownership case {row['id']} has null funding_statement and no source_jats_url; "
                        "pass --ownership-dir with pre-recovered files."
                    )
                req = Request(jats_url, headers={"User-Agent": "funding-metadata-enrichment/1.0"})
                with urlopen(req, timeout=60) as resp:
                    article_xml = resp.read().decode("utf-8", errors="replace")
                excerpt = mod.recover_ownership_statement(row, article_xml)
                cache_file.write_text(excerpt, encoding="utf-8")
            row["funding_statement"] = excerpt

    for row in rows:
        stmt = row.get("funding_statement")
        if stmt is None and not recover_jats:
            continue
        if not isinstance(stmt, str) or not stmt:
            raise ValueError(f"Missing ownership funding_statement for {row.get('id')}")
        got_sha = hashlib.sha256(stmt.encode("utf-8")).hexdigest()
        if got_sha != row["funding_statement_sha256"]:
            raise ValueError(f"Ownership excerpt SHA-256 mismatch for {row['id']}")
    return rows


def _initial_hub_training_rows(
    hub_train_raw: list[dict],
    hub_test_rows: list[dict],
) -> list[dict]:
    """Run the initial Hub deduplication and ordering pass so row order is deterministic."""
    rows = hub_train_raw + hub_test_rows
    parents = list(range(len(rows)))

    def root(i: int) -> int:
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    first: dict[tuple[str, str], int] = {}
    for i, row in enumerate(rows):
        for key in hub_identities(row):
            parents[root(i)] = root(first.setdefault(key, i))

    heldout = {root(i) for i in range(len(hub_train_raw), len(rows))}
    groups: dict[int, list[dict]] = defaultdict(list)
    for i, row in enumerate(hub_train_raw):
        g = root(i)
        if g not in heldout:
            groups[g].append(row)

    strata: dict[tuple[str, bool], list[int]] = defaultdict(list)
    for g, members in groups.items():
        strata[members[0]["statement_language"], members[0]["source"] == "legacy_synthetic"].append(g)

    parts: dict[str, list[dict]] = {st: [] for st in ("sft", "sft_eval", "rl", "rl_eval")}
    for stratum, indices in sorted(strata.items()):
        rng = random.Random(f"{SEED}:{stratum}")
        rng.shuffle(indices)
        n = len(indices)
        counts = (n - int(0.07 * n) - int(0.2 * n) - int(0.1 * n), int(0.07 * n), int(0.2 * n), int(0.1 * n))
        offset = 0
        for (_, output), count in zip(parts.items(), counts, strict=True):
            for g in indices[offset : offset + count]:
                seen: set[tuple[str, str]] = set()
                for row in groups[g]:
                    key = (row["funding_statement"], json.dumps(row["funders"], sort_keys=True))
                    if key not in seen:
                        seen.add(key)
                        output.append(dict(row))
            offset += count

    ordered: list[dict] = []
    for stage in ("sft", "sft_eval", "rl", "rl_eval"):
        stage_rows = parts[stage]
        if stage == "sft_eval":
            iterable = stage_rows
        else:
            iterable = [r for r in stage_rows if r["source"] != "legacy_synthetic"] + [
                r for r in stage_rows if r["source"] == "legacy_synthetic"
            ]
        for r in iterable:
            clean = dict(r)
            clean.pop("group", None)
            clean["funders"] = canonicalize_funders(clean["funders"])
            ordered.append(clean)
    return ordered


def augment_openalex_balanced(base_rows: list[dict]) -> list[dict]:
    """Add 1 deterministic degraded variant per OpenAlex work (50% bare, 50% with-context)."""
    by_work: dict[str, dict[str, dict]] = defaultdict(dict)
    for row in base_rows:
        if row.get("source") not in ("openalex_published_en", "openalex_non_english"):
            continue
        rep = row.get("representation", "")
        if rep not in ("degraded/train", "with_context/train"):
            continue
        work_key = row.get("openalex_id") or row.get("doi") or row.get("id") or row["row_key"]
        by_work[work_key][rep] = row

    extra: list[dict] = []
    for work_key in sorted(by_work):
        reps = by_work[work_key]
        want_ctx = (stable_seed("v3_oa_rep", work_key) % 2) == 1
        if want_ctx and "with_context/train" in reps:
            extra.append(
                make_degraded_row(reps["with_context/train"], "degraded_openalex/with_context", "oa_ctx_deg")
            )
        elif "degraded/train" in reps:
            extra.append(make_degraded_row(reps["degraded/train"], "degraded_openalex/bare", "oa_bare_deg"))
        elif "with_context/train" in reps:
            extra.append(
                make_degraded_row(reps["with_context/train"], "degraded_openalex/with_context", "oa_ctx_deg")
            )
    return extra


def load_base_verified_negatives(topup_dir: Path | None) -> list[dict]:
    """Load the 171 Astra-reviewed OpenAlex negative controls (clean + degraded) when available."""
    if topup_dir is None:
        return []
    astra_dir = topup_dir / "verification/review_status/astra/reviewed"
    en_file = astra_dir / "rejected_openalex_published_en.jsonl"
    ne_file = astra_dir / "rejected_openalex_non_english.jsonl"
    if not (en_file.is_file() and ne_file.is_file()):
        return []

    raw_negatives: list[dict] = []
    for src_label, default_lang, path in (
        ("verified_negative_en", "en", en_file),
        ("verified_negative_non_en", "other", ne_file),
    ):
        for rec in records(path):
            if rec.get("reason") in ("not_funding", "negative") and rec.get("continues_in") is None:
                txt = (rec.get("candidate_text") or "").strip()
                if txt:
                    raw_negatives.append({
                        "id": rec["work_id"],
                        "openalex_id": rec["work_id"],
                        "doi": rec.get("doi"),
                        "funding_statement": txt,
                        "source": src_label,
                        "statement_language": rec.get("statement_language") or default_lang,
                    })

    out: list[dict] = []
    for idx, rec in enumerate(raw_negatives, 1):
        base = {
            "row_key": f"verified_negative/train/{idx}",
            "funding_statement": rec["funding_statement"],
            "original": rec["funding_statement"],
            "funders": [],
            "id": rec["id"],
            "doi": rec["doi"],
            "openalex_id": rec["openalex_id"],
            "source": rec["source"],
            "statement_language": rec["statement_language"],
            "representation": "verified_negative/clean",
        }
        out.append(base)
        out.append(make_degraded_row(base, "verified_negative/degraded", "neg_deg"))
    return out


def partition_groups(
    training: list[dict],
    heldout_rows: list[dict],
    *,
    synth_sft_groups: int = BASE_SYNTH_SFT_GROUPS,
    synth_eval_groups: int = BASE_SYNTH_EVAL_GROUPS,
) -> tuple[dict[str, list[dict]], dict]:
    """Transitive union-find partition resolving target conflicts and keeping 0% synthetic in RL."""
    rows = training + heldout_rows
    parents = list(range(len(rows)))

    def root(i: int) -> int:
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    first: dict[tuple[str, str], int] = {}
    for i, row in enumerate(rows):
        for key in identities(row):
            parents[root(i)] = root(first.setdefault(key, i))

    heldout = {root(i) for i in range(len(training), len(rows))}
    groups: dict[int, list[dict]] = defaultdict(list)
    removed_heldout = 0
    for i, row in enumerate(training):
        g = root(i)
        if g in heldout:
            removed_heldout += 1
        else:
            groups[g].append(row)

    cleaned_groups: dict[int, list[dict]] = {}
    duplicates = 0
    conflicts_resolved = 0
    for g, members in groups.items():
        by_text: dict[str, list[dict]] = defaultdict(list)
        for row in members:
            by_text[row["funding_statement"]].append(row)
        kept = []
        for _, candidates in by_text.items():
            candidates.sort(key=lambda r: (-SOURCE_PRIORITY.get(r["source"], 0), r["row_key"]))
            best_target = json.dumps(candidates[0]["funders"], sort_keys=True, ensure_ascii=False)
            kept.append(dict(candidates[0], group=g))
            for other in candidates[1:]:
                t = json.dumps(other["funders"], sort_keys=True, ensure_ascii=False)
                if t == best_target:
                    duplicates += 1
                else:
                    conflicts_resolved += 1
        if kept:
            cleaned_groups[g] = kept

    real_strata: dict[tuple[str, str], list[int]] = defaultdict(list)
    synth_groups: list[int] = []
    for g, members in cleaned_groups.items():
        sources = {m["source"] for m in members}
        if sources == {"legacy_synthetic"}:
            synth_groups.append(g)
        else:
            rep_member = max(members, key=lambda r: SOURCE_PRIORITY.get(r["source"], 0))
            is_neg = all(not m["funders"] for m in members)
            stratum = (rep_member["statement_language"], "negative" if is_neg else rep_member["source"])
            real_strata[stratum].append(g)

    parts: dict[str, list[dict]] = {stage: [] for stage in ("sft", "sft_eval", "rl", "rl_eval")}
    for stratum, indices in sorted(real_strata.items()):
        rng = random.Random(f"{SEED}:v3:{stratum}")
        rng.shuffle(indices)
        n = len(indices)
        n_sft_eval = int(0.07 * n)
        n_rl = int(0.20 * n)
        n_rl_eval = int(0.10 * n)
        n_sft = n - n_sft_eval - n_rl - n_rl_eval
        counts = (n_sft, n_sft_eval, n_rl, n_rl_eval)
        offset = 0
        for (_, output), count in zip(parts.items(), counts, strict=True):
            for g in indices[offset : offset + count]:
                output.extend(cleaned_groups[g])
            offset += count

    synth_rng = random.Random(f"{SEED}:v3:legacy_synthetic")
    synth_groups.sort()
    synth_rng.shuffle(synth_groups)
    sft_synth_groups = synth_groups[:synth_sft_groups]
    eval_synth_groups = synth_groups[synth_sft_groups : synth_sft_groups + synth_eval_groups]
    dropped_synth_groups = len(synth_groups) - len(sft_synth_groups) - len(eval_synth_groups)
    for g in sft_synth_groups:
        parts["sft"].extend(cleaned_groups[g])
    for g in eval_synth_groups:
        parts["sft_eval"].extend(cleaned_groups[g])

    audit = {
        "heldout_train_rows_removed": removed_heldout,
        "duplicate_train_rows_removed": duplicates,
        "conflicts_resolved": conflicts_resolved,
        "synthetic_groups_total": len(synth_groups),
        "synthetic_groups_sft": len(sft_synth_groups),
        "synthetic_groups_sft_eval": len(eval_synth_groups),
        "synthetic_groups_dropped": dropped_synth_groups,
    }
    return parts, audit


def split_topup_test_vs_train(
    disjoint_components: dict[int, list[dict]],
) -> tuple[list[dict], dict[int, list[dict]]]:
    """Stratified ~20% per-language subset-sum holdout on disjoint `frame == 'U'` components."""
    by_lang: dict[str, list[tuple[int, list[dict]]]] = defaultdict(list)
    for comp_id, members in sorted(disjoint_components.items()):
        lang = Counter(m["statement_language"] for m in members).most_common(1)[0][0]
        by_lang[lang].append((comp_id, members))

    def key_digest(val: str) -> bytes:
        return hashlib.sha256(f"{SEED}|v5_topup|{val}".encode("utf-8")).digest()

    test_records: list[dict] = []
    train_components: dict[int, list[dict]] = {}
    for lang, comp_list in sorted(by_lang.items()):
        n = sum(len(m) for _, m in comp_list)
        target = max(1, (n + 2) // 5) if len(comp_list) > 1 else 0
        choices: dict[int, tuple[int, int] | None] = {0: None}
        ordered = sorted(
            comp_list,
            key=lambda pair: key_digest(f"{lang}|{min(m['id'] for m in pair[1])}"),
        )
        for comp_id, members in ordered:
            sz = len(members)
            for count in list(choices):
                combined = count + sz
                if combined < n and combined not in choices:
                    choices[combined] = (count, comp_id)
            if target in choices:
                break
        best_count = min(choices, key=lambda c: abs(c - target))
        chosen_test_comps: set[int] = set()
        while best_count:
            prev = choices[best_count]
            assert prev is not None
            best_count, comp_id = prev
            chosen_test_comps.add(comp_id)

        for comp_id, members in ordered:
            if comp_id in chosen_test_comps:
                test_records.extend(sorted(members, key=lambda r: r["id"]))
            else:
                train_components[comp_id] = sorted(members, key=lambda r: r["id"])

    test_records.sort(
        key=lambda r: hashlib.sha256(f"{SEED}|topup_test_order|{r['id']}".encode("utf-8")).digest()
    )
    return test_records, train_components


def build_topup_test_suites(test_records: list[dict]) -> tuple[dict[str, list[dict]], int]:
    bare_rows: list[dict] = []
    ctx_rows: list[dict] = []
    deg_rows: list[dict] = []
    trimmed_count = 0

    for idx, rec in enumerate(test_records, 1):
        funders = canonicalize_funders(rec["funders"])
        stmt = rec["funding_statement"]
        full_text, was_trimmed = build_topup_full_text(rec)
        trimmed_count += int(was_trimmed)

        bare = {
            "row_key": f"topup_multilingual/bare_test/{idx}",
            "funding_statement": stmt,
            "original": stmt,
            "funders": funders,
            "id": rec["id"],
            "doi": rec.get("doi"),
            "openalex_id": rec.get("openalex_id"),
            "source": rec["source"],
            "statement_language": rec["statement_language"],
            "representation": "topup_multilingual/bare_test",
        }
        ctx = {
            "row_key": f"topup_multilingual/with_context_test/{idx}",
            "funding_statement": full_text,
            "original": stmt,
            "funders": funders,
            "id": rec["id"],
            "doi": rec.get("doi"),
            "openalex_id": rec.get("openalex_id"),
            "source": rec["source"],
            "statement_language": rec["statement_language"],
            "representation": "topup_multilingual/with_context_test",
        }
        deg = make_degraded_row(bare, "topup_multilingual/degraded_test", "topup_test_degraded")
        deg["row_key"] = f"topup_multilingual/degraded_test/{idx}"

        bare_rows.append(bare)
        ctx_rows.append(ctx)
        deg_rows.append(deg)

    return {
        "topup_multilingual/bare_test": bare_rows,
        "topup_multilingual/with_context_test": ctx_rows,
        "topup_multilingual/degraded_test": deg_rows,
    }, trimmed_count


def build_topup_train_rows(
    train_components: dict[int, list[dict]],
) -> tuple[dict[str, list[dict]], dict]:
    """Build bare, real-context, and 1x balanced degraded rows per U work and route 63/7/20/10."""
    by_lang_groups: dict[str, list[tuple[str, list[dict]]]] = defaultdict(list)
    duplicates_removed = 0
    conflicts_resolved = 0
    trimmed_count = 0
    with_surrounding_context = 0

    for comp_id, members in sorted(train_components.items()):
        group_tag = f"v5_u_{comp_id}"
        raw_rows: list[dict] = []
        for rec in members:
            funders = canonicalize_funders(rec["funders"])
            stmt = rec["funding_statement"]
            full_text, was_trimmed = build_topup_full_text(rec)
            trimmed_count += int(was_trimmed)
            has_ctx = full_text != stmt
            with_surrounding_context += int(has_ctx)

            work_key = rec.get("openalex_id") or rec.get("doi") or rec["id"]
            bare = {
                "row_key": f"topup_openalex/bare/{rec['id']}",
                "funding_statement": stmt,
                "original": stmt,
                "funders": funders,
                "id": rec["id"],
                "doi": rec.get("doi"),
                "openalex_id": rec.get("openalex_id"),
                "source": rec["source"],
                "statement_language": rec["statement_language"],
                "representation": "topup_openalex/bare",
            }
            raw_rows.append(bare)

            ctx = None
            if has_ctx:
                ctx = {
                    "row_key": f"topup_openalex/with_context/{rec['id']}",
                    "funding_statement": full_text,
                    "original": stmt,
                    "funders": funders,
                    "id": rec["id"],
                    "doi": rec.get("doi"),
                    "openalex_id": rec.get("openalex_id"),
                    "source": rec["source"],
                    "statement_language": rec["statement_language"],
                    "representation": "topup_openalex/with_context",
                }
                raw_rows.append(ctx)

            want_ctx = (stable_seed("v3_oa_rep", work_key) % 2) == 1
            if want_ctx and ctx is not None:
                raw_rows.append(make_degraded_row(ctx, "degraded_openalex/with_context", "oa_ctx_deg"))
            else:
                raw_rows.append(make_degraded_row(bare, "degraded_openalex/bare", "oa_bare_deg"))

        by_text: dict[str, list[dict]] = defaultdict(list)
        for row in raw_rows:
            by_text[row["funding_statement"]].append(row)
        kept: list[dict] = []
        for _, cands in sorted(by_text.items()):
            cands.sort(key=lambda x: x["row_key"])
            best_t = json.dumps(cands[0]["funders"], sort_keys=True, ensure_ascii=False)
            kept.append(dict(cands[0], group=group_tag))
            for other in cands[1:]:
                t = json.dumps(other["funders"], sort_keys=True, ensure_ascii=False)
                if t == best_t:
                    duplicates_removed += 1
                else:
                    conflicts_resolved += 1

        lang = Counter(m["statement_language"] for m in members).most_common(1)[0][0]
        by_lang_groups[lang].append((group_tag, kept))

    routed: dict[str, list[dict]] = {st: [] for st in ("sft", "sft_eval", "rl", "rl_eval")}
    for lang, grp_list in sorted(by_lang_groups.items()):
        grp_list.sort(key=lambda pair: pair[0])
        rng = random.Random(f"{SEED}:v5_topup_train:{lang}")
        rng.shuffle(grp_list)
        n = len(grp_list)
        n_sft_eval = int(0.07 * n)
        n_rl = int(0.20 * n)
        n_rl_eval = int(0.10 * n)
        n_sft = n - n_sft_eval - n_rl - n_rl_eval
        counts = (n_sft, n_sft_eval, n_rl, n_rl_eval)
        offset = 0
        for stage, cnt in zip(("sft", "sft_eval", "rl", "rl_eval"), counts, strict=True):
            for _, rows in grp_list[offset : offset + cnt]:
                routed[stage].extend(rows)
            offset += cnt

    stats = {
        "topup_train_val_works": sum(len(m) for m in train_components.values()),
        "topup_train_val_groups": len(train_components),
        "topup_works_with_surrounding_context": with_surrounding_context,
        "topup_train_val_trimmed_neighbors": trimmed_count,
        "topup_within_group_duplicates_removed": duplicates_removed,
        "topup_within_group_conflicts_resolved": conflicts_resolved,
    }
    return routed, stats


def recover_extra_synthetic_groups(
    base_hub_train: list[dict],
    forbidden_ids: set[tuple[str, str]],
    *,
    need_sft: int = TOPUP_SYNTH_SFT_GROUPS - BASE_SYNTH_SFT_GROUPS,
    need_eval: int = TOPUP_SYNTH_EVAL_GROUPS - BASE_SYNTH_EVAL_GROUPS,
) -> tuple[list[list[dict]], list[list[dict]], int]:
    """Select unused `legacy_synthetic` groups for SFT calibration without disturbing base splits."""
    synth_rows = [
        r
        for r in base_hub_train
        if r.get("source") == "legacy_synthetic"
        and not any(k in forbidden_ids for k in extended_identities(r))
    ]
    parents = list(range(len(synth_rows)))

    def root(i: int) -> int:
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    first: dict[tuple[str, str], int] = {}
    for i, row in enumerate(synth_rows):
        for key in extended_identities(row):
            parents[root(i)] = root(first.setdefault(key, i))

    groups_map: dict[int, list[dict]] = defaultdict(list)
    for i, row in enumerate(synth_rows):
        groups_map[root(i)].append(row)

    cleaned_groups: list[tuple[str, list[dict]]] = []
    for gid, members in sorted(groups_map.items()):
        by_text: dict[str, dict] = {}
        for member in sorted(members, key=lambda x: x["row_key"]):
            by_text.setdefault(member["funding_statement"], member)
        tag = f"v5_synth_{gid}"
        sort_key = min(m["row_key"] for m in by_text.values())
        cleaned_groups.append((sort_key, [dict(m, group=tag) for m in by_text.values()]))

    cleaned_groups.sort(key=lambda pair: pair[0])
    rng = random.Random(f"{SEED}:v5:extra_synthetic")
    rng.shuffle(cleaned_groups)

    if len(cleaned_groups) < need_sft + need_eval:
        raise ValueError(
            f"Insufficient unused synthetic groups: have {len(cleaned_groups)}, need {need_sft + need_eval}"
        )
    sft_extra = [rows for _, rows in cleaned_groups[:need_sft]]
    eval_extra = [rows for _, rows in cleaned_groups[need_sft : need_sft + need_eval]]
    dropped = len(cleaned_groups) - need_sft - need_eval
    return sft_extra, eval_extra, dropped


def build_topup_multilingual_negatives(
    u_neg_records: list[dict],
    forbidden_ids: set[tuple[str, str]],
) -> tuple[dict[str, list[dict]], dict]:
    """Filter, group, degrade, and stratify newly verified multilingual empty-gold negatives."""
    candidate_pairs: list[tuple[dict, list[dict]]] = []
    skipped_overlap = 0
    for idx, rec in enumerate(sorted(u_neg_records, key=lambda x: x["work_id"]), 1):
        wid = rec["work_id"]
        stmt = rec["candidate_text"].strip()
        lang = rec.get("statement_language") or "other"
        base = {
            "row_key": f"verified_negative_topup/clean/{idx}",
            "funding_statement": stmt,
            "original": stmt,
            "funders": [],
            "id": wid,
            "doi": rec.get("doi"),
            "openalex_id": wid,
            "source": "verified_negative_non_en",
            "statement_language": lang,
            "representation": "verified_negative/clean",
        }
        deg = make_degraded_row(base, "verified_negative/degraded", "neg_topup_deg")
        pair = [base, deg]
        if any(k in forbidden_ids for row in pair for k in extended_identities(row)):
            skipped_overlap += 1
            continue
        candidate_pairs.append((rec, pair))

    parents = list(range(len(candidate_pairs)))

    def root(i: int) -> int:
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    first: dict[tuple[str, str], int] = {}
    for i, (_, pair) in enumerate(candidate_pairs):
        for row in pair:
            for key in extended_identities(row):
                parents[root(i)] = root(first.setdefault(key, i))

    comp_map: dict[int, list[tuple[dict, list[dict]]]] = defaultdict(list)
    for i, item in enumerate(candidate_pairs):
        comp_map[root(i)].append(item)

    by_lang: dict[str, list[tuple[str, list[dict]]]] = defaultdict(list)
    for cid, items in sorted(comp_map.items()):
        tag = f"v5_neg_{cid}"
        seen_texts: set[str] = set()
        kept: list[dict] = []
        for _, pair in items:
            for row in pair:
                if row["funding_statement"] not in seen_texts:
                    seen_texts.add(row["funding_statement"])
                    kept.append(dict(row, group=tag))
        lang = Counter(it[0].get("statement_language") or "other" for it in items).most_common(1)[0][0]
        by_lang[lang].append((tag, kept))

    routed: dict[str, list[dict]] = {st: [] for st in ("sft", "sft_eval", "rl", "rl_eval")}
    for lang, grp_list in sorted(by_lang.items()):
        grp_list.sort(key=lambda pair: pair[0])
        rng = random.Random(f"{SEED}:v5_topup_neg:{lang}")
        rng.shuffle(grp_list)
        n = len(grp_list)
        n_sft_eval = int(0.07 * n)
        n_rl = int(0.20 * n)
        n_rl_eval = int(0.10 * n)
        n_sft = n - n_sft_eval - n_rl - n_rl_eval
        counts = (n_sft, n_sft_eval, n_rl, n_rl_eval)
        offset = 0
        for stage, cnt in zip(("sft", "sft_eval", "rl", "rl_eval"), counts, strict=True):
            for _, rows in grp_list[offset : offset + cnt]:
                routed[stage].extend(rows)
            offset += cnt

    stats = {
        "input_negative_candidates": len(u_neg_records),
        "skipped_existing_or_overlap": skipped_overlap,
        "added_negative_works": len(candidate_pairs),
        "added_negative_groups": len(comp_map),
        "added_negative_rows": sum(len(v) for v in routed.values()),
    }
    return routed, stats


def load_topup_inputs(
    topup_dir: Path,
    *,
    repo: str = REPO,
    revision: str = REVISION,
    hub_cache_dir: Path = DEFAULT_HUB_CACHE,
) -> tuple[list[dict], list[dict], dict]:
    """Read verified 20-language `frame == 'U'` OpenAlex records and negative declarations."""
    gold_en_path = topup_dir / "final/gold_openalex_published_en.jsonl"
    gold_ne_path = topup_dir / "final/gold_openalex_non_english.jsonl"
    cands_u_path = topup_dir / "topup/candidates_U.jsonl"
    rej_ne_path = topup_dir / "annotations/rejected_openalex_non_english.jsonl"
    for req in (gold_en_path, gold_ne_path, cands_u_path, rej_ne_path):
        if not req.is_file():
            raise FileNotFoundError(f"Missing required top-up file: {req}")

    gold_en = records(gold_en_path)
    gold_ne = records(gold_ne_path)
    cands_u = {r["work_id"]: r for r in records(cands_u_path)}

    local_orig_train = topup_dir / "multilingual_release/release/data/openalex_gold/train.jsonl"
    local_orig_test = topup_dir / "multilingual_release/release/data/openalex_gold/test.jsonl"
    if local_orig_train.is_file() and local_orig_test.is_file():
        orig_rows = records(local_orig_train) + records(local_orig_test)
    else:
        orig_rows = records(
            fetch_hub_file("data/openalex_gold/train.jsonl", repo=repo, revision=revision, hub_cache_dir=hub_cache_dir)
        ) + records(
            fetch_hub_file("data/openalex_gold/test.jsonl", repo=repo, revision=revision, hub_cache_dir=hub_cache_dir)
        )

    orig_ids = {r["id"] for r in orig_rows}
    all_gold = gold_en + gold_ne
    u_gold = [r for r in all_gold if r["id"] not in orig_ids]
    for rec in u_gold:
        if (rec.get("meta") or {}).get("frame") != "U":
            raise ValueError(f"Non-U record outside original OpenAlex release: {rec['id']}")
        if rec["openalex_id"] not in cands_u:
            raise ValueError(f"U gold record missing from candidates_U.jsonl: {rec['openalex_id']}")

    rej_ne = records(rej_ne_path)
    u_neg = [
        r
        for r in rej_ne
        if r.get("reason") == "negative"
        and r.get("continues_in") is None
        and isinstance(r.get("candidate_text"), str)
        and r["candidate_text"].strip()
    ]

    orig_identity_meta = {
        "orig_ids": sorted(orig_ids),
        "orig_texts": sorted({normalize(r["funding_statement"]) for r in orig_rows}),
        "orig_dois": sorted(
            {normalize(str(r["doi"])).removeprefix("https://doi.org/") for r in orig_rows if r.get("doi")}
        ),
        "orig_openalex_ids": sorted(
            {normalize(r["openalex_id"]) for r in orig_rows if r.get("openalex_id")}
        ),
        "counts": {
            "gold_en": len(gold_en),
            "gold_non_english": len(gold_ne),
            "orig_release_ids": len(orig_ids),
            "u_gold": len(u_gold),
            "candidates_U": len(cands_u),
            "rejected_negative_clean": len(u_neg),
        },
        "source_sha256": {
            "gold_openalex_published_en.jsonl": sha256_file(gold_en_path),
            "gold_openalex_non_english.jsonl": sha256_file(gold_ne_path),
            "candidates_U.jsonl": sha256_file(cands_u_path),
            "rejected_openalex_non_english.jsonl": sha256_file(rej_ne_path),
        },
    }
    return u_gold, u_neg, orig_identity_meta


def prepare(
    *,
    output_dir: Path = DEFAULT_SPLITS,
    topup_dir: Path | None = None,
    ownership_dir: Path | None = None,
    recover_ownership_jats: bool = True,
    repo: str = REPO,
    revision: str = REVISION,
    hub_cache_dir: Path = DEFAULT_HUB_CACHE,
) -> dict:
    """Build verified training, validation, and held-out benchmark JSONL splits."""
    output_dir.mkdir(parents=True, exist_ok=True)
    frozen_tests = load_frozen_test_suites(repo=repo, revision=revision, hub_cache_dir=hub_cache_dir)
    ownership = load_ownership_benchmark(
        ownership_dir=ownership_dir,
        recover_jats=recover_ownership_jats,
        repo=repo,
        revision=revision,
        hub_cache_dir=hub_cache_dir,
    )

    raw_hub_train = [
        r
        for suite in HUB_TRAIN_SUITES
        for r in load_hub_suite(suite, repo=repo, revision=revision, hub_cache_dir=hub_cache_dir)
    ]
    raw_hub_train.extend(
        load_assignment_examples(repo=repo, revision=revision, hub_cache_dir=hub_cache_dir)
    )
    hub_test_4 = [r for suite in BASE_HUB_TESTS for r in frozen_tests[suite]]
    base_hub_train = _initial_hub_training_rows(raw_hub_train, hub_test_4)

    oa_degraded = augment_openalex_balanced(base_hub_train)
    base_negatives = load_base_verified_negatives(topup_dir)
    base_training_pool = base_hub_train + oa_degraded + base_negatives
    frozen_heldout = [row for suite in frozen_tests.values() for row in suite] + ownership

    parts, base_audit = partition_groups(
        base_training_pool,
        frozen_heldout,
        synth_sft_groups=BASE_SYNTH_SFT_GROUPS,
        synth_eval_groups=BASE_SYNTH_EVAL_GROUPS,
    )

    topup_test_suites: dict[str, list[dict]] = {}
    topup_audit: dict = {}

    if topup_dir is not None:
        for stage_rows in parts.values():
            for row in stage_rows:
                row["funders"] = canonicalize_funders(row["funders"])
                row["group"] = f"v3_{row.get('group', row['row_key'])}"

        existing_ids: set[tuple[str, str]] = set()
        for stage_rows in parts.values():
            for row in stage_rows:
                existing_ids.update(extended_identities(row))
        for suite_rows in frozen_tests.values():
            for row in suite_rows:
                existing_ids.update(extended_identities(row))
        for row in ownership:
            existing_ids.update(extended_identities(row))

        u_gold, u_neg_raw, orig_meta = load_topup_inputs(
            topup_dir, repo=repo, revision=revision, hub_cache_dir=hub_cache_dir
        )
        for oid in orig_meta["orig_ids"]:
            existing_ids.add(("id", normalize(oid)))
        for txt in orig_meta["orig_texts"]:
            existing_ids.add(("text", txt))
        for doi in orig_meta["orig_dois"]:
            existing_ids.add(("doi", doi))
        for wid in orig_meta["orig_openalex_ids"]:
            existing_ids.add(("openalex_id", wid))

        sft_extra_synth, eval_extra_synth, synth_dropped = recover_extra_synthetic_groups(
            base_hub_train, existing_ids
        )
        for grp_rows in sft_extra_synth:
            parts["sft"].extend(grp_rows)
            for row in grp_rows:
                existing_ids.update(extended_identities(row))
        for grp_rows in eval_extra_synth:
            parts["sft_eval"].extend(grp_rows)
            for row in grp_rows:
                existing_ids.update(extended_identities(row))

        u_enriched = [dict(r, full_text=build_topup_full_text(r)[0]) for r in u_gold]
        parents = list(range(len(u_enriched)))

        def root(i: int) -> int:
            while parents[i] != i:
                parents[i] = parents[parents[i]]
                i = parents[i]
            return i

        first: dict[tuple[str, str], int] = {}
        for i, row in enumerate(u_enriched):
            for key in extended_identities(row):
                parents[root(i)] = root(first.setdefault(key, i))

        u_components: dict[int, list[dict]] = defaultdict(list)
        for i, row in enumerate(u_gold):
            u_components[root(i)].append(row)

        disjoint_u_components: dict[int, list[dict]] = {}
        u_excluded_records = 0
        for comp_id, members in sorted(u_components.items()):
            enriched_members = [dict(m, full_text=build_topup_full_text(m)[0]) for m in members]
            if any(k in existing_ids for em in enriched_members for k in extended_identities(em)):
                u_excluded_records += len(members)
            else:
                disjoint_u_components[comp_id] = members

        topup_test_records, topup_train_components = split_topup_test_vs_train(disjoint_u_components)
        topup_test_suites, topup_test_trimmed = build_topup_test_suites(topup_test_records)
        topup_routed, topup_train_stats = build_topup_train_rows(topup_train_components)

        for stage, rows in topup_routed.items():
            parts[stage].extend(rows)

        all_used_ids = set(existing_ids)
        for row in u_enriched:
            all_used_ids.update(extended_identities(row))
        for suite_rows in topup_test_suites.values():
            for row in suite_rows:
                all_used_ids.update(extended_identities(row))
        for rows in topup_routed.values():
            for row in rows:
                all_used_ids.update(extended_identities(row))

        neg_routed, neg_stats = build_topup_multilingual_negatives(u_neg_raw, all_used_ids)
        for stage, rows in neg_routed.items():
            parts[stage].extend(rows)

        topup_audit = {
            "topup_enabled": True,
            "topup_inputs": {
                "counts": orig_meta["counts"],
                "source_sha256": orig_meta["source_sha256"],
            },
            "u_gold_total": len(u_gold),
            "u_gold_excluded_transitive_overlap": u_excluded_records,
            "u_gold_disjoint_records": sum(len(m) for m in disjoint_u_components.values()),
            "u_gold_disjoint_groups": len(disjoint_u_components),
            "topup_test_works": len(topup_test_records),
            "topup_test_trimmed_neighbors": topup_test_trimmed,
            "topup_test_by_language": dict(
                Counter(r["statement_language"] for r in topup_test_records).most_common()
            ),
            "topup_train": topup_train_stats,
            "multilingual_negatives": neg_stats,
            "synthetic_calibration": {
                "sft_groups_total": TOPUP_SYNTH_SFT_GROUPS,
                "sft_eval_groups_total": TOPUP_SYNTH_EVAL_GROUPS,
                "extra_sft_groups_added": len(sft_extra_synth),
                "extra_sft_eval_groups_added": len(eval_extra_synth),
                "unused_synthetic_groups_dropped": synth_dropped,
            },
        }
    else:
        topup_audit = {"topup_enabled": False}

    # Verify zero exact-text target conflicts across all training and validation stages.
    seen_text_target: dict[str, str] = {}
    for stage, rows in parts.items():
        for row in rows:
            target = json.dumps(row["funders"], sort_keys=True, ensure_ascii=False)
            prev = seen_text_target.get(row["funding_statement"])
            if prev is not None and prev != target:
                raise ValueError(f"Unresolved exact-text target conflict in {stage}: {row['row_key']}")
            seen_text_target[row["funding_statement"]] = target

    # Verify zero pairwise identity/text overlap across all stage sets.
    stage_id_sets: dict[str, set[tuple[str, str]]] = {
        stage: {k for r in rows for k in identities(r)} for stage, rows in parts.items()
    }
    stage_id_sets["frozen_test"] = {
        k for suite_rows in frozen_tests.values() for r in suite_rows for k in identities(r)
    } | {k for r in ownership for k in identities(r)}
    if topup_test_suites:
        stage_id_sets["topup_test"] = {
            k for suite_rows in topup_test_suites.values() for r in suite_rows for k in identities(r)
        }
    for side_a, side_b in combinations(stage_id_sets, 2):
        overlap = stage_id_sets[side_a] & stage_id_sets[side_b]
        if overlap:
            raise ValueError(f"Identity/text overlap between {side_a} and {side_b}: {next(iter(overlap))}")

    for stage, rows in parts.items():
        if stage == "sft_eval":
            write_lines(output_dir / "sft_eval.jsonl", rows)
        else:
            for suffix, is_synth in (("train", False), ("synthetic", True)):
                write_lines(
                    output_dir / f"{stage}_{suffix}.jsonl",
                    (r for r in rows if (r["source"] == "legacy_synthetic") == is_synth),
                )

    for suite, rows in frozen_tests.items():
        write_lines(output_dir / test_name(suite), rows)
    write_lines(output_dir / "award_ownership_test.jsonl", ownership)
    for suite, rows in topup_test_suites.items():
        write_lines(output_dir / test_name(suite), rows)

    audit: dict = {
        "repo": repo,
        "revision": revision,
        "base_partition": base_audit,
        **topup_audit,
        "ownership_heldout_rows": len(ownership),
        "partitions": {},
        "test_rows": {
            **{suite: len(rows) for suite, rows in frozen_tests.items()},
            "award_ownership": len(ownership),
            **{suite: len(rows) for suite, rows in topup_test_suites.items()},
        },
    }
    for stage, rows in parts.items():
        audit["partitions"][stage] = {
            "rows": len(rows),
            "groups": len({r["group"] for r in rows}),
            "empty_gold": sum(1 for r in rows if not r["funders"]),
            "by_source": Counter(r["source"] for r in rows),
            "by_language": Counter(r["statement_language"] for r in rows),
            "by_representation": Counter(r["representation"] for r in rows),
        }
    audit["sha256"] = {p.name: sha256_file(p) for p in sorted(output_dir.glob("*.jsonl"))}
    (output_dir / "manifest.json").write_text(
        json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_SPLITS,
        help="Directory where prepared JSONL splits and manifest.json are written.",
    )
    parser.add_argument(
        "--topup-dir",
        type=Path,
        default=Path(os.environ["FUNDING_TOPUP_DIR"]) if os.environ.get("FUNDING_TOPUP_DIR") else None,
        help="Optional path to verified 20-language OpenAlex top-up work directory.",
    )
    parser.add_argument(
        "--ownership-dir",
        type=Path,
        default=Path(os.environ["FUNDING_OWNERSHIP_DIR"]) if os.environ.get("FUNDING_OWNERSHIP_DIR") else None,
        help="Optional directory containing pre-recovered test_shared.jsonl and test_single_owner.jsonl.",
    )
    parser.add_argument(
        "--recover-ownership-jats",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Fetch JATS XML for ownership cases with null funding_statement (disable for offline parity).",
    )
    parser.add_argument("--dataset-repo", default=REPO)
    parser.add_argument("--dataset-revision", default=REVISION)
    parser.add_argument("--hub-cache-dir", type=Path, default=DEFAULT_HUB_CACHE)
    args = parser.parse_args()

    summary = prepare(
        output_dir=args.output_dir,
        topup_dir=args.topup_dir,
        ownership_dir=args.ownership_dir,
        recover_ownership_jats=args.recover_ownership_jats,
        repo=args.dataset_repo,
        revision=args.dataset_revision,
        hub_cache_dir=args.hub_cache_dir,
    )
    print(
        json.dumps(
            {
                "repo": summary["repo"],
                "revision": summary["revision"],
                "topup_enabled": summary["topup_enabled"],
                "test_rows": summary["test_rows"],
            },
            indent=2,
        ),
        flush=True,
    )
    for stage, info in summary["partitions"].items():
        tot = info["rows"]
        pcts = {k: f"{100 * v / tot:.1f}%" for k, v in sorted(info["by_source"].items())} if tot else {}
        print(
            f"  {stage:10s}: rows={tot:5d}, groups={info['groups']:4d}, "
            f"empty_gold={info['empty_gold']:3d}, n_langs={len(info['by_language']):2d}, sources={pcts}",
            flush=True,
        )


if __name__ == "__main__":
    main()
