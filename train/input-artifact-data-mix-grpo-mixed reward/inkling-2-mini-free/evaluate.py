"""Score multilingual funding-extraction predictions and compute paired cluster-bootstrap 95% CIs.

Includes:
- Historical hierarchical scoring (`permissive`, `balanced`, `strict`) for exact parity with prior releases.
- Unicode/CJK/`№`-normalized hierarchical scoring (`unicode_balanced`) across all 24 languages.
- Focal 470-paper `award_ownership` exact owner-set and link F1 scoring (`all`, `shared`, `single_owner`).
- 5,000-sample paper-cluster paired bootstrap 95% confidence intervals overall, by source, and by language.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import unicodedata
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

import numpy as np

import prepare

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "utils"))
sys.path.insert(0, str(HERE.parent / "qwen3.5-9b-non-thinking"))

import evaluate_local_file as historical_scorer
import evaluate_predictions as unicode_scorer
from funding_reward import extract_funders_from_text

FIELDS = ("funder", "award_id", "scheme", "title")
HISTORICAL_MODES = {
    "permissive": historical_scorer.similarity_permissive,
    "balanced": historical_scorer.similarity,
    "strict": historical_scorer.similarity_strict,
}
ALL_MODES = ("permissive", "balanced", "strict", "unicode_balanced")
REPLICATES = 5000
SEED = 42
INVALID_JSON = object()


def sanitize_funders(funders: list | None) -> list[dict]:
    cleaned: list[dict] = []
    for funder in funders or []:
        if not isinstance(funder, dict):
            continue
        name = funder.get("funder_name")
        if name is not None and not isinstance(name, str):
            name = str(name)
        awards = []
        for award in funder.get("awards") or []:
            if not isinstance(award, dict):
                continue
            awards.append({
                field: [
                    v if isinstance(v, str) else str(v)
                    for v in (award.get(field) or [])
                    if v is not None
                ]
                for field in ("award_ids", "funding_scheme", "award_title")
            })
        cleaned.append({"funder_name": name, "awards": awards})
    return cleaned


def sanitize_predictions(predictions: list[dict]) -> list[dict]:
    return [
        dict(p, predicted_funders=sanitize_funders(p.get("predicted_funders")))
        for p in predictions
    ]


def paper_key(row: dict) -> str:
    for key in ("openalex_id", "doi", "id", "original"):
        if value := row.get(key):
            return key + "/" + prepare.normalize(str(value))
    raise ValueError(f"No paper identifier or original passage for {row['row_key']}")


def json_array_schema(value) -> bool:
    if not isinstance(value, list):
        return False
    for funder in value:
        if not isinstance(funder, dict) or "funder_name" not in funder:
            return False
        if funder["funder_name"] is not None and not isinstance(funder["funder_name"], str):
            return False
        if not isinstance(funder.get("awards"), list):
            return False
        for award in funder["awards"]:
            if not isinstance(award, dict):
                return False
            for field in ("award_ids", "funding_scheme", "award_title"):
                if not isinstance(award.get(field), list) or not all(isinstance(v, str) for v in award[field]):
                    return False
    return True


def parse_strict_json(text: str):
    def reject_non_json_constant(value):
        raise ValueError(f"Non-JSON numeric constant: {value}")

    try:
        return json.loads(text, parse_constant=reject_non_json_constant)
    except ValueError:
        return INVALID_JSON


def output_quality(rows: list[dict]) -> dict[str, int]:
    counts: Counter = Counter(
        examples=len(rows),
        json_valid=0,
        json_invalid=0,
        json_arrays=0,
        schema_valid_arrays=0,
        raw_empty_arrays=0,
        renderer_clean=0,
        rows_with_records=0,
        parsed_records=0,
        empty_predictions=0,
        rows_with_records_outside_raw_arrays=0,
        length_limit=0,
        output_tokens=0,
    )
    for row in rows:
        raw = row.get("predicted_text", "")
        value = parse_strict_json(raw)
        if value is INVALID_JSON:
            counts["json_invalid"] += 1
        else:
            counts["json_valid"] += 1
            counts["json_arrays"] += int(isinstance(value, list))
            counts["schema_valid_arrays"] += int(json_array_schema(value))
            counts["raw_empty_arrays"] += int(value == [])
        parsed = row.get("predicted_funders") or []
        from_raw = [asdict(record) for record in extract_funders_from_text(raw)]
        if raw and from_raw != parsed and sanitize_funders(from_raw) != sanitize_funders(parsed):
            raise ValueError("Saved extractor records differ from parsing response text")
        counts["renderer_clean"] += int(bool(row.get("parse_ok")))
        counts["parsed_records"] += len(parsed)
        counts["rows_with_records"] += int(bool(parsed))
        counts["empty_predictions"] += int(not parsed)
        counts["rows_with_records_outside_raw_arrays"] += int(bool(parsed) and not isinstance(value, list))
        counts["length_limit"] += int(row.get("stop_reason") == "length")
        counts["output_tokens"] += int(row.get("n_output_tokens", 0))
    return dict(counts)


def _summarize_levels(items: list[tuple[list, str]], builder_fn) -> dict:
    fields = {}
    for index, field in enumerate(FIELDS):
        totals = [
            sum(getattr(metrics[index], key) for metrics, _ in items)
            for key in ("gold_count", "pred_count", "matched")
        ]
        fields[field] = asdict(builder_fn(*totals))
    return {
        "rows": len(items),
        "length_limited": sum(stop == "length" for _, stop in items),
        "fields": fields,
    }


def score_suite(gold: list[dict], predictions: list[dict], *, unicode_mode: bool = False) -> dict:
    sanitized = sanitize_predictions(predictions)
    scorer = unicode_scorer if unicode_mode else historical_scorer
    items = []
    languages: dict[str, list] = defaultdict(list)
    sources: dict[str, list] = defaultdict(list)
    for row, pred in zip(gold, sanitized, strict=True):
        if any(row[key] != pred[key] for key in ("row_key", "funding_statement")):
            raise ValueError(f"Prediction does not match {row['row_key']}")
        ref_list = scorer._ensure_funder_list(row["funders"])
        pred_list = scorer._ensure_funder_list(pred["predicted_funders"])
        if unicode_mode:
            metrics = unicode_scorer._evaluate_per_funder(ref_list, pred_list, 0.8, 0.8, "normalized")
        else:
            metrics = historical_scorer._evaluate_per_funder(
                ref_list, pred_list, 0.8, 0.8, "normalized", historical_scorer.similarity
            )
        item = (metrics, pred.get("stop_reason", "stop"))
        items.append(item)
        languages[row["statement_language"]].append(item)
        sources[row["source"]].append(item)
    return {
        "overall": _summarize_levels(items, scorer._build_level_metrics),
        "by_language": {k: _summarize_levels(v, scorer._build_level_metrics) for k, v in sorted(languages.items())},
        "by_source": {k: _summarize_levels(v, scorer._build_level_metrics) for k, v in sorted(sources.items())},
    }


def save_suite_metrics(
    directory: Path,
    gold: list[dict],
    predictions: list[dict],
    checkpoint: str,
    dataset_revision: str,
) -> None:
    sanitized = sanitize_predictions(predictions)
    hist = {
        "checkpoint": checkpoint,
        "dataset_revision": dataset_revision,
        "scorer": "historical_balanced",
        **score_suite(gold, sanitized, unicode_mode=False),
    }
    uni = {
        "checkpoint": checkpoint,
        "dataset_revision": dataset_revision,
        "scorer": "unicode_balanced",
        **score_suite(gold, sanitized, unicode_mode=True),
    }
    (directory / "metrics.json").write_text(
        json.dumps(hist, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (directory / "metrics_unicode.json").write_text(
        json.dumps(uni, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def score_all_modes(gold: list[dict], predictions: list[dict]) -> tuple[dict, dict[str, np.ndarray]]:
    sanitized = sanitize_predictions(predictions)
    hist_refs = [historical_scorer._ensure_funder_list(r["funders"]) for r in gold]
    hist_outs = [historical_scorer._ensure_funder_list(p["predicted_funders"]) for p in sanitized]

    mode_scores: dict[str, dict] = {}
    mode_counts: dict[str, np.ndarray] = {}
    for mode, sim_fn in HISTORICAL_MODES.items():
        counts = []
        for ref, pred in zip(hist_refs, hist_outs, strict=True):
            levels = historical_scorer._evaluate_per_funder(ref, pred, 0.8, 0.8, "normalized", sim_fn)
            counts.append([(m.gold_count, m.pred_count, m.matched) for m in levels])
        arr = np.array(counts, dtype=np.int64)
        mode_counts[mode] = arr
        mode_scores[mode] = {
            field: asdict(historical_scorer._build_level_metrics(*map(int, total)))
            for field, total in zip(FIELDS, arr.sum(axis=0), strict=True)
        }

    uni_refs = [unicode_scorer._ensure_funder_list(r["funders"]) for r in gold]
    uni_outs = [unicode_scorer._ensure_funder_list(p["predicted_funders"]) for p in sanitized]
    uni_counts = []
    for ref, pred in zip(uni_refs, uni_outs, strict=True):
        levels = unicode_scorer._evaluate_per_funder(ref, pred, 0.8, 0.8, "normalized")
        uni_counts.append([(m.gold_count, m.pred_count, m.matched) for m in levels])
    uni_arr = np.array(uni_counts, dtype=np.int64)
    mode_counts["unicode_balanced"] = uni_arr
    mode_scores["unicode_balanced"] = {
        field: asdict(unicode_scorer._build_level_metrics(*map(int, total)))
        for field, total in zip(FIELDS, uni_arr.sum(axis=0), strict=True)
    }
    return mode_scores, mode_counts


def paired_intervals(
    base_counts: np.ndarray,
    tuned_counts: np.ndarray,
    group_ids: list[str],
    *,
    replicates: int = REPLICATES,
    seed: int = SEED,
) -> dict[str, list[float]]:
    groups, membership = np.unique(group_ids, return_inverse=True)
    paired = np.stack([base_counts, tuned_counts], axis=1)
    grouped = np.zeros((len(groups), *paired.shape[1:]), dtype=np.int64)
    np.add.at(grouped, membership, paired)
    rng = np.random.default_rng(seed)
    differences = []
    for start in range(0, replicates, 100):
        size = min(100, replicates - start)
        indices = rng.integers(len(groups), size=(size, len(groups)))
        sample = grouped[indices].sum(axis=1)
        gold, predicted, matched = sample.transpose(3, 0, 1, 2)
        denom = gold + predicted
        f1 = np.divide(2 * matched, denom, out=np.zeros_like(denom, dtype=float), where=denom != 0)
        differences.extend(f1[:, 1] - f1[:, 0])
    lower, upper = np.quantile(differences, [0.025, 0.975], axis=0)
    return {field: [float(lo), float(hi)] for field, lo, hi in zip(FIELDS, lower, upper, strict=True)}


def normalized_owner(value: str | None) -> str:
    return " ".join(unicodedata.normalize("NFC", value or "").casefold().split())


def predicted_owners(funders: list[dict], focal_award: str) -> set[str]:
    owners: set[str] = set()
    for funder in funders:
        for award in funder["awards"]:
            ids = award["award_ids"]
            if not isinstance(ids, list):
                raise ValueError("award_ids must be a list")
            if any(normalized_owner(item) == focal_award for item in ids):
                owners.add(normalized_owner(funder.get("funder_name")))
    return owners


def score_ownership(
    gold: list[dict],
    predictions: list[dict],
    field: str = "predicted_funders",
) -> dict[str, dict]:
    sanitized = sanitize_predictions(predictions) if field == "predicted_funders" else predictions
    by_id = {row["id"]: row for row in gold}
    if not by_id or len(by_id) != len(gold):
        raise ValueError("Supply at least one gold row and use each case ID once")
    seen: set[str] = set()
    groups: dict[str, Counter] = defaultdict(Counter)
    for pred in sanitized:
        case = pred["id"]
        if case not in by_id:
            continue
        if case in seen:
            raise ValueError(f"Duplicate prediction for {case}")
        seen.add(case)
        row = by_id[case]
        text = pred.get("funding_statement")
        if text is not None and hashlib.sha256(text.encode()).hexdigest() != row["funding_statement_sha256"]:
            raise ValueError(f"Prediction input differs from archived input for {case}")
        if not isinstance(pred[field], list):
            raise ValueError(f"{field} must be an array for {case}")
        expected = {normalized_owner(name) for name in row["owners"]}
        found = predicted_owners(pred[field], normalized_owner(row["focal_award_id"]))
        for group in ("all", row["cohort"], f'{row["cohort"]}/{row["stratum"]}'):
            groups[group].update(
                papers=1,
                exact_owner_sets=int(expected == found),
                matched_links=len(found & expected),
                predicted_links=len(found),
                reference_links=len(expected),
            )
    if seen != by_id.keys():
        raise ValueError(f"Missing predictions for {len(by_id) - len(seen)} papers")
    results = {}
    for group, counts in sorted(groups.items()):
        matched = counts["matched_links"]
        predicted, reference = counts["predicted_links"], counts["reference_links"]
        results[group] = dict(
            counts,
            precision=matched / predicted if predicted else None,
            recall=matched / reference if reference else None,
            f1=2 * matched / (predicted + reference) if predicted + reference else None,
            exact_owner_set_rate=counts["exact_owner_sets"] / counts["papers"],
        )
    return results


def _ownership_paper_arrays(gold: list[dict], preds: list[dict]) -> np.ndarray:
    by_id = {p["id"]: p for p in sanitize_predictions(preds)}
    rows = []
    for g in gold:
        pred = by_id[g["id"]]
        expected = {normalized_owner(n) for n in g["owners"]}
        found = predicted_owners(pred["predicted_funders"], normalized_owner(g["focal_award_id"]))
        rows.append([int(expected == found), len(expected), len(found), len(found & expected)])
    return np.array(rows, dtype=np.int64)


def ownership_paired_intervals(
    gold: list[dict],
    base_preds: list[dict],
    tuned_preds: list[dict],
    *,
    replicates: int = REPLICATES,
    seed: int = SEED,
) -> dict[str, dict[str, list[float]]]:
    base_arr = _ownership_paper_arrays(gold, base_preds)
    tuned_arr = _ownership_paper_arrays(gold, tuned_preds)
    slices = {
        "all": list(range(len(gold))),
        "shared": [i for i, g in enumerate(gold) if g["cohort"] == "shared"],
        "single_owner": [i for i, g in enumerate(gold) if g["cohort"] == "single_owner"],
    }
    out = {}
    for label, idxs in slices.items():
        b_sub = base_arr[idxs]
        t_sub = tuned_arr[idxs]
        n = len(idxs)
        rng = np.random.default_rng(seed)
        exact_diffs = []
        f1_diffs = []
        for start in range(0, replicates, 250):
            sz = min(250, replicates - start)
            sample_idx = rng.integers(n, size=(sz, n))
            b_sum = b_sub[sample_idx].sum(axis=1)
            t_sum = t_sub[sample_idx].sum(axis=1)
            exact_diffs.extend((t_sum[:, 0] - b_sum[:, 0]) / n)
            b_den = b_sum[:, 1] + b_sum[:, 2]
            t_den = t_sum[:, 1] + t_sum[:, 2]
            b_f1 = np.divide(2 * b_sum[:, 3], b_den, out=np.zeros_like(b_den, dtype=float), where=b_den != 0)
            t_f1 = np.divide(2 * t_sum[:, 3], t_den, out=np.zeros_like(t_den, dtype=float), where=t_den != 0)
            f1_diffs.extend(t_f1 - b_f1)
        ex_lo, ex_hi = np.quantile(exact_diffs, [0.025, 0.975])
        f1_lo, f1_hi = np.quantile(f1_diffs, [0.025, 0.975])
        out[label] = {
            "exact_owner_set_rate_ci95": [float(ex_lo), float(ex_hi)],
            "link_f1_ci95": [float(f1_lo), float(f1_hi)],
        }
    return out


def group_breakdown(gold: list[dict], counts_arr: np.ndarray, key_fn, builder_fn) -> dict:
    buckets: dict[str, list[int]] = {}
    for idx, row in enumerate(gold):
        buckets.setdefault(key_fn(row), []).append(idx)
    out = {}
    for key, idxs in sorted(buckets.items()):
        sub = counts_arr[idxs]
        out[key] = {
            "rows": len(idxs),
            "fields": {
                field: asdict(builder_fn(*map(int, total)))
                for field, total in zip(FIELDS, sub.sum(axis=0), strict=True)
            },
        }
    return out


def evaluate_eval_dir(
    eval_dir: Path,
    splits_dir: Path = prepare.DEFAULT_SPLITS,
    *,
    baseline_dirs: dict[str, Path] | None = None,
) -> dict:
    """Score all available extraction suites and `award_ownership` inside `eval_dir`."""
    baseline_dirs = baseline_dirs or {}
    suites_report: dict[str, dict] = {}
    for suite in prepare.ALL_TESTS:
        gold_path = splits_dir / prepare.test_name(suite)
        pred_path = eval_dir / suite / "predictions.jsonl"
        if not (gold_path.is_file() and pred_path.is_file()):
            continue
        gold = prepare.records(gold_path)
        ids = [paper_key(r) for r in gold]
        preds = prepare.records(pred_path)
        modes, counts = score_all_modes(gold, preds)
        entry: dict = {
            "rows": len(gold),
            "groups": len(set(ids)),
            "gold_sha256": prepare.sha256_file(gold_path),
            "predictions_sha256": prepare.sha256_file(pred_path),
            "output_quality": output_quality(preds),
            "modes": modes,
            "by_language": {
                mode: group_breakdown(
                    gold,
                    counts[mode],
                    lambda r: r["statement_language"],
                    unicode_scorer._build_level_metrics
                    if mode == "unicode_balanced"
                    else historical_scorer._build_level_metrics,
                )
                for mode in ALL_MODES
            },
            "by_source": {
                mode: group_breakdown(
                    gold,
                    counts[mode],
                    lambda r: r["source"],
                    unicode_scorer._build_level_metrics
                    if mode == "unicode_balanced"
                    else historical_scorer._build_level_metrics,
                )
                for mode in ALL_MODES
            },
        }
        comparisons = {}
        for base_name, base_root in sorted(baseline_dirs.items()):
            base_pred_path = base_root / suite / "predictions.jsonl"
            if not base_pred_path.is_file():
                continue
            base_preds = prepare.records(base_pred_path)
            base_modes, base_counts = score_all_modes(gold, base_preds)
            comparisons[base_name] = {
                "baseline_modes": base_modes,
                "f1_delta_ci95": {
                    mode: paired_intervals(base_counts[mode], counts[mode], ids) for mode in ALL_MODES
                },
            }
        if comparisons:
            entry["paired_comparisons"] = comparisons
        suites_report[suite] = entry

    ownership_report: dict = {}
    own_gold_path = splits_dir / "award_ownership_test.jsonl"
    own_pred_path = eval_dir / "award_ownership" / "predictions.jsonl"
    if own_gold_path.is_file() and own_pred_path.is_file():
        own_gold = prepare.records(own_gold_path)
        own_preds = prepare.records(own_pred_path)
        ownership_report["metrics"] = score_ownership(own_gold, own_preds)
        ownership_report["output_quality"] = output_quality(own_preds)
        own_cmp = {}
        for base_name, base_root in sorted(baseline_dirs.items()):
            base_own_path = base_root / "award_ownership" / "predictions.jsonl"
            if base_own_path.is_file():
                base_own_preds = prepare.records(base_own_path)
                own_cmp[base_name] = {
                    "baseline_metrics": score_ownership(own_gold, base_own_preds),
                    "delta_ci95": ownership_paired_intervals(own_gold, base_own_preds, own_preds),
                }
        if own_cmp:
            ownership_report["paired_comparisons"] = own_cmp

    return {
        "bootstrap_replicates": REPLICATES,
        "bootstrap_seed": SEED,
        "suites": suites_report,
        "award_ownership": ownership_report,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-dir", type=Path, required=True, help="Directory containing <suite>/predictions.jsonl")
    parser.add_argument("--splits-dir", type=Path, default=prepare.DEFAULT_SPLITS)
    parser.add_argument(
        "--baseline",
        action="append",
        default=[],
        metavar="NAME=DIR",
        help="Optional baseline eval directory for paired 5,000-sample bootstrap intervals.",
    )
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON report path.")
    args = parser.parse_args()

    baselines: dict[str, Path] = {}
    for spec in args.baseline:
        if "=" not in spec:
            raise ValueError(f"Expected NAME=DIR for --baseline, got {spec!r}")
        name, raw_path = spec.split("=", 1)
        baselines[name.strip()] = Path(raw_path.strip())

    report = evaluate_eval_dir(args.eval_dir, args.splits_dir, baseline_dirs=baselines)
    rendered = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
        print(f"Wrote {args.output}", flush=True)
    else:
        print(rendered, end="", flush=True)


if __name__ == "__main__":
    main()
