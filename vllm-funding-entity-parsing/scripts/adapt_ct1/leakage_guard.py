"""Hard zero-overlap leakage guard against all evaluation splits and benchmark shards."""

from __future__ import annotations

from dataclasses import dataclass, field
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
import tarfile
from typing import Any, Iterable, Iterator, Mapping
import unicodedata

import pyarrow.parquet as pq

# Exact identifier columns checked for paper/work identity collisions.
PAPER_ID_FIELDS: tuple[str, ...] = (
    "arxiv_id",
    "paper_id",
    "work_id",
    "openalex_id",
    "doi",
    "source_doi",
    "pmid",
    "pmcid",
    "doc_id",
    "source_id",
    "group_id",
    "id",
)

# Text fields scanned on eval records (both surface form and original form).
_EVAL_TEXT_FIELDS: tuple[str, ...] = (
    "funding_statement",
    "original",
    "statement",
    "full_text",
    "text",
    "candidate_text",
)

_BENCHMARK_LIST_TEXT_FIELDS: tuple[str, ...] = ("predicted_statements",)
_BENCHMARK_SCALAR_TEXT_FIELDS: tuple[str, ...] = ("funding_statement", "statement", "text")

_ARXIV_PREFIX_RE = re.compile(
    r"^(?:https?://(?:www\.)?arxiv\.org/(?:abs|pdf)/|arxiv\.org/(?:abs|pdf)/|arxiv:)",
    re.IGNORECASE,
)
_ARXIV_VERSION_RE = re.compile(r"v\d+$", re.IGNORECASE)
_ARXIV_NEW_OR_OLD_RE = re.compile(
    r"^(?:\d{4}\.\d{4,5}|[a-z][a-z\-]*(?:\.[a-z\-]+)?/\d{7})$",
    re.IGNORECASE,
)
_DOI_PREFIX_RE = re.compile(
    r"^(?:https?://(?:dx\.)?doi\.org/|doi\.org/|doi:)",
    re.IGNORECASE,
)
_OPENALEX_PREFIX_RE = re.compile(
    r"^(?:https?://(?:www\.)?openalex\.org/|openalex\.org/|openalex:)",
    re.IGNORECASE,
)
_OPENALEX_WORK_RE = re.compile(r"^w\d+$", re.IGNORECASE)
_PMC_PREFIX_RE = re.compile(
    r"^(?:https?://(?:www\.)?ncbi\.nlm\.nih\.gov/pmc/articles/|https?://pmc\.ncbi\.nlm\.nih\.gov/articles/|pmcid:)",
    re.IGNORECASE,
)
_PMC_ID_RE = re.compile(r"^pmc\d+$", re.IGNORECASE)
_PMID_PREFIX_RE = re.compile(
    r"^(?:https?://pubmed\.ncbi\.nlm\.nih\.gov/|pmid:|pubmed:)",
    re.IGNORECASE,
)


def normalize_statement(text: str) -> str:
    """Normalize statement text identically to prepare.py:120-121."""
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def statement_sha256(text: str) -> str:
    """Return hex SHA-256 of the normalized statement string."""
    norm = normalize_statement(text)
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def _iter_jsonl_stream(fh: Iterable[str], *, source_label: str) -> Iterator[dict[str, Any]]:
    """Iterate JSONL strictly line-by-line (never .splitlines()) so \\u2028/\\u2029 stay intact."""
    for line_no, raw_line in enumerate(fh, 1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON at {source_label}:{line_no}: {exc}") from exc
        if isinstance(obj, dict):
            yield obj


def iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    """Stream dict records from a .jsonl or .jsonl.gz file safely preserving \\u2028/\\u2029."""
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            yield from _iter_jsonl_stream(fh, source_label=str(path))
    else:
        with path.open("r", encoding="utf-8") as fh:
            yield from _iter_jsonl_stream(fh, source_label=str(path))


def _canonicalize_arxiv(raw_val: str) -> str | None:
    cleaned = _ARXIV_PREFIX_RE.sub("", raw_val.strip())
    if cleaned.lower().endswith(".pdf"):
        cleaned = cleaned[:-4]
    cleaned = _ARXIV_VERSION_RE.sub("", cleaned).strip().lower()
    return cleaned or None


def _canonicalize_doi(raw_val: str) -> str | None:
    cleaned = _DOI_PREFIX_RE.sub("", raw_val.strip()).strip().lower()
    return cleaned or None


def _canonicalize_openalex(raw_val: str) -> str | None:
    cleaned = _OPENALEX_PREFIX_RE.sub("", raw_val.strip()).strip().rstrip("/").lower()
    return cleaned or None


def _canonicalize_pmcid(raw_val: str) -> str | None:
    cleaned = _PMC_PREFIX_RE.sub("", raw_val.strip()).strip().rstrip("/").lower()
    return cleaned or None


def _canonicalize_pmid(raw_val: str) -> str | None:
    cleaned = _PMID_PREFIX_RE.sub("", raw_val.strip()).strip().rstrip("/").lower()
    return cleaned or None


def _extract_keys_from_field(field_name: str, raw_val: Any) -> set[str]:
    if raw_val is None or isinstance(raw_val, bool):
        return set()
    if isinstance(raw_val, int):
        val = str(raw_val)
    elif isinstance(raw_val, str):
        val = unicodedata.normalize("NFKC", raw_val).strip()
    else:
        return set()

    if not val:
        return set()

    lowered = val.lower()
    keys: set[str] = set()

    if field_name == "arxiv_id":
        canon = _canonicalize_arxiv(val)
        if canon:
            keys.add(f"arxiv:{canon}")
        return keys

    if field_name in ("doi", "source_doi"):
        canon = _canonicalize_doi(val)
        if canon:
            keys.add(f"doi:{canon}")
        return keys

    if field_name in ("openalex_id", "work_id"):
        canon = _canonicalize_openalex(val)
        if canon:
            keys.add(f"openalex:{canon}")
            if not _OPENALEX_WORK_RE.match(canon) and not canon.isdigit():
                keys.add(f"generic_id:{canon}")
        return keys

    if field_name == "pmcid":
        canon = _canonicalize_pmcid(val)
        if canon:
            keys.add(f"pmcid:{canon}")
        return keys

    if field_name == "pmid":
        canon = _canonicalize_pmid(val)
        if canon:
            keys.add(f"pmid:{canon}")
        return keys

    # Generic identifier columns: detect typed IDs embedded inside id/paper_id/doc_id/source_id/group_id.
    arxiv_candidate = _canonicalize_arxiv(val)
    if arxiv_candidate and (
        _ARXIV_PREFIX_RE.match(val) is not None or _ARXIV_NEW_OR_OLD_RE.match(arxiv_candidate)
    ):
        keys.add(f"arxiv:{arxiv_candidate}")

    doi_candidate = _canonicalize_doi(val)
    if doi_candidate and doi_candidate.startswith("10.") and "/" in doi_candidate:
        keys.add(f"doi:{doi_candidate}")

    oa_candidate = _canonicalize_openalex(val)
    if oa_candidate and _OPENALEX_WORK_RE.match(oa_candidate):
        keys.add(f"openalex:{oa_candidate}")

    pmc_candidate = _canonicalize_pmcid(val)
    if pmc_candidate and _PMC_ID_RE.match(pmc_candidate):
        keys.add(f"pmcid:{pmc_candidate}")

    if not lowered.isdigit():
        keys.add(f"{field_name}:{lowered}")
    if field_name in ("id", "paper_id", "doc_id", "source_id") and not lowered.isdigit():
        keys.add(f"generic_id:{lowered}")

    return keys


def extract_paper_keys(record: Mapping[str, Any] | None) -> set[str]:
    """Extract canonicalized paper/work identity keys from a record."""
    if not record:
        return set()
    keys: set[str] = set()
    for field_name in PAPER_ID_FIELDS:
        if field_name in record:
            keys.update(_extract_keys_from_field(field_name, record[field_name]))
    return keys


# Pure training split files produced by prepare.py inside splits/ (never held-out eval/val splits).
_NON_EVAL_TRAIN_SPLIT_FILENAMES: frozenset[str] = frozenset(
    {
        "sft_train.jsonl",
        "sft_train.jsonl.gz",
        "sft_synthetic.jsonl",
        "sft_synthetic.jsonl.gz",
        "rl_train.jsonl",
        "rl_train.jsonl.gz",
    }
)


def _is_jsonl_member_name(name: str) -> bool:
    base = Path(name).name.lower()
    if base in _NON_EVAL_TRAIN_SPLIT_FILENAMES:
        return False
    return base.endswith(".jsonl") or base.endswith(".jsonl.gz")


def _iter_eval_records(eval_bundle_or_dir: Path) -> tuple[list[str], Iterator[dict[str, Any]]]:
    """Locate and yield all records from eval splits (tar archive or directory)."""
    if not eval_bundle_or_dir.exists():
        raise FileNotFoundError(f"Evaluation bundle or directory not found: {eval_bundle_or_dir}")

    if eval_bundle_or_dir.is_file():
        scanned_files: list[str] = []

        def _gen_from_tar() -> Iterator[dict[str, Any]]:
            with tarfile.open(eval_bundle_or_dir, mode="r:*") as tf:
                split_members = [
                    m
                    for m in tf.getmembers()
                    if m.isfile()
                    and _is_jsonl_member_name(m.name)
                    and "splits" in Path(m.name).parts
                ]
                split_members.sort(key=lambda m: m.name)
                if not split_members:
                    raise ValueError(
                        f"No splits/*.jsonl(.gz) files found inside archive {eval_bundle_or_dir}"
                    )
                for member in split_members:
                    scanned_files.append(member.name)
                    raw_fh = tf.extractfile(member)
                    if raw_fh is None:
                        continue
                    if member.name.lower().endswith(".gz"):
                        with gzip.GzipFile(fileobj=raw_fh, mode="rb") as gz_fh:
                            with io.TextIOWrapper(gz_fh, encoding="utf-8") as text_fh:
                                yield from _iter_jsonl_stream(text_fh, source_label=member.name)
                    else:
                        with io.TextIOWrapper(raw_fh, encoding="utf-8") as text_fh:
                            yield from _iter_jsonl_stream(text_fh, source_label=member.name)

        return scanned_files, _gen_from_tar()

    splits_root = eval_bundle_or_dir / "splits"
    search_dir = splits_root if splits_root.is_dir() else eval_bundle_or_dir
    files = sorted(
        p
        for p in search_dir.rglob("*")
        if p.is_file() and _is_jsonl_member_name(p.name)
    )
    if not files:
        raise ValueError(f"No .jsonl or .jsonl.gz split files found in {search_dir}")
    scanned_files = [str(p) for p in files]

    def _gen_from_dir() -> Iterator[dict[str, Any]]:
        for path in files:
            yield from iter_jsonl(path)

    return scanned_files, _gen_from_dir()


def _extract_benchmark_statements(row: Mapping[str, Any]) -> list[str]:
    stmts: list[str] = []
    for col in _BENCHMARK_LIST_TEXT_FIELDS:
        vals = row.get(col)
        if isinstance(vals, (list, tuple)):
            for item in vals:
                if isinstance(item, str) and item.strip():
                    stmts.append(item)
    for col in _BENCHMARK_SCALAR_TEXT_FIELDS:
        val = row.get(col)
        if isinstance(val, str) and val.strip():
            stmts.append(val)
    details = row.get("predicted_details")
    if isinstance(details, (list, tuple)):
        for item in details:
            if isinstance(item, Mapping):
                st = item.get("statement")
                if isinstance(st, str) and st.strip():
                    stmts.append(st)
    return stmts


@dataclass
class LeakageGuard:
    """Enforces zero statement-SHA256 and zero paper-key overlap against eval + benchmark data."""

    forbidden_stmt_sha256: set[str] = field(default_factory=set)
    forbidden_paper_keys: set[str] = field(default_factory=set)
    eval_files_scanned: list[str] = field(default_factory=list)
    eval_rows_scanned: int = 0
    benchmark_files_scanned: list[str] = field(default_factory=list)
    benchmark_rows_scanned: int = 0
    benchmark_statements_scanned: int = 0

    def add_forbidden_statement(self, text: str | None) -> None:
        if not isinstance(text, str):
            return
        norm = normalize_statement(text)
        if norm:
            self.forbidden_stmt_sha256.add(hashlib.sha256(norm.encode("utf-8")).hexdigest())

    def add_forbidden_record(self, record: Mapping[str, Any]) -> None:
        self.forbidden_paper_keys.update(extract_paper_keys(record))
        for field_name in _EVAL_TEXT_FIELDS:
            val = record.get(field_name)
            if isinstance(val, str):
                self.add_forbidden_statement(val)

    @classmethod
    def from_eval_and_benchmark(
        cls,
        eval_bundle_or_dir: Path,
        benchmark_parquet: Path | Iterable[Path] | None = None,
    ) -> LeakageGuard:
        """Scan all eval splits and benchmark Parquet shard(s) into a hard LeakageGuard."""
        guard = cls()

        scanned_eval_files, eval_iter = _iter_eval_records(Path(eval_bundle_or_dir))
        for rec in eval_iter:
            guard.eval_rows_scanned += 1
            guard.add_forbidden_record(rec)
        guard.eval_files_scanned = list(scanned_eval_files)

        parquet_paths: list[Path] = []
        if benchmark_parquet is not None:
            if isinstance(benchmark_parquet, (str, Path)):
                p = Path(benchmark_parquet)
                if p.is_dir():
                    parquet_paths.extend(sorted(p.glob("*.parquet")))
                else:
                    parquet_paths.append(p)
            else:
                parquet_paths.extend(Path(p) for p in benchmark_parquet)

        for pq_path in parquet_paths:
            if not pq_path.is_file():
                raise FileNotFoundError(f"Benchmark parquet file not found: {pq_path}")
            guard.benchmark_files_scanned.append(str(pq_path))
            pf = pq.ParquetFile(pq_path)
            wanted_cols = set(PAPER_ID_FIELDS) | set(_BENCHMARK_LIST_TEXT_FIELDS) | set(
                _BENCHMARK_SCALAR_TEXT_FIELDS
            ) | {"predicted_details"}
            present_cols = [name for name in pf.schema_arrow.names if name in wanted_cols]
            for batch in pf.iter_batches(batch_size=4096, columns=present_cols or None):
                for row in batch.to_pylist():
                    guard.benchmark_rows_scanned += 1
                    guard.forbidden_paper_keys.update(extract_paper_keys(row))
                    stmts = _extract_benchmark_statements(row)
                    guard.benchmark_statements_scanned += len(stmts)
                    for stmt in stmts:
                        guard.add_forbidden_statement(stmt)

        return guard

    def is_allowed(
        self,
        statement: str,
        metadata: Mapping[str, Any] | None = None,
    ) -> tuple[bool, str | None]:
        """Return (True, None) if clean, else (False, rejection_reason)."""
        if not isinstance(statement, str) or not normalize_statement(statement):
            return False, "empty_statement"

        digest = statement_sha256(statement)
        if digest in self.forbidden_stmt_sha256:
            return False, "stmt_sha256_overlap"

        if metadata is not None:
            for aux_field in ("original", "funding_statement"):
                aux_val = metadata.get(aux_field)
                if isinstance(aux_val, str) and normalize_statement(aux_val):
                    if statement_sha256(aux_val) in self.forbidden_stmt_sha256:
                        return False, "stmt_sha256_overlap"

            keys = extract_paper_keys(metadata)
            if keys and (keys & self.forbidden_paper_keys):
                return False, "paper_key_overlap"

        return True, None

    def assert_dataset_clean(
        self,
        records: Iterable[Mapping[str, Any]],
    ) -> dict[str, int]:
        """Raise RuntimeError immediately on any single overlap; return clean audit counts."""
        checked = 0
        for idx, rec in enumerate(records):
            checked += 1
            stmt = (
                rec.get("statement")
                if isinstance(rec.get("statement"), str)
                else rec.get("funding_statement")
                if isinstance(rec.get("funding_statement"), str)
                else rec.get("text")
                if isinstance(rec.get("text"), str)
                else ""
            )
            allowed, reason = self.is_allowed(stmt, rec)
            if not allowed:
                raise RuntimeError(
                    f"LeakageGuard violation at record index {idx}: reason={reason!r} "
                    f"(paper_keys={sorted(extract_paper_keys(rec))[:5]})"
                )
        return {
            "checked_records": checked,
            "stmt_sha256_overlaps": 0,
            "paper_key_overlaps": 0,
            "empty_statements": 0,
            "eval_rows_scanned": self.eval_rows_scanned,
            "benchmark_rows_scanned": self.benchmark_rows_scanned,
            "benchmark_statements_scanned": self.benchmark_statements_scanned,
            "forbidden_stmt_sha256_count": len(self.forbidden_stmt_sha256),
            "forbidden_paper_key_count": len(self.forbidden_paper_keys),
        }

    def summary(self) -> dict[str, Any]:
        return {
            "eval_files_scanned": list(self.eval_files_scanned),
            "eval_rows_scanned": self.eval_rows_scanned,
            "benchmark_files_scanned": list(self.benchmark_files_scanned),
            "benchmark_rows_scanned": self.benchmark_rows_scanned,
            "benchmark_statements_scanned": self.benchmark_statements_scanned,
            "forbidden_stmt_sha256_count": len(self.forbidden_stmt_sha256),
            "forbidden_paper_key_count": len(self.forbidden_paper_keys),
        }
