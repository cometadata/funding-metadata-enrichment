"""Streaming Parquet I/O and crash-safe atomic windowed compaction."""

from __future__ import annotations

from contextlib import AbstractContextManager
from dataclasses import dataclass
import os
from pathlib import Path
import re
from typing import Any, Iterator, Sequence

import pyarrow as pa
import pyarrow.parquet as pq

_PART_FILE_RE = re.compile(r"^part-(\d+)\.parquet$")
_MAX_COMPACTED_PART_SEQ_KEY = b"funding_extractor.max_compacted_part_seq"


@dataclass(frozen=True, slots=True)
class ResumeState:
    """Idempotent recovery state discovered from output_path and its committed .parts/ files."""

    completed_keys: frozenset[tuple[Any, ...]]
    next_part_seq: int
    existing_parts: tuple[Path, ...]
    output_exists: bool


def parts_dir_for(output_path: str | Path) -> Path:
    """Return sibling checkpoint directory <output_path>.parts."""
    out = Path(output_path)
    return out.with_name(out.name + ".parts")


def _compact_tmp_for(output_path: Path) -> Path:
    return output_path.with_name(output_path.name + ".compact.tmp")


def _fsync_dir(directory: Path) -> None:
    try:
        dir_fd = os.open(str(directory), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(dir_fd)
    except OSError:
        pass
    finally:
        os.close(dir_fd)


def _list_committed_parts(parts_dir: Path) -> list[tuple[int, Path]]:
    if not parts_dir.is_dir():
        return []
    found: list[tuple[int, Path]] = []
    for entry in parts_dir.iterdir():
        if not entry.is_file():
            continue
        match = _PART_FILE_RE.match(entry.name)
        if match is not None:
            found.append((int(match.group(1)), entry))
    found.sort(key=lambda item: item[0])
    return found


def _cleanup_orphan_tmps(output_path: Path, parts_dir: Path) -> None:
    compact_tmp = _compact_tmp_for(output_path)
    if compact_tmp.is_file():
        compact_tmp.unlink(missing_ok=True)
    if parts_dir.is_dir():
        for entry in parts_dir.iterdir():
            if entry.is_file() and entry.name.endswith(".tmp"):
                entry.unlink(missing_ok=True)


def _schema_with_max_compacted_seq(schema: pa.Schema, max_seq: int) -> pa.Schema:
    metadata = dict(schema.metadata or {})
    metadata[_MAX_COMPACTED_PART_SEQ_KEY] = str(max_seq).encode("ascii")
    return schema.with_metadata(metadata)


def _read_max_compacted_part_seq(path: Path) -> int | None:
    try:
        pf = pq.ParquetFile(str(path))
        meta = pf.schema_arrow.metadata
    except pa.ArrowInvalid as exc:
        raise pa.ArrowInvalid(
            f"Corrupt or truncated Parquet file {path}: {exc}"
        ) from exc
    if not meta or _MAX_COMPACTED_PART_SEQ_KEY not in meta:
        return None
    raw = meta[_MAX_COMPACTED_PART_SEQ_KEY]
    try:
        return int(raw.decode("ascii"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise ValueError(
            f"Invalid {_MAX_COMPACTED_PART_SEQ_KEY.decode('ascii')} metadata in {path}: {raw!r}"
        ) from exc


def _validate_parquet_schema(path: Path, expected_schema: pa.Schema) -> None:
    try:
        pf = pq.ParquetFile(str(path))
        actual = pf.schema_arrow
    except pa.ArrowInvalid as exc:
        raise pa.ArrowInvalid(
            f"Corrupt or truncated Parquet file {path}: {exc}"
        ) from exc

    actual_names = set(actual.names)
    missing = [name for name in expected_schema.names if name not in actual_names]
    if missing:
        raise ValueError(
            f"Existing Parquet file {path} is missing required output columns: {missing}"
        )

    reordered = pa.schema([actual.field(name) for name in expected_schema.names])
    try:
        pa.Table.from_pylist([], schema=reordered).cast(expected_schema)
    except (pa.ArrowInvalid, pa.ArrowNotImplementedError, ValueError, TypeError) as exc:
        raise ValueError(
            f"Existing Parquet file {path} has incompatible schema for compaction: {exc}"
        ) from exc


def _remove_parts_dir(parts_dir: Path) -> None:
    if not parts_dir.exists():
        return
    try:
        parts_dir.rmdir()
    except FileNotFoundError:
        return


def _has_nonempty_text_value(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return len(value) > 0
    if isinstance(value, Sequence):
        for elem in value:
            if elem is None:
                continue
            if not isinstance(elem, str):
                return True
            if len(elem) > 0:
                return True
        return False
    return bool(value)


def _scan_keys_from_parquet(path: Path, key_fields: Sequence[str], out: set[tuple[Any, ...]]) -> None:
    cols_list = list(key_fields)
    try:
        pf = pq.ParquetFile(str(path))
        for batch in pf.iter_batches(columns=cols_list):
            cols = [batch.column(name).to_pylist() for name in cols_list]
            for tup in zip(*cols):
                out.add(tuple(tup))
    except pa.ArrowInvalid as exc:
        raise pa.ArrowInvalid(
            f"Corrupt or truncated Parquet file {path}: {exc}"
        ) from exc


def iter_input_rows(
    path: str | Path,
    *,
    text_field: str = "predicted_statements",
) -> Iterator[dict[str, Any]]:
    """Yield input rows as dicts, filtering rows where text_field is empty or null."""
    pf = pq.ParquetFile(str(path))
    for batch in pf.iter_batches():
        for row in batch.to_pylist():
            if not _has_nonempty_text_value(row.get(text_field)):
                continue
            yield row


class ExtractionWriter(AbstractContextManager):
    """Streaming Parquet writer that flushes a row group every N rows."""

    def __init__(
        self,
        path: str | Path,
        *,
        schema: pa.Schema,
        write_batch_size: int = 256,
    ) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._schema = schema
        self._batch_size = write_batch_size
        self._buffer: list[dict[str, Any]] = []
        self._writer: pq.ParquetWriter | None = None

    def __enter__(self) -> ExtractionWriter:
        self._writer = pq.ParquetWriter(self._path, self._schema)
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._flush()
        if self._writer is not None:
            self._writer.close()
            self._writer = None

    def write(self, row: dict[str, Any]) -> None:
        self._buffer.append(row)
        if len(self._buffer) >= self._batch_size:
            self._flush()

    def _flush(self) -> None:
        if not self._buffer or self._writer is None:
            return
        table = pa.Table.from_pylist(self._buffer, schema=self._schema)
        self._writer.write_table(table)
        self._buffer.clear()


def already_processed_keys(
    path: str | Path,
    *,
    key_fields: Sequence[str],
) -> set[tuple[Any, ...]]:
    """Return composite keys already committed to path or its .parts/part-*.parquet files."""
    out = Path(path)
    parts_dir = parts_dir_for(out)
    keys: set[tuple[Any, ...]] = set()
    max_compacted: int | None = None

    if out.exists():
        max_compacted = _read_max_compacted_part_seq(out)
        _scan_keys_from_parquet(out, key_fields, keys)

    for seq, part_path in _list_committed_parts(parts_dir):
        if max_compacted is not None and seq <= max_compacted:
            continue
        _scan_keys_from_parquet(part_path, key_fields, keys)

    return keys


def discover_resume_state(
    output_path: str | Path,
    *,
    key_fields: Sequence[str],
    expected_schema: pa.Schema | None = None,
) -> ResumeState:
    """Scan output_path and committed .parts/part-*.parquet files, removing orphan .tmp files."""
    out = Path(output_path)
    parts_dir = parts_dir_for(out)
    _cleanup_orphan_tmps(out, parts_dir)

    completed_keys: set[tuple[Any, ...]] = set()
    output_exists = out.exists()
    max_compacted: int | None = None
    if output_exists:
        if expected_schema is not None:
            _validate_parquet_schema(out, expected_schema)
        max_compacted = _read_max_compacted_part_seq(out)
        _scan_keys_from_parquet(out, key_fields, completed_keys)

    raw_committed = _list_committed_parts(parts_dir)
    committed: list[tuple[int, Path]] = []
    stale_parts: list[Path] = []
    for seq, part_path in raw_committed:
        if max_compacted is not None and seq <= max_compacted:
            stale_parts.append(part_path)
        else:
            committed.append((seq, part_path))

    for stale_path in stale_parts:
        stale_path.unlink(missing_ok=True)
    if stale_parts:
        _fsync_dir(parts_dir)

    for _, part_path in committed:
        if expected_schema is not None:
            _validate_parquet_schema(part_path, expected_schema)
        _scan_keys_from_parquet(part_path, key_fields, completed_keys)

    last_remaining = committed[-1][0] if committed else -1
    if max_compacted is not None:
        next_part_seq = max(max_compacted + 1, last_remaining + 1)
    else:
        next_part_seq = last_remaining + 1
    existing_parts = tuple(part_path for _, part_path in committed)

    return ResumeState(
        completed_keys=frozenset(completed_keys),
        next_part_seq=next_part_seq,
        existing_parts=existing_parts,
        output_exists=output_exists,
    )


class WindowedParquetSink:
    """Crash-safe atomic part-file sink with O(row-group) streaming compaction."""

    def __init__(
        self,
        output_path: str | Path,
        *,
        schema: pa.Schema,
        start_part_seq: int = 0,
        compression: str = "zstd",
        row_group_size: int | None = None,
    ) -> None:
        if start_part_seq < 0:
            raise ValueError("start_part_seq must be non-negative")
        if row_group_size is not None and row_group_size <= 0:
            raise ValueError("row_group_size must be positive or None")
        self._output_path = Path(output_path)
        self._parts_dir = parts_dir_for(self._output_path)
        self._schema = schema
        self._next_part_seq = start_part_seq
        self._compression = compression
        self._row_group_size = row_group_size

    @property
    def output_path(self) -> Path:
        return self._output_path

    @property
    def parts_dir(self) -> Path:
        return self._parts_dir

    @property
    def next_part_seq(self) -> int:
        return self._next_part_seq

    def commit_window(self, part_seq: int, rows: Sequence[dict[str, Any]]) -> Path | None:
        """Write one closed, fsynced part file atomically via os.replace."""
        if part_seq < 0:
            raise ValueError("part_seq must be non-negative")
        if not rows:
            return None

        self._parts_dir.mkdir(parents=True, exist_ok=True)
        final_path = self._parts_dir / f"part-{part_seq:06d}.parquet"
        tmp_path = self._parts_dir / f"part-{part_seq:06d}.parquet.tmp"

        part_schema = _schema_with_max_compacted_seq(self._schema, part_seq)
        table = pa.Table.from_pylist(list(rows), schema=part_schema)
        try:
            with open(tmp_path, "wb") as fh:
                pq.write_table(
                    table,
                    fh,
                    compression=self._compression,
                    row_group_size=self._row_group_size,
                )
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, final_path)
            _fsync_dir(self._parts_dir)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise

        self._next_part_seq = max(self._next_part_seq, part_seq + 1)
        return final_path

    def finalize(self) -> Path:
        """Compact existing output_path and sorted committed parts into output_path atomically."""
        _cleanup_orphan_tmps(self._output_path, self._parts_dir)
        output_exists = self._output_path.exists()
        max_compacted = (
            _read_max_compacted_part_seq(self._output_path) if output_exists else None
        )

        raw_committed = _list_committed_parts(self._parts_dir)
        committed: list[tuple[int, Path]] = []
        stale_parts: list[Path] = []
        for seq, part_path in raw_committed:
            if max_compacted is not None and seq <= max_compacted:
                stale_parts.append(part_path)
            else:
                committed.append((seq, part_path))

        for stale_path in stale_parts:
            stale_path.unlink(missing_ok=True)
        if stale_parts:
            _fsync_dir(self._parts_dir)

        if not committed:
            if output_exists:
                _remove_parts_dir(self._parts_dir)
                return self._output_path

            self._output_path.parent.mkdir(parents=True, exist_ok=True)
            compact_tmp = _compact_tmp_for(self._output_path)
            empty_table = pa.Table.from_pylist([], schema=self._schema)
            try:
                with open(compact_tmp, "wb") as fh:
                    pq.write_table(empty_table, fh, compression=self._compression)
                    fh.flush()
                    os.fsync(fh.fileno())
                os.replace(compact_tmp, self._output_path)
                _fsync_dir(self._output_path.parent)
            except BaseException:
                compact_tmp.unlink(missing_ok=True)
                raise
            _remove_parts_dir(self._parts_dir)
            return self._output_path

        if not output_exists and len(committed) == 1:
            part_seq, part_path = committed[0]
            if _read_max_compacted_part_seq(part_path) == part_seq:
                self._output_path.parent.mkdir(parents=True, exist_ok=True)
                os.replace(part_path, self._output_path)
                _fsync_dir(self._output_path.parent)
                _fsync_dir(self._parts_dir)
                _remove_parts_dir(self._parts_dir)
                return self._output_path

        new_max_seq = max(seq for seq, _ in committed)
        if max_compacted is not None:
            new_max_seq = max(max_compacted, new_max_seq)
        target_schema = _schema_with_max_compacted_seq(self._schema, new_max_seq)

        self._output_path.parent.mkdir(parents=True, exist_ok=True)
        compact_tmp = _compact_tmp_for(self._output_path)
        sources: list[Path] = (
            ([self._output_path] if output_exists else [])
            + [part_path for _, part_path in committed]
        )

        try:
            with open(compact_tmp, "wb") as fh:
                with pq.ParquetWriter(
                    fh,
                    target_schema,
                    compression=self._compression,
                ) as writer:
                    for src in sources:
                        pf = pq.ParquetFile(str(src))
                        for rg_idx in range(pf.num_row_groups):
                            rg_table = pf.read_row_group(rg_idx)
                            if rg_table.column_names != target_schema.names:
                                rg_table = rg_table.select(target_schema.names)
                            if not rg_table.schema.equals(target_schema, check_metadata=True):
                                rg_table = rg_table.cast(target_schema)
                            writer.write_table(rg_table)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(compact_tmp, self._output_path)
            _fsync_dir(self._output_path.parent)
        except BaseException:
            compact_tmp.unlink(missing_ok=True)
            raise

        for _, part_path in committed:
            part_path.unlink()
        _fsync_dir(self._parts_dir)
        _remove_parts_dir(self._parts_dir)
        return self._output_path
