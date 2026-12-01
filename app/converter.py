"""Streaming conversion of a 4-rank checkpoint into 1-3 target ranks.

Rows are redistributed purely by *global row number*: every row keeps its
index, weights and momentum are copied together, and the target shards tile
``[0, total_rows)`` contiguously.  When ``total_rows`` does not divide
evenly, the remainder rows are handed to the lowest-numbered target ranks
first.

The converter never holds more than ``CONVERT_BUFFER_ROWS`` rows of weights
(plus the matching momentum rows) in memory.  Source shards are memory
mapped; only the current window of at most 256 rows is materialised.
"""

from __future__ import annotations

import io
import os
import tempfile
import zipfile
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

import numpy as np

from . import checkpoint as cp
from .npy_stream import NpyStreamReader, NpyStreamWriter

CONVERT_BUFFER_ROWS = 256
SOURCE_RANKS = 4
MIN_TARGET_RANKS = 1
MAX_TARGET_RANKS = 3


class ConversionError(Exception):
    pass


@dataclass
class TargetShardPlan:
    rank: int
    start_row: int
    end_row: int  # exclusive

    @property
    def n_rows(self) -> int:
        return self.end_row - self.start_row


def plan_partition(total_rows: int, target_ranks: int) -> List[TargetShardPlan]:
    """Split [0, total_rows) into ``target_ranks`` contiguous pieces.

    Base size ``q, remainder r`` -> the first ``r`` ranks get ``q+1`` rows,
    the rest get ``q``.  Ranks are numbered from 0.
    """
    if target_ranks < MIN_TARGET_RANKS or target_ranks > MAX_TARGET_RANKS:
        raise ConversionError(
            f"target rank count must be in [{MIN_TARGET_RANKS}, {MAX_TARGET_RANKS}], got {target_ranks}"
        )
    if total_rows < target_ranks:
        raise ConversionError(
            f"cannot split {total_rows} rows across {target_ranks} ranks (need at least one row each)"
        )
    q, r = divmod(total_rows, target_ranks)
    plans: List[TargetShardPlan] = []
    cursor = 0
    for rank in range(target_ranks):
        size = q + (1 if rank < r else 0)
        plans.append(TargetShardPlan(rank=rank, start_row=cursor, end_row=cursor + size))
        cursor += size
    assert cursor == total_rows
    return plans


@dataclass
class ConversionStats:
    step: int
    source_ranks: int
    target_ranks: int
    total_rows: int
    n_cols: int
    dtype: str
    plans: List[TargetShardPlan]
    peak_buffered_rows: int = 0
    dest_directory: str = ""
    rows_copied: int = 0


def _package_npz(
    out_path: str,
    weights_npy: str,
    momentum_npy: str,
    step: int,
    start_row: int,
) -> None:
    """Bundle two streamed .npy files plus scalar labels into one .npz zip."""
    fd, tmp_zip = tempfile.mkstemp(prefix=".shard.", suffix=".tmp.zip", dir=os.path.dirname(out_path))
    os.close(fd)
    try:
        with zipfile.ZipFile(tmp_zip, mode="w", compression=zipfile.ZIP_STORED) as zf:
            zf.write(weights_npy, arcname=f"{cp.WEIGHTS_KEY}.npy")
            zf.write(momentum_npy, arcname=f"{cp.MOMENTUM_KEY}.npy")
            for name, value in ((cp.STEP_KEY, np.int64(step)), (cp.START_ROW_KEY, np.int64(start_row))):
                buf = io.BytesIO()
                np.save(buf, np.asarray(value))
                zf.writestr(f"{name}.npy", buf.getvalue())
        os.replace(tmp_zip, out_path)
    except BaseException:
        if os.path.exists(tmp_zip):
            os.unlink(tmp_zip)
        raise


def convert(
    root: str,
    step: int,
    target_ranks: int,
    dest_directory: str,
    buffer_rows: int = CONVERT_BUFFER_ROWS,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> ConversionStats:
    """Convert the checkpoint of ``step`` into ``target_ranks`` shards.

    Raises :class:`cp.CheckpointError` (missing rows / overlap / step-label
    mismatch) or :class:`ConversionError` for bad parameters.  On failure the
    destination directory is removed so no partial result is downloadable.
    """
    if buffer_rows <= 0:
        raise ConversionError("buffer_rows must be positive")
    src_dir = cp.step_directory(root, step)
    info = cp.load_and_validate(src_dir, expected_step=step)
    if info.n_shards != SOURCE_RANKS:
        raise ConversionError(
            f"source checkpoint has {info.n_shards} shards, this tool handles {SOURCE_RANKS}"
        )
    plans = plan_partition(info.total_rows, target_ranks)
    dtype = np.dtype(info.dtype)

    os.makedirs(dest_directory, exist_ok=True)
    # Re-open every source shard as an mmap reader: no row data is held yet.
    readers: List[Tuple[NpyStreamReader, NpyStreamReader]] = []
    try:
        for shard in info.shards:
            w_path = _extract_member_tmp(shard.path, f"{cp.WEIGHTS_KEY}.npy")
            m_path = _extract_member_tmp(shard.path, f"{cp.MOMENTUM_KEY}.npy")
            try:
                readers.append((NpyStreamReader(w_path), NpyStreamReader(m_path)))
            except Exception:
                for p in (w_path, m_path):
                    if os.path.exists(p):
                        os.unlink(p)
                raise

        stats = ConversionStats(
            step=step,
            source_ranks=info.n_shards,
            target_ranks=target_ranks,
            total_rows=info.total_rows,
            n_cols=info.n_cols,
            dtype=info.dtype,
            plans=plans,
            dest_directory=dest_directory,
        )
        rows_done = 0
        for plan in plans:
            w_tmp = tempfile.NamedTemporaryFile(
                prefix=f".w{plan.rank}.", suffix=".npy", dir=dest_directory, delete=False
            )
            m_tmp = tempfile.NamedTemporaryFile(
                prefix=f".m{plan.rank}.", suffix=".npy", dir=dest_directory, delete=False
            )
            w_tmp.close()
            m_tmp.close()
            try:
                with open(w_tmp.name, "wb") as wfh, open(m_tmp.name, "wb") as mfh:
                    w_writer = NpyStreamWriter(wfh, (plan.n_rows, info.n_cols), dtype)
                    m_writer = NpyStreamWriter(mfh, (plan.n_rows, info.n_cols), dtype)
                    row = plan.start_row
                    while row < plan.end_row:
                        end = min(row + buffer_rows, plan.end_row)
                        # Materialise at most (end-row) rows.  A window that
                        # spans two source shards is split at the boundary, so
                        # each read still comes straight from the mmap slice.
                        cursor = row
                        while cursor < end:
                            shard_idx, local_start = cp.locate_row(info.shards, cursor)
                            shard_end = info.shards[shard_idx].start_row + info.shards[shard_idx].n_rows
                            local_end = min(local_start + (end - cursor), shard_end - info.shards[shard_idx].start_row)
                            w_reader, m_reader = readers[shard_idx]
                            w_writer.write_rows(w_reader.read_rows(local_start, local_end))
                            m_writer.write_rows(m_reader.read_rows(local_start, local_end))
                            cursor += local_end - local_start
                        held = end - row
                        stats.peak_buffered_rows = max(stats.peak_buffered_rows, held)
                        row = end
                        rows_done += held
                        stats.rows_copied = rows_done
                        if progress_cb is not None:
                            progress_cb(rows_done, info.total_rows)
                    w_writer.close()
                    m_writer.close()
                _package_npz(
                    cp.shard_path(dest_directory, plan.rank),
                    w_tmp.name,
                    m_tmp.name,
                    step,
                    plan.start_row,
                )
            finally:
                for p in (w_tmp.name, m_tmp.name):
                    if os.path.exists(p):
                        os.unlink(p)

        manifest = {
            "step": step,
            "total_rows": info.total_rows,
            "n_shards": target_ranks,
            "n_cols": info.n_cols,
            "dtype": info.dtype,
            "source_ranks": info.n_shards,
            "conversion": {
                "buffer_rows": buffer_rows,
                "peak_buffered_rows": stats.peak_buffered_rows,
                "partition": [
                    {"rank": p.rank, "start_row": p.start_row, "end_row": p.end_row}
                    for p in plans
                ],
            },
        }
        cp.write_manifest(dest_directory, manifest)

        # Self-check: the freshly written set must pass the same validator.
        cp.load_and_validate(dest_directory, expected_step=step)
        return stats
    except BaseException:
        # Roll back any partial output; the job must never look successful.
        for name in os.listdir(dest_directory) if os.path.isdir(dest_directory) else []:
            path = os.path.join(dest_directory, name)
            if os.path.isfile(path) or os.path.islink(path):
                os.unlink(path)
        raise
    finally:
        for reader_pair in readers:
            for reader in reader_pair:
                reader.close()
                if os.path.exists(reader.path):
                    os.unlink(reader.path)


def _extract_member_tmp(npz_path: str, member: str) -> str:
    """Extract one .npy member of an .npz into a temp file (mmap needs a path)."""
    fd, tmp_path = tempfile.mkstemp(prefix=".src.", suffix=".npy")
    os.close(fd)
    try:
        with zipfile.ZipFile(npz_path) as zf:
            with zf.open(member) as src, open(tmp_path, "wb") as dst:
                while True:
                    chunk = src.read(1 << 20)
                    if not chunk:
                        break
                    dst.write(chunk)
        return tmp_path
    except BaseException:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise
