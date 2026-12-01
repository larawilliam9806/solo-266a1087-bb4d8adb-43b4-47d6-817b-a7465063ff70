"""Streaming conversion of a 4-rank checkpoint into 1-3 target ranks.

Rows are redistributed purely by *global row number*: every row keeps its
index, weights and momentum are copied together, and the target shards tile
``[0, total_rows)`` contiguously.  When ``total_rows`` does not divide
evenly, the remainder rows are handed to the lowest-numbered target ranks
first.

Memory contract (source inspection -> output verification):

* Source shards are memory mapped; the mappings are not buffered rows.
* Every materialised array -- validation windows, copy windows, and the
  final output verification -- holds at most ``CONVERT_BUFFER_ROWS`` rows of
  one array (weights or momentum), i.e. at most 256 rows per array.
* :class:`ConversionStats.peak_buffered_rows` reports the largest window the
  job actually used, including both validation phases, and is meaningful
  even when the job fails.
"""

from __future__ import annotations

import io
import os
import shutil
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


class PeakBufferTracker:
    """Remembers the largest materialised window seen anywhere in the job."""

    def __init__(self, cap_rows: int):
        self.cap_rows = cap_rows
        self.peak = 0

    def record(self, rows: int) -> None:
        if rows > self.cap_rows:
            # Defensive: every call site bounds its windows already.
            raise ConversionError(
                f"internal buffer limit exceeded: {rows} > {self.cap_rows} rows"
            )
        if rows > self.peak:
            self.peak = rows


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
    # Largest window actually materialised, including source validation and
    # the output self-check.  Populated even when the job later fails.
    peak_buffered_rows: int = 0
    dest_directory: str = ""
    rows_copied: int = 0
    succeeded: bool = False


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
    peak_cb: Optional[Callable[[int], None]] = None,
) -> ConversionStats:
    """Convert the checkpoint of ``step`` into ``target_ranks`` shards.

    Raises :class:`cp.CheckpointError` (missing rows / overlap / step-label
    mismatch / truncated or CRC-bad member) or :class:`ConversionError` for
    bad parameters.  On any failure the whole destination directory is
    removed, so no partial result is ever downloadable.

    From source inspection through output verification, no more than
    ``buffer_rows`` rows of a single weights/momentum array are buffered at
    once (memory-mapped source pages excluded).  ``peak_cb`` (if given) is
    called with the running peak after every materialised window.
    """
    if buffer_rows <= 0:
        raise ConversionError("buffer_rows must be positive")
    tracker = PeakBufferTracker(buffer_rows)

    def observe(rows: int) -> None:
        tracker.record(rows)
        if peak_cb is not None:
            peak_cb(tracker.peak)

    src_dir = cp.step_directory(root, step)
    # Full streaming validation first: CRC of every member, every row scanned
    # in <= buffer_rows windows, with mmap readers handed back for reuse.
    info, opened = cp.open_validated(
        src_dir, expected_step=step, buffer_rows=buffer_rows, peak_cb=observe
    )
    try:
        if info.n_shards != SOURCE_RANKS:
            raise ConversionError(
                f"source checkpoint has {info.n_shards} shards, this tool handles {SOURCE_RANKS}"
            )
        plans = plan_partition(info.total_rows, target_ranks)
        dtype = np.dtype(info.dtype)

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
        # Index mirrors info.shards (ranks 0..n-1); reuse the validation
        # mappings instead of extracting the source members a second time.
        readers: List[Tuple[NpyStreamReader, NpyStreamReader]] = [
            (dict(o.readers)[cp.WEIGHTS_KEY], dict(o.readers)[cp.MOMENTUM_KEY])
            for o in opened
        ]
        os.makedirs(dest_directory, exist_ok=True)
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
                        # Materialise at most (end-row) rows of one array at
                        # a time.  A window spanning two source shards is
                        # split at the boundary, so each read stays in cap.
                        cursor = row
                        while cursor < end:
                            shard_idx, local_start = cp.locate_row(info.shards, cursor)
                            shard = info.shards[shard_idx]
                            shard_end = shard.start_row + shard.n_rows
                            local_end = min(
                                local_start + (end - cursor),
                                shard_end - shard.start_row,
                            )
                            w_reader, m_reader = readers[shard_idx]
                            w_window = w_reader.read_rows(local_start, local_end)
                            observe(w_window.shape[0])
                            w_writer.write_rows(w_window)
                            m_window = m_reader.read_rows(local_start, local_end)
                            observe(m_window.shape[0])
                            m_writer.write_rows(m_window)
                            cursor += local_end - local_start
                        stats.peak_buffered_rows = tracker.peak
                        window_rows = end - row
                        row = end
                        rows_done += window_rows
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
                "peak_buffered_rows": tracker.peak,
                "partition": [
                    {"rank": p.rank, "start_row": p.start_row, "end_row": p.end_row}
                    for p in plans
                ],
            },
        }
        cp.write_manifest(dest_directory, manifest)

        # Self-check: the freshly written set must pass the same streaming
        # validator (full CRC + row coverage + every row scanned in windows),
        # again never exceeding the per-array buffer cap.
        cp.load_and_validate(
            dest_directory, expected_step=step, buffer_rows=buffer_rows, peak_cb=observe
        )
        stats.peak_buffered_rows = tracker.peak
        stats.succeeded = True
        return stats
    except BaseException:
        # Roll back the whole job directory so nothing partial is downloadable.
        shutil.rmtree(dest_directory, ignore_errors=True)
        raise
    finally:
        for opened_shard in opened:
            opened_shard.close()
