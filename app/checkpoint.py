"""On-disk checkpoint layout, manifest handling and integrity checks.

Directory layout::

    <root>/
      step_<step>/
        manifest.json          # total_rows, rows_per_shard hint, dtype, n_cols ...
        shard_<rank>.npz       # weights (2-D) + momentum (2-D) + step + start_row
      conversions/
        job_<id>/
          manifest.json
          shard_<rank>.npz

A *complete* step is a directory containing a ``manifest.json`` (shards are
written first and the manifest last, so an interrupted save is never listed).
Damaged shards of a listed step are not hidden: selecting it makes the
conversion fail loudly with an integrity error instead of silently skipping.
"""

from __future__ import annotations

import bisect
import json
import os
import re
import tempfile
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

SHARD_PREFIX = "shard_"
SHARD_SUFFIX = ".npz"
STEP_DIR_PREFIX = "step_"
MANIFEST_NAME = "manifest.json"
CONVERSIONS_DIRNAME = "conversions"

WEIGHTS_KEY = "weights"
MOMENTUM_KEY = "momentum"
STEP_KEY = "step"
START_ROW_KEY = "start_row"


class CheckpointError(Exception):
    """Raised when a checkpoint set is missing, overlapping or mislabelled."""


@dataclass
class ShardInfo:
    rank: int
    path: str
    start_row: int
    n_rows: int
    step: int


@dataclass
class CheckpointInfo:
    step: int
    directory: str
    total_rows: int
    n_shards: int
    n_cols: int
    dtype: str
    shards: List[ShardInfo]

    @property
    def end_row(self) -> int:
        return self.total_rows


def step_directory(root: str, step: int) -> str:
    return os.path.join(root, f"{STEP_DIR_PREFIX}{step}")


def conversions_root(root: str) -> str:
    return os.path.join(root, CONVERSIONS_DIRNAME)


def job_directory(root: str, job_id: str) -> str:
    return os.path.join(conversions_root(root), f"job_{job_id}")


def shard_path(directory: str, rank: int) -> str:
    return os.path.join(directory, f"{SHARD_PREFIX}{rank}{SHARD_SUFFIX}")


def list_complete_steps(root: str) -> List[int]:
    """Return sorted step numbers of fully materialised checkpoints."""
    if not os.path.isdir(root):
        return []
    steps: List[int] = []
    for name in os.listdir(root):
        match = re.fullmatch(rf"{STEP_DIR_PREFIX}(\d+)", name)
        if not match:
            continue
        directory = os.path.join(root, name)
        try:
            _read_manifest(directory)
        except (CheckpointError, OSError, json.JSONDecodeError):
            continue
        # A manifest-bearing directory is a "complete" step even if a shard
        # is later damaged: selection must still offer it so the conversion
        # job can surface the integrity error (and roll back) explicitly.
        steps.append(int(match.group(1)))
    return sorted(steps)


def _read_manifest(directory: str) -> dict:
    path = os.path.join(directory, MANIFEST_NAME)
    if not os.path.isfile(path):
        raise CheckpointError(f"manifest missing in {directory}")
    with open(path, "r", encoding="utf-8") as fh:
        manifest = json.load(fh)
    required = {"step", "total_rows", "n_shards", "n_cols", "dtype"}
    missing = required - manifest.keys()
    if missing:
        raise CheckpointError(f"manifest {path} missing keys: {sorted(missing)}")
    return manifest


def read_manifest(directory: str) -> dict:
    return _read_manifest(directory)


def write_manifest(directory: str, manifest: dict) -> None:
    """Atomically write manifest.json (write-temp + rename)."""
    os.makedirs(directory, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".manifest.", suffix=".tmp", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(manifest, fh, indent=2, sort_keys=True)
            fh.write("\n")
        os.replace(tmp_path, os.path.join(directory, MANIFEST_NAME))
    except BaseException:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


def load_and_validate(directory: str, expected_step: Optional[int] = None) -> CheckpointInfo:
    """Load a checkpoint set and prove its rows tile [0, total_rows) exactly.

    Validates, per shard:
      * the file opens and contains weights + momentum with matching shapes,
      * the embedded step equals the manifest step (and ``expected_step``),
      * shard ranks are 0..n-1 with no gaps,
      * ``start_row`` values form a contiguous, non-overlapping cover of
        ``[0, total_rows)`` with no holes.

    Raises :class:`CheckpointError` on any discrepancy.
    """
    manifest = _read_manifest(directory)
    step = int(manifest["step"])
    if expected_step is not None and step != expected_step:
        raise CheckpointError(
            f"step mismatch: requested {expected_step}, manifest says {step}"
        )
    total_rows = int(manifest["total_rows"])
    n_shards = int(manifest["n_shards"])
    n_cols = int(manifest["n_cols"])
    dtype = str(manifest["dtype"])
    if total_rows <= 0 or n_shards <= 0 or n_cols <= 0:
        raise CheckpointError(f"manifest in {directory} has non-positive dimensions")

    shards: List[ShardInfo] = []
    for rank in range(n_shards):
        path = shard_path(directory, rank)
        if not os.path.isfile(path):
            raise CheckpointError(f"missing shard: {path}")
        try:
            with np.load(path) as data:
                keys = set(data.files)
                for key in (WEIGHTS_KEY, MOMENTUM_KEY, STEP_KEY, START_ROW_KEY):
                    if key not in keys:
                        raise CheckpointError(f"{path}: missing array {key!r}")
                weights = data[WEIGHTS_KEY]
                momentum = data[MOMENTUM_KEY]
                shard_step = int(np.asarray(data[STEP_KEY]).item())
                start_row = int(np.asarray(data[START_ROW_KEY]).item())
        except CheckpointError:
            raise
        except Exception as exc:  # corrupted npz / truncated file ...
            raise CheckpointError(f"{path}: unreadable shard ({exc})") from exc

        if shard_step != step:
            raise CheckpointError(
                f"{path}: step label {shard_step} disagrees with manifest step {step}"
            )
        if weights.ndim != 2 or momentum.ndim != 2:
            raise CheckpointError(f"{path}: weights/momentum must be 2-D")
        if weights.shape != momentum.shape:
            raise CheckpointError(
                f"{path}: weights shape {weights.shape} != momentum shape {momentum.shape}"
            )
        if weights.shape[1] != n_cols:
            raise CheckpointError(
                f"{path}: {weights.shape[1]} columns, manifest says {n_cols}"
            )
        if str(weights.dtype) != dtype or str(momentum.dtype) != dtype:
            raise CheckpointError(
                f"{path}: dtype {weights.dtype}/{momentum.dtype}, manifest says {dtype}"
            )
        if start_row < 0:
            raise CheckpointError(f"{path}: negative start_row {start_row}")
        shards.append(
            ShardInfo(rank=rank, path=path, start_row=start_row, n_rows=weights.shape[0], step=shard_step)
        )

    # Contiguity / overlap / coverage check over global row numbers.
    cursor = 0
    for info in shards:
        if info.start_row != cursor:
            if info.start_row < cursor:
                raise CheckpointError(
                    f"overlapping shard rank {info.rank}: start_row {info.start_row} <= {cursor}"
                )
            raise CheckpointError(
                f"missing rows [{cursor}, {info.start_row}) before shard rank {info.rank}"
            )
        if info.n_rows <= 0:
            raise CheckpointError(f"shard rank {info.rank} contains no rows")
        cursor += info.n_rows
    if cursor != total_rows:
        raise CheckpointError(
            f"row coverage mismatch: shards cover {cursor} rows, manifest total {total_rows}"
        )

    return CheckpointInfo(
        step=step,
        directory=directory,
        total_rows=total_rows,
        n_shards=n_shards,
        n_cols=n_cols,
        dtype=dtype,
        shards=shards,
    )


def save_shard(
    directory: str,
    rank: int,
    weights: np.ndarray,
    momentum: np.ndarray,
    step: int,
    start_row: int,
) -> str:
    """Write one shard atomically (temp file + rename)."""
    os.makedirs(directory, exist_ok=True)
    final_path = shard_path(directory, rank)
    fd, tmp_path = tempfile.mkstemp(prefix=f".{SHARD_PREFIX}{rank}.", suffix=f".tmp{SHARD_SUFFIX}", dir=directory)
    os.close(fd)
    try:
        np.savez(
            tmp_path,
            weights=np.ascontiguousarray(weights),
            momentum=np.ascontiguousarray(momentum),
            step=np.int64(step),
            start_row=np.int64(start_row),
        )
        os.replace(tmp_path, final_path)
    except BaseException:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise
    return final_path


def locate_row(shards: List[ShardInfo], global_row: int) -> Tuple[int, int]:
    """Return (shard index, local row index) for a global row."""
    starts = [s.start_row for s in shards]
    idx = bisect.bisect_right(starts, global_row) - 1
    if idx < 0 or global_row >= starts[idx] + shards[idx].n_rows:
        raise CheckpointError(f"global row {global_row} not covered by any shard")
    return idx, global_row - starts[idx]
