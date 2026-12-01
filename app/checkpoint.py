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
import io
import json
import os
import re
import tempfile
import zipfile
import zlib
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

import numpy as np

from .npy_stream import NpyStreamReader, parse_npy_header_stream

SHARD_PREFIX = "shard_"
SHARD_SUFFIX = ".npz"
STEP_DIR_PREFIX = "step_"
MANIFEST_NAME = "manifest.json"
CONVERSIONS_DIRNAME = "conversions"

WEIGHTS_KEY = "weights"
MOMENTUM_KEY = "momentum"
STEP_KEY = "step"
START_ROW_KEY = "start_row"

# Every materialised array window (validation included) holds at most this
# many rows of one array.  Memory-mapped pages do not count: only rows copied
# out of the mapping are buffered.
VALIDATE_BUFFER_ROWS = 256
_ARRAY_KEYS = (WEIGHTS_KEY, MOMENTUM_KEY)
_ALL_MEMBER_KEYS = (WEIGHTS_KEY, MOMENTUM_KEY, STEP_KEY, START_ROW_KEY)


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


def _check_manifest_dims(manifest: dict, directory: str) -> Tuple[int, int, int, int, str]:
    step = int(manifest["step"])
    total_rows = int(manifest["total_rows"])
    n_shards = int(manifest["n_shards"])
    n_cols = int(manifest["n_cols"])
    dtype = str(manifest["dtype"])
    if total_rows <= 0 or n_shards <= 0 or n_cols <= 0:
        raise CheckpointError(f"manifest in {directory} has non-positive dimensions")
    return step, total_rows, n_shards, n_cols, dtype


def _extract_member_to_tmp(npz_path: str, member: str) -> str:
    """Extract one zip member to a temp file, forcing a full read.

    Reading every byte through :class:`zipfile.ZipExtFile` makes the zip
    layer verify the member CRC-32 (deflate and stored alike) and surface a
    truncated member -- even when the damage is only at the very end of the
    data.  The caller is responsible for unlinking the returned path.
    """
    fd, tmp_path = tempfile.mkstemp(prefix=".shard-member.", suffix=".npy")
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


def _load_scalar_member(npz_path: str, member: str, zf: Optional[zipfile.ZipFile] = None) -> np.ndarray:
    """Read a small scalar .npy member (uses ``zf`` when already open)."""
    if zf is None:
        with zipfile.ZipFile(npz_path) as opened:
            return _load_scalar_member(npz_path, member, opened)
    with zf.open(f"{member}.npy") as src:
        return np.load(io.BytesIO(src.read()))


class _OpenedShard:
    """A validated shard plus its mmap readers and temp files.

    ``close()`` releases the mappings and deletes the extracted members.
    """

    def __init__(
        self,
        info: "ShardInfo",
        readers: List[Tuple[str, NpyStreamReader]],
    ):
        self.info = info
        # (member key, reader) pairs, currently weights + momentum.
        self.readers = readers

    def close(self) -> None:
        for _key, reader in self.readers:
            reader.close()
            if os.path.exists(reader.path):
                os.unlink(reader.path)
        self.readers = []


def _open_and_validate_shards(
    directory: str,
    step: int,
    total_rows: int,
    n_shards: int,
    n_cols: int,
    dtype: str,
    buffer_rows: int = VALIDATE_BUFFER_ROWS,
    peak_cb: Optional[Callable[[int], None]] = None,
) -> List[_OpenedShard]:
    """Validate every shard without ever materialising more than a window.

    Per shard this proves:
      * the zip opens and all four members are present,
      * each member can be extracted end-to-end (CRC-32 checked, truncation
        raised -- including damage confined to the tail),
      * weights/momentum are 2-D C-order .npy arrays of the declared dtype
        and column count with identical shapes, and their *full row range*
        is readable (a truncated .npy fails when its mmap is built),
      * the embedded step label equals the manifest step,
      * the ``start_row`` labels tile ``[0, total_rows)`` with no holes or
        overlaps.

    Only windows of at most ``buffer_rows`` rows of one array are copied out
    of the memory mappings; the mappings themselves are not counted as
    buffered rows.
    """
    if buffer_rows <= 0:
        raise CheckpointError("buffer_rows must be positive")
    opened: List[_OpenedShard] = []
    try:
        shards: List[ShardInfo] = []
        for rank in range(n_shards):
            path = shard_path(directory, rank)
            if not os.path.isfile(path):
                raise CheckpointError(f"missing shard: {path}")
            try:
                with zipfile.ZipFile(path) as zf:
                    names = set(zf.namelist())
                    for key in _ALL_MEMBER_KEYS:
                        if f"{key}.npy" not in names:
                            raise CheckpointError(f"{path}: missing array {key!r}")

                # Full extraction of every member: stored and deflate members
                # are both CRC-checked here, and end truncation is detected.
                tmp_paths = {
                    key: _extract_member_to_tmp(path, f"{key}.npy") for key in _ARRAY_KEYS
                }
                try:
                    shard_step = int(_load_scalar_member(path, STEP_KEY).item())
                    start_row = int(_load_scalar_member(path, START_ROW_KEY).item())

                    readers: List[Tuple[str, NpyStreamReader]] = []
                    shapes: List[Tuple[int, int]] = []
                    try:
                        for key in _ARRAY_KEYS:
                            try:
                                reader = NpyStreamReader(tmp_paths[key])
                            except ValueError as exc:
                                raise CheckpointError(f"{path}: unreadable {key!r} ({exc})") from exc
                            readers.append((key, reader))
                            shapes.append(reader.shape)
                            if str(reader.dtype) != dtype:
                                raise CheckpointError(
                                    f"{path}: {key} dtype {reader.dtype}, manifest says {dtype}"
                                )
                            if reader.shape[1] != n_cols:
                                raise CheckpointError(
                                    f"{path}: {reader.shape[1]} columns, manifest says {n_cols}"
                                )
                    except BaseException:
                        for _key, reader in readers:
                            reader.close()
                        raise
                finally:
                    for tmp_path in tmp_paths.values():
                        # The mmap keeps its own handle; drop our temp name.
                        if os.path.exists(tmp_path):
                            os.unlink(tmp_path)

                weights_shape, momentum_shape = shapes
                if weights_shape != momentum_shape:
                    raise CheckpointError(
                        f"{path}: weights shape {weights_shape} != momentum shape {momentum_shape}"
                    )
                if start_row < 0:
                    raise CheckpointError(f"{path}: negative start_row {start_row}")
                if shard_step != step:
                    raise CheckpointError(
                        f"{path}: step label {shard_step} disagrees with manifest step {step}"
                    )

                # Touch every row of both arrays in bounded windows so a
                # damaged tail cannot escape notice.  At most buffer_rows
                # rows of a single array are resident at any instant.
                for _key, reader in readers:
                    n_rows = reader.n_rows
                    if n_rows <= 0:
                        raise CheckpointError(f"{path}: shard rank {rank} contains no rows")
                    for start in range(0, n_rows, buffer_rows):
                        window = reader.read_rows(start, min(start + buffer_rows, n_rows))
                        if peak_cb is not None:
                            peak_cb(window.shape[0])

                shards.append(
                    ShardInfo(
                        rank=rank,
                        path=path,
                        start_row=start_row,
                        n_rows=weights_shape[0],
                        step=shard_step,
                    )
                )
                opened.append(_OpenedShard(shards[-1], readers))
            except CheckpointError:
                raise
            except (zipfile.BadZipFile, OSError, ValueError, EOFError, zlib.error) as exc:
                raise CheckpointError(f"{path}: unreadable shard ({exc})") from exc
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
            cursor += info.n_rows
        if cursor != total_rows:
            raise CheckpointError(
                f"row coverage mismatch: shards cover {cursor} rows, manifest total {total_rows}"
            )
        return opened
    except BaseException:
        for opened_shard in opened:
            opened_shard.close()
        raise


def open_validated(
    directory: str,
    expected_step: Optional[int] = None,
    buffer_rows: int = VALIDATE_BUFFER_ROWS,
    peak_cb: Optional[Callable[[int], None]] = None,
) -> Tuple[CheckpointInfo, List[_OpenedShard]]:
    """Like :func:`load_and_validate` but keeps the mmap readers open.

    The converter reuses these readers instead of extracting the source
    members a second time.  The caller must close every returned shard.
    """
    manifest = _read_manifest(directory)
    step = int(manifest["step"])
    if expected_step is not None and step != expected_step:
        raise CheckpointError(
            f"step mismatch: requested {expected_step}, manifest says {step}"
        )
    _step, total_rows, n_shards, n_cols, dtype = _check_manifest_dims(manifest, directory)
    opened = _open_and_validate_shards(
        directory, step, total_rows, n_shards, n_cols, dtype,
        buffer_rows=buffer_rows, peak_cb=peak_cb,
    )
    info = CheckpointInfo(
        step=step,
        directory=directory,
        total_rows=total_rows,
        n_shards=n_shards,
        n_cols=n_cols,
        dtype=dtype,
        shards=[o.info for o in opened],
    )
    return info, opened


def load_and_validate(
    directory: str,
    expected_step: Optional[int] = None,
    buffer_rows: int = VALIDATE_BUFFER_ROWS,
    peak_cb: Optional[Callable[[int], None]] = None,
) -> CheckpointInfo:
    """Load a checkpoint set and prove its rows tile [0, total_rows) exactly.

    Streaming variant: array members are memory mapped and scanned in windows
    of at most ``buffer_rows`` rows (per array), so validating even a very
    large shard never materialises the whole weights/momentum array.  Zip CRC
    checks still run over every byte of every member.  ``peak_cb`` (if given)
    is called with the largest window size seen so far.

    Raises :class:`CheckpointError` on any discrepancy.
    """
    manifest = _read_manifest(directory)
    step = int(manifest["step"])
    if expected_step is not None and step != expected_step:
        raise CheckpointError(
            f"step mismatch: requested {expected_step}, manifest says {step}"
        )
    _step, total_rows, n_shards, n_cols, dtype = _check_manifest_dims(manifest, directory)
    opened = _open_and_validate_shards(
        directory, step, total_rows, n_shards, n_cols, dtype,
        buffer_rows=buffer_rows, peak_cb=peak_cb,
    )
    try:
        return CheckpointInfo(
            step=step,
            directory=directory,
            total_rows=total_rows,
            n_shards=n_shards,
            n_cols=n_cols,
            dtype=dtype,
            shards=[o.info for o in opened],
        )
    finally:
        for opened_shard in opened:
            opened_shard.close()


def probe_manifest(directory: str, expected_step: Optional[int] = None) -> CheckpointInfo:
    """Cheap metadata-only view of a checkpoint set.

    Reads the manifest and only the scalar ``step`` / ``start_row`` members
    of each shard; the weights/momentum arrays are never extracted or mapped.
    Used by the status API so polling cannot turn into a full re-validation.
    """
    manifest = _read_manifest(directory)
    step = int(manifest["step"])
    if expected_step is not None and step != expected_step:
        raise CheckpointError(
            f"step mismatch: requested {expected_step}, manifest says {step}"
        )
    _step, total_rows, n_shards, n_cols, dtype = _check_manifest_dims(manifest, directory)
    shards: List[ShardInfo] = []
    for rank in range(n_shards):
        path = shard_path(directory, rank)
        if not os.path.isfile(path):
            raise CheckpointError(f"missing shard: {path}")
        try:
            with zipfile.ZipFile(path) as zf:
                names = set(zf.namelist())
                for key in _ALL_MEMBER_KEYS:
                    if f"{key}.npy" not in names:
                        raise CheckpointError(f"{path}: missing array {key!r}")
                shard_step = int(_load_scalar_member(path, STEP_KEY, zf).item())
                start_row = int(_load_scalar_member(path, START_ROW_KEY, zf).item())
                # Header only: the data bytes are neither copied nor mapped.
                w_shape, w_dtype, w_fortran = parse_npy_header_from_zip(zf, f"{WEIGHTS_KEY}.npy")
                m_shape, m_dtype, m_fortran = parse_npy_header_from_zip(zf, f"{MOMENTUM_KEY}.npy")
        except CheckpointError:
            raise
        except (zipfile.BadZipFile, OSError, ValueError) as exc:
            raise CheckpointError(f"{path}: unreadable shard ({exc})") from exc
        if shard_step != step:
            raise CheckpointError(
                f"{path}: step label {shard_step} disagrees with manifest step {step}"
            )
        if w_fortran or m_fortran:
            raise CheckpointError(f"{path}: fortran-order arrays are not supported")
        if len(w_shape) != 2 or len(m_shape) != 2 or w_shape != m_shape:
            raise CheckpointError(f"{path}: weights/momentum must be 2-D with matching shapes")
        if w_shape[1] != n_cols:
            raise CheckpointError(f"{path}: {w_shape[1]} columns, manifest says {n_cols}")
        if str(w_dtype) != dtype or str(m_dtype) != dtype:
            raise CheckpointError(
                f"{path}: dtype {w_dtype}/{m_dtype}, manifest says {dtype}"
            )
        if start_row < 0:
            raise CheckpointError(f"{path}: negative start_row {start_row}")
        shards.append(
            ShardInfo(rank=rank, path=path, start_row=start_row, n_rows=w_shape[0], step=shard_step)
        )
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


def parse_npy_header_from_zip(zf: zipfile.ZipFile, member: str):
    """Parse an .npy header straight from a zip member (no temp file)."""
    with zf.open(member) as src:
        return parse_npy_header_stream(src)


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
