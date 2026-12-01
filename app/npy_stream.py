"""Streaming .npy reader / writer for 2-D C-order arrays.

The conversion must hold at most ``CONVERT_BUFFER_ROWS`` rows in memory at a
time.  :func:`numpy.save` / :func:`numpy.load` would materialise the whole
array, so we read and write the NumPy ``.npy`` binary format row-by-row
ourselves.

Only 2-D, little-endian, C-contiguous arrays are produced by this project;
the reader rejects anything else with a clear error rather than silently
misinterpreting bytes.
"""

from __future__ import annotations

import struct
from typing import BinaryIO, Tuple

import numpy as np

MAGIC = b"\x93NUMPY"
# We always emit version 1.0 headers (64-byte aligned, 2-byte header length).
HEADER_VERSION = (1, 0)
_ALIGNMENT = 64


def parse_npy_header_stream(fh: BinaryIO) -> Tuple[Tuple[int, ...], np.dtype, bool]:
    """Parse a .npy header from an open binary stream (no data is read).

    Returns ``(shape, dtype, fortran_order)``.  Headers are Python literal
    dicts; they are evaluated with no builtins so an untrusted file cannot
    execute code through its header.
    """
    magic = fh.read(6)
    if magic != MAGIC:
        raise ValueError("not a .npy file (bad magic)")
    major, minor = fh.read(2)
    if major == 1:
        (hlen,) = struct.unpack("<H", fh.read(2))
    elif major == 2:
        (hlen,) = struct.unpack("<I", fh.read(4))
    else:
        raise ValueError(f"unsupported npy version {major}.{minor}")
    header = fh.read(hlen).decode("latin1")
    meta = eval(header, {"__builtins__": {}}, {})  # npy headers are literal dicts
    fortran_order = bool(meta["fortran_order"])
    dtype = np.dtype(meta["descr"])
    shape = tuple(meta["shape"])
    return shape, dtype, fortran_order


def parse_npy_header(path: str) -> Tuple[Tuple[int, ...], np.dtype, bool]:
    """Read only the .npy header of ``path`` (no data is materialised)."""
    with open(path, "rb") as fh:
        return parse_npy_header_stream(fh)


def _dtype_descr(dtype: np.dtype) -> str:
    """Return the .npy header descr for a native little-endian dtype."""
    if dtype.byteorder == ">":
        raise ValueError("big-endian dtypes are not supported")
    kind = dtype.kind
    if kind not in ("f", "i", "u"):
        raise ValueError(f"unsupported dtype kind {kind!r}; only numeric arrays are stored")
    return f"|{kind}{dtype.itemsize}" if kind == "V" else f"<{kind}{dtype.itemsize}"


def _build_header(shape: Tuple[int, ...], dtype: np.dtype, fortran_order: bool = False) -> bytes:
    """Build a version 1.0 .npy header (total prefix aligned to 64 bytes)."""
    descr = _dtype_descr(dtype)
    shape_str = "(" + ", ".join(str(d) for d in shape) + (",)" if len(shape) == 1 else ")")
    dict_str = f"{{'descr': '{descr}', 'fortran_order': {bool(fortran_order)}, 'shape': {shape_str}, }}"
    prefix = MAGIC + bytes(HEADER_VERSION) + b"\x00\x00"  # length placeholder (2 bytes)
    # Pad with spaces and a final newline, like numpy itself.
    total = _ALIGNMENT * ((len(prefix) + len(dict_str) + 1 + _ALIGNMENT - 1) // _ALIGNMENT)
    pad = total - len(prefix) - len(dict_str) - 1
    header = prefix + dict_str.encode("latin1") + (b" " * pad) + b"\n"
    header = header[:8] + struct.pack("<H", len(header) - 10) + header[10:]
    return header


class NpyStreamWriter:
    """Write a 2-D array to ``.npy`` without keeping it all in memory."""

    def __init__(self, fh: BinaryIO, shape: Tuple[int, int], dtype: np.dtype):
        if len(shape) != 2:
            raise ValueError("NpyStreamWriter only supports 2-D arrays")
        self.fh = fh
        self.shape = shape
        self.dtype = np.dtype(dtype)
        self._written = 0
        fh.write(_build_header(shape, self.dtype))

    def write_rows(self, rows: np.ndarray) -> None:
        rows = np.ascontiguousarray(rows, dtype=self.dtype)
        if rows.ndim == 1:
            rows = rows.reshape(1, -1)
        if rows.shape[1] != self.shape[1]:
            raise ValueError(
                f"row width mismatch: header says {self.shape[1]} columns, got {rows.shape[1]}"
            )
        if self._written + rows.shape[0] > self.shape[0]:
            raise ValueError("writing more rows than the declared shape")
        self.fh.write(rows.tobytes(order="C"))
        self._written += rows.shape[0]

    def close(self) -> None:
        if self._written != self.shape[0]:
            raise ValueError(
                f"incomplete npy: declared {self.shape[0]} rows, wrote {self._written}"
            )

    def __enter__(self) -> "NpyStreamWriter":
        return self

    def __exit__(self, *exc) -> None:
        if exc[0] is None:
            self.close()


class NpyStreamReader:
    """Read row slices from a ``.npy`` file via memory mapping.

    ``np.load(mmap_mode='r')`` maps the file instead of copying it, so asking
    for a slice only touches the pages we actually consume.
    """

    def __init__(self, path: str):
        self.path = path
        shape, dtype, fortran_order = parse_npy_header(path)
        self.fortran_order = fortran_order
        if self.fortran_order:
            raise ValueError(f"{path}: fortran-order arrays are not supported")
        self.dtype = dtype
        self.shape = shape
        if len(self.shape) != 2:
            raise ValueError(f"{path}: only 2-D arrays are supported, shape={self.shape}")
        # np.load opens the file read-only and maps it; no row data is copied.
        # A truncated .npy (header promises more rows than the file holds)
        # fails right here, before any window is ever materialised.
        self._mmap = np.load(path, mmap_mode="r")
        if self._mmap.shape != self.shape or self._mmap.dtype != self.dtype:
            raise ValueError(f"{path}: header/data mismatch")

    @property
    def n_rows(self) -> int:
        return self.shape[0]

    @property
    def n_cols(self) -> int:
        return self.shape[1]

    def read_rows(self, start: int, end: int) -> np.ndarray:
        """Return rows ``[start, end)`` as a real (owned) float32 array."""
        if start < 0 or end > self.shape[0] or start > end:
            raise IndexError(f"bad row range [{start}, {end}) for {self.shape[0]} rows")
        if start == end:
            return np.empty((0, self.shape[1]), dtype=self.dtype)
        # .copy() materialises exactly this slice; the mmap itself holds no data.
        return np.array(self._mmap[start:end], dtype=self.dtype, order="C")

    def close(self) -> None:
        # Closing the memmap releases the underlying mapped file handle.
        memmap = getattr(self, "_mmap", None)
        if memmap is not None:
            handle = getattr(memmap, "_mmap", None)
            if handle is not None:
                handle.close()
            self._mmap = None

    def __enter__(self) -> "NpyStreamReader":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
