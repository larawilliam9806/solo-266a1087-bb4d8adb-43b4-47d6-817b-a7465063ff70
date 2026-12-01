"""End-to-end and unit tests for the checkpoint rank-conversion service."""

from __future__ import annotations

import io
import json
import os
import shutil
import tempfile
import threading
import time
import unittest
import zipfile

import numpy as np

from app import checkpoint as cp
from app.converter import (
    CONVERT_BUFFER_ROWS,
    SOURCE_RANKS,
    ConversionError,
    convert,
    plan_partition,
)
from app.manager import CheckpointManager, ConversionInProgressError
from app.npy_stream import NpyStreamReader, NpyStreamWriter
from app.web import create_app


def make_source_checkpoint(root, step, total_rows, n_cols=5, n_shards=SOURCE_RANKS, seed=7):
    """Build a valid on-disk checkpoint with known weights/momentum."""
    directory = cp.step_directory(root, step)
    os.makedirs(directory, exist_ok=True)
    rng = np.random.default_rng(seed)
    weights = rng.normal(size=(total_rows, n_cols)).astype("float32")
    momentum = (rng.normal(size=(total_rows, n_cols)) * 0.25).astype("float32")
    q, r = divmod(total_rows, n_shards)
    cursor = 0
    for rank in range(n_shards):
        size = q + (1 if rank < r else 0)
        cp.save_shard(
            directory,
            rank,
            weights[cursor:cursor + size],
            momentum[cursor:cursor + size],
            step,
            cursor,
        )
        cursor += size
    cp.write_manifest(
        directory,
        {"step": step, "total_rows": total_rows, "n_shards": n_shards,
         "n_cols": n_cols, "dtype": "float32"},
    )
    return weights, momentum


class NpyStreamTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_roundtrip_matches_numpy(self):
        path = os.path.join(self.tmp, "a.npy")
        data = np.arange(300, dtype="float32").reshape(60, 5)
        with open(path, "wb") as fh:
            writer = NpyStreamWriter(fh, data.shape, data.dtype)
            for i in range(0, 60, 17):
                writer.write_rows(data[i:i + 17])
            writer.close()
        reader = NpyStreamReader(path)
        self.assertEqual(reader.shape, (60, 5))
        np.testing.assert_array_equal(reader.read_rows(0, 60), data)
        np.testing.assert_array_equal(reader.read_rows(23, 41), data[23:41])
        # NumPy itself must read our file identically.
        np.testing.assert_array_equal(np.load(path), data)

    def test_header_padding_is_64_aligned(self):
        path = os.path.join(self.tmp, "b.npy")
        with open(path, "wb") as fh:
            writer = NpyStreamWriter(fh, (3, 2), np.dtype("float32"))
            writer.write_rows(np.zeros((3, 2), dtype="float32"))
            writer.close()
        with open(path, "rb") as fh:
            header_len = int.from_bytes(fh.read(10)[8:10], "little")
        self.assertEqual((10 + header_len) % 64, 0)

    def test_writer_rejects_overshape(self):
        path = os.path.join(self.tmp, "c.npy")
        with open(path, "wb") as fh, self.assertRaises(ValueError):
            writer = NpyStreamWriter(fh, (2, 3), np.dtype("float32"))
            writer.write_rows(np.ones((3, 3), dtype="float32"))

    def test_reader_rejects_bad_magic(self):
        path = os.path.join(self.tmp, "d.npy")
        with open(path, "wb") as fh:
            fh.write(b"not npy")
        with self.assertRaises(ValueError):
            NpyStreamReader(path)


class PartitionTests(unittest.TestCase):
    def test_even_split(self):
        plans = plan_partition(9, 3)
        self.assertEqual([(p.start_row, p.end_row) for p in plans], [(0, 3), (3, 6), (6, 9)])

    def test_remainder_goes_to_lowest_ranks(self):
        plans = plan_partition(10, 3)
        sizes = [p.n_rows for p in plans]
        self.assertEqual(sizes, [4, 3, 3])
        self.assertEqual([p.start_row for p in plans], [0, 4, 7])
        self.assertEqual(plans[-1].end_row, 10)

    def test_single_rank_keeps_everything(self):
        plans = plan_partition(10, 1)
        self.assertEqual(len(plans), 1)
        self.assertEqual((plans[0].start_row, plans[0].end_row), (0, 10))

    def test_rank_range_enforced(self):
        with self.assertRaises(ConversionError):
            plan_partition(100, 0)
        with self.assertRaises(ConversionError):
            plan_partition(100, 4)
        with self.assertRaises(ConversionError):
            plan_partition(2, 3)


class ConversionCorrectnessTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.root = os.path.join(self.tmp, "data")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _run_all_targets(self, total_rows):
        weights, momentum = make_source_checkpoint(self.root, step=1, total_rows=total_rows)
        for target in (1, 2, 3):
            dest = cp.job_directory(self.root, f"t{target}")
            stats = convert(self.root, 1, target, dest)
            self.assertLessEqual(stats.peak_buffered_rows, CONVERT_BUFFER_ROWS)
            info = cp.load_and_validate(dest, expected_step=1)
            self.assertEqual(info.n_shards, target)
            # Reassemble by global row order and compare with the source arrays.
            got_w = np.empty_like(weights)
            got_m = np.empty_like(momentum)
            for shard in info.shards:
                with np.load(shard.path) as data:
                    s, n = shard.start_row, shard.n_rows
                    got_w[s:s + n] = data[cp.WEIGHTS_KEY]
                    got_m[s:s + n] = data[cp.MOMENTUM_KEY]
                    self.assertEqual(int(data[cp.STEP_KEY]), 1)
            np.testing.assert_array_equal(got_w, weights)
            np.testing.assert_array_equal(got_m, momentum)

    def test_divisible_rows(self):
        self._run_all_targets(1024)

    def test_non_divisible_rows_remainder_rule(self):
        self._run_all_targets(1003)

    def test_smaller_than_buffer(self):
        self._run_all_targets(5)

    def test_peak_buffer_respected_with_tiny_buffer(self):
        make_source_checkpoint(self.root, step=2, total_rows=577)
        dest = cp.job_directory(self.root, "smallbuf")
        stats = convert(self.root, 2, 3, dest, buffer_rows=16)
        self.assertLessEqual(stats.peak_buffered_rows, 16)
        self.assertEqual(stats.rows_copied, 577)

    def test_no_read_ever_exceeds_buffer_window(self):
        from app.npy_stream import NpyStreamReader

        make_source_checkpoint(self.root, step=4, total_rows=2049, n_cols=3)
        seen = []
        original = NpyStreamReader.read_rows

        def tracking(self, start, end):  # type: ignore[no-untyped-def]
            seen.append(end - start)
            return original(self, start, end)

        NpyStreamReader.read_rows = tracking
        try:
            dest = cp.job_directory(self.root, "tracked")
            convert(self.root, 4, 3, dest, buffer_rows=37)
        finally:
            NpyStreamReader.read_rows = original
        self.assertTrue(seen)
        self.assertLessEqual(max(seen), 37)
        # Every row of both arrays is read once during the source validation
        # scan, once during the copy, and once during the output self-check:
        # three full passes, all bounded to the same window size.
        self.assertEqual(sum(seen), 2049 * 2 * 3)

    def test_manifest_records_partition_and_buffer(self):
        make_source_checkpoint(self.root, step=3, total_rows=10)
        dest = cp.job_directory(self.root, "man")
        convert(self.root, 3, 3, dest)
        with open(os.path.join(dest, "manifest.json"), encoding="utf-8") as fh:
            manifest = json.load(fh)
        self.assertEqual(manifest["conversion"]["partition"],
                         [{"rank": 0, "start_row": 0, "end_row": 4},
                          {"rank": 1, "start_row": 4, "end_row": 7},
                          {"rank": 2, "start_row": 7, "end_row": 10}])
        self.assertLessEqual(manifest["conversion"]["peak_buffered_rows"], CONVERT_BUFFER_ROWS)


class IntegrityErrorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.root = os.path.join(self.tmp, "data")
        make_source_checkpoint(self.root, step=1, total_rows=100)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _convert_expect_failure(self):
        dest = cp.job_directory(self.root, "fail")
        with self.assertRaises(cp.CheckpointError):
            convert(self.root, 1, 2, dest)
        # Failed conversion must leave nothing downloadable behind.
        self.assertFalse(os.path.exists(os.path.join(dest, cp.MANIFEST_NAME)))

    def test_missing_shard_raises(self):
        os.unlink(cp.shard_path(cp.step_directory(self.root, 1), 2))
        self._convert_expect_failure()

    def test_overlap_raises(self):
        directory = cp.step_directory(self.root, 1)
        with np.load(cp.shard_path(directory, 3)) as data:
            # Rewrite rank 3 starting inside rank 2's range -> overlap.
            cp.save_shard(
                directory, 3, data[cp.WEIGHTS_KEY], data[cp.MOMENTUM_KEY],
                int(data[cp.STEP_KEY]), start_row=70,
            )
        self._convert_expect_failure()

    def test_hole_raises(self):
        directory = cp.step_directory(self.root, 1)
        with np.load(cp.shard_path(directory, 1)) as data:
            # Push rank 1 forward by 5 rows -> 5-row hole.
            cp.save_shard(
                directory, 1, data[cp.WEIGHTS_KEY], data[cp.MOMENTUM_KEY],
                int(data[cp.STEP_KEY]), start_row=30,
            )
        self._convert_expect_failure()

    def test_step_label_mismatch_raises(self):
        directory = cp.step_directory(self.root, 1)
        with np.load(cp.shard_path(directory, 0)) as data:
            cp.save_shard(
                directory, 0, data[cp.WEIGHTS_KEY], data[cp.MOMENTUM_KEY],
                step=99, start_row=int(data[cp.START_ROW_KEY]),
            )
        self._convert_expect_failure()

    def test_corrupt_npz_raises(self):
        path = cp.shard_path(cp.step_directory(self.root, 1), 1)
        with open(path, "r+b") as fh:
            fh.seek(20)
            fh.write(b"\x00" * 32)
        self._convert_expect_failure()

    def test_total_rows_mismatch_raises(self):
        directory = cp.step_directory(self.root, 1)
        manifest = cp.read_manifest(directory)
        manifest["total_rows"] = 99
        cp.write_manifest(directory, manifest)
        self._convert_expect_failure()


def _rewrite_shard_compression(path: str, compression: int) -> None:
    """Re-pack an .npz shard keeping its members but changing compression."""
    with zipfile.ZipFile(path) as zf:
        members = {name: zf.read(name) for name in zf.namelist()}
    fd, tmp_path = tempfile.mkstemp(suffix=".npz")
    os.close(fd)
    try:
        with zipfile.ZipFile(tmp_path, "w", compression=compression) as zf:
            for name, payload in members.items():
                zf.writestr(name, payload)
        os.replace(tmp_path, path)
    except BaseException:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


def _corrupt_stored_member_tail(path: str, member: str, n_bytes: int = 8) -> None:
    """Flip bytes at the physical end of a STORED member (CRC must fail)."""
    with zipfile.ZipFile(path) as zf:
        info = zf.getinfo(member)
        self_contained = info.compress_type == zipfile.ZIP_STORED
    if not self_contained:
        raise AssertionError("helper only handles STORED members")
    offset = info.header_offset + 30 + info.compress_size - n_bytes
    with open(path, "r+b") as fh:
        fh.seek(offset)
        original = fh.read(n_bytes)
        fh.seek(offset)
        fh.write(bytes(b ^ 0xFF for b in original))


def _truncate_stored_member_tail(path: str, member: str, n_bytes: int) -> None:
    """Shrink a member's local data while keeping the central directory.

    The zip central directory still describes the original member length, so
    reading the member hits the declared boundary before the real data ends:
    zipfile returns the short payload without complaining, and the truncated
    .npy is rejected when its memory map is built.
    """
    with zipfile.ZipFile(path) as zf:
        infos = zf.infolist()
        payloads = {i.filename: zf.read(i.filename) for i in infos}
    if member not in payloads:
        raise KeyError(member)
    payloads[member] = payloads[member][:-n_bytes]
    fd, tmp_path = tempfile.mkstemp(suffix=".npz")
    os.close(fd)
    try:
        with zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_STORED) as zf:
            for info in infos:
                zf.writestr(info.filename, payloads[info.filename])
        os.replace(tmp_path, path)
    except BaseException:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


def _truncate_npy_member_payload(path: str, member: str, n_bytes: int) -> None:
    """Chop bytes off an .npy member while keeping its zip entry CRC valid.

    The zip layer stays happy (the stored bytes match their own CRC), but the
    .npy header still promises the original shape, so building the mmap must
    fail -- this is truncation damage confined to the data tail.
    """
    with zipfile.ZipFile(path) as zf:
        infos = zf.infolist()
        payloads = {i.filename: zf.read(i.filename) for i in infos}
    payloads[member] = payloads[member][:-n_bytes]
    fd, tmp_path = tempfile.mkstemp(suffix=".npz")
    os.close(fd)
    try:
        with zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_STORED) as zf:
            for info in infos:
                zf.writestr(info.filename, payloads[info.filename])
        os.replace(tmp_path, path)
    except BaseException:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


class StreamingValidationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.root = os.path.join(self.tmp, "data")
        make_source_checkpoint(self.root, step=1, total_rows=2000, n_cols=7)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_validation_peak_never_exceeds_256_rows(self):
        peaks = []
        cp.load_and_validate(
            cp.step_directory(self.root, 1), expected_step=1, peak_cb=peaks.append
        )
        self.assertTrue(peaks)
        self.assertLessEqual(max(peaks), 256)
        # Each source shard holds 500 rows: windows are 256, 244 per array,
        # so the smallest observed window is the 244-row remainder.
        self.assertEqual(max(peaks), 256)
        self.assertEqual(min(peaks), 244)

    def test_conversion_peak_covers_validation_and_copy(self):
        seen = []
        dest = cp.job_directory(self.root, "peak")
        stats = convert(
            self.root, 1, 2, dest,
            peak_cb=lambda value: seen.append(value),
        )
        self.assertTrue(stats.succeeded)
        self.assertLessEqual(stats.peak_buffered_rows, CONVERT_BUFFER_ROWS)
        self.assertEqual(max(seen), stats.peak_buffered_rows)
        self.assertGreater(seen[0], 0)  # source validation reports before any copy

    def test_compressed_and_stored_npz_both_convert(self):
        directory = cp.step_directory(self.root, 1)
        # Re-pack one shard STORED and others DEFLATED; both must work.
        _rewrite_shard_compression(cp.shard_path(directory, 0), zipfile.ZIP_STORED)
        _rewrite_shard_compression(cp.shard_path(directory, 1), zipfile.ZIP_DEFLATED)
        _rewrite_shard_compression(cp.shard_path(directory, 2), zipfile.ZIP_DEFLATED)
        dest = cp.job_directory(self.root, "mixedzip")
        stats = convert(self.root, 1, 3, dest)
        self.assertTrue(stats.succeeded)
        info = cp.load_and_validate(dest, expected_step=1)
        self.assertEqual(info.n_shards, 3)
        # Row-by-row content still matches a direct numpy load of the source.
        src = cp.load_and_validate(directory, expected_step=1)
        src_w = np.concatenate([np.load(s.path)["weights"] for s in src.shards])
        got_w = np.concatenate(
            [np.load(s.path)["weights"] for s in cp.load_and_validate(dest, 1).shards]
        )
        np.testing.assert_array_equal(got_w, src_w)

    def test_stored_crc_mismatch_at_tail_fails_and_rolls_back(self):
        path = cp.shard_path(cp.step_directory(self.root, 1), 2)
        _corrupt_stored_member_tail(path, f"{cp.WEIGHTS_KEY}.npy")
        dest = cp.job_directory(self.root, "crc")
        with self.assertRaises(cp.CheckpointError) as ctx:
            convert(self.root, 1, 2, dest)
        self.assertIn("CRC", str(ctx.exception))
        self.assertFalse(os.path.exists(dest))

    def test_compressed_crc_mismatch_at_tail_fails(self):
        directory = cp.step_directory(self.root, 1)
        path = cp.shard_path(directory, 0)
        _rewrite_shard_compression(path, zipfile.ZIP_DEFLATED)
        with zipfile.ZipFile(path) as zf:
            info = zf.getinfo(f"{cp.MOMENTUM_KEY}.npy")
            offset = info.header_offset + 30 + info.compress_size - 3
        with open(path, "r+b") as fh:
            fh.seek(offset)
            fh.write(b"\x00\x00\x00")
        with self.assertRaises(cp.CheckpointError):
            cp.load_and_validate(directory, expected_step=1)

    def test_member_truncation_at_tail_fails(self):
        directory = cp.step_directory(self.root, 1)
        path = cp.shard_path(directory, 1)
        _truncate_stored_member_tail(path, f"{cp.WEIGHTS_KEY}.npy", n_bytes=512)
        with self.assertRaises(cp.CheckpointError):
            cp.load_and_validate(directory, expected_step=1)

    def test_npy_payload_truncated_at_tail_fails(self):
        directory = cp.step_directory(self.root, 1)
        path = cp.shard_path(directory, 3)
        _truncate_npy_member_payload(path, f"{cp.MOMENTUM_KEY}.npy", n_bytes=64)
        with self.assertRaises(cp.CheckpointError) as ctx:
            cp.load_and_validate(directory, expected_step=1)
        self.assertIn("unreadable", str(ctx.exception))

    def test_failed_conversion_still_reports_peak_and_cleans_output(self):
        # Corrupt only the tail of the *last* source shard: shards 0..2 scan
        # their full windows first, so a non-zero peak is observed before the
        # integrity error aborts the job.
        path = cp.shard_path(cp.step_directory(self.root, 1), 3)
        _corrupt_stored_member_tail(path, f"{cp.WEIGHTS_KEY}.npy")
        peaks = []
        dest = cp.job_directory(self.root, "failedpeak")
        with self.assertRaises(cp.CheckpointError):
            convert(self.root, 1, 2, dest, peak_cb=peaks.append)
        self.assertTrue(peaks, "validation windows must be recorded before the error")
        self.assertLessEqual(max(peaks), CONVERT_BUFFER_ROWS)
        self.assertFalse(os.path.exists(dest))

    def test_output_selfcheck_failure_rolls_back(self):
        directory = cp.step_directory(self.root, 1)
        real_validate = cp.load_and_validate

        def flaky_validate(target_dir, expected_step=None, buffer_rows=256, peak_cb=None):
            info = real_validate(
                target_dir, expected_step=expected_step,
                buffer_rows=buffer_rows, peak_cb=peak_cb,
            )
            # Simulate a damaged output shard reaching the self-check only.
            if os.path.abspath(target_dir) != os.path.abspath(directory):
                _corrupt_stored_member_tail(
                    cp.shard_path(target_dir, 0), f"{cp.WEIGHTS_KEY}.npy"
                )
                return real_validate(
                    target_dir, expected_step=expected_step,
                    buffer_rows=buffer_rows, peak_cb=peak_cb,
                )
            return info

        cp.load_and_validate = flaky_validate
        try:
            dest = cp.job_directory(self.root, "outfail")
            with self.assertRaises(cp.CheckpointError):
                convert(self.root, 1, 2, dest)
        finally:
            cp.load_and_validate = real_validate
        self.assertFalse(os.path.exists(dest))

    def test_probe_manifest_is_metadata_only(self):
        directory = cp.step_directory(self.root, 1)
        extracted = []
        original = cp._extract_member_to_tmp

        def no_extract(npz_path, member):  # type: ignore[no-untyped-def]
            extracted.append(member)
            return original(npz_path, member)

        cp._extract_member_to_tmp = no_extract
        try:
            info = cp.probe_manifest(directory, expected_step=1)
        finally:
            cp._extract_member_to_tmp = original
        self.assertEqual(extracted, [])  # no array member extracted or mapped
        self.assertEqual(info.total_rows, 2000)
        self.assertEqual(info.n_shards, 4)

    def test_probe_still_detects_bad_step_label(self):
        directory = cp.step_directory(self.root, 1)
        with np.load(cp.shard_path(directory, 0)) as data:
            cp.save_shard(
                directory, 0, data[cp.WEIGHTS_KEY], data[cp.MOMENTUM_KEY],
                step=99, start_row=int(data[cp.START_ROW_KEY]),
            )
        with self.assertRaises(cp.CheckpointError):
            cp.probe_manifest(directory, expected_step=1)


class ManagerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.root = os.path.join(self.tmp, "data")
        self.manager = CheckpointManager(self.root)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _wait(self, job_id, timeout=10):
        deadline = time.time() + timeout
        while time.time() < deadline:
            job = self.manager.get_job(job_id)
            if job.state in ("success", "failed"):
                return job
            time.sleep(0.02)
        self.fail(f"job {job_id} did not finish")

    def test_only_two_newest_steps_selectable_and_old_reaped(self):
        for step in (1, 2, 3):
            self.manager.save_checkpoint(step=step, total_rows=100, n_cols=4)
        self.assertEqual(self.manager.selectable_steps(), [2, 3])
        self.assertFalse(os.path.exists(cp.step_directory(self.root, 1)))
        self.assertTrue(os.path.exists(cp.step_directory(self.root, 2)))

    def test_conversion_job_end_to_end(self):
        self.manager.save_checkpoint(step=5, total_rows=101, n_cols=3)
        job = self.manager.start_conversion(5, 2)
        done = self._wait(job.job_id)
        self.assertEqual(done.state, "success")
        self.assertEqual(done.peak_buffered_rows <= CONVERT_BUFFER_ROWS, True)
        # Output shards exist and validate.
        info = cp.load_and_validate(done.dest_directory, expected_step=5)
        self.assertEqual(info.n_shards, 2)
        # Download paths only resolve for successful jobs.
        path = self.manager.output_shard_path(job.job_id, 0, cp.WEIGHTS_KEY)
        self.assertTrue(os.path.isfile(path))

    def test_one_conversion_at_a_time(self):
        self.manager.save_checkpoint(step=5, total_rows=20000, n_cols=8)
        first = self.manager.start_conversion(5, 2)
        with self.assertRaises(ConversionInProgressError):
            self.manager.start_conversion(5, 3)
        self._wait(first.job_id)
        # Slot frees up afterwards.
        second = self.manager.start_conversion(5, 3)
        self.assertEqual(self._wait(second.job_id).state, "success")

    def test_save_allowed_during_conversion_and_pinned_source_reaped_after(self):
        # Steps 1,2 exist; start a conversion on step 2, then save steps 3
        # and 4.  While running, step 2 is pinned even after leaving the
        # two-newest window; the moment the job ends it is reclaimed.
        self.manager.save_checkpoint(step=1, total_rows=4000, n_cols=4)
        self.manager.save_checkpoint(step=2, total_rows=4000, n_cols=4)
        job = self.manager.start_conversion(2, 1)
        self.manager.save_checkpoint(step=3, total_rows=4000, n_cols=4)
        # The source is protected for the whole conversion despite age.
        self.assertTrue(os.path.exists(cp.step_directory(self.root, 2)))
        self.manager.save_checkpoint(step=4, total_rows=4000, n_cols=4)
        self.assertTrue(os.path.exists(cp.step_directory(self.root, 2)))
        self.assertEqual(self._wait(job.job_id).state, "success")
        # Pin released: step 2 (and older 1) are reclaimed; only 3,4 remain.
        self.assertFalse(os.path.exists(cp.step_directory(self.root, 1)))
        self.assertFalse(os.path.exists(cp.step_directory(self.root, 2)))
        self.assertEqual(self.manager.selectable_steps(), [3, 4])

    def test_conversion_of_unselectable_step_rejected(self):
        self.manager.save_checkpoint(step=1, total_rows=100, n_cols=4)
        self.manager.save_checkpoint(step=2, total_rows=100, n_cols=4)
        self.manager.save_checkpoint(step=3, total_rows=100, n_cols=4)
        with self.assertRaises(ConversionError):
            self.manager.start_conversion(1, 2)

    def test_failed_job_is_reported_and_not_downloadable(self):
        self.manager.save_checkpoint(step=1, total_rows=100, n_cols=4)
        directory = cp.step_directory(self.root, 1)
        with np.load(cp.shard_path(directory, 0)) as data:
            cp.save_shard(directory, 0, data[cp.WEIGHTS_KEY], data[cp.MOMENTUM_KEY],
                          step=42, start_row=int(data[cp.START_ROW_KEY]))
        job = self.manager.start_conversion(1, 2)
        done = self._wait(job.job_id)
        self.assertEqual(done.state, "failed")
        self.assertIn("step", done.error)
        with self.assertRaises(Exception):
            self.manager.output_shard_path(job.job_id, 0, cp.WEIGHTS_KEY)

    def test_concurrent_saves_then_conversion_remains_correct(self):
        """Saves during a conversion never corrupt its source read."""
        self.manager.save_checkpoint(step=0, total_rows=8000, n_cols=4)
        job = self.manager.start_conversion(0, 3)
        errors = []

        def save_many():
            try:
                for step in range(1, 6):
                    self.manager.save_checkpoint(step=step, total_rows=500 + step, n_cols=4)
            except Exception as exc:  # pragma: no cover - failure path
                errors.append(exc)

        worker = threading.Thread(target=save_many)
        worker.start()
        done = self._wait(job.job_id, timeout=30)
        worker.join()
        self.assertEqual(errors, [])
        self.assertEqual(done.state, "success")
        info = cp.load_and_validate(done.dest_directory, expected_step=0)
        self.assertEqual(info.total_rows, 8000)


class FlaskApiTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.root = os.path.join(self.tmp, "data")
        self.app = create_app(self.root)
        self.app.testing = True
        self.client = self.app.test_client()

    def tearDown(self):
        manager = self.app.config["MANAGER"]
        if manager.active_job() is not None:
            manager.active_job().thread.join(timeout=10)
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_full_http_flow_including_downloads(self):
        # Save two steps through the API.
        for step, rows in ((10, 100), (11, 103)):
            res = self.client.post("/api/checkpoints", json={
                "step": step, "total_rows": rows, "n_cols": 4, "n_shards": 4})
            self.assertEqual(res.status_code, 201, res.data)

        state = self.client.get("/api/state").get_json()
        self.assertEqual([s["step"] for s in state["selectable_steps"]], [10, 11])

        # Bad target rank rejected.
        res = self.client.post("/api/conversions", json={"step": 11, "target_ranks": 4})
        self.assertEqual(res.status_code, 400)

        res = self.client.post("/api/conversions", json={"step": 11, "target_ranks": 3})
        self.assertEqual(res.status_code, 202)
        job_id = res.get_json()["job_id"]

        # Second conversion while busy -> 409.
        res = self.client.post("/api/conversions", json={"step": 11, "target_ranks": 2})
        self.assertEqual(res.status_code, 409)

        # Saving during conversion still works.
        res = self.client.post("/api/checkpoints", json={
            "step": 12, "total_rows": 200, "n_cols": 4, "n_shards": 4})
        self.assertEqual(res.status_code, 201)

        # Poll until done.
        for _ in range(200):
            job = self.client.get(f"/api/conversions/{job_id}").get_json()
            if job["state"] in ("success", "failed"):
                break
            time.sleep(0.05)
        self.assertEqual(job["state"], "success", job)

        # Downloads: weights and momentum per rank, loadable .npy arrays.
        for rank in range(3):
            for member in ("weights", "momentum"):
                res = self.client.get(f"/api/conversions/{job_id}/download/{rank}/{member}")
                self.assertEqual(res.status_code, 200)
                arr = np.load(io.BytesIO(res.data))
                self.assertEqual(arr.ndim, 2)
                self.assertEqual(arr.shape[1], 4)
        # Unknown member / rank -> 404.
        self.assertEqual(self.client.get(
            f"/api/conversions/{job_id}/download/0/banana").status_code, 404)
        self.assertEqual(self.client.get(
            f"/api/conversions/{job_id}/download/9/weights").status_code, 404)

        # Index page renders.
        self.assertEqual(self.client.get("/").status_code, 200)

    def test_integrity_failure_returns_clear_error(self):
        self.client.post("/api/checkpoints", json={
            "step": 1, "total_rows": 100, "n_cols": 4, "n_shards": 4})
        directory = cp.step_directory(self.root, 1)
        os.unlink(cp.shard_path(directory, 3))
        res = self.client.post("/api/conversions", json={"step": 1, "target_ranks": 2})
        self.assertEqual(res.status_code, 202)
        job_id = res.get_json()["job_id"]
        for _ in range(200):
            job = self.client.get(f"/api/conversions/{job_id}").get_json()
            if job["state"] in ("success", "failed"):
                break
            time.sleep(0.05)
        self.assertEqual(job["state"], "failed")
        self.assertIn("missing shard", job["error"])
        # Download blocked after failure.
        res = self.client.get(f"/api/conversions/{job_id}/download/0/weights")
        self.assertEqual(res.status_code, 409)

    def test_failed_job_reports_peak_through_http(self):
        # Damage the last source shard's tail so earlier shards already
        # produced bounded validation windows before the failure.
        self.client.post("/api/checkpoints", json={
            "step": 1, "total_rows": 1000, "n_cols": 4, "n_shards": 4})
        directory = cp.step_directory(self.root, 1)
        shard = cp.shard_path(directory, 3)
        with zipfile.ZipFile(shard) as zf:
            info = zf.getinfo(f"{cp.WEIGHTS_KEY}.npy")
            offset = info.header_offset + 30 + info.compress_size - 6
        with open(shard, "r+b") as fh:
            fh.seek(offset)
            fh.write(b"\xff" * 6)
        res = self.client.post("/api/conversions", json={"step": 1, "target_ranks": 2})
        job_id = res.get_json()["job_id"]
        for _ in range(200):
            job = self.client.get(f"/api/conversions/{job_id}").get_json()
            if job["state"] in ("success", "failed"):
                break
            time.sleep(0.05)
        self.assertEqual(job["state"], "failed")
        # The UI must show the peak the failed job actually used.
        self.assertGreater(job["peak_buffered_rows"], 0)
        self.assertLessEqual(job["peak_buffered_rows"], 256)
        # And the failed output is not downloadable.
        self.assertEqual(
            self.client.get(f"/api/conversions/{job_id}/download/0/weights").status_code, 409
        )

    def test_unknown_job_404(self):
        self.assertEqual(self.client.get("/api/conversions/nope").status_code, 404)


if __name__ == "__main__":
    unittest.main(verbosity=2)
