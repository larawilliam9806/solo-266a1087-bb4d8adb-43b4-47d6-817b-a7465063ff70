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
        # Weights and momentum of every row => twice the row count in reads.
        self.assertEqual(sum(seen), 2049 * 2)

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

    def test_unknown_job_404(self):
        self.assertEqual(self.client.get("/api/conversions/nope").status_code, 404)


if __name__ == "__main__":
    unittest.main(verbosity=2)
