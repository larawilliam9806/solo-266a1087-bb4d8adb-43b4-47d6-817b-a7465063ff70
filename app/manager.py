"""Process-wide coordinator for checkpoints and conversion jobs.

Concurrency model (single gunicorn worker, threaded):

* ``_lock`` guards all shared state and directory bookkeeping.
* At most **one** conversion runs at a time; a second request while a job is
  active gets HTTP 409.
* Saving a new simulated checkpoint is allowed while a conversion runs.  It
  writes into its own ``step_N`` directory (temp shards + atomic renames),
  so it never touches the source directory the reader has open.
* Only the two newest *complete* steps are selectable and retained.  A step
  that falls out of that window is reaped immediately, unless a running
  conversion has it pinned; the pin only defers deletion until the job ends,
  after which the out-of-window source directory is reclaimed.
"""

from __future__ import annotations

import os
import shutil
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from . import checkpoint as cp
from .converter import (
    CONVERT_BUFFER_ROWS,
    MAX_TARGET_RANKS,
    MIN_TARGET_RANKS,
    SOURCE_RANKS,
    ConversionError,
    convert,
    plan_partition,
)

KEEP_COMPLETE_STEPS = 2
# Job lifecycle states.
JOB_PENDING = "pending"
JOB_RUNNING = "running"
JOB_SUCCESS = "success"
JOB_FAILED = "failed"


@dataclass
class Job:
    job_id: str
    step: int
    target_ranks: int
    state: str = JOB_PENDING
    created_at: float = field(default_factory=time.time)
    started_at: Optional[float] = None
    finished_at: Optional[float] = None
    rows_done: int = 0
    total_rows: int = 0
    peak_buffered_rows: int = 0
    error: Optional[str] = None
    partition: List[dict] = field(default_factory=list)
    dest_directory: str = ""
    thread: Optional[threading.Thread] = None

    def public_dict(self) -> dict:
        return {
            "job_id": self.job_id,
            "step": self.step,
            "target_ranks": self.target_ranks,
            "state": self.state,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "rows_done": self.rows_done,
            "total_rows": self.total_rows,
            "peak_buffered_rows": self.peak_buffered_rows,
            "error": self.error,
            "partition": self.partition,
            "progress": (self.rows_done / self.total_rows) if self.total_rows else 0.0,
        }


class CheckpointManager:
    def __init__(self, root: str, buffer_rows: int = CONVERT_BUFFER_ROWS):
        self.root = os.path.abspath(root)
        self.buffer_rows = buffer_rows
        self._lock = threading.RLock()
        self._jobs: Dict[str, Job] = {}
        self._active_job_id: Optional[str] = None
        # Steps whose reaping is deferred while a conversion reads them.
        self._pinned_steps: set[int] = set()
        # Every step number we have ever seen as complete, plus a
        # high-water mark of the two largest such numbers.  The retention
        # window is that high-water mark; it only grows, never slides down
        # when old directories are reaped.
        self._known_steps: set[int] = set()
        self._top_two: list[int] = []
        os.makedirs(self.root, exist_ok=True)
        os.makedirs(cp.conversions_root(self.root), exist_ok=True)

    # ------------------------------------------------------------------ state

    def active_job(self) -> Optional[Job]:
        with self._lock:
            if self._active_job_id is None:
                return None
            return self._jobs.get(self._active_job_id)

    def selectable_steps(self) -> List[int]:
        """The two newest complete steps (newest last)."""
        with self._lock:
            steps = cp.list_complete_steps(self.root)
            return steps[-KEEP_COMPLETE_STEPS:]

    def all_complete_steps(self) -> List[int]:
        with self._lock:
            return cp.list_complete_steps(self.root)

    def describe_step(self, step: int) -> dict:
        with self._lock:
            # Metadata-only probe: status polling must not re-extract or
            # memory-map the weights/momentum arrays of every shard.
            info = cp.probe_manifest(cp.step_directory(self.root, step), expected_step=step)
            return {
                "step": info.step,
                "total_rows": info.total_rows,
                "n_shards": info.n_shards,
                "n_cols": info.n_cols,
                "dtype": info.dtype,
                "shards": [
                    {
                        "rank": s.rank,
                        "start_row": s.start_row,
                        "n_rows": s.n_rows,
                        "path": os.path.relpath(s.path, self.root),
                    }
                    for s in info.shards
                ],
            }

    # ------------------------------------------------------------- save path

    def save_checkpoint(
        self,
        step: int,
        total_rows: int,
        n_cols: int,
        n_shards: int = SOURCE_RANKS,
        dtype: str = "float32",
        seed: Optional[int] = None,
    ) -> dict:
        """Simulate the trainer saving one complete checkpoint.

        Safe to call while a conversion is running: it only creates a new
        ``step_N`` directory and never mutates existing ones.  The manifest
        is written last, so an in-progress save is not a "complete step".
        """
        if step < 0 or total_rows <= 0 or n_cols <= 0 or n_shards <= 0:
            raise ValueError("step must be >= 0 and dimensions positive")
        directory = cp.step_directory(self.root, step)
        with self._lock:
            if os.path.isdir(directory) and os.path.isfile(
                os.path.join(directory, cp.MANIFEST_NAME)
            ):
                raise FileExistsError(f"step {step} already exists")
            os.makedirs(directory, exist_ok=True)
            rng = np.random.default_rng(
                seed if seed is not None else np.random.SeedSequence([step, total_rows, n_cols])
            )
            np_dtype = np.dtype(dtype)
            # Same "extra rows go to the lowest ranks" rule, any shard count.
            plans = _generic_partition(total_rows, n_shards)
            cursor = 0
            for plan in plans:
                size = plan.n_rows
                weights = rng.normal(size=(size, n_cols)).astype(np_dtype)
                momentum = rng.normal(size=(size, n_cols)).astype(np_dtype) * 0.1
                cp.save_shard(directory, plan.rank, weights, momentum, step, start_row=cursor)
                cursor += size
            manifest = {
                "step": step,
                "total_rows": total_rows,
                "n_shards": n_shards,
                "n_cols": n_cols,
                "dtype": dtype,
            }
            cp.write_manifest(directory, manifest)
            self._reap_locked()
            return manifest

    # ---------------------------------------------------------- conversion

    def start_conversion(self, step: int, target_ranks: int) -> Job:
        with self._lock:
            if self._active_job_id is not None:
                raise ConversionInProgressError(
                    f"job {self._active_job_id} is already running; one conversion at a time"
                )
            if target_ranks < MIN_TARGET_RANKS or target_ranks > MAX_TARGET_RANKS:
                raise ConversionError(
                    f"target_ranks must be in [{MIN_TARGET_RANKS}, {MAX_TARGET_RANKS}]"
                )
            selectable = self.selectable_steps()
            if step not in selectable:
                raise ConversionError(
                    f"step {step} is not selectable; available complete steps: {selectable}"
                )
            # Only cheap, non-array checks up-front.  Full integrity
            # validation (missing rows / overlap / step labels) runs inside
            # the job so a bad source set is reported as a failed conversion
            # and rolled back, never as a half-created downloadable result.
            manifest = cp.read_manifest(cp.step_directory(self.root, step))
            if int(manifest["n_shards"]) != SOURCE_RANKS:
                raise ConversionError(
                    f"source must have {SOURCE_RANKS} ranks, step {step} has {manifest['n_shards']}"
                )
            total_rows = int(manifest["total_rows"])
            # Pre-compute the partition so the UI can show it immediately.
            plans = plan_partition(total_rows, target_ranks)
            job_id = uuid.uuid4().hex[:12]
            dest = cp.job_directory(self.root, job_id)
            os.makedirs(dest, exist_ok=True)
            job = Job(
                job_id=job_id,
                step=step,
                target_ranks=target_ranks,
                total_rows=total_rows,
                partition=[
                    {"rank": p.rank, "start_row": p.start_row, "end_row": p.end_row}
                    for p in plans
                ],
                dest_directory=dest,
            )
            self._jobs[job_id] = job
            self._active_job_id = job_id
            self._pinned_steps.add(step)
            job.thread = threading.Thread(
                target=self._run_job, args=(job,), name=f"convert-{job_id}", daemon=True
            )
            job.state = JOB_RUNNING
            job.started_at = time.time()
            job.thread.start()
            return job

    def _run_job(self, job: Job) -> None:
        try:
            def progress(done: int, total: int) -> None:
                with self._lock:
                    job.rows_done = done
                    job.total_rows = total

            def peak(rows: int) -> None:
                # Updated live, so a job that fails during validation still
                # reports the largest window it actually used.
                with self._lock:
                    if rows > job.peak_buffered_rows:
                        job.peak_buffered_rows = rows

            stats = convert(
                self.root,
                job.step,
                job.target_ranks,
                job.dest_directory,
                buffer_rows=self.buffer_rows,
                progress_cb=progress,
                peak_cb=peak,
            )
            with self._lock:
                job.state = JOB_SUCCESS
                job.peak_buffered_rows = stats.peak_buffered_rows
                job.rows_done = stats.rows_copied
                job.finished_at = time.time()
        except Exception as exc:  # reported through the job, never raised into the thread
            with self._lock:
                job.state = JOB_FAILED
                job.error = f"{type(exc).__name__}: {exc}"
                job.finished_at = time.time()
            # Ensure no half-written directory remains.
            if os.path.isdir(job.dest_directory):
                shutil.rmtree(job.dest_directory, ignore_errors=True)
        finally:
            with self._lock:
                self._active_job_id = None
                self._pinned_steps.discard(job.step)
                self._reap_locked()

    def get_job(self, job_id: str) -> Job:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise KeyError(job_id)
            return job

    def list_jobs(self) -> List[dict]:
        with self._lock:
            return [j.public_dict() for j in sorted(self._jobs.values(), key=lambda j: j.created_at)]

    def successful_job_or_raise(self, job_id: str) -> Job:
        job = self.get_job(job_id)
        if job.state != JOB_SUCCESS:
            raise JobNotReadyError(f"job {job_id} is {job.state}; downloads open only after success")
        if not os.path.isdir(job.dest_directory):
            raise JobNotReadyError(f"job {job_id} output directory is gone")
        return job

    def output_shard_path(self, job_id: str, rank: int, member: str) -> str:
        """Resolve a download path, only for finished successful jobs."""
        if member not in (cp.WEIGHTS_KEY, cp.MOMENTUM_KEY):
            raise KeyError(member)
        with self._lock:
            job = self.successful_job_or_raise(job_id)
            path = cp.shard_path(job.dest_directory, rank)
            if not os.path.isfile(path):
                raise FileNotFoundError(f"rank {rank} not found in job {job_id}")
            return path

    # ------------------------------------------------------------- reaping

    def _reap_locked(self) -> None:
        """Reclaim complete steps outside the two-newest high-water window.

        The retention window is the two highest step numbers ever observed
        (a monotonic high-water mark that does not slide when directories are
        deleted).  A step is deleted when it is both (a) outside that window
        and (b) not pinned by a running conversion.  Reaps run after every
        save and again in each job's ``finally`` block, so a source that was
        protected by a pin is reclaimed promptly once the job releases it.
        """
        on_disk = cp.list_complete_steps(self.root)
        self._known_steps.update(on_disk)
        # Rebuilt from every step ever seen, including ones already deleted:
        # a step that vanished while another was pinned still counts for the
        # age ordering, otherwise the pinned step would never leave the window.
        self._top_two = sorted(self._known_steps)[-KEEP_COMPLETE_STEPS:]
        keep_window = set(self._top_two)
        for step in on_disk:
            if step in keep_window or step in self._pinned_steps:
                continue
            shutil.rmtree(cp.step_directory(self.root, step), ignore_errors=True)


class ConversionInProgressError(Exception):
    pass


class JobNotReadyError(Exception):
    pass


def _generic_partition(total_rows: int, n_shards: int):
    """Contiguous even split; remainder rows go to the lowest ranks."""
    from .converter import TargetShardPlan

    if total_rows < n_shards:
        raise ValueError(f"cannot split {total_rows} rows across {n_shards} shards")
    q, r = divmod(total_rows, n_shards)
    plans = []
    cursor = 0
    for rank in range(n_shards):
        size = q + (1 if rank < r else 0)
        plans.append(TargetShardPlan(rank=rank, start_row=cursor, end_row=cursor + size))
        cursor += size
    return plans
