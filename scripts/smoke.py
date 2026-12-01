"""Self-contained end-to-end smoke run (used for manual verification).

Exercises the real Flask stack against a fresh temp directory:
seed -> convert -> concurrent save -> poll -> download -> row-wise compare
-> retention -> corruption -> failed job blocks downloads.
"""

from __future__ import annotations

import io
import os
import shutil
import tempfile
import time

import numpy as np

from app import checkpoint as cp
from app.web import create_app


def main() -> int:
    root = tempfile.mkdtemp(prefix="cp-smoke-")
    print(f"[smoke] data root: {root}")
    app = create_app(root)
    client = app.test_client()
    manager = app.config["MANAGER"]

    # Seed two 4-rank steps with a non-divisible row count.
    manager.save_checkpoint(step=1, total_rows=777, n_cols=5, seed=11)
    manager.save_checkpoint(step=2, total_rows=777, n_cols=5, seed=22)
    state = client.get("/api/state").get_json()
    assert [s["step"] for s in state["selectable_steps"]] == [1, 2]

    # Start conversion step 2 -> 2 ranks (777 = 389 + 388).
    res = client.post("/api/conversions", json={"step": 2, "target_ranks": 2})
    assert res.status_code == 202, res.data
    job_id = res.get_json()["job_id"]

    # Single-conversion guarantee.
    assert client.post("/api/conversions",
                       json={"step": 2, "target_ranks": 3}).status_code == 409

    # Saves keep working during the conversion.
    assert client.post("/api/checkpoints",
                       json={"step": 3, "total_rows": 50, "n_cols": 5, "n_shards": 4}
                       ).status_code == 201

    job = None
    for _ in range(200):
        job = client.get(f"/api/conversions/{job_id}").get_json()
        if job["state"] in ("success", "failed"):
            break
        time.sleep(0.02)
    assert job["state"] == "success", job
    assert job["peak_buffered_rows"] <= 256
    sizes = [p["end_row"] - p["start_row"] for p in job["partition"]]
    assert sizes == [389, 388]

    # Downloads reassemble to exactly the source arrays.
    src = cp.load_and_validate(cp.step_directory(root, 2), 2)
    src_w = np.concatenate([np.load(s.path)["weights"] for s in src.shards])
    src_m = np.concatenate([np.load(s.path)["momentum"] for s in src.shards])
    got_w, got_m = [], []
    for rank in range(2):
        for member, bucket in (("weights", got_w), ("momentum", got_m)):
            res = client.get(f"/api/conversions/{job_id}/download/{rank}/{member}")
            assert res.status_code == 200
            bucket.append(np.load(io.BytesIO(res.data)))
    np.testing.assert_array_equal(np.concatenate(got_w), src_w)
    np.testing.assert_array_equal(np.concatenate(got_m), src_m)
    print("[smoke] conversion output matches source row-by-row (777 = 389 + 388)")

    # Retention: step 1 fell out of the two-newest window.
    assert not os.path.exists(cp.step_directory(root, 1))
    assert manager.selectable_steps() == [2, 3]
    print("[smoke] retention keeps only the two newest complete steps")

    # Corruption -> failed job, rolled back, downloads blocked.
    bad_dir = cp.step_directory(root, 3)
    with np.load(cp.shard_path(bad_dir, 0)) as data:
        cp.save_shard(bad_dir, 0, data["weights"], data["momentum"],
                      step=99, start_row=int(data["start_row"]))
    res = client.post("/api/conversions", json={"step": 3, "target_ranks": 2})
    bad_id = res.get_json()["job_id"]
    for _ in range(200):
        bad = client.get(f"/api/conversions/{bad_id}").get_json()
        if bad["state"] in ("success", "failed"):
            break
        time.sleep(0.02)
    assert bad["state"] == "failed" and "step label 99" in bad["error"]
    assert client.get(f"/api/conversions/{bad_id}/download/0/weights").status_code == 409
    print("[smoke] corrupted step -> failed job, rollback, download blocked")

    shutil.rmtree(root, ignore_errors=True)
    print("[smoke] ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
