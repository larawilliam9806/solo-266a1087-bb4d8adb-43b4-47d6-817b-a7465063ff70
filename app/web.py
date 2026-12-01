"""Flask application: checkpoint listing, conversion control and downloads."""

from __future__ import annotations

import os
import tempfile
import zipfile

from flask import (
    Flask,
    abort,
    jsonify,
    render_template,
    request,
    send_file,
)

from . import checkpoint as cp
from .converter import MAX_TARGET_RANKS, MIN_TARGET_RANKS, SOURCE_RANKS
from .manager import (
    CheckpointManager,
    ConversionError,
    ConversionInProgressError,
    JobNotReadyError,
)


def _silent_unlink(path: str) -> None:
    try:
        os.unlink(path)
    except OSError:
        pass


def create_app(root: str | None = None) -> Flask:
    app = Flask(__name__)
    data_root = root or os.environ.get("CHECKPOINT_ROOT") or os.path.join(
        os.getcwd(), "data"
    )
    manager = CheckpointManager(data_root)
    app.config["MANAGER"] = manager

    @app.errorhandler(cp.CheckpointError)
    def _handle_checkpoint_error(exc):
        return jsonify({"error": str(exc), "kind": "checkpoint_integrity"}), 422

    @app.errorhandler(ConversionError)
    def _handle_conversion_error(exc):
        return jsonify({"error": str(exc), "kind": "bad_request"}), 400

    @app.errorhandler(ConversionInProgressError)
    def _handle_busy(exc):
        return jsonify({"error": str(exc), "kind": "busy"}), 409

    @app.errorhandler(JobNotReadyError)
    def _handle_not_ready(exc):
        return jsonify({"error": str(exc), "kind": "not_ready"}), 409

    @app.get("/")
    def index():
        return render_template(
            "index.html",
            source_ranks=SOURCE_RANKS,
            min_ranks=MIN_TARGET_RANKS,
            max_ranks=MAX_TARGET_RANKS,
        )

    @app.get("/api/state")
    def api_state():
        steps = manager.selectable_steps()
        payload = []
        for step in steps:
            try:
                payload.append(manager.describe_step(step))
            except cp.CheckpointError as exc:
                payload.append({"step": step, "error": str(exc)})
        active = manager.active_job()
        return jsonify(
            {
                "selectable_steps": payload,
                "keep_last": 2,
                "all_complete_steps": manager.all_complete_steps(),
                "active_job": active.public_dict() if active else None,
                "jobs": manager.list_jobs(),
                "buffer_rows": manager.buffer_rows,
                "source_ranks": SOURCE_RANKS,
                "target_rank_range": [MIN_TARGET_RANKS, MAX_TARGET_RANKS],
            }
        )

    @app.post("/api/checkpoints")
    def api_save_checkpoint():
        body = request.get_json(silent=True) or {}
        try:
            step = int(body["step"])
            total_rows = int(body["total_rows"])
            n_cols = int(body.get("n_cols", 4))
            n_shards = int(body.get("n_shards", SOURCE_RANKS))
            dtype = str(body.get("dtype", "float32"))
            seed = body.get("seed")
        except (KeyError, TypeError, ValueError) as exc:
            return jsonify({"error": f"invalid parameter: {exc}"}), 400
        try:
            manifest = manager.save_checkpoint(
                step=step,
                total_rows=total_rows,
                n_cols=n_cols,
                n_shards=n_shards,
                dtype=dtype,
                seed=int(seed) if seed is not None else None,
            )
        except FileExistsError as exc:
            return jsonify({"error": str(exc)}), 409
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        return jsonify({"saved": manifest}), 201

    @app.post("/api/conversions")
    def api_start_conversion():
        body = request.get_json(silent=True) or {}
        try:
            step = int(body["step"])
            target_ranks = int(body["target_ranks"])
        except (KeyError, TypeError, ValueError) as exc:
            return jsonify({"error": f"invalid parameter: {exc}"}), 400
        try:
            job = manager.start_conversion(step, target_ranks)
        except KeyError:
            abort(404)
        return jsonify(job.public_dict()), 202

    @app.get("/api/conversions/<job_id>")
    def api_job_status(job_id):
        try:
            job = manager.get_job(job_id)
        except KeyError:
            abort(404)
        return jsonify(job.public_dict())

    @app.get("/api/conversions")
    def api_jobs():
        return jsonify({"jobs": manager.list_jobs()})

    @app.get("/api/conversions/<job_id>/download/<int:rank>/<member>")
    def api_download(job_id, rank, member):
        try:
            path = manager.output_shard_path(job_id, rank, member)
        except KeyError:
            abort(404)
        except JobNotReadyError as exc:
            return jsonify({"error": str(exc)}), 409
        except FileNotFoundError:
            abort(404)
        # Verify the requested member really is in the archive first.
        try:
            with zipfile.ZipFile(path) as zf:
                names = zf.namelist()
                member_name = f"{member}.npy"
                if member_name not in names:
                    abort(404)
                # Extract just that member so the download is one array.
                fd, tmp_path = tempfile.mkstemp(prefix=".dl.", suffix=".npy")
                os.close(fd)
                with zf.open(member_name) as src, open(tmp_path, "wb") as dst:
                    while True:
                        chunk = src.read(1 << 20)
                        if not chunk:
                            break
                        dst.write(chunk)
        except zipfile.BadZipFile:
            abort(404)

        label = "weights" if member == cp.WEIGHTS_KEY else "momentum"
        download_name = f"job_{job_id}_rank{rank}_{label}.npy"
        handled = open(tmp_path, "rb")
        try:
            response = send_file(
                handled, as_attachment=True, download_name=download_name,
                mimetype="application/octet-stream",
            )
        except Exception:
            handled.close()
            _silent_unlink(tmp_path)
            raise

        @response.call_on_close
        def _close_and_cleanup() -> None:
            handled.close()
            _silent_unlink(tmp_path)

        return response

    return app
