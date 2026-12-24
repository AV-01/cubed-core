"""One-shot headless decode worker for a video, scramble, and calibration.

This is the command-line equivalent of the workbench's Decode flow. It reuses
the same capture validation, native runner, result validation, and replay
check as the server, but runs without starting FastAPI or a browser. It is
suitable for a laptop, a Colab/Kaggle notebook, or a cluster batch allocation.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import sys
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .decode_jobs import (
    DECODE_JOB_TIMEOUT_SECONDS,
    DECODE_TERMINAL_STATES,
    DecodeJobError,
    DecodeJobService,
)
from .settings import DEFAULT_MAX_UPLOAD_BYTES, Settings
from .workspace import Workspace, WorkspaceError

WORKER_STATUS_SCHEMA = "cubed-core/decode-worker-summary-v1"


class DecodeWorkerError(RuntimeError):
    """A human-readable failure from local capture preparation or a decode job."""


def _cuda_available() -> bool:
    if importlib.util.find_spec("torch") is None:
        return False
    try:
        import torch
    except Exception:
        return False
    try:
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def resolve_device(requested: str) -> str:
    """Resolve auto/cpu/cuda without silently falling back from explicit CUDA."""

    if requested in {"cpu", "cuda"}:
        if requested == "cuda" and not _cuda_available():
            raise DecodeWorkerError(
                "CUDA decode was requested, but torch.cuda is unavailable. "
                "Use a CUDA-enabled environment or pass --device cpu."
            )
        return requested
    if requested != "auto":
        raise DecodeWorkerError("device must be auto, cpu, or cuda")
    return "cuda" if _cuda_available() else "cpu"


def _log_tail(value: str | None, *, limit: int = 12) -> str:
    if not value:
        return ""
    lines = value.splitlines()
    return "\n".join(lines[-limit:])


def _copy_optional(source: Path, destination: Path) -> None:
    if source.is_file() and not source.is_symlink():
        shutil.copyfile(source, destination)


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def run_worker(
    *,
    video: Path,
    scramble: str,
    calibration: Path,
    repo_root: Path | None = None,
    workspace: Path | None = None,
    output_dir: Path | None = None,
    device: str = "auto",
    camera_facing: str = "unknown",
    mirrored: bool = False,
    notes: str = "",
    stream: Any = None,
) -> dict[str, Any]:
    """Prepare a capture and run the complete local_camera_v1 decode on it."""

    log = stream if stream is not None else sys.stderr
    video = Path(video).expanduser().resolve()
    calibration = Path(calibration).expanduser().resolve()
    root = (
        Path(repo_root).expanduser().resolve()
        if repo_root is not None
        else Path(__file__).resolve().parents[2]
    )
    if not video.is_file():
        raise DecodeWorkerError(f"video not found: {video}")
    if not calibration.is_file():
        raise DecodeWorkerError(f"calibration not found: {calibration}")
    if not scramble or not scramble.strip():
        raise DecodeWorkerError("a starting scramble is required")
    selected_device = resolve_device(device)

    temporary_workspace: tempfile.TemporaryDirectory[str] | None = None
    if workspace is None:
        temporary_workspace = tempfile.TemporaryDirectory(prefix="cubed-worker-")
        workspace_path = Path(temporary_workspace.name)
    else:
        workspace_path = Path(workspace).expanduser().resolve()

    try:
        settings = Settings(
            repo_root=root,
            workspace=workspace_path,
            max_upload_bytes=DEFAULT_MAX_UPLOAD_BYTES,
            decode_mode="native",
            decode_device=selected_device,
        )
        settings.require_repository_layout()
        workspace_obj = Workspace(
            settings.workspace,
            max_upload_bytes=settings.max_upload_bytes,
        )
        print(f"[worker] importing capture (device={selected_device})", file=log, flush=True)
        try:
            with video.open("rb") as video_stream:
                receipt = workspace_obj.import_video(
                    video_stream,
                    filename=video.name,
                    source="import",
                    notes=notes,
                    scramble=scramble,
                    camera_facing=camera_facing,
                    mirrored=mirrored,
                )
            capture_id = str(receipt["recording_id"])
            with calibration.open("rb") as calibration_stream:
                workspace_obj.attach_json_sidecar(
                    capture_id,
                    calibration_stream,
                    kind="calibration",
                    calibration_display_name=calibration.name,
                )
            workspace_obj.seal_capture(capture_id, purpose="decode")
        except (OSError, WorkspaceError) as exc:
            raise DecodeWorkerError(str(exc)) from exc

        destination = (
            Path(output_dir).expanduser().resolve()
            if output_dir is not None
            else Path.cwd() / "decode-output" / capture_id
        )
        destination.mkdir(parents=True, exist_ok=True)

        service = DecodeJobService(settings, workspace_obj)
        job_id: str | None = None
        try:
            try:
                submitted = service.submit(capture_id)
            except (DecodeJobError, ValueError) as exc:
                raise DecodeWorkerError(str(exc)) from exc
            job_id = str(submitted["job_id"])
            print(f"[worker] job {job_id} submitted", file=log, flush=True)

            last_stage: str | None = None
            deadline = time.monotonic() + DECODE_JOB_TIMEOUT_SECONDS + 60
            while True:
                status = service.status(job_id)
                stage = status.get("stage") or status.get("status")
                if stage != last_stage:
                    print(f"[worker] {stage}", file=log, flush=True)
                    last_stage = stage
                if status["status"] in DECODE_TERMINAL_STATES:
                    break
                if time.monotonic() > deadline:
                    service.close()
                    raise DecodeWorkerError("decode job exceeded its client-side timeout")
                time.sleep(1.0)

            if status["status"] != "succeeded":
                failure = status.get("failure") or {}
                detail = (
                    f"{status.get('error') or failure.get('message') or status['status']}"
                )
                tail = _log_tail(status.get("log"))
                if tail:
                    detail = f"{detail}\n{tail}"
                raise DecodeWorkerError(f"decode job {job_id} failed: {detail}")

            payload = service.result(job_id)
            result = json.loads(payload.decode("utf-8"))
            job_dir = settings.workspace / "decode-jobs" / job_id
            result_path = destination / "decode-result.json"
            result_path.write_bytes(payload)
            _copy_optional(job_dir / "decode-receipt.json", destination / "decode-receipt.json")
            _copy_optional(job_dir / "runner.log", destination / "runner.log")
            _copy_optional(job_dir / "run-terminal.json", destination / "run-terminal.json")
        finally:
            service.close()

        replay = status.get("replay_check") or {}
        summary = {
            "schema": WORKER_STATUS_SCHEMA,
            "schema_version": 1,
            "status": status["status"],
            "outcome": status.get("outcome"),
            "device": selected_device,
            "job_id": job_id,
            "capture_id": capture_id,
            "video": str(video),
            "scramble": scramble.strip(),
            "moves": result.get("moves", []),
            "move_count": len(result.get("moves", [])),
            "result_status": result.get("status"),
            "endpoint": result.get("endpoint"),
            "replay_check": replay,
            "result_file": str(result_path),
            "artifacts": {
                name: str(destination / name)
                for name in ("decode-result.json", "decode-receipt.json", "summary.json")
            },
        }
        _write_json(destination / "summary.json", summary)
        print(
            f"[worker] completed: {summary['move_count']} moves; "
            f"replay_solved={replay.get('solved_reached')}; result={result_path}",
            file=log,
            flush=True,
        )
        return summary
    finally:
        if temporary_workspace is not None:
            temporary_workspace.cleanup()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cubed-core decode",
        description=(
            "Run camera-only move reconstruction on one video without the workbench UI."
        ),
    )
    parser.add_argument("--video", type=Path, required=True, help="original solve recording")
    parser.add_argument(
        "--scramble",
        required=True,
        help="exact starting scramble applied before the solve (e.g. \"R U R' ...\")",
    )
    parser.add_argument(
        "--calibration",
        type=Path,
        required=True,
        help=(
            "six-color CIELAB calibration/centroids JSON; the bundled flat "
            "calibration_gan12.json map is accepted"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="directory for decode-result.json, decode-receipt.json, summary.json",
    )
    parser.add_argument(
        "--workspace",
        type=Path,
        help="persistent worker workspace; default is a temporary directory",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="compute device (auto chooses CUDA when torch.cuda is available)",
    )
    parser.add_argument(
        "--camera-facing",
        choices=("front", "back", "external", "unknown"),
        default="unknown",
    )
    parser.add_argument("--mirrored", action="store_true")
    parser.add_argument("--notes", default="")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        summary = run_worker(
            video=args.video,
            scramble=args.scramble,
            calibration=args.calibration,
            workspace=args.workspace,
            output_dir=args.output_dir,
            device=args.device,
            camera_facing=args.camera_facing,
            mirrored=args.mirrored,
            notes=args.notes,
        )
    except DecodeWorkerError as exc:
        print(f"decode worker failed: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("decode worker interrupted; active job stopped", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"decode worker failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
