from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from cubed_core import decode_worker
from cubed_core import workspace as workspace_module

REPO_ROOT = Path(__file__).resolve().parents[1]


def _fake_video(path: Path) -> None:
    path.write_bytes(b"fake-video-bytes")


def test_worker_prepares_capture_and_collects_result(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    flat_color_centroids_payload: dict[str, list[float]],
) -> None:
    monkeypatch.setattr(
        workspace_module,
        "probe_video",
        lambda _path: {
            "fps": 120.0,
            "width": 640,
            "height": 480,
            "frame_count": 12,
        },
    )
    video = tmp_path / "solve.mp4"
    calibration = tmp_path / "calibration.json"
    output = tmp_path / "output"
    workspace = tmp_path / "workspace"
    _fake_video(video)
    calibration.write_text(json.dumps(flat_color_centroids_payload), encoding="utf-8")

    observed: dict[str, Any] = {}

    class FakeService:
        def __init__(self, settings: Any, workspace_obj: Any) -> None:
            self.settings = settings
            self.workspace = workspace_obj
            observed["decode_device"] = settings.decode_device

        def submit(self, capture_id: str) -> dict[str, Any]:
            observed["capture_id"] = capture_id
            capture_dir = self.workspace.root / "captures" / capture_id
            receipt = json.loads((capture_dir / "capture.json").read_text(encoding="utf-8"))
            observed["sealed"] = receipt["state"] == "sealed"
            observed["calibration"] = receipt["calibration"]["schema"]
            return {"job_id": "a" * 32, "status": "queued"}

        def status(self, job_id: str) -> dict[str, Any]:
            assert job_id == "a" * 32
            return {
                "job_id": job_id,
                "status": "succeeded",
                "stage": "decode",
                "replay_check": {"performed": True, "solved_reached": True},
            }

        def result(self, job_id: str) -> bytes:
            assert job_id == "a" * 32
            return json.dumps(
                {
                    "schema": "cubed-core/decode-result-v1",
                    "status": "completed",
                    "moves": ["R", "U'"],
                    "endpoint": {"solved_reached": True},
                }
            ).encode("utf-8")

        def close(self) -> None:
            observed["closed"] = True

    monkeypatch.setattr(decode_worker, "DecodeJobService", FakeService)
    summary = decode_worker.run_worker(
        video=video,
        scramble="R U R' U'",
        calibration=calibration,
        repo_root=REPO_ROOT,
        workspace=workspace,
        output_dir=output,
        device="cpu",
        stream=None,
    )

    assert observed["sealed"] is True
    assert observed["calibration"] == "cubed-core/color-centroids-v1"
    assert observed["closed"] is True
    assert observed["decode_device"] == "cpu"
    assert summary["status"] == "succeeded"
    assert summary["move_count"] == 2
    assert summary["replay_check"]["solved_reached"] is True
    assert (output / "decode-result.json").is_file()
    assert (output / "summary.json").is_file()
    assert json.loads((output / "summary.json").read_text(encoding="utf-8"))["moves"] == ["R", "U'"]


def test_worker_rejects_missing_inputs_before_starting_a_job(tmp_path: Path) -> None:
    with pytest.raises(decode_worker.DecodeWorkerError, match="video not found"):
        decode_worker.run_worker(
            video=tmp_path / "missing.mp4",
            scramble="R",
            calibration=tmp_path / "calibration.json",
            repo_root=REPO_ROOT,
            device="cpu",
        )


def test_worker_reports_runner_failure_with_log_tail(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    flat_color_centroids_payload: dict[str, list[float]],
) -> None:
    monkeypatch.setattr(
        workspace_module,
        "probe_video",
        lambda _path: {"fps": 120.0, "width": 640, "height": 480},
    )
    video = tmp_path / "solve.mp4"
    calibration = tmp_path / "calibration.json"
    _fake_video(video)
    calibration.write_text(json.dumps(flat_color_centroids_payload), encoding="utf-8")

    class FailingService:
        def __init__(self, _settings: Any, _workspace: Any) -> None:
            pass

        def submit(self, _capture_id: str) -> dict[str, Any]:
            return {"job_id": "a" * 32, "status": "queued"}

        def status(self, _job_id: str) -> dict[str, Any]:
            return {
                "status": "failed",
                "stage": "reads",
                "error": "runner exited with status 7",
                "failure": {"code": "runner-exit"},
                "log": "\n".join(f"line {index}" for index in range(20)),
            }

        def close(self) -> None:
            pass

    monkeypatch.setattr(decode_worker, "DecodeJobService", FailingService)
    with pytest.raises(decode_worker.DecodeWorkerError, match="line 19"):
        decode_worker.run_worker(
            video=video,
            scramble="R",
            calibration=calibration,
            repo_root=REPO_ROOT,
            workspace=tmp_path / "workspace",
            output_dir=tmp_path / "output",
            device="cpu",
        )


def test_explicit_cuda_never_falls_back_to_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(decode_worker, "_cuda_available", lambda: False)
    with pytest.raises(decode_worker.DecodeWorkerError, match="CUDA decode was requested"):
        decode_worker.resolve_device("cuda")
    assert decode_worker.resolve_device("cpu") == "cpu"
    assert decode_worker.resolve_device("auto") == "cpu"
