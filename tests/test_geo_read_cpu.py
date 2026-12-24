from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

pytest.importorskip("cv2")
np = pytest.importorskip("numpy")

from scripts import geo_read  # noqa: E402


def test_cpu_reads_resume_after_fully_occluded_frames(tmp_path, monkeypatch):
    calibration = tmp_path / "calibration.json"
    calibration.write_text(
        json.dumps(
            {
                "white": [230, 128, 128],
                "green": [160, 75, 154],
                "red": [120, 190, 170],
                "blue": [99, 132, 84],
                "orange": [145, 182, 189],
                "yellow": [200, 118, 202],
            }
        ),
        encoding="utf-8",
    )
    face = {
        "corners": np.array([[4, 4], [44, 4], [44, 44], [4, 44]], dtype=np.float32),
        "confidence": 0.99,
    }
    detections = iter([[], [face], [], [face]])
    monkeypatch.setattr(
        geo_read,
        "_LEGACY_CLIENT",
        SimpleNamespace(infer_faces=lambda frame, conf: next(detections)),
    )
    stage = geo_read.GeoReadStage(str(calibration), verbose=False)
    for frame_index in range(4):
        frame = np.full((48, 48, 3), 120 + frame_index * 10, dtype=np.uint8)
        stage.process_frame(frame_index, frame)
    reads, records = stage.finalize()

    assert sorted(reads) == [1, 3]
    assert records[0]["faces"] == records[2]["faces"] == 0
    assert records[1]["faces"] == records[3]["faces"] == 1
    # Motion must use the immediately preceding frame, including a frame where
    # the hand hid every face, rather than spanning the whole occlusion gap.
    assert reads[1][1] == reads[3][1] == 10.0
    assert np.asarray(reads[3][0][0][1]).shape == (9, 3)
