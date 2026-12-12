import json

import cv2

from segtest.visualizer import _load_visualization


def test_builtin_visualizer_baseline_uses_real_sample_frames_and_masks():
    data, image_root, source_label = _load_visualization(None, None, None)

    assert data["image_count"] == 4
    assert "baseline" in source_label.lower()
    assert image_root.is_dir()
    assert len(data["frames"]) == 4

    for frame in data["frames"]:
        image_path = image_root / frame["image"]
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        assert image is not None
        assert image.shape[:2] == (frame["height"], frame["width"])
        assert frame["detections"]
        assert all(detection["mask_polygons"] for detection in frame["detections"])


def test_visualizer_loads_a_selected_model_and_explicit_image_folder(tmp_path):
    run_dir = tmp_path / "sample-run"
    model_dir = run_dir / "model-a"
    model_dir.mkdir(parents=True)
    image_root = tmp_path / "rgb"
    image_root.mkdir()
    (image_root / "frame.jpg").write_bytes(b"sample")
    payload = {
        "schema_version": 1,
        "model": "model-a",
        "confidence_threshold": 0.25,
        "image_count": 1,
        "frames": [{"image": "frame.jpg", "width": 1, "height": 1, "detections": []}],
    }
    (model_dir / "visualization_data.json").write_text(json.dumps(payload))

    loaded, loaded_root, label = _load_visualization(run_dir, "model-a", image_root)

    assert loaded["model"] == "model-a"
    assert loaded_root == image_root.resolve()
    assert "model-a" in label


def test_visualizer_rejects_old_run_without_image_root_or_override(tmp_path):
    model_dir = tmp_path / "model-a"
    model_dir.mkdir()
    payload = {
        "schema_version": 1,
        "model": "model-a",
        "frames": [{"image": "frame.jpg", "width": 1, "height": 1, "detections": []}],
    }
    (model_dir / "visualization_data.json").write_text(json.dumps(payload))

    import pytest

    with pytest.raises(ValueError, match="Pass --images"):
        _load_visualization(tmp_path, None, None)
