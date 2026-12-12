import csv

import cv2
import numpy as np
import pytest

from segtest import runner
from segtest.types import Detection


class FakeAdapter:
    def __init__(self, config):
        self.name = config["name"]
        self.load_ms = 2.0

    def load(self):
        return None

    def predict(self, image_path, min_confidence, inference):
        mask = np.zeros((80, 100), dtype=np.uint8)
        mask[9:34, 9:34] = 1
        return [
            Detection(0, "confident", 0.91, (8, 8, 35, 35), mask),
            Detection(1, "uncertain", 0.12, (30, 15, 58, 50)),
        ]


def test_runner_builds_low_confidence_and_cross_model_sheets(tmp_path, monkeypatch):
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    image = np.zeros((80, 100, 3), dtype=np.uint8)
    cv2.imwrite(str(image_dir / "sample.png"), image)

    monkeypatch.setattr(runner, "create_adapter", lambda cfg: FakeAdapter(cfg))
    config = {
        "_config_dir": str(tmp_path),
        "experiment": {"name": "integration", "output_dir": str(tmp_path / "runs")},
        "dataset": {"images": str(image_dir), "recursive": True},
        "inference": {
            "confidence_threshold": 0.25,
            "min_confidence": 0.01,
            "warmup_runs": 0,
            "fail_fast": True,
        },
        "visualization": {
            "save_annotated_images": True,
            "draw_masks": True,
            "draw_boxes": True,
            "show_confidence": True,
            "mask_alpha": 0.4,
        },
        "contact_sheets": {
            "enabled": True,
            "include_high_confidence": True,
            "include_low_confidence": True,
            "include_no_detections": False,
            "low_confidence_min": 0.01,
            "low_confidence_max": 0.25,
            "columns": 2,
            "tile_width": 120,
            "tile_height": 100,
            "label_height": 30,
            "padding": 4,
        },
        "benchmark": {"save_json": True, "save_csv": True},
        "models": [
            {"name": "model-a", "type": "custom"},
            {"name": "model-b", "type": "custom"},
        ],
    }

    output = runner.run_experiment(config, comparison=True)
    sheets = output / "contact_sheets"
    assert (sheets / "model-a_high_confidence.jpg").is_file()
    assert (sheets / "model-a_low_confidence.jpg").is_file()
    assert (sheets / "comparison_high_confidence.jpg").is_file()
    assert (sheets / "comparison_low_confidence.jpg").is_file()
    assert (output / "metrics.json").is_file()
    assert (output / "benchmark.csv").is_file()
    assert (output / "comparison_report.html").is_file()
    assert (output / "comparison_data.json").is_file()
    assert (output / "comparison.csv").is_file()
    assert (output / "model-a" / "annotated" / "sample.jpg").is_file()
    visual_data = output / "model-a" / "visualization_data.json"
    assert visual_data.is_file()
    import json

    payload = json.loads(visual_data.read_text())
    assert payload["image_root"] == str(image_dir.resolve())
    assert payload["frames"][0]["image"] == "sample.png"
    assert payload["frames"][0]["detections"][0]["id"] == "id_1"
    assert payload["frames"][0]["detections"][0]["mask_polygons"]


def test_collect_images_preserves_manifest_priority_order_and_checks_paths(tmp_path):
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    image_a = image_dir / "first.jpg"
    image_b = image_dir / "second.jpg"
    image_a.write_bytes(b"image-a")
    image_b.write_bytes(b"image-b")
    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image", "priority"])
        writer.writerow(["images/second.jpg", 9])
        writer.writerow(["images/first.jpg", 3])

    config = {"_config_dir": str(tmp_path)}
    result = runner.collect_images(
        {"images": str(image_dir), "manifest": str(manifest), "recursive": False},
        config,
    )
    assert result == [image_b.resolve(), image_a.resolve()]


def test_collect_images_rejects_manifest_path_traversal(tmp_path):
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    outside = tmp_path / "outside.jpg"
    outside.write_bytes(b"not-an-image")
    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image"])
        writer.writerow(["../outside.jpg"])

    config = {"_config_dir": str(tmp_path)}
    with pytest.raises(ValueError, match="escapes"):
        runner.collect_images(
            {"images": str(image_dir), "manifest": str(manifest)},
            config,
        )
