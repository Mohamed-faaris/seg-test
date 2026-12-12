import cv2
import numpy as np

from segtest import runner
from segtest.types import Detection


class FakeAdapter:
    def __init__(self, config):
        self.name = config["name"]
        self.load_ms = 2.0

    def load(self):
        return None

    def predict(self, image_path, min_confidence, inference):
        return [
            Detection(0, "confident", 0.91, (8, 8, 35, 35)),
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

    output = runner.run_experiment(config)
    sheets = output / "contact_sheets"
    assert (sheets / "model-a_high_confidence.jpg").is_file()
    assert (sheets / "model-a_low_confidence.jpg").is_file()
    assert (sheets / "comparison_high_confidence.jpg").is_file()
    assert (sheets / "comparison_low_confidence.jpg").is_file()
    assert (output / "metrics.json").is_file()
    assert (output / "benchmark.csv").is_file()
    assert (output / "model-a" / "annotated" / "sample.jpg").is_file()
