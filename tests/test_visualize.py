from pathlib import Path

import cv2
import numpy as np

from segtest.types import Detection
from segtest.visualize import annotate_image, confidence_band, make_contact_sheet


def test_confidence_band_uses_low_inclusive_high_exclusive():
    detections = [
        Detection(0, "low", 0.02, (1, 1, 10, 10)),
        Detection(0, "edge", 0.25, (1, 1, 10, 10)),
        Detection(0, "high", 0.80, (1, 1, 10, 10)),
    ]
    selected = confidence_band(detections, 0.01, 0.25)
    assert [item.class_name for item in selected] == ["low"]


def test_annotate_image_draws_box_and_mask():
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    mask = np.zeros((64, 64), dtype=bool)
    mask[10:30, 10:30] = True
    detection = Detection(0, "object", 0.9, (8, 8, 32, 32), mask)
    result = annotate_image(image, [detection], confidence_threshold=0.25)
    assert result.shape == image.shape
    assert np.any(result != image)


def test_contact_sheet_is_written(tmp_path: Path):
    image = np.zeros((40, 60, 3), dtype=np.uint8)
    target = tmp_path / "sheet.jpg"
    make_contact_sheet(
        [("sample.jpg | high=1", image)],
        target,
        columns=1,
        tile_width=100,
        tile_height=80,
    )
    assert target.is_file()
    saved = cv2.imread(str(target))
    assert saved is not None
    assert saved.shape[1] > 100
