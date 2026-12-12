import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np

from segtest.models.rfdetr import RFDETRAdapter


def test_rfdetr_checkpoint_predictions_are_normalized(monkeypatch):
    mask = np.zeros((2, 20, 30), dtype=np.float32)
    mask[0, 2:10, 4:12] = 0.9
    result = SimpleNamespace(
        xyxy=np.asarray([[1, 2, 15, 18], [4, 5, 22, 19]], dtype=np.float32),
        confidence=np.asarray([0.84, 0.13], dtype=np.float32),
        class_id=np.asarray([0, 1]),
        mask=mask,
    )

    class FakePredictor:
        def __init__(self, source, **kwargs):
            self.class_names = ["part", "background"]
            self.source = source
            self.kwargs = kwargs

        def predict(self, image, threshold, include_source_image):
            assert threshold == 0.01
            assert include_source_image is False
            return result

    module = ModuleType("rfdetr")
    module.RFDETRInference = FakePredictor
    monkeypatch.setitem(sys.modules, "rfdetr", module)

    adapter = RFDETRAdapter({"name": "rf-seg", "weights": "/tmp/fake-model.onnx", "device": "cpu"})
    adapter.load()
    detections = adapter.predict(
        Path("/tmp/fake-image.jpg"),
        0.01,
        {"confidence_threshold": 0.25},
    )

    assert len(detections) == 2
    assert detections[0].class_name == "part"
    assert detections[0].confidence > 0.8
    assert detections[0].bbox == (1.0, 2.0, 15.0, 18.0)
    assert detections[0].mask is not None
    assert bool(detections[0].mask[5, 5]) is True
    assert detections[1].mask is not None
    assert bool(detections[1].mask.any()) is False
