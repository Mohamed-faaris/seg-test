from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

from segtest.types import Detection


class CustomAdapter:
    """Adapter hook for project-specific PyTorch/ONNX models.

    Configure factory as "your_package.module:load_model". The factory receives
    the model config and returns an object with predict(image_path, min_confidence).
    predict() may return segtest.types.Detection objects or dictionaries.
    """

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.name = str(config["name"])
        self.model = None
        self.load_ms = 0.0

    def load(self) -> None:
        import time

        started = time.perf_counter()
        target = str(self.config.get("factory", ""))
        if ":" not in target:
            raise ValueError(f"Custom model '{self.name}' needs factory='module.path:load_model'.")
        module_name, function_name = target.split(":", 1)
        factory = getattr(importlib.import_module(module_name), function_name)
        self.model = factory(self.config)
        self.load_ms = (time.perf_counter() - started) * 1000

    def predict(
        self, image_path: Path, min_confidence: float, inference: dict[str, Any]
    ) -> list[Detection]:
        if self.model is None:
            self.load()
        outputs = self.model.predict(image_path, min_confidence)
        detections: list[Detection] = []
        for item in outputs:
            if isinstance(item, Detection):
                detections.append(item)
            else:
                detections.append(
                    Detection(
                        class_id=int(item.get("class_id", -1)),
                        class_name=str(item.get("class_name", item.get("class_id", "unknown"))),
                        confidence=float(item["confidence"]),
                        bbox=tuple(float(value) for value in item["bbox"]),
                        mask=item.get("mask"),
                    )
                )
        return detections
