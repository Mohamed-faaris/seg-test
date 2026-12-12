from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import cv2

from segtest.types import Detection


class YOLOAdapter:
    """Ultralytics YOLO detection and instance-segmentation adapter."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.name = str(config["name"])
        self.model = None
        self.load_ms = 0.0

    def load(self) -> None:
        started = time.perf_counter()
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError(
                "YOLO support is optional. Install it with: uv sync --extra yolo"
            ) from exc
        weights = self.config.get("weights")
        if not weights:
            raise ValueError(f"Model '{self.name}' needs a 'weights' path.")
        self.model = YOLO(str(Path(weights).expanduser()))
        self.load_ms = (time.perf_counter() - started) * 1000

    def predict(
        self, image_path: Path, min_confidence: float, inference: dict[str, Any]
    ) -> list[Detection]:
        if self.model is None:
            self.load()
        options: dict[str, Any] = {
            "source": str(image_path),
            "conf": float(min_confidence),
            "iou": float(inference.get("iou_threshold", 0.7)),
            "imgsz": int(inference.get("image_size", 640)),
            "verbose": False,
            "save": False,
        }
        device = self.config.get("device")
        if device and device != "auto":
            options["device"] = device
        if self.config.get("task", "detect") == "segment":
            options["retina_masks"] = True
        result = self.model.predict(**options)[0]
        names = result.names or {}
        boxes = result.boxes
        masks = result.masks.data if result.masks is not None else None
        height, width = result.orig_shape
        detections: list[Detection] = []
        if boxes is None:
            return detections
        for index, box in enumerate(boxes):
            class_id = int(box.cls.item())
            confidence = float(box.conf.item())
            coords = tuple(float(value) for value in box.xyxy[0].tolist())
            mask = None
            if masks is not None and index < len(masks):
                mask_data = masks[index].detach().cpu().numpy()
                if mask_data.shape != (height, width):
                    mask_data = cv2.resize(
                        mask_data, (width, height), interpolation=cv2.INTER_NEAREST
                    )
                mask = mask_data >= 0.5
            class_name = (
                names.get(class_id, str(class_id))
                if isinstance(names, dict)
                else str(names[class_id])
            )
            detections.append(Detection(class_id, str(class_name), confidence, coords, mask))
        return detections
