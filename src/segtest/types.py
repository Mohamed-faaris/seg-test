from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(slots=True)
class Detection:
    """A normalized object detection; mask, when present, is HxW boolean/uint8."""

    class_id: int
    class_name: str
    confidence: float
    bbox: tuple[float, float, float, float]
    mask: np.ndarray | None = None

    def to_dict(self, include_mask: bool = False) -> dict[str, Any]:
        result: dict[str, Any] = {
            "class_id": int(self.class_id),
            "class_name": self.class_name,
            "confidence": round(float(self.confidence), 6),
            "bbox_xyxy": [round(float(value), 3) for value in self.bbox],
        }
        if include_mask and self.mask is not None:
            result["mask_shape"] = list(self.mask.shape)
        return result


@dataclass(slots=True)
class ImagePrediction:
    image_path: str
    model_name: str
    detections: list[Detection] = field(default_factory=list)
    inference_ms: float = 0.0
    load_ms: float = 0.0
    rss_mb: float | None = None
    cpu_percent: float | None = None
    gpu_utilization_percent: float | None = None
    gpu_memory_mb: float | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "image": self.image_path,
            "model": self.model_name,
            "inference_ms": round(self.inference_ms, 3),
            "detections": [detection.to_dict() for detection in self.detections],
            "detection_count": len(self.detections),
            "rss_mb": round(self.rss_mb, 2) if self.rss_mb is not None else None,
            "cpu_percent": round(self.cpu_percent, 2) if self.cpu_percent is not None else None,
            "gpu_utilization_percent": self.gpu_utilization_percent,
            "gpu_memory_mb": self.gpu_memory_mb,
            "error": self.error,
        }
