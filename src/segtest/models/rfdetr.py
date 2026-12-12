from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from segtest.types import Detection

_DETECTION_VARIANTS = {
    "nano": "RFDETRNano",
    "small": "RFDETRSmall",
    "medium": "RFDETRMedium",
    "large": "RFDETRLarge",
    "atto": "RFDETRAtto",
    "femto": "RFDETRFemto",
    "pico": "RFDETRPico",
    "xl": "RFDETRXLarge",
    "2xl": "RFDETR2XLarge",
}
_SEGMENTATION_VARIANTS = {
    "nano": "RFDETRSegNano",
    "small": "RFDETRSegSmall",
    "medium": "RFDETRSegMedium",
    "large": "RFDETRSegLarge",
    "xl": "RFDETRSegXLarge",
    "2xl": "RFDETRSeg2XLarge",
}


class RFDETRAdapter:
    """Roboflow RF-DETR detection/segmentation adapter using its inference API."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.name = str(config["name"])
        self.predictor = None
        self.load_ms = 0.0
        self.class_names: Any = {}

    def load(self) -> None:
        started = time.perf_counter()
        try:
            import rfdetr
            from rfdetr import RFDETRInference
        except ImportError as exc:
            raise RuntimeError(
                "RF-DETR support is optional. Install it with: uv sync --extra rfdetr"
            ) from exc

        weights = self.config.get("weights")
        device = self.config.get("device", "auto")
        task = str(self.config.get("task", "detect")).lower()
        variant = str(self.config.get("variant", "nano")).lower()
        native_checkpoint = bool(
            weights and Path(weights).suffix.lower() in {".pt", ".pth", ".ckpt"}
        )

        if weights and not native_checkpoint:
            # Exported ONNX/OpenVINO/TensorRT/etc. artifacts use their format runtime.
            kwargs: dict[str, Any] = {}
            if device and device != "auto":
                kwargs["device"] = device
            self.predictor = RFDETRInference(str(Path(weights).expanduser()), **kwargs)
        else:
            variants = _SEGMENTATION_VARIANTS if task == "segment" else _DETECTION_VARIANTS
            class_name = variants.get(variant)
            if not class_name:
                raise ValueError(
                    f"Unsupported RF-DETR {task} variant '{variant}'. "
                    f"Available: {', '.join(variants)}"
                )
            model_class = getattr(rfdetr, class_name, None)
            if model_class is None:
                raise RuntimeError(
                    f"Installed rfdetr package does not expose {class_name}; "
                    "upgrade with 'uv pip install --upgrade rfdetr'."
                )

            if native_checkpoint:
                # Older best-total checkpoints may lack model_name, pretrain_weights,
                # and model_config. Select the architecture explicitly and load the
                # checkpoint through the variant constructor as RF-DETR recommends.
                checkpoint_path = str(Path(weights).expanduser())
                trust_checkpoint = bool(self.config.get("trust_checkpoint", False))
                import torch

                checkpoint = torch.load(
                    checkpoint_path,
                    map_location="cpu",
                    weights_only=not trust_checkpoint,
                )
                state = checkpoint.get("model") or checkpoint.get("state_dict") or {}
                class_head = state.get("class_embed.weight")
                inferred_classes = (
                    int(class_head.shape[0] - 1)
                    if class_head is not None and len(class_head.shape) == 2
                    else None
                )
                model_kwargs: dict[str, Any] = {
                    "pretrain_weights": checkpoint_path,
                    "trust_checkpoint": trust_checkpoint,
                }
                if device and device != "auto":
                    model_kwargs["device"] = device
                configured_classes = self.config.get("num_classes", inferred_classes)
                if configured_classes is not None:
                    model_kwargs["num_classes"] = int(configured_classes)
                for key in (
                    "resolution",
                    "num_queries",
                    "num_select",
                    "dec_layers",
                    "group_detr",
                    "num_windows",
                    "patch_size",
                    "positional_encoding_size",
                ):
                    if key in self.config:
                        model_kwargs[key] = self.config[key]
                model = model_class(**model_kwargs)
                self.inferred_num_classes = inferred_classes
            else:
                model_kwargs = {}
                if device and device != "auto":
                    model_kwargs["device"] = device
                model = model_class(**model_kwargs)

            # Eager mode avoids CPU compilation and is appropriate for this benchmark runner.
            self.predictor = model.inference(compile=False)

        self.class_names = (
            self.config.get("class_names") or getattr(self.predictor, "class_names", {}) or {}
        )
        self.load_ms = (time.perf_counter() - started) * 1000

    def predict(
        self, image_path: Path, min_confidence: float, inference: dict[str, Any]
    ) -> list[Detection]:
        if self.predictor is None:
            self.load()
        result = self.predictor.predict(
            str(image_path),
            threshold=float(min_confidence),
            include_source_image=False,
        )
        # RFDETRInference returns a supervision.Detections object for one image.
        raw_xyxy = getattr(result, "xyxy", None)
        raw_confidences = getattr(result, "confidence", None)
        raw_class_ids = getattr(result, "class_id", None)
        xyxy = np.asarray(raw_xyxy if raw_xyxy is not None else np.empty((0, 4)))
        confidences = np.asarray(
            raw_confidences if raw_confidences is not None else [], dtype=float
        )
        class_ids = np.asarray(raw_class_ids if raw_class_ids is not None else [], dtype=int)
        masks = getattr(result, "mask", None)
        names = self.class_names
        detections: list[Detection] = []
        for index, box in enumerate(xyxy):
            class_id = int(class_ids[index]) if index < len(class_ids) else -1
            confidence = float(confidences[index]) if index < len(confidences) else 0.0
            if isinstance(names, dict):
                class_name = names.get(class_id, str(class_id))
            elif isinstance(names, (list, tuple)) and 0 <= class_id < len(names):
                class_name = names[class_id]
            else:
                class_name = str(class_id)
            mask = None
            if masks is not None and index < len(masks):
                raw_mask = np.asarray(masks[index])
                mask = (
                    raw_mask >= 0.5
                    if np.issubdtype(raw_mask.dtype, np.floating)
                    else raw_mask.astype(bool)
                )
            detections.append(
                Detection(
                    class_id=class_id,
                    class_name=str(class_name),
                    confidence=confidence,
                    bbox=tuple(float(value) for value in box[:4]),
                    mask=mask,
                )
            )
        return detections
