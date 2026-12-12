from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

DEFAULTS: dict[str, Any] = {
    "experiment": {"name": "comparison", "output_dir": "runs"},
    "dataset": {"images": "data/images", "recursive": True},
    "inference": {
        "confidence_threshold": 0.25,
        "min_confidence": 0.01,
        "iou_threshold": 0.7,
        "image_size": 640,
        "warmup_runs": 1,
        "fail_fast": False,
    },
    "visualization": {
        "save_annotated_images": True,
        "draw_masks": True,
        "draw_boxes": True,
        "show_confidence": True,
        "mask_alpha": 0.40,
    },
    "contact_sheets": {
        "enabled": True,
        "include_high_confidence": True,
        "include_low_confidence": True,
        "include_no_detections": False,
        "low_confidence_min": 0.01,
        "low_confidence_max": 0.25,
        "columns": 4,
        "tile_width": 360,
        "tile_height": 280,
        "label_height": 34,
        "padding": 10,
    },
    "benchmark": {"save_json": True, "save_csv": True},
    "models": [],
}


def _merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path).expanduser().resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as handle:
        user_config = yaml.safe_load(handle) or {}
    if not isinstance(user_config, dict):
        raise TypeError("The YAML config root must be a mapping.")
    config = _merge(DEFAULTS, user_config)
    validate_config(config)
    config["_config_dir"] = str(config_path.parent)
    return config


def validate_config(config: dict[str, Any]) -> None:
    models = config.get("models")
    if not isinstance(models, list) or not models:
        raise ValueError("Configure at least one entry under 'models'.")
    threshold = float(config["inference"]["confidence_threshold"])
    minimum = float(config["inference"]["min_confidence"])
    if not 0 <= minimum <= threshold <= 1:
        raise ValueError(
            "'inference.min_confidence' must be between 0 and "
            "'confidence_threshold', which must be <= 1."
        )
    sheets = config["contact_sheets"]
    low_min = float(sheets["low_confidence_min"])
    low_max = float(sheets["low_confidence_max"])
    if not 0 <= low_min < low_max <= 1:
        raise ValueError("Contact-sheet low-confidence bounds must satisfy 0 <= min < max <= 1.")
    if minimum > low_min:
        raise ValueError(
            "inference.min_confidence must be <= contact_sheets.low_confidence_min "
            "so the model does not discard detections needed for the review sheet."
        )
    if low_max > threshold:
        raise ValueError(
            "contact_sheets.low_confidence_max must be <= inference.confidence_threshold."
        )
    if int(sheets["columns"]) < 1:
        raise ValueError("contact_sheets.columns must be at least 1.")
    for index, model in enumerate(models):
        if not isinstance(model, dict):
            raise TypeError(f"models[{index}] must be a mapping.")
        if not model.get("name") or not model.get("type"):
            raise ValueError(f"models[{index}] needs both 'name' and 'type'.")
        if model["type"] not in {"yolo", "rfdetr", "custom"}:
            raise ValueError(
                f"Unsupported model type '{model['type']}'. Use 'yolo', 'rfdetr', or 'custom'."
            )


def resolve_path(value: str | Path, config: dict[str, Any]) -> Path:
    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    return (Path(config["_config_dir"]) / path).resolve()
