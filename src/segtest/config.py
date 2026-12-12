from __future__ import annotations

import json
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
        "draw_boxes": False,
        "show_confidence": True,
        "mask_alpha": 0.40,
        "instance_style": {
            "palette": "rainbow_unique",
            "outline": "both",
            "border_width_px": 2,
            "mask_fill": True,
            "mask_opacity": 0.35,
            "labels": {
                "format": "id_{index}",
                "placement": "top_legend",
                "style": "color_swatch",
                "size": "small",
            },
        },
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
        "tile_border": True,
        "tile_border_width": 2,
    },
    "benchmark": {"save_json": True, "save_csv": True},
    "comparison_report": {"large_difference": 20, "medium_difference": 5},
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

    validate_visual_style(config["visualization"].get("instance_style", {}), sheets)


def resolve_path(value: str | Path, config: dict[str, Any]) -> Path:
    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    return (Path(config["_config_dir"]) / path).resolve()


def apply_visual_style(config: dict[str, Any], style_path: str | Path | None) -> dict[str, Any]:
    """Apply the JSON exported by tools/visual-style-configurator.html."""
    if style_path is None:
        return config
    path = Path(style_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Visual style config not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        style = json.load(handle)
    if not isinstance(style, dict) or style.get("schema_version") != 1:
        raise ValueError("Visual style config must be a schema_version 1 JSON object.")
    visualization = style.get("visualization", {})
    contact_sheet = style.get("contact_sheet", {})
    if not isinstance(visualization, dict) or not isinstance(contact_sheet, dict):
        raise TypeError("visualization and contact_sheet must be JSON objects.")
    allowed_visual = {
        "palette",
        "outline",
        "border_width_px",
        "mask_fill",
        "mask_opacity",
        "labels",
    }
    unknown_visual = set(visualization) - allowed_visual
    if unknown_visual:
        raise ValueError(f"Unknown visualization style fields: {sorted(unknown_visual)}")
    allowed_sheet = {"columns", "tile_border", "tile_border_width_px"}
    unknown_sheet = set(contact_sheet) - allowed_sheet
    if unknown_sheet:
        raise ValueError(f"Unknown contact sheet style fields: {sorted(unknown_sheet)}")
    current = config["visualization"].setdefault("instance_style", {})
    config["visualization"]["instance_style"] = _merge(current, visualization)
    if "columns" in contact_sheet:
        config["contact_sheets"]["columns"] = int(contact_sheet["columns"])
    if "tile_border" in contact_sheet:
        config["contact_sheets"]["tile_border"] = bool(contact_sheet["tile_border"])
    if "tile_border_width_px" in contact_sheet:
        config["contact_sheets"]["tile_border_width"] = int(contact_sheet["tile_border_width_px"])
    validate_visual_style(config["visualization"]["instance_style"], config["contact_sheets"])
    return config


def validate_visual_style(style: dict[str, Any], sheets: dict[str, Any]) -> None:
    palette = style.get("palette", "rainbow_unique")
    if palette not in {"rainbow_unique", "high_contrast", "pastel_unique", "vivid_unique"}:
        raise ValueError(f"Unsupported visualization palette: {palette}")
    if style.get("outline", "both") not in {"bbox", "mask_contour", "both", "none"}:
        raise ValueError(
            "visualization.instance_style.outline must be bbox, mask_contour, both, or none."
        )
    if not 1 <= int(style.get("border_width_px", 2)) <= 8:
        raise ValueError("visualization.instance_style.border_width_px must be between 1 and 8.")
    opacity = float(style.get("mask_opacity", 0.35))
    if not 0 <= opacity <= 1:
        raise ValueError("visualization.instance_style.mask_opacity must be between 0 and 1.")
    labels = style.get("labels", {})
    if labels.get("placement", "top_legend") not in {
        "top_legend",
        "above_instance",
        "inside_instance",
        "none",
    }:
        raise ValueError("Unsupported visualization label placement.")
    if labels.get("style", "color_swatch") not in {
        "color_swatch",
        "colored_tag",
        "outline_tag",
        "plain_text",
    }:
        raise ValueError("Unsupported visualization label style.")
    if labels.get("size", "small") not in {"small", "medium", "large"}:
        raise ValueError("Unsupported visualization label size.")
    if int(sheets.get("columns", 4)) < 1:
        raise ValueError("contact_sheets.columns must be at least 1.")
    if not 1 <= int(sheets.get("tile_border_width", 2)) <= 8:
        raise ValueError("contact_sheets.tile_border_width must be between 1 and 8.")
