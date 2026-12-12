from __future__ import annotations

import colorsys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from segtest.types import Detection


def _instance_color(index: int, palette: str = "rainbow_unique") -> tuple[int, int, int]:
    """Return a repeatable per-instance BGR color from the configured palette."""
    presets = {
        "rainbow_unique": (0.92, 0.52, 0.0),
        "high_contrast": (1.0, 0.45, 18.0),
        "pastel_unique": (0.72, 0.76, 0.0),
        "vivid_unique": (0.90, 0.53 if index % 2 == 0 else 0.48, 0.0),
    }
    if palette not in presets:
        raise ValueError(f"Unknown instance color palette: {palette}")
    saturation, lightness, offset = presets[palette]
    hue = ((index * 137.508 + offset) % 360.0) / 360.0
    red, green, blue = colorsys.hls_to_rgb(hue, lightness, saturation)
    return (
        round(blue * 255),
        round(green * 255),
        round(red * 255),
    )


def _ordered_instances(
    detections: list[Detection],
    palette: str = "rainbow_unique",
    id_format: str = "id_{index}",
) -> list[tuple[Detection, str, tuple[int, int, int]]]:
    """Assign stable IDs and colors in top-to-bottom, then left-to-right order."""
    ordered = sorted(
        enumerate(detections),
        key=lambda item: (
            round(item[1].bbox[1], 2),
            round(item[1].bbox[0], 2),
            round(item[1].bbox[3], 2),
            round(item[1].bbox[2], 2),
            item[1].class_id,
            -item[1].confidence,
            item[0],
        ),
    )
    return [
        (
            detection,
            id_format.replace("{index}", str(index + 1)),
            _instance_color(index, palette),
        )
        for index, (_original_index, detection) in enumerate(ordered)
    ]


def _mask_array(mask: np.ndarray, image_shape: tuple[int, int]) -> np.ndarray:
    binary = np.asarray(mask).astype(bool)
    height, width = image_shape
    if binary.shape != (height, width):
        binary = cv2.resize(
            binary.astype(np.uint8),
            (width, height),
            interpolation=cv2.INTER_NEAREST,
        ).astype(bool)
    return binary


def _mask_polygons(
    mask: np.ndarray | None,
    image_shape: tuple[int, int],
    *,
    epsilon_px: float = 1.5,
    max_components: int = 24,
) -> list[list[list[int]]]:
    """Convert a binary instance mask to compact image-coordinate contours."""
    if mask is None:
        return []
    binary = _mask_array(mask, image_shape)
    contours, _ = cv2.findContours(
        binary.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:max_components]
    polygons: list[list[list[int]]] = []
    for contour in contours:
        if cv2.contourArea(contour) < 2.0:
            continue
        approximation = cv2.approxPolyDP(contour, epsilon_px, True)
        points = approximation.reshape(-1, 2)
        if len(points) >= 3:
            polygons.append([[int(x), int(y)] for x, y in points])
    return polygons


def build_visualization_frame(
    image_name: str,
    image_shape: tuple[int, ...],
    detections: list[Detection],
    *,
    confidence_threshold: float,
    palette: str = "rainbow_unique",
    id_format: str = "id_{index}",
) -> dict[str, Any]:
    """Build browser-consumable data from real predictions and instance masks."""
    height, width = image_shape[:2]
    selected = [d for d in detections if d.confidence >= confidence_threshold]
    instances = _ordered_instances(selected, palette, id_format)
    return {
        "image": Path(image_name).name,
        "width": int(width),
        "height": int(height),
        "detections": [
            {
                "id": instance_id,
                "confidence": round(float(detection.confidence), 6),
                "bbox_xyxy": [round(float(value), 3) for value in detection.bbox],
                "mask_polygons": _mask_polygons(detection.mask, (height, width)),
            }
            for detection, instance_id, _color in instances
        ],
    }


def _text_scale(size: str) -> float:
    return {"small": 0.43, "medium": 0.52, "large": 0.64}.get(size, 0.43)


def _draw_instance_table(
    image_width: int,
    instances: list[tuple[Detection, str, tuple[int, int, int]]],
    *,
    label_style: str = "color_swatch",
    label_size: str = "small",
) -> np.ndarray:
    """Create a compact top legend table with one color swatch per instance."""
    columns = max(1, min(8, image_width // 120))
    row_height = {"small": 28, "medium": 34, "large": 42}.get(label_size, 28)
    rows = max(1, (len(instances) + columns - 1) // columns)
    table_height = rows * row_height + 10
    table = np.full((table_height, image_width, 3), (32, 40, 51), dtype=np.uint8)
    cell_width = image_width / columns
    font_scale = _text_scale(label_size)
    font_thickness = 1 if label_size != "large" else 2

    for index, (_detection, instance_id, color) in enumerate(instances):
        row, column = divmod(index, columns)
        x = round(column * cell_width)
        right = round((column + 1) * cell_width)
        y = 5 + row * row_height
        swatch_size = min(17, row_height - 10)
        swatch_x = x + 8
        swatch_y = y + (row_height - swatch_size) // 2
        text_x = swatch_x + swatch_size + 8
        text_y = y + row_height // 2 + 5
        text_color = (245, 247, 250)

        if label_style == "colored_tag":
            cv2.rectangle(
                table,
                (x + 5, y + 2),
                (right - 5, y + row_height - 2),
                color,
                -1,
            )
            text_x = x + 12
            text_color = (18, 22, 28)
        elif label_style == "outline_tag":
            cv2.rectangle(
                table,
                (x + 5, y + 2),
                (right - 5, y + row_height - 2),
                color,
                2,
            )
            text_x = x + 12
        elif label_style == "plain_text":
            text_x = x + 9
        else:
            cv2.rectangle(
                table,
                (swatch_x, swatch_y),
                (swatch_x + swatch_size, swatch_y + swatch_size),
                color,
                -1,
            )
            cv2.rectangle(
                table,
                (swatch_x - 1, swatch_y - 1),
                (swatch_x + swatch_size + 1, swatch_y + swatch_size + 1),
                color,
                2,
            )

        cv2.putText(
            table,
            instance_id,
            (text_x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            text_color,
            font_thickness,
            cv2.LINE_AA,
        )

    return table


def _draw_label(
    image: np.ndarray,
    text: str,
    x: int,
    y: int,
    color: tuple[int, int, int],
    style: str,
    size: str,
) -> None:
    scale = _text_scale(size)
    thickness = 1 if size != "large" else 2
    (text_width, text_height), baseline = cv2.getTextSize(
        text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness
    )
    pad = 5
    width = text_width + pad * 2
    height = text_height + baseline + pad * 2
    x = max(0, min(x, image.shape[1] - width))
    y = max(height, min(y, image.shape[0]))
    left, top = x, y - height
    if style == "colored_tag":
        cv2.rectangle(image, (left, top), (left + width, y), color, -1)
        text_color = (15, 18, 22)
    elif style == "outline_tag":
        cv2.rectangle(image, (left, top), (left + width, y), color, 2)
        text_color = (255, 255, 255)
    else:
        text_color = (255, 255, 255)
    cv2.putText(
        image,
        text,
        (left + pad, y - pad - baseline),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        text_color,
        thickness,
        cv2.LINE_AA,
    )


def annotate_image(
    image: np.ndarray,
    detections: list[Detection],
    *,
    confidence_threshold: float = 0.25,
    draw_masks: bool = True,
    draw_boxes: bool = False,
    show_confidence: bool = False,
    mask_alpha: float = 0.4,
    style: dict[str, Any] | None = None,
) -> np.ndarray:
    """Render unique instance colors, outlines and an optional top ID menu."""
    style = style or {}
    palette = str(style.get("palette", "rainbow_unique"))
    outline = str(style.get("outline", "both" if draw_boxes else "mask_contour"))
    border_width = max(1, int(style.get("border_width_px", 2)))
    fill_enabled = bool(style.get("mask_fill", draw_masks))
    opacity = float(style.get("mask_opacity", mask_alpha))
    labels = style.get("labels", {})
    label_placement = str(labels.get("placement", "top_legend"))
    label_style = str(labels.get("style", "color_swatch"))
    label_size = str(labels.get("size", "small"))
    id_format = str(labels.get("format", "id_{index}"))

    if outline not in {"bbox", "mask_contour", "both", "none"}:
        raise ValueError(f"Unknown outline target: {outline}")
    if not 0.0 <= opacity <= 1.0:
        raise ValueError("visualization.instance_style.mask_opacity must be between 0 and 1.")
    selected = [d for d in detections if d.confidence >= confidence_threshold]
    instances = _ordered_instances(selected, palette, id_format)
    output = image.copy()
    overlay = output.copy()
    masks: dict[int, np.ndarray] = {}

    for detection, _instance_id, color in instances:
        if detection.mask is None:
            continue
        mask = _mask_array(detection.mask, output.shape[:2])
        masks[id(detection)] = mask
        if fill_enabled:
            overlay[mask] = color

    if fill_enabled and masks:
        output = cv2.addWeighted(overlay, opacity, output, 1.0 - opacity, 0)

    # Draw outlines after mask blending so the configured border width and color
    # remain crisp and are not diluted by the mask opacity.
    for detection, instance_id, color in instances:
        mask = masks.get(id(detection))
        if outline in {"mask_contour", "both"} and mask is not None:
            contours, _ = cv2.findContours(
                mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            cv2.drawContours(output, contours, -1, color, border_width, cv2.LINE_AA)

        if outline in {"bbox", "both"}:
            x1, y1, x2, y2 = (round(value) for value in detection.bbox)
            cv2.rectangle(
                output,
                (x1, y1),
                (x2, y2),
                color,
                border_width,
                cv2.LINE_AA,
            )

        if label_placement in {"above_instance", "inside_instance"}:
            x1, y1, _x2, _y2 = (round(value) for value in detection.bbox)
            label_y = y1 if label_placement == "above_instance" else y1 + 25
            _draw_label(
                output,
                instance_id,
                x1,
                label_y,
                color,
                label_style,
                label_size,
            )

    if label_placement == "top_legend":
        table = _draw_instance_table(
            output.shape[1],
            instances,
            label_style=label_style,
            label_size=label_size,
        )
        output = np.vstack((table, output))
    elif label_placement not in {"above_instance", "inside_instance", "none"}:
        raise ValueError(f"Unknown label placement: {label_placement}")

    return output


def make_thumbnail(image: np.ndarray, width: int, height: int) -> np.ndarray:
    """Downscale a rendered frame for contact-sheet storage."""
    source_h, source_w = image.shape[:2]
    scale = min(width / max(source_w, 1), height / max(source_h, 1))
    resized_w = max(1, int(source_w * scale))
    resized_h = max(1, int(source_h * scale))
    resized = cv2.resize(image, (resized_w, resized_h), interpolation=cv2.INTER_AREA)
    canvas = np.full((height, width, 3), 18, dtype=np.uint8)
    offset_x = (width - resized_w) // 2
    offset_y = (height - resized_h) // 2
    canvas[offset_y : offset_y + resized_h, offset_x : offset_x + resized_w] = resized
    return canvas


def make_contact_sheet(
    items: list[tuple[str, np.ndarray]],
    output_path: Path,
    *,
    columns: int = 4,
    tile_width: int = 360,
    tile_height: int = 280,
    label_height: int = 34,
    padding: int = 10,
    tile_border: bool = True,
    tile_border_width: int = 2,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not items:
        return
    columns = max(1, int(columns))
    rows = (len(items) + columns - 1) // columns
    sheet_width = columns * tile_width + (columns + 1) * padding
    sheet_height = rows * (tile_height + label_height) + (rows + 1) * padding
    sheet = np.full((sheet_height, sheet_width, 3), 30, dtype=np.uint8)

    for index, (caption, image) in enumerate(items):
        row, column = divmod(index, columns)
        x = padding + column * (tile_width + padding)
        y = padding + row * (tile_height + label_height + padding)
        cv2.putText(
            sheet,
            caption[:72],
            (x + 2, y + 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (245, 245, 245),
            1,
            cv2.LINE_AA,
        )
        tile = (
            image
            if image.shape[:2] == (tile_height, tile_width)
            else make_thumbnail(image, tile_width, tile_height)
        )
        tile_x, tile_y = x, y + label_height
        sheet[tile_y : tile_y + tile_height, tile_x : tile_x + tile_width] = tile
        if tile_border:
            cv2.rectangle(
                sheet,
                (tile_x, tile_y),
                (tile_x + tile_width - 1, tile_y + tile_height - 1),
                (220, 225, 232),
                max(1, int(tile_border_width)),
            )

    cv2.imwrite(str(output_path), sheet)


def confidence_band(
    detections: list[Detection],
    low: float,
    high: float,
    *,
    include_high_edge: bool = False,
) -> list[Detection]:
    if include_high_edge:
        return [d for d in detections if low <= d.confidence <= high]
    return [d for d in detections if low <= d.confidence < high]


def build_contact_sheets(
    model_results: dict[str, list[tuple[Path, np.ndarray | None, np.ndarray | None]]],
    output_dir: Path,
    config: dict,
) -> None:
    """Write sheets from compact thumbnails, not retained full-resolution masks."""
    output_dir.mkdir(parents=True, exist_ok=True)
    sheet_cfg = config["contact_sheets"]
    common = {
        "columns": int(sheet_cfg["columns"]),
        "tile_width": int(sheet_cfg["tile_width"]),
        "tile_height": int(sheet_cfg["tile_height"]),
        "label_height": int(sheet_cfg["label_height"]),
        "padding": int(sheet_cfg["padding"]),
        "tile_border": bool(sheet_cfg.get("tile_border", True)),
        "tile_border_width": int(sheet_cfg.get("tile_border_width", 2)),
    }

    for model_name, entries in model_results.items():
        safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in model_name)
        high_items = [
            (f"{path.name} | high confidence", high)
            for path, high, _low in entries
            if high is not None
        ]
        low_items = [
            (f"{path.name} | low confidence", low)
            for path, _high, low in entries
            if low is not None
        ]
        if sheet_cfg.get("include_high_confidence", True):
            make_contact_sheet(
                high_items, output_dir / f"{safe_name}_high_confidence.jpg", **common
            )
        if sheet_cfg.get("include_low_confidence", True):
            make_contact_sheet(low_items, output_dir / f"{safe_name}_low_confidence.jpg", **common)

    model_names = list(model_results)
    if len(model_names) > 1:
        indexed = {
            name: {path: (high, low) for path, high, low in entries}
            for name, entries in model_results.items()
        }
        comparison_high: list[tuple[str, np.ndarray]] = []
        comparison_low: list[tuple[str, np.ndarray]] = []
        for image_path, _high, _low in model_results[model_names[0]]:
            for name in model_names:
                prediction = indexed[name].get(image_path)
                if prediction is None:
                    continue
                high, low = prediction
                if high is not None:
                    comparison_high.append((f"{image_path.name} | {name} | high", high))
                if low is not None:
                    comparison_low.append((f"{image_path.name} | {name} | low", low))
        if sheet_cfg.get("include_high_confidence", True):
            make_contact_sheet(
                comparison_high,
                output_dir / "comparison_high_confidence.jpg",
                **common,
            )
        if sheet_cfg.get("include_low_confidence", True):
            make_contact_sheet(
                comparison_low,
                output_dir / "comparison_low_confidence.jpg",
                **common,
            )
