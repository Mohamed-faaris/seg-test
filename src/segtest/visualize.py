from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np

from segtest.types import Detection


def _color(class_name: str) -> tuple[int, int, int]:
    digest = hashlib.sha1(class_name.encode("utf-8")).digest()
    return (70 + digest[0] % 186, 70 + digest[1] % 186, 70 + digest[2] % 186)


def annotate_image(
    image: np.ndarray,
    detections: list[Detection],
    *,
    confidence_threshold: float = 0.25,
    draw_masks: bool = True,
    draw_boxes: bool = True,
    show_confidence: bool = True,
    mask_alpha: float = 0.4,
) -> np.ndarray:
    output = image.copy()
    selected = [d for d in detections if d.confidence >= confidence_threshold]

    if draw_masks:
        overlay = output.copy()
        changed = False
        for detection in selected:
            if detection.mask is None:
                continue
            mask = np.asarray(detection.mask).astype(bool)
            if mask.shape != output.shape[:2]:
                mask = cv2.resize(
                    mask.astype(np.uint8),
                    (output.shape[1], output.shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                ).astype(bool)
            overlay[mask] = _color(detection.class_name)
            changed = True
        if changed:
            output = cv2.addWeighted(overlay, mask_alpha, output, 1.0 - mask_alpha, 0)

    if draw_boxes:
        for detection in selected:
            x1, y1, x2, y2 = (round(v) for v in detection.bbox)
            color = _color(detection.class_name)
            cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
            label = detection.class_name
            if show_confidence:
                label += f" {detection.confidence:.3f}"
            (text_width, text_height), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1
            )
            top = max(0, y1 - text_height - baseline - 6)
            cv2.rectangle(
                output,
                (x1, top),
                (x1 + text_width + 8, top + text_height + baseline + 6),
                color,
                -1,
            )
            cv2.putText(
                output,
                label,
                (x1 + 4, top + text_height + 1),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
    return output


def make_contact_sheet(
    items: list[tuple[str, np.ndarray]],
    output_path: Path,
    *,
    columns: int = 4,
    tile_width: int = 360,
    tile_height: int = 280,
    label_height: int = 34,
    padding: int = 10,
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

        source_h, source_w = image.shape[:2]
        scale = min(tile_width / max(source_w, 1), tile_height / max(source_h, 1))
        resized_w = max(1, int(source_w * scale))
        resized_h = max(1, int(source_h * scale))
        resized = cv2.resize(image, (resized_w, resized_h), interpolation=cv2.INTER_AREA)
        canvas = np.full((tile_height, tile_width, 3), 18, dtype=np.uint8)
        offset_x = (tile_width - resized_w) // 2
        offset_y = (tile_height - resized_h) // 2
        canvas[offset_y : offset_y + resized_h, offset_x : offset_x + resized_w] = resized
        sheet[y + label_height : y + label_height + tile_height, x : x + tile_width] = canvas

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
    model_results: dict[str, list[tuple[Path, list[Detection]]]],
    output_dir: Path,
    config: dict,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    inference_cfg = config["inference"]
    visual_cfg = config["visualization"]
    sheet_cfg = config["contact_sheets"]
    threshold = float(inference_cfg["confidence_threshold"])
    low_min = float(sheet_cfg["low_confidence_min"])
    low_max = min(float(sheet_cfg["low_confidence_max"]), threshold)

    for model_name, entries in model_results.items():
        safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in model_name)
        high_items: list[tuple[str, np.ndarray]] = []
        low_items: list[tuple[str, np.ndarray]] = []
        for image_path, detections in entries:
            original = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if original is None:
                continue
            high = [d for d in detections if d.confidence >= threshold]
            low = confidence_band(detections, low_min, low_max)
            if high or sheet_cfg.get("include_no_detections", False):
                rendered = annotate_image(
                    original,
                    high,
                    confidence_threshold=0.0,
                    draw_masks=bool(visual_cfg["draw_masks"]),
                    draw_boxes=bool(visual_cfg["draw_boxes"]),
                    show_confidence=bool(visual_cfg["show_confidence"]),
                    mask_alpha=float(visual_cfg["mask_alpha"]),
                )
                high_items.append((f"{image_path.name} | high={len(high)}", rendered))
            if low:
                rendered = annotate_image(
                    original,
                    low,
                    confidence_threshold=0.0,
                    draw_masks=bool(visual_cfg["draw_masks"]),
                    draw_boxes=bool(visual_cfg["draw_boxes"]),
                    show_confidence=bool(visual_cfg["show_confidence"]),
                    mask_alpha=float(visual_cfg["mask_alpha"]),
                )
                low_items.append(
                    (f"{image_path.name} | low={len(low)} ({low_min:.2f}-{low_max:.2f})", rendered)
                )

        common = {
            "columns": int(sheet_cfg["columns"]),
            "tile_width": int(sheet_cfg["tile_width"]),
            "tile_height": int(sheet_cfg["tile_height"]),
            "label_height": int(sheet_cfg["label_height"]),
            "padding": int(sheet_cfg["padding"]),
        }
        if sheet_cfg.get("include_high_confidence", True):
            make_contact_sheet(
                high_items, output_dir / f"{safe_name}_high_confidence.jpg", **common
            )
        if sheet_cfg.get("include_low_confidence", True):
            make_contact_sheet(low_items, output_dir / f"{safe_name}_low_confidence.jpg", **common)

    # Reload source images while assembling comparison sheets to keep RAM bounded.
    model_names = list(model_results)
    if len(model_names) > 1:
        indexed = {
            name: {path: detections for path, detections in entries}
            for name, entries in model_results.items()
        }
        comparison_high: list[tuple[str, np.ndarray]] = []
        comparison_low: list[tuple[str, np.ndarray]] = []
        for image_path, _ in model_results[model_names[0]]:
            original = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if original is None:
                continue
            for name in model_names:
                detections = indexed[name].get(image_path)
                if detections is None:
                    continue
                for bounds, target, band_name in (
                    ((threshold, 1.000001), comparison_high, "high"),
                    ((low_min, low_max), comparison_low, "low"),
                ):
                    selected = [d for d in detections if bounds[0] <= d.confidence < bounds[1]]
                    rendered = annotate_image(
                        original,
                        selected,
                        confidence_threshold=0.0,
                        draw_masks=bool(visual_cfg["draw_masks"]),
                        draw_boxes=bool(visual_cfg["draw_boxes"]),
                        show_confidence=bool(visual_cfg["show_confidence"]),
                        mask_alpha=float(visual_cfg["mask_alpha"]),
                    )
                    target.append(
                        (f"{image_path.name} | {name} | {band_name}={len(selected)}", rendered)
                    )
        common = {
            "columns": int(sheet_cfg["columns"]),
            "tile_width": int(sheet_cfg["tile_width"]),
            "tile_height": int(sheet_cfg["tile_height"]),
            "label_height": int(sheet_cfg["label_height"]),
            "padding": int(sheet_cfg["padding"]),
        }
        if sheet_cfg.get("include_high_confidence", True):
            make_contact_sheet(
                comparison_high, output_dir / "comparison_high_confidence.jpg", **common
            )
        if sheet_cfg.get("include_low_confidence", True):
            make_contact_sheet(
                comparison_low, output_dir / "comparison_low_confidence.jpg", **common
            )
