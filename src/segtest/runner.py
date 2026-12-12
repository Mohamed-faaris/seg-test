from __future__ import annotations

import csv
import glob
import json
import math
import os
import resource
import statistics
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import psutil

from segtest.config import resolve_path
from segtest.models import create_adapter
from segtest.report import generate_comparison_report
from segtest.types import ImagePrediction
from segtest.visualize import (
    annotate_image,
    build_contact_sheets,
    build_visualization_frame,
    make_thumbnail,
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def collect_images(dataset_cfg: dict[str, Any], config: dict[str, Any]) -> list[Path]:
    source = resolve_path(dataset_cfg["images"], config)
    recursive = bool(dataset_cfg.get("recursive", True))
    manifest_value = dataset_cfg.get("manifest")
    depth_value = dataset_cfg.get("depth_images")

    if depth_value and not manifest_value:
        raise ValueError("dataset.depth_images requires dataset.manifest for RGB/depth pairing.")

    if manifest_value:
        manifest_path = resolve_path(manifest_value, config)
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Dataset manifest not found: {manifest_path}")
        manifest_root = manifest_path.parent
        depth_root = resolve_path(depth_value, config) if depth_value else None
        ordered_images: list[Path] = []
        seen: set[Path] = set()
        depth_pairs = 0

        with manifest_path.open("r", newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames or "image" not in reader.fieldnames:
                raise ValueError(
                    f"Dataset manifest must contain an 'image' column: {manifest_path}"
                )
            if depth_root and "depth" not in reader.fieldnames:
                raise ValueError(
                    f"Dataset manifest must contain a 'depth' column for RGB-D pairing: {manifest_path}"
                )

            for row_number, row in enumerate(reader, start=2):
                relative_path = (row.get("image") or "").strip()
                if not relative_path:
                    raise ValueError(f"Empty image path in {manifest_path}, row {row_number}")
                image_path = (manifest_root / relative_path).resolve()
                if source.is_dir() and not image_path.is_relative_to(source.resolve()):
                    raise ValueError(
                        f"Manifest image escapes dataset.images directory at row {row_number}: "
                        f"{relative_path}"
                    )
                if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue
                if not image_path.is_file():
                    raise FileNotFoundError(
                        f"Manifest image missing at row {row_number}: {image_path}"
                    )
                if image_path in seen:
                    raise ValueError(
                        f"Duplicate image in manifest at row {row_number}: {image_path}"
                    )

                if depth_root:
                    depth_relative = (row.get("depth") or "").strip()
                    if not depth_relative:
                        raise ValueError(f"Empty depth path in {manifest_path}, row {row_number}")
                    depth_path = (manifest_root / depth_relative).resolve()
                    if not depth_path.is_relative_to(depth_root.resolve()):
                        raise ValueError(
                            f"Manifest depth path escapes dataset.depth_images at row {row_number}: "
                            f"{depth_relative}"
                        )
                    if not depth_path.is_file():
                        raise FileNotFoundError(
                            f"Manifest depth image missing at row {row_number}: {depth_path}"
                        )
                    rgb = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
                    depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
                    if rgb is None:
                        raise ValueError(
                            f"Could not read RGB image at manifest row {row_number}: {image_path}"
                        )
                    if depth is None:
                        raise ValueError(
                            f"Could not read depth image at manifest row {row_number}: {depth_path}"
                        )
                    if depth.ndim != 2 or depth.dtype != np.uint16:
                        raise ValueError(
                            f"Expected 16-bit single-channel depth PNG at row {row_number}, "
                            f"got shape={depth.shape}, dtype={depth.dtype}"
                        )
                    if rgb.shape[:2] != depth.shape[:2]:
                        raise ValueError(
                            f"RGB/depth dimensions differ at row {row_number}: "
                            f"{rgb.shape[:2]} vs {depth.shape[:2]}"
                        )
                    depth_pairs += 1

                seen.add(image_path)
                ordered_images.append(image_path)

        images = ordered_images
        if depth_root:
            print(f"Validated aligned 16-bit RGB/depth pairs: {depth_pairs}")
    else:
        if source.is_file():
            candidates = [source]
        elif source.is_dir():
            iterator = source.rglob("*") if recursive else source.glob("*")
            candidates = [path for path in iterator if path.is_file()]
        else:
            candidates = [Path(item) for item in glob.glob(str(source), recursive=recursive)]
        images = sorted(
            path.resolve() for path in candidates if path.suffix.lower() in IMAGE_EXTENSIONS
        )

    if not images:
        raise FileNotFoundError(
            f"No supported images found from dataset.images={dataset_cfg['images']!r}"
        )
    return images


def _peak_rss_mb() -> float:
    # Linux reports ru_maxrss in KiB; macOS reports bytes.
    value = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return value / (1024 if os.name == "posix" else 1024 * 1024)


def _safe_name(value: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in value)


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def run_experiment(config: dict[str, Any], *, comparison: bool = False) -> Path:
    if comparison and len(config.get("models", [])) < 2:
        raise ValueError("Compare mode requires at least two configured models.")
    images = collect_images(config["dataset"], config)
    experiment_name = _safe_name(str(config["experiment"].get("name", "experiment")))
    output_root = resolve_path(config["experiment"].get("output_dir", "runs"), config)
    run_dir = output_root / f"{experiment_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=True)

    inference_cfg = config["inference"]
    visualization_cfg = config["visualization"]
    sheet_cfg = config["contact_sheets"]
    confidence_threshold = float(inference_cfg["confidence_threshold"])
    minimum_confidence = float(inference_cfg["min_confidence"])
    low_min = float(sheet_cfg["low_confidence_min"])
    low_max = min(float(sheet_cfg["low_confidence_max"]), confidence_threshold)
    warmup_runs = max(0, int(inference_cfg.get("warmup_runs", 0)))
    contact_sheets_enabled = bool(sheet_cfg.get("enabled", True))
    process = psutil.Process()
    model_summaries: list[dict[str, Any]] = []
    model_results: dict[str, list[tuple[Path, np.ndarray | None, np.ndarray | None]]] = {}
    prediction_records: list[dict[str, Any]] = []

    print(f"Images: {len(images)} | Models: {len(config['models'])}")
    print(f"Review floor: {minimum_confidence:.3f} | Report threshold: {confidence_threshold:.3f}")
    print(f"Output: {run_dir}")

    for model_config in config["models"]:
        runtime_config = dict(model_config)
        weights = runtime_config.get("weights")
        if weights:
            candidate = resolve_path(weights, config)
            if candidate.exists():
                runtime_config["weights"] = str(candidate)

        model_name = str(runtime_config["name"])
        model_dir = run_dir / _safe_name(model_name)
        model_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n[{model_name}] loading...")
        adapter = create_adapter(runtime_config)
        try:
            adapter.load()
        except Exception as exc:
            if inference_cfg.get("fail_fast", False):
                raise
            error = f"Model load failed: {type(exc).__name__}: {exc}"
            print(f"  ERROR: {error}")
            model_summaries.append(
                {
                    "model": model_name,
                    "type": runtime_config["type"],
                    "status": "load_failed",
                    "error": error,
                }
            )
            continue

        print(f"  loaded in {adapter.load_ms:.1f} ms")
        if warmup_runs:
            try:
                for _ in range(warmup_runs):
                    adapter.predict(images[0], minimum_confidence, inference_cfg)
            except (RuntimeError, ValueError, TypeError, OSError, ImportError) as exc:
                print(f"  warm-up warning: {type(exc).__name__}: {exc}")

        model_prediction_records: list[dict[str, Any]] = []
        visualization_frames: list[dict[str, Any]] = []
        instance_style = dict(visualization_cfg.get("instance_style", {}))
        if not instance_style:
            instance_style = {
                "palette": "rainbow_unique",
                "outline": "both" if visualization_cfg.get("draw_boxes", False) else "mask_contour",
                "border_width_px": 2,
                "mask_fill": bool(visualization_cfg.get("draw_masks", True)),
                "mask_opacity": float(visualization_cfg.get("mask_alpha", 0.4)),
                "labels": {
                    "format": "id_{index}",
                    "placement": "top_legend",
                    "style": "color_swatch",
                    "size": "small",
                },
            }
        render_entries: list[tuple[Path, np.ndarray | None, np.ndarray | None]] = []
        annotated_dir = model_dir / "annotated"
        if visualization_cfg.get("save_annotated_images", True):
            annotated_dir.mkdir(exist_ok=True)

        inference_times: list[float] = []
        successful_images = 0
        failed_images = 0
        processed_images = 0
        high_count = 0
        low_count = 0

        for index, image_path in enumerate(images, start=1):
            original = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if original is None:
                print(f"  [{index}/{len(images)}] unreadable image: {image_path}")
                failed_images += 1
                continue

            process.cpu_percent(interval=None)
            started = time.perf_counter()
            error_message = None
            try:
                detections = adapter.predict(image_path, minimum_confidence, inference_cfg)
            except Exception as exc:
                detections = []
                error_message = f"{type(exc).__name__}: {exc}"
                if inference_cfg.get("fail_fast", False):
                    raise
                print(f"  [{index}/{len(images)}] ERROR {image_path.name}: {error_message}")

            elapsed_ms = (time.perf_counter() - started) * 1000
            inference_times.append(elapsed_ms)
            processed_images += 1
            if error_message is None:
                successful_images += 1
            else:
                failed_images += 1

            memory = process.memory_info().rss / (1024 * 1024)
            cpu_percent = process.cpu_percent(interval=None)
            record = ImagePrediction(
                image_path=str(image_path),
                model_name=model_name,
                detections=detections,
                inference_ms=elapsed_ms,
                load_ms=adapter.load_ms,
                rss_mb=memory,
                cpu_percent=cpu_percent,
                error=error_message,
            )
            prediction_item = record.to_dict()
            model_prediction_records.append(prediction_item)
            prediction_records.append(prediction_item)

            high = [d for d in detections if d.confidence >= confidence_threshold]
            low = [d for d in detections if low_min <= d.confidence < low_max]
            visualization_frames.append(
                build_visualization_frame(
                    image_path.name,
                    original.shape,
                    high,
                    confidence_threshold=0.0,
                    palette=str(instance_style.get("palette", "rainbow_unique")),
                    id_format=str(instance_style.get("labels", {}).get("format", "id_{index}")),
                )
            )
            high_count += len(high)
            low_count += len(low)

            if visualization_cfg.get("save_annotated_images", True):
                rendered = annotate_image(
                    original,
                    detections,
                    confidence_threshold=confidence_threshold,
                    draw_masks=bool(visualization_cfg["draw_masks"]),
                    draw_boxes=bool(visualization_cfg["draw_boxes"]),
                    style=instance_style,
                )
                cv2.imwrite(str(annotated_dir / f"{image_path.stem}.jpg"), rendered)

            if contact_sheets_enabled:
                tile_width = int(sheet_cfg["tile_width"])
                tile_height = int(sheet_cfg["tile_height"])
                common_visual_options = {
                    "confidence_threshold": 0.0,
                    "style": instance_style,
                }
                high_thumbnail = None
                low_thumbnail = None
                if sheet_cfg.get("include_high_confidence", True) and (
                    high or sheet_cfg.get("include_no_detections", False)
                ):
                    high_render = annotate_image(original, high, **common_visual_options)
                    high_thumbnail = make_thumbnail(high_render, tile_width, tile_height)
                if sheet_cfg.get("include_low_confidence", True) and low:
                    low_render = annotate_image(original, low, **common_visual_options)
                    low_thumbnail = make_thumbnail(low_render, tile_width, tile_height)
                render_entries.append((image_path, high_thumbnail, low_thumbnail))

            print(
                f"  [{index}/{len(images)}] {image_path.name}: "
                f"{len(detections)} raw detections, {elapsed_ms:.1f} ms"
            )
            # Do not retain full-resolution instance masks across frames. The JSON
            # records above and small contact-sheet thumbnails are sufficient.
            del detections, high, low, record, original

        sorted_times = sorted(inference_times)
        mean_time = statistics.mean(inference_times) if inference_times else None
        median_time = statistics.median(inference_times) if inference_times else None
        p95_time = sorted_times[math.ceil(0.95 * len(sorted_times)) - 1] if sorted_times else None
        summary = {
            "model": model_name,
            "type": runtime_config["type"],
            "status": "ok",
            "num_classes": getattr(adapter, "inferred_num_classes", None),
            "load_ms": round(adapter.load_ms, 3),
            "images_processed": processed_images,
            "successful_images": successful_images,
            "failed_images": failed_images,
            "detections_at_or_above_threshold": int(high_count),
            "low_confidence_detections": int(low_count),
            "mean_inference_ms": round(mean_time, 3) if mean_time is not None else None,
            "median_inference_ms": round(median_time, 3) if median_time is not None else None,
            "p95_inference_ms": round(p95_time, 3) if p95_time is not None else None,
            "fps": round(1000 / mean_time, 3) if mean_time and mean_time > 0 else None,
            "current_process_rss_mb": round(process.memory_info().rss / (1024 * 1024), 2),
            "process_peak_rss_mb": round(_peak_rss_mb(), 2),
        }
        model_summaries.append(summary)
        _write_json(model_dir / "predictions.json", model_prediction_records)
        _write_json(
            model_dir / "visualization_data.json",
            {
                "schema_version": 1,
                "model": model_name,
                "confidence_threshold": confidence_threshold,
                "image_root": str(resolve_path(config["dataset"]["images"], config)),
                "image_count": len(visualization_frames),
                "frames": visualization_frames,
            },
        )
        model_results[model_name] = render_entries

    if contact_sheets_enabled and model_results:
        build_contact_sheets(model_results, run_dir / "contact_sheets", config)

    if config["benchmark"].get("save_json", True):
        _write_json(run_dir / "predictions.json", prediction_records)
        _write_json(
            run_dir / "metrics.json",
            {
                "experiment": experiment_name,
                "created_at": datetime.now().astimezone().isoformat(),
                "image_count": len(images),
                "models": model_summaries,
            },
        )
    if config["benchmark"].get("save_csv", True):
        with (run_dir / "benchmark.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "model",
                    "type",
                    "status",
                    "num_classes",
                    "load_ms",
                    "images_processed",
                    "successful_images",
                    "failed_images",
                    "detections_at_or_above_threshold",
                    "low_confidence_detections",
                    "mean_inference_ms",
                    "median_inference_ms",
                    "p95_inference_ms",
                    "fps",
                    "current_process_rss_mb",
                    "process_peak_rss_mb",
                ],
                extrasaction="ignore",
            )
            writer.writeheader()
            writer.writerows(model_summaries)

    if comparison:
        report_cfg = config.get("comparison_report", {})
        report_path = generate_comparison_report(
            run_dir,
            model_summaries,
            confidence_threshold,
            large_difference=int(report_cfg.get("large_difference", 20)),
            medium_difference=int(report_cfg.get("medium_difference", 5)),
        )
        print(f"HTML comparison report: {report_path}")
        print(f"Per-image comparison CSV: {run_dir / 'comparison.csv'}")

    print("\nExperiment complete.")
    for summary in model_summaries:
        print(
            f"  {summary['model']}: status={summary['status']}, "
            f"median={summary.get('median_inference_ms')} ms, "
            f"low_conf={summary.get('low_confidence_detections', 0)}"
        )
    return run_dir
