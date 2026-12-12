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
import psutil

from segtest.config import resolve_path
from segtest.models import create_adapter
from segtest.types import ImagePrediction
from segtest.visualize import annotate_image, build_contact_sheets

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def collect_images(dataset_cfg: dict[str, Any], config: dict[str, Any]) -> list[Path]:
    source = resolve_path(dataset_cfg["images"], config)
    recursive = bool(dataset_cfg.get("recursive", True))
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
    value = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return value / (1024 if os.name == "posix" else 1024 * 1024)


def _safe_name(value: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in value)


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def run_experiment(config: dict[str, Any]) -> Path:
    images = collect_images(config["dataset"], config)
    experiment_name = _safe_name(str(config["experiment"].get("name", "experiment")))
    output_root = resolve_path(config["experiment"].get("output_dir", "runs"), config)
    run_dir = output_root / f"{experiment_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=True)

    inference_cfg = config["inference"]
    confidence_threshold = float(inference_cfg["confidence_threshold"])
    minimum_confidence = float(inference_cfg["min_confidence"])
    warmup_runs = max(0, int(inference_cfg.get("warmup_runs", 0)))
    process = psutil.Process()
    model_summaries: list[dict[str, Any]] = []
    model_results: dict[str, list[tuple[Path, list]]] = {}
    prediction_records: list[dict[str, Any]] = []

    print(f"Images: {len(images)} | Models: {len(config['models'])}")
    print(f"Review floor: {minimum_confidence:.3f} | Report threshold: {confidence_threshold:.3f}")
    print(f"Output: {run_dir}")

    for model_config in config["models"]:
        runtime_config = dict(model_config)
        weights = runtime_config.get("weights")
        if weights:
            candidate = resolve_path(weights, config)
            # Preserve a model-hub identifier (for example yolo11n.pt) when it is
            # not a local path, but resolve actual local files from the YAML folder.
            if candidate.exists():
                runtime_config["weights"] = str(candidate)

        model_name = str(runtime_config["name"])
        model_dir = run_dir / _safe_name(model_name)
        model_dir.mkdir(parents=True, exist_ok=True)
        print(f"\\n[{model_name}] loading...")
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

        records: list[ImagePrediction] = []
        render_entries: list[tuple[Path, list]] = []
        annotated_dir = model_dir / "annotated"
        annotated_dir.mkdir(exist_ok=True)

        for index, image_path in enumerate(images, start=1):
            original = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if original is None:
                print(f"  [{index}/{len(images)}] unreadable image: {image_path}")
                continue

            process.cpu_percent(interval=None)  # reset the sampling window for this image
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
            records.append(record)
            prediction_records.append(record.to_dict())
            render_entries.append((image_path, detections))

            if config["visualization"].get("save_annotated_images", True):
                rendered = annotate_image(
                    original,
                    detections,
                    confidence_threshold=confidence_threshold,
                    draw_masks=bool(config["visualization"]["draw_masks"]),
                    draw_boxes=bool(config["visualization"]["draw_boxes"]),
                    show_confidence=bool(config["visualization"]["show_confidence"]),
                    mask_alpha=float(config["visualization"]["mask_alpha"]),
                )
                cv2.imwrite(str(annotated_dir / f"{image_path.stem}.jpg"), rendered)

            print(
                f"  [{index}/{len(images)}] {image_path.name}: "
                f"{len(detections)} raw detections, {elapsed_ms:.1f} ms"
            )

        times = [record.inference_ms for record in records if not record.error]
        high_count = sum(
            detection.confidence >= confidence_threshold
            for record in records
            for detection in record.detections
        )
        low_count = sum(
            minimum_confidence <= detection.confidence < confidence_threshold
            for record in records
            for detection in record.detections
        )
        sorted_times = sorted(times)
        p95 = sorted_times[math.ceil(0.95 * len(sorted_times)) - 1] if sorted_times else None
        mean_time = statistics.mean(times) if times else None
        summary = {
            "model": model_name,
            "type": runtime_config["type"],
            "status": "ok",
            "load_ms": round(adapter.load_ms, 3),
            "images_processed": len(records),
            "successful_images": sum(record.error is None for record in records),
            "failed_images": sum(record.error is not None for record in records),
            "detections_at_or_above_threshold": int(high_count),
            "low_confidence_detections": int(low_count),
            "mean_inference_ms": round(mean_time, 3) if mean_time is not None else None,
            "median_inference_ms": round(statistics.median(times), 3) if times else None,
            "p95_inference_ms": round(p95, 3) if p95 is not None else None,
            "fps": round(1000 / mean_time, 3) if mean_time and mean_time > 0 else None,
            "current_process_rss_mb": round(process.memory_info().rss / (1024 * 1024), 2),
            "process_peak_rss_mb": round(_peak_rss_mb(), 2),
        }
        model_summaries.append(summary)
        _write_json(model_dir / "predictions.json", [record.to_dict() for record in records])
        model_results[model_name] = render_entries

    if config.get("contact_sheets", {}).get("enabled", True) and model_results:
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

    print("\\nExperiment complete.")
    for summary in model_summaries:
        print(
            f"  {summary['model']}: status={summary['status']}, "
            f"median={summary.get('median_inference_ms')} ms, "
            f"low_conf={summary.get('low_confidence_detections', 0)}"
        )
    return run_dir
