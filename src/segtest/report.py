from __future__ import annotations

import csv
import html
import itertools
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any

from PIL import Image

from segtest.visualize import _instance_color


def _safe_name(value: str) -> str:
    return "".join(char if char.isalnum() or char in "-_" else "_" for char in value)


def _relative_asset(path: Path, root: Path) -> str | None:
    if not path.is_file():
        return None
    return Path(os.path.relpath(path.resolve(), root.resolve())).as_posix()


def _ordered_label_details(detections: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build id_1, id_2... labels using the same order and palette as annotations."""
    ordered = sorted(
        enumerate(detections),
        key=lambda item: (
            round(float((item[1].get("bbox_xyxy") or [0, 0, 0, 0])[1]), 2),
            round(float((item[1].get("bbox_xyxy") or [0, 0, 0, 0])[0]), 2),
            round(float((item[1].get("bbox_xyxy") or [0, 0, 0, 0])[3]), 2),
            round(float((item[1].get("bbox_xyxy") or [0, 0, 0, 0])[2]), 2),
            int(item[1].get("class_id", -1)),
            -float(item[1].get("confidence") or 0.0),
            item[0],
        ),
    )
    labels = []
    for index, (_original_index, detection) in enumerate(ordered):
        blue, green, red = _instance_color(index)
        labels.append(
            {
                "label": f"id_{index + 1}",
                "class_id": int(detection.get("class_id", -1)),
                "confidence": float(detection.get("confidence") or 0.0),
                "color": f"#{red:02X}{green:02X}{blue:02X}",
            }
        )
    return labels


def _e(value: Any) -> str:
    return html.escape(str(value if value is not None else "—"), quote=True)


def _number(value: Any, digits: int = 2) -> str:
    if value is None:
        return "—"
    try:
        return f"{float(value):,.{digits}f}"
    except (TypeError, ValueError):
        return "—"


def _integer(value: Any) -> str:
    if value is None:
        return "—"
    try:
        return f"{int(value):,}"
    except (TypeError, ValueError):
        return "—"


def _percentage(value: Any) -> str:
    if value is None:
        return "—"
    try:
        return f"{float(value) * 100:.1f}%"
    except (TypeError, ValueError):
        return "—"


def _signed(value: Any, digits: int = 1) -> str:
    if value is None:
        return "—"
    try:
        number = float(value)
        return f"{number:+,.{digits}f}"
    except (TypeError, ValueError):
        return "—"


def _metric_cell(value: Any, suffix: str = "", digits: int = 2) -> str:
    formatted = _number(value, digits)
    return _e(formatted + suffix if formatted != "—" else formatted)


def _render_instance_legend(instances: list[dict[str, Any]]) -> str:
    if not instances:
        return "<p class='note'>No detections above the confidence threshold.</p>"
    entries = []
    for instance in instances:
        entries.append(
            "<span class='instance'>"
            f"<i style='background:{_e(instance['color'])}'></i>"
            f"<b>{_e(instance['label'])}</b>"
            "</span>"
        )
    return "<div class='instance-legend'>" + "".join(entries) + "</div>"


def _render_html(data: dict[str, Any], run_dir: Path) -> str:
    models = data["models"]
    frames = data["frames"]
    model_names = data["model_names"]
    threshold = data["threshold"]

    model_rows = []
    for item in models:
        metric = item["metrics"]
        model_rows.append(
            "<tr>"
            f"<td>{_e(item['name'])}</td>"
            f"<td>{_integer(metric.get('images_processed'))}</td>"
            f"<td>{_integer(metric.get('detections_at_or_above_threshold'))}</td>"
            f"<td>{_integer(metric.get('low_confidence_detections'))}</td>"
            f"<td>{_percentage(metric.get('mean_confidence_at_threshold'))}</td>"
            f"<td>{_metric_cell(metric.get('mean_inference_ms'), ' ms')}</td>"
            f"<td>{_metric_cell(metric.get('median_inference_ms'), ' ms')}</td>"
            f"<td>{_metric_cell(metric.get('p95_inference_ms'), ' ms')}</td>"
            f"<td>{_metric_cell(metric.get('fps'), '', 2)}</td>"
            f"<td>{_metric_cell(metric.get('process_peak_rss_mb'), ' MB', 0)}</td>"
            "</tr>"
        )

    comparison_rows: list[dict[str, Any]] = []
    pair_summary = ""
    if len(model_names) >= 2:
        baseline, candidate = model_names[0], model_names[1]
        total_left = 0
        total_right = 0
        left_confidences: list[float] = []
        right_confidences: list[float] = []
        left_latencies: list[float] = []
        right_latencies: list[float] = []

        for frame in frames:
            left = frame["models"].get(baseline, {})
            right = frame["models"].get(candidate, {})
            left_count = int(left.get("detection_count") or 0)
            right_count = int(right.get("detection_count") or 0)
            left_conf = left.get("mean_confidence")
            right_conf = right.get("mean_confidence")
            left_ms = left.get("inference_ms")
            right_ms = right.get("inference_ms")
            if left_conf is not None:
                left_confidences.append(float(left_conf))
            if right_conf is not None:
                right_confidences.append(float(right_conf))
            if left_ms is not None:
                left_latencies.append(float(left_ms))
            if right_ms is not None:
                right_latencies.append(float(right_ms))
            total_left += left_count
            total_right += right_count
            comparison_rows.append(
                {
                    "name": frame["name"],
                    "baseline_count": left_count,
                    "candidate_count": right_count,
                    "count_delta": right_count - left_count,
                    "baseline_conf": left_conf,
                    "candidate_conf": right_conf,
                    "baseline_ms": left_ms,
                    "candidate_ms": right_ms,
                    "frame": frame,
                }
            )

        comparison_rows.sort(
            key=lambda row: (
                -abs(row["count_delta"]),
                row["name"].casefold(),
            )
        )
        average_left_conf = (
            sum(left_confidences) / len(left_confidences) if left_confidences else None
        )
        average_right_conf = (
            sum(right_confidences) / len(right_confidences) if right_confidences else None
        )
        average_conf_delta = (
            (average_right_conf - average_left_conf) * 100
            if average_left_conf is not None and average_right_conf is not None
            else None
        )
        median_left_ms = (
            sorted(left_latencies)[len(left_latencies) // 2] if left_latencies else None
        )
        median_right_ms = (
            sorted(right_latencies)[len(right_latencies) // 2] if right_latencies else None
        )
        median_latency_delta = (
            median_right_ms - median_left_ms
            if median_left_ms is not None and median_right_ms is not None
            else None
        )
        pair_summary = (
            f"<p><b>Baseline:</b> {_e(baseline)}"
            f" &nbsp; <b>Candidate:</b> {_e(candidate)}</p>"
            "<table class='summary-table'><tbody>"
            "<tr><th>Total detections</th>"
            f"<td>{_integer(total_left)}</td><td>{_integer(total_right)}</td>"
            f"<td>Difference: {_signed(total_right - total_left, 0)}</td></tr>"
            "<tr><th>Mean confidence</th>"
            f"<td>{_percentage(average_left_conf)}</td>"
            f"<td>{_percentage(average_right_conf)}</td>"
            f"<td>Difference: {_signed(average_conf_delta, 1)} percentage points</td></tr>"
            "<tr><th>Median inference time</th>"
            f"<td>{_metric_cell(median_left_ms, ' ms')}</td>"
            f"<td>{_metric_cell(median_right_ms, ' ms')}</td>"
            f"<td>Difference: {_signed(median_latency_delta, 1)} ms</td></tr>"
            "</tbody></table>"
        )

    image_rows = []
    for row in comparison_rows:
        image_rows.append(
            "<tr>"
            f"<td>{_e(row['name'])}</td>"
            f"<td class='numeric'>{_integer(row['baseline_count'])}</td>"
            f"<td class='numeric'>{_integer(row['candidate_count'])}</td>"
            f"<td class='numeric'>{_signed(row['count_delta'], 0)}</td>"
            f"<td class='numeric'>{_percentage(row['baseline_conf'])}</td>"
            f"<td class='numeric'>{_percentage(row['candidate_conf'])}</td>"
            f"<td class='numeric'>{_metric_cell(row['baseline_ms'], ' ms')}</td>"
            f"<td class='numeric'>{_metric_cell(row['candidate_ms'], ' ms')}</td>"
            "</tr>"
        )

    # Include a small number of representative frames rather than placing
    # dozens of large images inside the formal report.
    visual_examples = []
    for row in comparison_rows[:6]:
        frame = row["frame"]
        visual_columns = []
        for model_name in model_names[:2]:
            result = frame["models"].get(model_name, {})
            annotated = result.get("annotated")
            if annotated:
                image_html = (
                    f"<img src='{_e(annotated)}' alt='Annotated frame {_e(frame['name'])} "
                    f"for {_e(model_name)}'>"
                )
            else:
                image_html = "<p class='note'>Annotated image unavailable.</p>"
            visual_columns.append(
                "<div class='visual-column'>"
                f"<h4>{_e(model_name)}</h4>"
                f"<p>{_integer(result.get('detection_count'))} detections; "
                f"{_metric_cell(result.get('inference_ms'), ' ms')}</p>"
                f"{_render_instance_legend(result.get('instances') or [])}"
                f"{image_html}"
                "</div>"
            )
        visual_examples.append(
            "<section class='visual-example'>"
            f"<h3>{_e(frame['name'])}</h3>"
            "<div class='visual-grid'>" + "".join(visual_columns) + "</div></section>"
        )

    generated_at = data.get("generated_at", "")
    title = "Model comparison report"
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
@page {{ size: A4; margin: 15mm 14mm; }}
* {{ box-sizing: border-box; }}
:root {{ --accent: #333; --rule: #777; --table-head: #eee; --table-alt: #fafafa; }}
html, body {{ background: #fff; color: #111; }}
body {{ margin: 0; font-family: Arial, Helvetica, sans-serif; font-size: 10pt; line-height: 1.4; }}
body[data-theme="slate"] {{ --accent: #52677f; --rule: #9aa7b5; --table-head: #edf1f5; --table-alt: #f8fafc; }}
body[data-theme="sage"] {{ --accent: #596b5f; --rule: #a2ada5; --table-head: #eef2ef; --table-alt: #fafcfb; }}
main {{ max-width: 1100px; margin: 0 auto; }}
.report-toolbar {{ display: flex; justify-content: space-between; align-items: end; gap: 12px; flex-wrap: wrap; margin-bottom: 7mm; }}
.theme-picker {{ display: flex; align-items: center; gap: 8px; font-size: 9pt; }}
.theme-picker select {{ border: 1px solid #aaa; background: #fff; color: #111; padding: 5px 8px; border-radius: 3px; font: inherit; }}
h1 {{ font-size: 22pt; font-weight: 700; margin: 0 0 5mm; }}
h2 {{ font-size: 14pt; margin: 9mm 0 3mm; padding-bottom: 2mm; border-bottom: 1px solid var(--accent); }}
h3 {{ font-size: 11pt; margin: 0 0 3mm; }}
h4 {{ font-size: 9pt; margin: 0 0 2mm; }}
p {{ margin: 2mm 0 3mm; }}
.metadata {{ margin-bottom: 7mm; }}
.note {{ font-size: 8.5pt; }}
table {{ width: 100%; border-collapse: collapse; margin: 3mm 0 5mm; }}
th, td {{ border: 1px solid var(--rule); padding: 2mm 2.2mm; text-align: left; vertical-align: top; }}
thead th {{ background: var(--table-head); font-weight: 700; }}
tbody tr:nth-child(even) {{ background: var(--table-alt); }}
tbody tr {{ break-inside: avoid; }}
.numeric {{ text-align: right; font-variant-numeric: tabular-nums; }}
.summary-table th {{ width: 27%; background: var(--table-head); }}
.summary-table td {{ width: 24%; }}
.instance-legend {{ display: flex; flex-wrap: wrap; gap: 2mm 3mm; margin: 2mm 0 3mm; }}
.instance {{ display: inline-flex; align-items: center; gap: 1.5mm; font-size: 7.5pt; }}
.instance i {{ display: inline-block; width: 3mm; height: 3mm; border: 1px solid #333; }}
.visual-example {{ margin: 7mm 0; break-inside: avoid; }}
.visual-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 5mm; }}
.visual-column {{ min-width: 0; }}
.visual-column img {{ width: 100%; height: auto; max-height: 105mm; object-fit: contain; border: 1px solid #777; }}
.footer {{ border-top: 1px solid #777; margin-top: 9mm; padding-top: 2mm; font-size: 8pt; }}
@media screen {{
  body {{ padding: 12mm; }}
  main {{ max-width: 1100px; }}
}}
@media print {{
  a {{ color: #000; text-decoration: none; }}
  thead {{ display: table-header-group; }}
  tfoot {{ display: table-footer-group; }}
  tr, img {{ break-inside: avoid; }}
  h2 {{ break-after: avoid; }}
  .visual-example {{ page-break-inside: avoid; }}
  .footer {{ page-break-inside: avoid; }}
  .theme-picker {{ display: none; }}
}}
</style>
</head>
<body data-theme="minimal">
<main>
<h1>{title}</h1>
<div class="report-toolbar">
<div class="metadata">
<p><b>Experiment:</b> {_e(data.get("experiment", "—"))}</p>
<p><b>Generated:</b> {_e(generated_at or "—")}</p>
<p><b>Images:</b> {_integer(len(frames))} &nbsp; <b>Models:</b> {_integer(len(models))} &nbsp; <b>Confidence threshold:</b> {_percentage(threshold)}</p>
</div>
<label class="theme-picker" for="reportTheme"><b>Report colour</b>
<select id="reportTheme">
<option value="minimal">Minimal</option>
<option value="slate">Muted slate</option>
<option value="sage">Muted sage</option>
</select>
</label>
</div>

<h2>1. Model metrics</h2>
<p class="note">Detection totals include predictions at or above the configured confidence threshold. Confidence is not an accuracy metric.</p>
<table>
<thead><tr>
<th>Model</th><th>Images</th><th>Detections</th><th>Low confidence</th>
<th>Mean confidence</th><th>Mean time</th><th>Median time</th>
<th>P95 time</th><th>FPS</th><th>Peak RAM</th>
</tr></thead>
<tbody>{"".join(model_rows)}</tbody>
</table>

<h2>2. Pairwise summary</h2>
{pair_summary or "<p>At least two models are required for pairwise comparison.</p>"}

<h2>3. Per-image comparison</h2>
<p class="note">Rows are ordered by the absolute difference in detection count. A larger count does not mean a more accurate model.</p>
<table>
<thead><tr>
<th>Image</th><th>Baseline detections</th><th>Candidate detections</th>
<th>Count difference</th><th>Baseline confidence</th><th>Candidate confidence</th>
<th>Baseline time</th><th>Candidate time</th>
</tr></thead>
<tbody>{"".join(image_rows)}</tbody>
</table>

<h2>4. Visual review</h2>
<p class="note">The following frames have the largest differences in prediction counts. Instance IDs and their color swatches are shown above each annotated image. The colors in the images identify separate instances; the report layout itself uses plain black-and-white formatting.</p>
{"".join(visual_examples)}

<div class="footer">
<p>Generated by SegTest. This report summarizes model outputs and runtime measurements. Ground-truth labels are required to calculate precision, recall, IoU, and segmentation quality.</p>
</div>
</main>
<script>
const themePicker = document.getElementById("reportTheme");
themePicker.addEventListener("change", () => {{
  document.body.dataset.theme = themePicker.value;
}});
</script>
</body>
</html>
"""


def generate_comparison_report(
    run_dir: Path,
    model_summaries: list[dict[str, Any]],
    confidence_threshold: float,
    *,
    large_difference: int = 20,
    medium_difference: int = 5,
) -> Path:
    """Create an interactive HTML report and pairwise CSV."""
    successful = [item for item in model_summaries if item.get("status") == "ok"]
    if len(successful) < 2:
        raise ValueError("Comparison report requires at least two successfully loaded models.")

    root = run_dir.resolve()
    models: list[dict[str, Any]] = []
    frames_by_image: dict[str, dict[str, Any]] = {}

    for summary in successful:
        name = str(summary["model"])
        model_dir = run_dir / _safe_name(name)
        predictions_path = model_dir / "predictions.json"
        if not predictions_path.is_file():
            raise FileNotFoundError(f"Predictions are missing for model {name}: {predictions_path}")

        predictions = json.loads(predictions_path.read_text(encoding="utf-8"))
        total_detections = 0
        confidence_total = 0.0
        confidence_count = 0
        per_image_count = 0
        low_confidence_count = 0

        for prediction in predictions:
            image_path = str(prediction.get("image") or "")
            if not image_path:
                continue
            key = str(Path(image_path).resolve())
            frame = frames_by_image.setdefault(
                key,
                {
                    "key": key,
                    "name": Path(image_path).name,
                    "source": _relative_asset(Path(image_path), root),
                    "models": {},
                },
            )
            detections = prediction.get("detections") or []
            high = [
                item
                for item in detections
                if float(item.get("confidence") or 0.0) >= confidence_threshold
            ]
            low_confidence_count += len(detections) - len(high)
            confidences = [float(item.get("confidence") or 0.0) for item in high]
            mean_confidence = sum(confidences) / len(confidences) if confidences else None
            class_counts: dict[str, int] = {}
            for detection in high:
                class_id = detection.get("class_id", "unknown")
                class_name = str(detection.get("class_name") or f"class_{class_id}")
                class_counts[class_name] = class_counts.get(class_name, 0) + 1

            annotated = model_dir / "annotated" / f"{Path(image_path).stem}.jpg"
            source_width = source_height = legend_height = 0
            source_file = Path(image_path)
            if source_file.is_file():
                with Image.open(source_file) as source_image:
                    source_width, source_height = source_image.size
            if annotated.is_file():
                with Image.open(annotated) as annotated_image:
                    legend_height = max(0, annotated_image.height - source_height)
            frame["models"][name] = {
                "detection_count": len(high),
                "low_confidence_count": len(detections) - len(high),
                "mean_confidence": mean_confidence,
                "inference_ms": prediction.get("inference_ms"),
                "class_counts": class_counts,
                "instances": _ordered_label_details(high),
                "source_width": source_width,
                "source_height": source_height,
                "legend_height": legend_height,
                "annotated": _relative_asset(annotated, root),
                "error": prediction.get("error"),
            }
            total_detections += len(high)
            confidence_total += sum(confidences)
            confidence_count += len(confidences)
            per_image_count += 1

        metrics = dict(summary)
        metrics["detections_at_or_above_threshold"] = total_detections
        metrics["mean_confidence_at_threshold"] = (
            confidence_total / confidence_count if confidence_count else None
        )
        metrics["images_with_predictions"] = per_image_count
        metrics["low_confidence_detections"] = low_confidence_count
        models.append({"name": name, "metrics": metrics})

    model_names = [item["name"] for item in models]
    frames = sorted(frames_by_image.values(), key=lambda item: item["name"].casefold())

    csv_path = run_dir / "comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        fields = [
            "image",
            "baseline",
            "candidate",
            "baseline_detections",
            "candidate_detections",
            "detection_delta_candidate_minus_baseline",
            "baseline_mean_confidence",
            "candidate_mean_confidence",
            "confidence_delta_percentage_points",
            "baseline_inference_ms",
            "candidate_inference_ms",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for baseline, candidate in itertools.combinations(model_names, 2):
            for frame in frames:
                left = frame["models"].get(baseline, {})
                right = frame["models"].get(candidate, {})
                left_conf = left.get("mean_confidence")
                right_conf = right.get("mean_confidence")
                writer.writerow(
                    {
                        "image": frame["name"],
                        "baseline": baseline,
                        "candidate": candidate,
                        "baseline_detections": left.get("detection_count", 0),
                        "candidate_detections": right.get("detection_count", 0),
                        "detection_delta_candidate_minus_baseline": int(
                            right.get("detection_count", 0)
                        )
                        - int(left.get("detection_count", 0)),
                        "baseline_mean_confidence": left_conf,
                        "candidate_mean_confidence": right_conf,
                        "confidence_delta_percentage_points": (
                            (right_conf - left_conf) * 100
                            if left_conf is not None and right_conf is not None
                            else None
                        ),
                        "baseline_inference_ms": left.get("inference_ms"),
                        "candidate_inference_ms": right.get("inference_ms"),
                    }
                )

    data = {
        "experiment": run_dir.name,
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "threshold": confidence_threshold,
        "large_difference": int(large_difference),
        "medium_difference": int(medium_difference),
        "models": models,
        "model_names": model_names,
        "frames": frames,
        "csv_file": "comparison.csv",
    }
    (run_dir / "comparison_data.json").write_text(
        json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    report_path = run_dir / "comparison_report.html"
    report_path.write_text(_render_html(data, run_dir), encoding="utf-8")
    return report_path
