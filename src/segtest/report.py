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

    # Build a compact payload for the interactive scan browser. Scans are
    # ordered by the largest detection-count differences first.
    scan_payload: list[dict[str, Any]] = []
    baseline_name = model_names[0] if model_names else ""
    candidate_name = model_names[1] if len(model_names) > 1 else ""

    for row in comparison_rows:
        frame = row["frame"]
        scan_payload.append(
            {
                "name": frame["name"],
                "delta": row["count_delta"],
                "baseline": {
                    "name": baseline_name,
                    **frame["models"].get(baseline_name, {}),
                },
                "candidate": {
                    "name": candidate_name,
                    **frame["models"].get(candidate_name, {}),
                },
            }
        )

    scan_options = "".join(
        f"<option value='{index}'>{_e(item['name'])} "
        f"(detection difference: {_signed(item['delta'], 0)})</option>"
        for index, item in enumerate(scan_payload)
    )
    initial_scan = scan_payload[0] if scan_payload else {}
    initial_baseline = initial_scan.get("baseline", {})
    initial_candidate = initial_scan.get("candidate", {})

    def initial_model_panel(model: dict[str, Any], panel_class: str, prefix: str) -> str:
        image_src = model.get("annotated")
        return (
            f"<article class='scan-model {panel_class}'>"
            f"<div class='scan-model-heading'><h3 id='{prefix}Name'>{_e(model.get('name') or 'Model')}</h3>"
            f"<span class='model-dot'></span></div>"
            f"<p class='scan-model-stats' id='{prefix}Stats'>{_integer(model.get('detection_count'))} detections"
            f" &nbsp; · &nbsp; {_percentage(model.get('mean_confidence'))} mean confidence"
            f" &nbsp; · &nbsp; {_metric_cell(model.get('inference_ms'), ' ms')}</p>"
            f"<div class='scan-legend' id='{prefix}Legend' aria-label='Instance IDs'>"
            f"{_render_instance_legend(model.get('instances') or [])}</div>"
            f"<div class='scan-image-wrap'>"
            + (
                f"<img class='scan-image' id='{prefix}Image' src='{_e(image_src)}' "
                f"alt='Annotated scan for {_e(model.get('name', 'model'))}'>"
                f"<div class='image-empty' id='{prefix}Empty' hidden></div>"
                if image_src
                else f"<img class='scan-image' id='{prefix}Image' hidden alt='Annotated scan'>"
                f"<div class='image-empty' id='{prefix}Empty'>Annotation unavailable for this scan.</div>"
            )
            + "</div>"
            "</article>"
        )

    initial_scan_panels = (
        initial_model_panel(initial_baseline, "baseline-panel", "baseline")
        + initial_model_panel(initial_candidate, "candidate-panel", "candidate")
        if scan_payload
        else "<p class='note'>No scan comparison data is available.</p>"
    )
    scan_payload_json = json.dumps(scan_payload, ensure_ascii=False).replace(
        "</", "<" + chr(92) + "/"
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
:root {{
  --ink: #202833;
  --muted: #647181;
  --line: #d8dee6;
  --soft: #f5f7fa;
  --blue: #32679a;
  --blue-soft: #edf3f9;
  --teal: #267d78;
  --teal-soft: #edf6f4;
  --amber: #a86e2e;
  --amber-soft: #faf3e9;
  --violet: #7162a2;
  --violet-soft: #f2f0f8;
}}
html, body {{ background: #fff; color: var(--ink); }}
body {{ margin: 0; font-family: Arial, Helvetica, sans-serif; font-size: 10pt; line-height: 1.45; }}
main {{ max-width: 1120px; margin: 0 auto; }}
.report-header {{ border-bottom: 2px solid var(--blue); padding-bottom: 5mm; margin-bottom: 7mm; }}
h1 {{ font-size: 22pt; font-weight: 700; margin: 0 0 3mm; color: var(--ink); }}
h2 {{ font-size: 14pt; margin: 9mm 0 3mm; padding: 0 0 2mm 3mm; border-bottom: 1px solid var(--line); border-left: 3px solid var(--teal); }}
h3 {{ font-size: 11pt; margin: 0 0 2mm; }}
h4 {{ font-size: 9pt; margin: 0 0 2mm; }}
p {{ margin: 2mm 0 3mm; }}
.metadata {{ color: var(--muted); margin: 0; }}
.note {{ color: var(--muted); font-size: 8.5pt; }}
table {{ width: 100%; border-collapse: collapse; margin: 3mm 0 5mm; }}
th, td {{ border: 1px solid var(--line); padding: 2mm 2.2mm; text-align: left; vertical-align: top; }}
thead th {{ background: var(--blue-soft); color: #244b70; font-weight: 700; }}
tbody tr:nth-child(even) {{ background: #fafbfd; }}
tbody tr {{ break-inside: avoid; }}
.numeric {{ text-align: right; font-variant-numeric: tabular-nums; }}
.summary-table th {{ width: 27%; background: var(--teal-soft); color: #205e59; }}
.summary-table td {{ width: 24%; }}
.instance-legend {{ display: flex; flex-wrap: wrap; gap: 2mm 3mm; margin: 2mm 0 3mm; }}
.instance {{ display: inline-flex; align-items: center; gap: 1.5mm; font-size: 7.5pt; color: var(--ink); }}
.instance i {{ display: inline-block; width: 3mm; height: 3mm; border: 1px solid #333; border-radius: 1px; }}
.scan-browser {{ border: 1px solid var(--line); border-radius: 6px; padding: 4mm; background: #fff; }}
.scan-controls {{ display: flex; flex-wrap: wrap; align-items: end; gap: 3mm; margin-bottom: 4mm; }}
.control-group {{ display: flex; flex-direction: column; gap: 1mm; min-width: 180px; }}
.control-group label {{ font-size: 8pt; font-weight: 700; color: var(--muted); }}
.control-group select {{ min-height: 34px; padding: 6px 9px; border: 1px solid #bdc8d4; border-radius: 4px; background: #fff; color: var(--ink); font: inherit; }}
.scan-nav {{ display: flex; gap: 2mm; }}
.scan-nav button {{ min-height: 34px; padding: 6px 12px; border: 1px solid #b7c5d3; border-radius: 4px; background: var(--blue-soft); color: #244b70; font: inherit; cursor: pointer; }}
.scan-nav button:hover {{ background: #dfeaf5; }}
.scan-summary {{ margin: 0 0 3mm; padding: 2.5mm 3mm; border-radius: 4px; background: var(--amber-soft); color: #754b1f; font-weight: 600; }}
.scan-grid {{ display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: 4mm; align-items: start; }}
.scan-model {{ min-width: 0; padding: 3mm; border: 1px solid var(--line); border-radius: 5px; background: #fff; }}
.scan-model.baseline-panel {{ border-top: 3px solid var(--blue); }}
.scan-model.candidate-panel {{ border-top: 3px solid var(--teal); }}
.scan-model-heading {{ display: flex; justify-content: space-between; align-items: center; gap: 2mm; }}
.model-dot {{ width: 9px; height: 9px; flex: 0 0 9px; border-radius: 50%; background: var(--blue); }}
.candidate-panel .model-dot {{ background: var(--teal); }}
.scan-model-stats {{ color: var(--muted); font-size: 8pt; min-height: 10mm; }}
.scan-legend {{ min-height: 8mm; }}
.scan-image-wrap {{ border: 1px solid var(--line); border-radius: 3px; overflow: auto; background: #f7f8fa; }}
.scan-image {{ display: block; width: 100%; height: auto; }}
.image-empty {{ min-height: 90mm; display: grid; place-items: center; color: var(--muted); font-size: 9pt; }}
.scan-browser[data-view="baseline"] .candidate-panel {{ display: none; }}
.scan-browser[data-view="candidate"] .baseline-panel {{ display: none; }}
.scan-browser[data-view="baseline"] .scan-grid,
.scan-browser[data-view="candidate"] .scan-grid {{ grid-template-columns: minmax(0, 1fr); }}
.scan-position {{ color: var(--violet); background: var(--violet-soft); font-size: 8pt; margin-left: auto; padding: 2px 7px; border-radius: 3px; }}
.footer {{ border-top: 1px solid var(--line); margin-top: 9mm; padding-top: 2mm; color: var(--muted); font-size: 8pt; }}
@media screen {{
  body {{ padding: 12mm; }}
  main {{ max-width: 1120px; }}
}}
@media (max-width: 760px) {{
  .scan-grid {{ grid-template-columns: minmax(0, 1fr); }}
  .control-group {{ flex: 1 1 100%; min-width: 0; }}
  .scan-position {{ margin-left: 0; }}
}}
@media print {{
  .scan-controls {{ display: none; }}
  .scan-grid {{ grid-template-columns: 1fr 1fr !important; }}
  .scan-model {{ break-inside: avoid; }}
  .scan-image {{ max-height: 110mm; object-fit: contain; }}
  thead {{ display: table-header-group; }}
  tfoot {{ display: table-footer-group; }}
  tr, img {{ break-inside: avoid; }}
  h2 {{ break-after: avoid; }}
  .footer {{ break-inside: avoid; }}
}}
</style>
</head>
<body>
<main>
<header class="report-header">
<h1>{title}</h1>
<div class="metadata">
<b>Experiment:</b> {_e(data.get("experiment", "—"))}
&nbsp; · &nbsp; <b>Generated:</b> {_e(generated_at or "—")}
&nbsp; · &nbsp; <b>Scans:</b> {_integer(len(frames))}
&nbsp; · &nbsp; <b>Models:</b> {_integer(len(models))}
&nbsp; · &nbsp; <b>Confidence threshold:</b> {_percentage(threshold)}
</div>
</header>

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

<h2>4. Scan comparison</h2>
<p class="note">Choose a scan to compare the model outputs for that exact frame. Scans are ordered by the largest difference in detection counts. Switch the view to inspect either model separately.</p>
<section class="scan-browser" id="scanBrowser" data-view="side-by-side">
<div class="scan-controls">
<div class="control-group">
<label for="scanSelect">Select scan</label>
<select id="scanSelect">{scan_options}</select>
</div>
<div class="control-group">
<label for="scanView">Comparison view</label>
<select id="scanView">
<option value="side-by-side">Side by side</option>
<option value="baseline">Baseline only</option>
<option value="candidate">Candidate only</option>
</select>
</div>
<div class="scan-nav">
<button type="button" id="previousScan">Previous</button>
<button type="button" id="nextScan">Next</button>
</div>
<span class="scan-position" id="scanPosition">Scan 1 of {_integer(len(scan_payload))}</span>
</div>
<div class="scan-summary" id="scanSummary">
{_e(initial_scan.get("name", "No scan selected"))}
&nbsp; · &nbsp; Detection-count difference: {_signed(initial_scan.get("delta"), 0)}
</div>
<div class="scan-grid" id="scanGrid">
{initial_scan_panels}
</div>
</section>

<div class="footer">
<p>Generated by SegTest. This report summarizes model outputs and runtime measurements. Ground-truth labels are required to calculate precision, recall, IoU, and segmentation quality.</p>
</div>
</main>
<script>
const scanItems = {scan_payload_json};
const scanSelect = document.getElementById("scanSelect");
const scanView = document.getElementById("scanView");
const scanBrowser = document.getElementById("scanBrowser");
const scanPosition = document.getElementById("scanPosition");
const scanSummary = document.getElementById("scanSummary");

function makeLegend(container, instances) {{
  container.replaceChildren();
  if (!instances || instances.length === 0) {{
    const note = document.createElement("span");
    note.className = "note";
    note.textContent = "No instance IDs at this threshold.";
    container.append(note);
    return;
  }}
  const legend = document.createElement("div");
  legend.className = "instance-legend";
  for (const item of instances) {{
    const entry = document.createElement("span");
    entry.className = "instance";
    const swatch = document.createElement("i");
    swatch.style.backgroundColor = item.color;
    const label = document.createElement("b");
    label.textContent = item.label;
    entry.append(swatch, label);
    legend.append(entry);
  }}
  container.append(legend);
}}

function updateModelPanel(prefix, item) {{
  const name = item.name || "Model";
  const count = item.detection_count ?? 0;
  const confidence = item.mean_confidence == null
    ? "—" : (item.mean_confidence * 100).toFixed(1) + "%";
  const latency = item.inference_ms == null
    ? "—" : Number(item.inference_ms).toFixed(1) + " ms";
  document.getElementById(prefix + "Name").textContent = name;
  document.getElementById(prefix + "Stats").textContent =
    count + " detections · " + confidence + " mean confidence · " + latency;
  const image = document.getElementById(prefix + "Image");
  if (item.annotated) {{
    image.src = item.annotated;
    image.alt = "Annotated scan for " + name;
    image.hidden = false;
  }} else {{
    image.removeAttribute("src");
    image.hidden = true;
  }}
  document.getElementById(prefix + "Empty").hidden = Boolean(item.annotated);
  makeLegend(document.getElementById(prefix + "Legend"), item.instances);
}}

function renderScan(index) {{
  if (!scanItems.length) return;
  const safeIndex = Math.max(0, Math.min(index, scanItems.length - 1));
  scanSelect.value = String(safeIndex);
  const scan = scanItems[safeIndex];
  updateModelPanel("baseline", scan.baseline || {{}});
  updateModelPanel("candidate", scan.candidate || {{}});
  scanSummary.textContent =
    scan.name + " · Detection-count difference: " +
    (Number(scan.delta) > 0 ? "+" : "") + Number(scan.delta || 0);
  scanPosition.textContent = "Scan " + (safeIndex + 1) + " of " + scanItems.length;
  scanBrowser.dataset.view = scanView.value;
  document.getElementById("previousScan").disabled = safeIndex === 0;
  document.getElementById("nextScan").disabled = safeIndex === scanItems.length - 1;
}}

scanSelect.addEventListener("change", () => renderScan(Number(scanSelect.value)));
scanView.addEventListener("change", () => {{
  scanBrowser.dataset.view = scanView.value;
}});
document.getElementById("previousScan").addEventListener("click", () => {{
  renderScan(Number(scanSelect.value) - 1);
}});
document.getElementById("nextScan").addEventListener("click", () => {{
  renderScan(Number(scanSelect.value) + 1);
}});
renderScan(0);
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
    report_html = _render_html(data, run_dir)
    report_path.write_text(report_html, encoding="utf-8")
    return report_path
