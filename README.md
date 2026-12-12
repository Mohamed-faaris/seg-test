# seg-test

Config-driven computer-vision inference and benchmarking. Run several model families against the same image set, save annotated outputs, compare their predictions, and build review contact sheets for both high- and low-confidence detections.

## Model adapters

| Adapter | Supported tasks | Configuration |
|---|---|---|
| Ultralytics YOLO | Detection and instance segmentation | type: yolo, task: detect or segment |
| Roboflow RF-DETR | Detection and instance segmentation; custom checkpoints and supported exported artifacts | type: rfdetr, task: detect or segment |
| Custom adapter | Bring-your-own PyTorch, ONNX, or other runtime | type: custom, factory: package.module:load_model |

RF-DETR's inference API accepts supported native checkpoints and exported ONNX, OpenVINO, TensorRT, TFLite, LiteRT, CoreML, and ExecuTorch artifacts. The adapter can load these by setting weights to an exported artifact path; the matching runtime must be installed. See the [RF-DETR inference docs](https://rfdetr.roboflow.com/latest/learn/inference/) and [install guide](https://rfdetr.roboflow.com/latest/getting-started/install/).

## Setup

Python 3.10 or newer is required. On the selected Econ laptop, use the installed uv binary:

~~~bash
cd ~/Projects/seg-test
~/.local/bin/uv sync --extra dev
~~~

Install only the adapters you need:

~~~bash
# YOLO / Ultralytics
~/.local/bin/uv sync --extra yolo

# RF-DETR
~/.local/bin/uv sync --extra rfdetr

# ONNX Runtime for a custom ONNX adapter
~/.local/bin/uv sync --extra onnx

# All built-in runtimes (large install; includes PyTorch through model dependencies)
~/.local/bin/uv sync --extra all-models --extra dev
~~~

The RF-DETR package supports Python 3.10+. The default Nano, Small, Medium and Large detection models and RF-DETR-Seg models have Apache-2.0 licensing. Atto, Femto, Pico, XL and 2XL detection use the optional rfdetr[plus] extension and Roboflow's Platform Model License; review the [model licensing details](https://roboflow.com/model-licenses/rf-detr) before commercial self-hosting.

## Configure an experiment

Copy configs/example.yaml and change the dataset path, model entries, thresholds, and outputs. Relative paths are resolved from the YAML file's directory.

~~~yaml
dataset:
  images: ../data/images
  recursive: true

inference:
  confidence_threshold: 0.25
  min_confidence: 0.01

models:
  - name: YOLO11n
    type: yolo
    task: detect
    weights: yolo11n.pt
    device: auto

  - name: RF-DETR-Nano
    type: rfdetr
    task: detect
    variant: nano
    device: auto
~~~

For RF-DETR, set variant to nano, small, medium, or large for the Apache-2.0 detection models. For segmentation use the same size names with task: segment. Alternatively, set weights to a trusted checkpoint or supported exported artifact. For example:

~~~yaml
- name: RF-DETR-export
  type: rfdetr
  task: detect
  weights: ../weights/model.onnx
  device: auto
~~~

## Confidence thresholds and low-confidence review

There are two separate thresholds:

- inference.min_confidence: the lowest score requested from the model. This must be low enough to retain uncertain detections.
- inference.confidence_threshold: the normal reporting threshold. Predictions at or above this score appear in the normal/high-confidence view.

When low-confidence review is enabled, the runner saves a separate contact sheet with detections in the range:

contact_sheets.low_confidence_min <= confidence < contact_sheets.low_confidence_max

The upper bound is capped at inference.confidence_threshold. For example, the defaults retain scores from 0.01 to below 0.25 for review, while scores >=0.25 go into the normal view. Set include_low_confidence: false to disable that sheet. Lowering min_confidence increases the number of low-score detections and may increase post-processing time.

## Run

~~~bash
# Validate config without loading model weights
.venv/bin/segtest validate-config --config configs/example.yaml

# Run inference
.venv/bin/segtest run --config configs/example.yaml
~~~

Results are placed in a timestamped directory under runs/ (configurable):

- <model>/annotated/: annotated outputs for each input image.
- <model>/predictions.json: normalized model predictions and per-image timing.
- <model>/visualization_data.json: actual predicted boxes and simplified mask contours for the built-in browser visualizer, including the source image directory.
- contact_sheets/<model>_high_confidence.jpg: standard detections.
- contact_sheets/<model>_low_confidence.jpg: uncertain detections for visual review.
- contact_sheets/comparison_*.jpg: cross-model comparison sheets when multiple models run.
- metrics.json and benchmark.csv: loading time, mean/median/p95 latency, FPS, detection counts, process RSS and peak RSS.


## Compare checkpoints and export a report

Use a dedicated comparison config with two or more model entries. Every configured model runs over the same ordered dataset and confidence thresholds:

~~~bash
.venv/bin/segtest validate-config --config configs/compare.yaml
.venv/bin/segtest compare --config configs/compare.yaml
~~~

Compare mode creates a timestamped run directory with per-model predictions and annotations, contact sheets, benchmark metrics, and these report files:

- `comparison_report.html` — plain, print-ready report for browser viewing.
- `comparison_report.pdf` — A4 PDF export, generated automatically when Google Chrome is installed.
- `comparison_data.json` — machine-readable report data.
- `comparison.csv` — per-image comparison data for every model pair.

The report uses a white page, black text, and simple tables. In the HTML report, the Report colour selector offers Minimal (default), Muted slate, and Muted sage themes. The selector changes only subtle table/header accents; instance mask colors remain unchanged. The report contains model-level metrics, pairwise summary, per-image difference table, and a small visual-review appendix with side-by-side annotations for the frames with the largest detection-count differences. Keep the report beside the generated model folders so relative image links resolve.

Instance IDs use `id_1`, `id_2`, and so on, assigned top-to-bottom and left-to-right within each frame. The small color swatches in the visual-review appendix correspond to the unique instance mask colors in the annotated images; the report layout itself remains monochrome.

A larger detection count does not establish better accuracy. Precision, recall, IoU, and mask quality require ground-truth labels. For fair comparisons, use matching tasks, class maps, image sizes, confidence thresholds, and dataset ordering.

## Browser visualizer and annotation styles

SegTest includes a browser-based visualizer as a built-in CLI command. It opens a committed baseline made from real sample frames and real RF-DETR mask predictions, or it can load the outputs from any benchmark run:

~~~bash
# Open the built-in real-data baseline
.venv/bin/segtest visualize

# Open the newest run
.venv/bin/segtest visualize --run-dir latest

# Open a specific older run (pass --images if its visualization export predates image_root)
.venv/bin/segtest visualize \
  --run-dir runs/<run-name> \
  --model RF-DETR-Seg-Medium-4class \
  --images data/box_labeling_handoff/images
~~~

The visualizer supports unique instance palettes, mask/bounding-box outlines, 1–5 px borders, mask fill/opacity, `id_1` labels, a top legend/menu, label appearance and contact-sheet layout. It previews actual frame pixels, boxes and segmentation contours; it does not synthesize sample rectangles.

Export a style from the browser and use it directly in SegTest:

~~~bash
.venv/bin/segtest run \
  --config configs/example.yaml \
  --style-config configs/my-visual-style.json
~~~

See [docs/visualization.md](docs/visualization.md) for the integrated CLI workflow and baseline details. The default style is in `configs/visual-style.example.json`.

## Custom model adapter contract

A custom adapter keeps framework-specific imports out of the core runner. Configure a factory as module.path:function_name. The function receives the full model config and returns an object exposing:

~~~python
def load_model(config):
    return MyPredictor(config)

class MyPredictor:
    def predict(self, image_path, min_confidence):
        # Return segtest.types.Detection objects or dictionaries:
        # {"class_id": 0, "class_name": "part", "confidence": 0.76,
        #  "bbox": (x1, y1, x2, y2), "mask": optional_HxW_array}
        return []
~~~

This lets a project-specific PyTorch or ONNX implementation participate in the same benchmark and visual comparison pipeline without modifying the core runner.

## Hardware notes

The Econ laptop currently exposes an Intel UHD integrated GPU; no NVIDIA CUDA device was detected. The native model path therefore defaults to CPU unless the installed runtime and configuration explicitly select a supported accelerator. RF-DETR exported artifacts can use OpenVINO when that runtime is installed and the artifact/device are compatible. Do not report Intel GPU acceleration unless runtime diagnostics confirm it.

## Tests

~~~bash
.venv/bin/pytest
~~~


## Supplied giveaway-box handoff

The configured example experiment is currently set up for the supplied local files:

- RGB frames: \`data/box_labeling_handoff/images/\` — 86 JPG images at 1280×720.
- Aligned depth: \`data/box_labeling_handoff/depth_mm_png/\` — 86 16-bit PNG images in millimetres.
- \`data/box_labeling_handoff/manifest.csv\` — 86 frame records, hardest-priority frames first.
- RF-DETR segmentation checkpoint: \`../../../Downloads/weights_14.pt\` relative to the example YAML (resolved from \`~/Downloads/weights_14.pt\` on the configured workstation).

The handoff README specifies one instance mask per visible giveaway box, including its visible front, side and top faces. Touching boxes should remain separate instances; only visible regions of partly occluded boxes should be labelled. Other scene objects are outside this class scope. The archive contains images and depth only, not ground-truth instance masks.

The runner follows manifest order when \`dataset.manifest\` is configured and validates that each referenced image exists and remains inside the configured image directory. Current RF-DETR inference uses RGB images. Depth is preserved for a later RGB-D evaluation stage and is not currently fed to this model adapter.

The supplied checkpoint and dataset are intentionally excluded from Git. Keep the checkpoint in \`~/Downloads/weights_14.pt\` or change the \`models[0].weights\` path in \`configs/example.yaml\`.

### CPU-only RF-DETR setup on the current workstation

On Linux x86_64, uv resolves the official PyTorch CPU wheels for RF-DETR, avoiding unnecessary CUDA libraries on the Intel UHD laptop:

~~~bash
~/.local/bin/uv sync --extra rfdetr --extra dev --locked
~~~

Then run:

~~~bash
.venv/bin/segtest validate-config --config configs/example.yaml
.venv/bin/segtest run --config configs/example.yaml
~~~

Do not commit model weights, datasets, generated output folders or any private training artifacts.

## Interactive model comparison report

Use compare mode with at least two model checkpoints configured in `configs/compare.yaml`:

~~~bash
.venv/bin/segtest compare --config configs/compare.yaml
~~~

The result is an HTML report (`comparison_report.html`) with a scan browser. Select any scan from the dropdown, use Previous/Next to move through the scans, and switch the view between side-by-side, baseline-only, and candidate-only. Both model panels update together with their annotated image, instance-ID legend, detection count, mean confidence, and inference time. The scan list is ordered by the largest detection-count differences first.

The report uses a fixed restrained blue, teal, amber, and violet accent palette on a white background. It has no theme picker, gradients, or PDF-generation step. Per-image and aggregate metrics remain available in tables, with the interactive scan viewer for visual inspection.
