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
- contact_sheets/<model>_high_confidence.jpg: standard detections.
- contact_sheets/<model>_low_confidence.jpg: uncertain detections for visual review.
- contact_sheets/comparison_*.jpg: cross-model comparison sheets when multiple models run.
- metrics.json and benchmark.csv: loading time, mean/median/p95 latency, FPS, detection counts, process RSS and peak RSS.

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
