# Annotation visual-style configurator

The configurator previews the **real detections and segmentation masks** produced by a SegTest run. It does not draw placeholder boxes or invent sample detections.

## 1. Generate visualization data

Run the selected experiment as usual:

```bash
.venv/bin/segtest run --config configs/example.yaml
```

Each model output now contains:

- `predictions.json` — normalized per-image detections and benchmark timing.
- `visualization_data.json` — source image names, image dimensions, actual predicted bounding boxes, instance IDs, confidence values, and simplified polygons extracted from the predicted masks.
- `annotated/` — annotated source frames.

The visualization export contains detections at or above `inference.confidence_threshold`. Mask polygons are written in original RGB-image pixel coordinates. Detection-only models still export IDs and boxes, but their `mask_polygons` arrays are empty.

## 2. Open the configurator

From the repository root, serve the repository over HTTP:

```bash
python3 -m http.server 8008
```

Open `http://localhost:8008/tools/visual-style-configurator.html`.

In the left panel, load both inputs:

1. **Dataset image folder** — select the RGB image directory used by the run, for example `data/box_labeling_handoff/images/`.
2. **Instance mask data** — select `visualization_data.json` from the model output directory, for example `runs/<run-name>/RF-DETR-Seg-Medium-4class/visualization_data.json`.

Choose a frame from the dropdown. The main preview and contact-sheet tile previews render that frame's real image, predicted boxes, and exported mask contours.

## 3. Configure the visual style

Available controls:

- Palette: `rainbow_unique`, `high_contrast`, `pastel_unique`, or `vivid_unique`.
- Outline target: bounding box, mask contour, both, or none.
- Instance border thickness: 1–5 px.
- Mask fill and opacity.
- ID convention: `id_1`, `ID 1`, `#1`, numeric, or `instance_1`.
- Label placement: top legend/menu, above each instance, inside each instance, or hidden.
- Label appearance: color swatch, filled tag, outlined tag, or plain ID.
- Contact-sheet columns and tile border.

Instance IDs and colors are assigned consistently in top-to-bottom, then left-to-right order within each frame. IDs restart at `id_1` for each frame. The default top legend keeps labels away from the segmented objects. Border strokes are drawn after mask blending so the configured border width and color stay crisp.

## 4. Export and apply the config

Use **Download JSON** or **Copy config**. Save the downloaded file in the repository, for example `configs/my-visual-style.json`, then run:

```bash
.venv/bin/segtest run \
  --config configs/example.yaml \
  --style-config configs/my-visual-style.json
```

The JSON exported by the configurator is validated and applied to annotated images and contact sheets. The chosen palette, instance outlines, mask opacity, label convention/placement/style, contact-sheet columns and tile border are shared by both output types.

A ready-to-edit example is available at `configs/visual-style.example.json`.

## Notes

- The preview represents model output, not ground truth. A visually plausible mask does not establish that the model detected the correct object.
- Polygon export simplifies each mask contour for a compact browser preview. The full-resolution mask arrays are still used for the Python annotated outputs.
- Keep the image directory and the run's `visualization_data.json` together when using the configurator. The HTML reads files selected in the browser; it does not upload them to a server.
