import json

from PIL import Image

from segtest.report import generate_comparison_report


def test_comparison_report_has_interactive_scan_browser_and_fixed_accents(tmp_path):
    model_names = ["model-a", "model-b"]
    summaries = []
    image_path = tmp_path / "images" / "sample.jpg"
    image_path.parent.mkdir()
    Image.new("RGB", (128, 80), (30, 30, 30)).save(image_path)

    for index, name in enumerate(model_names):
        model_dir = tmp_path / name
        annotated = model_dir / "annotated" / "sample.jpg"
        annotated.parent.mkdir(parents=True)
        Image.new("RGB", (128, 110), (50, 50, 50)).save(annotated)
        predictions = [
            {
                "image": str(image_path),
                "inference_ms": 100.0 + index,
                "detections": [
                    {
                        "class_id": 0,
                        "class_name": "class_id_0",
                        "confidence": 0.9 - index * 0.1,
                        "bbox_xyxy": [5, 5, 30, 30],
                    }
                ],
            }
        ]
        (model_dir / "predictions.json").write_text(json.dumps(predictions))
        summaries.append(
            {
                "model": name,
                "type": "custom",
                "status": "ok",
                "images_processed": 1,
                "successful_images": 1,
                "failed_images": 0,
                "median_inference_ms": 100.0 + index,
                "mean_inference_ms": 100.0 + index,
                "p95_inference_ms": 100.0 + index,
                "fps": 10.0,
                "load_ms": 2.0,
                "process_peak_rss_mb": 10.0,
            }
        )

    report = generate_comparison_report(tmp_path, summaries, 0.25)
    content = report.read_text()

    assert report.is_file()
    assert "Model comparison report" in content
    assert "Per-image comparison" in content
    assert "Scan comparison" in content
    assert "id_1" in content
    assert "@media print" in content
    assert "linear-gradient" not in content
    assert "radial-gradient" not in content
    assert "View style studio" not in content
    assert 'id="reportTheme"' not in content
    assert 'id="scanSelect"' in content
    assert 'id="scanView"' in content
    assert 'id="previousScan"' in content
    assert 'id="nextScan"' in content
    assert "const scanItems" in content
    assert "function renderScan" in content
    assert "side-by-side" in content
    assert "--blue:" in content
    assert "--teal:" in content
    assert "--amber:" in content
    assert "--violet:" in content
    assert "sample.jpg" in content
    assert not (tmp_path / "comparison_report.pdf").exists()
    assert "_export_pdf" not in content
    assert (tmp_path / "comparison.csv").is_file()
    assert (tmp_path / "comparison_data.json").is_file()


def test_report_instance_labels_match_detection_order():
    from segtest.report import _ordered_label_details

    detections = [
        {"class_id": 3, "confidence": 0.9, "bbox_xyxy": [20, 10, 50, 40]},
        {"class_id": 1, "confidence": 0.8, "bbox_xyxy": [10, 5, 30, 30]},
    ]
    labels = _ordered_label_details(detections)
    assert [item["label"] for item in labels] == ["id_1", "id_2"]
    assert len({item["color"] for item in labels}) == 2
