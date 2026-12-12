from pathlib import Path

import pytest

from segtest.config import apply_visual_style, load_config, validate_config


def test_example_config_is_valid():
    project_root = Path(__file__).parents[1]
    config = load_config(project_root / "configs" / "example.yaml")
    assert len(config["models"]) == 1
    assert config["models"][0]["variant"] == "medium"
    assert config["contact_sheets"]["include_low_confidence"] is True


def test_rejects_review_floor_above_report_threshold():
    config = {
        "inference": {"confidence_threshold": 0.25, "min_confidence": 0.4},
        "contact_sheets": {"low_confidence_min": 0.01, "low_confidence_max": 0.25, "columns": 4},
        "models": [{"name": "demo", "type": "rfdetr"}],
    }
    with pytest.raises(ValueError):
        validate_config(config)


def test_compare_config_has_two_checkpoints():
    project_root = Path(__file__).parents[1]
    config = load_config(project_root / "configs" / "compare.yaml")
    assert len(config["models"]) == 2
    assert config["models"][0]["weights"].endswith("weights_13.pt")
    assert config["models"][1]["weights"].endswith("weights_14.pt")
    assert config["inference"]["confidence_threshold"] == 0.25
    assert config["visualization"]["draw_boxes"] is False


def test_apply_visual_style_exported_by_html_configurator():
    project_root = Path(__file__).parents[1]
    config = load_config(project_root / "configs" / "example.yaml")
    updated = apply_visual_style(config, project_root / "configs" / "visual-style.example.json")
    style = updated["visualization"]["instance_style"]
    assert style["palette"] == "rainbow_unique"
    assert style["border_width_px"] == 2
    assert style["labels"]["format"] == "id_{index}"
    assert updated["contact_sheets"]["tile_border_width"] == 2
