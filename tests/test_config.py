from pathlib import Path

import pytest

from segtest.config import load_config, validate_config


def test_example_config_is_valid():
    project_root = Path(__file__).parents[1]
    config = load_config(project_root / "configs" / "example.yaml")
    assert len(config["models"]) == 2
    assert config["contact_sheets"]["include_low_confidence"] is True


def test_rejects_review_floor_above_report_threshold():
    config = {
        "inference": {"confidence_threshold": 0.25, "min_confidence": 0.4},
        "contact_sheets": {"low_confidence_min": 0.01, "low_confidence_max": 0.25, "columns": 4},
        "models": [{"name": "demo", "type": "rfdetr"}],
    }
    with pytest.raises(ValueError):
        validate_config(config)
