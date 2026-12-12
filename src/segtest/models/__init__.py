from __future__ import annotations

from typing import Any

from segtest.models.custom import CustomAdapter
from segtest.models.rfdetr import RFDETRAdapter
from segtest.models.yolo import YOLOAdapter


def create_adapter(config: dict[str, Any]):
    model_type = str(config["type"]).lower()
    if model_type == "yolo":
        return YOLOAdapter(config)
    if model_type == "rfdetr":
        return RFDETRAdapter(config)
    if model_type == "custom":
        return CustomAdapter(config)
    raise ValueError(f"Unsupported model adapter: {model_type}")
