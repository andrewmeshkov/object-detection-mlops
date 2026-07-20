"""Configuration loading helpers."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PIPELINE_CONFIG = ROOT / "configs" / "pipeline.yaml"


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_pipeline_config(path: str | Path | None = None) -> dict[str, Any]:
    load_dotenv()
    cfg = load_yaml(path or DEFAULT_PIPELINE_CONFIG)
    # Environment overrides for secrets / infra
    cfg.setdefault("s3", {})
    cfg["s3"]["raw_bucket"] = os.getenv("S3_RAW_BUCKET", cfg["s3"].get("raw_bucket", "raw-data"))
    cfg["s3"]["processed_bucket"] = os.getenv(
        "S3_PROCESSED_BUCKET", cfg["s3"].get("processed_bucket", "processed-data")
    )
    cfg["s3"]["artifacts_bucket"] = os.getenv(
        "S3_ARTIFACTS_BUCKET", cfg["s3"].get("artifacts_bucket", "ml-artifacts")
    )
    cfg.setdefault("mlflow", {})
    cfg["mlflow"]["tracking_uri"] = os.getenv(
        "MLFLOW_TRACKING_URI", cfg["mlflow"].get("tracking_uri", "http://localhost:5000")
    )
    cfg["mlflow"]["experiment_name"] = os.getenv(
        "MLFLOW_EXPERIMENT_NAME",
        cfg["mlflow"].get("experiment_name", "object-detection"),
    )
    if os.getenv("MAP_REGISTER_THRESHOLD"):
        cfg["mlflow"]["map_register_threshold"] = float(os.getenv("MAP_REGISTER_THRESHOLD"))
    return cfg


def get_model_config(model: str) -> dict[str, Any]:
    mapping = {
        "yolov8": ROOT / "configs" / "yolo.yaml",
        "faster_rcnn": ROOT / "configs" / "faster_rcnn.yaml",
        "rtdetr": ROOT / "configs" / "rtdetr.yaml",
    }
    if model not in mapping:
        raise ValueError(f"Unknown model '{model}'. Expected one of {list(mapping)}")
    return load_yaml(mapping[model])
