"""4.4–4.5 Select winner and transition MLflow model to Production."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from mlflow.tracking import MlflowClient

from src.common.config import load_pipeline_config
from src.common.logging_utils import setup_logging
from src.stage3_training.mlflow_utils import setup_mlflow  # noqa: F401 — ensures env
import mlflow

logger = logging.getLogger(__name__)


def promote_to_production(model_key: str, version: str | None = None) -> dict:
    """
    model_key: short name like 'yolov8' or full registered name.
    """
    cfg = load_pipeline_config()
    tracking_uri = cfg["mlflow"].get("tracking_uri")
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)

    base = cfg["mlflow"].get("registered_model_name", "object-detection")
    name = model_key if "/" not in model_key and model_key.startswith(base) else f"{base}-{model_key}"
    if "/" in model_key:
        name, version = model_key.split("/", 1)

    client = MlflowClient()
    if version is None:
        # pick latest Staging (or latest version)
        versions = client.search_model_versions(f"name='{name}'")
        if not versions:
            raise RuntimeError(f"No versions found for {name}")
        staging = [v for v in versions if v.current_stage == "Staging"]
        chosen = staging[0] if staging else max(versions, key=lambda v: int(v.version))
        version = chosen.version

    client.transition_model_version_stage(
        name=name,
        version=version,
        stage="Production",
        archive_existing_versions=True,
    )
    client.set_model_version_tag(name, version, "stage_tag", "production")
    result = {"name": name, "version": version, "stage": "Production"}
    logger.info("Promoted %s", result)
    return result


def promote_from_best_json(best_json: str | Path) -> dict:
    with open(best_json, encoding="utf-8") as f:
        best = json.load(f)
    model = best.get("model") or best.get("name")
    version = best.get("version")
    registry = best.get("registry")
    if registry and "/" in str(registry):
        return promote_to_production(str(registry))
    return promote_to_production(str(model), str(version) if version else None)


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser()
    parser.add_argument("--best-json", default="outputs/best_model.json")
    parser.add_argument("--model", default=None, help="Override: yolov8 | faster_rcnn | rtdetr")
    parser.add_argument("--version", default=None)
    args = parser.parse_args()
    if args.model:
        print(json.dumps(promote_to_production(args.model, args.version), indent=2))
    else:
        print(json.dumps(promote_from_best_json(args.best_json), indent=2))


if __name__ == "__main__":
    main()
