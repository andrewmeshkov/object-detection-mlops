"""3.4–3.6 Shared MLflow helpers: params, metrics, model logging, registry."""

from __future__ import annotations

import logging
import os
from typing import Any

import mlflow
from mlflow.tracking import MlflowClient

from src.common.config import load_pipeline_config

logger = logging.getLogger(__name__)


def setup_mlflow(run_name: str, tags: dict[str, str] | None = None) -> mlflow.ActiveRun:
    cfg = load_pipeline_config()
    tracking_uri = cfg["mlflow"].get("tracking_uri") or os.getenv("MLFLOW_TRACKING_URI")
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(cfg["mlflow"]["experiment_name"])
    return mlflow.start_run(run_name=run_name, tags=tags or {})


def log_params(params: dict[str, Any]) -> None:
    # MLflow accepts flat string/number params
    flat = {k: (v if isinstance(v, (str, int, float, bool)) else str(v)) for k, v in params.items()}
    mlflow.log_params(flat)


def log_epoch_metrics(epoch: int, metrics: dict[str, float]) -> None:
    mlflow.log_metrics(metrics, step=epoch)


def log_pytorch_model(model: Any, artifact_path: str = "model") -> None:
    mlflow.pytorch.log_model(model, artifact_path=artifact_path)


def log_ultralytics_weights(weights_path: str, artifact_path: str = "model") -> None:
    mlflow.log_artifact(weights_path, artifact_path=artifact_path)


def maybe_register_model(
    model_name: str,
    map50: float,
    run_id: str | None = None,
    alias_stage: str = "Staging",
) -> str | None:
    """Register model if mAP@0.5 exceeds threshold; tag as Staging."""
    cfg = load_pipeline_config()
    threshold = float(cfg["mlflow"].get("map_register_threshold", 0.8))
    registered_name = cfg["mlflow"].get("registered_model_name", "object-detection")
    full_name = f"{registered_name}-{model_name}"

    if map50 < threshold:
        logger.info(
            "mAP@0.5=%.4f < threshold=%.2f — skip registry for %s",
            map50,
            threshold,
            model_name,
        )
        return None

    run_id = run_id or mlflow.active_run().info.run_id
    model_uri = f"runs:/{run_id}/model"
    result = mlflow.register_model(model_uri, full_name)
    client = MlflowClient()
    # MLflow 2.x stages via transition; also set tag
    try:
        client.transition_model_version_stage(
            name=full_name,
            version=result.version,
            stage=alias_stage,
            archive_existing_versions=False,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Stage transition failed (may use aliases): %s", exc)
        try:
            client.set_registered_model_alias(full_name, alias_stage.lower(), result.version)
        except Exception as exc2:  # noqa: BLE001
            logger.warning("Alias set failed: %s", exc2)

    client.set_model_version_tag(full_name, result.version, "map50", f"{map50:.6f}")
    client.set_model_version_tag(full_name, result.version, "stage_tag", "staging")
    logger.info("Registered %s v%s (Staging), mAP=%.4f", full_name, result.version, map50)
    return f"{full_name}/{result.version}"
