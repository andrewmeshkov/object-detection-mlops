"""3.1 Train YOLOv8 in a containerized job with MLflow logging."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import mlflow
from ultralytics import YOLO

from src.common.config import get_model_config, load_pipeline_config
from src.common.logging_utils import setup_logging
from src.stage3_training.mlflow_utils import (
    log_epoch_metrics,
    log_params,
    log_ultralytics_weights,
    maybe_register_model,
    setup_mlflow,
)

logger = logging.getLogger(__name__)


class MLflowCallback:
    """Ultralytics callback that logs epoch metrics to MLflow."""

    def on_fit_epoch_end(self, trainer):  # noqa: N802
        metrics = {}
        for k, v in (trainer.metrics or {}).items():
            key = str(k).replace("(", "").replace(")", "").replace("/", "_")
            try:
                metrics[key] = float(v)
            except (TypeError, ValueError):
                continue
        # Common aliases
        if "metrics/mAP50(B)" in (trainer.metrics or {}):
            metrics["map50"] = float(trainer.metrics["metrics/mAP50(B)"])
        if "metrics/recall(B)" in (trainer.metrics or {}):
            metrics["recall"] = float(trainer.metrics["metrics/recall(B)"])
        box_loss = getattr(trainer, "loss_items", None)
        if box_loss is not None and len(box_loss):
            metrics["loss"] = float(box_loss[0])
        log_epoch_metrics(int(trainer.epoch), metrics)


def train(data_yaml: str, epochs: int | None = None, batch: int | None = None) -> dict:
    cfg = load_pipeline_config()
    ycfg = get_model_config("yolov8")
    epochs = epochs or int(cfg["training"]["epochs"])
    batch = batch or int(cfg["training"]["batch_size"])

    with setup_mlflow("yolov8", tags={"model": "yolov8", "framework": "ultralytics"}):
        log_params(
            {
                "model": ycfg.get("model", "yolov8n.pt"),
                "epochs": epochs,
                "batch": batch,
                "imgsz": ycfg.get("imgsz", 640),
                "data": data_yaml,
                "lr0": ycfg.get("lr0", 0.01),
            }
        )
        model = YOLO(ycfg.get("model", "yolov8n.pt"))
        model.add_callback("on_fit_epoch_end", MLflowCallback().on_fit_epoch_end)
        results = model.train(
            data=data_yaml,
            epochs=epochs,
            batch=batch,
            imgsz=ycfg.get("imgsz", 640),
            project=ycfg.get("project", "runs/yolov8"),
            name=ycfg.get("name", "train"),
            exist_ok=True,
            device=ycfg.get("device", 0),
        )
        best = Path(results.save_dir) / "weights" / "best.pt"
        if best.exists():
            log_ultralytics_weights(str(best))
            mlflow.log_param("best_weights", str(best))

        map50 = float(getattr(results, "results_dict", {}).get("metrics/mAP50(B)", 0.0) or 0.0)
        mlflow.log_metric("final_map50", map50)
        reg = maybe_register_model("yolov8", map50)
        out = {"model": "yolov8", "map50": map50, "best_weights": str(best), "registry": reg}
        logger.info("YOLOv8 done: %s", out)
        return out


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/processed/yolo/data.yaml")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None)
    args = parser.parse_args()
    print(train(args.data, args.epochs, args.batch))


if __name__ == "__main__":
    main()
