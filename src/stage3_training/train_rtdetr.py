"""3.3 Train RT-DETR (ultralytics) with MLflow logging."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import mlflow
from ultralytics import RTDETR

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


def _on_fit_epoch_end(trainer):
    metrics = {}
    for k, v in (trainer.metrics or {}).items():
        key = str(k).replace("(", "").replace(")", "").replace("/", "_")
        try:
            metrics[key] = float(v)
        except (TypeError, ValueError):
            continue
    if "metrics/mAP50(B)" in (trainer.metrics or {}):
        metrics["map50"] = float(trainer.metrics["metrics/mAP50(B)"])
    if "metrics/recall(B)" in (trainer.metrics or {}):
        metrics["recall"] = float(trainer.metrics["metrics/recall(B)"])
    log_epoch_metrics(int(trainer.epoch), metrics)


def train(data_yaml: str, epochs: int | None = None, batch: int | None = None) -> dict:
    cfg = load_pipeline_config()
    rcfg = get_model_config("rtdetr")
    epochs = epochs or int(cfg["training"]["epochs"])
    batch = batch or int(rcfg.get("batch", cfg["training"]["batch_size"]))

    with setup_mlflow("rtdetr", tags={"model": "rtdetr", "framework": "ultralytics"}):
        log_params(
            {
                "model": rcfg.get("model", "rtdetr-l.pt"),
                "epochs": epochs,
                "batch": batch,
                "imgsz": rcfg.get("imgsz", 640),
                "data": data_yaml,
                "lr0": rcfg.get("lr0", 0.0001),
            }
        )
        model = RTDETR(rcfg.get("model", "rtdetr-l.pt"))
        model.add_callback("on_fit_epoch_end", _on_fit_epoch_end)
        results = model.train(
            data=data_yaml,
            epochs=epochs,
            batch=batch,
            imgsz=rcfg.get("imgsz", 640),
            project=rcfg.get("project", "runs/rtdetr"),
            name=rcfg.get("name", "train"),
            exist_ok=True,
            device=rcfg.get("device", 0),
        )
        best = Path(results.save_dir) / "weights" / "best.pt"
        if best.exists():
            log_ultralytics_weights(str(best))
        map50 = float(getattr(results, "results_dict", {}).get("metrics/mAP50(B)", 0.0) or 0.0)
        mlflow.log_metric("final_map50", map50)
        reg = maybe_register_model("rtdetr", map50)
        out = {"model": "rtdetr", "map50": map50, "best_weights": str(best), "registry": reg}
        logger.info("RT-DETR done: %s", out)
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
