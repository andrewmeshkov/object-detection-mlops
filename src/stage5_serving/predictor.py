"""Load Production model from MLflow and run object-detection inference."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.common.config import load_pipeline_config

logger = logging.getLogger(__name__)


class ObjectDetector:
    def __init__(self, model_uri: str | None = None):
        import mlflow

        cfg = load_pipeline_config()
        tracking_uri = cfg["mlflow"].get("tracking_uri") or os.getenv("MLFLOW_TRACKING_URI")
        if tracking_uri:
            mlflow.set_tracking_uri(tracking_uri)

        name = os.getenv("MODEL_NAME", cfg["mlflow"].get("registered_model_name", "object-detection"))
        stage = os.getenv("MODEL_STAGE", "Production")
        self.conf = float(os.getenv("CONFIDENCE_THRESHOLD", cfg["evaluation"]["conf_threshold"]))
        self.model_uri = model_uri or f"models:/{name}/{stage}"
        self.backend = "unknown"
        self.model = self._load()

    def _load(self) -> Any:
        import mlflow

        # Prefer ultralytics weights artifact; fall back to pyfunc / pytorch
        try:
            local = mlflow.artifacts.download_artifacts(self.model_uri)
            local_path = Path(local)
            weights = next(local_path.rglob("*.pt"), None) or next(local_path.rglob("best.pt"), None)
            if weights:
                from ultralytics import YOLO

                self.backend = "ultralytics"
                logger.info("Loaded ultralytics weights from %s", weights)
                return YOLO(str(weights))
        except Exception as exc:  # noqa: BLE001
            logger.warning("Ultralytics load failed: %s", exc)

        try:
            model = mlflow.pytorch.load_model(self.model_uri)
            self.backend = "pytorch"
            model.eval()
            logger.info("Loaded torch model from %s", self.model_uri)
            return model
        except Exception as exc:  # noqa: BLE001
            logger.warning("Torch load failed: %s", exc)

        model = mlflow.pyfunc.load_model(self.model_uri)
        self.backend = "pyfunc"
        return model

    def predict(self, image_bgr: np.ndarray) -> list[dict]:
        if self.backend == "ultralytics":
            results = self.model.predict(image_bgr, conf=self.conf, verbose=False)
            detections = []
            for r in results:
                if r.boxes is None:
                    continue
                for box in r.boxes:
                    xyxy = box.xyxy[0].tolist()
                    detections.append(
                        {
                            "bbox": [float(x) for x in xyxy],
                            "score": float(box.conf[0]),
                            "class_id": int(box.cls[0]),
                            "class_name": r.names.get(int(box.cls[0]), str(int(box.cls[0]))),
                        }
                    )
            return detections

        if self.backend == "pytorch":
            import torch
            from torchvision.transforms import functional as F

            rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            tensor = F.to_tensor(rgb)
            with torch.no_grad():
                out = self.model([tensor])[0]
            detections = []
            for box, score, label in zip(out["boxes"], out["scores"], out["labels"]):
                if float(score) < self.conf:
                    continue
                detections.append(
                    {
                        "bbox": [float(x) for x in box.tolist()],
                        "score": float(score),
                        "class_id": int(label) - 1,
                        "class_name": str(int(label) - 1),
                    }
                )
            return detections

        # pyfunc generic
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        pred = self.model.predict(rgb)
        return pred if isinstance(pred, list) else [{"raw": str(pred)}]
