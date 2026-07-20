"""5.1 FastAPI REST service with /predict and Prometheus metrics."""

from __future__ import annotations

import logging
import os
import time
from collections import deque
from typing import Deque

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from prometheus_client import Counter, Gauge, Histogram, generate_latest
from starlette.responses import Response

from src.common.logging_utils import setup_logging
from src.stage5_serving.predictor import ObjectDetector

setup_logging()
logger = logging.getLogger(__name__)

app = FastAPI(title="Object Detection Service", version="1.0.0")

REQUESTS = Counter("od_requests_total", "Total predict requests", ["status"])
LATENCY = Histogram("od_predict_latency_seconds", "Predict latency")
THROUGHPUT = Counter("od_images_total", "Images processed")
ACCURACY_GAUGE = Gauge("od_recent_mean_confidence", "Mean confidence over recent window")

_WINDOW_N = int(os.getenv("ACCURACY_WINDOW_N", "100"))
_recent_scores: Deque[float] = deque(maxlen=_WINDOW_N)
_detector: ObjectDetector | None = None


@app.on_event("startup")
def startup() -> None:
    global _detector
    uri = os.getenv("MODEL_URI")
    _detector = ObjectDetector(model_uri=uri)
    logger.info("Model loaded backend=%s uri=%s", _detector.backend, _detector.model_uri)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": _detector is not None}


@app.get("/metrics")
def metrics() -> Response:
    return Response(generate_latest(), media_type="text/plain")


@app.post("/predict")
async def predict(file: UploadFile = File(...)) -> JSONResponse:
    if _detector is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    start = time.perf_counter()
    try:
        raw = await file.read()
        arr = np.frombuffer(raw, dtype=np.uint8)
        image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if image is None:
            REQUESTS.labels(status="bad_request").inc()
            raise HTTPException(status_code=400, detail="Invalid image")
        detections = _detector.predict(image)
        for det in detections:
            _recent_scores.append(float(det.get("score", 0.0)))
        if _recent_scores:
            ACCURACY_GAUGE.set(sum(_recent_scores) / len(_recent_scores))
        REQUESTS.labels(status="ok").inc()
        THROUGHPUT.inc()
        return JSONResponse(
            {
                "detections": detections,
                "n_detections": len(detections),
                "latency_ms": (time.perf_counter() - start) * 1000,
            }
        )
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        REQUESTS.labels(status="error").inc()
        logger.exception("Predict failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        LATENCY.observe(time.perf_counter() - start)


def get_recent_mean_confidence() -> float:
    if not _recent_scores:
        return 1.0
    return sum(_recent_scores) / len(_recent_scores)
