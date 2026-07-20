import numpy as np
import pytest
from fastapi.testclient import TestClient


class DummyDetector:
    backend = "dummy"
    model_uri = "models:/dummy/Production"

    def __init__(self, *args, **kwargs):
        pass

    def predict(self, image_bgr):
        return [{"bbox": [1, 2, 3, 4], "score": 0.9, "class_id": 0, "class_name": "obj"}]


@pytest.fixture()
def client(monkeypatch):
    monkeypatch.setattr(
        "src.stage5_serving.predictor.ObjectDetector",
        DummyDetector,
    )
    import src.stage5_serving.app as app_module

    monkeypatch.setattr(app_module, "ObjectDetector", DummyDetector)
    monkeypatch.setattr(app_module, "_detector", DummyDetector())
    with TestClient(app_module.app) as c:
        # Ensure detector is dummy even if startup ran
        app_module._detector = DummyDetector()
        yield c


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_predict(client):
    import cv2

    img = np.zeros((32, 32, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    resp = client.post(
        "/predict",
        files={"file": ("x.png", buf.tobytes(), "image/png")},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["n_detections"] == 1
    assert body["detections"][0]["score"] == 0.9
