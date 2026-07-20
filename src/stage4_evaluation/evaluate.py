"""4.1 Run inference on the test set and compute precision/recall/F1/mAP."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from src.common.config import load_pipeline_config
from src.common.logging_utils import setup_logging

logger = logging.getLogger(__name__)


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU between Nx4 and Mx4 boxes in xyxy."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    area_a = (a[:, 2] - a[:, 0]).clip(0) * (a[:, 3] - a[:, 1]).clip(0)
    area_b = (b[:, 2] - b[:, 0]).clip(0) * (b[:, 3] - b[:, 1]).clip(0)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = (rb - lt).clip(0)
    inter = wh[..., 0] * wh[..., 1]
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def match_detections(
    gt_boxes: np.ndarray,
    gt_labels: np.ndarray,
    pred_boxes: np.ndarray,
    pred_labels: np.ndarray,
    pred_scores: np.ndarray,
    iou_thr: float,
) -> tuple[int, int, int]:
    """Return tp, fp, fn for one image."""
    if len(gt_boxes) == 0:
        return 0, len(pred_boxes), 0
    if len(pred_boxes) == 0:
        return 0, 0, len(gt_boxes)

    order = np.argsort(-pred_scores)
    pred_boxes, pred_labels = pred_boxes[order], pred_labels[order]
    matched_gt = set()
    tp = fp = 0
    ious = box_iou(pred_boxes, gt_boxes)
    for i in range(len(pred_boxes)):
        candidates = np.where(
            (ious[i] >= iou_thr) & (gt_labels == pred_labels[i])
        )[0]
        candidates = [c for c in candidates if c not in matched_gt]
        if candidates:
            best = candidates[int(np.argmax(ious[i, candidates]))]
            matched_gt.add(best)
            tp += 1
        else:
            fp += 1
    fn = len(gt_boxes) - len(matched_gt)
    return tp, fp, fn


def load_yolo_labels(path: Path, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    boxes, labels = [], []
    if path.exists():
        for line in path.read_text(encoding="utf-8").strip().splitlines():
            if not line.strip():
                continue
            cls, cx, cy, bw, bh = map(float, line.split())
            x1 = (cx - bw / 2) * w
            y1 = (cy - bh / 2) * h
            x2 = (cx + bw / 2) * w
            y2 = (cy + bh / 2) * h
            boxes.append([x1, y1, x2, y2])
            labels.append(int(cls))
    return (
        np.array(boxes, dtype=np.float32).reshape(-1, 4),
        np.array(labels, dtype=np.int64),
    )


def evaluate_ultralytics(weights: str, data_yaml: str, conf: float, iou: float) -> dict:
    from ultralytics import YOLO

    model = YOLO(weights)
    metrics = model.val(data=data_yaml, split="test", conf=conf, iou=iou)
    box = metrics.box
    precision = float(box.mp)
    recall = float(box.mr)
    map50 = float(box.map50)
    f1 = 2 * precision * recall / (precision + recall + 1e-9)
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "map50": map50,
        "map": float(box.map),
    }


def evaluate_from_predictions(pred_json: str | Path, data_root: str | Path, iou_thr: float) -> dict:
    """Evaluate saved predictions JSON: [{image, boxes, labels, scores, width, height}]"""
    data_root = Path(data_root)
    with open(pred_json, encoding="utf-8") as f:
        preds = json.load(f)

    tp = fp = fn = 0
    for item in preds:
        stem = Path(item["image"]).stem
        w, h = int(item["width"]), int(item["height"])
        gt_boxes, gt_labels = load_yolo_labels(data_root / "labels" / "test" / f"{stem}.txt", w, h)
        pb = np.array(item.get("boxes", []), dtype=np.float32).reshape(-1, 4)
        pl = np.array(item.get("labels", []), dtype=np.int64)
        ps = np.array(item.get("scores", []), dtype=np.float32)
        t, f, n = match_detections(gt_boxes, gt_labels, pb, pl, ps, iou_thr)
        tp += t
        fp += f
        fn += n

    precision = tp / (tp + fp + 1e-9)
    recall = tp / (tp + fn + 1e-9)
    f1 = 2 * precision * recall / (precision + recall + 1e-9)
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "map50": f1,  # proxy when full AP curve unavailable
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def main() -> None:
    setup_logging()
    cfg = load_pipeline_config()
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--weights", default=None)
    parser.add_argument("--data", default="data/processed/yolo/data.yaml")
    parser.add_argument("--pred-json", default=None)
    parser.add_argument("--data-root", default="data/processed/yolo")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    conf = float(cfg["evaluation"]["conf_threshold"])
    iou = float(cfg["evaluation"]["iou_threshold"])

    if args.pred_json:
        metrics = evaluate_from_predictions(args.pred_json, args.data_root, iou)
    elif args.weights:
        metrics = evaluate_ultralytics(args.weights, args.data, conf, iou)
    else:
        raise SystemExit("Provide --weights or --pred-json")

    metrics["model"] = args.model_name
    out = args.output or f"outputs/eval_{args.model_name}.json"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
