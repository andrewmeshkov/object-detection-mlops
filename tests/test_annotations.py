"""Unit tests for annotation conversion."""

from pathlib import Path

from src.stage2_preprocessing.convert_annotations import coco_bbox_to_yolo, convert_coco_to_yolo


def test_coco_bbox_to_yolo_center():
    cx, cy, w, h = coco_bbox_to_yolo([50, 50, 100, 100], 200, 200)
    assert abs(cx - 0.5) < 1e-6
    assert abs(cy - 0.5) < 1e-6
    assert abs(w - 0.5) < 1e-6
    assert abs(h - 0.5) < 1e-6


def test_convert_coco_to_yolo(tmp_path: Path):
    coco = {
        "images": [{"id": 1, "file_name": "a.jpg", "width": 100, "height": 100}],
        "categories": [{"id": 10, "name": "cat"}],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 10, "bbox": [10, 10, 20, 20], "iscrowd": 0}
        ],
    }
    coco_path = tmp_path / "annotations.json"
    coco_path.write_text(__import__("json").dumps(coco), encoding="utf-8")
    labels = tmp_path / "labels"
    meta = convert_coco_to_yolo(coco_path, tmp_path, labels)
    assert meta["nc"] == 1
    assert meta["names"][0] == "cat"
    content = (labels / "a.txt").read_text(encoding="utf-8").strip().split()
    assert content[0] == "0"
