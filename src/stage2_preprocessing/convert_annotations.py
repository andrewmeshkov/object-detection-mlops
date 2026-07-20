"""2.1 Convert COCO / custom JSON annotations to YOLO format."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from src.common.logging_utils import setup_logging

logger = logging.getLogger(__name__)


def coco_bbox_to_yolo(
    bbox: list[float], img_w: float, img_h: float
) -> tuple[float, float, float, float]:
    """COCO [x,y,w,h] absolute -> YOLO [cx,cy,w,h] normalized."""
    x, y, w, h = bbox
    cx = (x + w / 2.0) / img_w
    cy = (y + h / 2.0) / img_h
    return cx, cy, w / img_w, h / img_h


def convert_coco_to_yolo(
    coco_path: str | Path,
    images_dir: str | Path,
    labels_dir: str | Path,
) -> dict:
    coco_path = Path(coco_path)
    images_dir = Path(images_dir)
    labels_dir = Path(labels_dir)
    labels_dir.mkdir(parents=True, exist_ok=True)

    with open(coco_path, encoding="utf-8") as f:
        coco = json.load(f)

    cats = sorted(coco.get("categories", []), key=lambda c: c["id"])
    cat_id_to_idx = {c["id"]: i for i, c in enumerate(cats)}
    names = {i: c["name"] for i, c in enumerate(cats)}

    images = {img["id"]: img for img in coco.get("images", [])}
    anns_by_image: dict[int, list] = {img_id: [] for img_id in images}
    for ann in coco.get("annotations", []):
        if ann.get("iscrowd", 0):
            continue
        anns_by_image.setdefault(ann["image_id"], []).append(ann)

    written = 0
    for img_id, img in images.items():
        w, h = float(img["width"]), float(img["height"])
        stem = Path(img["file_name"]).stem
        lines = []
        for ann in anns_by_image.get(img_id, []):
            cls = cat_id_to_idx[ann["category_id"]]
            cx, cy, bw, bh = coco_bbox_to_yolo(ann["bbox"], w, h)
            lines.append(f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        (labels_dir / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        written += 1

    meta = {"n_labels": written, "names": names, "nc": len(names)}
    logger.info("Converted %s label files, %s classes", written, len(names))
    return meta


def convert_per_image_json(
    raw_dir: str | Path,
    labels_dir: str | Path,
    class_to_id: dict[str, int] | None = None,
) -> dict:
    """Convert per-image JSON with absolute bboxes to YOLO labels."""
    raw_dir = Path(raw_dir)
    labels_dir = Path(labels_dir)
    labels_dir.mkdir(parents=True, exist_ok=True)
    class_to_id = dict(class_to_id or {})

    for jf in sorted(raw_dir.rglob("*.json")):
        if jf.name.startswith("dataset_") or jf.name.endswith("report"):
            continue
        with open(jf, encoding="utf-8") as f:
            data = json.load(f)
        w = float(data.get("width") or data.get("image_width") or 0)
        h = float(data.get("height") or data.get("image_height") or 0)
        objs = data.get("annotations") or data.get("objects") or data.get("bboxes") or []
        lines = []
        for obj in objs:
            label = str(obj.get("category") or obj.get("label") or obj.get("class") or "0")
            if label not in class_to_id:
                if label.isdigit():
                    class_to_id[label] = int(label)
                else:
                    class_to_id[label] = len(class_to_id)
            bbox = obj.get("bbox") or obj.get("bounding_box")
            if not bbox:
                continue
            # support [x,y,w,h] or {x,y,w,h}
            if isinstance(bbox, dict):
                bbox = [bbox["x"], bbox["y"], bbox["w"], bbox["h"]]
            if w <= 0 or h <= 0:
                continue
            cx, cy, bw, bh = coco_bbox_to_yolo([float(x) for x in bbox], w, h)
            lines.append(f"{class_to_id[label]} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        (labels_dir / f"{jf.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    names = {i: name for name, i in sorted(class_to_id.items(), key=lambda x: x[1])}
    # if keys were numeric strings, keep order by id
    if all(k.isdigit() for k in class_to_id):
        names = {i: str(i) for i in sorted(class_to_id.values())}
    return {"n_labels": len(list(labels_dir.glob("*.txt"))), "names": names, "nc": len(names)}


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser()
    parser.add_argument("--coco", default=None)
    parser.add_argument("--raw-dir", default="data/raw/current")
    parser.add_argument("--images-dir", default="data/raw/current")
    parser.add_argument("--labels-dir", default="data/processed/labels_all")
    parser.add_argument("--meta-out", default="data/processed/classes.json")
    args = parser.parse_args()

    if args.coco:
        meta = convert_coco_to_yolo(args.coco, args.images_dir, args.labels_dir)
    else:
        coco = next(Path(args.raw_dir).rglob("*annotations*.json"), None)
        is_coco = bool(
            coco
            and (
                "coco" in coco.name.lower()
                or coco.name in {"annotations.json", "instances.json"}
            )
        )
        if is_coco:
            meta = convert_coco_to_yolo(coco, args.images_dir, args.labels_dir)
        else:
            meta = convert_per_image_json(args.raw_dir, args.labels_dir)

    Path(args.meta_out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.meta_out, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
