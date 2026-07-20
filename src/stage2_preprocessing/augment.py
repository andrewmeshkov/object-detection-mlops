"""2.3 Apply imgaug augmentations and write extra YOLO samples."""

from __future__ import annotations

import argparse
import logging
import random
from pathlib import Path

import cv2
import imgaug.augmenters as iaa
import numpy as np
from imgaug.augmentables.bbs import BoundingBox, BoundingBoxesOnImage

from src.common.config import load_pipeline_config
from src.common.logging_utils import setup_logging

logger = logging.getLogger(__name__)


def build_augmenter(cfg: dict) -> iaa.Augmenter:
    aug = cfg["dataset"]["augmentation"]
    return iaa.Sequential(
        [
            iaa.Sometimes(0.5, iaa.Affine(rotate=(-aug["rotate_limit"], aug["rotate_limit"]))),
            iaa.Sometimes(0.5, iaa.MultiplyBrightness((1 - aug["brightness_limit"], 1 + aug["brightness_limit"]))),
            iaa.Sometimes(0.3, iaa.AdditiveGaussianNoise(scale=aug["noise_scale"] * 255)),
            iaa.Fliplr(0.5),
        ]
    )


def yolo_to_bbs(label_path: Path, w: int, h: int) -> tuple[BoundingBoxesOnImage, list[int]]:
    classes: list[int] = []
    boxes: list[BoundingBox] = []
    if label_path.exists():
        for line in label_path.read_text(encoding="utf-8").strip().splitlines():
            if not line.strip():
                continue
            cls, cx, cy, bw, bh = line.split()
            cls_i = int(cls)
            cx, cy, bw, bh = map(float, (cx, cy, bw, bh))
            x1 = (cx - bw / 2) * w
            y1 = (cy - bh / 2) * h
            x2 = (cx + bw / 2) * w
            y2 = (cy + bh / 2) * h
            boxes.append(BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2))
            classes.append(cls_i)
    return BoundingBoxesOnImage(boxes, shape=(h, w, 3)), classes


def bbs_to_yolo(bbs: BoundingBoxesOnImage, classes: list[int], w: int, h: int) -> list[str]:
    lines = []
    for bb, cls in zip(bbs.bounding_boxes, classes):
        bb = bb.clip_out_of_image((h, w, 3))
        if bb.width <= 1 or bb.height <= 1:
            continue
        cx = ((bb.x1 + bb.x2) / 2) / w
        cy = ((bb.y1 + bb.y2) / 2) / h
        bw = (bb.x2 - bb.x1) / w
        bh = (bb.y2 - bb.y1) / h
        lines.append(f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    return lines


def augment_dataset(
    images_dir: str | Path,
    labels_dir: str | Path,
    out_images: str | Path,
    out_labels: str | Path,
    factor: int | None = None,
    seed: int = 42,
) -> dict:
    cfg = load_pipeline_config()
    factor = factor if factor is not None else int(cfg["dataset"]["augmentation"]["factor"])
    if not cfg["dataset"]["augmentation"].get("enabled", True):
        logger.info("Augmentation disabled in config")
        return {"n_augmented": 0}

    random.seed(seed)
    np.random.seed(seed)
    augmenter = build_augmenter(cfg)

    images_dir, labels_dir = Path(images_dir), Path(labels_dir)
    out_images, out_labels = Path(out_images), Path(out_labels)
    out_images.mkdir(parents=True, exist_ok=True)
    out_labels.mkdir(parents=True, exist_ok=True)

    # copy originals
    n_aug = 0
    for img_path in sorted(images_dir.glob("*.jpg")) + sorted(images_dir.glob("*.png")):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        # keep original
        dest_img = out_images / f"{img_path.stem}.jpg"
        cv2.imwrite(str(dest_img), img)
        lbl = labels_dir / f"{img_path.stem}.txt"
        (out_labels / f"{img_path.stem}.txt").write_text(
            lbl.read_text(encoding="utf-8") if lbl.exists() else "", encoding="utf-8"
        )

        bbs, classes = yolo_to_bbs(lbl, w, h)
        for i in range(factor):
            aug_img, aug_bbs = augmenter(image=img, bounding_boxes=bbs)
            lines = bbs_to_yolo(aug_bbs, classes, w, h)
            stem = f"{img_path.stem}_aug{i}"
            cv2.imwrite(str(out_images / f"{stem}.jpg"), aug_img)
            (out_labels / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            n_aug += 1

    logger.info("Wrote originals + %s augmented images", n_aug)
    return {"n_augmented": n_aug, "out_images": str(out_images), "out_labels": str(out_labels)}


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", default="data/processed/images_resized")
    parser.add_argument("--labels", default="data/processed/labels_all")
    parser.add_argument("--out-images", default="data/processed/images_aug")
    parser.add_argument("--out-labels", default="data/processed/labels_aug")
    parser.add_argument("--factor", type=int, default=None)
    args = parser.parse_args()
    result = augment_dataset(args.images, args.labels, args.out_images, args.out_labels, args.factor)
    print(result)


if __name__ == "__main__":
    main()
