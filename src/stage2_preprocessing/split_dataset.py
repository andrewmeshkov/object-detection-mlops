"""2.4 Stratified train/val/test split (70/20/10 by default)."""

from __future__ import annotations

import argparse
import json
import logging
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from src.common.config import load_pipeline_config
from src.common.logging_utils import setup_logging

logger = logging.getLogger(__name__)


def primary_class(label_path: Path) -> int:
    """Use the most frequent class in the label file as stratification key."""
    if not label_path.exists() or not label_path.read_text(encoding="utf-8").strip():
        return -1
    counts: Counter = Counter()
    for line in label_path.read_text(encoding="utf-8").strip().splitlines():
        counts[int(line.split()[0])] += 1
    return counts.most_common(1)[0][0]


def stratified_split(
    stems: list[str],
    labels: list[int],
    ratios: tuple[float, float, float],
    seed: int,
) -> dict[str, list[str]]:
    train_r, val_r, test_r = ratios
    assert abs(train_r + val_r + test_r - 1.0) < 1e-6

    # If too few samples per class, fall back to random split
    counts = Counter(labels)
    can_stratify = all(c >= 2 for c in counts.values()) and len(stems) >= 10

    if can_stratify:
        train_stems, temp_stems, train_y, temp_y = train_test_split(
            stems, labels, test_size=(1 - train_r), random_state=seed, stratify=labels
        )
        relative_test = test_r / (val_r + test_r)
        if len(set(temp_y)) > 1 and min(Counter(temp_y).values()) >= 2:
            val_stems, test_stems = train_test_split(
                temp_stems, test_size=relative_test, random_state=seed, stratify=temp_y
            )
        else:
            val_stems, test_stems = train_test_split(
                temp_stems, test_size=relative_test, random_state=seed
            )
    else:
        rng = np.random.default_rng(seed)
        idx = rng.permutation(len(stems))
        n_train = int(len(stems) * train_r)
        n_val = int(len(stems) * val_r)
        train_stems = [stems[i] for i in idx[:n_train]]
        val_stems = [stems[i] for i in idx[n_train : n_train + n_val]]
        test_stems = [stems[i] for i in idx[n_train + n_val :]]

    return {"train": train_stems, "val": val_stems, "test": test_stems}


def split_and_materialize(
    images_dir: str | Path,
    labels_dir: str | Path,
    out_root: str | Path,
    ratios: tuple[float, float, float] | None = None,
    seed: int | None = None,
) -> dict:
    cfg = load_pipeline_config()
    split_cfg = cfg["dataset"]["split"]
    ratios = ratios or (split_cfg["train"], split_cfg["val"], split_cfg["test"])
    seed = seed if seed is not None else int(split_cfg["seed"])

    images_dir, labels_dir, out_root = Path(images_dir), Path(labels_dir), Path(out_root)
    image_paths = sorted(list(images_dir.glob("*.jpg")) + list(images_dir.glob("*.png")))
    stems = [p.stem for p in image_paths]
    labels = [primary_class(labels_dir / f"{s}.txt") for s in stems]
    splits = stratified_split(stems, labels, ratios, seed)

    stem_to_path = {p.stem: p for p in image_paths}
    summary: dict = {"counts": {}, "ratios": list(ratios), "seed": seed}

    for split_name, split_stems in splits.items():
        img_out = out_root / "images" / split_name
        lbl_out = out_root / "labels" / split_name
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)
        for stem in split_stems:
            src = stem_to_path[stem]
            dest_img = img_out / f"{stem}.jpg"
            if src.suffix.lower() == ".jpg":
                shutil.copy2(src, dest_img)
            else:
                # normalize extension for YOLO consumers
                shutil.copy2(src, dest_img)
            src_lbl = labels_dir / f"{stem}.txt"
            dest_lbl = lbl_out / f"{stem}.txt"
            dest_lbl.write_text(
                src_lbl.read_text(encoding="utf-8") if src_lbl.exists() else "",
                encoding="utf-8",
            )
        summary["counts"][split_name] = len(split_stems)

    # Write data.yaml for YOLO / RT-DETR
    classes_path = out_root.parent / "classes.json"
    names = {}
    if classes_path.exists():
        with open(classes_path, encoding="utf-8") as f:
            names = json.load(f).get("names", {})
        # yaml needs list or dict with int keys
        if isinstance(names, dict):
            names = {int(k): v for k, v in names.items()}

    data_yaml = out_root / "data.yaml"
    lines = [
        f"path: {out_root.resolve()}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        f"nc: {len(names)}",
        "names:",
    ]
    for i in sorted(names.keys()) if names else []:
        lines.append(f"  {i}: {names[i]}")
    if not names:
        lines.append("  0: object")
    data_yaml.write_text("\n".join(lines) + "\n", encoding="utf-8")
    summary["data_yaml"] = str(data_yaml)
    logger.info("Split done: %s", summary["counts"])
    return summary


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", default="data/processed/images_aug")
    parser.add_argument("--labels", default="data/processed/labels_aug")
    parser.add_argument("--out", default="data/processed/yolo")
    args = parser.parse_args()
    summary = split_and_materialize(args.images, args.labels, args.out)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
