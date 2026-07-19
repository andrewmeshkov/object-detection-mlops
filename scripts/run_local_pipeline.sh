#!/usr/bin/env bash
# Local dry-run of stages 1–2 on a folder of images + annotations (no S3 required).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
RAW="${1:-$ROOT/data/raw/current}"
VERSION="${2:-localdev}"

python -m src.stage2_preprocessing.convert_annotations --raw-dir "$RAW" --labels-dir "$ROOT/data/processed/labels_all"
python -m src.stage2_preprocessing.resample_normalize --src "$RAW" --dst "$ROOT/data/processed/images_resized"
python -m src.stage2_preprocessing.augment --images "$ROOT/data/processed/images_resized" --labels "$ROOT/data/processed/labels_all"
python -m src.stage2_preprocessing.split_dataset --images "$ROOT/data/processed/images_aug" --labels "$ROOT/data/processed/labels_aug" --out "$ROOT/data/processed/yolo"

echo "Prepared YOLO dataset at $ROOT/data/processed/yolo (version tag: $VERSION)"
echo "Next: python -m src.stage3_training.train_yolov8 --data $ROOT/data/processed/yolo/data.yaml --epochs 1"
