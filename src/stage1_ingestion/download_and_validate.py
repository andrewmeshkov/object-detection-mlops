"""1.2 Download images + JSON annotations and validate integrity."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from src.common.config import load_pipeline_config
from src.common.logging_utils import setup_logging
from src.common.s3_utils import download_prefix, filter_by_extensions

logger = logging.getLogger(__name__)


def validate_pairs(
    local_dir: Path,
    image_extensions: list[str],
) -> dict:
    """Ensure each image has a matching JSON annotation (or COCO file covers all)."""
    images = filter_by_extensions(local_dir.rglob("*"), image_extensions)
    json_files = [p for p in local_dir.rglob("*.json") if p.is_file()]

    # COCO-style: single annotations.json
    coco_candidates = [p for p in json_files if p.name in {"annotations.json", "instances.json", "_annotations.coco.json"}]
    if coco_candidates:
        coco_path = coco_candidates[0]
        with open(coco_path, encoding="utf-8") as f:
            coco = json.load(f)
        coco_images = {img["file_name"] for img in coco.get("images", [])}
        local_names = {p.name for p in images}
        missing_images = sorted(coco_images - local_names)
        extra_images = sorted(local_names - coco_images)
        ok = not missing_images
        return {
            "mode": "coco",
            "n_images": len(images),
            "n_annotations_file_images": len(coco_images),
            "n_categories": len(coco.get("categories", [])),
            "n_annotations": len(coco.get("annotations", [])),
            "missing_images": missing_images,
            "extra_images": extra_images,
            "ok": ok,
            "coco_path": str(coco_path),
        }

    # Per-image JSON: image.jpg -> image.json
    missing_json: list[str] = []
    for img in images:
        ann = img.with_suffix(".json")
        if not ann.exists():
            missing_json.append(img.name)

    ok = len(images) > 0 and len(missing_json) == 0 and len(images) == len(
        [p for p in json_files if p.stem in {i.stem for i in images}]
    )
    return {
        "mode": "per_image_json",
        "n_images": len(images),
        "n_json": len(json_files),
        "missing_json": missing_json,
        "ok": ok and len(missing_json) == 0 and len(images) == len(json_files),
    }


def download_and_validate(
    batch_prefix: str,
    local_dir: str | Path,
    cfg: dict | None = None,
) -> dict:
    cfg = cfg or load_pipeline_config()
    local_dir = Path(local_dir)
    bucket = cfg["s3"]["raw_bucket"]
    downloaded = download_prefix(bucket, batch_prefix, local_dir)
    report = validate_pairs(local_dir, cfg["dataset"]["image_extensions"])
    report["downloaded_files"] = len(downloaded)
    report["local_dir"] = str(local_dir)
    report["batch_prefix"] = batch_prefix
    if not report["ok"]:
        raise RuntimeError(f"Integrity check failed: {json.dumps(report, ensure_ascii=False)}")
    logger.info("Integrity OK: %s images", report["n_images"])
    return report


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-prefix", required=True, help="S3 prefix, e.g. incoming/batch_001/")
    parser.add_argument("--local-dir", default="data/raw/current")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    report = download_and_validate(args.batch_prefix, args.local_dir)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
