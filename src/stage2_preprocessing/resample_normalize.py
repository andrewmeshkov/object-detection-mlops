"""2.2 Resize images to a fixed size and optionally normalize for inspection."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import cv2
import numpy as np

from src.common.config import load_pipeline_config
from src.common.logging_utils import setup_logging
from src.common.s3_utils import filter_by_extensions

logger = logging.getLogger(__name__)


def resize_with_letterbox(
    image: np.ndarray,
    size: tuple[int, int],
    color: tuple[int, int, int] = (114, 114, 114),
) -> tuple[np.ndarray, float, tuple[float, float]]:
    """Resize keeping aspect ratio, pad to size. Returns image, scale, (pad_x, pad_y)."""
    th, tw = size[1], size[0]
    h, w = image.shape[:2]
    scale = min(tw / w, th / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((th, tw, 3), color, dtype=np.uint8)
    pad_x = (tw - nw) / 2
    pad_y = (th - nh) / 2
    canvas[int(pad_y) : int(pad_y) + nh, int(pad_x) : int(pad_x) + nw] = resized
    return canvas, scale, (pad_x, pad_y)


def process_images(
    src_dir: str | Path,
    dst_dir: str | Path,
    size: tuple[int, int] = (640, 640),
    image_extensions: list[str] | None = None,
) -> dict:
    cfg = load_pipeline_config()
    image_extensions = image_extensions or cfg["dataset"]["image_extensions"]
    src_dir, dst_dir = Path(src_dir), Path(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)

    images = filter_by_extensions(src_dir.rglob("*"), image_extensions)
    meta = {}
    for path in images:
        img = cv2.imread(str(path))
        if img is None:
            logger.warning("Failed to read %s", path)
            continue
        out, scale, pad = resize_with_letterbox(img, size)
        dest = dst_dir / f"{path.stem}.jpg"
        cv2.imwrite(str(dest), out)
        meta[path.stem] = {
            "scale": scale,
            "pad_x": pad[0],
            "pad_y": pad[1],
            "orig_w": img.shape[1],
            "orig_h": img.shape[0],
            "out": str(dest),
        }
    logger.info("Resampled %s images to %sx%s", len(meta), size[0], size[1])
    return {"n_images": len(meta), "size": list(size), "items": meta}


def normalize_pixels(image_bgr: np.ndarray, mean: list[float], std: list[float]) -> np.ndarray:
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    mean_a = np.array(mean, dtype=np.float32)
    std_a = np.array(std, dtype=np.float32)
    return (rgb - mean_a) / std_a


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", default="data/raw/current")
    parser.add_argument("--dst", default="data/processed/images_resized")
    parser.add_argument("--size", type=int, nargs=2, default=None)
    parser.add_argument("--meta-out", default="data/processed/resize_meta.json")
    args = parser.parse_args()

    cfg = load_pipeline_config()
    size = tuple(args.size or cfg["dataset"]["image_size"])
    result = process_images(args.src, args.dst, size=size)
    Path(args.meta_out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.meta_out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps({"n_images": result["n_images"], "size": result["size"]}))


if __name__ == "__main__":
    main()
