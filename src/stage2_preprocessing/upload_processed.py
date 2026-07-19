"""2.5 Upload prepared YOLO-style dataset to processed-data bucket."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from src.common.config import load_pipeline_config
from src.common.logging_utils import setup_logging
from src.common.s3_utils import upload_dir

logger = logging.getLogger(__name__)


def upload_processed(
    local_dir: str | Path,
    dataset_version: str,
    cfg: dict | None = None,
) -> dict:
    cfg = cfg or load_pipeline_config()
    local_dir = Path(local_dir)
    prefix = f"{cfg['s3'].get('processed_prefix', 'datasets/')}{dataset_version}/"
    uris = upload_dir(local_dir, cfg["s3"]["processed_bucket"], prefix)
    result = {
        "bucket": cfg["s3"]["processed_bucket"],
        "prefix": prefix,
        "n_files": len(uris),
        "dataset_version": dataset_version,
    }
    logger.info("Uploaded %s files to s3://%s/%s", len(uris), result["bucket"], prefix)
    return result


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser()
    parser.add_argument("--local-dir", default="data/processed/yolo")
    parser.add_argument("--version", required=True)
    args = parser.parse_args()
    result = upload_processed(args.local_dir, args.version)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
