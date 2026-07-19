"""1.1 Discover new data via S3 success marker."""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone

from src.common.config import load_pipeline_config
from src.common.logging_utils import setup_logging
from src.common.s3_utils import get_s3_client, list_keys, object_exists

logger = logging.getLogger(__name__)


def find_ready_batches(cfg: dict | None = None) -> list[dict]:
    """Return prefixes that contain the success marker and are ready for ingestion."""
    cfg = cfg or load_pipeline_config()
    s3 = cfg["s3"]
    bucket = s3["raw_bucket"]
    prefix = s3.get("raw_prefix", "incoming/")
    marker = s3.get("success_marker", "_SUCCESS")
    client = get_s3_client()

    keys = list_keys(bucket, prefix, client)
    batch_ids: set[str] = set()
    for key in keys:
        rel = key[len(prefix) :] if key.startswith(prefix) else key
        parts = rel.split("/")
        if len(parts) >= 2:
            batch_ids.add(parts[0])

    ready: list[dict] = []
    for batch_id in sorted(batch_ids):
        marker_key = f"{prefix}{batch_id}/{marker}"
        if object_exists(bucket, marker_key, client):
            ready.append(
                {
                    "batch_id": batch_id,
                    "bucket": bucket,
                    "prefix": f"{prefix}{batch_id}/",
                    "marker_key": marker_key,
                    "discovered_at": datetime.now(timezone.utc).isoformat(),
                }
            )
            logger.info("Ready batch discovered: %s", batch_id)
    return ready


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description="Discover new raw data batches in S3")
    parser.add_argument("--output", default=None, help="Optional JSON path for results")
    args = parser.parse_args()

    batches = find_ready_batches()
    payload = {"count": len(batches), "batches": batches}
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
