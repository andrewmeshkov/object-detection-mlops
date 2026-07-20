"""1.3 Dataset versioning via meta-file (DVC-compatible hashes)."""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

from src.common.config import load_pipeline_config
from src.common.logging_utils import setup_logging
from src.common.s3_utils import file_sha256, upload_file

logger = logging.getLogger(__name__)


def build_version_manifest(local_dir: str | Path, batch_id: str = "unknown") -> dict:
    local_dir = Path(local_dir)
    files = []
    for path in sorted(p for p in local_dir.rglob("*") if p.is_file()):
        files.append(
            {
                "path": path.relative_to(local_dir).as_posix(),
                "sha256": file_sha256(path),
                "size": path.stat().st_size,
            }
        )
    # Dataset version = hash of sorted path:hash pairs
    digest_src = "\n".join(f"{f['path']}:{f['sha256']}" for f in files)
    import hashlib

    version = hashlib.sha256(digest_src.encode()).hexdigest()[:16]
    return {
        "batch_id": batch_id,
        "version": version,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "n_files": len(files),
        "total_bytes": sum(f["size"] for f in files),
        "files": files,
    }


def version_and_upload(
    local_dir: str | Path,
    batch_id: str,
    out_path: str | Path | None = None,
    cfg: dict | None = None,
) -> dict:
    cfg = cfg or load_pipeline_config()
    manifest = build_version_manifest(local_dir, batch_id)
    out_path = Path(out_path or Path(local_dir) / "dataset_version.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    key = f"versions/{batch_id}/{manifest['version']}/dataset_version.json"
    uri = upload_file(out_path, cfg["s3"]["artifacts_bucket"], key)
    manifest["s3_uri"] = uri
    logger.info("Dataset version %s saved to %s", manifest["version"], uri)
    return manifest


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser()
    parser.add_argument("--local-dir", default="data/raw/current")
    parser.add_argument("--batch-id", required=True)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    manifest = version_and_upload(args.local_dir, args.batch_id, args.output)
    print(json.dumps({k: v for k, v in manifest.items() if k != "files"}, indent=2))


if __name__ == "__main__":
    main()
