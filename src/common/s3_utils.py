"""Thin S3 helpers used across pipeline stages."""

from __future__ import annotations

import hashlib
import logging
import os
from pathlib import Path
from typing import Iterable

import boto3
from botocore.client import BaseClient

logger = logging.getLogger(__name__)


def get_s3_client() -> BaseClient:
    kwargs: dict = {}
    endpoint = os.getenv("S3_ENDPOINT_URL") or os.getenv("MLFLOW_S3_ENDPOINT_URL")
    if endpoint:
        kwargs["endpoint_url"] = endpoint
    return boto3.client("s3", **kwargs)


def list_keys(bucket: str, prefix: str = "", client: BaseClient | None = None) -> list[str]:
    client = client or get_s3_client()
    keys: list[str] = []
    paginator = client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []) or []:
            keys.append(obj["Key"])
    return keys


def download_prefix(
    bucket: str,
    prefix: str,
    local_dir: str | Path,
    client: BaseClient | None = None,
) -> list[Path]:
    """Download all objects under prefix into local_dir, preserving relative paths."""
    client = client or get_s3_client()
    local_dir = Path(local_dir)
    local_dir.mkdir(parents=True, exist_ok=True)
    downloaded: list[Path] = []
    for key in list_keys(bucket, prefix, client):
        if key.endswith("/"):
            continue
        rel = key[len(prefix) :] if key.startswith(prefix) else key
        dest = local_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        client.download_file(bucket, key, str(dest))
        downloaded.append(dest)
        logger.info("Downloaded s3://%s/%s -> %s", bucket, key, dest)
    return downloaded


def upload_file(
    local_path: str | Path,
    bucket: str,
    key: str,
    client: BaseClient | None = None,
) -> str:
    client = client or get_s3_client()
    local_path = Path(local_path)
    client.upload_file(str(local_path), bucket, key)
    uri = f"s3://{bucket}/{key}"
    logger.info("Uploaded %s -> %s", local_path, uri)
    return uri


def upload_dir(
    local_dir: str | Path,
    bucket: str,
    prefix: str,
    client: BaseClient | None = None,
) -> list[str]:
    client = client or get_s3_client()
    local_dir = Path(local_dir)
    uris: list[str] = []
    for path in local_dir.rglob("*"):
        if path.is_file():
            rel = path.relative_to(local_dir).as_posix()
            key = f"{prefix.rstrip('/')}/{rel}"
            uris.append(upload_file(path, bucket, key, client))
    return uris


def object_exists(bucket: str, key: str, client: BaseClient | None = None) -> bool:
    client = client or get_s3_client()
    try:
        client.head_object(Bucket=bucket, Key=key)
        return True
    except client.exceptions.ClientError:
        return False


def file_sha256(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def filter_by_extensions(paths: Iterable[Path], extensions: Iterable[str]) -> list[Path]:
    exts = {e.lower() if e.startswith(".") else f".{e.lower()}" for e in extensions}
    return [p for p in paths if p.suffix.lower() in exts]
