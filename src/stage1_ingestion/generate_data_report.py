"""1.4 Generate HTML data quality report and upload to S3."""

from __future__ import annotations

import argparse
import json
import logging
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from src.common.config import load_pipeline_config
from src.common.logging_utils import setup_logging
from src.common.s3_utils import filter_by_extensions, upload_file

logger = logging.getLogger(__name__)


def _load_coco(local_dir: Path) -> dict | None:
    for name in ("annotations.json", "instances.json", "_annotations.coco.json"):
        path = next(local_dir.rglob(name), None)
        if path:
            with open(path, encoding="utf-8") as f:
                return json.load(f)
    return None


def collect_stats(local_dir: str | Path, image_extensions: list[str]) -> dict:
    local_dir = Path(local_dir)
    images = filter_by_extensions(local_dir.rglob("*"), image_extensions)
    coco = _load_coco(local_dir)

    class_counts: Counter = Counter()
    objects_per_image: list[int] = []
    categories: dict[int, str] = {}

    if coco:
        categories = {c["id"]: c["name"] for c in coco.get("categories", [])}
        anns_by_image: dict[int, int] = Counter()
        for ann in coco.get("annotations", []):
            cat = categories.get(ann["category_id"], str(ann["category_id"]))
            class_counts[cat] += 1
            anns_by_image[ann["image_id"]] += 1
        objects_per_image = list(anns_by_image.values())
    else:
        for jf in local_dir.rglob("*.json"):
            with open(jf, encoding="utf-8") as f:
                data = json.load(f)
            objs = data.get("annotations") or data.get("objects") or data.get("bboxes") or []
            objects_per_image.append(len(objs))
            for obj in objs:
                label = obj.get("category") or obj.get("label") or obj.get("class") or "unknown"
                class_counts[str(label)] += 1

    return {
        "n_images": len(images),
        "n_classes": len(class_counts),
        "n_objects": int(sum(class_counts.values())),
        "class_distribution": dict(class_counts.most_common()),
        "avg_objects_per_image": (
            round(sum(objects_per_image) / len(objects_per_image), 3) if objects_per_image else 0
        ),
        "categories": categories,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }


def render_html(stats: dict, title: str = "Dataset Report") -> str:
    rows = "".join(
        f"<tr><td>{cls}</td><td>{cnt}</td></tr>"
        for cls, cnt in stats.get("class_distribution", {}).items()
    )
    return f"""<!DOCTYPE html>
<html lang="ru">
<head>
  <meta charset="utf-8"/>
  <title>{title}</title>
  <style>
    body {{ font-family: Georgia, serif; margin: 2rem; background: #f7f7f5; color: #1a1a1a; }}
    h1 {{ font-size: 1.8rem; }}
    .cards {{ display: flex; gap: 1rem; flex-wrap: wrap; margin: 1.5rem 0; }}
    .card {{ background: #fff; padding: 1rem 1.25rem; border: 1px solid #ddd; min-width: 140px; }}
    .card b {{ display: block; font-size: 1.4rem; }}
    table {{ border-collapse: collapse; width: 100%; max-width: 480px; background: #fff; }}
    th, td {{ border: 1px solid #ddd; padding: 0.5rem 0.75rem; text-align: left; }}
    th {{ background: #eee; }}
  </style>
</head>
<body>
  <h1>{title}</h1>
  <p>Сгенерировано: {stats.get("generated_at", "")}</p>
  <div class="cards">
    <div class="card"><span>Изображений</span><b>{stats["n_images"]}</b></div>
    <div class="card"><span>Классов</span><b>{stats["n_classes"]}</b></div>
    <div class="card"><span>Объектов</span><b>{stats["n_objects"]}</b></div>
    <div class="card"><span>Сред. объектов / img</span><b>{stats["avg_objects_per_image"]}</b></div>
  </div>
  <h2>Распределение по классам</h2>
  <table>
    <thead><tr><th>Класс</th><th>Количество</th></tr></thead>
    <tbody>{rows or "<tr><td colspan='2'>Нет данных</td></tr>"}</tbody>
  </table>
</body>
</html>
"""


def generate_and_upload(
    local_dir: str | Path,
    batch_id: str,
    out_html: str | Path | None = None,
    cfg: dict | None = None,
) -> dict:
    cfg = cfg or load_pipeline_config()
    stats = collect_stats(local_dir, cfg["dataset"]["image_extensions"])
    html = render_html(stats, title=f"Dataset Report — {batch_id}")
    out_html = Path(out_html or Path(local_dir) / "data_report.html")
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html, encoding="utf-8")

    key = f"{cfg['s3'].get('reports_prefix', 'reports/')}{batch_id}/data_report.html"
    uri = upload_file(out_html, cfg["s3"]["artifacts_bucket"], key)
    stats["report_s3_uri"] = uri
    stats["report_local"] = str(out_html)
    logger.info("Report uploaded to %s", uri)
    return stats


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser()
    parser.add_argument("--local-dir", default="data/raw/current")
    parser.add_argument("--batch-id", required=True)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    stats = generate_and_upload(args.local_dir, args.batch_id, args.output)
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
