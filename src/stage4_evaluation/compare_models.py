"""4.2 Collect evaluation metrics into a comparison DataFrame / CSV."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd

from src.common.logging_utils import setup_logging
from src.common.s3_utils import upload_file
from src.common.config import load_pipeline_config

logger = logging.getLogger(__name__)


def collect_metrics(eval_dir: str | Path) -> pd.DataFrame:
    rows = []
    for path in sorted(Path(eval_dir).glob("eval_*.json")):
        with open(path, encoding="utf-8") as f:
            rows.append(json.load(f))
    if not rows:
        raise FileNotFoundError(f"No eval_*.json found in {eval_dir}")
    df = pd.DataFrame(rows)
    preferred = [c for c in ["model", "precision", "recall", "f1", "map50", "map"] if c in df.columns]
    other = [c for c in df.columns if c not in preferred]
    return df[preferred + other]


def select_best(df: pd.DataFrame, metric: str = "map50") -> dict:
    if metric not in df.columns:
        raise KeyError(f"Metric '{metric}' not in columns: {list(df.columns)}")
    best = df.loc[df[metric].astype(float).idxmax()]
    return best.to_dict()


def main() -> None:
    setup_logging()
    cfg = load_pipeline_config()
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-dir", default="outputs")
    parser.add_argument("--output", default="outputs/comparison.csv")
    parser.add_argument("--best-output", default="outputs/best_model.json")
    parser.add_argument("--upload", action="store_true")
    args = parser.parse_args()

    df = collect_metrics(args.eval_dir)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    best = select_best(df, cfg["evaluation"].get("selection_metric", "map50"))
    with open(args.best_output, "w", encoding="utf-8") as f:
        json.dump(best, f, indent=2)
    logger.info("Best model: %s", best)

    if args.upload:
        key = f"reports/comparison/{Path(args.output).name}"
        upload_file(args.output, cfg["s3"]["artifacts_bucket"], key)
    print(df.to_string(index=False))
    print("BEST:", json.dumps(best, ensure_ascii=False))


if __name__ == "__main__":
    main()
