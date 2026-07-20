"""4.3 Build comparative plots (bar charts, PR curves, confusion matrices)."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.common.config import load_pipeline_config
from src.common.logging_utils import setup_logging
from src.common.s3_utils import upload_dir

logger = logging.getLogger(__name__)


def plot_metric_bars(df: pd.DataFrame, out_dir: Path) -> Path:
    metrics = [c for c in ["precision", "recall", "f1", "map50"] if c in df.columns]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(df))
    width = 0.8 / max(len(metrics), 1)
    for i, m in enumerate(metrics):
        ax.bar(x + i * width, df[m].astype(float), width=width, label=m)
    ax.set_xticks(x + width * (len(metrics) - 1) / 2)
    ax.set_xticklabels(df["model"].tolist())
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Model comparison")
    ax.legend()
    fig.tight_layout()
    path = out_dir / "comparison_bars.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_pr_curve(pr_json: Path, out_dir: Path, model_name: str) -> Path | None:
    """pr_json: {"precision": [...], "recall": [...]}"""
    if not pr_json.exists():
        return None
    with open(pr_json, encoding="utf-8") as f:
        data = json.load(f)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(data["recall"], data["precision"], label=model_name)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"PR curve — {model_name}")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path = out_dir / f"pr_curve_{model_name}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_confusion(cm_json: Path, out_dir: Path, model_name: str, class_names: list[str] | None = None) -> Path | None:
    if not cm_json.exists():
        return None
    with open(cm_json, encoding="utf-8") as f:
        cm = np.array(json.load(f)["matrix"])
    fig, ax = plt.subplots(figsize=(6, 5))
    labels = class_names or [str(i) for i in range(cm.shape[0])]
    sns.heatmap(cm, annot=True, fmt=".0f", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Ground truth")
    ax.set_title(f"Confusion matrix — {model_name}")
    fig.tight_layout()
    path = out_dir / f"confusion_{model_name}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def generate_plots(
    comparison_csv: str | Path,
    artifacts_dir: str | Path,
    out_dir: str | Path,
    upload: bool = False,
) -> list[str]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(comparison_csv)
    paths = [str(plot_metric_bars(df, out_dir))]

    artifacts_dir = Path(artifacts_dir)
    for model in df["model"].tolist():
        pr = plot_pr_curve(artifacts_dir / f"pr_{model}.json", out_dir, model)
        cm = plot_confusion(artifacts_dir / f"cm_{model}.json", out_dir, model)
        if pr:
            paths.append(str(pr))
        if cm:
            paths.append(str(cm))

    if upload:
        cfg = load_pipeline_config()
        upload_dir(out_dir, cfg["s3"]["artifacts_bucket"], "reports/plots/")
    logger.info("Generated plots: %s", paths)
    return paths


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser()
    parser.add_argument("--comparison", default="outputs/comparison.csv")
    parser.add_argument("--artifacts-dir", default="outputs")
    parser.add_argument("--out-dir", default="outputs/plots")
    parser.add_argument("--upload", action="store_true")
    args = parser.parse_args()
    print(generate_plots(args.comparison, args.artifacts_dir, args.out_dir, args.upload))


if __name__ == "__main__":
    main()
