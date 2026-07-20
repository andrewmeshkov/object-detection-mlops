"""6.1–6.3 Retrain trigger helpers: Slack alert + Airflow DAG trigger + optional promote."""

from __future__ import annotations

import argparse
import json
import logging
import os
from typing import Any
from urllib import request

from src.common.config import load_pipeline_config
from src.common.logging_utils import setup_logging

logger = logging.getLogger(__name__)


def send_slack_alert(message: str, webhook: str | None = None) -> bool:
    webhook = webhook or os.getenv("SLACK_WEBHOOK_URL")
    if not webhook:
        logger.warning("SLACK_WEBHOOK_URL not set — skip Slack notify")
        return False
    payload = json.dumps({"text": message}).encode("utf-8")
    req = request.Request(
        webhook,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with request.urlopen(req, timeout=15) as resp:
        logger.info("Slack response: %s", resp.status)
        return 200 <= resp.status < 300


def should_retrain(mean_confidence: float, threshold: float | None = None) -> bool:
    cfg = load_pipeline_config()
    threshold = threshold if threshold is not None else float(
        os.getenv("ACCURACY_ALERT_THRESHOLD", cfg["monitoring"]["accuracy_alert_threshold"])
    )
    return mean_confidence < threshold


def trigger_airflow_dag(
    dag_id: str = "od_full_pipeline",
    airflow_url: str | None = None,
    conf: dict[str, Any] | None = None,
) -> dict:
    """Trigger DAG via Airflow stable REST API (>=2.x)."""
    base = (airflow_url or os.getenv("AIRFLOW_API_URL", "http://airflow-webserver:8080")).rstrip("/")
    user = os.getenv("AIRFLOW_API_USER", "airflow")
    password = os.getenv("AIRFLOW_API_PASSWORD", "airflow")
    url = f"{base}/api/v1/dags/{dag_id}/dagRuns"
    body = json.dumps({"conf": conf or {"reason": "quality_alert"}}).encode("utf-8")

    import base64

    token = base64.b64encode(f"{user}:{password}".encode()).decode()
    req = request.Request(
        url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Basic {token}",
        },
        method="POST",
    )
    with request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode())
        logger.info("Triggered DAG %s: %s", dag_id, data.get("dag_run_id"))
        return data


def check_and_trigger(mean_confidence: float) -> dict:
    cfg = load_pipeline_config()
    thr = float(cfg["monitoring"]["accuracy_alert_threshold"])
    result = {"mean_confidence": mean_confidence, "threshold": thr, "retrain": False}
    if should_retrain(mean_confidence, thr):
        msg = (
            f":warning: Object detection quality drop: mean confidence "
            f"{mean_confidence:.3f} < {thr:.3f}. Triggering retrain DAG."
        )
        send_slack_alert(msg)
        try:
            dag_run = trigger_airflow_dag(conf={"mean_confidence": mean_confidence})
            result["dag_run"] = dag_run.get("dag_run_id")
        except Exception as exc:  # noqa: BLE001
            logger.exception("Failed to trigger DAG")
            result["error"] = str(exc)
        result["retrain"] = True
    return result


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser()
    parser.add_argument("--mean-confidence", type=float, required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.force:
        send_slack_alert(f"Manual retrain requested (confidence={args.mean_confidence})")
        print(json.dumps(trigger_airflow_dag(), indent=2))
    else:
        print(json.dumps(check_and_trigger(args.mean_confidence), indent=2))


if __name__ == "__main__":
    main()
