"""5.5 / 6.1 Quality monitor DAG: poll serving metrics and trigger retrain."""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timedelta
from urllib.request import urlopen

from airflow import DAG
from airflow.operators.python import PythonOperator

PROJECT_ROOT = os.environ.get("AIRFLOW_PROJ_DIR", "/opt/airflow")
for p in (PROJECT_ROOT, f"{PROJECT_ROOT}/src"):
    if p not in sys.path:
        sys.path.insert(0, p)

DEFAULT_ARGS = {
    "owner": "mlops",
    "retries": 0,
}


def poll_and_maybe_retrain(**_context):
    from src.stage6_retraining.trigger_retrain import check_and_trigger

    metrics_url = os.getenv("OD_METRICS_URL", "http://od-api:8080/metrics")
    mean_conf = 1.0
    try:
        text = urlopen(metrics_url, timeout=10).read().decode()
        for line in text.splitlines():
            if line.startswith("od_recent_mean_confidence"):
                mean_conf = float(line.split()[-1])
                break
    except Exception as exc:  # noqa: BLE001
        return {"error": str(exc), "retrain": False}

    return check_and_trigger(mean_conf)


with DAG(
    dag_id="od_quality_alert",
    default_args=DEFAULT_ARGS,
    description="Monitor serving confidence and trigger retrain + Slack alert",
    schedule_interval="*/30 * * * *",
    start_date=datetime(2026, 1, 1),
    catchup=False,
    tags=["object-detection", "monitoring"],
) as dag:
    PythonOperator(task_id="check_quality", python_callable=poll_and_maybe_retrain)
