"""
Full object-detection MLOps DAG (stages 1–4, then optional promote / deploy).

Trigger: S3 _SUCCESS marker (event) OR weekly schedule (retraining).
Training tasks 3.1–3.3 run in parallel after preprocessing.
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

from airflow import DAG
from airflow.operators.bash import BashOperator
from airflow.operators.python import BranchPythonOperator, PythonOperator
from airflow.providers.amazon.aws.sensors.s3 import S3KeySensor
from airflow.utils.trigger_rule import TriggerRule

# Allow importing project sources inside Airflow workers
PROJECT_ROOT = os.environ.get("AIRFLOW_PROJ_DIR", "/opt/airflow")
for p in (PROJECT_ROOT, f"{PROJECT_ROOT}/src", "/opt/airflow/src"):
    if p not in sys.path:
        sys.path.insert(0, p)

DEFAULT_ARGS = {
    "owner": "mlops",
    "depends_on_past": False,
    "email_on_failure": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
}

RAW_BUCKET = os.getenv("S3_RAW_BUCKET", "raw-data")
RAW_PREFIX = os.getenv("S3_RAW_PREFIX", "incoming/")
SUCCESS_MARKER = os.getenv("S3_SUCCESS_MARKER", "_SUCCESS")
# Sensor watches a wildcard-ish key; for production use EventBridge/SQS.
MARKER_KEY = os.getenv("S3_MARKER_KEY", f"{RAW_PREFIX}*/{SUCCESS_MARKER}")


def _batch_id_from_conf(**context) -> str:
    conf = context.get("dag_run").conf or {}
    return conf.get("batch_id") or context["ds_nodash"]


def task_detect(**context):
    from src.stage1_ingestion.detect_new_data import find_ready_batches

    batches = find_ready_batches()
    conf = context["dag_run"].conf or {}
    batch_id = conf.get("batch_id")
    if batch_id:
        prefix = f"{RAW_PREFIX}{batch_id}/"
    elif batches:
        batch_id = batches[0]["batch_id"]
        prefix = batches[0]["prefix"]
    else:
        batch_id = context["ds_nodash"]
        prefix = f"{RAW_PREFIX}{batch_id}/"
    context["ti"].xcom_push(key="batch_id", value=batch_id)
    context["ti"].xcom_push(key="batch_prefix", value=prefix)
    return {"batch_id": batch_id, "prefix": prefix}


def task_download(**context):
    from src.stage1_ingestion.download_and_validate import download_and_validate

    ti = context["ti"]
    prefix = ti.xcom_pull(task_ids="detect_new_data", key="batch_prefix")
    local = f"data/raw/{ti.xcom_pull(task_ids='detect_new_data', key='batch_id')}"
    report = download_and_validate(prefix, local)
    ti.xcom_push(key="raw_dir", value=local)
    return report


def task_version(**context):
    from src.stage1_ingestion.version_dataset import version_and_upload

    ti = context["ti"]
    batch_id = ti.xcom_pull(task_ids="detect_new_data", key="batch_id")
    raw_dir = ti.xcom_pull(task_ids="download_validate", key="raw_dir")
    manifest = version_and_upload(raw_dir, batch_id)
    ti.xcom_push(key="dataset_version", value=manifest["version"])
    return {"version": manifest["version"], "s3_uri": manifest.get("s3_uri")}


def task_report(**context):
    from src.stage1_ingestion.generate_data_report import generate_and_upload

    ti = context["ti"]
    batch_id = ti.xcom_pull(task_ids="detect_new_data", key="batch_id")
    raw_dir = ti.xcom_pull(task_ids="download_validate", key="raw_dir")
    return generate_and_upload(raw_dir, batch_id)


def task_convert(**context):
    from src.stage2_preprocessing.convert_annotations import (
        convert_coco_to_yolo,
        convert_per_image_json,
    )

    ti = context["ti"]
    raw_dir = Path(ti.xcom_pull(task_ids="download_validate", key="raw_dir"))
    labels_dir = Path("data/processed/labels_all")
    coco = next(raw_dir.rglob("annotations.json"), None) or next(
        raw_dir.rglob("*coco*.json"), None
    )
    if coco:
        meta = convert_coco_to_yolo(coco, raw_dir, labels_dir)
    else:
        meta = convert_per_image_json(raw_dir, labels_dir)
    Path("data/processed/classes.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def task_resample(**context):
    from src.stage2_preprocessing.resample_normalize import process_images

    ti = context["ti"]
    raw_dir = ti.xcom_pull(task_ids="download_validate", key="raw_dir")
    return process_images(raw_dir, "data/processed/images_resized")


def task_augment(**_context):
    from src.stage2_preprocessing.augment import augment_dataset

    return augment_dataset(
        "data/processed/images_resized",
        "data/processed/labels_all",
        "data/processed/images_aug",
        "data/processed/labels_aug",
    )


def task_split(**_context):
    from src.stage2_preprocessing.split_dataset import split_and_materialize

    return split_and_materialize(
        "data/processed/images_aug",
        "data/processed/labels_aug",
        "data/processed/yolo",
    )


def task_upload_processed(**context):
    from src.stage2_preprocessing.upload_processed import upload_processed

    ti = context["ti"]
    version = ti.xcom_pull(task_ids="version_dataset", key="dataset_version")
    return upload_processed("data/processed/yolo", version)


def task_train_yolo(**_context):
    from src.stage3_training.train_yolov8 import train

    return train("data/processed/yolo/data.yaml")


def task_train_frcnn(**_context):
    from src.stage3_training.train_faster_rcnn import train

    return train("data/processed/yolo")


def task_train_rtdetr(**_context):
    from src.stage3_training.train_rtdetr import train

    return train("data/processed/yolo/data.yaml")


def task_eval_models(**context):
    """Evaluate ultralytics runs if weights exist; write comparison inputs."""
    from src.stage4_evaluation.evaluate import evaluate_ultralytics

    out_dir = Path("outputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    candidates = {
        "yolov8": Path("runs/yolov8/train/weights/best.pt"),
        "rtdetr": Path("runs/rtdetr/train/weights/best.pt"),
    }
    for name, weights in candidates.items():
        if not weights.exists():
            continue
        metrics = evaluate_ultralytics(
            str(weights),
            "data/processed/yolo/data.yaml",
            conf=0.25,
            iou=0.5,
        )
        metrics["model"] = name
        (out_dir / f"eval_{name}.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        results.append(metrics)

    # Faster R-CNN: use training xcom proxy metrics if present
    frcnn = context["ti"].xcom_pull(task_ids="train_faster_rcnn")
    if frcnn:
        metrics = {
            "model": "faster_rcnn",
            "precision": float(frcnn.get("map50", 0)),
            "recall": float(frcnn.get("map50", 0)),
            "f1": float(frcnn.get("map50", 0)),
            "map50": float(frcnn.get("map50", 0)),
            "registry": frcnn.get("registry"),
        }
        (out_dir / "eval_faster_rcnn.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        results.append(metrics)
    return results


def task_compare(**_context):
    from src.stage4_evaluation.compare_models import collect_metrics, select_best
    from src.stage4_evaluation.plot_metrics import generate_plots
    from src.common.config import load_pipeline_config

    cfg = load_pipeline_config()
    df = collect_metrics("outputs")
    df.to_csv("outputs/comparison.csv", index=False)
    best = select_best(df, cfg["evaluation"].get("selection_metric", "map50"))
    Path("outputs/best_model.json").write_text(json.dumps(best, indent=2), encoding="utf-8")
    generate_plots("outputs/comparison.csv", "outputs", "outputs/plots", upload=True)
    return best


def decide_promote(**context):
    best = context["ti"].xcom_pull(task_ids="compare_and_plot") or {}
    map50 = float(best.get("map50", 0))
    threshold = float(os.getenv("MAP_REGISTER_THRESHOLD", "0.8"))
    if map50 >= threshold and os.getenv("AUTO_PROMOTE", "true").lower() == "true":
        return "promote_production"
    return "skip_promote"


def task_promote(**_context):
    from src.stage4_evaluation.promote_model import promote_from_best_json

    return promote_from_best_json("outputs/best_model.json")


def task_skip(**_context):
    return {"promoted": False}


def task_rolling_update(**_context):
    """6.3 Rolling restart of K8s deployment after Production update."""
    from kubernetes import client, config

    try:
        config.load_incluster_config()
    except config.ConfigException:
        config.load_kube_config()
    apps = client.AppsV1Api()
    ns = os.getenv("K8S_NAMESPACE", "default")
    name = os.getenv("K8S_DEPLOYMENT", "od-api")
    body = {
        "spec": {
            "template": {
                "metadata": {
                    "annotations": {
                        "kubectl.kubernetes.io/restartedAt": datetime.utcnow().isoformat()
                    }
                }
            }
        }
    }
    apps.patch_namespaced_deployment(name=name, namespace=ns, body=body)
    return {"deployment": name, "namespace": ns, "restarted": True}


with DAG(
    dag_id="od_full_pipeline",
    default_args=DEFAULT_ARGS,
    description="Stages 1–4 object detection pipeline + optional Production promote",
    schedule_interval=os.getenv("RETRAIN_SCHEDULE", "0 3 * * 1"),
    start_date=datetime(2026, 1, 1),
    catchup=False,
    max_active_runs=1,
    tags=["object-detection", "mlops", "retrain"],
) as dag:
    wait_for_marker = S3KeySensor(
        task_id="wait_for_success_marker",
        bucket_name=RAW_BUCKET,
        bucket_key=MARKER_KEY,
        wildcard_match=True,
        aws_conn_id=os.getenv("AWS_CONN_ID", "aws_default"),
        poke_interval=60,
        timeout=60 * 60 * 6,
        mode="reschedule",
        soft_fail=True,  # weekly schedule can proceed without new marker
    )

    detect = PythonOperator(task_id="detect_new_data", python_callable=task_detect)
    download = PythonOperator(task_id="download_validate", python_callable=task_download)
    version = PythonOperator(task_id="version_dataset", python_callable=task_version)
    report = PythonOperator(task_id="generate_data_report", python_callable=task_report)

    convert = PythonOperator(task_id="convert_annotations", python_callable=task_convert)
    resample = PythonOperator(task_id="resample_normalize", python_callable=task_resample)
    augment = PythonOperator(task_id="apply_augmentations", python_callable=task_augment)
    split = PythonOperator(task_id="split_dataset", python_callable=task_split)
    upload = PythonOperator(task_id="upload_processed", python_callable=task_upload_processed)

    # Parallel training (3.1–3.3)
    train_yolo = PythonOperator(task_id="train_yolov8", python_callable=task_train_yolo)
    train_frcnn = PythonOperator(task_id="train_faster_rcnn", python_callable=task_train_frcnn)
    train_rtdetr = PythonOperator(task_id="train_rtdetr", python_callable=task_train_rtdetr)

    # Optional: DockerOperator variants if GPU workers are separate
    # from airflow.providers.docker.operators.docker import DockerOperator

    evaluate = PythonOperator(
        task_id="evaluate_models",
        python_callable=task_eval_models,
        trigger_rule=TriggerRule.ALL_DONE,
    )
    compare = PythonOperator(task_id="compare_and_plot", python_callable=task_compare)
    branch = BranchPythonOperator(task_id="decide_promote", python_callable=decide_promote)
    promote = PythonOperator(task_id="promote_production", python_callable=task_promote)
    skip = PythonOperator(task_id="skip_promote", python_callable=task_skip)
    rolling = PythonOperator(
        task_id="k8s_rolling_update",
        python_callable=task_rolling_update,
        trigger_rule=TriggerRule.NONE_FAILED_MIN_ONE_SUCCESS,
    )

    notify = BashOperator(
        task_id="notify_slack_optional",
        bash_command=(
            'python -c "from src.stage6_retraining.trigger_retrain import send_slack_alert; '
            'send_slack_alert(\\":white_check_mark: od_full_pipeline finished {{ ds }}\\")"'
        ),
        trigger_rule=TriggerRule.ALL_DONE,
    )

    wait_for_marker >> detect >> download >> [version, report]
    download >> convert >> resample >> augment >> split >> upload
    upload >> [train_yolo, train_frcnn, train_rtdetr] >> evaluate >> compare >> branch
    branch >> [promote, skip]
    promote >> rolling
    skip >> notify
    rolling >> notify
