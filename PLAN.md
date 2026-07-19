# План реализации (задачи до 03.07.2026)

Маппинг пунктов ТЗ → код в репозитории.

## Этап 1. Загрузка и версионирование данных

| № | Задача | Реализация |
|---|--------|------------|
| 1.1 | Обнаружение новых данных (S3KeySensor / `_SUCCESS`) | `dags/od_full_pipeline.py` (`wait_for_success_marker`), `src/stage1_ingestion/detect_new_data.py` |
| 1.2 | Загрузка и проверка целостности | `src/stage1_ingestion/download_and_validate.py` |
| 1.3 | Версионирование датасета | `src/stage1_ingestion/version_dataset.py`, `.dvc/config` |
| 1.4 | HTML-отчёт о данных → S3 | `src/stage1_ingestion/generate_data_report.py` |

## Этап 2. Предобработка

| № | Задача | Реализация |
|---|--------|------------|
| 2.1 | COCO → YOLO | `src/stage2_preprocessing/convert_annotations.py` |
| 2.2 | Resize 640×640 + normalize helpers | `src/stage2_preprocessing/resample_normalize.py` |
| 2.3 | Аугментации (imgaug) | `src/stage2_preprocessing/augment.py` |
| 2.4 | Split 70/20/10 со стратификацией | `src/stage2_preprocessing/split_dataset.py` |
| 2.5 | Upload в `processed-data` (images/labels) | `src/stage2_preprocessing/upload_processed.py` |

## Этап 3. Обучение (параллельно)

| № | Задача | Реализация |
|---|--------|------------|
| 3.1 | YOLOv8 | `src/stage3_training/train_yolov8.py`, `configs/yolo.yaml` |
| 3.2 | Faster R-CNN | `src/stage3_training/train_faster_rcnn.py`, `configs/faster_rcnn.yaml` |
| 3.3 | RT-DETR | `src/stage3_training/train_rtdetr.py`, `configs/rtdetr.yaml` |
| 3.4 | MLflow params/metrics | `src/stage3_training/mlflow_utils.py` |
| 3.5 | Сохранение модели (S3 via MLflow) | `log_pytorch_model` / `log_ultralytics_weights` |
| 3.6 | Registry Staging при mAP>0.8 | `maybe_register_model()` |

## Этап 4. Оценка и сравнение

| № | Задача | Реализация |
|---|--------|------------|
| 4.1 | Оценка на test | `src/stage4_evaluation/evaluate.py` |
| 4.2 | Сводная таблица | `src/stage4_evaluation/compare_models.py` |
| 4.3 | Графики PR / CM → S3 | `src/stage4_evaluation/plot_metrics.py` |
| 4.4 | Выбор лучшей модели | `select_best()` по `map50` |
| 4.5 | Production в Registry | `src/stage4_evaluation/promote_model.py` |

## Этап 5. Развёртывание и мониторинг

| № | Задача | Реализация |
|---|--------|------------|
| 5.1 | FastAPI `/predict` | `src/stage5_serving/app.py`, `predictor.py` |
| 5.2 | Docker image | `docker/Dockerfile.serving` |
| 5.3 | Kubernetes + HPA | `k8s/*.yaml` |
| 5.4 | Prometheus / Grafana | `src/stage5_serving/monitoring/` |
| 5.5 | Алерты Slack + retrain | `src/stage6_retraining/trigger_retrain.py`, `dags/od_quality_alert.py` |

## Этап 6. CI/CD переобучения

| № | Задача | Реализация |
|---|--------|------------|
| 6.1 | Триггер (schedule / event) | `od_full_pipeline` schedule + S3KeySensor |
| 6.2 | Полный прогон 1–4 | зависимости задач в DAG |
| 6.3 | Auto-promote + rolling update | `promote_production` → `k8s_rolling_update` |
