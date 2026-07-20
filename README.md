# Object Detection MLOps Pipeline

Конвейер детекции объектов по этапам 1–6 (дедлайн плана: **03.07.2026**).

Стек: **Airflow · S3 · DVC/meta · OpenCV · imgaug · YOLOv8 · Faster R-CNN · RT-DETR · MLflow · FastAPI · Docker · Kubernetes · Prometheus/Grafana · Slack**.

## Структура репозитория

```
configs/                  # pipeline.yaml + гиперпараметры моделей
dags/                     # Airflow DAG: полный пайплайн + мониторинг качества
src/
  common/                 # конфиг, S3, логирование
  stage1_ingestion/       # 1.1–1.4 обнаружение, загрузка, версия, HTML-отчёт
  stage2_preprocessing/   # 2.1–2.5 COCO→YOLO, resize, аугментации, split, upload
  stage3_training/        # 3.1–3.6 обучение 3 моделей + MLflow Registry
  stage4_evaluation/      # 4.1–4.5 оценка, сравнение, графики, Production
  stage5_serving/         # 5.1–5.4 FastAPI /predict + Prometheus/Grafana
  stage6_retraining/      # 5.5 / 6.x Slack + триггер переобучения
docker/                   # Dockerfile для Airflow / training / serving
k8s/                      # Deployment, Service, HPA, Ingress
tests/                    # pytest
scripts/run_local_pipeline.sh
```

## Поток данных

```mermaid
flowchart LR
  S3raw[_SUCCESS in raw-data] --> A1[Stage 1 Ingest]
  A1 --> A2[Stage 2 Preprocess]
  A2 --> T1[YOLOv8]
  A2 --> T2[Faster R-CNN]
  A2 --> T3[RT-DETR]
  T1 --> Eval[Stage 4 Evaluate]
  T2 --> Eval
  T3 --> Eval
  Eval --> Reg[MLflow Registry]
  Reg --> API[FastAPI /predict]
  API --> Mon[Prometheus / Grafana]
  Mon -->|quality drop| Retrain[Trigger DAG]
  Retrain --> A1
```

## Быстрый старт (локально)

```bash
cp .env.example .env
python -m venv .venv && source .venv/bin/activate
pip install -e .
pip install pytest opencv-python-headless numpy pandas scikit-learn \
  fastapi uvicorn python-multipart prometheus-client pyyaml python-dotenv pillow

# Юнит-тесты (без GPU / S3)
pytest -q

# Локальная предобработка (папка с картинками + annotations.json)
bash scripts/run_local_pipeline.sh data/raw/current
```

## Docker Compose (Airflow + MinIO + MLflow + API)

```bash
docker compose up -d --build
# Airflow UI:  http://localhost:8088  (airflow / airflow)
# MLflow:      http://localhost:5000
# MinIO:       http://localhost:9001  (minio / minio123)
# API:         http://localhost:8080/health
# Prometheus:  http://localhost:9090
# Grafana:     http://localhost:3000
```

Положите батч в MinIO: `s3://raw-data/incoming/<batch_id>/` + файл `_SUCCESS`, затем запустите DAG `od_full_pipeline`.

## Этапы и модули

| Этап | Задачи | Код |
|------|--------|-----|
| 1 | Sensor `_SUCCESS`, download+integrity, version meta, HTML report → S3 | `src/stage1_ingestion/` |
| 2 | COCO→YOLO, 640×640, imgaug, split 70/20/10, upload `processed-data` | `src/stage2_preprocessing/` |
| 3 | Параллельно YOLOv8 / Faster R-CNN / RT-DETR, MLflow metrics, Registry если mAP>0.8 | `src/stage3_training/` |
| 4 | Test metrics, comparison CSV, PR/CM plots, promote Production | `src/stage4_evaluation/` |
| 5 | FastAPI `/predict`, Docker image, K8s+HPA, Prometheus/Grafana | `src/stage5_serving/`, `k8s/` |
| 6 | Weekly/event retrain, auto-promote + rolling update | `dags/`, `src/stage6_retraining/` |

### Обучение одной модели

```bash
export MLFLOW_TRACKING_URI=http://localhost:5000
python -m src.stage3_training.train_yolov8 --data data/processed/yolo/data.yaml --epochs 50
python -m src.stage3_training.train_faster_rcnn --data-root data/processed/yolo
python -m src.stage3_training.train_rtdetr --data data/processed/yolo/data.yaml
```

### Serving

```bash
export MODEL_NAME=object-detection-yolov8 MODEL_STAGE=Production
uvicorn src.stage5_serving.app:app --host 0.0.0.0 --port 8080
curl -F "file=@image.jpg" http://localhost:8080/predict
```

### Kubernetes

```bash
kubectl apply -f k8s/secret.example.yaml   # заполните секреты
kubectl apply -f k8s/deployment.yaml -f k8s/service.yaml -f k8s/hpa.yaml -f k8s/ingress.yaml
# после promote новой Production-модели DAG делает rolling restart Deployment
```

## Конфигурация

Основной файл: [`configs/pipeline.yaml`](configs/pipeline.yaml) — бакеты, split, порог `map_register_threshold: 0.8`, расписание переобучения, алерты.

Секреты и оверрайды — через `.env` (см. `.env.example`).

## Airflow DAG

- `od_full_pipeline` — этапы 1→4, ветка promote → K8s rolling update; schedule `0 3 * * 1` + S3KeySensor на `_SUCCESS`.
- `od_quality_alert` — каждые 30 мин читает `od_recent_mean_confidence`; при падении ниже порога → Slack + trigger retrain.

## Примечания

- Для Faster R-CNN в примере используется proxy-метрика на валидации; для продакшена подключите полный COCO evaluator.
- GPU: задачи обучения лучше гонять через `DockerOperator` / KubernetesPodOperator с GPU-пулом (заготовки в `docker/Dockerfile.training`).
- DVC: конфиг remote в `.dvc/config`; версия датасета также пишется в `dataset_version.json` (этап 1.3).
