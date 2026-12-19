# OlistGuard: Feature Store и обучение модели

Проект показывает полный цикл работы с признаками и моделью для синтетической метки фрода на заказах Olist. DVC воспроизводит подготовку данных, Feast читает признаки заказа и покупателя из Parquet и публикует их в Redis, Optuna подбирает параметры CatBoost, а MLflow сохраняет прогоны и версию модели с alias `Champion`.

## Архитектура

```text
Olist CSV -> DVC -> Parquet -> Feast FileSource -> Redis
                       |
                       +-> Optuna + CatBoost -> MLflow -> Champion
                                                    |
Redis -> Feast get_online_features -> PyFunc <-------+
```

Метка `is_fraud` формируется учебным скриптом по комбинации факторов риска и случайной компоненте с фиксированным seed. В FeatureView входят признаки текущего заказа и история покупателя; исторические агрегаты рассчитываются только по более ранним заказам. Обучающая выборка заканчивается до `2018-01-01`, проверочная начинается с этой даты.

## Требования

- Docker и Docker Compose v2.
- Python 3.11 и [uv](https://docs.astral.sh/uv/getting-started/installation/).

## Запуск

Из корня проекта установите зависимости и поднимите инфраструктуру:

```sh
uv sync
cp .env.example .env
docker compose up -d --build --wait
```

Скачайте ZIP-архив [Olist с Kaggle](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce). Исходные CSV сохраняются в `common/data/raw/` и не входят в репозиторий. Затем выполните DVC-пайплайн:

```sh
uv run python scripts/download_data.py --archive /path/to/olist.zip
uv run dvc repro dvc_pipeline/dvc.yaml
```

При доступном Kaggle API архив можно загрузить напрямую командой `uv run python scripts/download_data.py`.

DVC создает `data/train_fraud.parquet`, `data/test_fraud.parquet` и `data/customer_features.parquet`. Для повторного запуска после изменения исходных данных или параметров используйте `uv run dvc repro dvc_pipeline/dvc.yaml`.

Примените описание признаков и загрузите исторические значения в Redis:

```sh
cd feature_store
uv run feast apply
uv run feast materialize 2016-01-01T00:00:00 2020-01-01T00:00:00
cd ..
```

Проведите три пробных запуска Optuna и скопируйте напечатанный `run_id`. Обучение получает признаки через исторический запрос Feast:

```sh
N_TRIALS=3 uv run python -m training.train_optuna
uv run python -m training.promote_model <run_id>
```

В MLflow откройте эксперимент `olistguard_fraud_hpo`: каждому trial соответствует вложенный run с параметрами `depth`, `learning_rate`, `l2_leaf_reg` и метрикой `val_pr_auc`. В Model Registry откройте `OlistGuard_FraudClassifier` и проверьте alias `Champion`.

Для online-проверки возьмите `customer_id` из `data/test_fraud.parquet` и выполните:

```sh
uv run python -m training.serve_online <customer_id>
```

Клиент получает признаки из Redis через `feast.get_online_features` и передает их в зарегистрированную PyFunc-модель.

## Адреса сервисов

| Сервис | Адрес |
|---|---|
| MLflow | `http://localhost:5000` |
| Redis | `localhost:6379` |
| PostgreSQL | `localhost:5432` |

Артефакты MLflow и данные сервисов сохраняются в Docker volumes. Для остановки выполните `docker compose down`.

## Проверка

```sh
uv run pytest tests/ -v
uv run dvc status
cd feature_store && uv run feast registry-dump && cd ..
```

Тесты проверяют подготовку признаков, вложенные прогоны Optuna, `predict_proba` в PyFunc и alias Champion. В локальном прогоне на Olist получено 44 890 строк train, 53 775 строк test и PR-AUC 0.4311 на трех trial. Пароли в Compose предназначены для локального стенда.
