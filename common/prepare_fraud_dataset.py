"""Prepare Olist orders, historical customer features, and a synthetic fraud label."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def find_olist_data_path() -> Path:
    """Return the project directory containing the downloaded Olist CSV files."""
    path = Path(__file__).resolve().parent / "data" / "raw"
    if not (path / "olist_orders_dataset.csv").exists():
        raise FileNotFoundError("Сначала запустите scripts/download_data.py.")
    return path


def prepare_fraud_dataset(data_dir: Path, output_dir: Path, random_seed: int = 42, test_cutoff_date: str = "2018-01-01") -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Загружает таблицы, рассчитывает признаки и создает выборки train/test.
    """
    np.random.seed(random_seed)
    print(f"[*] Чтение сырых таблиц Olist из: {data_dir}")

    orders = pd.read_csv(data_dir / "olist_orders_dataset.csv")
    customers = pd.read_csv(data_dir / "olist_customers_dataset.csv")
    items = pd.read_csv(data_dir / "olist_order_items_dataset.csv")
    payments = pd.read_csv(data_dir / "olist_order_payments_dataset.csv")
    products = pd.read_csv(data_dir / "olist_products_dataset.csv")
    sellers = pd.read_csv(data_dir / "olist_sellers_dataset.csv")


    print("[*] Агрегация платежной информации...")
    pay_agg = payments.groupby("order_id").agg(
        total_payment_value=("payment_value", "sum"),
        max_installments=("payment_installments", "max"),
        payment_sequential_count=("payment_sequential", "max"),
        has_credit_card=("payment_type", lambda s: int((s == "credit_card").any())),
        has_voucher=("payment_type", lambda s: int((s == "voucher").any())),
        has_boleto=("payment_type", lambda s: int((s == "boleto").any())),
    ).reset_index()


    print("[*] Агрегация позиций и товаров...")
    items_prod = items.merge(products, on="product_id", how="left").merge(sellers, on="seller_id", how="left")
    items_agg = items_prod.groupby("order_id").agg(
        total_items_count=("order_item_id", "count"),
        total_products_price=("price", "sum"),
        total_freight_value=("freight_value", "sum"),
        max_product_weight_g=("product_weight_g", "max"),
        seller_state_first=("seller_state", "first"),
    ).reset_index()


    print("[*] Джойн с заказами и покупателями...")
    df = orders.merge(customers, on="customer_id", how="inner")
    df = df.merge(pay_agg, on="order_id", how="inner")
    df = df.merge(items_agg, on="order_id", how="inner")


    df["max_product_weight_g"] = df["max_product_weight_g"].fillna(df["max_product_weight_g"].median())
    df["seller_state_first"] = df["seller_state_first"].fillna("UNKNOWN")
    df["customer_state"] = df["customer_state"].fillna("UNKNOWN")


    df["order_purchase_timestamp"] = pd.to_datetime(df["order_purchase_timestamp"])
    df["order_hour"] = df["order_purchase_timestamp"].dt.hour
    df["order_dayofweek"] = df["order_purchase_timestamp"].dt.dayofweek


    df["freight_ratio"] = df["total_freight_value"] / (df["total_products_price"] + 0.01)
    df["is_interstate_order"] = (df["customer_state"] != df["seller_state_first"]).astype(int)


    print("[*] Формирование целевой метки `is_fraud` (антифрод скоринг)...")



    risk_installments = (df["max_installments"] >= 10) & (df["total_payment_value"] < 300)


    high_val_thresh = df["total_payment_value"].quantile(0.99)
    risk_extreme_value = (df["total_payment_value"] > high_val_thresh) & (df["max_installments"] >= 8)


    risk_voucher_combo = (df["has_voucher"] == 1) & (df["has_credit_card"] == 1) & (df["is_interstate_order"] == 1)


    risk_night_freight = (df["freight_ratio"] > 1.2) & (df["order_hour"].between(0, 5))


    risk_split_payments = df["payment_sequential_count"] >= 3


    fraud_prob = (
        0.005 +
        0.45 * risk_installments.astype(float) +
        0.50 * risk_extreme_value.astype(float) +
        0.35 * risk_voucher_combo.astype(float) +
        0.40 * risk_night_freight.astype(float) +
        0.30 * risk_split_payments.astype(float)
    ).clip(0.002, 0.95)


    random_noise = np.random.uniform(0.0, 1.0, size=len(df))
    df["is_fraud"] = (random_noise < fraud_prob).astype(int)


    feature_cols = [
        "order_id",
        "customer_id",
        "customer_unique_id",
        "order_purchase_timestamp",
        "customer_state",
        "seller_state_first",
        "is_interstate_order",
        "total_items_count",
        "total_products_price",
        "total_freight_value",
        "freight_ratio",
        "total_payment_value",
        "max_installments",
        "payment_sequential_count",
        "has_credit_card",
        "has_voucher",
        "has_boleto",
        "max_product_weight_g",
        "order_hour",
        "order_dayofweek",
        "is_fraud",
    ]
    clean_df = df[feature_cols].copy()

    history = clean_df.sort_values("order_purchase_timestamp").copy()
    history["prior_orders_last_7d"] = 0
    history["avg_payment_value"] = 0.0
    history["max_installments_hist"] = 0
    history["credit_card_ratio"] = 0.0
    for _, group in history.groupby("customer_unique_id", sort=False):
        prior_times = []
        payment_sum = 0.0
        installment_max = 0
        credit_count = 0
        for position, row in enumerate(group.itertuples()):
            timestamp = row.order_purchase_timestamp
            while prior_times and prior_times[0] < timestamp - pd.Timedelta(days=7):
                prior_times.pop(0)
            history.loc[row.Index, "prior_orders_last_7d"] = len(prior_times)
            history.loc[row.Index, "avg_payment_value"] = payment_sum / position if position else 0.0
            history.loc[row.Index, "max_installments_hist"] = installment_max
            history.loc[row.Index, "credit_card_ratio"] = credit_count / position if position else 0.0
            prior_times.append(timestamp)
            payment_sum += row.total_payment_value
            installment_max = max(installment_max, row.max_installments)
            credit_count += row.has_credit_card

    feature_names = ["prior_orders_last_7d", "avg_payment_value", "max_installments_hist", "credit_card_ratio"]
    clean_df = clean_df.join(history[feature_names])
    current_features = [
        "total_payment_value", "max_installments", "payment_sequential_count",
        "has_credit_card", "has_voucher", "freight_ratio", "order_hour",
        "is_interstate_order",
    ]
    feature_frame = clean_df[["customer_id", "order_purchase_timestamp", *feature_names, *current_features]].rename(
        columns={"order_purchase_timestamp": "event_timestamp"}
    )
    feature_frame["event_timestamp"] = feature_frame["event_timestamp"].dt.tz_localize("UTC")
    feature_frame["created_timestamp"] = feature_frame["event_timestamp"]


    train_df = clean_df[clean_df["order_purchase_timestamp"] < test_cutoff_date].copy().reset_index(drop=True)
    test_df = clean_df[clean_df["order_purchase_timestamp"] >= test_cutoff_date].copy().reset_index(drop=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / "train_fraud.parquet"
    test_path = output_dir / "test_fraud.parquet"

    train_df.to_parquet(train_path, index=False)
    test_df.to_parquet(test_path, index=False)
    feature_frame.to_parquet(output_dir / "customer_features.parquet", index=False)

    print("\n" + "=" * 60)
    print("Датасет Fraud Detection сформирован.")
    print(f" Train: {len(train_df):,} записей, фрода: {train_df['is_fraud'].sum():,} ({train_df['is_fraud'].mean():.2%}) -> {train_path}")
    print(f" Test:  {len(test_df):,} записей, фрода: {test_df['is_fraud'].sum():,} ({test_df['is_fraud'].mean():.2%}) -> {test_path}")
    print("=" * 60 + "\n")

    return train_df, test_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Подготовка Olist Fraud Detection датасета")
    parser.add_argument("--data-dir", type=str, default=None, help="Путь к сырым CSV Olist")
    parser.add_argument("--output-dir", type=str, default=None, help="Каталог сохранения Parquet файлов")
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--test-cutoff-date", default="2018-01-01")
    args = parser.parse_args()

    input_path = Path(args.data_dir) if args.data_dir else find_olist_data_path()
    output_path = Path(args.output_dir) if args.output_dir else Path(__file__).resolve().parent / "data"

    prepare_fraud_dataset(input_path, output_path, args.random_seed, args.test_cutoff_date)
