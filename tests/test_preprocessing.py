"""Check that customer history excludes the current and future orders."""

import pandas as pd

from common.prepare_fraud_dataset import prepare_fraud_dataset


def test_customer_features_use_only_prior_orders(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    ids = ["o1", "o2", "o3"]
    customers = ["c1", "c2", "c3"]
    pd.DataFrame({
        "order_id": ids,
        "customer_id": customers,
        "order_purchase_timestamp": ["2017-12-20", "2017-12-21", "2018-01-04"],
    }).to_csv(raw / "olist_orders_dataset.csv", index=False)
    pd.DataFrame({
        "customer_id": customers,
        "customer_unique_id": ["same"] * 3,
        "customer_state": ["SP"] * 3,
    }).to_csv(raw / "olist_customers_dataset.csv", index=False)
    pd.DataFrame({
        "order_id": ids,
        "order_item_id": [1] * 3,
        "product_id": ["p1"] * 3,
        "seller_id": ["s1"] * 3,
        "price": [100, 200, 300],
        "freight_value": [10, 20, 30],
    }).to_csv(raw / "olist_order_items_dataset.csv", index=False)
    pd.DataFrame({
        "order_id": ids,
        "payment_value": [110, 220, 330],
        "payment_installments": [1, 2, 3],
        "payment_sequential": [1] * 3,
        "payment_type": ["credit_card"] * 3,
    }).to_csv(raw / "olist_order_payments_dataset.csv", index=False)
    pd.DataFrame({"product_id": ["p1"], "product_weight_g": [100]}).to_csv(
        raw / "olist_products_dataset.csv", index=False
    )
    pd.DataFrame({"seller_id": ["s1"], "seller_state": ["SP"]}).to_csv(
        raw / "olist_sellers_dataset.csv", index=False
    )
    train, test = prepare_fraud_dataset(raw, tmp_path / "out")
    assert train["prior_orders_last_7d"].tolist() == [0, 1]
    assert test["prior_orders_last_7d"].tolist() == [0]
    assert train["avg_payment_value"].tolist() == [0.0, 110.0]
    assert pd.read_parquet(tmp_path / "out/customer_features.parquet").shape[0] == 3
