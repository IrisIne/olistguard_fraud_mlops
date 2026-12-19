"""Define the customer features available for offline and online scoring."""

from datetime import timedelta

from feast import Entity, FeatureView, Field, FileSource
from feast.types import Float32, Int64
from feast.value_type import ValueType


customer = Entity(name="customer_id", value_type=ValueType.STRING)
customer_source = FileSource(
    name="customer_stats_source",
    path="../data/customer_features.parquet",
    timestamp_field="event_timestamp",
    created_timestamp_column="created_timestamp",
)
customer_activity = FeatureView(
    name="customer_activity_features",
    entities=[customer],
    ttl=timedelta(days=5000),
    schema=[
        Field(name="prior_orders_last_7d", dtype=Int64),
        Field(name="avg_payment_value", dtype=Float32),
        Field(name="max_installments_hist", dtype=Int64),
        Field(name="credit_card_ratio", dtype=Float32),
        Field(name="total_payment_value", dtype=Float32),
        Field(name="max_installments", dtype=Int64),
        Field(name="payment_sequential_count", dtype=Int64),
        Field(name="has_credit_card", dtype=Int64),
        Field(name="has_voucher", dtype=Int64),
        Field(name="freight_ratio", dtype=Float32),
        Field(name="order_hour", dtype=Int64),
        Field(name="is_interstate_order", dtype=Int64),
    ],
    source=customer_source,
    online=True,
)
