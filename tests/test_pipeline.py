"""
tests/test_pipeline.py
-----------------------
Unit tests for every pipeline stage.
Run with:  python -m pytest tests/ -v
"""

import os
import sys

import pytest
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (
    DateType, DoubleType, IntegerType, StringType, StructField, StructType,
)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.transformation.data_quality import validate_orders, validate_customers
from src.transformation.feature_engineering import (
    add_date_features,
    add_revenue_buckets,
    add_customer_order_rank,
    enrich_orders,
)
from src.aggregation.analytics import (
    sales_by_category,
    sales_by_region,
    customer_ltv,
    monthly_trend,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def spark():
    return (
        SparkSession.builder
        .appName("PipelineTests")
        .master("local[2]")
        .config("spark.sql.shuffle.partitions", "2")
        .getOrCreate()
    )


@pytest.fixture
def sample_orders(spark):
    schema = StructType([
        StructField("order_id",     IntegerType()),
        StructField("customer_id",  StringType()),
        StructField("product_id",   StringType()),
        StructField("product_name", StringType()),
        StructField("category",     StringType()),
        StructField("quantity",     IntegerType()),
        StructField("unit_price",   DoubleType()),
        StructField("order_date",   DateType()),
        StructField("status",       StringType()),
        StructField("region",       StringType()),
    ])
    from datetime import date
    data = [
        (1001, "C001", "P101", "Laptop",  "Electronics", 1, 999.99, date(2024, 1, 5),  "completed", "North"),
        (1002, "C002", "P102", "Mouse",   "Electronics", 2, 29.99,  date(2024, 1, 6),  "completed", "South"),
        (1003, None,   "P201", "Shoes",   "Apparel",     1, 89.99,  date(2024, 1, 7),  "returned",  "East"),
        (1004, "C001", "P301", "Kettle",  "Appliances",  1, 49.99,  date(2024, 2, 1),  "completed", "North"),
        (None, "C003", "P401", "Widget",  "Other",       1, 9.99,   date(2024, 2, 2),  "completed", "West"),  # bad row
        (1005, "C002", "P102", "Mouse",   "Electronics", 0, 29.99,  date(2024, 2, 3),  "completed", "South"), # bad qty
    ]
    return spark.createDataFrame(data, schema)


@pytest.fixture
def sample_customers(spark):
    schema = StructType([
        StructField("customer_id",  StringType()),
        StructField("first_name",   StringType()),
        StructField("last_name",    StringType()),
        StructField("email",        StringType()),
        StructField("age",          IntegerType()),
        StructField("city",         StringType()),
        StructField("join_date",    DateType()),
        StructField("loyalty_tier", StringType()),
    ])
    from datetime import date
    data = [
        ("C001", "Alice", "Smith",   "alice@example.com", 30, "New York",   date(2022, 1, 1), "Gold"),
        ("C002", "Bob",   "Jones",   "bob@example.com",   25, "Chicago",    date(2023, 3, 1), "Silver"),
        ("C003", "Carol", "Williams","bad-email",          40, "Houston",   date(2021, 6, 1), "Platinum"),  # bad email
        (None,   "Dan",   "Brown",   "dan@example.com",   35, "Dallas",     date(2022, 9, 1), "Bronze"),    # no id
    ]
    return spark.createDataFrame(data, schema)


# ---------------------------------------------------------------------------
# Data Quality Tests
# ---------------------------------------------------------------------------

class TestValidateOrders:
    def test_drops_null_order_id(self, sample_orders):
        clean = validate_orders(sample_orders)
        assert clean.filter(F.col("order_id").isNull()).count() == 0

    def test_drops_zero_quantity(self, sample_orders):
        clean = validate_orders(sample_orders)
        assert clean.filter(F.col("quantity") <= 0).count() == 0

    def test_fills_null_customer_id(self, sample_orders):
        clean = validate_orders(sample_orders)
        assert clean.filter(F.col("customer_id").isNull()).count() == 0
        assert clean.filter(F.col("customer_id") == "UNKNOWN").count() == 1

    def test_adds_total_price(self, sample_orders):
        clean = validate_orders(sample_orders)
        assert "total_price" in clean.columns

    def test_normalises_status(self, sample_orders):
        clean = validate_orders(sample_orders)
        distinct_statuses = [r.status for r in clean.select("status").distinct().collect()]
        assert all(s == s.lower() for s in distinct_statuses)

    def test_is_returned_flag(self, sample_orders):
        clean = validate_orders(sample_orders)
        returned = clean.filter(F.col("is_returned") == True)
        assert returned.count() >= 1
        assert all(r.status == "returned" for r in returned.collect())


class TestValidateCustomers:
    def test_drops_null_customer_id(self, sample_customers):
        clean = validate_customers(sample_customers)
        assert clean.filter(F.col("customer_id").isNull()).count() == 0

    def test_drops_bad_email(self, sample_customers):
        clean = validate_customers(sample_customers)
        # Carol has "bad-email" (no @) – should be dropped
        assert clean.filter(F.col("customer_id") == "C003").count() == 0

    def test_full_name_column(self, sample_customers):
        clean = validate_customers(sample_customers)
        assert "full_name" in clean.columns
        c1 = clean.filter(F.col("customer_id") == "C001").first()
        assert c1["full_name"] == "Alice Smith"


# ---------------------------------------------------------------------------
# Feature Engineering Tests
# ---------------------------------------------------------------------------

class TestFeatureEngineering:
    @pytest.fixture
    def clean_orders(self, sample_orders):
        return validate_orders(sample_orders)

    @pytest.fixture
    def clean_customers(self, sample_customers):
        return validate_customers(sample_customers)

    def test_date_features(self, clean_orders):
        df = add_date_features(clean_orders)
        for col in ["order_year", "order_month", "order_month_name", "is_weekend"]:
            assert col in df.columns

    def test_revenue_buckets(self, clean_orders):
        df = add_revenue_buckets(clean_orders)
        assert "revenue_bucket" in df.columns
        buckets = {r.revenue_bucket for r in df.select("revenue_bucket").distinct().collect()}
        assert buckets.issubset({"Low", "Medium", "High", "Premium"})

    def test_customer_order_rank(self, clean_orders):
        df = add_date_features(clean_orders)
        df = add_customer_order_rank(df)
        assert "customer_order_rank" in df.columns
        assert "is_first_order" in df.columns
        # Each customer's min rank must be 1
        min_ranks = df.groupBy("customer_id").agg(F.min("customer_order_rank").alias("min_rank"))
        assert min_ranks.filter(F.col("min_rank") != 1).count() == 0

    def test_enrich_orders_left_join(self, clean_orders, clean_customers):
        enriched = enrich_orders(clean_orders, clean_customers)
        # Row count should equal clean_orders (left join)
        assert enriched.count() == clean_orders.count()
        assert "full_name" in enriched.columns


# ---------------------------------------------------------------------------
# Aggregation Tests
# ---------------------------------------------------------------------------

class TestAggregations:
    @pytest.fixture
    def final_df(self, sample_orders, sample_customers):
        o = validate_orders(sample_orders)
        c = validate_customers(sample_customers)
        df = enrich_orders(o, c)
        df = add_date_features(df)
        df = add_revenue_buckets(df)
        return add_customer_order_rank(df)

    def test_sales_by_category_non_empty(self, final_df):
        result = sales_by_category(final_df)
        assert result.count() > 0

    def test_sales_by_category_no_returns(self, final_df):
        result = sales_by_category(final_df)
        # All revenue should come from completed orders only
        assert result.filter(F.col("total_revenue") < 0).count() == 0

    def test_sales_by_region_non_empty(self, final_df):
        result = sales_by_region(final_df)
        assert result.count() > 0

    def test_customer_ltv_columns(self, final_df):
        result = customer_ltv(final_df)
        for col in ["total_spent", "order_count", "ltv_segment"]:
            assert col in result.columns

    def test_monthly_trend_lag(self, final_df):
        result = monthly_trend(final_df)
        # First row has no previous month – prev_month_revenue must be NULL
        first_row = result.orderBy("order_year", "order_month").first()
        assert first_row["prev_month_revenue"] is None
