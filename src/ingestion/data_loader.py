"""
ingestion/data_loader.py
-------------------------
Reads raw CSV files into Spark DataFrames and enforces explicit schemas
so downstream processing is schema-safe from the start.
"""

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.types import (
    DateType,
    DoubleType,
    IntegerType,
    StringType,
    StructField,
    StructType,
)

from src.utils.logger import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Schema definitions
# ---------------------------------------------------------------------------

ORDERS_SCHEMA = StructType([
    StructField("order_id",     IntegerType(), nullable=False),
    StructField("customer_id",  StringType(),  nullable=True),   # nullable – we test it
    StructField("product_id",   StringType(),  nullable=False),
    StructField("product_name", StringType(),  nullable=False),
    StructField("category",     StringType(),  nullable=False),
    StructField("quantity",     IntegerType(), nullable=False),
    StructField("unit_price",   DoubleType(),  nullable=False),
    StructField("order_date",   DateType(),    nullable=False),
    StructField("status",       StringType(),  nullable=False),
    StructField("region",       StringType(),  nullable=False),
])

CUSTOMERS_SCHEMA = StructType([
    StructField("customer_id",  StringType(),  nullable=False),
    StructField("first_name",   StringType(),  nullable=False),
    StructField("last_name",    StringType(),  nullable=False),
    StructField("email",        StringType(),  nullable=False),
    StructField("age",          IntegerType(), nullable=True),
    StructField("city",         StringType(),  nullable=True),
    StructField("join_date",    DateType(),    nullable=True),
    StructField("loyalty_tier", StringType(),  nullable=True),
])


# ---------------------------------------------------------------------------
# Loader helpers
# ---------------------------------------------------------------------------

def _read_csv(
    spark: SparkSession,
    path: str,
    schema: StructType,
    label: str,
) -> DataFrame:
    """Internal helper that reads a single CSV with a strict schema."""
    logger.info("Loading %s from %s", label, path)
    df = (
        spark.read
        .option("header", "true")
        .option("dateFormat", "yyyy-MM-dd")
        .option("mode", "PERMISSIVE")   # keep bad rows; null out bad fields
        .schema(schema)
        .csv(path)
    )
    count = df.count()
    logger.info("Loaded %s  rows=%d  columns=%s", label, count, df.columns)
    return df


def load_orders(spark: SparkSession, path: str = "data/orders.csv") -> DataFrame:
    """
    Load the raw orders CSV.

    Args:
        spark: Active SparkSession.
        path:  Relative path to the CSV file.

    Returns:
        Raw orders DataFrame.
    """
    return _read_csv(spark, path, ORDERS_SCHEMA, "orders")


def load_customers(spark: SparkSession, path: str = "data/customers.csv") -> DataFrame:
    """
    Load the raw customers CSV.

    Args:
        spark: Active SparkSession.
        path:  Relative path to the CSV file.

    Returns:
        Raw customers DataFrame.
    """
    return _read_csv(spark, path, CUSTOMERS_SCHEMA, "customers")
