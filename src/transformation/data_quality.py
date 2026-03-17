"""
transformation/data_quality.py
--------------------------------
Data-quality checks and cleaning transformations.

Each public function returns a *cleaned* DataFrame and logs a summary
of what was dropped / fixed.
"""

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from src.utils.logger import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Orders quality
# ---------------------------------------------------------------------------

def validate_orders(df: DataFrame) -> DataFrame:
    """
    Apply quality rules to the raw orders DataFrame.

    Rules
    -----
    1. Drop rows where ``order_id`` is NULL.
    2. Drop rows where ``unit_price`` <= 0 or ``quantity`` <= 0.
    3. Drop rows where ``order_date`` is NULL.
    4. Fill missing ``customer_id`` with the literal ``"UNKNOWN"``.
    5. Normalise ``status`` to lowercase and trim whitespace.
    6. Add ``total_price = quantity * unit_price``.
    7. Add ``is_returned`` boolean flag.

    Args:
        df: Raw orders DataFrame.

    Returns:
        Cleaned orders DataFrame with added derived columns.
    """
    original_count = df.count()
    logger.info("Orders quality check  input_rows=%d", original_count)

    # Rule 1 – mandatory primary key
    df = df.filter(F.col("order_id").isNotNull())

    # Rule 2 – positive numerics
    df = df.filter(
        (F.col("unit_price") > 0) & (F.col("quantity") > 0)
    )

    # Rule 3 – mandatory date
    df = df.filter(F.col("order_date").isNotNull())

    # Rule 4 – fill unknown customers
    df = df.fillna({"customer_id": "UNKNOWN"})

    # Rule 5 – normalise status
    df = df.withColumn("status", F.trim(F.lower(F.col("status"))))

    # Rule 6 – derived total
    df = df.withColumn(
        "total_price",
        F.round(F.col("quantity") * F.col("unit_price"), 2),
    )

    # Rule 7 – return flag
    df = df.withColumn(
        "is_returned",
        F.when(F.col("status") == "returned", True).otherwise(False),
    )

    cleaned_count = df.count()
    logger.info(
        "Orders quality check  output_rows=%d  dropped=%d",
        cleaned_count,
        original_count - cleaned_count,
    )
    return df


# ---------------------------------------------------------------------------
# Customers quality
# ---------------------------------------------------------------------------

def validate_customers(df: DataFrame) -> DataFrame:
    """
    Apply quality rules to the raw customers DataFrame.

    Rules
    -----
    1. Drop rows where ``customer_id`` is NULL.
    2. Drop rows where ``email`` is NULL or does not contain ``@``.
    3. Fill NULL ``loyalty_tier`` with ``"Bronze"`` (lowest tier).
    4. Normalise ``loyalty_tier`` to title-case.
    5. Add ``full_name`` concatenated column.
    6. Clamp ``age`` – treat values outside [18, 100] as NULL.

    Args:
        df: Raw customers DataFrame.

    Returns:
        Cleaned customers DataFrame.
    """
    original_count = df.count()
    logger.info("Customers quality check  input_rows=%d", original_count)

    # Rule 1
    df = df.filter(F.col("customer_id").isNotNull())

    # Rule 2 – basic email sanity
    df = df.filter(
        F.col("email").isNotNull() & F.col("email").contains("@")
    )

    # Rule 3 & 4 – loyalty tier
    df = df.fillna({"loyalty_tier": "Bronze"})
    df = df.withColumn(
        "loyalty_tier",
        F.initcap(F.trim(F.col("loyalty_tier"))),
    )

    # Rule 5 – full name
    df = df.withColumn(
        "full_name",
        F.concat_ws(" ", F.col("first_name"), F.col("last_name")),
    )

    # Rule 6 – age clamp
    df = df.withColumn(
        "age",
        F.when((F.col("age") >= 18) & (F.col("age") <= 100), F.col("age")).otherwise(None),
    )

    cleaned_count = df.count()
    logger.info(
        "Customers quality check  output_rows=%d  dropped=%d",
        cleaned_count,
        original_count - cleaned_count,
    )
    return df
