"""
transformation/feature_engineering.py
-----------------------------------
Enrichemnt and feature derivation:
- Join orders with customers
- Date feature extraction
- Revenue bucketing
- Customer lifetime-value proxy
"""

from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.window import Window

from src.utils.logger import get_logger

logger = get_logger(__name__)

def enrich_orders(orders_df: DataFrame, customers_df: DataFrame) -> DataFrame:
    """
    Left-join cleaned orders with cleaned customers, keeping all orders
    even when the customer record is absent (UNKNOWN / orphaned).

    Args:
        orders_df: Cleaned orders DataFrame.
        customers_df: Cleaned customers DataFrame.

    Returns:
        Enriched DataFrame with customer attributes appended to every order.
    """
    logger.info("Joining orders + Customers")

    # Select only the customer columns we need to avoid bloating the schema
    cust_slim = customers_df.select(
        "customer_id", "full_name", "age", "city",
        "loyalty_tier", "join_date")

    enriched = orders_df.join(cust_slim, on="customer_id", how="left")
    logger.info("Enriched orders  rows=%d  columns=%s", enriched.count(), enriched.columns)
    return enriched
 
 
def add_date_features(df: DataFrame) -> DataFrame:
    """
    Extract temporal features from ``order_date``.
 
    New columns
    -----------
    - ``order_year``
    - ``order_month``
    - ``order_month_name``
    - ``order_week``
    - ``order_day_of_week``  (1 = Sunday … 7 = Saturday in Spark)
    - ``is_weekend``
 
    Args:
        df: Enriched orders DataFrame.
 
    Returns:
        DataFrame with date feature columns appended.
    """
    logger.info("Extracting date features")
 
    df = (
        df
        .withColumn("order_year",       F.year("order_date"))
        .withColumn("order_month",       F.month("order_date"))
        .withColumn("order_month_name",  F.date_format("order_date", "MMMM"))
        .withColumn("order_week",        F.weekofyear("order_date"))
        .withColumn("order_day_of_week", F.dayofweek("order_date"))
        .withColumn(
            "is_weekend",
            F.col("order_day_of_week").isin(1, 7),   # 1=Sun, 7=Sat
        )
    )
    return df
 
 
def add_revenue_buckets(df: DataFrame) -> DataFrame:
    """
    Segment each order into a revenue tier based on ``total_price``.
 
    Buckets: Low (<$50), Medium ($50–$199), High ($200–$499), Premium (≥$500).
 
    Args:
        df: DataFrame containing ``total_price``.
 
    Returns:
        DataFrame with ``revenue_bucket`` column appended.
    """
    logger.info("Adding revenue buckets")
 
    df = df.withColumn(
        "revenue_bucket",
        F.when(F.col("total_price") < 50,   "Low")
         .when(F.col("total_price") < 200,  "Medium")
         .when(F.col("total_price") < 500,  "High")
         .otherwise("Premium"),
    )
    return df
 
 
def add_customer_order_rank(df: DataFrame) -> DataFrame:
    """
    Rank each customer's orders chronologically so we can identify
    first-time vs. repeat purchases.
 
    New columns
    -----------
    - ``customer_order_rank``   (1 = earliest order for that customer)
    - ``is_first_order``
 
    Args:
        df: Enriched, date-featured orders DataFrame.
 
    Returns:
        DataFrame with ranking columns appended.
    """
    logger.info("Computing per-customer order ranks")
 
    window_spec = (
        Window.partitionBy("customer_id")
              .orderBy("order_date")
    )
 
    df = (
        df
        .withColumn("customer_order_rank", F.rank().over(window_spec))
        .withColumn("is_first_order", F.col("customer_order_rank") == 1)
    )
    return df