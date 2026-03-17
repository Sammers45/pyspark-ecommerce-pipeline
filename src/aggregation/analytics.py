"""
aggregation/analytics.py
--------------------------
Produces the four core analytical aggregations:

1. sales_by_category        – revenue & volume by product category
2. sales_by_region          – revenue breakdown by region
3. customer_ltv             – lifetime value proxy per customer
4. monthly_trend            – month-over-month revenue trend
"""

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from src.utils.logger import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# 1. Sales by Category
# ---------------------------------------------------------------------------

def sales_by_category(df: DataFrame) -> DataFrame:
    """
    Aggregate completed orders by product category.

    Metrics
    -------
    - ``total_revenue``   – sum of total_price for completed orders
    - ``total_orders``    – count of completed orders
    - ``total_units``     – sum of quantity
    - ``avg_order_value`` – mean total_price
    - ``return_count``    – how many orders were returned
    - ``return_rate``     – return_count / (total_orders + return_count)

    Args:
        df: Enriched, feature-engineered orders DataFrame.

    Returns:
        Aggregated DataFrame sorted by ``total_revenue`` descending.
    """
    logger.info("Aggregating sales by category")

    completed = df.filter(F.col("status") == "completed")
    returned  = df.filter(F.col("status") == "returned")

    agg = (
        completed.groupBy("category")
        .agg(
            F.round(F.sum("total_price"),   2).alias("total_revenue"),
            F.count("order_id")              .alias("total_orders"),
            F.sum("quantity")                .alias("total_units"),
            F.round(F.avg("total_price"),   2).alias("avg_order_value"),
        )
    )

    ret_agg = (
        returned.groupBy("category")
        .agg(F.count("order_id").alias("return_count"))
    )

    result = (
        agg.join(ret_agg, on="category", how="left")
        .fillna({"return_count": 0})
        .withColumn(
            "return_rate",
            F.round(
                F.col("return_count") / (F.col("total_orders") + F.col("return_count")),
                4,
            ),
        )
        .orderBy(F.desc("total_revenue"))
    )
    logger.info("sales_by_category  rows=%d", result.count())
    return result


# ---------------------------------------------------------------------------
# 2. Sales by Region
# ---------------------------------------------------------------------------

def sales_by_region(df: DataFrame) -> DataFrame:
    """
    Aggregate completed orders by geographic region.

    Args:
        df: Enriched orders DataFrame.

    Returns:
        Region-level revenue summary, sorted by ``total_revenue`` descending.
    """
    logger.info("Aggregating sales by region")

    result = (
        df.filter(F.col("status") == "completed")
        .groupBy("region")
        .agg(
            F.round(F.sum("total_price"),  2).alias("total_revenue"),
            F.count("order_id")             .alias("total_orders"),
            F.countDistinct("customer_id")  .alias("unique_customers"),
            F.round(F.avg("total_price"),  2).alias("avg_order_value"),
        )
        .orderBy(F.desc("total_revenue"))
    )
    logger.info("sales_by_region  rows=%d", result.count())
    return result


# ---------------------------------------------------------------------------
# 3. Customer Lifetime Value (proxy)
# ---------------------------------------------------------------------------

def customer_ltv(df: DataFrame) -> DataFrame:
    """
    Compute a lifetime-value proxy for each customer from completed orders.

    Columns
    -------
    - ``customer_id`` / ``full_name`` / ``loyalty_tier``
    - ``total_spent``        – cumulative revenue
    - ``order_count``        – number of completed orders
    - ``avg_order_value``
    - ``first_order_date``
    - ``last_order_date``
    - ``days_active``        – span between first and last order
    - ``ltv_segment``        – High / Medium / Low based on total_spent

    Args:
        df: Enriched, date-featured orders DataFrame.

    Returns:
        Customer LTV DataFrame sorted by ``total_spent`` descending.
    """
    logger.info("Computing customer LTV")

    result = (
        df.filter(F.col("status") == "completed")
        .groupBy("customer_id", "full_name", "loyalty_tier")
        .agg(
            F.round(F.sum("total_price"),   2).alias("total_spent"),
            F.count("order_id")              .alias("order_count"),
            F.round(F.avg("total_price"),   2).alias("avg_order_value"),
            F.min("order_date")              .alias("first_order_date"),
            F.max("order_date")              .alias("last_order_date"),
        )
        .withColumn(
            "days_active",
            F.datediff(F.col("last_order_date"), F.col("first_order_date")),
        )
        .withColumn(
            "ltv_segment",
            F.when(F.col("total_spent") >= 1000, "High")
             .when(F.col("total_spent") >= 300,  "Medium")
             .otherwise("Low"),
        )
        .orderBy(F.desc("total_spent"))
    )
    logger.info("customer_ltv  rows=%d", result.count())
    return result


# ---------------------------------------------------------------------------
# 4. Monthly Revenue Trend
# ---------------------------------------------------------------------------

def monthly_trend(df: DataFrame) -> DataFrame:
    """
    Month-over-month revenue trend for completed orders.

    Columns
    -------
    - ``order_year`` / ``order_month`` / ``order_month_name``
    - ``total_revenue``
    - ``total_orders``
    - ``prev_month_revenue``   – LAG(1) revenue
    - ``mom_change``           – absolute change vs prior month
    - ``mom_pct_change``       – percentage change vs prior month

    Args:
        df: Feature-engineered orders DataFrame (must have ``order_year``,
            ``order_month``, ``order_month_name``).

    Returns:
        Monthly trend DataFrame sorted by year and month.
    """
    logger.info("Computing monthly revenue trend")

    from pyspark.sql.window import Window

    monthly = (
        df.filter(F.col("status") == "completed")
        .groupBy("order_year", "order_month", "order_month_name")
        .agg(
            F.round(F.sum("total_price"), 2).alias("total_revenue"),
            F.count("order_id")             .alias("total_orders"),
        )
        .orderBy("order_year", "order_month")
    )

    w = Window.orderBy("order_year", "order_month")

    result = (
        monthly
        .withColumn("prev_month_revenue", F.lag("total_revenue", 1).over(w))
        .withColumn(
            "mom_change",
            F.round(F.col("total_revenue") - F.col("prev_month_revenue"), 2),
        )
        .withColumn(
            "mom_pct_change",
            F.round(
                (F.col("total_revenue") - F.col("prev_month_revenue"))
                / F.col("prev_month_revenue") * 100,
                2,
            ),
        )
    )
    logger.info("monthly_trend  rows=%d", result.count())
    return result
