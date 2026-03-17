"""
main.py
-------
Orchestrates the full end-to-end PySpark data engineering pipeline:

    1. Ingest  → load raw CSVs with explicit schemas
    2. Validate → apply data-quality rules
    3. Enrich  → join datasets, derive date features, add buckets & ranks
    4. Aggregate → compute analytical summaries
    5. Export  → write results to CSV (easy inspection) and Parquet (production)

Usage
-----
    python main.py
"""

import os
import sys
import time

from pyspark.sql import DataFrame

# Allow imports from project root
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.utils.logger       import get_logger
from src.utils.spark_session import create_spark_session

from src.ingestion.data_loader import load_orders, load_customers

from src.transformation.data_quality       import validate_orders, validate_customers
from src.transformation.feature_engineering import (
    enrich_orders,
    add_date_features,
    add_revenue_buckets,
    add_customer_order_rank,
)

from src.aggregation.analytics import (
    sales_by_category,
    sales_by_region,
    customer_ltv,
    monthly_trend,
)

logger = get_logger(__name__)

OUTPUT_DIR = "output"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _write(df: DataFrame, name: str) -> None:
    """Write a DataFrame to both CSV (preview) and Parquet (production)."""
    csv_path     = os.path.join(OUTPUT_DIR, "csv",     name)
    parquet_path = os.path.join(OUTPUT_DIR, "parquet", name)

    (
        df.coalesce(1)
          .write
          .mode("overwrite")
          .option("header", "true")
          .csv(csv_path)
    )

    (
        df.write
          .mode("overwrite")
          .parquet(parquet_path)
    )

    logger.info("Saved  %-30s  csv=%s  parquet=%s", name, csv_path, parquet_path)


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def run_pipeline() -> None:
    start = time.time()
    logger.info("=" * 60)
    logger.info("  E-COMMERCE DATA ENGINEERING PIPELINE  -  START")
    logger.info("=" * 60)

    # ── Stage 1: Spark Session ──────────────────────────────────────────────
    spark = create_spark_session()

    # ── Stage 2: Ingestion ──────────────────────────────────────────────────
    logger.info("── STAGE 2: INGESTION ──────────────────────────────────────")
    raw_orders    = load_orders(spark)
    raw_customers = load_customers(spark)

    # ── Stage 3: Data Quality ───────────────────────────────────────────────
    logger.info("── STAGE 3: DATA QUALITY ───────────────────────────────────")
    clean_orders    = validate_orders(raw_orders)
    clean_customers = validate_customers(raw_customers)

    logger.info("Data Quality Summary")
    logger.info("  Orders    raw=%d  clean=%d", raw_orders.count(),    clean_orders.count())
    logger.info("  Customers raw=%d  clean=%d", raw_customers.count(), clean_customers.count())

    # ── Stage 4: Feature Engineering ───────────────────────────────────────
    logger.info("── STAGE 4: FEATURE ENGINEERING ────────────────────────────")
    enriched     = enrich_orders(clean_orders, clean_customers)
    with_dates   = add_date_features(enriched)
    with_buckets = add_revenue_buckets(with_dates)
    final_orders = add_customer_order_rank(with_buckets)

    # Persist the enriched dataset (used multiple times downstream)
    final_orders.cache()
    final_orders.count()   # materialise the cache

    # ── Stage 5: Aggregation ────────────────────────────────────────────────
    logger.info("── STAGE 5: AGGREGATION ────────────────────────────────────")
    cat_agg    = sales_by_category(final_orders)
    region_agg = sales_by_region(final_orders)
    ltv_agg    = customer_ltv(final_orders)
    trend_agg  = monthly_trend(final_orders)

    # ── Stage 6: Preview ────────────────────────────────────────────────────
    logger.info("── STAGE 6: PREVIEW ────────────────────────────────────────")

    print("\n" + "=" * 70)
    print("  SALES BY CATEGORY")
    print("=" * 70)
    cat_agg.show(truncate=False)

    print("=" * 70)
    print("  SALES BY REGION")
    print("=" * 70)
    region_agg.show(truncate=False)

    print("=" * 70)
    print("  CUSTOMER LIFETIME VALUE  (top 10)")
    print("=" * 70)
    ltv_agg.show(10, truncate=False)

    print("=" * 70)
    print("  MONTHLY REVENUE TREND")
    print("=" * 70)
    trend_agg.show(truncate=False)

    print("=" * 70)
    print("  SAMPLE ENRICHED ORDERS  (top 5)")
    print("=" * 70)
    final_orders.select(
        "order_id", "customer_id", "full_name", "loyalty_tier",
        "product_name", "category", "total_price",
        "revenue_bucket", "order_date", "status", "region",
    ).show(5, truncate=False)

    # ── Stage 7: Export ──────────────────────────────────────────────────────
    logger.info("── STAGE 7: EXPORT ─────────────────────────────────────────")
    _write(final_orders, "enriched_orders")
    _write(cat_agg,      "sales_by_category")
    _write(region_agg,   "sales_by_region")
    _write(ltv_agg,      "customer_ltv")
    _write(trend_agg,    "monthly_trend")

    # ── Done ─────────────────────────────────────────────────────────────────
    elapsed = time.time() - start
    logger.info("=" * 60)
    logger.info("  PIPELINE COMPLETE  elapsed=%.1fs", elapsed)
    logger.info("=" * 60)

    spark.stop()


if __name__ == "__main__":
    run_pipeline()