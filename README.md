# PySpark E-Commerce Data Engineering Pipeline

A production-style PySpark data engineering project that processes
e-commerce order and customer data through a full ETL pipeline.

---

## Project Structure

```
pyspark_project/
├── config/
│   └── pipeline.cfg              # Spark + path settings
├── data/
│   ├── orders.csv                # Raw order transactions (50 rows)
│   └── customers.csv             # Customer dimension (23 rows)
├── src/
│   ├── utils/
│   │   ├── logger.py             # Centralised logging
│   │   └── spark_session.py      # SparkSession factory
│   ├── ingestion/
│   │   └── data_loader.py        # Schema-enforced CSV readers
│   ├── transformation/
│   │   ├── data_quality.py       # Validation & cleaning rules
│   │   └── feature_engineering.py# Joins, date features, bucketing
│   └── aggregation/
│       └── analytics.py          # 4 analytical aggregations
├── tests/
│   └── test_pipeline.py          # 20+ pytest unit tests
├── output/                       # Written by pipeline (auto-created)
│   ├── csv/                      # Human-readable previews
│   └── parquet/                  # Production-format outputs
├── logs/                         # Timestamped log files
├── main.py                       # Pipeline entry point
└── requirements.txt
```

---

## Pipeline Stages

```
Stage 1  Spark Session       spark_session.py
Stage 2  Ingestion           data_loader.py        → explicit schemas
Stage 3  Data Quality        data_quality.py       → 7 rules per dataset
Stage 4  Feature Engineering feature_engineering.py→ join, date, buckets, rank
Stage 5  Aggregation         analytics.py          → 4 analytical outputs
Stage 6  Preview             main.py               → console tables
Stage 7  Export              main.py               → CSV + Parquet
```

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the full pipeline
python main.py

# 3. Run unit tests
python -m pytest tests/ -v
```

---

## Outputs

| File                    | Description                                  |
|-------------------------|----------------------------------------------|
| `enriched_orders`       | All orders joined with customer attributes   |
| `sales_by_category`     | Revenue, volume & return rate per category   |
| `sales_by_region`       | Revenue breakdown by geographic region       |
| `customer_ltv`          | Lifetime value proxy per customer            |
| `monthly_trend`         | MoM revenue with percentage change           |

Each output is written as both **CSV** (for human inspection) and
**Parquet** (columnar, production-ready).

---

## Data Quality Rules Applied

### Orders
1. Drop rows with NULL `order_id`
2. Drop rows with `unit_price` ≤ 0 or `quantity` ≤ 0
3. Drop rows with NULL `order_date`
4. Fill NULL `customer_id` → `"UNKNOWN"`
5. Normalise `status` to lowercase + trim
6. Derive `total_price = quantity × unit_price`
7. Add boolean `is_returned` flag

### Customers
1. Drop rows with NULL `customer_id`
2. Drop rows with NULL email or missing `@`
3. Fill NULL `loyalty_tier` → `"Bronze"`
4. Normalise `loyalty_tier` to Title Case
5. Add `full_name` concatenated column
6. Clamp `age` outside [18–100] to NULL

---

## Key PySpark Concepts Demonstrated

- **Explicit StructType schemas** on CSV read (no schema inference)
- **DataFrame transformations** with `withColumn`, `filter`, `fillna`
- **Window functions** – `rank()`, `lag()` for per-customer ordering and MoM trends
- **Left joins** – orders enriched with customer dimension
- **GroupBy aggregations** – `sum`, `count`, `countDistinct`, `avg`
- **Caching** – enriched dataset materialised once, reused across 4 aggregations
- **Coalesce** – single-file CSV output for readability
- **Dual-format export** – CSV preview + Parquet production output
- **`spark.sql.adaptive.enabled`** – AQE enabled for query optimisation
