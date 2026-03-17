"""
utils/spark_session.py
-----------------------
Factory for creating / retrieving a singleton SparkSession.
"""

import configparser
import os
import sys


if sys.platform == "win32":
    os.environ["HADOOP_HOME"] = r"C:\hadoop"
    os.environ["hadoop.home.dir"] = r"C:\hadoop"
    os.environ["JAVA_HOME"] = r"C:\Program Files\Java\jdk-17"
    # Prepend hadoop bin to PATH so winutils.exe is found immediately
    hadoop_bin = r"C:\hadoop\bin"
    current_path = os.environ.get("PATH", "")
    if hadoop_bin not in current_path:
        os.environ["PATH"] = hadoop_bin + ";" + current_path

from pyspark.sql import SparkSession

from src.utils.logger import get_logger

logger = get_logger(__name__)


def create_spark_session(config_path: str = "config/pipeline.cfg") -> SparkSession:
    """
    Build (or retrieve) a SparkSession using settings from *config_path*.

    Args:
        config_path: Path to the INI-style configuration file.

    Returns:
        Active :class:`pyspark.sql.SparkSession`.
    """
    cfg = configparser.ConfigParser()
    cfg.read(config_path)

    app_name      = cfg.get("spark", "app_name",      fallback="EcommercePipeline")
    master        = cfg.get("spark", "master",         fallback="local[*]")
    exec_mem      = cfg.get("spark", "executor_memory", fallback="2g")
    driver_mem    = cfg.get("spark", "driver_memory",   fallback="1g")
    log_level     = cfg.get("spark", "log_level",       fallback="WARN")

    logger.info("Creating SparkSession  app=%s  master=%s", app_name, master)

    spark = (
        SparkSession.builder
        .appName(app_name)
        .master(master)
        .config("spark.executor.memory", exec_mem)
        .config("spark.driver.memory",   driver_mem)
        .config("spark.sql.shuffle.partitions", "8")   # small dataset – keep low
        .config("spark.sql.adaptive.enabled", "true")
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel(log_level)
    logger.info("SparkSession ready  version=%s", spark.version)
    return spark
