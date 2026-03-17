"""
utils/logger.py
---------------
Centralised logging setup for the PySpark pipeline.
"""

import logging
import os
import sys
from datetime import datetime


def get_logger(name: str, log_dir: str = "logs") -> logging.Logger:
    """
    Return a logger that writes to both console and a timestamped log file.

    Args:
        name:    Logger name (usually __name__ of the calling module).
        log_dir: Directory where log files are stored.

    Returns:
        Configured :class:`logging.Logger` instance.
    """
    os.makedirs(log_dir, exist_ok=True)

    logger = logging.getLogger(name)
    if logger.handlers:          # avoid duplicate handlers on re-import
        return logger

    logger.setLevel(logging.INFO)
    # Use only ASCII characters in the format string for Windows cp1252 compatibility
    fmt = logging.Formatter(
        "%(asctime)s  %(levelname)-8s  %(name)s  |  %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console handler – force UTF-8 on Windows to avoid cp1252 encoding errors
    if sys.platform == "win32":
        stream = open(sys.stdout.fileno(), mode="w", encoding="utf-8", buffering=1, closefd=False)
        ch = logging.StreamHandler(stream)
    else:
        ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    # File handler – always UTF-8
    log_file = os.path.join(
        log_dir, f"pipeline_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    )
    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    return logger