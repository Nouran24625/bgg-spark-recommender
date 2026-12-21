"""SparkSession builder tuned for Google Colab (about 12 GB RAM, 2 CPUs), local mode."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pyspark.sql import SparkSession


def build_spark(cfg: dict[str, Any]) -> SparkSession:
    """Create (or return the running) SparkSession from the `spark:` block of config.yaml."""
    s = cfg["spark"]
    Path(s["checkpoint_dir"]).mkdir(parents=True, exist_ok=True)
    Path(s["local_dir"]).mkdir(parents=True, exist_ok=True)

    spark = (
        SparkSession.builder.appName(s["app_name"])
        .master(s["master"])
        # Local mode: the driver is the only JVM, so all memory goes to it.
        .config("spark.driver.memory", s["driver_memory"])
        .config("spark.sql.shuffle.partitions", str(s["shuffle_partitions"]))
        .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
        .config("spark.local.dir", s["local_dir"])
        .config("spark.sql.session.timeZone", "UTC")
        .getOrCreate()
    )
    # ALS needs a checkpoint dir to cut long lineages (checkpointInterval).
    spark.sparkContext.setCheckpointDir(s["checkpoint_dir"])
    spark.sparkContext.setLogLevel("WARN")
    return spark
