"""Parquet vs CSV: size on disk and the speed of the same aggregation, on a slice of the reviews."""

from __future__ import annotations

import shutil
import time

from pyspark.sql import functions as F

from .util import dir_size


def run_benchmark(spark, store, stats: dict, rows: int) -> dict:
    """Write the first `rows` reviews (user, game_id, rating) as Parquet and as CSV, then time
    groupBy(game_id).agg(count, avg(rating)) on both (best of two). Returns a dict of sizes and seconds."""
    base = store.paths.local_root / "bench"
    shutil.rmtree(base, ignore_errors=True)
    base.mkdir(parents=True)
    sl = spark.read.parquet(str(store.local / "reviews_raw.parquet")).select("user", "game_id", "rating").limit(rows)
    sl.write.mode("overwrite").parquet(str(base / "slice_parquet"))
    pq_df = spark.read.parquet(str(base / "slice_parquet"))
    pq_df.write.mode("overwrite").option("header", True).csv(str(base / "slice_csv"))
    csv_df = spark.read.option("header", True).schema("user string, game_id int, rating double").csv(str(base / "slice_csv"))

    def agg_seconds(df):
        best = None
        for _ in range(2):
            t = time.time()
            df.groupBy("game_id").agg(F.count("*"), F.avg("rating")).write.format("noop").mode("overwrite").save()
            s = time.time() - t
            best = s if best is None else min(best, s)
        return best

    out = {"slice_rows": pq_df.count(),
           "slice_csv_bytes": dir_size(base / "slice_csv"),
           "slice_parquet_bytes": dir_size(base / "slice_parquet"),
           "slice_csv_agg_seconds": agg_seconds(csv_df),
           "slice_parquet_agg_seconds": agg_seconds(pq_df),
           "full_reviews_csv_bytes": stats["raw_reviews_csv_bytes"],
           "full_reviews_parquet_bytes": stats["reviews_parquet_bytes"]}
    shutil.rmtree(base, ignore_errors=True)
    return out
