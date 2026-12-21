"""Parquet storage: write to the fast VM disk, copy to Google Drive, read back."""

from __future__ import annotations

import shutil
import time
from pathlib import Path

from pyspark.sql import DataFrame, SparkSession

from .config import Paths


class Store:
    def __init__(self, spark: SparkSession, paths: Paths):
        self.spark, self.paths = spark, paths
        self.local = paths.local_root / "parquet"
        self.local.mkdir(parents=True, exist_ok=True)

    def write_local(self, df: DataFrame, name: str, parts: int | None = None):
        """Write a Parquet table to the VM disk. Returns (path, seconds of the Spark write)."""
        path = self.local / f"{name}.parquet"
        if parts:
            df = df.repartition(parts)
        t = time.time()
        df.write.mode("overwrite").parquet(str(path))
        return path, time.time() - t

    def to_drive(self, name: str, drive_dir=None) -> None:
        """Copy a local Parquet table to Drive so it survives a Colab disconnect."""
        drive_dir = Path(drive_dir or self.paths.parquet_dir)
        drive_dir.mkdir(parents=True, exist_ok=True)
        src, dst = self.local / f"{name}.parquet", drive_dir / f"{name}.parquet"
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst, ignore=shutil.ignore_patterns(".*.crc"))

    def save(self, df: DataFrame, name: str, parts: int | None = None, drive_dir=None) -> DataFrame:
        """Write Parquet locally, copy to Drive, return a DataFrame that reads the saved copy."""
        path, _ = self.write_local(df, name, parts)
        self.to_drive(name, drive_dir)
        return self.spark.read.parquet(str(path))

    def have(self, name: str) -> bool:
        return (self.local / f"{name}.parquet").exists() or (self.paths.parquet_dir / f"{name}.parquet").exists()

    def load(self, name: str) -> DataFrame:
        local, drive = self.local / f"{name}.parquet", self.paths.parquet_dir / f"{name}.parquet"
        if not local.exists():
            if not drive.exists():
                raise FileNotFoundError(f"{name}.parquet not found locally or on Drive; run the earlier stage first.")
            shutil.copytree(drive, local)
        return self.spark.read.parquet(str(local))

    def save_small(self, pdf, name: str) -> None:
        """Small result table: CSV via pandas, Parquet via Spark, both in results/."""
        pdf.to_csv(self.paths.results_dir / f"{name}.csv", index=False)
        self.save(self.spark.createDataFrame(pdf), name, parts=1, drive_dir=self.paths.results_dir)
