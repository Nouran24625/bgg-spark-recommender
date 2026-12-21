"""Phase P0 helpers: Colab/Drive setup, raw-file checks, staging CSVs to local disk."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from pyspark.sql import DataFrame, SparkSession

from .config import Paths

SETUP_HELP = """\
One-time manual setup (see PLAN P0):
  1. Download bgg-26m-reviews.csv and games_detailed_info2025.csv from the Kaggle
     dataset jvanelteren/boardgamegeek-reviews (unzip if needed).
  2. Upload both to Google Drive: My Drive/bgg/raw/
  3. Shereen: add a shortcut to the shared 'bgg' folder in your My Drive root
     (Shared with me > right-click bgg > Organise > Add shortcut).
If you switched to bgg-19m-reviews.csv, change raw.reviews_csv in config.yaml."""


def in_colab() -> bool:
    try:
        import google.colab  # noqa: F401
    except ImportError:
        return False
    return True


def java_version() -> str:
    """Return `java -version` output; raise a clear error if Java is missing."""
    try:
        out = subprocess.run(["java", "-version"], capture_output=True, text=True, check=True)
    except FileNotFoundError as e:
        raise RuntimeError("Java not found. Spark 3.5 needs Java 8, 11 or 17.") from e
    return (out.stderr or out.stdout).strip()


def mount_drive(mount_point: str = "/content/drive") -> None:
    """Mount Google Drive in Colab. No-op outside Colab or if already mounted."""
    if not in_colab():
        print("Not in Colab: skipping Drive mount (using data_root from config / BGG_DATA_ROOT).")
        return
    from google.colab import drive

    drive.mount(mount_point)


def check_raw_files(paths: Paths) -> dict[str, Path]:
    """Fail early, with setup instructions, if a raw CSV is missing on Drive."""
    if not paths.data_root.exists():
        raise FileNotFoundError(
            f"Data folder not found: {paths.data_root}\n"
            "Is Drive mounted, and does My Drive/bgg exist (or a shortcut to it)?\n\n" + SETUP_HELP
        )
    missing = [str(p) for p in paths.raw_files.values() if not p.is_file()]
    if missing:
        found = sorted(p.name for p in paths.raw_dir.glob("*")) if paths.raw_dir.exists() else []
        raise FileNotFoundError(
            "Missing raw file(s):\n  " + "\n  ".join(missing)
            + f"\nFiles currently in {paths.raw_dir}: {found or 'none (folder missing or empty)'}\n\n"
            + SETUP_HELP
        )
    return dict(paths.raw_files)


def ensure_output_dirs(paths: Paths) -> None:
    """Create parquet/ and results/ on Drive, and the local raw dir on the VM."""
    for d in (paths.parquet_dir, paths.results_dir, paths.local_raw_dir):
        d.mkdir(parents=True, exist_ok=True)


def stage_raw_to_local(paths: Paths) -> dict[str, Path]:
    """Copy raw CSVs Drive -> VM disk once per session (skip if same size already there).

    Spark reads the local copy: reading straight from the Drive FUSE mount is much slower.
    """
    out = {}
    for name, src in check_raw_files(paths).items():
        dst = paths.local_raw_files[name]
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.is_file() and dst.stat().st_size == src.stat().st_size:
            print(f"[skip] {dst} already staged ({human_size(dst.stat().st_size)})")
        else:
            print(f"[copy] {src} -> {dst} ({human_size(src.stat().st_size)}) ...", flush=True)
            shutil.copyfile(src, dst)
        out[name] = dst
    return out


def human_size(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def peek_csv(spark: SparkSession, path: str | Path, n: int = 5) -> DataFrame:
    """Read a raw CSV with the quoting options the BGG files need, all columns as strings.

    multiLine + escape='"' handle descriptions/comments that contain commas, quotes and
    newlines. No schema inference here: P0 only confirms the real column names.
    """
    df = (
        spark.read.option("header", True)
        .option("multiLine", True)
        .option("quote", '"')
        .option("escape", '"')
        .option("inferSchema", False)
        .csv(str(path))
    )
    print(f"== {Path(path).name}: {len(df.columns)} columns ==")
    print(df.columns)
    df.printSchema()
    df.show(n, truncate=40, vertical=len(df.columns) > 8)
    return df
