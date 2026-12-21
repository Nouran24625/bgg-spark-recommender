"""Load config.yaml and derive every path the pipeline uses."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "config.yaml"


@dataclass(frozen=True)
class Paths:
    data_root: Path      # shared Drive folder (survives a Colab disconnect)
    raw_dir: Path        # Drive: raw CSVs, uploaded by hand
    parquet_dir: Path    # Drive: every intermediate table
    results_dir: Path    # Drive: predictions, recs, metrics
    local_root: Path     # VM disk (fast, lost on disconnect)
    local_raw_dir: Path  # VM disk: per-session copy of the raw CSVs
    reviews_csv: str
    games_csv: str

    @property
    def raw_files(self) -> dict[str, Path]:
        return {"reviews": self.raw_dir / self.reviews_csv, "games": self.raw_dir / self.games_csv}

    @property
    def local_raw_files(self) -> dict[str, Path]:
        return {"reviews": self.local_raw_dir / self.reviews_csv, "games": self.local_raw_dir / self.games_csv}


def load_config(path: str | os.PathLike | None = None) -> dict[str, Any]:
    """Read config.yaml. Env vars BGG_DATA_ROOT / BGG_LOCAL_ROOT override the two roots."""
    with open(path or DEFAULT_CONFIG) as f:
        cfg = yaml.safe_load(f)
    if os.environ.get("BGG_DATA_ROOT"):
        cfg["data_root"] = os.environ["BGG_DATA_ROOT"]
    if os.environ.get("BGG_LOCAL_ROOT"):
        cfg["local_root"] = os.environ["BGG_LOCAL_ROOT"]
    return cfg


def get_paths(cfg: dict[str, Any]) -> Paths:
    data_root = Path(cfg["data_root"])
    local_root = Path(cfg["local_root"])
    return Paths(
        data_root=data_root,
        raw_dir=data_root / "raw",
        parquet_dir=data_root / "parquet",
        results_dir=data_root / "results",
        local_root=local_root,
        local_raw_dir=local_root / "raw",
        reviews_csv=cfg["raw"]["reviews_csv"],
        games_csv=cfg["raw"]["games_csv"],
    )
