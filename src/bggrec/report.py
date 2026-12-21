"""Helpers that turn Spark results into small pandas tables for display in the notebook."""

from __future__ import annotations

import pandas as pd
from pyspark.sql import DataFrame, functions as F
from pyspark.sql.types import ArrayType


def peek(df: DataFrame, n: int = 5, max_items: int = 4, max_chars: int = 40) -> pd.DataFrame:
    """First n rows as pandas; array columns shortened to a few items, long text truncated."""
    arrays = [f.name for f in df.schema.fields if isinstance(f.dataType, ArrayType)]
    pdf = df.limit(n).toPandas()
    for c in arrays:
        pdf[c] = pdf[c].apply(lambda a: ", ".join(list(a)[:max_items]) + (" ..." if len(a) > max_items else ""))
    for c in pdf.columns:
        if pdf[c].dtype == object:
            pdf[c] = pdf[c].apply(lambda v: v if not isinstance(v, str) or len(v) <= max_chars else v[:max_chars] + "...")
    return pdf


def ingest_counts(stats: dict) -> pd.DataFrame:
    rows = [("reviews rows read from the CSV", stats["reviews_rows"]),
            ("  of which malformed (flagged, excluded from cleaning)", stats["reviews_malformed"]),
            ("games rows, all types", stats["games_rows"]),
            ("  boardgame rows kept", stats["boardgame_rows"]),
            ("  non-boardgame (expansion etc.) rows dropped", stats["non_boardgame_rows"]),
            ("ratings that belonged to those dropped rows", stats["ratings_on_non_boardgames"]),
            ("ratings on game ids missing from the games file", stats["ratings_with_unknown_game"])]
    return pd.DataFrame(rows, columns=["what", "count"])


def show_recs(recs: DataFrame, names: DataFrame, user_map: DataFrame, uids, relevant: DataFrame) -> pd.DataFrame:
    """Top-k lists of the given users with game names; a check mark if the user rated the game >= threshold in test."""
    hit = relevant.withColumn("liked later", F.lit("yes"))
    out = (recs.filter(F.col("uid").isin([int(u) for u in uids]))
               .join(user_map, "uid").join(names, "gid").join(hit, ["uid", "gid"], "left")
               .select("user", "rank", F.col("name").alias("game"), F.col("yearpublished").alias("year"),
                       F.round(F.col("score"), 3).alias("score"), F.coalesce(F.col("liked later"), F.lit("")).alias("liked later"))
               .orderBy("user", "rank").toPandas())
    out["year"] = out["year"].astype("Int64")
    return out


def find_game(names: DataFrame, tr: DataFrame, title: str = "catan"):
    """(gid, name) of a game by exact lower-case title; falls back to the most-rated game."""
    hit = names.filter(F.lower(F.col("name")) == title.lower()).select("gid", "name").first()
    if hit is not None:
        return int(hit["gid"]), hit["name"]
    top = tr.groupBy("gid").count().orderBy(F.desc("count")).first()
    return int(top["gid"]), names.filter(F.col("gid") == int(top["gid"])).first()["name"]


def similar_games(sim: DataFrame, gid: int, names: DataFrame, n: int = 5) -> pd.DataFrame:
    nm = names.select(F.col("gid").alias("nbr"), F.col("name").alias("similar game"), F.col("yearpublished").alias("year"))
    out = (sim.filter(F.col("gid") == gid).join(nm, "nbr").orderBy(F.desc("sim")).limit(n)
              .select("similar game", "year", F.round(F.col("sim"), 3).alias("similarity")).toPandas())
    out["year"] = out["year"].astype("Int64")
    return out


LOWER_BETTER = ["rmse", "mae", "fit_seconds"]
HIGHER_BETTER = ["coverage", "precision_at_10", "recall_at_10", "ndcg_at_10", "catalog_coverage_at_10"]


def style_comparison(df: pd.DataFrame):
    """The metrics table with the best value of every column in bold."""
    def bold_best(col):
        best = col.min() if col.name in LOWER_BETTER else col.max()
        return ["font-weight: bold" if v == best else "" for v in col]
    fmt = {c: "{:.4f}" for c in ["rmse", "mae"] + HIGHER_BETTER}
    fmt["fit_seconds"] = "{:.0f}"
    return df.style.apply(bold_best, subset=LOWER_BETTER + HIGHER_BETTER).format(fmt).hide(axis="index")


def winners(comparison: pd.DataFrame) -> pd.DataFrame:
    """Which model is best on each metric, with its value and the runner-up."""
    rows = []
    for metric in ["rmse", "mae"] + HIGHER_BETTER:
        asc = metric in ("rmse", "mae")
        s = comparison.sort_values(metric, ascending=asc).reset_index(drop=True)
        rows.append({"metric": metric, "best model": s.loc[0, "label"], "value": round(float(s.loc[0, metric]), 4),
                     "runner-up": s.loc[1, "label"], "runner-up value": round(float(s.loc[1, metric]), 4),
                     "better when": "lower" if asc else "higher"})
    return pd.DataFrame(rows)


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"
