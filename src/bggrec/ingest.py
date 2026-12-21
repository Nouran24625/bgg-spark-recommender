"""P1: raw CSV -> typed Parquet (reviews and games)."""

from __future__ import annotations

import re

from pyspark import StorageLevel
from pyspark.sql import Column, DataFrame, SparkSession, functions as F
from pyspark.sql.types import StringType, StructField, StructType

from .util import dir_size

MEM_DISK = StorageLevel.MEMORY_AND_DISK

# ---- list parsing: items are quoted with ' or " (Python repr), with backslash escapes
SQ, DQ = "'", '"'
ITEM_RE = SQ + r"(?:[^'\\]|\\.)*" + SQ + "|" + DQ + r'(?:[^"\\]|\\.)*' + DQ
STRIP_QUOTES = r"(?s)^.(.*).$"
UNESCAPE = r"\\(['" + DQ + r"\\])"

LIST_COLS = {"alternate": "alternate_names", "boardgamecategory": "categories", "boardgamemechanic": "mechanics",
             "boardgamefamily": "families", "boardgameexpansion": "expansions", "boardgameaccessory": "accessories",
             "boardgamecompilation": "compilations", "boardgameimplementation": "implementations",
             "boardgameintegration": "integrations", "boardgamedesigner": "designers",
             "boardgameartist": "artists", "boardgamepublisher": "publishers"}
INT_COLS = ["id", "yearpublished", "minplayers", "maxplayers", "playingtime", "minplaytime", "maxplaytime",
            "minage", "usersrated", "owned", "trading", "wanting", "wishing", "numcomments", "numweights"]
DBL_COLS = ["average", "bayesaverage", "stddev", "averageweight"]

# idx is the leftover pandas index column (_c0); _corrupt_record collects rows that do not parse
REVIEW_COLS = ["idx", "user", "rating", "comment", "ID", "name", "_corrupt_record"]
REVIEWS_SCHEMA = StructType([StructField(c, StringType(), True) for c in REVIEW_COLS])


def parse_list(col: Column) -> Column:
    """Column holding text like ['A', "B's"] -> array<string>. Null / unparsable -> empty array."""
    items = F.regexp_extract_all(col, F.lit(ITEM_RE), F.lit(0))
    cleaned = F.transform(items, lambda x: F.regexp_replace(F.regexp_replace(x, STRIP_QUOTES, "$1"), UNESCAPE, "$1"))
    return F.coalesce(cleaned, F.array().cast("array<string>"))


def snake(c: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", c.lower().replace("'", "")).strip("_")


def read_csv(spark: SparkSession, path, schema=None) -> DataFrame:
    """The reviews have commas, quotes and line breaks inside comments: multiLine + escape='"'."""
    r = (spark.read.option("header", True).option("multiLine", True)
         .option("quote", '"').option("escape", '"').option("mode", "PERMISSIVE"))
    if schema is not None:
        r = r.schema(schema).option("columnNameOfCorruptRecord", "_corrupt_record")
    return r.csv(str(path))


def type_reviews(raw: DataFrame) -> DataFrame:
    """user, rating (double), game_id (int), has_comment, malformed. Drops the index and the comment text."""
    return (raw.withColumn("rating_d", F.col("rating").cast("double"))
               .withColumn("gid_i", F.col("ID").cast("int"))
               .select("user",
                       F.col("rating_d").alias("rating"),
                       F.col("gid_i").alias("game_id"),
                       (F.length(F.coalesce(F.col("comment"), F.lit(""))) > 0).alias("has_comment"),
                       (F.col("_corrupt_record").isNotNull() | F.col("user").isNull()
                        | F.col("rating_d").isNull() | F.col("gid_i").isNull()).alias("malformed")))


def type_games(g_raw: DataFrame) -> DataFrame:
    """Drop _c0, median and suggested_*; parse list columns; cast numbers; snake_case the rank columns."""
    drop = {"_c0", "median"} | {c for c in g_raw.columns if c.startswith("suggested_")}
    sel = []
    for c in g_raw.columns:
        if c in drop:
            continue
        col = F.col(f"`{c}`")
        if c in LIST_COLS:
            sel.append(parse_list(col).alias(LIST_COLS[c]))
        elif c in INT_COLS:
            sel.append(col.cast("double").cast("int").alias(c))
        elif c in DBL_COLS or c.endswith(" Rank"):
            sel.append(col.cast("double").alias(snake(c)))
        else:
            sel.append(col.alias(snake(c)))
    return g_raw.select(*sel)


def run_ingest(spark: SparkSession, store, local_raw: dict) -> dict:
    """Both CSVs -> Parquet (local disk, then Drive). Returns the stats dict used by the ingest report."""
    stats = {"raw_reviews_csv_bytes": local_raw["reviews"].stat().st_size,
             "raw_games_csv_bytes": local_raw["games"].stat().st_size}

    # reviews: one multiLine pass, 64 Parquet files
    rv = type_reviews(read_csv(spark, local_raw["reviews"], REVIEWS_SCHEMA))
    path, secs = store.write_local(rv, "reviews_raw", parts=64)
    stats["csv_to_parquet_seconds"] = secs
    store.to_drive("reviews_raw")
    stats["reviews_parquet_bytes"] = dir_size(path)

    # games: all types first, so we can report what the boardgame filter drops
    games_all = (type_games(read_csv(spark, local_raw["games"])).filter(F.col("id").isNotNull())
                 .dropDuplicates(["id"]).persist(MEM_DISK))
    stats["games_rows"] = games_all.count()
    stats["type_counts"] = {str(r["type"]): int(r["count"]) for r in games_all.groupBy("type").count().collect()}
    is_bg = F.coalesce(F.col("type"), F.lit("")) == "boardgame"
    stats["boardgame_rows"] = games_all.filter(is_bg).count()
    stats["non_boardgame_rows"] = stats["games_rows"] - stats["boardgame_rows"]
    store.save(games_all.filter(is_bg), "games", parts=1)

    # what the boardgame filter drops from the reviews
    reviews = spark.read.parquet(str(path))
    other_ids = games_all.filter(~is_bg).select(F.col("id").alias("game_id"))
    all_ids = games_all.select(F.col("id").alias("game_id"))
    stats["reviews_rows"] = reviews.count()
    stats["reviews_malformed"] = reviews.filter("malformed").count()
    stats["ratings_on_non_boardgames"] = reviews.join(F.broadcast(other_ids), "game_id").count()
    stats["ratings_with_unknown_game"] = (reviews.join(F.broadcast(all_ids), "game_id", "left_anti")
                                                 .filter(~F.col("malformed")).count())
    games_all.unpersist()
    return stats
