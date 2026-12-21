"""P2 helpers: the iterative k-core filter."""

from __future__ import annotations

from pyspark.sql import DataFrame, functions as F


def kcore(df: DataFrame, min_u: int, min_g: int):
    """Iterative k-core on (user, game_id, rating): drop users with < min_u ratings and games with
    < min_g ratings, repeat until nothing changes. Returns (DataFrame, log of (pass, ratings, users, games)).

    Each pass is materialised with localCheckpoint(), which cuts the query lineage: without it every pass
    carries the plans of all earlier passes, and later steps may recompute the whole chain."""
    cur = df.localCheckpoint()
    n, log, it = cur.count(), [], 0
    while True:
        it += 1
        ok_u = cur.groupBy("user").count().filter(F.col("count") >= min_u).select("user")
        ok_g = cur.groupBy("game_id").count().filter(F.col("count") >= min_g).select("game_id")
        nxt = cur.join(ok_u, "user").join(ok_g, "game_id").localCheckpoint()
        row = nxt.agg(F.count("*").alias("r"), F.countDistinct("user").alias("u"),
                      F.countDistinct("game_id").alias("g")).first()
        log.append((it, int(row["r"]), int(row["u"]), int(row["g"])))
        cur = nxt
        if int(row["r"]) == n:
            return cur, log
        n = int(row["r"])
