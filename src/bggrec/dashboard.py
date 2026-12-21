"""Files the Streamlit dashboard reads: top-10 lists, game metadata, user history."""

from __future__ import annotations

from pyspark.sql import Window, functions as F


def write_dashboard_files(store, dash_dir, games, game_map, user_map, recs_by_model: dict, order,
                          train, test_eval, eval_df, rel_threshold: float, seed: int):
    """Writes recs_top10, games_meta and user_history (Parquet, local then Drive). Returns recs_top10."""
    meta = (games.join(game_map, games["id"] == game_map["game_id"])
                 .select("gid", "game_id", "name", F.col("yearpublished").alias("year"), "categories", "mechanics",
                         F.col("average").alias("avg_rating"), "usersrated", "thumbnail"))
    store.save(meta.drop("gid"), "games_meta", parts=1, drive_dir=dash_dir)

    names = meta.select("gid", "game_id", "name")
    recs_all = None
    for m in order:
        r = recs_by_model[m].select(F.lit(m).alias("model"), "uid", "gid", "rank", F.col("score").cast("double").alias("score"))
        recs_all = r if recs_all is None else recs_all.unionByName(r)
    recs_out = (recs_all.join(user_map, "uid").join(names, "gid").select("model", "user", "rank", "game_id", "name", "score"))
    recs_out = store.save(recs_out, "recs_top10", parts=1, drive_dir=dash_dir)

    w = Window.partitionBy("uid").orderBy(F.desc("rating"), F.rand(seed))
    top_train = (train.select("uid", "gid", "rating").join(F.broadcast(eval_df), "uid")
                      .withColumn("rk", F.row_number().over(w)).filter(F.col("rk") <= 10)
                      .select("uid", "gid", "rating", F.lit("train_top").alias("kind")))
    liked_test = (test_eval.filter(F.col("rating") >= rel_threshold)
                           .select("uid", "gid", "rating", F.lit("test_liked").alias("kind")))
    history = (top_train.unionByName(liked_test).join(user_map, "uid").join(names, "gid")
                        .select("user", "kind", "game_id", "name", "rating"))
    store.save(history, "user_history", parts=1, drive_dir=dash_dir)
    return recs_out
