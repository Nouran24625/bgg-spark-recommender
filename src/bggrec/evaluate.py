"""One evaluator for all models: RMSE, MAE, coverage, Precision@K, Recall@K, NDCG@K (per-user, own code)."""

from __future__ import annotations

import time

import pandas as pd
from pyspark import StorageLevel
from pyspark.sql import functions as F

MEM_DISK = StorageLevel.MEMORY_AND_DISK


class Evaluator:
    """Same test pairs, same users, same relevance rule for every model.

    * RMSE / MAE on the test ratings of the evaluation users. Pairs a model cannot score itself get the
      popularity prediction, so all models are judged on the same pairs; `coverage` = share scored by the model.
    * Ranking: relevant = test rating >= rel_threshold. Users with no relevant test game are left out of the
      ranking metrics (kept in RMSE/MAE) and counted in `n_left_out`.
    """

    def __init__(self, test_eval, eval_df, pop_model, n_items: int, rel_threshold: float, k: int):
        self.k, self.n_items, self.eval_df = k, n_items, eval_df
        self.eval_pairs = test_eval.select("uid", "gid", "rating")
        self.pop_pred = (pop_model.predict(self.eval_pairs).withColumnRenamed("prediction", "pop_pred")
                                  .persist(MEM_DISK))
        self.pop_pred.count()
        self.relevant = (test_eval.filter(F.col("rating") >= rel_threshold).select("uid", "gid")
                                  .distinct().persist(MEM_DISK))
        self.rel_users = self.relevant.groupBy("uid").agg(F.count("*").alias("nrel")).persist(MEM_DISK)
        self.n_rank_users = self.rel_users.count()
        self.n_eval_users = eval_df.count()
        self.n_left_out = self.n_eval_users - self.n_rank_users
        self.idcg = F.expr(f"aggregate(sequence(1, least(nrel, {k})), cast(0 as double), "
                           f"(acc, i) -> acc + 1.0 / log2(i + 1.0))")
        self.results, self.recs = [], {}

    def rating_metrics(self, model):
        pred = model.predict(self.eval_pairs.select("uid", "gid")).select("uid", "gid", F.col("prediction").alias("model_pred"))
        j = (self.eval_pairs.join(pred, ["uid", "gid"], "left").join(self.pop_pred, ["uid", "gid"], "left")
                            .withColumn("final", F.coalesce(F.col("model_pred"), F.col("pop_pred"))))
        err = F.col("final") - F.col("rating")
        r = j.agg(F.sqrt(F.avg(err * err)).alias("rmse"), F.avg(F.abs(err)).alias("mae"),
                  F.avg(F.col("model_pred").isNotNull().cast("double")).alias("coverage")).first()
        return float(r["rmse"]), float(r["mae"]), float(r["coverage"])

    def ranking_metrics(self, recs):
        k = self.k
        hits = (recs.join(self.relevant, ["uid", "gid"]).groupBy("uid")
                    .agg(F.count("*").alias("hits"), F.sum(1.0 / F.log2(F.col("rank") + 1.0)).alias("dcg")))
        per_user = (self.rel_users.join(hits, "uid", "left").na.fill(0, ["hits", "dcg"])
                    .withColumn("precision", F.col("hits") / k)
                    .withColumn("recall", F.col("hits") / F.col("nrel"))
                    .withColumn("ndcg", F.col("dcg") / self.idcg))
        r = per_user.agg(F.avg("precision").alias("p"), F.avg("recall").alias("r"), F.avg("ndcg").alias("n")).first()
        cat_cov = recs.select("gid").distinct().count() / self.n_items
        return float(r["p"]), float(r["r"]), float(r["n"]), cat_cov

    def evaluate(self, model, fit_seconds: float) -> dict:
        """Score one model, keep its top-k lists in self.recs[name], append a row to self.results."""
        t = time.time()
        rmse, mae, coverage = self.rating_metrics(model)
        recs = model.recommend(self.eval_df, self.k).persist(MEM_DISK)
        recs.count()
        p, r, n, cat_cov = self.ranking_metrics(recs)
        self.recs[model.name] = recs
        row = {"model": model.name, "rmse": rmse, "mae": mae, "coverage": coverage,
               "precision_at_10": p, "recall_at_10": r, "ndcg_at_10": n, "catalog_coverage_at_10": cat_cov,
               "ranked_users": self.n_rank_users, "users_left_out": self.n_left_out,
               "fit_seconds": fit_seconds, "eval_seconds": time.time() - t}
        self.results.append(row)
        return row

    def table(self) -> pd.DataFrame:
        return pd.DataFrame(self.results)
