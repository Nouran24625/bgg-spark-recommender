"""The four recommenders, all DataFrame based.

Every model exposes the same two methods:
    predict(pairs)        DataFrame (uid, gid)  -> (uid, gid, prediction)
    recommend(users, k)   DataFrame (uid)       -> (uid, gid, score, rank), never a game the user rated in train
`users` is a DataFrame so many users are handled in one Spark job; for one user pass a one-row DataFrame.
"""

from __future__ import annotations

import math
import time

import pandas as pd
from pyspark import StorageLevel
from pyspark.sql import DataFrame, Window, functions as F

MEM_DISK = StorageLevel.MEMORY_AND_DISK


# ------------------------------------------------------------------ shared helpers
def top_k(df: DataFrame, k: int) -> DataFrame:
    """df: uid, gid, score -> best k per user with a rank column."""
    w = Window.partitionBy("uid").orderBy(F.desc("score"), F.asc("gid"))
    return df.withColumn("rank", F.row_number().over(w)).filter(F.col("rank") <= k).select("uid", "gid", "score", "rank")


def max_seen(seen: DataFrame, users: DataFrame) -> int:
    row = seen.join(F.broadcast(users.select("uid")), "uid").groupBy("uid").count().agg(F.max("count")).first()
    return int(row[0] or 0)


def top_neighbours(sym: DataFrame, top: int) -> DataFrame:
    """sym: (gid, nbr, sim) -> the `top` most similar neighbours per game, persisted."""
    w = Window.partitionBy("gid").orderBy(F.desc("sim"), F.asc("nbr"))
    out = sym.withColumn("rn", F.row_number().over(w)).filter(F.col("rn") <= top).select("gid", "nbr", "sim").persist(MEM_DISK)
    out.count()
    return out


# ------------------------------------------------------------------ 1. popularity
class Popularity:
    """Damped (Bayesian) mean: (n*mean + m*global_mean) / (n + m), m = median ratings per game.
    Rating prediction: global mean + regularised item bias + regularised user bias."""
    name = "popularity"
    LAMBDA = 10.0

    def __init__(self, seen: DataFrame):
        self.seen = seen

    def fit(self, tr: DataFrame) -> "Popularity":
        self.mu = float(tr.agg(F.avg("rating")).first()[0])
        item = tr.groupBy("gid").agg(F.count("*").alias("n"), F.avg("rating").alias("mean"))
        self.m = float(item.approxQuantile("n", [0.5], 0.01)[0])
        self.item = item.withColumn(
            "score", (F.col("n") * F.col("mean") + F.lit(self.m * self.mu)) / (F.col("n") + F.lit(self.m))).persist(MEM_DISK)
        self.bi = tr.groupBy("gid").agg(
            (F.sum(F.col("rating") - F.lit(self.mu)) / (F.count("*") + F.lit(self.LAMBDA))).alias("bi")).persist(MEM_DISK)
        self.bu = (tr.join(self.bi, "gid").groupBy("uid")
                     .agg((F.sum(F.col("rating") - F.lit(self.mu) - F.col("bi"))
                           / (F.count("*") + F.lit(self.LAMBDA))).alias("bu")).persist(MEM_DISK))
        self.item.count(); self.bi.count(); self.bu.count()
        return self

    def predict(self, pairs: DataFrame) -> DataFrame:
        p = pairs.select("uid", "gid").join(self.bi, "gid", "left").join(self.bu, "uid", "left")
        raw = F.lit(self.mu) + F.coalesce(F.col("bi"), F.lit(0.0)) + F.coalesce(F.col("bu"), F.lit(0.0))
        return p.select("uid", "gid", F.least(F.lit(10.0), F.greatest(F.lit(1.0), raw)).alias("prediction"))

    def recommend(self, users: DataFrame, k: int) -> DataFrame:
        n = k + max_seen(self.seen, users)
        cand = self.item.orderBy(F.desc("score"), F.asc("gid")).limit(n).select("gid", "score")
        unseen = users.select("uid").crossJoin(cand).join(self.seen, ["uid", "gid"], "left_anti")
        return top_k(unseen, k)


# ------------------------------------------------------------------ 2 + 4. item-item models (CF and content)
def predict_from_neighbours(pairs, sim, tc, k, centered):
    """sim: (gid, nbr, sim). tc: (uid, gid, rating, umean, c). Only pairs with >= 1 usable neighbour come back.
    centered=True : user_mean + sum(sim * centred rating) / sum(|sim|)   (item-based CF)
    centered=False: sum(sim * rating) / sum(sim)                         (content-based)"""
    rated = tc.select("uid", F.col("gid").alias("nbr"), "rating", "umean", "c")
    j = pairs.select("uid", "gid").join(sim, "gid").join(rated, ["uid", "nbr"])
    w = Window.partitionBy("uid", "gid").orderBy(F.desc("sim"), F.asc("nbr"))
    j = j.withColumn("r", F.row_number().over(w)).filter(F.col("r") <= k)
    if centered:
        agg = j.groupBy("uid", "gid").agg(
            (F.first("umean") + F.sum(F.col("sim") * F.col("c")) / F.sum(F.abs(F.col("sim")))).alias("p"))
    else:
        agg = j.groupBy("uid", "gid").agg((F.sum(F.col("sim") * F.col("rating")) / F.sum(F.col("sim"))).alias("p"))
    return agg.select("uid", "gid", F.least(F.lit(10.0), F.greatest(F.lit(1.0), F.col("p"))).alias("prediction"))


def recommend_from_neighbours(users, sim, tc, seen, k, n_seeds, seed):
    """Seeds = the user's best-liked games (rating above their own mean); candidates = the seeds' neighbours."""
    w = Window.partitionBy("uid").orderBy(F.desc("c"), F.rand(seed))
    s = (tc.join(F.broadcast(users.select("uid")), "uid").filter(F.col("c") > 0)
           .withColumn("rs", F.row_number().over(w)).filter(F.col("rs") <= n_seeds)
           .select("uid", F.col("gid").alias("seed"), F.col("c").alias("wt")))
    cand = s.join(sim, F.col("seed") == F.col("gid"))
    sc = cand.groupBy("uid", F.col("nbr").alias("gid")).agg(F.sum(F.col("wt") * F.col("sim")).alias("score"))
    return top_k(sc.join(seen, ["uid", "gid"], "left_anti"), k)


class NeighbourModel:
    """Item-item model: a similarity table plus the shared predict / recommend logic."""

    def __init__(self, name, sim, k_predict, centered, train_c, seen, n_seeds, seed):
        self.name, self.sim, self.k_predict, self.centered = name, sim, k_predict, centered
        self.train_c, self.seen, self.n_seeds, self.seed = train_c, seen, n_seeds, seed

    def predict(self, pairs):
        return predict_from_neighbours(pairs, self.sim, self.train_c, self.k_predict, self.centered)

    def recommend(self, users, k):
        return recommend_from_neighbours(users, self.sim, self.train_c, self.seen, k, self.n_seeds, self.seed)


def fit_item_cf(train_c, user_cap, min_support, shrink, top, seed):
    """Exact adjusted-cosine similarities by a self-join on user (DataFrames).
    Built from at most `user_cap` random ratings per user; pairs need >= min_support co-raters;
    sim * n / (n + shrink); the `top` most similar positive neighbours per game are kept."""
    w = Window.partitionBy("uid").orderBy(F.rand(seed))
    capped = (train_c.withColumn("rn", F.row_number().over(w)).filter(F.col("rn") <= user_cap)
                     .select("uid", "gid", "c").persist(MEM_DISK))
    print(f"  ratings used for similarities: {capped.count():,} (cap {user_cap} per user)")
    norms = capped.groupBy("gid").agg(F.sqrt(F.sum(F.col("c") * F.col("c"))).alias("norm")).persist(MEM_DISK)
    a = capped.select("uid", F.col("gid").alias("g1"), F.col("c").alias("c1"))
    b = capped.select("uid", F.col("gid").alias("g2"), F.col("c").alias("c2"))
    co = (a.join(b, "uid").filter(F.col("g1") < F.col("g2"))
            .groupBy("g1", "g2").agg(F.sum(F.col("c1") * F.col("c2")).alias("dot"), F.count("*").alias("n"))
            .filter(F.col("n") >= min_support))
    n1 = norms.select(F.col("gid").alias("g1"), F.col("norm").alias("norm1"))
    n2 = norms.select(F.col("gid").alias("g2"), F.col("norm").alias("norm2"))
    sim = (co.join(n1, "g1").join(n2, "g2")
             .withColumn("sim", F.col("dot") / (F.col("norm1") * F.col("norm2")) * F.col("n") / (F.col("n") + F.lit(float(shrink))))
             .filter(F.col("sim") > 0))
    sym = (sim.select(F.col("g1").alias("gid"), F.col("g2").alias("nbr"), "sim")
              .union(sim.select(F.col("g2").alias("gid"), F.col("g1").alias("nbr"), "sim")))
    return top_neighbours(sym, top)


# ------------------------------------------------------------------ 3. ALS
def make_als(rank, reg, iters, seed):
    from pyspark.ml.recommendation import ALS
    return ALS(userCol="uid", itemCol="gid", ratingCol="rating", rank=rank, regParam=reg, maxIter=iters,
               coldStartStrategy="drop", nonnegative=False, seed=seed, checkpointInterval=10)


class ALSRec:
    """recommend() asks ALS for k + min(most games any of the users rated, max_candidates) games per user and
    removes the ones already rated. The cap keeps the list small when a few users have rated thousands of
    games; such a user can then get fewer than k recommendations."""
    name = "als"

    def __init__(self, model, seen, max_candidates: int = 1000):
        self.model, self.seen, self.max_candidates = model, seen, max_candidates

    def predict(self, pairs):
        return self.model.transform(pairs.select("uid", "gid")).select(
            "uid", "gid", F.col("prediction").cast("double").alias("prediction"))

    def recommend(self, users, k):
        n = k + min(max_seen(self.seen, users), self.max_candidates)
        recs = self.model.recommendForUserSubset(users.select("uid"), n)
        flat = (recs.select("uid", F.explode("recommendations").alias("rec"))
                    .select("uid", F.col("rec.gid").alias("gid"), F.col("rec.rating").cast("double").alias("score")))
        return top_k(flat.join(self.seen, ["uid", "gid"], "left_anti"), k)


def tune_als(train, valid, ranks, regs, iters, seed) -> pd.DataFrame:
    """Manual grid on the validation slice: fit on train minus the slice, score by validation RMSE."""
    from pyspark.ml.evaluation import RegressionEvaluator
    train_core = train.filter(~F.col("is_valid")).select("uid", "gid", "rating").persist(MEM_DISK)
    train_core.count()
    n_valid_all = valid.count()
    rmse_eval = RegressionEvaluator(metricName="rmse", labelCol="rating", predictionCol="prediction")
    rows = []
    for rank in ranks:
        for reg in regs:
            t = time.time()
            m = make_als(rank, reg, iters, seed).fit(train_core)
            pred = m.transform(valid).persist(MEM_DISK)
            n_scored = pred.count()
            rmse = rmse_eval.evaluate(pred)
            pred.unpersist()
            rows.append({"rank": rank, "regParam": reg, "valid_rmse": rmse,
                         "valid_coverage": n_scored / n_valid_all, "fit_seconds": time.time() - t})
            print(f"  rank={rank:>2} regParam={reg:<5} valid RMSE={rmse:.4f}  ({time.time() - t:.0f}s)")
    train_core.unpersist()
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ 4. content-based
def fit_content(games, game_map, top, max_dist, seed, lsh_tables=2, bucket_scale=0.5):
    """TF-IDF item vectors (description + tags repeated 3x), LSH candidate pairs, exact cosine for candidates.
    Fewer hash tables and a narrower bucket give fewer candidate pairs (faster) but can miss some neighbours."""
    from pyspark.ml.feature import (BucketedRandomProjectionLSH, CountVectorizer, IDF, Normalizer,
                                    RegexTokenizer, StopWordsRemover)
    items = (games.join(game_map, games["id"] == game_map["game_id"]).select("gid", "description", "categories", "mechanics"))
    text = F.lower(F.regexp_replace(F.regexp_replace(F.coalesce(F.col("description"), F.lit("")), r"<[^>]+>", " "), r"&[#a-zA-Z0-9]+;", " "))
    empty = F.array().cast("array<string>")

    def tag(c, prefix):
        return F.transform(F.coalesce(F.col(c), empty),
                           lambda x: F.concat(F.lit(prefix), F.regexp_replace(F.lower(x), "[^a-z0-9]+", "_")))

    d = items.withColumn("text", text)
    d = RegexTokenizer(inputCol="text", outputCol="raw_words", pattern="[a-z]+", gaps=False, minTokenLength=3).transform(d)
    d = StopWordsRemover(inputCol="raw_words", outputCol="words").transform(d)
    tags = F.concat(tag("categories", "cat_"), tag("mechanics", "mech_"))
    d = d.withColumn("tokens", F.concat(F.col("words"), tags, tags, tags)).select("gid", "tokens").persist(MEM_DISK)
    cv = CountVectorizer(inputCol="tokens", outputCol="tf", vocabSize=20000, minDF=5).fit(d)
    idf = IDF(inputCol="tf", outputCol="tfidf").fit(cv.transform(d))
    vec = Normalizer(inputCol="tfidf", outputCol="vec", p=2.0).transform(idf.transform(cv.transform(d))).select("gid", "vec")
    nnz = F.udf(lambda v: int(v.numNonzeros()), "int")
    vec = vec.filter(nnz(F.col("vec")) > 0).persist(MEM_DISK)     # an all-zero vector is not a unit vector
    n_items, dim = vec.count(), len(cv.vocabulary)
    print(f"  {n_items:,} games with a TF-IDF vector, vocabulary {dim:,} terms; LSH: {lsh_tables} hash tables, "
          f"bucket {bucket_scale} / sqrt(vocabulary)")

    lsh = BucketedRandomProjectionLSH(inputCol="vec", outputCol="hashes", numHashTables=lsh_tables,
                                      bucketLength=bucket_scale / math.sqrt(dim), seed=seed)
    joined = lsh.fit(vec).approxSimilarityJoin(vec, vec, max_dist, distCol="dist")
    nb = (joined.select(F.col("datasetA.gid").alias("gid"), F.col("datasetB.gid").alias("nbr"), F.col("dist"))
                .filter(F.col("gid") != F.col("nbr"))
                .withColumn("sim", 1.0 - F.col("dist") * F.col("dist") / 2.0).filter(F.col("sim") > 0)
                .select("gid", "nbr", "sim"))
    out = top_neighbours(nb, top)
    n_pairs, n_with = out.count(), out.select("gid").distinct().count()
    print(f"  LSH neighbour table: {n_pairs:,} pairs, {n_with:,} of {n_items:,} games have at least one neighbour "
          f"(all-pairs space: {n_items * (n_items - 1):,})")
    return out
