# Design decisions

These decisions settle points that PLAN1.md left open. Values that can be tuned live in `config.yaml`.

| # | Topic | Decision | Phase |
|---|---|---|---|
| 1 | Reading the reviews CSV | Read it **once** with `multiLine=True` and `escape='"'` to make Parquet. After that, only Parquet is used. Report the row count and the number of malformed rows. | P1 |
| 2 | Item CF | The **main** CF model is DataFrame-based (self-join, support ≥ 25, shrinkage, top 50 neighbours). `RowMatrix.columnSimilarities` (DIMSUM) is used **only as a comparison** and is flagged as RDD-based in the notebook. | P3 |
| 3 | ALS tuning | A **manual grid loop** on `valid.parquet` (rank × regParam), not `TrainValidationSplit`, followed by a refit on the full train set. | P3 |
| 4 | Ranking metrics | Our **own per-user** NDCG@10, Precision@10 and Recall@10, so the bootstrap (1,000 resamples) can use per-user scores. | P4 |
| 5 | Users with no relevant test game | Users with no test rating ≥ 8 are **left out of the ranking metrics** but kept in RMSE and MAE. Report how many were left out. | P4 |
| 6 | Duplicate (user, game) pairs | If there is no timestamp, **average** the user's ratings for that game. Report the number of duplicates. | P2 |
| 7 | Remaining parameters | Content-based rating prediction uses the **k = 20** most similar games the user rated. The ALS partition test uses **8, 16, 32 and 64** shuffle partitions. | P3, P5 |
| 8 | Cloning in Colab | The repo is **public**: the notebook clones it over plain HTTPS, with no token. | P0 |
