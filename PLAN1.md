# PLAN.md: BoardGameGeek recommender with Apache Spark (AID 411 Big Data)

Team: Nouran Ahmed Ahmed Ali Elshikh (320230066) and Shereen Mohamed (320230054)
Platform: Google Colab (free tier: about 12 GB RAM, 2 CPUs, about 100 GB disk), PySpark in local mode
Dataset: BoardGameGeek Reviews on Kaggle (`jvanelteren/boardgamegeek-reviews`)

This file is the plan for Claude Code (or any agent) to follow. Build one phase at a time and stop at each phase's check.

---

## 0. Rules from the brief (do not break these)

- All data processing in **PySpark DataFrames**. No pandas for processing. pandas is only allowed for turning a small, already-aggregated Spark result into a plot or a dashboard table (`.limit(n).toPandas()`).
- Store every intermediate table as **Parquet**.
- Four models on the **same train/test split**: popularity baseline, item-based collaborative filtering, Spark MLlib ALS, content-based (TF-IDF).
- Metrics on the same split for every model: **RMSE, MAE** (rating prediction) and **Precision@10, Recall@10, NDCG@10** (ranking). One comparison table.
- Performance analysis: processing time on **different data sizes**.
- Dashboard in **Streamlit**.
- GitHub repo with a clear README. **Both team members must have visible commits.**
- Everything must run end to end live in the lab discussion.
- Marks are deducted for projects that look like other teams'. Keep the design choices below; they are what makes this project ours.

## 1. Repository layout

```
bgg-spark-recommender/
├── README.md                     # how to run, results table, dashboard screenshot
├── requirements.txt              # pyspark, streamlit, plotly, matplotlib, pyyaml
├── config.yaml                   # paths, seeds, K, thresholds, sample fractions
├── src/bggrec/
│   ├── spark.py                  # SparkSession builder tuned for Colab
│   ├── ingest.py                 # CSV -> typed Parquet
│   ├── clean.py                  # cleaning, filtering, k-core
│   ├── split.py                  # one shared per-user 80/20 split
│   ├── features.py               # TF-IDF item vectors
│   ├── models/popularity.py
│   ├── models/item_cf.py
│   ├── models/als.py
│   ├── models/content.py
│   ├── evaluate.py               # one evaluator for all four models
│   └── scaling.py                # timing runs at different data sizes
├── notebooks/                    # Colab notebooks, one per phase, thin wrappers over src/
│   ├── 00_run_all.ipynb          # the live-demo notebook: raw data -> results table
│   ├── 01_ingest_eda.ipynb
│   ├── 02_models.ipynb
│   └── 03_evaluation_scaling.ipynb
├── dashboard/app.py              # Streamlit app, reads results Parquet
├── report/                       # figures and tables used in the printed report
└── tests/                        # small Spark tests on a toy DataFrame
```

Each notebook starts by cloning the repo, `pip install -e .`, mounting Google Drive, and building the SparkSession. Raw CSVs, Parquet and results live in the shared **Google Drive** folder `/content/drive/MyDrive/bgg/` (see P0), so a Colab disconnect does not lose work and both team members use the same data.

## 2. Phase P0: environment and data from Google Drive

The data is **not** downloaded with the Kaggle API. Nouran downloads the files once by hand and keeps them in a shared Google Drive folder; the notebooks only read from Drive.

One-time manual setup (done by hand, not by the agent):
1. On the Kaggle dataset page (Data Explorer), download two files: `bgg-26m-reviews.csv` and `games_detailed_info2025.csv` (110 MB). Unzip if Kaggle gives a `.zip`.
2. In Nouran's Google Drive, create `My Drive/bgg/raw/` and upload both CSVs there. The notebooks will also create `My Drive/bgg/parquet/` and `My Drive/bgg/results/`.
3. Share the `bgg` folder with Shereen as **Editor**. Shereen then opens "Shared with me", right-clicks `bgg`, chooses **Organise > Add shortcut**, and puts the shortcut in her **My Drive** root. That way the same path, `/content/drive/MyDrive/bgg`, works in both of your Colab sessions.

Notebook steps (what the agent builds):
1. Colab cell: install `pyspark==3.5.*`. Java is already on Colab; check `java -version`.
2. Mount Drive with `from google.colab import drive; drive.mount('/content/drive')`. All paths come from `config.yaml` with `data_root: /content/drive/MyDrive/bgg`.
3. Fail early with a clear message if `raw/bgg-26m-reviews.csv` or `raw/games_detailed_info2025.csv` is missing.
4. For speed, copy the two CSVs from Drive to local disk (`/content/data/raw/`) once per session and read them from there; write Parquet back to Drive so it survives a disconnect. Later phases read the Parquet from Drive (or a local copy of it).
5. SparkSession for Colab: `local[*]`, `spark.driver.memory=10g`, `spark.sql.shuffle.partitions=32`, `spark.serializer=KryoSerializer`, checkpoint dir on local disk (ALS needs it).
6. If the 26M file is too heavy for Colab RAM during later phases, download `bgg-19m-reviews.csv` instead, put it in the same `raw/` folder, change the file name in `config.yaml`, and say so in the report.

**Check:** print the first rows and schema of both CSVs (read with Spark, `header=True`, `multiLine=True`, `escape='"'` for the details file, whose descriptions contain commas and newlines). Confirm the real column names before writing any parsing code. Expected but unverified: reviews have user, rating, comment, game ID, name; details have id, primary name, description, yearpublished, min/max players, playing time, min age, boardgamecategory, boardgamemechanic, boardgamefamily, boardgamedesigner, average rating, users rated.

## 3. Phase P1: ingest to Parquet and EDA

- `ingest.py`: read CSVs with an explicit schema, cast `rating` to double, drop the unnamed index column, write `reviews_raw.parquet` (repartitioned to about 64 files) and `games_raw.parquet`.
- Log CSV vs Parquet size on disk and the time to count / aggregate on each. This is a slide: "why Parquet".
- Parse list columns in games (`boardgamecategory`, `boardgamemechanic`, etc. are stored as text like `['Strategy', 'Economic']`) with Spark string functions (`regexp_replace` + `split`), not Python `eval`.
- EDA, all in Spark, saved as figures in `report/figures/`:
  - rows, users, games, sparsity (1 - ratings / (users x games))
  - rating distribution (1 to 10; note decimals and the peaks at whole numbers)
  - ratings per user and per game (log-log long tail)
  - ratings over publication year, mean rating by category and mechanic
  - share of reviews that have a text comment

**Check:** the dataset has well over 1M records (state the exact count in the report), Parquet files exist on Drive, and every EDA figure is saved.

## 4. Phase P2: cleaning and the shared split

- Drop null/invalid ratings (outside 1 to 10), duplicate (user, game) pairs (keep the latest row if there is an order, otherwise the max), and games missing from the details table.
- **Iterative k-core filter**: keep users with at least 10 ratings and games with at least 20, repeated until stable. Report the counts before and after each pass. This keeps CF and ALS meaningful.
- Map `user` (string) and `game id` to dense integer indices with `StringIndexer` (ALS needs ints). Save the mapping tables.
- **Split** (`split.py`), done once and saved as `train.parquet` / `test.parquet`:
  per-user random 80/20 using a window `row_number()` over `rand(seed=42)` per user, so every user is in both sets. All four models read these two files.
- A further 10% of train is held out as `valid.parquet` for ALS tuning only.
- **Relevance for ranking metrics:** a test game is "relevant" if the user rated it **≥ 8**. Note this threshold in the report and show the effect of 7 vs 8 in one small table.

**Check:** train + test = cleaned total, no (user, game) pair is in both, every test user has at least one training rating.

## 5. Phase P3: the four models

All models expose the same two functions, so `evaluate.py` treats them the same:
`predict(pairs_df) -> (user, game, prediction)` and `recommend(users_df, k) -> (user, [game ids ranked])`, never recommending games the user already rated in train.

### 5.1 Popularity baseline
- Score each game with a **Bayesian (damped) mean**: `(n * mean + m * global_mean) / (n + m)`, with `m` = median ratings per game. Plain averages would rank games with 3 perfect ratings at the top.
- Rating prediction: baseline predictor `global_mean + user_bias + item_bias` (biases with regularisation, computed with Spark aggregations). This gives the baseline an honest RMSE.
- Recommendation: the same top-N list for everyone, minus games the user already rated.

### 5.2 Item-based collaborative filtering
- Mean-centre ratings per user (adjusted cosine).
- Similarities two ways, and compare their time and quality in the report:
  1. **Exact**: self-join on user restricted to co-rated pairs, with a minimum co-rating support (e.g. 25) and shrinkage `sim * n / (n + 50)`. Keep the top 50 neighbours per game with a window function.
  2. **Approximate (MLlib)**: `RowMatrix.columnSimilarities(threshold)` from `pyspark.mllib.linalg.distributed` (DIMSUM sampling; rows = users, columns = games, centred ratings as values), which is built for exactly this at scale.
- Prediction: `user_mean + Σ sim * centred_rating / Σ |sim|` over the user's rated neighbours (k = 30).
- Recommendation: score candidate games from the neighbours of the user's highest-rated games.

### 5.3 ALS (Spark MLlib)
- `ALS(userCol, itemCol, ratingCol, coldStartStrategy="drop", nonnegative=False, seed=42)` with checkpointing every 10 iterations.
- Tune `rank ∈ {16, 32, 64}`, `regParam ∈ {0.03, 0.05, 0.1}`, `maxIter=15` on `valid.parquet` with `TrainValidationSplit`, choose by validation RMSE, then refit on full train.
- Also report the best model's Precision/NDCG@10, since the RMSE-best setting is not always the ranking-best one.
- Recommendation: `recommendForUserSubset`, filtered against train.
- Extra figure: 2-D projection of item factors (PCA in Spark) coloured by main category, to show that ALS learned game types without seeing them.

### 5.4 Content-based (TF-IDF)
- Item document = description (cleaned of HTML entities) + categories + mechanics + families + designers, with the tag fields repeated or prefixed (e.g. `mech_worker_placement`) so they weigh more than free text.
- Spark ML pipeline: `RegexTokenizer` → `StopWordsRemover` → `CountVectorizer(vocabSize=20000, minDF=5)` → `IDF` → `Normalizer`.
- User profile = rating-weighted average of the TF-IDF vectors of games the user rated above their own mean.
- Candidate search at scale with **LSH** (`BucketedRandomProjectionLSH` on the normalised vectors, or `MinHashLSH` on the tag sets), the same idea as the course's Locality Sensitive Hashing lecture. Compare with brute-force cosine on a sample to show the speed/recall trade-off.
- Rating prediction: similarity-weighted average of the user's own ratings over the k most similar games they rated. This lets content-based get an RMSE too.

**Check per model:** it runs on the full training set without running out of memory, writes `predictions_<model>.parquet` and `recs_<model>.parquet`, and its fit time is logged.

## 6. Phase P4: evaluation (one evaluator for all)

- `evaluate.py` takes a model's prediction and recommendation Parquet files and returns one row of the results table.
- RMSE and MAE: `RegressionEvaluator` on the test pairs each model could score. Report the **coverage** (share of test pairs scored) next to it, so a model that skips hard pairs cannot look better than it is.
- Precision@10, Recall@10, NDCG@10: `RankingEvaluator` (Spark 3.x, metrics `precisionAtK`, `recallAtK`, `ndcgAtK`), using each user's relevant test games as the label list.
- Rank on the **same fixed sample of test users** for all models (e.g. 20,000 users, seed 42) if full ranking is too slow on Colab; say this in the report.
- Beyond accuracy (makes the comparison richer, which the brief rewards): catalogue coverage@10, average popularity of recommended games (novelty), and intra-list diversity by category.
- Significance: bootstrap the per-user NDCG@10 (1,000 resamples) and give a 95% confidence interval per model, so "ALS beats CF" is backed by more than one number.
- Output: `results/comparison.parquet` and a Markdown table for the README and report.

Write the "why the best model wins" paragraph from the numbers, for example: ALS shares information across all users through latent factors, so it copes better with sparsity than neighbour CF; content-based finds niche games but over-specialises (low diversity); popularity has high precision on head games but zero personalisation. Only keep claims the results support.

## 7. Phase P5: performance and scalability

- `scaling.py` reruns ingest + cleaning + split + each model's fit + evaluation on **10%, 25%, 50%, 100%** samples of the cleaned data (`sample(fraction, seed=42)`).
- Log wall-clock time per stage and per model, and the number of partitions. Also time ALS with 2 vs 4 vs 8 shuffle partitions settings to show tuning.
- Plots: time vs data size per model (log-log), and stage breakdown as a stacked bar.
- Show one `df.explain()` plan and one Spark UI screenshot (stages, shuffle size) in the report.

## 8. Phase P6: Streamlit dashboard

`dashboard/app.py` reads only small Parquet outputs (results, top lists, item metadata). Pages:
1. **Overview**: dataset size, sparsity, rating distribution, top categories.
2. **Model comparison**: the results table, bar charts per metric with confidence intervals, scalability chart.
3. **Recommendations explorer**: pick a user ID, see their top-rated games and the top 10 from each of the four models side by side, with category tags.
4. **Similar games**: pick a game, see its nearest neighbours by CF and by content, so the difference between the two is visible.

Run it in Colab with `streamlit run dashboard/app.py` behind a tunnel (e.g. `cloudflared`), or locally on a laptop for the discussion. Take screenshots for the report.

## 9. Report (printed hard copy), mapped to the brief

1. Introduction and problem statement
2. Dataset description: source, licence note (data belongs to BoardGameGeek, used under their terms for academic work), size before and after cleaning, columns
3. System architecture and pipeline diagram (CSV → Parquet → cleaning/k-core → split → 4 models → evaluator → results Parquet → dashboard)
4. Data preprocessing and EDA (figures from P1, k-core table from P2)
5. The four models and how each was implemented (one subsection each, with the key formula)
6. Evaluation results and model comparison (the one table + CIs + why the winner wins)
7. Performance analysis (P5 plots and tables)
8. Dashboard screenshots
9. Challenges, limitations, future work (e.g. implicit signals from comments, hybrid ALS + content, cold start for new games)
10. Team contributions (who built what, with commit links)

Slides (about 12 to 15): problem, dataset, pipeline diagram, one slide per model, results table, scalability, dashboard demo, what we learned.

## 10. Suggested split of work

Both of you must understand all of it, but split the building so both have real commits:
- **Nouran:** P0 to P2 (ingest, cleaning, split), ALS, evaluator, scalability.
- **Shereen:** EDA figures, popularity baseline, content-based model, Streamlit dashboard.
- **Together:** item-based CF, results analysis, report and slides.
Each person commits their own work from their own GitHub account. Agents do not commit, push or appear as co-authors.

## 11. Order for today

1. P0 and P1 (get the data into Parquet and confirm the real column names).
2. P2 split, then popularity + ALS (fastest path to a working end-to-end version, as the brief advises).
3. Evaluator on those two, then add CF and content-based.
4. Scalability, dashboard, report.
