# BoardGameGeek recommender with Apache Spark

Four recommendation models built and compared on **26.2 million BoardGameGeek ratings**, with every processing step in PySpark DataFrames and every table stored as Parquet. A Streamlit dashboard shows each model's top-10 games for a chosen user.

**Course:** AID 411 Big Data Analytics & Visualization, E-JUST, Fall 2026
**Team:** Nouran Ahmed Ahmed Ali Elshikh (320230066) · Shereen Mohamed (320230054)

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Nouran24625/bgg-spark-recommender/blob/main/notebooks/bgg_recommender.ipynb)

## Results

All four models use the same per-user 80/20 split and the same 5,000 evaluation users. A test game counts as relevant if the user rated it 8 or more (4,756 of the 5,000 users have at least one).

| Model | RMSE ↓ | MAE ↓ | Coverage | Precision@10 ↑ | Recall@10 ↑ | NDCG@10 ↑ | Catalogue coverage@10 | Fit (s) |
|---|---|---|---|---|---|---|---|---|
| Popularity (damped mean) | 1.2110 | 0.8989 | 100% | 0.0103 | 0.0150 | 0.0114 | 0.17% | 4 |
| Item-based CF | 1.2727 | 0.9326 | 82.8% | **0.0932** | **0.1713** | **0.1655** | 6.3% | 66 |
| ALS (MLlib) | **1.1910** | **0.8900** | 100% | 0.0018 | 0.0034 | 0.0025 | 8.1% | 59 |
| Content-based (TF-IDF + LSH) | 1.3489 | 0.9771 | 34.4% | 0.0153 | 0.0267 | 0.0274 | **41.0%** | 458 |

*Coverage* is the share of test pairs a model scored itself; for the rest the evaluator uses the popularity prediction, so every model is judged on the same pairs.

- **Item-based CF is the best recommender.** Its Precision@10 is about 6× content-based and 9× popularity.
- **ALS predicts ratings best** (lowest RMSE and MAE), but its top-10 lists are the weakest. It was trained and tuned on rating error, and it gives niche games with few ratings predicted scores above 10, so they fill its lists.
- **Content-based gives the most variety**: 41% of all games appear in at least one user's top 10, against about 23 games for popularity.

![Metrics comparison](docs/figures/05_metrics_comparison.png)

## Data

[BoardGameGeek Reviews](https://www.kaggle.com/datasets/jvanelteren/boardgamegeek-reviews) on Kaggle. The data belongs to BoardGameGeek and is used here for academic work under their terms. It is not stored in this repository.

| File | Size | Contents |
|---|---|---|
| `bgg-26m-reviews.csv` | 2.0 GB | 26,200,012 ratings: user, rating (1 to 10), comment, game ID, name |
| `games_detailed_info2025.csv` | 110 MB | 27,780 board games: description, categories, mechanics, designers, year, players, ranks |

| Stage | Ratings | Users | Games |
|---|---|---|---|
| Raw CSV rows | 26,200,012 | 580,269 | 29,555 |
| Valid rating 1 to 10, not malformed | 26,200,000 | 580,269 | 29,555 |
| Board games only | 26,195,766 | 555,415 | 27,780 |
| Sample of users (15%) | 3,914,753 | 82,974 | 27,763 |
| Duplicates averaged | 3,914,753 | 82,974 | 27,763 |
| k-core (users ≥ 10, games ≥ 20) | **3,661,679** | **42,962** | **13,421** |

The modelling data is 99.36% sparse. The split has 2,929,666 training ratings (including a 294,199-rating validation slice for ALS tuning) and 732,013 test ratings.

![Record counts through the pipeline](docs/figures/07_pipeline_record_counts.png)

<p float="left">
  <img src="docs/figures/01_rating_distribution.png" width="49%" alt="Rating distribution" />
  <img src="docs/figures/02_ratings_per_user.png" width="49%" alt="Ratings per user" />
</p>

## Pipeline

1. **Ingest:** both CSVs are read once with an explicit schema and written as Parquet (64 files). List columns such as categories are parsed with Spark string functions.
2. **Clean:** valid ratings, board games only, a 15% sample of users chosen by a hash of the user name, duplicate ratings averaged, iterative k-core, dense integer IDs.
3. **Split:** one per-user 80/20 split (seed 42), saved once and read by every model, plus a validation slice of train.
4. **Models:** all four share `predict(pairs)` and `recommend(users, k)`.
   - **Popularity:** damped (Bayesian) mean for ranking; global mean + regularised user and item biases for ratings.
   - **Item-based CF:** adjusted cosine from a DataFrame self-join, minimum support 10, shrinkage n / (n + 50), top 100 neighbours per game.
   - **ALS:** Spark MLlib, grid rank {10, 30} × regParam {0.05, 0.1} on the validation slice; best rank 10, regParam 0.1, refit on all of train.
   - **Content-based:** TF-IDF on descriptions, categories and mechanics (`RegexTokenizer` → `StopWordsRemover` → `CountVectorizer` → `IDF` → `Normalizer`), with `BucketedRandomProjectionLSH` to find similar games.
5. **Evaluate:** RMSE, MAE, Precision@10, Recall@10, NDCG@10 and catalogue coverage, one table for all models.
6. **Outputs:** Parquet results, figures and dashboard files on Google Drive.

<p float="left">
  <img src="docs/figures/04_als_tuning.png" width="49%" alt="ALS tuning" />
  <img src="docs/figures/06_parquet_vs_csv.png" width="49%" alt="Parquet vs CSV" />
</p>

Parquet stores the reviews in 350 MB instead of 2.0 GB (the Parquet table also drops the comment text and game name) and runs a `groupBy(game)` count and average on a 5-million-row slice 13× faster than CSV (0.6 s against 8.4 s).

## How to run

**Platform:** Google Colab (free tier is enough), PySpark 3.5 in local mode, Java 17 (installed by the notebook).

1. Download `bgg-26m-reviews.csv` and `games_detailed_info2025.csv` from the Kaggle dataset page and upload them to `My Drive/bgg/raw/` in Google Drive. A teammate can use a shortcut to a shared `bgg` folder.
2. Open [`notebooks/bgg_recommender.ipynb`](notebooks/bgg_recommender.ipynb) in Colab (badge above) and choose **Runtime → Run all**. The notebook clones this repo, installs the package, mounts Drive and builds the Spark session.
3. The first run converts the CSV to Parquet (about 2.5 minutes); later runs reuse the Parquet on Drive. The timed steps of a full run take about 24 minutes on free Colab.
4. Results are written to `My Drive/bgg/results/`: `comparison.csv`, `figures/`, `dashboard/`.

All tunable values (`SAMPLE_FRACTION`, `EVAL_USERS`, the ALS grid, LSH settings) are in the parameter cell (section 0.2). Paths and Spark settings are in [`config.yaml`](config.yaml). [`notebooks/bgg_recommender_run.ipynb`](notebooks/bgg_recommender_run.ipynb) is the same notebook with the outputs of the final run.

### Dashboard

The last section of the notebook starts the Streamlit app and prints a public `trycloudflare.com` address for the live demo. To run it elsewhere, point it at the results folder:

```bash
pip install -r requirements.txt
BGG_RESULTS_DIR=/path/to/bgg/results streamlit run app/streamlit_app.py
```

The app shows each model's top 10 for a chosen user next to that user's favourite games, plus the metrics table and figures.

## Repository layout

```
app/streamlit_app.py                  Streamlit dashboard
config.yaml                           paths and Spark settings
notebooks/bgg_recommender.ipynb       the full pipeline (run this)
notebooks/bgg_recommender_run.ipynb   the same notebook with the final run's outputs
src/bggrec/                           package: ingest, clean, models, evaluation, plots, dashboard files
tests/                                small tests of config, staging and CSV parsing
docs/figures/                         figures from the final run
```

## Limitations

- The models use a 15% sample of users so a full run fits free Colab; set `SAMPLE_FRACTION = 1.0` to use everyone.
- The data has no timestamps, so the split is random per user rather than by time.
- The ALS grid is small and its best value sits at the edge of the grid.
- Results come from one run with one split, without confidence intervals.
