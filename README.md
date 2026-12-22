# Project documents

Report, slides and dashboard screenshots for the AID 411 Big Data Analytics & Visualization project, *Recommending Board Games at Scale* (E-JUST, Fall 2026).

## Contents

| File | What it holds |
|---|---|
| [report.pdf](report.pdf) | The full written report |
| [slides.pptx](slides.pptx) | The presentation |
| [figures/](figures) | Figures saved from the final run |
| [screenshots/](screenshots) | The Streamlit dashboard |

## The problem

BoardGameGeek lists tens of thousands of games, and each member has rated only a few of them. The project recommends 10 games a user is likely to love, and predicts the rating they would give an unrated game.

## Data at a glance

The source is the BoardGameGeek Reviews dataset on Kaggle: 26.2 million ratings from 1 to 10, plus a file describing 27,780 board games.

After cleaning, a 15% sample of users and k-core filtering, the modelling data has:

- 3,661,679 ratings
- 42,962 users
- 13,421 games
- 99.36% of user and game pairs without a rating

## The four models

| Model | Idea | Main strength |
|---|---|---|
| Popularity | Rank games by a damped mean rating | Simple reference point |
| Item-based CF | Find games that users rate similarly | Best top-10 lists |
| ALS | Learn hidden factors for users and games | Lowest rating error |
| Content-based | Compare descriptions, categories and mechanics with TF-IDF and LSH | Widest variety |

## How they are compared

Each user's ratings are split at random into 80% training and 20% test. All four models are scored on the same 5,000 test users. A test game is *relevant* if the user rated it 8 or more.

- **RMSE and MAE:** how far predicted ratings are from real ones. Lower is better.
- **Precision@10:** the share of the 10 recommendations that are relevant.
- **Recall@10:** the share of relevant games that appear in the 10.
- **NDCG@10:** like precision, but hits near the top count more.
- **Catalogue coverage@10:** the share of all games recommended to at least one user.

## Results

| Model | RMSE | MAE | Precision@10 | Recall@10 | NDCG@10 | Catalogue coverage |
|---|---|---|---|---|---|---|
| Popularity | 1.211 | 0.899 | 0.010 | 0.015 | 0.011 | 0.2% |
| Item-based CF | 1.273 | 0.933 | **0.093** | **0.171** | **0.166** | 6.3% |
| ALS | **1.191** | **0.890** | 0.002 | 0.003 | 0.003 | 8.1% |
| Content-based | 1.349 | 0.977 | 0.015 | 0.027 | 0.027 | **41.0%** |

**Why item-based CF wins:** its recommendations start from the user's own favourite games and follow what other players rated highly alongside them.

**Why ALS ranks last:** the likely reason is that it was trained and tuned to predict ratings, not to choose which games a user will rate. No separate experiment was run to prove this.

## Performance

| Measure | CSV | Parquet |
|---|---|---|
| Full reviews table on disk | 2.0 GB | 349.7 MB |
| Group and aggregate a 5-million-row slice | 8.4 s | 0.6 s |

The Parquet table drops the comment text and game name, which explains part of the size difference.

Model fit times on free Google Colab: popularity 4 s, ALS 59 s, item-based CF 66 s, content-based 458 s.

## Reading the dashboard

### Recommendations page

![Recommendations page](screenshots/recommendations.png)

It shows one user's best-rated training games and the top 10 from each model. A tick marks a hit: a recommended game that the user rated 8 or more in the test set. The split is random because the data has no timestamps, so the "liked later" heading in the app does not mean these ratings came later in time.

### Model comparison page

![Model comparison page](screenshots/model_comparison.png)

It shows every metric for the four models. Read the values from the table: the charts stack the metrics on top of each other, so total bar height has no meaning.

## Limitations and next steps

- Only a 15% sample of users is modelled, to fit free Colab.
- The ALS grid has four settings, and the best one is at its edge.
- Results come from one run and one split, without confidence intervals.
- Content-based scored only 34% of test pairs itself.

Next steps are ALS on implicit feedback tuned on NDCG@10, a hybrid with content similarity, and a run on all users on a cluster.
