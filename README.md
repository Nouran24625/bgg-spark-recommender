# Project documents

Report, slides and dashboard screenshots for the AID 411 project, *Recommending Board Games at Scale*.

| File | Contents |
|---|---|
| [report.pdf](report.pdf) | Problem, data, pipeline, the four models, evaluation, performance and limitations |
| [slides.pptx](slides.pptx) | Presentation of the same work |
| [figures/](figures) | Figures saved from the final run |
| [screenshots/](screenshots) | The Streamlit dashboard |

## Reading the dashboard

![Recommendations page](screenshots/recommendations.png)

- **Recommendations** shows one user's best-rated training games and the top 10 from each model. A tick marks a hit: a recommended game that the user rated 8 or more in the held-out test set.
- The test set is a random 20% of each user's ratings. The data has no timestamps, so the "liked later" heading in the app does not mean these ratings came later in time.

![Model comparison page](screenshots/model_comparison.png)

- **Model comparison** shows every metric for the four models. Read the values from the table: the charts stack the metrics on top of each other, so total bar height has no meaning.

## Main result

Item-based collaborative filtering ranks best (Precision@10 0.093, NDCG@10 0.166). ALS has the lowest rating error (RMSE 1.191) but the weakest top-10 lists.
