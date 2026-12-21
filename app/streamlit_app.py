"""Streamlit dashboard for the BoardGameGeek recommender.

Reads only the files written by notebooks/bgg_recommender.ipynb:
  <results>/dashboard/recs_top10.parquet   top-10 per model for the evaluation users
  <results>/dashboard/games_meta.parquet   game names, years, categories, mechanics
  <results>/dashboard/user_history.parquet each user's best-rated and held-out liked games
  <results>/comparison.csv                 the metrics table
  <results>/figures/*.png                  the saved figures

Run:  BGG_RESULTS_DIR=/path/to/results streamlit run app/streamlit_app.py
"""

import os
import random
from pathlib import Path

import pandas as pd
import streamlit as st

RESULTS = Path(os.environ.get("BGG_RESULTS_DIR", "/content/drive/MyDrive/bgg/results"))
DASH = RESULTS / "dashboard"
FIGS = RESULTS / "figures"

MODELS = [("popularity", "Popularity"), ("item_cf", "Item-based CF"),
          ("als", "ALS"), ("content", "Content (TF-IDF)")]
METRIC_COLS = ["rmse", "mae", "coverage", "precision_at_10", "recall_at_10", "ndcg_at_10",
               "catalog_coverage_at_10", "fit_seconds"]

st.set_page_config(page_title="BGG recommender", layout="wide")


@st.cache_data(show_spinner=False)
def read_parquet(path: str) -> pd.DataFrame:
    return pd.read_parquet(path)


@st.cache_data(show_spinner=False)
def read_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def require(path: Path):
    if not path.exists():
        st.error(f"Missing file: {path}\n\nRun notebooks/bgg_recommender.ipynb first, or set BGG_RESULTS_DIR.")
        st.stop()
    return path


def tags(row, limit=3) -> str:
    cats = list(row["categories"]) if row.get("categories") is not None else []
    return ", ".join(cats[:limit])


# ----------------------------------------------------------------------------------------------
def page_recommendations():
    recs = read_parquet(str(require(DASH / "recs_top10.parquet")))
    meta = read_parquet(str(require(DASH / "games_meta.parquet"))).set_index("game_id")
    hist = read_parquet(str(require(DASH / "user_history.parquet")))

    users = sorted(recs["user"].unique())
    if "user" not in st.session_state:
        st.session_state["user"] = users[0]

    def pick_random():
        st.session_state["user"] = random.choice(users)

    st.sidebar.selectbox("User", users, key="user")
    st.sidebar.button("Random user", on_click=pick_random)
    user = st.session_state["user"]

    st.title(f"Recommendations for {user}")
    h = hist[hist["user"] == user]
    liked = set(h[h["kind"] == "test_liked"]["game_id"])

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Best-rated games in the training data")
        t = h[h["kind"] == "train_top"].sort_values("rating", ascending=False)
        st.dataframe(t[["name", "rating"]].rename(columns={"name": "game"}), hide_index=True, use_container_width=True)
    with c2:
        st.subheader("Games they liked later (held-out test, rated 8 or more)")
        t = h[h["kind"] == "test_liked"].sort_values("rating", ascending=False)
        st.dataframe(t[["name", "rating"]].rename(columns={"name": "game"}), hide_index=True, use_container_width=True)
        st.caption("A recommendation that appears here is a hit.")

    st.divider()
    st.subheader("Top 10 per model")
    cols = st.columns(len(MODELS))
    for col, (key, label) in zip(cols, MODELS):
        r = recs[(recs["user"] == user) & (recs["model"] == key)].sort_values("rank")
        hits = int(r["game_id"].isin(liked).sum())
        with col:
            st.markdown(f"**{label}**  \n{hits} hit(s) in the held-out games")
            if r.empty:
                st.write("No recommendations (the model found no candidates for this user).")
                continue
            for _, x in r.iterrows():
                m = meta.loc[x["game_id"]] if x["game_id"] in meta.index else None
                mark = " ✓" if x["game_id"] in liked else ""
                year = f" ({int(m['year'])})" if m is not None and pd.notna(m["year"]) else ""
                st.markdown(f"{int(x['rank'])}. **{x['name']}**{year}{mark}")
                if m is not None:
                    st.caption(tags(m))


def page_metrics():
    st.title("Model comparison")
    comp = read_csv(str(require(RESULTS / "comparison.csv")))
    st.caption(f"Same train/test split for every model; {int(comp['eval_users'].iloc[0]):,} evaluation users; "
               f"a game is relevant if it was rated ≥ {comp['relevance_threshold'].iloc[0]:g}; "
               f"{int(comp['users_left_out'].iloc[0]):,} users had no relevant test game and are left out of the ranking metrics.")
    table = comp.set_index("label")[METRIC_COLS]
    try:
        styled = (table.style.format("{:.4f}", subset=METRIC_COLS[:-1]).format("{:.0f}", subset=["fit_seconds"])
                  .highlight_min(subset=["rmse", "mae"], color="#cde5cd")
                  .highlight_max(subset=["coverage", "precision_at_10", "recall_at_10", "ndcg_at_10", "catalog_coverage_at_10"],
                                 color="#cde5cd"))
        st.dataframe(styled, use_container_width=True)
    except Exception:
        st.dataframe(table, use_container_width=True)
    st.caption("`coverage` = share of test pairs the model rated itself (the rest use the popularity prediction). Green = best.")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Rating error (lower is better)")
        st.bar_chart(comp.set_index("label")[["rmse", "mae"]])
    with c2:
        st.subheader("Ranking quality (higher is better)")
        st.bar_chart(comp.set_index("label")[["precision_at_10", "recall_at_10", "ndcg_at_10"]])


def page_figures():
    st.title("Figures")
    files = sorted(FIGS.glob("*.png")) if FIGS.exists() else []
    if not files:
        st.error(f"No figures found in {FIGS}")
        st.stop()
    for f in files:
        st.image(str(f), caption=f.stem.replace("_", " "), use_container_width=True)


PAGES = {"Recommendations": page_recommendations, "Model comparison": page_metrics, "Figures": page_figures}
choice = st.sidebar.radio("Page", list(PAGES))
PAGES[choice]()
