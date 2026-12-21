"""Figure builders. Each function returns a matplotlib figure; the notebook's save_fig(fig, name)
saves it to Drive results/figures and shows it inline."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd

ORDER = ["popularity", "item_cf", "als", "content"]
LABEL = {"popularity": "Popularity (damped mean)", "item_cf": "Item-based CF", "als": "ALS (MLlib)",
         "content": "Content-based (TF-IDF + LSH)"}
SHORT = {"popularity": "Popularity", "item_cf": "Item CF", "als": "ALS", "content": "Content"}
COLORS = {"popularity": "#8c8c8c", "item_cf": "#4c78a8", "als": "#f58518", "content": "#54a24b"}
BLUE, GREY = "#4c78a8", "#b0b0b0"


def apply_style():
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
                         "axes.titlesize": 11, "figure.dpi": 100})


def rating_distribution(rating_hist: pd.DataFrame, n_ratings: int):
    mean = (rating_hist["bin"] * rating_hist["count"]).sum() / rating_hist["count"].sum()
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.bar(rating_hist["bin"], rating_hist["count"] / 1e6, width=0.42, color=BLUE)
    ax.set_xlabel("rating (bins of 0.5)"); ax.set_ylabel("ratings (millions)")
    ax.set_title(f"Rating distribution, {n_ratings:,} ratings: peaks at whole numbers, mean {mean:.2f}")
    return fig


def long_tail(h: pd.DataFrame, what: str, total: int):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.bar(h["b"], h["count"], color=BLUE)
    ax.set_yscale("log")
    ax.set_xticks(h["b"]); ax.set_xticklabels([str(2 ** int(b)) for b in h["b"]])
    ax.set_xlabel(f"ratings per {what} (bucket starts at; each bucket doubles)")
    ax.set_ylabel(f"number of {what}s (log scale)")
    ax.set_title(f"Ratings per {what}: a long tail ({total:,} {what}s)")
    return fig


def funnel(funnel_pdf: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(8, 3.8))
    f = funnel_pdf.iloc[::-1]
    ax.barh(f["stage"], f["ratings"] / 1e6, color=BLUE)
    for y, (_, r) in enumerate(f.iterrows()):
        extra = ""
        if not pd.isna(r["users"]):
            extra = f"  ({int(r['users']):,} users" + ("" if pd.isna(r["games"]) else f", {int(r['games']):,} games") + ")"
        ax.text(r["ratings"] / 1e6, y, f" {int(r['ratings']):,}{extra}", va="center", fontsize=8)
    ax.set_xlim(0, funnel_pdf["ratings"].max() / 1e6 * 1.5); ax.set_xlabel("ratings (millions)")
    ax.set_title("Record counts through the pipeline")
    return fig


def als_tuning(tuning: pd.DataFrame, best, ranks):
    fig, ax = plt.subplots(figsize=(6, 3.8))
    for reg, g in tuning.groupby("regParam"):
        g = g.sort_values("rank")
        ax.plot(g["rank"], g["valid_rmse"], marker="o", label=f"regParam {reg:g}")
    ax.set_xticks(list(ranks)); ax.set_xlabel("rank"); ax.set_ylabel("validation RMSE")
    ax.set_title(f"ALS tuning on the validation slice (best: rank {int(best['rank'])}, regParam {best['regParam']:g})")
    ax.legend(frameon=False)
    return fig


def _grouped(ax, comparison, cols, names, title):
    width = 0.8 / len(ORDER)
    for i, m in enumerate(ORDER):
        row = comparison[comparison["model"] == m].iloc[0]
        xs = [j + i * width for j in range(len(cols))]
        bars = ax.bar(xs, [row[c] for c in cols], width=width, color=COLORS[m], label=SHORT[m])
        ax.bar_label(bars, labels=[f"{row[c]:.3f}" for c in cols], fontsize=7, padding=1)
    ax.set_xticks([j + 0.4 - width / 2 for j in range(len(cols))]); ax.set_xticklabels(names)
    ax.set_title(title)


def metrics_comparison(comparison: pd.DataFrame, n_eval_users: int, rel_threshold: float):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [2, 3]})
    _grouped(a1, comparison, ["rmse", "mae"], ["RMSE", "MAE"], "Rating error (lower is better)")
    _grouped(a2, comparison, ["precision_at_10", "recall_at_10", "ndcg_at_10"],
             ["Precision@10", "Recall@10", "NDCG@10"], "Ranking quality (higher is better)")
    a2.legend(frameon=False, ncol=4, loc="upper left", fontsize=8)
    fig.suptitle(f"Same split, {n_eval_users:,} evaluation users, relevant = rated >= {rel_threshold:g}", y=1.02, fontsize=10)
    return fig


def parquet_vs_csv(bench: dict):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.6))
    sizes = [bench["full_reviews_csv_bytes"] / 2**20, bench["full_reviews_parquet_bytes"] / 2**20,
             bench["slice_csv_bytes"] / 2**20, bench["slice_parquet_bytes"] / 2**20]
    bars = a1.bar([0, 1, 2.6, 3.6], sizes, color=[GREY, BLUE, GREY, BLUE], width=0.8)
    a1.bar_label(bars, labels=[f"{v:,.0f}" for v in sizes], fontsize=8, padding=1)
    a1.set_xticks([0.5, 3.1])
    a1.set_xticklabels(["all reviews\n(grey CSV, blue Parquet)", f"{bench['slice_rows'] / 1e6:.0f}M-row slice\n3 columns"])
    a1.set_ylabel("size on disk (MB)"); a1.set_title("Size")
    t = [bench["slice_csv_agg_seconds"], bench["slice_parquet_agg_seconds"]]
    bars = a2.bar(["CSV", "Parquet"], t, color=[GREY, BLUE])
    a2.bar_label(bars, labels=[f"{v:.1f}s" for v in t], fontsize=9, padding=1)
    a2.set_ylabel("seconds"); a2.set_title("groupBy(game).agg(count, avg) on the slice")
    return fig
