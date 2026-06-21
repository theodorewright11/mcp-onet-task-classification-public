"""
generate_paper_charts.py — Methods-section figures for the MCP → O*NET section.

Produces the four MCP → O*NET paper figures (in paper order):

  rating_distribution.png  — distribution of GPT-4.1 1–5 task-automation ratings (raw)
  ratings_per_task.png     — how many ratings each task received in the published dataset
  dwa_recall.png           — recall of hand-picked DWAs vs. embedding retrieval depth K
  similarity_decay.png     — mean MCP→DWA cosine similarity by rank, vs. the background mean

Run:  python scripts/paper_figures_work/paper_charts/generate_paper_charts.py

Self-contained: reads only from the repo's data/ dir; the style constants below
are inlined.
"""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio

# ── Paths ────────────────────────────────────────────────────────────────
HERE = Path(__file__).resolve()
REPO_ROOT = HERE.parents[3]          # paper_charts → paper_figures_work → scripts → repo
DATA = REPO_ROOT / "data"
OUT = HERE.parent                    # write PNGs next to this script


def latest(glob_pat: str) -> Path:
    files = sorted(DATA.glob(glob_pat))
    assert files, f"No files for {glob_pat}"
    return files[-1]


# ── Style spec ──
FONT_FAMILY = "Inter, -apple-system, BlinkMacSystemFont, sans-serif"
PAPER_W, PAPER_H = 1400, 787
PAPER_COL_INCHES, PT_PER_INCH = 6.5, 72.0
FONT_PT = {"title": 11.0, "axis_title": 10.0, "tick": 9.0, "legend": 9.0, "floor": 8.0}
_PXPP = PAPER_W / (PAPER_COL_INCHES * PT_PER_INCH)
PX = {k: max(1, round(v * _PXPP)) for k, v in FONT_PT.items()}

COL = {
    "task":   "#4a7a94",   # muted slate blue (primary series)
    "accent": "#c05621",   # burnt orange (reference marks)
    "text":   "#1a1a1a",
    "neutral": "#5a5a5a",
    "muted":  "#9b9b9b",
    "grid":   "#e4e4de",
    "surface": "#ffffff",
}


def style(fig: go.Figure, title: str, *, x_title: str, y_title: str,
          margin: dict | None = None, legend: bool = False) -> go.Figure:
    """Apply the paper visual language to a single-panel figure."""
    m = margin or dict(l=40, r=60, t=132, b=64)
    fig.update_layout(
        title=dict(text=title, font=dict(size=PX["title"], color=COL["text"], family=FONT_FAMILY),
                   x=0.01, xanchor="left", y=0.97, yanchor="top"),
        font=dict(family=FONT_FAMILY, color=COL["text"]),
        plot_bgcolor=COL["surface"], paper_bgcolor=COL["surface"],
        width=PAPER_W, height=PAPER_H, margin=m,
        showlegend=legend,
        legend=dict(font=dict(size=PX["legend"], family=FONT_FAMILY),
                    orientation="h", yanchor="top", y=-0.14, xanchor="left", x=0),
        bargap=0.18,
    )
    fig.update_xaxes(title=dict(text=x_title, font=dict(size=PX["axis_title"], family=FONT_FAMILY),
                                standoff=12),
                     gridcolor=COL["grid"], zeroline=False, linecolor=COL["grid"], automargin=True,
                     tickfont=dict(size=PX["tick"], family=FONT_FAMILY))
    fig.update_yaxes(title=dict(text=y_title, font=dict(size=PX["axis_title"], family=FONT_FAMILY),
                                standoff=12),
                     gridcolor=COL["grid"], zeroline=False, linecolor=COL["grid"], automargin=True,
                     tickfont=dict(size=PX["tick"], family=FONT_FAMILY))
    return fig


def save(fig: go.Figure, name: str) -> None:
    path = OUT / name
    pio.write_image(fig, str(path), width=PAPER_W, height=PAPER_H, scale=3)
    print(f"  saved -> {path.relative_to(REPO_ROOT)}")


# ════════════════════════════════════════════════════════════════════════
# Embedding-based stats (recall + similarity)
# ════════════════════════════════════════════════════════════════════════
def embedding_stats():
    """Compute (a) recall@K of hand-picked DWAs and (b) mean cosine by rank.

    Uses the full 10,140-MCP embedding set (voyage_mcp_emb_2026-02-18.npy),
    aligned row-for-row to the cleaned-data file mcp_data_2026-02-18.csv. This
    is the set the deliverable classifies.
    """
    onet = pd.read_csv(DATA / "onet/onet_data.csv")
    dwa_titles = onet["dwa_title"].dropna().drop_duplicates().reset_index(drop=True).tolist()
    dwa_emb = np.load(DATA / "embeddings/voyage_dwa_emb.npy")
    mcp_emb = np.load(DATA / "embeddings/voyage_mcp_emb_2026-02-18.npy")
    emb_df = pd.read_csv(DATA / "mcp/raw/mcp_data_2026-02-18.csv")
    assert len(emb_df) == len(mcp_emb) and len(dwa_titles) == len(dwa_emb), \
        (len(emb_df), len(mcp_emb), len(dwa_titles), len(dwa_emb))

    def l2n(X):
        n = np.linalg.norm(X, axis=1, keepdims=True); n[n == 0] = 1
        return X / n
    mcp_n, dwa_n = l2n(mcp_emb), l2n(dwa_emb)

    def norm_dwa(t):
        t = str(t).strip().lower().rstrip(".")
        return re.sub(r"\s+", " ", re.sub(r"[,;]", "", t))
    dwa_idx = {norm_dwa(d): i for i, d in enumerate(dwa_titles)}
    title2row = {str(t).strip().lower(): i for i, t in enumerate(emb_df["title"])}
    url2row = {str(u).strip(): i for i, u in enumerate(emb_df["url"])}

    # (a) recall@K — rank of each hand-picked DWA among all 2,083
    man = pd.read_csv(DATA / "mcp/mcp_classification_teddy.csv")
    man = man[man["occ_relevant"].str.strip().str.lower() == "yes"]
    pair_ranks, mcps = [], set()
    for _, r in man.iterrows():
        dwas = [d.strip() for d in str(r.get("dwa", "")).split(";")
                if d.strip() and d.strip().lower() != "nan"]
        if not dwas:
            continue
        row = title2row.get(str(r["title"]).strip().lower())
        if row is None:
            row = url2row.get(str(r.get("url", "")).strip())
        if row is None:
            continue
        sims = (mcp_n[row:row + 1] @ dwa_n.T).flatten()
        order = np.argsort(-sims)
        rank_of = np.empty_like(order); rank_of[order] = np.arange(1, len(order) + 1)
        for d in dwas:
            k = dwa_idx.get(norm_dwa(d))
            if k is not None:
                pair_ranks.append(int(rank_of[k])); mcps.add(row)
    pair_ranks = np.array(pair_ranks)
    Ks = np.arange(1, 201)
    recall = np.array([(pair_ranks <= k).mean() * 100 for k in Ks])

    # (b) mean cosine of the K-th nearest DWA, averaged over all 10,140 MCPs
    KMAX = 200
    rank_sum = np.zeros(KMAX); all_mean = 0.0
    for i in range(0, mcp_n.shape[0], 500):
        sims = mcp_n[i:i + 500] @ dwa_n.T
        rank_sum += np.sort(sims, axis=1)[:, ::-1][:, :KMAX].sum(axis=0)
        all_mean += sims.mean(axis=1).sum()
    rank_mean = rank_sum / mcp_n.shape[0]
    background = all_mean / mcp_n.shape[0]

    return dict(Ks=Ks, recall=recall, n_pairs=len(pair_ranks), n_mcps=len(mcps),
                n_mcp_total=mcp_n.shape[0], n_dwa=len(dwa_titles),
                rank_mean=rank_mean, background=background)


def fig_recall(s):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=s["Ks"], y=s["recall"], mode="lines",
                             line=dict(color=COL["task"], width=4), hoverinfo="skip"))
    r80 = float(np.interp(80, s["Ks"], s["recall"]))
    fig.add_trace(go.Scatter(x=[80], y=[r80], mode="markers",
                             marker=dict(color=COL["accent"], size=12), hoverinfo="skip"))
    fig.add_vline(x=80, line_dash="dash", line_color=COL["accent"], line_width=2,
                  annotation_text=f"K = 80  ({r80:.0f}%)", annotation_position="top right",
                  annotation_font=dict(size=PX["floor"], color=COL["accent"], family=FONT_FAMILY))
    style(fig, "Validation-Set DWA Recall vs. Number of Top DWAs Included",
          x_title="Number of top DWAs included  (ranked high→low by cosine similarity to the MCP)",
          y_title="Validation-set DWAs recovered (%)")
    fig.update_xaxes(range=[0, 200]); fig.update_yaxes(range=[0, 100])
    save(fig, "dwa_recall.png")


def fig_similarity(s):
    K = np.arange(1, len(s["rank_mean"]) + 1)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=K, y=s["rank_mean"], mode="lines",
                             name="mean cosine of K-th DWA to MCP description",
                             line=dict(color=COL["task"], width=4)))
    fig.add_trace(go.Scatter(x=K, y=[s["background"]] * len(K), mode="lines",
                             name=f"all-DWA background mean ({s['background']:.2f})",
                             line=dict(color=COL["muted"], width=2, dash="dot")))
    fig.add_vline(x=80, line_dash="dash", line_color=COL["accent"], line_width=2,
                  annotation_text="K = 80", annotation_position="top right",
                  annotation_font=dict(size=PX["floor"], color=COL["accent"], family=FONT_FAMILY))
    style(fig, "MCP→DWA Cosine Similarity by Rank",
          x_title="Rank K  (1 = nearest DWA to the MCP description)",
          y_title=f"Mean cosine similarity across {s['n_mcp_total']:,} MCPs", legend=True)
    fig.update_xaxes(range=[0, 200])
    save(fig, "similarity_decay.png")


# ════════════════════════════════════════════════════════════════════════
# Rating-distribution stats
# ════════════════════════════════════════════════════════════════════════
def rating_stats():
    onet = pd.read_csv(DATA / "onet/onet_data.csv")
    onet_taskocc = onet.groupby(["task", "title"]).ngroups   # 18,796 unique (task, occupation)

    # (a) RAW population — every parsed 1–5 rating, incl. 1s
    mcpr = pd.read_csv(latest("mcp/results/mcp_results_*.csv"), usecols=["task_ratings"])
    counts = Counter()
    taskocc = Counter()
    n_pairs = 0
    pat = re.compile(r"^(.*?)\s+\(([^()]+)\):\s*([1-5])\s*$")
    for sline in mcpr["task_ratings"].dropna():
        for piece in re.split(r"; ", str(sline).strip()):
            m = pat.match(piece.strip())
            if not m:
                continue
            counts[int(m.group(3))] += 1
            taskocc[(m.group(1).strip().lower().rstrip("."), m.group(2).strip().lower())] += 1
            n_pairs += 1

    # (b) DELIVERABLE population — published task_results (1s dropped, rescaled, top-5 mean)
    tr = pd.read_csv(latest("mcp/results/task_results_*.csv"))

    return dict(counts=counts, n_pairs=n_pairs, n_taskocc_raw=len(taskocc),
                onet_taskocc=onet_taskocc, tr=tr)


def fig_rating_dist(s):
    counts, n = s["counts"], s["n_pairs"]
    vals = [counts[r] for r in (1, 2, 3, 4, 5)]
    fig = go.Figure(go.Bar(
        x=[1, 2, 3, 4, 5], y=vals, marker_color=COL["task"],
        text=[f"{v / n:.0%}" for v in vals], textposition="outside",
        textfont=dict(size=PX["floor"], color=COL["neutral"], family=FONT_FAMILY),
        hoverinfo="skip"))
    style(fig, "Distribution of GPT-4.1 Task-Automation Ratings (1–5)",
          x_title=f"Automation rating  ·  {n:,} (MCP, task) ratings over "
                  f"{s['n_taskocc_raw']:,} unique (task, occupation) pairs",
          y_title="Number of (MCP, task) ratings")
    fig.update_xaxes(tickvals=[1, 2, 3, 4, 5])
    fig.update_yaxes(range=[0, max(vals) * 1.12])
    save(fig, "rating_distribution.png")


def fig_ratings_per_task(s):
    nr = s["tr"]["n_ratings"].to_numpy()
    mean_v, med_v, maxv = float(nr.mean()), float(np.median(nr)), int(nr.max())
    # Log-spaced histogram so the heavy right tail (max=3,247) is visible and the
    # mean (≫ median) is no longer hidden off the right edge of a linear axis.
    bins = np.logspace(0, np.log10(maxv), 41)
    cnt, edges = np.histogram(nr, bins=bins)
    centers = np.sqrt(edges[:-1] * edges[1:])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=centers, y=cnt, mode="lines", line_shape="hvh",
                             fill="tozeroy", line=dict(color=COL["task"], width=2),
                             fillcolor="rgba(74,122,148,0.45)", hoverinfo="skip"))
    fig.add_vline(x=med_v, line_dash="dot", line_color=COL["neutral"], line_width=2,
                  annotation_text=f"median {med_v:.0f}", annotation_position="top",
                  annotation_font=dict(size=PX["floor"], color=COL["neutral"], family=FONT_FAMILY))
    fig.add_vline(x=mean_v, line_dash="dash", line_color=COL["accent"], line_width=2,
                  annotation_text=f"mean {mean_v:.0f}", annotation_position="top right",
                  annotation_font=dict(size=PX["floor"], color=COL["accent"], family=FONT_FAMILY))
    style(fig, "Ratings Received per Task in the Published Dataset",
          x_title=f"MCPs that rated the task (log scale; tail to {maxv:,})  ·  "
                  f"{len(nr):,} (task, occupation) pairs",
          y_title="Number of (task, occupation) pairs")
    fig.update_xaxes(type="log", range=[0, np.log10(maxv) + 0.05])
    save(fig, "ratings_per_task.png")


def main():
    print("Embedding stats (recall + similarity)…")
    s1 = embedding_stats()
    print(f"  recall@K: {s1['n_pairs']} (MCP, DWA) pairs from {s1['n_mcps']} MCPs "
          f"(of {s1['n_mcp_total']:,} embedded); recall@80 = {np.interp(80, s1['Ks'], s1['recall']):.1f}%")
    print(f"  background cosine = {s1['background']:.3f}; cosine@80 = {s1['rank_mean'][79]:.3f}")
    fig_recall(s1); fig_similarity(s1)

    print("Rating stats (distribution + per-task)…")
    s4 = rating_stats()
    c, n = s4["counts"], s4["n_pairs"]
    print(f"  RAW: {n:,} ratings over {s4['n_taskocc_raw']:,} (task,occ) pairs "
          f"= {s4['n_taskocc_raw'] / s4['onet_taskocc']:.1%} of {s4['onet_taskocc']:,} O*NET (task,occ)")
    print(f"  dist 1–5: {[round(c[r] / n, 3) for r in (1,2,3,4,5)]}")
    tr = s4["tr"]
    print(f"  DELIVERABLE: {len(tr):,} (task,occ) rows; ratings/task mean {tr['n_ratings'].mean():.1f} "
          f"median {tr['n_ratings'].median():.0f} max {tr['n_ratings'].max():,}")
    fig_rating_dist(s4); fig_ratings_per_task(s4)
    print("Done.")


if __name__ == "__main__":
    main()
