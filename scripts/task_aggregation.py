"""Canonical task-level aggregation for the MCP -> O*NET pipeline.

Single source of truth for how `task_results_*.csv` is built, imported by every
aggregation cell in `llm_classification.ipynb` (the synchronous pipeline, the
Batch API pipeline, and the historical-snapshot backfill) so the three paths
cannot drift apart.

The aggregation is deliberately not a plain average:

1. Every individual rating of 1 is dropped. A 1 means the task passed the DWA
   filter but the MCP cannot actually automate it, so it carries no signal about
   automation potential. A (task, occupation) pair rated 1 by everyone
   disappears from the output entirely.
2. The surviving raw 2-5 ratings are rescaled onto 1-5 via (r - 2) / 3 * 4 + 1,
   so raw 2 -> 1.00, 3 -> 2.33, 4 -> 3.67, 5 -> 5.00.
3. `mean_rating` is the mean of the five highest rescaled ratings, measuring the
   best available automation coverage for a task rather than the average MCP's.
   Every other distributional column summarizes all surviving ratings.

`n_rating_1` .. `n_rating_5` count the RAW 1-5 ratings and are taken before the
1-drop, so `n_rating_1` is the only surviving record of the discarded 1s.
`n_rating_2 + ... + n_rating_5` always equals `n_ratings`.
"""

import re

import numpy as np
import pandas as pd

RATING_COUNT_COLS = [f"n_rating_{n}" for n in range(1, 6)]

# Column order of the published task_results_*.csv files.
OUTPUT_COLUMNS = [
    "task",
    "occupation",
    "n_ratings",
    *RATING_COUNT_COLS,
    "mean_rating",
    "median_rating",
    "max_rating",
    "min_rating",
    "p25_rating",
    "p75_rating",
    "mcp_titles",
    "top_mcps",
    "top_mcp_urls",
]

_ENTRY_RE = re.compile(r"^(.+):\s*(\d)$")
_OCC_RE = re.compile(r"^(.+)\s*\(([^)]+)\)$")


def parse_task_ratings(results_df):
    """Flatten the `task_ratings` strings of an mcp_results frame into one row per rating.

    Returns a frame of (task, occupation, rating, mcp_title, mcp_url) where
    `rating` is the raw 1-5 value the model assigned.
    """
    rows = []
    for _, row in results_df.iterrows():
        ratings_str = row.get("task_ratings", "")
        if not isinstance(ratings_str, str) or not ratings_str.strip():
            continue

        mcp_title = row.get("title")
        mcp_url = row.get("url", "")

        for entry in ratings_str.split("; "):
            entry = entry.strip()
            if not entry:
                continue
            match = _ENTRY_RE.match(entry)
            if not match:
                continue

            task_occ_str = match.group(1).strip()
            rating = int(match.group(2))

            occ_match = _OCC_RE.match(task_occ_str)
            if occ_match:
                task_text = occ_match.group(1).strip()
                occupation = occ_match.group(2).strip()
            else:
                task_text = task_occ_str
                occupation = ""

            rows.append({
                "task": task_text,
                "occupation": occupation,
                "rating": rating,
                "mcp_title": mcp_title,
                "mcp_url": mcp_url,
            })

    return pd.DataFrame(rows, columns=["task", "occupation", "rating", "mcp_title", "mcp_url"])


def _top_mcps(group):
    """Up to 5 highest-rating MCPs for a task, with their RAW ratings in parentheses.

    Called before the rescale, so the parenthesised values are on the raw 2-5
    scale. If more than 5 MCPs tie at the maximum, all of them are kept.
    """
    sorted_g = group.sort_values("rating", ascending=False)
    max_rating = sorted_g["rating"].iloc[0]
    top_at_max = sorted_g[sorted_g["rating"] == max_rating]
    result = top_at_max if len(top_at_max) >= 5 else sorted_g.head(5)
    deduped = result.drop_duplicates(subset=["mcp_title"])
    return pd.Series({
        "top_mcps": " || ".join(f"{r['mcp_title']} ({r['rating']:.1f})" for _, r in deduped.iterrows()),
        "top_mcp_urls": " || ".join(str(r["mcp_url"]) for _, r in deduped.iterrows()),
    })


def aggregate_tasks(results_df):
    """Aggregate an mcp_results frame to the published task-level schema."""
    flat = parse_task_ratings(results_df)
    if flat.empty:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)

    # Raw 1-5 counts, taken before the 1-drop so n_rating_1 survives. Counts rows
    # rather than a column: some MCPs have a null title (their mcp.so card title
    # was emoji- or CJK-only and did not survive ASCII cleaning) and a
    # column-based count would silently skip their ratings.
    rating_counts = (
        flat.groupby(["task", "occupation", "rating"]).size()
        .unstack("rating", fill_value=0)
        .reindex(columns=[1, 2, 3, 4, 5], fill_value=0)
        .rename(columns=lambda r: f"n_rating_{r}")
        .reset_index()
    )

    flat = flat[flat["rating"] > 1].copy()
    if flat.empty:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)

    top5 = flat.groupby(["task", "occupation"]).apply(_top_mcps).reset_index()

    # Rescale the surviving raw 2-5 ratings onto 1-5.
    flat["rating"] = (flat["rating"] - 2) / 3 * 4 + 1

    agg = flat.groupby(["task", "occupation"]).agg(
        n_ratings=("rating", "count"),
        mean_rating=("rating", lambda x: x.nlargest(5).mean()),
        median_rating=("rating", "median"),
        max_rating=("rating", "max"),
        min_rating=("rating", "min"),
        p25_rating=("rating", lambda x: np.percentile(x, 25)),
        p75_rating=("rating", lambda x: np.percentile(x, 75)),
        mcp_titles=("mcp_title", lambda x: " || ".join(sorted(t for t in x.unique() if isinstance(t, str)))),
    ).reset_index()

    agg = agg.merge(top5, on=["task", "occupation"], how="left")
    agg = agg.merge(rating_counts, on=["task", "occupation"], how="left")
    agg[RATING_COUNT_COLS] = agg[RATING_COUNT_COLS].fillna(0).astype(int)

    for col in ["mean_rating", "median_rating", "p25_rating", "p75_rating"]:
        agg[col] = agg[col].round(2)

    agg = agg.sort_values(["n_ratings", "mean_rating"], ascending=[False, False]).reset_index(drop=True)
    return agg[OUTPUT_COLUMNS]
