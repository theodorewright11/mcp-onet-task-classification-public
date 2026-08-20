# MCP → O\*NET Task Automation Classification

A pipeline for classifying [MCP (Model Context Protocol)](https://modelcontextprotocol.io/) servers against the [O\*NET occupational framework](https://www.onetcenter.org/), measuring how much each MCP server could automate real-world occupational tasks.

This repository accompanies the paper *"Mapping AI Exposure Across the U.S. Workforce: Evidence from Millions of AI Conversations"* (Wright, Schwarze, & Boyd, 2026) and contains the MCP classification pipeline and its inputs. The full result datasets are hosted on HuggingFace (see [Data & Deliverables](#data--deliverables)).

## Links

- Paper: TBA
- Dashboard: https://ai-workforce-exposure-public.vercel.app/
- Main paper and dashboard repository : https://github.com/theodorewright11/ai-workforce-exposure-public
- Dataset construction repository : https://github.com/theodorewright11/ai-workforce-exposure-dataset-construction-public
- Final datasets (HuggingFace): https://huggingface.co/datasets/theodorewright11/ai-workforce-exposure-datasets-public
- MCP → O\*NET classification repository (this repo): https://github.com/theodorewright11/mcp-onet-task-classification-public
- MPC datasets (HuggingFace): https://huggingface.co/datasets/theodorewright11/mcp-onet-task-classification-public

## What It Does

MCP servers are plugin-like tools that give AI assistants access to external services, APIs, and data sources. This project asks: **which O\*NET occupational tasks could each MCP automate, and to what degree?**

For each of the ~10,000 MCP servers scraped from [mcp.so](https://mcp.so):

1. **Embedding retrieval** — Voyage-4-large embeddings find the top-80 most semantically similar Detailed Work Activities (DWAs) from O\*NET.
2. **DWA selection** — GPT-4.1 evaluates those 80 DWAs and selects up to 15 whose underlying tasks the MCP could plausibly automate.
3. **Task rating** — GPT-4.1 rates each O\*NET task under those DWAs (1–5 scale) for how much this specific MCP could automate it.
4. **Aggregation** — Ratings are aggregated across all MCPs to produce a ranked, task-level view of automation potential.

---

## Data & Deliverables

This repo is split between code + reproducibility inputs (here on GitHub) and the large result deliverables (on HuggingFace).

**On HuggingFace** — the full classification outputs:
https://huggingface.co/datasets/theodorewright11/mcp-onet-task-classification-public

| File | Description |
|------|-------------|
| `mcp_results_2026-02-18.csv`  | Per-MCP classification results (DWA selections + task ratings). ~186 MB — too large for GitHub. |
| `task_results_YYYY-MM-DD.csv` | Aggregated task-level statistics across all MCPs, at four snapshot dates (`2025-04-24`, `2025-05-24`, `2025-07-23`, `2026-02-18`). |

The `2026-02-18` files are the full/canonical dataset; the earlier `task_results` dates are cumulative snapshots used for the paper's temporal analysis.

**In this repo** — everything needed to *reproduce* those outputs:

- The pipeline code (`scripts/`)
- O\*NET reference data (`data/onet/`)
- Cleaned + raw MCP scrape inputs (`data/mcp/raw/`)
- Ground-truth / validation sets (`data/mcp/*.csv`)
- Pre-computed Voyage-4-large embeddings (`data/embeddings/`)

### Output Columns — `mcp_results_2026-02-18.csv`

| Column | Description |
|--------|-------------|
| `title` | MCP server name |
| `url` | mcp.so URL |
| `text_for_llm` | Combined description used as LLM input |
| `uploaded_clean` | Upload date (MM-DD-YYYY) |
| `dwa_status` | `selected` / `none` / `not_enough_info` / `not_occ_relevant` / `api_error` |
| `dwas_selected` | Semicolon-separated DWA titles selected by the LLM (up to 15) |
| `n_dwas_selected` | Count of selected DWAs |
| `dwa_response_raw` | Raw LLM response from the DWA-selection step |
| `task_ratings` | `"task text (occupation): rating; ..."` — 1–5 automation rating per task |
| `task_rating_response_raw` | Raw LLM response from the task-rating step |
| `n_tasks_rated` | Number of tasks rated |
| `n_tasks_sent` | Number of tasks sent to the rating prompt |
| `dwas_used_for_tasks` | DWAs that contributed tasks (subset of `dwas_selected`) |

### Output Columns — `task_results_*.csv`

Before aggregating, every individual rating of 1 is **dropped**, and the surviving raw
2–5 ratings are **rescaled onto a 1–5 scale** (`(r - 2) / 3 * 4 + 1`, so raw 2 → 1.00,
3 → 2.33, 4 → 3.67, 5 → 5.00). A (task, occupation) pair whose ratings were *all* 1s
does not appear at all — which is why the 2026-02-18 file has 9,683 rows rather than
the 11,567 pairs that received at least one rating.

| Column | Description |
|--------|-------------|
| `task` | O\*NET task text |
| `occupation` | Occupation title |
| `n_ratings` | Number of MCPs whose rating survived the 1-drop (i.e. rated this task 2–5) |
| `n_rating_1` … `n_rating_5` | How many MCPs gave this task each **raw** 1–5 rating, counted *before* the 1-drop. `n_rating_1` is the only place the discarded 1s are still visible; `n_rating_2 + … + n_rating_5 == n_ratings` |
| `mean_rating` | Mean of the **5 highest rescaled ratings** for this task (all of them if fewer than 5) — not the mean over all raters |
| `median_rating` | Median rescaled rating, over **all** surviving ratings |
| `max_rating` / `min_rating` | Max and min rescaled rating, over all surviving ratings |
| `p25_rating` / `p75_rating` | 25th and 75th percentile rescaled ratings, over all surviving ratings |
| `mcp_titles` | `" \|\| "`-separated sorted list of MCP server titles that rated this task |
| `top_mcps` | Up to 5 highest-rating MCP titles, each with its rating in parentheses. **These parentheticals are on the raw 2–5 scale**, since they are captured before the rescale — so they will not match `mean_rating`'s scale |
| `top_mcp_urls` | mcp.so URLs for the `top_mcps` |

Note that `mean_rating` is the only top-5 statistic — every other distributional column
summarizes *all* surviving ratings. Because a task rated by thousands of MCPs is
summarized by only its 5 best, `mean_rating` sits far above `median_rating` for
widely-rated tasks and the two should not be read as competing averages. The intent is
to measure the best available automation coverage for a task, not the average MCP's.

### Task Rating Scale

| Rating | Meaning |
|--------|---------|
| 1 | No meaningful automation (0–10%) — MCP doesn't address this task |
| 2 | Minimal support (10–30%) — assists with a small component |
| 3 | Partial automation (30–60%) — automates a meaningful portion; human judgment needed |
| 4 | Substantial automation (60–90%) — performs most of the workflow |
| 5 | Near-full automation (90–100%) — executes end-to-end with little human involvement |

---

## Project Structure

```
mcp-onet-task-classification-public/
├── scripts/
│   ├── mcp_scraper.py            # Scrapes mcp.so for new MCP servers
│   ├── data_prep.ipynb           # Cleans raw scrape data + generates embeddings
│   ├── llm_classification.ipynb  # LLM classification pipeline (sync + Batch API)
│   ├── task_aggregation.py       # Canonical task-level aggregation, shared by all
│   │                             #   three aggregation paths in the notebook
│   └── paper_figures_work/
│       └── paper_charts/         # Final paper figure PNGs + generation script
│           ├── generate_paper_charts.py
│           ├── figures.md                 # the four figures + their captions
│           └── *.png                       # rating_distribution, ratings_per_task, dwa_recall, similarity_decay
│
├── data/
│   ├── onet/                          # O*NET reference inputs (public)
│   │   ├── onet_data.csv              # O*NET task–occupation rows (23,850)
│   │   ├── dwa_reference_v30.1.csv    # DWA → IWA → GWA hierarchy
│   │   └── tasks_to_dwas_v30.1.csv    # Task → DWA mapping
│   ├── mcp/
│   │   ├── raw/                       # Scrape inputs to the pipeline
│   │   │   ├── mcp_scraped_2026-02-18.csv  # Full raw scrape (10,255 servers)
│   │   │   └── mcp_data_2026-02-18.csv     # Cleaned MCP data, classified set (10,140)
│   │   ├── mcp_classification_teddy.csv    # Manual ground truth (30 MCPs)
│   │   └── results/                   # Deliverables live on HuggingFace (see results/README.md)
│   └── embeddings/                    # Voyage-4-large .npy arrays (see Embeddings)
│       ├── voyage_dwa_emb.npy              # DWA embeddings (2,083 × 1024)
│       └── voyage_mcp_emb_2026-02-18.npy   # MCP embeddings (10,140 × 1024)
│
├── requirements.txt
└── .gitignore
```

Git-ignored (not in the repo): `.env` (API keys), `data/batch/` (Batch API scratch state), and the large `data/mcp/results/*.csv` deliverables (on HuggingFace).

---

## Setup

### 1. Create a virtual environment and install dependencies

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Create a `.env` file with your API keys

```
OPENAI_API_KEY=sk-proj-...
VOYAGE_API_KEY=pa-...
```

---

## Running the Pipeline

### Step 1 — Scrape new MCPs

```bash
python scripts/mcp_scraper.py
```

- Automatically loads the most recent results file to skip already-classified URLs.
- Outputs `data/mcp/raw/mcp_scraped_YYYY-MM-DD.csv` with only new MCP servers.

### Step 2 — Clean and embed

Open `scripts/data_prep.ipynb` and run all cells.

- **Config cell** (top): set `RAW_SCRAPE_FILE` to the filename from Step 1, or leave as `None` to auto-detect the most recent scrape in `data/mcp/raw/`.
- **Outputs:**
  - `data/mcp/raw/mcp_data_YYYY-MM-DD.csv` — cleaned MCPs
  - `data/embeddings/voyage_mcp_emb_YYYY-MM-DD.npy` — Voyage-4-large embeddings for the new MCPs
  - `data/embeddings/voyage_dwa_emb.npy` — DWA embeddings (generated once; reused on subsequent runs)

### Step 3 — Classify

Open `scripts/llm_classification.ipynb` and run the relevant pipeline section.

- **Config cell** (top): set `MCP_DATA_FILE` and `MCP_EMB_FILE` to the filenames from Step 2. `EXISTING_RESULTS_FILE` auto-detects the most recent `mcp_results_*.csv` in `data/mcp/results/` to merge into.
- **Choose a pipeline:**
  - **Synchronous** ("Run Classification Pipeline" section) — simpler, runs all at once, higher cost per request.
  - **Batch API** ("Batch API Classification Pipeline" section) — 50% cheaper, higher rate limits, async (up to 24h turnaround). Recommended for large runs.
- **Outputs** (both pipelines produce the same format), written into `data/mcp/results/`:
  - `mcp_results_YYYY-MM-DD.csv` — combined (historical + new) classification results
  - `task_results_YYYY-MM-DD.csv` — aggregated task-level statistics over all MCPs

The latest-dated file is the current canonical dataset.

Both pipelines — and the historical-snapshot backfill in the notebook's last
section — aggregate through `scripts/task_aggregation.py`, so all three produce
identical schemas and statistics. Change the aggregation there, never in a
notebook cell.

### Batch API details

The batch pipeline submits all requests to OpenAI's Batch API and polls for completion. Run cells in order: prerequisites → "Batch Config + Output Paths" → generate/upload DWA JSONL → DWA poll → parse → generate/upload task JSONL → task poll → "Parse + Combine + Save" → "Batch Task-Level Aggregation".

**Kernel-restart safe:** intermediate state is saved to `.pkl` files in `data/batch/`. If the kernel restarts, re-run the prerequisite cells, set `DWA_BATCH_ID` / `TASK_BATCH_ID` manually, and continue from the poll cell. The pipeline auto-retries any `api_error` rows from a partial run.

---

## O\*NET Hierarchy

```
GWA (General Work Activity)           — e.g., "Processing Information"
  └─ IWA (Intermediate Work Activity) — e.g., "Compile records, documentation, or other data."
       └─ DWA (Detailed Work Activity) — e.g., "Compile operational data."
            └─ Task                    — e.g., "Compile information about flights from flight plans..."
                 └─ Occupation         — e.g., "Aircraft Pilots and Copilots"
```

Classification works bottom-up: the pipeline selects DWAs, then retrieves and rates the tasks beneath them.

---

## Embeddings

Pre-computed embeddings are committed in `data/embeddings/` so the pipeline can run without re-paying the Voyage API. They are regular files (not Git LFS).

- **Model:** `voyage-4-large` (Voyage AI, 1024-dim) — requires `VOYAGE_API_KEY` to regenerate
- `voyage_dwa_emb.npy` — DWA embeddings, **2,083 × 1024** (generated once; never changes)
- `voyage_mcp_emb_2026-02-18.npy` — MCP embeddings for the full classified set, **10,140 × 1024**, aligned row-for-row to `data/mcp/raw/mcp_data_2026-02-18.csv`

To regenerate (e.g. after adding new MCPs), run the embedding section of `data_prep.ipynb`.

---

## Validation & Ground Truth

- `data/mcp/mcp_classification_teddy.csv` — 30 MCPs manually classified with the full GWA/IWA/DWA/task hierarchy and deployability scores. The human ground-truth set.
- `scripts/paper_figures_work/paper_charts/generate_paper_charts.py` — regenerates the four paper figures, including the validation that retrieving the top-80 DWAs by embedding similarity recovers the hand-labeled tasks (`dwa_recall.png`, ≈ 47.8% at K=80) and the MCP→DWA cosine-similarity decay (`similarity_decay.png`). Run it with:
  ```bash
  python scripts/paper_figures_work/paper_charts/generate_paper_charts.py
  ```
  `dwa_recall.png` / `similarity_decay.png` run from the data in this repo. The two rating-distribution figures (`rating_distribution.png`, `ratings_per_task.png`) additionally read the result deliverables, so download `mcp_results_2026-02-18.csv` and a `task_results_*.csv` from the [HuggingFace dataset](https://huggingface.co/datasets/theodorewright11/mcp-onet-task-classification-public) into `data/mcp/results/` first.

---

## Key Statistics

From the canonical run (2026-02-18 snapshot, 10,140 MCP servers):

| Metric | Value |
|--------|-------|
| MCPs classified | 10,140 |
| MCPs with DWA selections | 10,133 |
| Total individual task-rating pairs | 1,205,077 |
| Unique (task, occupation) pairs after dropping rating-1s | 9,683 |
| Unique DWAs in O\*NET | 2,083 |
| O\*NET task–occupation rows | 23,850 |

---

## Citation

If you use this pipeline or dataset, please cite the accompanying paper:

> Wright, T., Schwarze, A. C., & Boyd, Z. M. (2026). *Mapping AI Exposure Across the U.S. Workforce: Evidence from Millions of AI Conversations.*
