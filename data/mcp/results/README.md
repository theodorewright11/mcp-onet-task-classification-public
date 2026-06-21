# Results — hosted on HuggingFace

The full classification deliverables are **not committed to this repository**
because they are large (the per-MCP results file is ~186 MB, over GitHub's
100 MB file limit). They are hosted on HuggingFace:

**https://huggingface.co/datasets/theodorewright11/mcp-onet-task-classification-public**

The deliverables there are:

| File | Description |
|------|-------------|
| `mcp_results_2026-02-18.csv`  | Per-MCP classification results (DWA selections + per-task automation ratings). |
| `task_results_2026-02-18.csv` | Task-level statistics aggregated across all MCPs (full set). |
| `task_results_2025-04-24.csv`, `task_results_2025-05-24.csv`, `task_results_2025-07-23.csv` | Earlier cumulative snapshots used for the paper's temporal analysis. |

Column dictionaries for both file types are in the top-level [`README.md`](../../../README.md).

Running the pipeline (see the top-level README) writes new
`mcp_results_*.csv` / `task_results_*.csv` files into this folder; they are
git-ignored by design.
