# IT550 project: query-adaptive retrieval on MS MARCO

Search pipelines over the full MS MARCO v1 passage collection (8.8M passages), built from BM25, RM3, SPLADE++, BGE
dense retrieval, LLM query expansion (GPT-3.5 query2doc and Qwen3-4B), rank fusion (RRF) and cross-encoder
reranking, plus a query-level router that picks a pipeline per query. Final test on TREC DL19 and DL20.

**Start here:** the report [report/IT550_Project_Report.pdf](report/IT550_Project_Report.pdf), then
[results/RESULTS.md](results/RESULTS.md) for every run step by step.

| File | What |
|---|---|
| [report/IT550_Project_Report.pdf](report/IT550_Project_Report.pdf) | Final report (source: `report/REPORT.md`) |
| [RUN_PLAN.md](RUN_PLAN.md) | Which notebook to run on Kaggle, with which inputs, in which order |
| [results/RESULTS.md](results/RESULTS.md) | All results, step by step (raw tables in `results/raw/`) |
| [CLAUDE.md](CLAUDE.md) | Decisions, conventions and the dated work log |
| `src/` | Notebook sources and shared helpers (`irlib.py`). Edit these |
| `notebooks/` | Built notebooks to upload to Kaggle (`python build_notebooks.py`) |

Large files (collection, vectors, run files) live on Kaggle, not in this repository.
