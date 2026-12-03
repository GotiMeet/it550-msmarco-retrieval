# IT550 project: query-adaptive retrieval on MS MARCO

Search pipelines over the full MS MARCO v1 passage collection (8.8M passages), built from BM25, RM3, SPLADE++, BGE
dense retrieval, LLM query expansion (GPT-3.5 query2doc and Qwen3-4B), rank fusion (RRF) and cross-encoder
reranking, plus a query-level router that picks a pipeline per query. Final test on TREC DL19 and DL20.

**Start here:** [HANDOVER.md](HANDOVER.md) (how we work, what is done, what is next).

| File | What |
|---|---|
| [HANDOVER.md](HANDOVER.md) | Overview for anyone joining |
| [RUN_PLAN.md](RUN_PLAN.md) | Which notebook to run on Kaggle, with which inputs, in which order |
| [results/RESULTS.md](results/RESULTS.md) | All results so far, step by step |
| [CLAUDE.md](CLAUDE.md) | Decisions, conventions and the dated work log |
| `src/` | Notebook sources and shared helpers (`irlib.py`). Edit these |
| `notebooks/` | Built notebooks to upload to Kaggle (`python build_notebooks.py`) |

Large files (collection, vectors, run files) live on Kaggle, not in this repository.
