# Project Roadmap: Query-Adaptive Retrieval for MS MARCO

## 1. Project in one sentence

Build and compare search pipelines for MS MARCO passage retrieval, combining sparse retrieval, dense retrieval, LLM query expansion, rank fusion, and reranking; then decide whether one pipeline is best overall or whether a query-level router can choose a better pipeline for each query.

## 2. Research questions

1. How do sparse BM25 and dense embedding retrieval compare on the same MS MARCO queries?
2. Does LLM query expansion improve either retriever, and which prompting strategy works best?
3. Does fusing sparse and dense rankings improve recall or final ranking quality?
4. Does reranking improve the strongest candidate-generation pipelines?
5. Is one fixed pipeline best overall, or can a query-level router improve quality while controlling latency and compute?
6. What kinds of queries benefit from each method, and when does expansion or routing hurt?

## 3. Scope and experimental discipline

This is a modular comparison, not an attempt to run every possible combination at once. Each stage adds one component while keeping the other settings fixed. Start with reliable baselines and an end-to-end sparse retrieval result, then add dense retrieval, expansion, fusion, reranking, and routing in that order.

The core project is complete when it has:

- Reproducible BM25 and dense retrieval baselines.
- At least two LLM expansion prompts, with generated outputs cached.
- Sparse+dense rank fusion.
- One cross-encoder reranker evaluated on a fixed candidate set.
- A fair comparison of fixed pipelines and, if time permits, a learned pipeline router.
- Final evaluation on held-out TREC DL 2019 and DL 2020, plus error analysis and a report.

Full-collection dense indexing, many LLMs, many rerankers, and a large exhaustive pipeline grid are stretch work. Do not let them delay baselines, caching, or final evaluation.

## 4. Data and benchmark

### Main collection

- **MS MARCO Passage Ranking**: roughly 8.8 million passages. Each passage has a passage ID and text.
- Use the same collection and passage IDs for all systems.
- Store the collection as a versioned Kaggle Dataset or another shared, read-only input. Do not make separate copies for each notebook unless needed.

### Query splits

Use fixed, documented query IDs and save the exact split files in the project artifacts.

- **Router training:** a seeded sample of about 1,000 MS MARCO training queries, with their training relevance labels. If the schedule allows, increase this sample.
- **Development:** a seeded sample of about 300 judged MS MARCO dev queries. Use this only for tuning and model selection.
- **Final test:** judged TREC DL 2019 and 2020 passage topics and official qrels. These are final evaluation sets, not tuning sets.

Record the random seed, source file, filtering rule, query count, and qrels source. Keep few-shot examples disjoint from router training where practical. Never train or tune the router on DL19/DL20 results.

### Evaluation measures

- **Primary:** nDCG@10 on TREC DL19 and DL20.
- **Also report:** MAP and Recall@1000 for first-stage retrieval; Recall@100 or Recall@50 before reranking; MRR@10 on MS MARCO dev/train-style queries where judgments are mostly binary and sparse.
- Use official qrels and a consistent evaluator such as `ir_measures`/`trec_eval`.
- Report per-query scores and paired significance tests where sample sizes support them. A non-significant difference is not evidence that two systems are identical.

## 5. Core tools and platform

- **Kaggle Notebooks:** run retrieval and generation workloads. Use a CPU notebook for most BM25/evaluation work and a GPU notebook for LLM generation and neural models if GPU access is available.
- **Pyserini + Lucene:** retrieve with BM25 and, where supported by the selected index, RM3. Use a Pyserini prebuilt MS MARCO passage index to avoid indexing the full collection from scratch.
- **Dense encoder:** choose one publicly available sentence embedding model for the first dense baseline, such as `intfloat/e5-base-v2` or a BGE base model. Freeze the model/version and its query/document prefixes and normalization settings. Do not use “LCA” until the intended model is clarified; it is not a specific dense retrieval model name in this plan.
- **Vector search:** use FAISS for a manageable local index, or a Pyserini-supported dense retrieval route if it fits the chosen model and environment. Record index type, precision, and parameters.
- **LLM generation:** one small open instruction model for all prompt comparisons. A Qwen 3 4B instruct model is the initial candidate from the supplied plan; first check the actual Kaggle accelerator and memory. If it does not fit reliably, choose one smaller model and keep it fixed across prompts.
- **Reranker:** one cross-encoder such as `cross-encoder/ms-marco-MiniLM-L-6-v2` for the first reranking experiment.
- **Fusion:** Reciprocal Rank Fusion (RRF), with its parameter fixed in advance or selected only on dev.
- **Analysis:** Python, pandas, scikit-learn, SciPy, and `ir_measures`.
- **Versioning:** Git for code/configuration; Kaggle Notebook versions and private Kaggle Datasets for large shared artifacts.

## 6. System components

### A. Sparse retrieval

1. **BM25:** primary lexical baseline using the prebuilt Pyserini index. Fix and record BM25 parameters (start with Pyserini defaults or the documented reproduction settings) and use the same settings in every run.
2. **BM25 + RM3:** classic pseudo-relevance feedback baseline. Tune RM3 parameters on dev only.

Save top 1,000 results in TREC run format for each query and system. Verify baseline numbers against a published Pyserini reproduction when possible before proceeding.

### B. Dense retrieval

1. Encode every collection passage once with the selected embedding model and cache the vectors/index.
2. Encode each query with the model’s documented query format.
3. Retrieve top 1,000 candidates using inner product or cosine similarity, matching the model’s recommendation.
4. Report index build time, storage size, and retrieval settings.

Use one dense model first. Additional embedding models are a stretch comparison, not a prerequisite. If full collection encoding/storage is impractical on Kaggle, use a documented, fixed passage subset for development only; do not compare subset results to full-collection results as if they were equivalent. Prefer a full-collection final run if feasible.

### C. LLM query expansion

For each query, generate a pseudo-document and append it to the query before retrieval. Cache by model, prompt version/hash, strategy, and query ID. Save raw output, parsed expansion, token counts, runtime, and generation settings. Resume from cache after a Kaggle session ends.

Compare these prompt strategies using the same model:

- **QE0:** no expansion (control).
- **QE1, Query2doc:** few-shot prompt with four MS MARCO query/passage examples; ask for a short passage that answers the query.
- **QE2, direct prompt:** zero-shot instruction to write a concise answer passage for the query.
- **QE3, grounded prompt:** show the query and top BM25 passages; ask for a passage grounded in that context.
- **Optional QE4, reasoning then passage:** ask for brief reasoning followed by a clearly marked passage; retrieve with only the passage, never the reasoning.

Generation defaults: deterministic decoding (`do_sample=False`), fixed seed, and bounded output length. Choose final prompts on dev and freeze prompt text before final test runs. Log model ID/revision, package versions, prompt text/hash, and decoding configuration.

Test query repetition weights (for example n in {1, 3, 5, 10}) on dev. The expanded BM25 query is the original query repeated n times plus the pseudo-document. Decide whether n is shared or prompt-specific on dev, then freeze it for DL19/DL20.

Run at minimum BM25+QE1, BM25+QE2, and BM25+QE3. Applying QE to dense retrieval is a separate experiment: generated text can alter embedding meaning, so do not assume it helps. Include it only after sparse expansion is working.

### D. Rank fusion

Fuse ranked lists rather than raw scores because BM25 and dense scores are on different scales. Start with:

- BM25 + dense using RRF.
- BM25+QE1 + dense using RRF.
- Optionally, the best dev-selected expanded BM25 run + dense.

Use the same candidate depth for each branch. Record RRF settings and compare against each component alone. Do not use final test results to choose the fusion parameter.

### E. Reranking

Rerank a fixed candidate set (start with top 100 or top 200) from each selected candidate generator using the original query and passage text. Compare:

- BM25 candidates, before and after cross-encoder reranking.
- Dense candidates, before and after reranking.
- Fused candidates, before and after reranking.
- Optionally, expanded BM25 candidates, before and after reranking.

Measure candidate Recall@K before reranking as well as nDCG@10 after reranking. A reranker cannot recover relevant passages that candidate generation failed to retrieve. Keep reranking candidates and model fixed across comparisons.

## 7. Experiment ladder

| Stage | Experiments | Purpose / checkpoint |
|---|---|---|
| 0. Data and setup | MS MARCO files, qrels, fixed splits, Kaggle storage, versions | All inputs are reproducible and accessible to both teammates. |
| 1. Sparse baseline | BM25; BM25+RM3 | Verify index, run format, and evaluator. |
| 2. Dense baseline | One embedding model over the same passage collection | Establish standalone neural retrieval quality and cost. |
| 3. Query expansion | BM25+QE1/QE2/QE3; tune n and prompts on dev | Identify which prompting methods help lexical retrieval. |
| 4. Fusion | BM25+dense RRF; expanded BM25+dense RRF | Test whether complementary rankings help. |
| 5. Reranking | Rerank selected BM25, dense, and fused candidate sets | Measure candidate recall and final ranking quality. |
| 6. Best fixed pipeline | Choose one fixed pipeline using dev results | Establish the strongest deployable global choice. |
| 7. Query-level router | Predict which candidate pipeline to run for each query | Test whether adaptive selection beats the best fixed pipeline. |
| 8. Final analysis | DL19/DL20 evaluation, significance, failure cases, cost | Answer research questions and package honest conclusions. |

At each stage, keep the best validated earlier system as a control. If a stage is late or too expensive, stop at the last complete stage and clearly mark later stages as future work.

## 8. Fixed winner versus query-level routing

Report both questions separately:

### Which fixed pipeline wins overall?

Select the best fixed pipeline using development results. Evaluate that frozen choice on DL19 and DL20. This is the simpler and more reliable result for a small course project.

### Can a router choose per query?

For each training query, run the candidate pipelines and compute their per-query utility (for example RR@10 on sparse-judgment data). Create a training target that identifies the best pipeline, resolving ties toward the cheaper pipeline, or train a model to predict each pipeline’s score and choose the highest predicted utility. The latter avoids arbitrary labels when metrics tie.

Candidate router features must be available at decision time. Start with query length, token/IDF statistics, BM25 top score and score gaps, and optionally a cheap dense score or score agreement. Features from generated text are allowed only if generation happens before routing; if so, account for that generation cost because the router may no longer save it. Do not give the router features that require running every expensive pipeline unless the experiment explicitly measures that cost.

Start with logistic regression or a small gradient-boosted tree. Train on MS MARCO train queries, select features/model on dev, and evaluate once on DL19/DL20. Compare:

- Best fixed pipeline selected on dev.
- Router-selected pipeline.
- Always BM25 and other useful fixed controls.
- Oracle upper bound (best observed pipeline per test query; report only, never deploy or tune against it).

Report retrieval quality **and** the expected compute/latency cost. A router that raises quality but runs every system for every query is not a cost-saving router. A router that fails to beat the best fixed system is still an informative result; report its gap to the oracle and failure analysis.

## 9. Kaggle execution and data handoffs

- Keep notebooks thin: notebooks call versioned scripts from the Git repository.
- Use separate notebooks if the two people need independent GPU sessions: retrieval/evaluation and generation/dense encoding. Agree on one configuration file and artifact schema.
- Read attached Kaggle Dataset inputs from `/kaggle/input` and write mutable work to `/kaggle/working`.
- Checkpoint cache files after every batch. A session restart must not require regenerating completed LLM outputs or embeddings.
- Save outputs as a Kaggle Notebook version or private Kaggle Dataset version so the teammate can attach the artifact as input. Do not rely on a shared live session or an unsaved working directory.
- Enable internet only when downloading packages/models/indexes is needed. Check Kaggle’s current accelerator availability, session limits, storage, and dataset sharing settings at project start; these can change.
- Use Kaggle Secrets for credentials. Never commit API keys, access tokens, or private credentials to Git or a notebook.

Suggested artifact layout:

```text
project/
  config.yaml
  src/
    make_splits.py
    retrieve_sparse.py
    encode_dense.py
    generate_expansions.py
    fuse_runs.py
    rerank.py
    train_router.py
    evaluate.py
    analyze.py
  data/                 # small metadata/split files; large collection is external
  cache/                # generation JSONL and dense vectors/index metadata
  runs/                 # TREC run files
  results/              # metric tables, costs, router predictions
  report/
  README.md
```

## 10. Two-person work split

### Person A: data, retrieval, fusion, evaluation

- Prepare and verify collection references, topics, qrels, and seeded splits.
- Run BM25/RM3 and dense retrieval baselines.
- Save top passages/features needed for grounded prompts and routing.
- Run expanded retrieval, fusion, and reranking using B’s cached generations.
- Own evaluation scripts, per-query results, significance, and failure analysis.

### Person B: generation, prompt experiments, and router

- Set up the Kaggle GPU workflow and test model fit/runtime.
- Implement prompts, generation, parsing, cache/resume, and cost logging.
- Produce the pseudo-documents for each split and share versioned artifacts.
- Build router features/model using A’s per-query scores; evaluate only after model/settings are fixed on dev.

### Shared responsibilities

- Agree on split IDs, file formats, config, model versions, and metric definitions before experiments.
- Review results and write the methods, limitations, and report together.
- Do not edit the same artifact independently; use Git commits for code and versioned Kaggle outputs for large data/results.

## 11. Required outputs

1. Reproducible source code and a README with setup/run instructions.
2. Split manifests, configuration, model/prompt versions, and package versions.
3. Cached pseudo-documents and generation cost/runtime logs.
4. Dense index/encoder details and build/retrieval costs, where run.
5. TREC-format run files for each evaluated method.
6. Main results table for dev and final DL19/DL20, with per-query scores.
7. Fusion and reranking ablations, including candidate Recall@K.
8. Router table, selected pipelines, cost estimates, and oracle comparison if router completed.
9. Win/tie/loss counts, paired tests, and a small qualitative error analysis.
10. A report section listing what ran, what did not run, limitations, and future work.

## 12. Definition of done

The project is ready to submit when another person can follow the README, reproduce the core results from the saved inputs/caches, understand which split was used for each decision, and see a fair final comparison on DL19/DL20. Every conclusion must match the experiments actually completed.
