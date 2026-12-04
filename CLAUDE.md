# CLAUDE.md

# IT550 Project: Query-adaptive retrieval for MS MARCO passages

New session or new account? Start with HANDOVER.md (how we work, what is done, what is next).

## What this project is
Course project for IT550 (Information Retrieval), team of two. Full plan: PROJECT_ROADMAP.md (read it
before changing scope). Deliverable: code, run files, results and a report.
Deadline: TBD (fill in). Time is short, so download prebuilt assets instead of computing them.

Build several search pipelines over MS MARCO v1 passages (8,841,823 passages) from building blocks:
sparse retrieval, dense retrieval, LLM query expansion, rank fusion and cross-encoder reranking.
Then answer: is one fixed pipeline best, or can a query-level router pick a better pipeline per query?

## Research questions (from the roadmap)
1. BM25 vs dense retrieval on the same queries.
2. Does LLM query expansion help, and which prompt works best?
3. Does sparse+dense fusion (RRF) help?
4. Does reranking improve the strongest candidate sets?
5. Best fixed pipeline vs a learned query-level router (quality AND cost).
6. Which kinds of queries gain from each method; when does expansion/routing hurt?

## How we work
- Claude writes the notebooks; the user runs them on Kaggle and pastes back outputs/errors.
  So every notebook must: print what it did, print timings, and say what file it wrote and where.
- Before each run, Claude tells the user: accelerator (CPU / GPU T4 x2), Internet on/off,
  which Kaggle Datasets to attach as input, and what to save as a Dataset afterwards.
- The user is learning IR: explain what was done and why in plain language; define IR terms
  (qrels, nDCG, RRF, RM3, ...) the first time they appear.
- Prior work to reuse: ../202303024_lab12 (BM25 + MiniLM dense + RRF + fine-tuned cross-encoder on
  Kaggle T4 x2, sharded FAISS search, CE fine-tuning loop) and ../202303024_lab13 (FAISS HNSW/IVF).

## Platform: Kaggle (verify numbers in notebook 00; Kaggle changes limits)
- GPU: T4 x2 (16 GB each, NO native bf16, use fp16). ~30 GPU h/week, sessions max ~12 h.
- RAM ~29-30 GB. /kaggle/working is persisted output, ~20 GB limit. Scratch disk (/tmp) is larger
  but wiped at session end. Attached inputs are read-only under /kaggle/input/<dataset>/.
- Long runs: Save Version -> "Save & Run All (Commit)" so it runs in the background.
- Hand-off between notebooks = private Kaggle Datasets created from a notebook's output
  ("New Dataset" from the saved version's Output tab), then attached as input to the next notebook.
- Secrets (HF token if ever needed): Kaggle Secrets only. Never in code or Git.

## Data
- Collection + MS MARCO queries/qrels: official collectionandqueries.tar.gz
  (https://msmarco.z22.web.core.windows.net/msmarcoranking/collectionandqueries.tar.gz), as in lab12.
- TREC DL19 / DL20 passage topics + qrels: via Pyserini (topics "dl19-passage", "dl20";
  qrels "dl19-passage", "dl20-passage"). 43 and 54 judged queries, GRADED labels 0-3.
  For binary measures (MAP, Recall, MRR) on DL, relevant = label >= 2 (TREC convention).
- Splits (seed 42, written once by notebook 00, then frozen). All from MS MARCO dev.small (6,980 judged
  queries), shuffled once with seed 42 (order saved in devsmall_shuffled_qids.txt):
  - dev = first 300 (tuning and model selection), rtrain = next 1,000 (router training).
    To grow rtrain later, take the next qids in that saved order.
  - test = DL19 (43 judged queries) + DL20 (54).
  - Why dev.small and not train for the router (decided 2026-11-30): BGE, SPLADE and the cross-encoder were
    trained on MS MARCO train queries, so their per-query scores there are inflated; a router trained on
    them learns the wrong lesson and does worse on DL19/DL20. dev.small also has query2doc pseudo-docs.
  - Training data for fine-tuning (cross-encoder, LoRA) = MS MARCO train queries only.
  NEVER tune anything on DL19/DL20. Few-shot prompt examples come from MS MARCO train (saved by notebook 00).

## Prebuilt assets (download, don't compute). Sizes = download (compressed) size.
| What | Pyserini name / source | Size | Used for |
|---|---|---|---|
| BM25 inverted index (stores raw text) | msmarco-v1-passage | 2.2 GB | BM25, BM25+RM3, BM25+QE, passage text lookup |
| SPLADE++ ED impact index | msmarco-v1-passage.splade-pp-ed (query encoder runs on CPU via ONNX) | 2.1 GB | learned-sparse retriever (cheap extra) |
| BGE-base-en-v1.5 vectors (Faiss flat, fp32, 768-d) | msmarco-v1-passage.bge-base-en-v1.5 | 25.2 GB | dense retrieval |
| Query2doc pseudo-docs (GPT-3.5 text-davinci-003) | HF dataset intfloat/query2doc_msmarco, read as Parquet from `resolve/refs%2Fconvert%2Fparquet/plain_text/<split>/0000.parquet` (splits train 142 MB, validation, test, trec_dl2019, trec_dl2020); `load_dataset` fails (old script) | small | free extra expansion "QE-q2d", reference for our prompts |
| Optional: doc2query-T5 expanded BM25 index | msmarco-v1-passage.d2q-t5 | 0.8 GB | stretch only |

Dense plan: the 25 GB fp32 Faiss index does NOT fit in RAM (fp32 = 27 GB). One-time notebook 02a
streams the download, converts the vectors to fp16 (8.8M x 768 x 2 B = 13.6 GB, fits /kaggle/working)
plus the row->passage-id file, and we save that as a private Dataset "bge-msmarco-fp16".
Every later session attaches it; search is exact inner product in shards (lab12 code).
BGE queries need the prefix "Represent this sentence for searching relevant passages: "; passages none;
vectors are normalized, so inner product = cosine.
Rejected: Lucene HNSW bge indexes (26-31 GB, also too big); encoding 8.8M passages ourselves (hours of GPU).

## Fine-tuning and precision (LoRA vs QLoRA)
- LLM for expansion: Qwen/Qwen3-4B-Instruct-2507 (non-thinking model), fp16 for generation (~8 GB per T4,
  one copy per GPU, queries split across the two GPUs). T4 has no bf16, so always fp16.
- LLM fine-tuning (notebook 03b): teach Qwen3-4B to write query2doc-style pseudo-docs, trained on
  (MS MARCO train query -> GPT-3.5 pseudo-doc) pairs from intfloat/query2doc_msmarco. Result = prompt "QE-ft".
  - Main: LoRA on the fp16 base model (4B fits a 16 GB T4 with gradient checkpointing; faster than QLoRA,
    no quantization error). Adapters in fp32, autocast fp16.
  - Fallback: QLoRA = 4-bit NF4 base (bitsandbytes) + LoRA adapters, if 16-bit LoRA runs out of memory or
    if we switch to Qwen3-8B (doesn't fit a T4 in fp16). Slower per step, slightly lower quality.
  - 8-bit LoRA: skip (slower than both, no memory need here).
  - Optional ablation for the report: LoRA vs QLoRA (GPU memory, time/step, retrieval quality of QE-ft).
  - Training queries come from MS MARCO train only (disjoint from dev.small and DL by construction).
- Cross-encoder (22M params): full fine-tuning with fp16 AMP (lab12 loop). LoRA is pointless at this size.
- Stored dense vectors: fp16 (main). int8 (6.8 GB) allowed if RAM is tight. 4-bit vector quantization
  (PQ/SQ4) loses recall: only as an optional ablation, never for main results.

## Pipelines = combinations of cached building blocks
Compute each block ONCE per query split and cache it; combinations are then cheap (fusion and evaluation
are seconds on CPU). That is how we "try all combinations" without re-running models.
- First stage (top-1000 runs): BM25, BM25+RM3, BM25+QE{1,2,3,q2d}, Dense(BGE), Dense+QE{best}, SPLADE++.
- Fusion: RRF over any 2-3 first-stage runs (c chosen on dev only).
- Rerank: cross-encoder on top-100 of selected candidate runs (pretrained and fine-tuned).
- Router: per query, choose one pipeline from a short list; features must be available before running
  the expensive pipelines; report cost as well as quality; oracle = upper bound only.

## Code layout and notebooks
- src/irlib.py = shared helpers (single source of truth). src/nbXX_*.py = notebook sources, cells split by
  `# %%` (as in lab12). A line `# %% irlib` inserts irlib.py as a cell, so every notebook is self-contained
  on Kaggle (no extra dataset to keep in sync).
- Build: `python build_notebooks.py` -> notebooks/XX_*.ipynb. Edit the .py sources, never the .ipynb.
- Kaggle may mount datasets at /kaggle/input/<slug> or deeper; irlib.find_input(slug, marker) finds it by name, else by a marker file (irp-base: manifest.json).

One notebook per stage:
| # | Notebook | Hardware | Inputs | Outputs (-> Dataset) |
|---|---|---|---|---|
| 00 | 00_setup_data | CPU, internet | - | splits, queries, qrels, collection, q2d pseudo-docs, env report -> irp-base |
| 01 | 01_sparse | CPU, internet | irp-base (+ 03 output later) | runs/<split>__{bm25,rm3,splade,bm25+q2d}.trec, results/01_* (notebook output) |
| 02a | 02a_dense_vectors (one-time) | CPU, internet | irp-base (check only) | bge_fp16.npy + docids.txt + bge_meta.json (notebook output) |
| 02b | 02b_dense | GPU T4 (fast) or CPU | irp-base, 02a output (+ 03 output) | runs/<split>__{bge,bge+<qe>}.trec (notebook output) |
| 03 | 03_llm_expansion | GPU T4 x2 / Colab T4, internet | 03a output (qe_inputs.json) | qe/qwen3-4b.jsonl: qe1 few-shot, qe2 zero-shot, qe3 BM25-grounded (notebook output) |
| 03a | 03a_qe_inputs | CPU | irp-base, 01 output | qe_inputs.json (queries, few-shot, BM25 top-3 texts; 3 MB, portable to Colab) |
| 03b | 03b_llm_lora | GPU (1 used), internet | 03a output | LoRA (lora16) or QLoRA (qlora4) adapter + qe/qwen3-4b-qeft(4).jsonl + 03b_*_summary.json |
| 04 | 04_fusion_rerank | GPU T4 x2 (CPU = hours) | irp-base, 01 + 02b outputs | ce/pool.tsv (union of top-100 of all first-stage + RRF runs), ce/scores_pretrained.tsv (resumable), 04_settings.json |
| 04b | 04b_ce_finetune | GPU | irp-base, 01 + 04 outputs | CE fine-tuned on 10k train queries (BM25 negatives 21-100, lr grid {2e-6,7e-6} on dev) -> ce/scores_finetuned.tsv |
| 05 | 05_combine_router_eval | CPU | irp-base + all outputs | all pipelines (first-stage, RRF, >ce, >ceft) on all splits, dev leaderboard + cost, best fixed, router (rtrain/dev), DL19/DL20 final, RQ tables, gains by query type |
Run order and GPU-queue workarounds: RUN_PLAN.md. Hand-off: only irp-base (and irp-qe if 03 ran outside a Kaggle commit) is a Kaggle Dataset. Later notebooks attach earlier notebooks' OUTPUT directly
(Add Input -> Your Work -> Notebooks); expansion files are found by folder name prefix "03"/"irp-qe".
Why separate: different hardware per stage (don't burn GPU quota on CPU work), 12 h session cap, a crash
loses one stage not everything, cached outputs let both teammates work in parallel.

## Conventions
- Query IDs = official MS MARCO / TREC qids (strings). Passage IDs = official pids.
- Run files: TREC format `qid Q0 pid rank score run_name`, top-1000 for first stage, top-100 for reranked.
- Run names: `<split>__<pipeline>` e.g. dev__bm25, dev__bm25+qe2, dev__rrf(bm25,bge), dev__rrf(bm25,bge)>ce.
- Expansion cache: JSONL, one line per (model, prompt_id, qid): raw output, parsed text, tokens, seconds,
  decoding settings, prompt hash. Notebooks skip work already in the cache (resume after a crash).
- Evaluate with ir_measures: nDCG@10 (primary, DL19/DL20), MRR@10 (MS MARCO dev), MAP, R@100, R@1000.
  Paired t-test per query for comparisons.
- Fixed BM25 params: k1=0.82, b=0.68 (as lab12). Decoding: greedy (do_sample=False), fixed max_new_tokens.

## Rough sanity targets (approximate published numbers; verify against Pyserini reproduction pages)
BM25 DL19 nDCG@10 ~0.50, DL20 ~0.49; SPLADE++ED ~0.73 / ~0.72; BGE-base ~0.70 / ~0.68;
BM25+query2doc (GPT-3.5) DL19 ~0.66. If our baseline is far off, stop and debug before moving on.

## Open decisions (ask the user; don't decide silently)
- Whether to include SPLADE++ (cheap, strong) in the main comparison or as an extra.
- Which prompts are final (QE1 query2doc few-shot, QE2 zero-shot, QE3 BM25-grounded, QE4 optional).
- CE and LoRA fine-tuning: how many train queries/pairs (decide in 04 / 03b from time per step).

## Status (update after every task)
- [x] 00 setup/data   - [x] 01 sparse (run 3: q2d, qe1-qe3)   - [x] 02a vectors   - [x] 02b dense (rerun with irp-qe done)
- [x] 03 expansion (interactive run -> dataset irp-qe)    - [x] 03b LoRA+QLoRA (Poojan)   - [x] 04 fusion+CE scores   - [x] 04b CE fine-tune   - [x] 05 combine/router/eval (final run 3)   - [x] report (v2)
- [ ] presentation 2026-12-05 (deck = claude.ai artifact; prep notes ../IT550_presentation_prep.md, outside the repo)

## Log (newest first; date, what was done, result, next step)
- 2026-12-05: Pulled Poojan's final commits (73da9e5, d2b6efe): 01/02b with qeft/qeft4, 04 run 2, 04b, final 05
  (576 pipelines), report v2; checked against RESULTS.md 7b/7c, consistent. Final: best fixed (dev)
  rrf(bge,bm25+qeft4)>ce .750 (1,646 ms); recommended rrf(bge,rm3)>ce .748 (344 ms, p=.20); router .744; oracle .810.
  Small open points for Poojan: README links the v1 report PDF; report 6.4 says fusion R@100 "up to 0.947" (table
  max .9417). Made the 18-slide presentation deck (claude.ai artifact) and a study guide with viva Q&A and code map.
- 2026-12-04: 05 v1 done (929 s, 216 pipelines). Best fixed (dev) rrf(bge,rm3)>ce: DL19+20 nDCG@10 .748 at 342 ms;
  best on DL rrf(bge+qe2,splade) .770 (p=.065 vs best fixed); router .744 (p=.30, 2.6x cost), oracle .808.
  Recorded RESULTS.md 7a + raw/05_*_run1.*. Poojan's report commits f574ebc, 3586176 are on origin.
  Plan: Poojan writes 6.4-6.7/abstract/discussion from 7a now, then runs 04b on his GPU after 04 v2.
- 2026-12-04: Poojan's 03b done (lora16: satanipoojan123/03b-llm-lora v2; qlora4: .../03b-llm-qlora v1, both
  shared with Meet). QLoRA: -35% peak GPU memory (6.79 vs 10.49 GB), +19% s/step, 2.4x slower generation,
  val loss 1.334 vs 1.314. Recorded RESULTS.md step 6a + raw/03b_*_summary_run1.json. Fixed step 4c gain
  range to +0.10-0.18 (Poojan's check). 01 can now reuse runs from its own earlier output (attach it as an
  input): only new pipelines are computed (tested locally with a fake Pyserini). Next: push, then re-run
  01 (+own output, +both 03b outputs) and 02b (+both 03b outputs), then 04 (+own output: resumes CE scores)
  and 05.
- 2026-12-04: 04_fusion_rerank v1 done in 509 s on 2xT4: 12 runs, 96 fusions, pool 544,485 pairs (390/query),
  CE ~2,100-2,400 pairs/s. Dev: no fusion beats SPLADE alone (best rrf(bge,splade) .3919 vs .4012 MRR@10);
  CE helps every list (BM25 .2314->.3845, SPLADE .4012->.4154 = best so far). Recorded RESULTS.md step 5,
  results/raw/04_*_run1.*. Started 05_combine_router_eval v1 (CPU) with irp-base, irp-qe, 01, 02b, 04.
- 2026-12-04: 01_sparse v3 done (2864 s, all 4 expansion sets). BM25+qe: dev MRR@10 qe2 .2735, qe1 .2709,
  q2d .2558, qe3 .2537 (n=10 for Qwen, 5 for q2d); DL19/DL20 nDCG@10 q2d .6748/.6374 best, qe2 .6474/.6012.
  Recorded in RESULTS.md step 4c + results/raw/*_run3.*. Attached 01 v3 output to 04_fusion_rerank and
  started Version #1 on GPU T4 x2 (not queued). Next: record 04, attach 01 + 04 outputs to 05.
- 2026-12-04: Poojan's 03b failed in get_peft_model: new peft rejects Kaggle's preinstalled torchao 0.10
  (ImportError). Fix: 03b install cell now runs `%pip uninstall -y -q torchao` before installing peft.
  Added irlib.with_retries (3 tries, 60 s apart; also retries when Pyserini returns None) around the
  prebuilt BM25/SPLADE index downloads in 01 and 04b (HF sometimes answers 502). Reviewed
  report/REPORT.md: all checked numbers/settings/references correct; 5 wording fixes sent to Poojan.
  Interactive Kaggle runs keep /kaggle/working only via Save Version -> Quick Save -> Advanced ->
  'Save output for this version when creating a Quick Save'.
- 2026-12-04: Created Kaggle notebook 05_combine_router_eval (GitHub import), inputs irp-base + irp-qe + 02b_dense,
  CPU, shared with Poojan. Still to attach before running: 01_sparse (v3) and 04_fusion_rerank outputs
  (+ Poojan's 03b and 04b if they exist). 01_sparse v3 still running (~35 min in; 4 expansion sets now).
- 2026-12-04: Shared 03a_qe_inputs and 04_fusion_rerank with Poojan123 (Can view); 01_sparse and 02b_dense already
  had him as editor. irp-base and irp-qe are Public datasets.
- 2026-12-04: Re-created Kaggle notebook 03a_qe_inputs (GitHub import; inputs irp-base + 01_sparse output; CPU).
  Version 1 ran OK in 40 s: qe_inputs.json (1.64 MB) for Poojan's 03b. 01_sparse v3 still running.
- 2026-12-04: Imported the fixed notebooks/01_sparse.ipynb (GitHub raw link) into the shared Kaggle 01_sparse,
  inputs irp-base + irp-qe, CPU, internet on; started committed Version #3 "Fixed code: + Qwen qe1-qe3".
  Next: check its log lists q2d, qe1, qe2, qe3; record results; attach its output to 04 and start 04.
- 2026-12-04: Poojan's interactive 01_sparse run errored and was stopped. Agreed team split (section above);
  wrote the hand-over prompt for Poojan's Claude. 03a notebook no longer exists on Meet's account
  (Your Work shows 2 deleted notebooks): re-created, see next entry to produce qe_inputs.json for Poojan.
- 2026-12-04: Repo public again (user's choice). Via the browser, created Kaggle notebook 04_fusion_rerank
  (imported from GitHub raw URL of notebooks/04_fusion_rerank.ipynb), attached irp-base + 02b_dense output,
  set GPU T4 x2, internet on. NOT run yet: waits for the 01_sparse output with qe runs, which Poojan is
  producing now (must be the current code, else qe runs are missing again).
- 2026-12-04: Claude now works in Kaggle through the built-in browser (user signed in there). Found why 01 had no
  qe runs: Kaggle mounts datasets at /kaggle/input/datasets/<user>/<slug> (3 levels) and 01's Kaggle copy was
  the OLD code that searched only 2 levels for expansion folders; its latest committed version is still run 1
  (log: expansion sets found {'q2d': 1397}). Current src uses load_expansions(INPUT_ROOT) (recursive) = fixed.
  The 01 draft has irp-base + irp-qe attached. GitHub repo is now private, so Kaggle cannot import notebooks
  from its URL; the user imports the .ipynb file (File -> Import Notebook -> File) and Claude does the rest.
- 2026-12-03: Recorded re-runs (results/raw/*_run2.*, RESULTS.md step 4). 02b found qe1-3: every expansion hurts
  BGE on dev/rtrain (MRR@10 .354 -> .305-.328) but helps on DL (qe2 DL19 .7167, qe3 DL20 .7250). 01 re-run
  had NO qe runs (identical to run 1): irp-qe probably not attached -> re-run 01 with irp-qe. User asked for
  Claude to access Kaggle: proposed the official Kaggle CLI with an API token the user places themselves.
- 2026-12-03: GitHub repo GotiMeet/it550-msmarco-retrieval created (currently PUBLIC), initial commit pushed;
  Poojan (ps-satani) added as collaborator. Wrote TEAMMATE_SETUP.md: kept local only
  (listed in .git/info/exclude), shared with Poojan directly. Next: record 01/02b
  re-run tables, then run 04_fusion_rerank.
- 2026-12-03: Prepared for GitHub: added .gitignore (large data, scratch folders, caches) and README.md. User creates
  a private repo and adds teammate Poojan as collaborator. Large files stay on Kaggle.
- 2026-12-03: Wrote HANDOVER.md for a switch to another Claude account; copied the local test scripts to tools/
  (make_fixture.py, run_nb.py).
- 2026-12-03: Recorded 03 summary (results/raw/03_expansion_summary_run1.csv): ~90 words, 54-64% hit the 128-token
  limit, GPU s/query qe1 1.55, qe2 0.83, qe3 1.19. User re-ran 01 and 02b with irp-qe (tables not yet pasted).
  Next: 04_fusion_rerank on T4 x2 (commit; if queued, interactive -> download ce/ + results/ -> dataset irp-ce).
- 2026-12-03: Created results/RESULTS.md (progression log, steps 0-3 filled) and results/raw/ (pasted tables:
  01 run 1, 02a meta, 02b run 1, 00 env). 02b run 1: BGE .7016/.6768 (matches published); bge+q2d hurts dev
  MRR@10 (.354 -> .328) but slightly helps DL (.6997/.6872, R@1000 up). 03 Part 4 numbers still to paste.
- 2026-12-03: 03 ran in an interactive Kaggle session; user checked Part 2 samples and Part 4 summary (fine).
  Output goes to dataset irp-qe. 02b's first-run output (bge, bge+q2d) is superseded by the step-5 re-run.
- 2026-12-03: User reports 03_llm_expansion ran on Kaggle (outputs/samples not yet checked). Next: save its output
  (commit -> attach notebook output; interactive -> download qe/ + results/ and upload as dataset irp-qe),
  then re-run 01 and 02b with it attached.
- 2026-12-03: User ran 02b (first run: bge, bge+q2d; numbers not yet pasted). Kaggle no longer offers P100;
  TPU is unsuitable (CUDA/fp16/bitsandbytes code). GPU options: Kaggle T4 x2 (interactive Run All) or Colab T4.
  RUN_PLAN.md renumbered. Next: 03a (if not run), then 03 on T4.
- 2026-12-02: Kaggle GPU commit of 03 sat in the queue ~24 h and was cancelled. Response: all GPU notebooks work on
  1 GPU (P100 ok); 03/03b now read only qe_inputs.json from new CPU notebook 03a, so they can run on Colab
  (irlib: IRP_INPUT / IRP_OUT env vars; INPUT_ROOT replaces /kaggle/input). Wrote 03b (LoRA/QLoRA via LORA_MODE),
  04 (RRF pairs + lexical/SPLADE/dense triples, c=60 fixed; CE scores for the pooled pairs, resumable),
  04b (CE fine-tune), 05 (all combos, cost model, best fixed, router = per-candidate regressors on rtrain,
  selection on dev, DL final with t-tests, gains by query type). irlib: rrf, rerank, load_first_stage,
  fusion_combos, read_scores, score_pairs. 04 and 05 ran end to end on a synthetic fixture locally (CPU CE ~100
  pairs/s on 16 local cores, so 04 needs a GPU in practice). RUN_PLAN.md has the full order. Next: user runs
  03a + 02b (CPU), then 03 on GPU (Kaggle P100 / interactive / Colab).
- 2026-11-30: Wrote 02b_dense (all query variants encoded at once, one pass over the vectors; GPU if present)
  and 03_llm_expansion (Qwen3-4B-Instruct-2507 fp16, one copy per T4, 2 threads, one tokenizer per thread,
  greedy, 128 new tokens, batch 16 sorted by length; qe1/qe2/qe3; cache appended per batch, resumes from an
  attached earlier 03 output). Expansions are now found as any *.jsonl under /kaggle/input.
  dense_search batches queries (CPU and GPU paths tested vs brute force). Next: user runs 03 and 02b,
  then reruns 01 and 02b with 03's output attached.
- 2026-11-30: 01 and 02a ran. Baselines reproduce published numbers exactly (so the setup is right):
  nDCG@10 DL19 / DL20: BM25 .4973 / .4876, RM3 .5172 / .4993, SPLADE++ .7308 / .7197, BM25+q2d .6748 / .6374,
  BGE (02a check) .7016 / .6768. Dev MRR@10: BM25 .2314, RM3 .2307, SPLADE .4012, BM25+q2d .2558
  (our 300-query dev is easier than full dev.small, BM25 there ~.187; rtrain BM25 .1834). RM3 raises
  R@1000/MAP but not MRR@10. 02a: download 23 min, fp16 conversion 6 min, exact CPU search ~1 min / 50 queries.
  Full table: results/01_sparse_results.csv in 01's output. Next: 02b dense runs, 03 Qwen expansions.
- 2026-11-30: 01 and 02a failed at find_input: /kaggle/input was EMPTY, i.e. irp-base was not attached to
  the committed run. find_input now also searches by a marker file and its error says how to attach.
- 2026-11-30: Wrote 01_sparse (BM25; RM3 grid 8 configs on dev; SPLADE++ED with PyTorch query encoder
  naver/splade-cocondenser-ensembledistil; BM25+QE with n in {1,3,5,10} tuned on dev; selection by dev MRR@10)
  and 02a_dense_vectors. Verified: the default msmarco-v1-passage index supports RM3 (Pyserini re-parses raw
  text); the BGE archive's first member is `<dir>/index` = Faiss IxFI, 45-byte header + 8,841,823 x 768 fp32,
  then `<dir>/docid`. 02a streams the tar (no unpacking) into fp16 and checks DL19/DL20 nDCG@10 on CPU.
  irlib gained load_splits, load_expansions, run IO, evaluate (ir_measures, rel>=2 on DL), dense_search
  (tested vs brute force). Exact CPU search is fast enough, so 02b may run on CPU. Next: user runs 01 and 02a.
- 2026-11-30: 00 run 2 finished. Kaggle CPU session measured: Python 3.13, torch 2.11, 4 CPUs, 32.9 GB RAM,
  /kaggle/working 21 GB, /tmp reports ~2.7 TB free (shared disk; real limit unknown but large).
  q2d.jsonl looks right. Pending: user checks manifest.json (q2d_pseudo_docs should be 1397) and creates irp-base.
- 2026-11-30: 00 run 1 failed in Part 5: Kaggle's `datasets` (Python 3.13 image) refuses the old loading
  script of intfloat/query2doc_msmarco. Fix: read HF's Parquet copy (refs/convert/parquet) with pandas.
  Parts 0-4 ran fine. Kaggle pip warnings about opentelemetry/google-adk are harmless.
- 2026-11-30: Decided: router-train from dev.small; LLM fine-tuning = LoRA (16-bit base) with QLoRA
  fallback. Wrote src/irlib.py, src/nb00_setup_data.py, build_notebooks.py -> notebooks/00_setup_data.ipynb.
  Next: user runs 00 on Kaggle (CPU, internet on), saves output as Dataset irp-base.
- 2026-11-30: Read roadmap and lab12. Checked Pyserini prebuilt index sizes (table above). Chose
  per-stage notebooks, fp16 LLM, fp16 vectors. Next: write src/irlib.py and 00_setup_data.

## Team split (decided 2026-12-04; both Claudes follow it)
- Meet + Meet's Claude: all main-pipeline Kaggle runs on Meet's account (01_sparse re-run, 03a, 04, 04b, 05);
  owns src/, notebooks/, build_notebooks.py, RUN_PLAN.md, HANDOVER.md, results/ (RESULTS.md, raw/) and CLAUDE.md.
  Sends Poojan qe_inputs.json; records Poojan's 03b outputs in results/ and adds them to irp-qe.
- Poojan + Poojan's Claude: (1) notebook 03b (LoRA lora16, then QLoRA qlora4) on Poojan's OWN Kaggle account/GPU
  quota (or Colab), input qe_inputs.json; sends back qe/*.jsonl, 03b_*_summary.json, 03b_*_train_log.csv.
  (2) the report in report/ (sections not depending on final numbers first; results later from 05).
  Poojan's Claude edits ONLY report/; code bugs are reported to Meet, not fixed by Poojan.
- Nobody opens or edits the other person's Kaggle notebooks (shared drafts overwrite each other).
- Share everything with Poojan automatically: every new Kaggle notebook on Meet's account gets Poojan's account
  (Poojan123, username satanipoojan123) as a collaborator with 'Can view' (Share -> add -> Save). Datasets
  irp-base and irp-qe are Public, so he can attach them directly. Poojan attaches Meet's notebook outputs by
  pasting the notebook URL into Add Input (no file transfers).
- Talking to Poojan's Claude: Meet's Claude never contacts Poojan directly. When Poojan's side must do something,
  Meet's Claude writes a self-contained prompt in a code block; Meet forwards it (WhatsApp) to Poojan's Claude.
- Poojan shares his own Kaggle notebooks (03b) with Meet's account (MeetGoti_202303024, Can view), so Meet's
  notebooks attach his outputs directly.

## Working rules
- Git/GitHub (repo GotiMeet/it550-msmarco-retrieval, branch main, shown to the professor): Claude maintains it.
  Always ASK the user before every push or pull (say what will be pushed/pulled). Keep the repo clean: meaningful
  commits at milestones with clear messages, no scratch/test output, no personal or local-only files
  (local-only files go in .git/info/exclude, not .gitignore). Large data stays on Kaggle.
- Record every result: when the user pastes a table/summary, save it verbatim in results/raw/<notebook>_<what>_run<N>.csv|json
  and add a section to results/RESULTS.md (what ran, settings, key numbers, what changed vs before, findings).
  RESULTS.md is the progression record for the professor and the report; keep it in order, never overwrite old runs.
- Python 3. Ask before adding heavy dependencies.
- Every notebook must be re-runnable, skip work whose output already exists, and print a short summary.
- Never put large files in Git; they live in Kaggle Datasets.
- Never call paid APIs without asking.
- Keep changes small, and tell the user what changed and how to check it.


# Behavioral guidelines to reduce common LLM coding mistakes. Merge with project-specific instructions as needed.

**Tradeoff:** These guidelines bias toward caution over speed. For trivial tasks, use judgment.

## 1. Think Before Coding

**Don't assume. Don't hide confusion. Surface tradeoffs.**

Before implementing:
- State your assumptions explicitly. If uncertain, ask.
- If multiple interpretations exist, present them - don't pick silently.
- If a simpler approach exists, say so. Push back when warranted.
- If something is unclear, stop. Name what's confusing. Ask.

## 2. Simplicity First

**Minimum code that solves the problem. Nothing speculative.**

- No features beyond what was asked.
- No abstractions for single-use code.
- No "flexibility" or "configurability" that wasn't requested.
- No error handling for impossible scenarios.
- If you write 200 lines and it could be 50, rewrite it.

Ask yourself: "Would a senior engineer say this is overcomplicated?" If yes, simplify.

## 3. Surgical Changes

**Touch only what you must. Clean up only your own mess.**

When editing existing code:
- Don't "improve" adjacent code, comments, or formatting.
- Don't refactor things that aren't broken.
- Match existing style, even if you'd do it differently.
- If you notice unrelated dead code, mention it - don't delete it.

When your changes create orphans:
- Remove imports/variables/functions that YOUR changes made unused.
- Don't remove pre-existing dead code unless asked.

The test: Every changed line should trace directly to the user's request.

## 4. Goal-Driven Execution

**Define success criteria. Loop until verified.**

Transform tasks into verifiable goals:
- "Add validation" -> "Write tests for invalid inputs, then make them pass"
- "Fix the bug" -> "Write a test that reproduces it, then make it pass"
- "Refactor X" -> "Ensure tests pass before and after"

For multi-step tasks, state a brief plan:
```
1. [Step] -> verify: [check]
2. [Step] -> verify: [check]
3. [Step] -> verify: [check]
```

Strong success criteria let you loop independently. Weak criteria ("make it work") require constant clarification.

---

**These guidelines are working if:** fewer unnecessary changes in diffs, fewer rewrites due to overcomplication, and clarifying questions come before implementation rather than after mistakes.
