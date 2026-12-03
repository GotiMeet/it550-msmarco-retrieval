# Results log (IT550 project: query-adaptive retrieval on MS MARCO)

The running record of every experiment: what we ran, the numbers, what changed between steps and what we learned.
Newest step at the bottom. Raw tables pasted from Kaggle are in `raw/`. The full outputs (run files, per-query
CSVs) stay attached to each Kaggle notebook version.

**Measures.** nDCG@10 = quality of the top 10 (main measure on DL19/DL20, uses graded labels). MRR@10 = 1 / rank
of the first relevant passage (main measure on MS MARCO dev). R@k = share of relevant passages in the top k.
MAP = mean average precision over the whole ranking. On DL19/DL20, binary measures count grade ≥ 2 as relevant.

**Query sets.** dev = 300 MS MARCO dev.small queries (tuning only), rtrain = 1,000 more (router training),
DL19 = 43 and DL20 = 54 TREC queries (final test). All runs search the full 8,841,823-passage collection.

---

## Step 0: Data and environment (notebook 00, 2026-11-30)

| What | Value |
|---|---|
| Kaggle CPU session | Python 3.13, 4 CPUs, 32.9 GB RAM, 21 GB /kaggle/working (`raw/00_env_kaggle_cpu.json`) |
| Splits | dev 300, rtrain 1,000 (dev.small, seed 42), DL19 43, DL20 54 judged queries |
| Query2doc pseudo-docs (GPT-3.5) | 1,397 / 1,397 of our queries covered |
| Problems fixed | Run 1 failed: the new `datasets` library refused query2doc's old loading script. Fixed by reading Hugging Face's Parquet copy |

## Step 1: Sparse baselines (notebook 01, first run, 2026-11-30)

BM25 k1 = 0.82, b = 0.68. RM3 and the expansion weight were tuned on dev only. Raw: `raw/01_sparse_results_run1.csv`.

| Pipeline | dev MRR@10 | dev nDCG@10 | DL19 nDCG@10 | DL20 nDCG@10 | DL19 R@1000 | DL20 R@1000 |
|---|---|---|---|---|---|---|
| BM25 | 0.2314 | 0.2778 | 0.4973 | 0.4876 | 0.7450 | 0.8031 |
| BM25 + RM3 | 0.2307 | 0.2784 | 0.5172 | 0.4993 | 0.7959 | 0.8318 |
| SPLADE++ | 0.4012 | 0.4645 | 0.7308 | 0.7197 | 0.8728 | 0.8998 |
| BM25 + query2doc (GPT-3.5) | 0.2558 | 0.3094 | 0.6748 | 0.6374 | 0.8708 | 0.8760 |

**Sanity check:** BM25 and SPLADE++ match the published Pyserini numbers exactly (BM25 .4973 / .4876,
SPLADE++ .7308 / .7197), so the setup is correct. BM25 + query2doc is close to the paper (~0.66 on DL19).

**Findings so far:**
* RM3 (pseudo-relevance feedback) raises recall (R@1000 +0.05 on DL19) but not the top 10 on dev: the classic
  behaviour.
* LLM expansion is the biggest single gain for BM25: +0.18 nDCG@10 on DL19, +0.15 on DL20.
* Our 300-query dev set is a little easier than the full dev.small (BM25 MRR@10 0.231 vs about 0.187 published;
  rtrain gives 0.183). All systems are compared on the same queries, so this does not bias comparisons.

## Step 2: Dense retrieval (notebooks 02a and 02b, first run, 2026-11-30 to 12-03)

Prebuilt BGE-base-en-v1.5 vectors (Pyserini), converted from fp32 to fp16 (13.6 GB). Exact search over all
passages. Raw: `raw/02a_bge_meta.json`, `raw/02b_dense_results_run1.csv`.

| Pipeline | dev MRR@10 | dev nDCG@10 | DL19 nDCG@10 | DL20 nDCG@10 | DL19 R@1000 | DL20 R@1000 |
|---|---|---|---|---|---|---|
| BGE | 0.3538 | 0.4198 | 0.7016 | 0.6768 | 0.8427 | 0.8547 |
| BGE + query2doc (GPT-3.5) | 0.3283 | 0.3854 | 0.6997 | 0.6872 | 0.8757 | 0.8803 |

**Sanity check:** BGE matches the published numbers exactly (.7016 / .6768), so the fp16 conversion lost nothing.
The vectors have norm 1.0000 ± 0.0001. Cost: download 23 min, conversion 6 min.

**Findings so far:**
* Dense (BGE) beats BM25 by a wide margin (DL19 0.70 vs 0.50); SPLADE++ is best of all single retrievers (0.73).
* Expansion helps dense retrieval much less than BM25, and **hurts it on MS MARCO dev** (MRR@10 0.354 → 0.328,
  also on rtrain). It still helps recall slightly on DL (R@1000 +0.03). The generated text moves the query vector
  away from what BGE was trained on, while for BM25 it adds useful words. (Research question 2.)

## Step 3: Our own LLM expansions (notebook 03, 2026-12-03)

Qwen3-4B-Instruct-2507, fp16, greedy decoding, at most 128 new tokens; prompts qe1 (few-shot), qe2 (zero-shot),
qe3 (grounded in the BM25 top 3). Ran in an interactive Kaggle T4 session because GPU commits sat in the queue for
24 h. Output saved as dataset `irp-qe`. Sample outputs checked: fluent passages, no fp16 problems.

Raw: `raw/03_expansion_summary_run1.csv`. All 1,397 queries x 3 prompts generated (4,191 pseudo-docs, none missing).

| Prompt | Pseudo-docs | Words per pseudo-doc | Tokens | Hit 128-token limit | GPU seconds per query |
|---|---|---|---|---|---|
| qe1 few-shot | 1,397 | 90.1 | 116.6 | 62% | 1.55 |
| qe2 zero-shot | 1,397 | 92.8 | 124.7 | 64% | 0.83 |
| qe3 BM25-grounded | 1,397 | 93.5 | 122.6 | 54% | 1.19 |

"GPU seconds per query" = time of a batch of 16 on one T4 divided by 16 (two T4s ran in parallel, so the wall-clock
throughput was about twice this). This is the expansion cost used in the cost model.

**Observations:**
* More than half of the pseudo-documents stop at the 128-token limit, i.e. mid-sentence. That is the same budget
  query2doc used and is fine for retrieval (the words matter, not the ending), but it is worth mentioning.
* qe1 is the slowest because its prompt (4 examples) is the longest; qe2 is the cheapest.

Retrieval quality of qe1-qe3 comes from the re-runs of 01 and 02b (step 4 below).

## Step 4: Re-runs of 01 and 02b with our expansions (pending)

## Step 5: Fusion and cross-encoder reranking (notebook 04, pending)

## Step 6: Fine-tuning (notebooks 03b LoRA / QLoRA, 04b cross-encoder; optional, pending)

## Step 7: All combinations, best fixed pipeline, router, final test (notebook 05, pending)
