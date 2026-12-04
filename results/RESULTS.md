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

## Step 4: Re-runs of 01 and 02b with our expansions (2026-12-03)

### 4a. Dense retrieval with every expansion (02b, run 2)
Expanded query text = query + pseudo-document, encoded by BGE. Raw: `raw/02b_dense_results_run2.csv`,
`raw/02b_dense_costs_run2.csv` (BGE search: 14.9 ms per query on the GPU, the same for all variants).

| Pipeline | dev MRR@10 | dev nDCG@10 | DL19 nDCG@10 | DL20 nDCG@10 | DL19 R@1000 | DL20 R@1000 |
|---|---|---|---|---|---|---|
| BGE (no expansion) | **0.3538** | **0.4198** | 0.7016 | 0.6768 | 0.8427 | 0.8547 |
| BGE + q2d (GPT-3.5) | 0.3283 | 0.3854 | 0.6996 | 0.6872 | 0.8757 | 0.8803 |
| BGE + qe1 (Qwen few-shot) | 0.3200 | 0.3753 | 0.6832 | 0.6739 | 0.8369 | 0.8882 |
| BGE + qe2 (Qwen zero-shot) | 0.3214 | 0.3730 | **0.7167** | 0.7004 | 0.8915 | 0.8694 |
| BGE + qe3 (Qwen BM25-grounded) | 0.3049 | 0.3642 | 0.6982 | **0.7250** | 0.8670 | **0.9161** |

**Findings:**
* On MS MARCO dev (and rtrain, 1,000 queries), **every** expansion hurts BGE: MRR@10 drops by 0.025-0.05.
* On DL19/DL20 the picture is different: qe2 is best on DL19 (+0.015), qe3 is best on DL20 (+0.048 nDCG@10,
  +0.06 R@1000). The two benchmarks disagree. A likely reason: MS MARCO dev has about one judged passage per query
  and BGE was trained on exactly that style of query, so any change to the query costs more than it gains there;
  DL has many graded judgements per query, where a broader query finds more of them.
* Our zero-shot Qwen (qe2) is as good as or better than GPT-3.5 query2doc for dense retrieval on DL.
* Because all decisions are made on dev, a pure dev-based choice would **not** pick expansion for BGE. This makes
  BGE + expansion a good case for the router (it may help some query types only).

### 4b. BM25 with our expansions (01, run 2): needs to be run again
The 01 re-run produced the same pipelines as run 1 (no `bm25+qe1/qe2/qe3`; `qe_n` lists only q2d), so our Qwen
expansions were not found in that run: most likely `irp-qe` was not attached to it. Raw copies kept as
`raw/01_*_run2.*` (results identical to run 1). To do: re-run 01 with `irp-qe` attached.

Cost of the sparse runs (`raw/01_sparse_costs_run2.csv`, "ms per query" = wall time x 4 threads / queries, on
the Kaggle CPU, includes Java start-up on small sets): BM25 ~165-300, RM3 ~245-355, BM25+q2d ~540, SPLADE++
~1,350-1,500. Chosen settings (dev): RM3 fb_docs 5, fb_terms 10, original weight 0.7; query repeated 5 times for
BM25+q2d (the same n the query2doc paper used).

**Why run 2 missed them (found 2026-12-04):** the 01 notebook on Kaggle still held an old copy of the code that
looked for expansion files only two folder levels deep, while Kaggle mounts datasets three levels deep
(`/kaggle/input/datasets/<user>/<name>`). The current code searches recursively. Run 3 used it.

### 4c. BM25 with every expansion (01, run 3, 2026-12-04)
Kaggle 01_sparse Version #3 (2,864 s; log: `expansion sets found: q2d, qe1, qe2, qe3`, 1,397 each). Raw:
`raw/01_sparse_results_run3.csv`, `raw/01_sparse_costs_run3.csv`, `raw/01_qe_n_grid_dev_run3.csv`,
`raw/01_settings_run3.json`. BM25, RM3, SPLADE++ and BM25+q2d are identical to run 1 (the code is deterministic).

Expanded query = original query repeated n times + pseudo-document; n chosen on dev from {1, 3, 5, 10}.

| Pipeline | n (dev) | dev MRR@10 | dev nDCG@10 | rtrain MRR@10 | DL19 nDCG@10 | DL20 nDCG@10 | DL19 R@1000 | DL20 R@1000 |
|---|---|---|---|---|---|---|---|---|
| BM25 (no expansion) | - | 0.2314 | 0.2778 | 0.1834 | 0.4973 | 0.4876 | 0.7450 | 0.8031 |
| BM25 + q2d (GPT-3.5) | 5 | 0.2558 | 0.3094 | 0.2067 | **0.6748** | **0.6374** | **0.8708** | 0.8760 |
| BM25 + qe1 (Qwen few-shot) | 10 | 0.2709 | 0.3196 | 0.2067 | 0.6252 | 0.5991 | 0.8313 | 0.8737 |
| BM25 + qe2 (Qwen zero-shot) | 10 | **0.2735** | **0.3220** | 0.2079 | 0.6474 | 0.6012 | 0.8444 | 0.8667 |
| BM25 + qe3 (Qwen BM25-grounded) | 10 | 0.2537 | 0.3099 | **0.2140** | 0.6219 | 0.5841 | 0.8223 | **0.8850** |

**Findings:**
* Every expansion helps BM25 a lot, on every query set: +0.02-0.04 MRR@10 on dev/rtrain and +0.10-0.18 nDCG@10 on
  DL19/DL20 (GPT-3.5 q2d +0.178 / +0.150; Qwen qe1 +0.128 / +0.112, qe2 +0.150 / +0.114, qe3 +0.125 / +0.097 on
  DL19 / DL20). Expansion is the biggest single gain for BM25. *(Range corrected 2026-12-04 after Poojan's check;
  first written as +0.12-0.18.)*
* **Our small open model is competitive with GPT-3.5 on MS MARCO, but not on TREC DL.** On dev, Qwen zero-shot
  (qe2) and few-shot (qe1) beat GPT-3.5 query2doc (0.2735 / 0.2709 vs 0.2558 MRR@10); on rtrain all four are within
  0.007. On DL19/DL20, GPT-3.5 is clearly best (0.6748 / 0.6374), Qwen qe2 next (0.6474 / 0.6012).
  The dev winner (qe2) is not the DL winner: another dev-vs-DL disagreement, as for BGE in step 4a.
* Among our prompts, **zero-shot (qe2) is best on dev and DL and also the cheapest to generate** (0.83 GPU-s per
  query vs 1.55 for few-shot). Showing BM25 results to the LLM (qe3) does not help the top 10, though it gives the
  best R@1000 on DL20 and the best rtrain MRR@10.
* Qwen pseudo-documents need **more weight on the original query** (n = 10 chosen for all three) than GPT-3.5's
  (n = 5): with n = 1 every Qwen expansion is worse than no expansion on dev (MRR@10 0.175-0.225 vs 0.231), i.e. the
  generated text alone drifts away from the query. GPT-3.5's text drifts less.
* Cost (single-thread-equivalent CPU ms per query, `raw/01_sparse_costs_run3.csv`): BM25 ~150-380, RM3 ~250-310,
  BM25+q2d ~520-575, BM25+qe (n = 10, longer queries) ~690-780, SPLADE++ ~1,250-1,410; plus generating the
  pseudo-document (step 3).

### 4d. BM25 with the fine-tuned expansions qeft / qeft4 (01, run 4, 2026-12-04)
Kaggle 01_sparse Version #4 (752 s; inputs irp-base, irp-qe, its own Version #3 output, both 03b outputs; log:
`expansion sets found: q2d, qe2, qe3, qe1, qeft, qeft4`, 1,397 each). All earlier runs were reused from Version #3
(identical numbers); only qeft and qeft4 were computed. Raw: `raw/01_sparse_results_run4.csv`,
`raw/01_sparse_costs_run4.csv`, `raw/01_qe_n_grid_dev_run4.csv` (qeft / qeft4 only).

| Pipeline | n (dev) | dev MRR@10 | dev nDCG@10 | rtrain MRR@10 | DL19 nDCG@10 | DL20 nDCG@10 | DL19 R@1000 | DL20 R@1000 |
|---|---|---|---|---|---|---|---|---|
| BM25 (no expansion) | - | 0.2314 | 0.2778 | 0.1834 | 0.4973 | 0.4876 | 0.7450 | 0.8031 |
| BM25 + q2d (GPT-3.5) | 5 | 0.2558 | 0.3094 | 0.2067 | **0.6748** | **0.6374** | **0.8708** | **0.8760** |
| BM25 + qe2 (Qwen zero-shot, best prompt) | 10 | **0.2735** | **0.3220** | **0.2079** | 0.6474 | 0.6012 | 0.8444 | 0.8667 |
| BM25 + qeft (Qwen + LoRA) | 10 | 0.2638 | 0.3151 | 0.2021 | 0.6086 | 0.5405 | 0.8479 | 0.8432 |
| BM25 + qeft4 (Qwen + QLoRA) | 10 | 0.2573 | 0.3070 | 0.2019 | 0.6092 | 0.5353 | 0.8325 | 0.8449 |

**Findings:**
* Fine-tuning Qwen on GPT-3.5 pseudo-documents **does not reproduce GPT-3.5's retrieval quality**. On dev, qeft is
  slightly better than GPT-3.5 q2d (0.2638 vs 0.2558 MRR@10) but below our best prompt qe2 (0.2735). On DL19/DL20
  it is the weakest expansion we have (0.6086 / 0.5405 vs q2d 0.6748 / 0.6374 and qe2 0.6474 / 0.6012), though still
  far above BM25 alone (+0.111 / +0.053).
* **LoRA vs QLoRA: same retrieval quality.** qeft and qeft4 differ by at most 0.008 in nDCG@10 on every set (DL19
  0.6086 vs 0.6092, DL20 0.5405 vs 0.5353); the larger DL20 MRR@10 gap (0.692 vs 0.661) rests on 54 queries. The 4-bit base costs nothing measurable here, only generation speed (step 6a).
* The fine-tuned pseudo-documents are shorter (~58 words vs ~90), so BM25 + qeft is cheaper to search: ~395-435 ms
  per query vs ~690-780 for qe1-qe3 (single-thread-equivalent CPU), and cheaper to generate (0.49 s vs 0.83 s).
* Again n = 10 wins on dev; with n = 1 both are worse than no expansion (MRR@10 0.170 / 0.157 vs 0.231).

### 4e. BGE with the fine-tuned expansions (02b, run 3, 2026-12-04)
Meet's committed 02b Version #4 sat in the GPU queue, so this run is a copy on Poojan's account
(`satanipoojan123/02b-dense` Version 1: interactive GPU T4 x2 session, then Quick Save with output; inputs irp-base,
irp-qe, Meet's 02a output, both 03b outputs). Encoding 61 s, exact search of all 9,779 query texts 105 s. All earlier
pipelines reproduce run 2 exactly. Raw: `raw/02b_dense_results_run3.csv`, `raw/02b_dense_costs_run3.csv`.

| Pipeline | dev MRR@10 | dev nDCG@10 | rtrain MRR@10 | DL19 nDCG@10 | DL20 nDCG@10 | DL19 R@1000 | DL20 R@1000 |
|---|---|---|---|---|---|---|---|
| BGE (no expansion) | **0.3538** | **0.4198** | **0.3429** | 0.7016 | 0.6768 | 0.8427 | 0.8547 |
| BGE + q2d (GPT-3.5) | 0.3283 | 0.3854 | 0.2946 | 0.6996 | 0.6872 | 0.8757 | 0.8803 |
| BGE + qe2 | 0.3214 | 0.3730 | 0.2741 | **0.7167** | 0.7004 | **0.8915** | 0.8694 |
| BGE + qe3 | 0.3049 | 0.3642 | 0.2756 | 0.6982 | **0.7250** | 0.8670 | **0.9161** |
| BGE + qeft (LoRA) | 0.3292 | 0.3847 | 0.2857 | 0.6759 | 0.6476 | 0.8561 | 0.8469 |
| BGE + qeft4 (QLoRA) | 0.3097 | 0.3639 | 0.2910 | 0.6596 | 0.6581 | 0.8365 | 0.8476 |

**Findings:**
* As with every other expansion, the fine-tuned ones **hurt BGE on dev and rtrain** (MRR@10 0.3538 -> 0.329 / 0.310).
  On DL they also hurt (DL19 0.7016 -> 0.676 / 0.660, DL20 0.6768 -> 0.648 / 0.658), unlike the prompted
  expansions qe2/qe3, which help on DL. So fine-tuning on GPT-3.5 pseudo-documents gives the worst dense expansions.
* On dev, qeft is the least harmful expansion for BGE (0.3292, just above q2d's 0.3283), matching the BM25 result
  (step 4d): the fine-tuned text resembles MS MARCO answers, which helps on MS MARCO queries but not on TREC DL.
* LoRA vs QLoRA: small, mixed differences (dev qeft better by 0.020 MRR@10; DL20 qeft4 better by 0.011).

## Step 5: Fusion and cross-encoder reranking (notebook 04, run 1, 2026-12-04)

Kaggle 04_fusion_rerank Version #1, GPU T4 x2, 8.5 min in total. Raw: `raw/04_fusion_top10_dev_run1.csv`,
`raw/04_rerank_dev_run1.csv`, `raw/04_run_info_run1.json`.

* 12 first-stage runs (BM25, RM3, SPLADE++, BGE, and BM25 / BGE with each of q2d, qe1, qe2, qe3) and 96 RRF
  fusions (all 66 pairs + 30 triples of one BM25-type run, SPLADE++ and one BGE-type run), c = 60.
* **Pool:** the top 100 of every one of these 108 lists, for every query: 544,485 (query, passage) pairs, 390
  passages per query on average. Each pair was scored once by `cross-encoder/ms-marco-MiniLM-L-6-v2` at about
  2,100-2,400 pairs/s on two T4s (about 45 ms to rerank 100 passages for one query), so notebook 05 can rerank any
  list by looking scores up.

**Fusion on dev (top 10 fusions, by MRR@10):**

| Fused run | dev MRR@10 | dev nDCG@10 | dev R@100 |
|---|---|---|---|
| rrf(bge, splade) | 0.3919 | 0.4574 | 0.9417 |
| rrf(bge+qe2, splade) | 0.3867 | 0.4499 | 0.9367 |
| rrf(bge+q2d, splade) | 0.3792 | 0.4379 | 0.9400 |
| rrf(bm25+qe3, splade, bge) | 0.3762 | 0.4434 | 0.9458 |
| rrf(bm25, splade, bge) | 0.3700 | 0.4391 | 0.9442 |
| *for comparison:* SPLADE++ alone | **0.4012** | **0.4645** | 0.9333 |
| *for comparison:* BGE alone | 0.3538 | 0.4198 | 0.9283 |

* **No fusion beats SPLADE++ alone at the top of the ranking on dev** (best fusion 0.3919 vs 0.4012 MRR@10). Fusion
  does raise recall (R@100 up to 0.9467 vs 0.9333), i.e. it gives a reranker more relevant passages to work with.
  The fused lists include weaker runs (BM25-type), which pull the top 10 down. DL19/DL20 numbers come from 05.

**Cross-encoder reranking of each first-stage run's top 100 (dev):**

| Candidates | R@100 | MRR@10 before | MRR@10 after CE | nDCG@10 before | nDCG@10 after CE |
|---|---|---|---|---|---|
| SPLADE++ | 0.9333 | 0.4012 | **0.4154** | 0.4645 | **0.4806** |
| BGE | 0.9283 | 0.3538 | 0.4147 | 0.4198 | 0.4795 |
| BGE + qe2 | 0.8650 | 0.3214 | 0.4038 | 0.3730 | 0.4672 |
| BM25 + qe1 | 0.7933 | 0.2709 | 0.3997 | 0.3196 | 0.4614 |
| BM25 + q2d | 0.7708 | 0.2558 | 0.3902 | 0.3094 | 0.4497 |
| BM25 | 0.7292 | 0.2314 | 0.3845 | 0.2778 | 0.4431 |

(all 12 rows in the raw file)

* Reranking helps **every** candidate list, and it helps weak lists most: BM25 0.2314 → 0.3845 MRR@10 (+0.15),
  BGE +0.061, SPLADE++ +0.014.
* After reranking, the order follows the candidates' recall: the reranker can only reorder what the first stage
  found (R@100 0.93 for SPLADE++/BGE vs 0.73 for BM25). Best so far on dev: SPLADE++ > CE (0.4154 MRR@10).
* With a reranker on top, query expansion matters much less: BM25+qe1 > CE is only 0.015 above BM25 > CE.

### 5b. Run 2 with the fine-tuned expansions qeft / qeft4 (04, 2026-12-04)
Copy on Poojan's account (`satanipoojan123/04-fusion-rerank` Version 1: interactive GPU T4 x2 session, then Quick
Save with output; inputs irp-base, Meet's 04 v1 output (its CE scores are reused), Meet's 01 v4, Poojan's 02b v1).
Raw: `raw/04_fusion_top15_dev_run2.csv`, `raw/04_rerank_dev_run2.csv`, `raw/04_run_info_run2.json`.

* 16 first-stage runs (run 1's 12 + BM25 and BGE with qeft and qeft4) and 176 fusions (120 pairs + 56 triples).
* Pool: 592,388 pairs (424 per query). 544,485 were already scored in run 1, so only 47,903 new pairs were scored
  (about 31 s of CE time). All run-1 numbers are reproduced exactly.
* The reported CE speed of this run (99.6 ms per query) includes model loading for a small batch, so it is not
  representative; notebook 05 uses run 1's measurement (about 47 ms per query, on 544k pairs).

**New rows on dev:**

| Run | MRR@10 before | MRR@10 after CE | nDCG@10 after CE | R@100 |
|---|---|---|---|---|
| BGE + qeft4 | 0.3097 | 0.4002 | 0.4643 | 0.8483 |
| BGE + qeft | 0.3292 | 0.3966 | 0.4611 | 0.8550 |
| BM25 + qeft4 | 0.2573 | 0.3873 | 0.4474 | 0.7517 |
| BM25 + qeft | 0.2638 | 0.3810 | 0.4393 | 0.7350 |
| rrf(bge+qeft4, splade) (no CE) | - | 0.3830 | 0.4398 | 0.9367 |
| rrf(bge+qeft, splade) (no CE) | - | 0.3817 | 0.4429 | 0.9400 |

* Nothing changes at the top: SPLADE++ > CE (0.4154) is still the best single reranked run and rrf(bge, splade) the
  best fusion (0.3919). The fine-tuned expansions fall in the middle of the other expansions.
* BM25 + qeft has the best BM25 first stage on dev (0.2638) but the worst after reranking (0.3810): its R@100 is low
  (0.735), and the reranker can only reorder what the first stage found.

## Step 6: Fine-tuning

### 6a. LoRA vs QLoRA on Qwen3-4B (notebook 03b, run by Poojan, 2026-12-04)
Both runs on Poojan's Kaggle account (Save & Run All, one Tesla T4 used, current code incl. the torchao fix); only
`LORA_MODE` differs. Training: 2,000 (MS MARCO train query -> GPT-3.5 query2doc pseudo-document) pairs, 200 held out,
LoRA r = 16, alpha 32, dropout 0.05 on q/k/v/o/gate/up/down (33.0M trainable parameters), lr 2e-4, effective batch 16,
1 epoch = 125 steps. Raw: `raw/03b_lora16_summary_run1.json`, `raw/03b_qlora4_summary_run1.json`.
Notebooks: `satanipoojan123/03b-llm-lora` (v2), `satanipoojan123/03b-llm-qlora` (v1).

| | LoRA (fp16 base) `qeft` | QLoRA (4-bit NF4 base) `qeft4` |
|---|---|---|
| GPU memory after loading the model | 8.23 GB | **3.59 GB** |
| Peak GPU memory in training | 10.49 GB | **6.79 GB** (-35%) |
| Time per training step | **5.6 s** | 6.69 s (+19%) |
| Training time (125 steps) | **11.7 min** | 13.9 min |
| Validation loss: start -> end | 2.888 -> **1.314** | 2.731 -> 1.334 |
| Generation time per query (batch 16, one T4) | **0.49 s** | 1.17 s (2.4x slower) |
| Words per pseudo-document | 58.3 | 58.4 |
| Hit the 128-token limit | 1.9% | 2.4% |

**Findings:**
* QLoRA does what it promises: about a third less GPU memory, at the price of slower training (+19%) and much slower
  generation (2.4x, because every 4-bit weight is de-quantised on the fly), and a slightly higher validation loss.
  On a 16 GB T4, 16-bit LoRA fits for a 4B model, so QLoRA's memory saving is not needed here; it would be for 8B.
* Almost all learning happens in the first 25 steps (val loss 2.89 -> 1.34), then it flattens (1.31 at step 125).
* Fine-tuned pseudo-documents imitate query2doc's length: ~58 words and only ~2% cut off, vs ~90 words and 54-64%
  cut off for our prompted Qwen (step 3). The fine-tuned LoRA model is also the fastest generator we have
  (0.49 s/query vs 0.83 s for qe2).
* Hallucinations remain on rare terms (e.g. "define hin": both models invent a meaning; a hin is an ancient Hebrew
  unit of volume).
* Retrieval quality of qeft / qeft4: BM25 in step 4d (no better than prompting; LoRA = QLoRA); BGE in step 4e (hurts, also on DL).

### 6b. Cross-encoder fine-tuning (notebook 04b, run 1, 2026-12-04)
Kaggle `satanipoojan123/04b-ce-finetune`, interactive session on GPU T4 x2 (the commit sat in the GPU queue), saved as
Version 2 with its output. MiniLM-L6 cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`), full fine-tuning in fp16
AMP on 10,000 MS MARCO train queries = 49,995 pairs (1 relevant passage + 4 hard negatives from BM25 ranks 21-100),
batch 32, 1 epoch, AdamW. Selection: rerank dev's BM25 top-100 with each model. Then the selected model scored the whole
04 pool (592,388 pairs, 227 s) -> `ce/scores_finetuned.tsv`. Raw: `raw/04b_ce_grid_dev_run1.csv`, `raw/04b_settings_run1.json`.

| Model | lr | training time | dev MRR@10 (BM25 top-100 reranked) | final loss |
|---|---|---|---|---|
| pretrained | - | - | 0.3839 | - |
| fine-tuned | **2e-6** (selected) | 1.8 min | **0.3847** | 0.318 |
| fine-tuned | 7e-6 | 1.8 min | 0.3690 | 0.264 |

**Findings:**
* Fine-tuning on more MS MARCO train data gives essentially nothing (+0.0008 MRR@10 at lr 2e-6) and the larger learning
  rate hurts (-0.015) although its training loss is lower: the pretrained model was already trained on MS MARCO, so
  extra training on the same distribution mostly over-fits. This matches lab 12's experience with small learning rates.
* Scoring cost is the same as the pretrained model (same architecture): ~0.38 ms per pair on one T4.
* In the full 05 run (7c) the fine-tuned reranker gains a little on MS MARCO dev but **loses about 0.02 nDCG@10 on
  DL19/DL20** for every candidate list.

## Step 7: All combinations, best fixed pipeline, router, final test (notebook 05)

### 7a. Run 1 (preliminary: without the fine-tuned qeft/qeft4 expansions and without the fine-tuned reranker)
Kaggle 05_combine_router_eval Version 1, CPU, 15.5 min. 108 candidate lists (12 first-stage + 96 fusions), each with
and without cross-encoder reranking = 216 pipelines, evaluated on all 4 query sets. Raw: `raw/05_*_run1.*`.

**Dev leaderboard (top 5 of 216, by MRR@10; cost = estimated ms per query):**

| Pipeline | dev MRR@10 | dev nDCG@10 | cost ms |
|---|---|---|---|
| rrf(bge, rm3) > ce | **0.4174** | 0.4835 | 342 |
| rrf(bge+qe2, rm3) > ce | 0.4173 | 0.4835 | 1,168 |
| rrf(bm25+qe2, splade, bge+qe2) > ce | 0.4171 | 0.4819 | 2,945 |
| rrf(bm25+qe2, splade, bge+qe3) > ce | 0.4171 | 0.4818 | 4,132 |
| rrf(bge, bm25) > ce | 0.4169 | 0.4824 | 283 |

The top 25 are all reranked and lie within 0.002 MRR@10 of each other (many exactly 0.4154): once the cross-encoder
reorders a good top 100, the candidate list barely matters on dev. The dev winner is therefore partly luck; among
near-ties the cheap ones (no LLM: 283-342 ms) are the sensible choice.

**Family winners on dev, then the final test (DL19 + DL20 = 97 queries; p = paired t-test vs best fixed on nDCG@10):**

| System (chosen on dev) | DL19 nDCG@10 | DL20 nDCG@10 | both | p vs best fixed | win/tie/loss | cost ms |
|---|---|---|---|---|---|---|
| BM25 (baseline) | 0.4973 | 0.4876 | 0.4919 | 1.8e-16 | 14/0/83 | 222 |
| best without LLM or CE: SPLADE++ | 0.7308 | 0.7197 | 0.7246 | 0.004 | 32/9/56 | 1,304 |
| **best fixed (dev) = best with CE, no LLM: rrf(bge, rm3) > ce** | 0.7506 | 0.7455 | 0.7478 | - | - | 342 |
| best with LLM, no CE: rrf(bge+qe2, splade) | **0.7759** | **0.7650** | **0.7698** | 0.065 | 49/8/40 | 2,145 |
| router (ridge + dense features) | 0.7447 | 0.7427 | 0.7436 | 0.30 | 10/71/16 | 877 |
| oracle over the 4 router candidates (upper bound) | 0.8035 | 0.8122 | 0.8084 | 1.5e-8 | 59/38/0 | 1,225 |

**Other DL results (RQ3, RQ4):** rrf(bge, splade) 0.7539 / 0.7407 (beats both parts on DL, though not on dev);
rrf(bge, bm25) 0.6765 / 0.6251 (worse than BGE alone); reranking: bm25 > ce 0.7315 / 0.6793, bge > ce 0.7463 / 0.7449,
splade > ce 0.7495 / 0.7439.

**Router (trained on rtrain, chosen on dev):** candidates BM25, SPLADE++, rrf(bge, rm3) > ce, rrf(bge+qe2, splade).
Best on dev: ridge regression with the "+dense" features (dev MRR@10 0.4160, vs 0.4174 for the best fixed).
Gradient-boosted trees did worse (0.39).

**Findings so far:**
* Best fixed pipeline: BGE and BM25+RM3 fused, then reranked: **0.748 nDCG@10 on DL19+DL20 at ~342 ms**, +0.256
  over BM25 (p < 1e-15) and +0.023 over the best single retriever SPLADE++ (p = 0.004), at a quarter of SPLADE's cost.
* The best pipeline **on DL** is the LLM-expanded fusion rrf(bge+qe2, splade) without reranking (0.770, +0.022,
  p = 0.065, not significant at 0.05), at 6x the cost. Dev did not pick it (dev MRR@10 0.3867): the same dev-vs-DL
  disagreement about expansion seen in steps 4a and 4c.
* **The router does not beat the best fixed pipeline** (0.744 vs 0.748, p = 0.30) and costs 2.6x more, although
  the oracle shows a large headroom (0.808, +0.061): per query, the best candidate differs a lot, but our cheap
  pre-retrieval features cannot predict which. An honest negative result for RQ5.
* Which queries gain (rtrain + dev, nDCG@10 differences): BGE beats BM25 most on definition and "who"/"where"
  questions (+0.19 to +0.34) and not at all on yes/no questions starting with "is"/"do" (-0.02 / -0.07). Expansion
  with GPT-3.5 hurts BGE on nearly every query type on MS MARCO, most on "define"/"definition" (-0.11). The best
  fixed pipeline's gain over BM25 is largest for short queries (1-3 words: +0.276; 7+ words: +0.205).

### 7b. Final run: with qeft/qeft4 (01 v4, 02b run 3, 04 run 2), pretrained cross-encoder (2026-12-04)
Kaggle `satanipoojan123/05-combine-router-eval` Version 1, CPU, 19.5 min. Inputs: irp-base, irp-qe, both 03b outputs,
01_sparse (Meet), 02b_dense and 04_fusion_rerank v2 (Poojan), plus Meet's 04 v1 so that its measured reranking cost
(45.9 ms per 100 pairs) is used. 16 first-stage runs + 176 fusions = 192 candidate lists, each with and without
reranking = 384 pipelines on 4 query sets. Raw: `raw/05_*_run2.*`. The single-system tables (RQ1-RQ4) are identical to
steps 1-5 (same runs), so only the new parts are listed here.

**Dev leaderboard (top 5 of 384, by MRR@10):**

| Pipeline | dev MRR@10 | dev nDCG@10 | cost ms |
|---|---|---|---|
| rrf(bge, bm25+qeft4) > ce | **0.4177** | 0.4844 | 1,646 |
| rrf(bge, rm3) > ce | 0.4174 | 0.4835 | 344 |
| rrf(bge+qe2, rm3) > ce | 0.4173 | 0.4835 | 1,170 |
| rrf(bm25+qe2, splade, bge+qe2) > ce | 0.4171 | 0.4819 | 2,947 |
| rrf(bm25+qe3, splade, bge+qeft) > ce | 0.4171 | 0.4818 | 3,786 |

**Family winners on dev, then the final test (DL19 + DL20 = 97 queries; p = paired t-test vs best fixed on nDCG@10):**

| System (chosen on dev) | DL19 nDCG@10 | DL20 nDCG@10 | both | p vs best fixed | win/tie/loss | cost ms |
|---|---|---|---|---|---|---|
| BM25 (baseline) | 0.4973 | 0.4876 | 0.4919 | 1.8e-16 | 14/0/83 | 222 |
| best without LLM or CE: SPLADE++ | 0.7308 | 0.7197 | 0.7246 | 0.002 | 32/9/56 | 1,304 |
| best with CE, no LLM: rrf(bge, rm3) > ce | 0.7506 | 0.7455 | 0.7478 | 0.20 | 3/89/5 | 344 |
| best with LLM, no CE: rrf(bge+qe2, splade) | **0.7759** | **0.7650** | **0.7698** | 0.093 | 49/8/40 | 2,147 |
| **best fixed (dev): rrf(bge, bm25+qeft4) > ce** | 0.7516 | 0.7480 | 0.7496 | - | - | 1,646 |
| router (ridge + dense features) | 0.7446 | 0.7436 | 0.7440 | 0.21 | 11/69/17 | 1,363 |
| oracle over the 5 router candidates (upper bound) | 0.8047 | 0.8134 | 0.8095 | 2.1e-8 | 60/37/0 | 1,266 |

**Router:** candidates as in 7a plus the new best fixed. Ridge + dense features again best on dev (MRR@10 0.4153 vs
0.4177 for the best fixed; dev oracle 0.5416); on dev it picks rrf(bge, rm3) > ce 110x, rrf(bge, bm25+qeft4) > ce 104x,
SPLADE 76x, rrf(bge+qe2, splade) 7x, BM25 3x. Gradient-boosted trees again worse (0.39).

**Findings (final):**
* The dev winner changed to rrf(bge, bm25+qeft4) > ce, but only by 0.0003 MRR@10 over rrf(bge, rm3) > ce, and on DL the
  two are tied (0.750 vs 0.748, p = 0.20, same nDCG@10 on 89 of 97 queries). The fine-tuned expansion therefore adds ~1.3 s per
  query for no measurable gain: **rrf(bge, rm3) > ce stays the recommended fixed pipeline** (same quality, 5x cheaper).
* All conclusions of 7a hold: the LLM-expanded fusion without reranking is best on DL (0.770, p = 0.09 vs best fixed,
  not significant); the router does not beat the best fixed pipeline (0.744, p = 0.21) although the oracle shows
  +0.06 headroom; gains by query type are the same as in 7a (raw/05_gains_by_query_type_run2.csv adds bge+qeft vs bge:
  the fine-tuned expansion hurts BGE on 16 of 17 query groups).
* The fine-tuned cross-encoder (6b) is not in this run; see 7c for the run with it.

### 7c. Final run with both rerankers: pretrained (`>ce`) and fine-tuned (`>ceft`, from 04b) (2026-12-05)
Kaggle `satanipoojan123/05-combine-router-eval` Version 2, CPU, 21.5 min. Inputs as 7b plus the 04b output
(`ce/scores_finetuned.tsv`). 192 candidate lists x {none, ce, ceft} = 576 pipelines. Raw: `raw/05_*_run3.*`.
Single-retriever, expansion and fusion tables are unchanged; only reranking and the dev choices change.

**Pretrained vs fine-tuned reranker (nDCG@10; dev MRR@10):**

| Candidate list | dev MRR@10 ce -> ceft | DL19 ce -> ceft | DL20 ce -> ceft |
|---|---|---|---|
| bm25 | 0.3845 -> 0.3866 | 0.7315 -> 0.7259 | 0.6793 -> 0.6710 |
| bge | 0.4147 -> 0.4206 | 0.7463 -> 0.7265 | 0.7449 -> 0.7269 |
| splade | 0.4154 -> 0.4192 | 0.7495 -> 0.7299 | 0.7439 -> 0.7260 |
| rrf(bge, splade) | 0.4154 -> 0.4192 | 0.7481 -> 0.7297 | 0.7435 -> 0.7260 |

**Dev leaderboard:** all top 25 of 576 now use `>ceft` (best rrf(bge+qe2, rm3) > ceft, MRR@10 0.4226; the cheap
rrf(bge, bm25) > ceft 0.4219 and bge > ceft 0.4206 at 63 ms).

**Final test (DL19 + DL20; p vs the new best fixed):**

| System (chosen on dev) | DL19 nDCG@10 | DL20 nDCG@10 | both | p vs best fixed | win/tie/loss | cost ms |
|---|---|---|---|---|---|---|
| BM25 (baseline) | 0.4973 | 0.4876 | 0.4919 | 2.2e-16 | 14/0/83 | 222 |
| best without LLM or CE: SPLADE++ | 0.7308 | 0.7197 | 0.7246 | 0.036 | 35/10/52 | 1,304 |
| best with CE, no LLM: rrf(bge, bm25) > ceft | 0.7325 | 0.7307 | 0.7315 | 0.011 | 6/65/26 | 285 |
| best with LLM, no CE: rrf(bge+qe2, splade) | **0.7759** | **0.7650** | **0.7698** | 0.043 | 52/9/36 | 2,147 |
| **best fixed (dev): rrf(bge+qe2, rm3) > ceft** | 0.7542 | 0.7408 | 0.7468 | - | - | 1,170 |
| router (ridge) | 0.7322 | 0.7223 | 0.7267 | 0.021 | 18/47/32 | 1,156 |
| oracle over the 5 router candidates (upper bound) | 0.8041 | 0.8165 | 0.8110 | 6.0e-10 | 63/34/0 | 1,270 |

**Findings:**
* **Fine-tuning the reranker on more MS MARCO train data helps on MS MARCO and hurts on TREC DL.** On dev, `>ceft`
  beats `>ce` for every list (+0.002 to +0.006 MRR@10) so every dev winner switches to it; on DL19/DL20 it loses
  0.006-0.020 nDCG@10 for every list. Dev (sparse labels, one relevant passage, same distribution as training) rewards
  putting that one passage first; DL (deep graded judgments) rewards the whole top 10; our explanation (not tested) is that the extra in-domain
  training makes the model more confident on the MS MARCO style of relevance at the cost of the broader ranking.
  A clear case of the dev-vs-test gap that runs through this project (also steps 4a, 4c, 7a).
* With `>ceft` the dev-chosen best fixed pipeline scores 0.747 on DL, slightly *below* 7b's 0.750 (pretrained
  reranker), and the router falls to 0.727, now significantly worse than the best fixed (p = 0.02).
* The best DL system is still the LLM-expanded fusion rrf(bge+qe2, splade) without reranking (0.770; now p = 0.04 vs
  the best fixed). The oracle (0.811) shows the per-query headroom is unchanged.
* For the report, 7b (pretrained reranker) is the main final result; 7c is the fine-tuning ablation.

