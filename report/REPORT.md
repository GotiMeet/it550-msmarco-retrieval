# Query-Adaptive Retrieval on MS MARCO: Sparse, Dense, LLM Expansion, Fusion, Reranking and a Query-Level Router

IT550 Information Retrieval, course project. Team: Meet Goti, Poojan Satani.

> Draft. Places marked **[TBD: from notebook 05]** (or another notebook) are filled in when the final runs finish.

## Abstract

We build retrieval pipelines over the full MS MARCO v1 passage collection (8,841,823 passages) from cached building
blocks: sparse retrieval (BM25, BM25+RM3, SPLADE++), dense retrieval (BGE-base), LLM query expansion (GPT-3.5
query2doc pseudo-documents, three prompts of our own with Qwen3-4B, and Qwen3-4B fine-tuned with LoRA and QLoRA to
imitate query2doc), reciprocal rank fusion and cross-encoder reranking. Every choice is made on a 300-query MS MARCO
dev set; TREC DL19 and DL20 are used once, for the final test. We then ask whether one fixed pipeline is best, or
whether a query-level router that picks a pipeline per query does better for its cost.
**[TBD: from notebook 05: one-sentence answer with the headline numbers.]**

## 1. Introduction

A search engine for passages has to find, among millions of passages, the few that answer a short query. Modern
systems do this in stages: a cheap *first-stage retriever* returns about 1,000 candidates from the whole collection,
and more expensive models then re-order the top of that list. There are many choices at each stage (lexical or
neural retrieval, rewriting the query with a large language model, merging several result lists, reranking), and
each choice costs time. Two questions follow. Which combination works best overall? And does the best choice depend
on the query, so that a system that decides *per query* which pipeline to run could be better, or cheaper, than any
single fixed pipeline?

We answer these questions on the MS MARCO passage collection with six research questions:

1. **RQ1** How do sparse (BM25) and dense (BGE) retrieval compare on the same queries?
2. **RQ2** Does LLM query expansion help, which prompt works best, and does fine-tuning the LLM help further?
3. **RQ3** Does fusing sparse and dense rankings (RRF) help?
4. **RQ4** Does cross-encoder reranking improve the strongest candidate sets?
5. **RQ5** Best fixed pipeline vs a learned query-level router, in quality and in cost.
6. **RQ6** Which kinds of queries gain from each method, and when do expansion or routing hurt?

Our approach is to compute every building block once per query and cache it (run files, pseudo-documents,
cross-encoder scores). Combinations are then cheap to evaluate, so we can compare *all* of them, with an estimated
cost for each, instead of a hand-picked few.

## 2. Related work

**Benchmarks.** MS MARCO [1] is a large passage-ranking collection built from Bing queries, with about one passage
judged relevant per query (sparse, binary judgments). The TREC Deep Learning tracks of 2019 and 2020 [2, 3] reuse the
same collection with a few dozen queries each, judged deeply by NIST assessors on a 0-3 scale. MS MARCO is good for
training and tuning; TREC DL is the more reliable test.

**Lexical retrieval.** BM25 [4] scores a passage by how often it contains the query words, weighted by how rare each
word is in the collection (inverse document frequency) and normalised by passage length. RM3 [5, 6] is pseudo-relevance
feedback: it assumes the top-ranked passages are relevant, adds their most typical words to the query and searches
again.

**Learned sparse and dense retrieval.** SPLADE [7, 8] uses a BERT model to give every query and passage weights over
the whole vocabulary, including related words that do not appear in the text, and still searches an inverted index.
Dense retrievers such as DPR [9] encode the query and the passage as vectors and rank by their similarity; BGE [10] is
a strong general-purpose embedding model of this kind. Pyserini [11] provides prebuilt indexes and reproducible
baselines for all of these, which we use.

**LLM query expansion.** Query2doc [12] asks a large language model (GPT-3.5) to write a short passage that answers
the query (a *pseudo-document*) and appends it to the query; this gives large gains for BM25. HyDE [13] follows the
same idea for dense retrieval, searching with the embedding of a generated passage. We compare the original GPT-3.5
pseudo-documents with prompts of our own on a small open model.

**Rank fusion and reranking.** Reciprocal rank fusion (RRF) [14] merges ranked lists by summing 1 / (k + rank), which
avoids comparing raw scores on different scales and is a strong, parameter-light method. Cross-encoders [15] read the
query and a passage together in one transformer and output a relevance score; they are far more accurate than
first-stage retrievers but too slow to apply to the whole collection, so they rerank the top candidates. We use a
small MiniLM [16] cross-encoder trained on MS MARCO.

**Parameter-efficient fine-tuning.** LoRA [17] freezes a pretrained model and trains small low-rank matrices added to
some of its weight matrices, so only a fraction of a percent of the parameters change. QLoRA [18] stores the frozen
model in 4-bit precision (the NF4 data type) to save GPU memory, and trains LoRA adapters on top.

**Query performance prediction and routing.** Query performance prediction (QPP) estimates, before or after
retrieval, how well a system will do on a query: pre-retrieval predictors use query statistics such as word rarity,
post-retrieval ones use the score distribution of the result list, e.g. clarity [19] or the spread of the top scores
(NQC) [20]; see [21] for an overview. Selective query expansion [22] uses such predictions to decide per query whether
to expand. Closest to our router, Arabzadeh et al. [23] predict per query whether a sparse or a dense retriever is
the better choice, trading effectiveness against efficiency. Our router follows this line: it uses cheap pre- and
post-retrieval features (query words, word rarity, the shape of the BM25 scores) to choose among several full
pipelines, and we report its cost next to its quality.

## 3. Data and splits

**Collection.** MS MARCO v1 passages (8,841,823), official `collectionandqueries.tar.gz`. All systems search the full
collection.

**Query sets.** All MS MARCO queries come from dev.small (6,980 judged queries), shuffled once with seed 42 and
frozen:

| Set | Queries | Use |
|---|---|---|
| dev | 300 (first 300 of the shuffle) | all tuning and model selection |
| rtrain | 1,000 (next 1,000) | router training |
| DL19 | 43 judged TREC queries | final test only |
| DL20 | 54 judged TREC queries | final test only |

*qrels* (query relevance judgments) list, per query, which passages are relevant. MS MARCO qrels are binary; DL19/DL20
qrels are graded 0 (irrelevant) to 3 (perfectly relevant).

The router is trained on dev.small queries rather than MS MARCO train queries because BGE, SPLADE++ and the
cross-encoder were trained on MS MARCO train: their per-query scores there are inflated and would teach the router the
wrong lesson. Data for fine-tuning comes only from MS MARCO train (2,000 queries for the LLM, 10,000 for the
cross-encoder), so it never overlaps with the evaluated queries. Nothing is ever tuned on DL19/DL20.

Our 300 dev queries turn out a little easier than the full dev.small (BM25 MRR@10 0.231 vs about 0.187 published; on
rtrain 0.183). All systems are compared on the same queries, so comparisons stay fair.

## 4. Methods

### 4.1 Sparse retrieval
* **BM25** (Pyserini prebuilt Lucene index `msmarco-v1-passage`), k1 = 0.82, b = 0.68, top 1,000.
* **BM25 + RM3.** A grid of 8 settings was tried on dev; chosen: 5 feedback passages, 10 expansion terms, original
  query weight 0.7.
* **SPLADE++ EnsembleDistil** [8]: prebuilt impact index, query encoder `naver/splade-cocondenser-ensembledistil` on CPU.

### 4.2 Dense retrieval
**BGE-base-en-v1.5** [10] with Pyserini's prebuilt passage vectors (768 dimensions, normalised, so inner product =
cosine similarity). The fp32 index (25 GB download, 27 GB unpacked) is too large to hold in Kaggle's 33 GB of RAM next
to everything else, so we stream it once and store the vectors in
fp16 (13.6 GB), then search *exactly* (every passage is scored; no approximate index) in shards. Queries get BGE's
instruction prefix "Represent this sentence for searching relevant passages: ". The fp16 conversion loses nothing:
our scores equal the published ones (Table 1).

### 4.3 LLM query expansion
Each query gets a pseudo-document that is appended to it. For BM25 the original query is repeated n times before
the pseudo-document, so the original words keep their weight (n ∈ {1, 3, 5, 10}, chosen on dev; n = 5 for q2d, as in
the query2doc paper, and n = 10 for qe1, qe2 and qe3); for BGE the pseudo-document is simply appended.

| Id | Generator | Prompt |
|---|---|---|
| q2d | GPT-3.5 (text-davinci-003), released by the query2doc authors [12] | few-shot |
| qe1 | Qwen3-4B-Instruct-2507 (ours) | few-shot: 4 (query, passage) examples from MS MARCO train |
| qe2 | Qwen3-4B (ours) | zero-shot instruction to write a short answer passage |
| qe3 | Qwen3-4B (ours) | grounded: the query plus the BM25 top-3 passages as context |
| qeft | Qwen3-4B + LoRA adapter (ours, Section 4.4) | zero-shot, model fine-tuned on query2doc pairs |
| qeft4 | Qwen3-4B (4-bit) + QLoRA adapter (ours) | as qeft |

Decoding: greedy (deterministic), at most 128 new tokens, fp16 on NVIDIA T4 GPUs. qe1-qe3: 1,397 queries × 3 prompts
= 4,191 pseudo-documents, about 90 words each.

### 4.4 Fine-tuning the LLM: LoRA vs QLoRA
We fine-tune Qwen3-4B to write query2doc-style pseudo-documents, i.e. to imitate GPT-3.5 (a form of distillation from
a large closed model into a small open one). Training pairs: 2,000 MS MARCO train queries with their GPT-3.5
pseudo-documents from the query2doc release (seed 42; the 4 few-shot examples of qe1 excluded), plus 200 held out
for a validation loss. Settings: LoRA rank 16, alpha 32, dropout 0.05, on all attention and MLP projections
(q, k, v, o, gate, up, down); AdamW, learning rate 2e-4 with linear decay and 5% warm-up, effective batch 16
(4 × 4 gradient accumulation), 1 epoch (125 optimizer steps), sequences up to 320 tokens, gradient checkpointing;
one T4 GPU. The adapters have 33.0M trainable parameters (0.81% of the 4.06B in the model).
* **LoRA (`lora16`)**: frozen base model in fp16, adapters trained in fp32 with fp16 autocast.
* **QLoRA (`qlora4`)**: frozen base model quantised to 4-bit NF4 with double quantisation, fp16 compute.

The fine-tuned model then writes one pseudo-document per query with the same decoding as qe1-qe3 (greedy, at most 128
new tokens). We compare the two modes on GPU memory, time per training step, validation loss, generation speed and
the retrieval quality of the resulting expansions (Section 6.3).

### 4.5 Fusion
Reciprocal rank fusion [14]: score(p) = Σ over runs of 1 / (60 + rank of p in that run), with the constant 60 fixed
in advance (the standard value, not tuned). We fuse every pair of first-stage runs, plus triples of (one BM25-type
run, SPLADE++, one BGE-type run).

### 4.6 Reranking
Cross-encoder `cross-encoder/ms-marco-MiniLM-L-6-v2` (22M parameters) rescores the top 100 of a candidate run. Every
(query, passage) pair in the union of all candidates' top 100 (the *pool*) is scored once, so any pipeline can be
reranked later without running the model again. Optionally (notebook 04b) the cross-encoder is fine-tuned further on
10,000 MS MARCO train queries, with negatives sampled from BM25 ranks 21-100 and the learning rate (2e-6 or 7e-6)
chosen on dev. **[TBD: whether 04b ran.]**

### 4.7 All combinations, cost model, best fixed pipeline
Notebook 05 evaluates every combination: each first-stage run and each fusion, each with and without reranking.
Each pipeline gets an **estimated cost per query** = its first-stage retrievals + generating each pseudo-document it
uses + reranking 100 passages. Component costs measured in our notebooks:

| Component | Estimated cost per query | Hardware |
|---|---|---|
| BM25 | ~165-300 ms | Kaggle CPU (single-thread equivalent) |
| BM25 + RM3 | ~245-355 ms | Kaggle CPU (single-thread equivalent) |
| BM25 + q2d (long query) | ~540 ms | Kaggle CPU (single-thread equivalent) |
| BM25 + qe1/qe2/qe3 (n = 10, longer query) | ~690-780 ms | Kaggle CPU (single-thread equivalent) |
| SPLADE++ (incl. query encoding) | ~1,350-1,500 ms | Kaggle CPU (single-thread equivalent) |
| BGE (encode + exact search) | 14.9 ms | T4 GPU |
| Pseudo-document qe1 / qe2 / qe3 | 1,550 / 830 / 1,190 ms | one T4 GPU, batch 16 (amortised) |
| Cross-encoder, 100 passages | **[TBD: from notebook 04]** | T4 GPU |

The sparse costs are wall time × 4 threads / number of queries, i.e. single-thread-equivalent CPU time per query.
The pseudo-document costs are GPU time per query amortised over batches of 16 queries, not single-query latency.

For q2d (made with the GPT-3.5 API, which we cannot time) we use our few-shot generation time (qe1) as a stand-in.
These are estimates for comparing pipelines, not production latencies (sparse times include Java start-up on small
query sets).

The **best fixed pipeline** is the one with the highest dev MRR@10 (ties → cheaper).

### 4.8 Query-level router
Candidates = the dev winners of each family: the BM25 baseline, the best pipeline without LLM or cross-encoder, the
best with a cross-encoder but no LLM, the best with an LLM but no cross-encoder, and the best fixed pipeline. For each
candidate a regression model predicts its per-query nDCG@10; the router runs the candidate with the highest
prediction. Features are known *before* running the expensive pipelines (BM25 always runs first):
* query: number of words and characters, contains a digit, question word (what / how / who / ...);
* word rarity: IDF = log(N / number of passages containing the word); minimum, mean and maximum over the query words;
* BM25 score shape: top-1 score, gaps top1-top2 and top1-top10, mean and spread of the top 10 (a flat top 10 suggests
  BM25 is unsure), in the spirit of post-retrieval QPP [20];
* optional "+dense" set: BGE's top-1 score, its top1-top10 gap and the overlap of the BM25 and BGE top 10; this needs
  the BGE search too, so its cost is added.

Models: ridge regression or a small gradient-boosted tree ensemble, trained on rtrain; model type and feature set
chosen on dev (by dev MRR@10, the same criterion as the best fixed pipeline). The **oracle** picks the truly best candidate per query: an upper bound that no real router reaches,
reported for reference only.

## 5. Experimental setup

**Platform.** Kaggle notebooks: CPU sessions with 4 cores and 32.9 GB RAM; GPU sessions with 2 × NVIDIA T4 (16 GB
each, no bf16 support, so everything runs in fp16). Python 3.13, PyTorch, Pyserini (Lucene) and `ir_measures`.
One notebook per stage, built from Python sources in `src/` with a shared helper module `src/irlib.py`; stages hand
over cached outputs (run files, pseudo-documents, cross-encoder scores) as Kaggle datasets or notebook outputs.

| # | Notebook | Hardware | What it produces |
|---|---|---|---|
| 00 | setup_data | CPU | splits, queries, qrels, collection, q2d pseudo-docs |
| 01 | sparse | CPU | BM25, RM3, SPLADE++, BM25 + each expansion |
| 02a / 02b | dense_vectors / dense | CPU / GPU | fp16 BGE vectors; BGE, BGE + each expansion |
| 03a / 03 | qe_inputs / llm_expansion | CPU / GPU | Qwen3-4B pseudo-documents qe1-qe3 |
| 03b | llm_lora | GPU | LoRA / QLoRA adapters, pseudo-documents qeft / qeft4 |
| 04 / 04b | fusion_rerank / ce_finetune | GPU | fusion pool, cross-encoder scores (pretrained / fine-tuned) |
| 05 | combine_router_eval | CPU | all combinations, leaderboard, router, final test |

**Metrics** (computed with `ir_measures`):
* **nDCG@10** (normalised discounted cumulative gain): rewards relevant passages near the top, using the graded
  labels, normalised so that a perfect ranking scores 1. Main measure on DL19/DL20.
* **MRR@10** (mean reciprocal rank): 1 / rank of the first relevant passage in the top 10 (0 if none), averaged over
  queries. Main measure on MS MARCO dev, where there is usually one relevant passage.
* **R@100, R@1000** (recall): share of all relevant passages found in the top 100 / 1000. Shows what a reranker can
  still reach.
* **MAP** (mean average precision) over the whole ranking.

On DL, binary measures (MRR, recall, MAP) count grade ≥ 2 as relevant (TREC convention). Differences on DL19/DL20 are
tested with paired t-tests over queries, and we report win / tie / loss counts.

**Protocol.** All settings (RM3 parameters, expansion weight n, which pipelines are best, router model and features)
are chosen on dev only. DL19/DL20 are evaluated once, at the end.

## 6. Results

### 6.1 First-stage baselines (RQ1)

Table 1. Single retrievers.

| Pipeline | dev MRR@10 | DL19 nDCG@10 | DL20 nDCG@10 | DL19 R@1000 | DL20 R@1000 |
|---|---|---|---|---|---|
| BM25 | 0.2314 | 0.4973 | 0.4876 | 0.7450 | 0.8031 |
| BM25 + RM3 | 0.2307 | 0.5172 | 0.4993 | 0.7959 | 0.8318 |
| SPLADE++ | **0.4012** | **0.7308** | **0.7197** | 0.8728 | 0.8998 |
| BGE-base | 0.3538 | 0.7016 | 0.6768 | 0.8427 | 0.8547 |

BM25, SPLADE++ and BGE reproduce the published Pyserini numbers exactly, which validates the setup. Dense retrieval
beats BM25 by about 0.20 nDCG@10 on both DL sets; the learned sparse SPLADE++ is the best single retriever. RM3
raises recall (R@1000 +0.05 on DL19) but not the top of the ranking on dev.

### 6.2 Query expansion (RQ2)

Table 2. Effect of each pseudo-document on BM25 and BGE.

| Pipeline | dev MRR@10 | DL19 nDCG@10 | DL20 nDCG@10 |
|---|---|---|---|
| BM25 | 0.2314 | 0.4973 | 0.4876 |
| BM25 + q2d (GPT-3.5) | 0.2558 | **0.6748** | **0.6374** |
| BM25 + qe1 (few-shot) | 0.2709 | 0.6252 | 0.5991 |
| BM25 + qe2 (zero-shot) | **0.2735** | 0.6474 | 0.6012 |
| BM25 + qe3 (BM25-grounded) | 0.2537 | 0.6219 | 0.5841 |
| BM25 + qeft / qeft4 | [TBD: from 03b + 01 re-run] | | |
| BGE | **0.3538** | 0.7016 | 0.6768 |
| BGE + q2d (GPT-3.5) | 0.3283 | 0.6996 | 0.6872 |
| BGE + qe1 (few-shot) | 0.3200 | 0.6832 | 0.6739 |
| BGE + qe2 (zero-shot) | 0.3214 | **0.7167** | 0.7004 |
| BGE + qe3 (BM25-grounded) | 0.3049 | 0.6982 | **0.7250** |

* For BM25, expansion is the single largest gain we see: GPT-3.5 pseudo-documents add +0.18 nDCG@10 on DL19 and
  +0.15 on DL20, and our Qwen pseudo-documents add +0.10 to +0.15. On MS MARCO dev our zero-shot and few-shot Qwen
  prompts beat GPT-3.5 (0.2735 / 0.2709 vs 0.2558 MRR@10), but on DL19/DL20 GPT-3.5 is clearly better (0.6748 /
  0.6374 vs 0.6474 / 0.6012 for qe2), so dev and DL disagree here too. Zero-shot (qe2) is our best prompt and also the
  cheapest to generate. Qwen pseudo-documents need the original query repeated 10 times (GPT-3.5: 5); with only one
  repetition every Qwen expansion is worse than no expansion on dev (MRR@10 0.175-0.225 vs 0.231), i.e. the
  generated text alone drifts away from the query.
* For BGE, every expansion **lowers** dev MRR@10 (by 0.025-0.049; the same on rtrain), so dev selection keeps plain
  BGE. On DL the zero-shot (qe2) and BM25-grounded (qe3) prompts help a little (up to +0.048 nDCG@10 and +0.06 R@1000
  on DL20), and our zero-shot Qwen is as good as or better than GPT-3.5 query2doc there. A likely reason for the
  disagreement: MS MARCO dev has about one judged passage per query, BGE was trained on exactly that style of query,
  and MRR@10 punishes any drift away from that passage; DL has many graded judgments per query and rewards a broader
  query that finds more of them.

Pseudo-document statistics (Qwen3-4B, 128-token limit):

| Prompt | Words per pseudo-doc | Hit 128-token limit | GPU seconds per query |
|---|---|---|---|
| qe1 few-shot | 90.1 | 62% | 1.55 |
| qe2 zero-shot | 92.8 | 64% | 0.83 |
| qe3 BM25-grounded | 93.5 | 54% | 1.19 |

### 6.3 LoRA vs QLoRA (RQ2, fine-tuning)

Table 3. Fine-tuning Qwen3-4B on 2,000 query2doc pairs (one T4 GPU, same settings for both modes, Section 4.4).

| | LoRA (`lora16`, qeft) | QLoRA (`qlora4`, qeft4) |
|---|---|---|
| GPU memory after loading the model | 8.23 GB | **3.59 GB** |
| Peak GPU memory during training | 10.49 GB | **6.79 GB** |
| Seconds per training step | **5.6** | 6.7 |
| Training time (125 steps) | **11.7 min** | 13.9 min |
| Validation loss, start → end | 2.888 → **1.314** | 2.731 → 1.334 |
| Generation, GPU seconds per query | **0.49** | 1.17 |
| Words per pseudo-document | 58.3 | 58.4 |
| Pseudo-documents hitting the 128-token limit | 1.9% | 2.4% |

* **QLoRA trades speed for memory.** Storing the frozen weights in 4-bit cuts peak GPU memory by 35% (10.5 → 6.8 GB),
  but each training step is 19% slower and generation is 2.4 times slower, because the 4-bit weights are
  de-quantised on every forward pass. Its validation loss ends slightly higher (1.334 vs 1.314).
* **For a 4B model QLoRA is not needed:** 16-bit LoRA already fits a 16 GB T4 with room to spare. QLoRA pays off only
  for larger models (e.g. an 8B model, about 16 GB in fp16, would not fit a T4 with 16-bit LoRA).
* **Most of the learning happens early.** About 98% of the drop in validation loss happens in the first 25 of 125
  steps (LoRA: 2.888 → 1.339 at step 25), which suggests that far fewer training pairs might suffice (not tested).
* **Fine-tuning changes the style.** The fine-tuned pseudo-documents are short like GPT-3.5's (about 58 words) and
  are rarely cut off (2%), whereas the prompted ones are about 90 words and 54-64% hit the 128-token limit (Section
  6.2). Being shorter, LoRA generation (0.49 s per query) is also cheaper than our cheapest prompt (qe2, 0.83 s).
* **Fine-tuning does not stop hallucination.** For the query "define hin" (a hin is an ancient Hebrew unit of
  liquid volume) the LoRA model writes that a hin is a metric unit "equal to 1/1000 of a liter, or 1000
  milliliters" (wrong and self-contradictory), and the QLoRA model calls it a traditional Chinese medicine. On
  common queries ("do goldfish grow", "define visceral?") the two models write almost the same correct passage.

Retrieval quality of the fine-tuned expansions (BM25 / BGE + qeft / qeft4): **[TBD: from the 01 / 02b re-runs.]**

### 6.4 Fusion (RQ3)
[TBD: from notebook 05 (`05_rq_tables.md`, RQ3).]

### 6.5 Reranking (RQ4)
[TBD: from notebook 05 (`05_rq_tables.md`, RQ4): candidate R@100 before reranking vs nDCG@10 after.]

### 6.6 Best fixed pipeline vs router (RQ5)
[TBD: from notebook 05: dev leaderboard top 10 with cost; quality-vs-cost plot; router table; final DL19/DL20 table
with t-tests and win/tie/loss.]

### 6.7 Which queries gain (RQ6)
[TBD: from notebook 05: gains by query type.]

## 7. Discussion
[TBD: from notebook 05: short answers to RQ1-RQ6.]

## 8. Limitations

* **Kaggle GPU access** was the main practical bottleneck: GPU commits queued for up to a day and were cancelled, so
  several GPU stages ran in interactive sessions.
* **Optimistic dev winner.** With hundreds of pipelines compared on 300 dev queries, the dev winner's dev score is
  partly luck; the DL19/DL20 numbers are the honest estimate.
* **Small test sets.** DL19 and DL20 have 43 and 54 queries, so small differences (a few hundredths of nDCG@10) are
  often not significant; we report paired t-test p-values in Section 6.6.
* **Dev vs DL disagree** on whether expansion helps dense retrieval (Section 6.2), so choices made on dev may not be
  the best choices on DL.
* **Cost estimates** mix CPU and GPU timings and use our own generation time as a stand-in for the GPT-3.5 API.
* **Small fine-tuning budget.** The LLM is fine-tuned on 2,000 pairs for one epoch, far less than query2doc's data.
* [TBD: anything that did not run before the deadline.]

## 9. Reproducibility

Notebooks are built from `src/` with `python build_notebooks.py`; `RUN_PLAN.md` lists the run order, hardware and
inputs. Every result is logged in `results/RESULTS.md`, with the raw tables in `results/raw/`. Large files (indexes,
vectors, run files, pseudo-documents, cross-encoder scores) live on Kaggle.

## References

- [1] P. Bajaj et al. MS MARCO: A Human Generated MAchine Reading COmprehension Dataset. arXiv:1611.09268, 2016.
- [2] N. Craswell, B. Mitra, E. Yilmaz, D. Campos, E. M. Voorhees. Overview of the TREC 2019 Deep Learning Track. TREC 2019.
- [3] N. Craswell, B. Mitra, E. Yilmaz, D. Campos. Overview of the TREC 2020 Deep Learning Track. TREC 2020.
- [4] S. Robertson, H. Zaragoza. The Probabilistic Relevance Framework: BM25 and Beyond. Foundations and Trends in IR, 2009.
- [5] V. Lavrenko, W. B. Croft. Relevance-Based Language Models. SIGIR 2001.
- [6] N. Abdul-Jaleel et al. UMass at TREC 2004: Novelty and HARD. TREC 2004 (RM3).
- [7] T. Formal, B. Piwowarski, S. Clinchant. SPLADE: Sparse Lexical and Expansion Model for First Stage Ranking. SIGIR 2021.
- [8] T. Formal, C. Lassance, B. Piwowarski, S. Clinchant. From Distillation to Hard Negative Sampling: Making Sparse Neural IR Models More Effective. SIGIR 2022.
- [9] V. Karpukhin et al. Dense Passage Retrieval for Open-Domain Question Answering. EMNLP 2020.
- [10] S. Xiao, Z. Liu, P. Zhang, N. Muennighoff. C-Pack: Packaged Resources to Advance General Chinese Embedding (BGE). arXiv:2309.07597, 2023.
- [11] J. Lin et al. Pyserini: A Python Toolkit for Reproducible Information Retrieval Research with Sparse and Dense Representations. SIGIR 2021.
- [12] L. Wang, N. Yang, F. Wei. Query2doc: Query Expansion with Large Language Models. EMNLP 2023.
- [13] L. Gao, X. Ma, J. Lin, J. Callan. Precise Zero-Shot Dense Retrieval without Relevance Labels (HyDE). ACL 2023.
- [14] G. V. Cormack, C. L. A. Clarke, S. Büttcher. Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods. SIGIR 2009.
- [15] R. Nogueira, K. Cho. Passage Re-ranking with BERT. arXiv:1901.04085, 2019.
- [16] W. Wang et al. MiniLM: Deep Self-Attention Distillation for Task-Agnostic Compression of Pre-Trained Transformers. NeurIPS 2020.
- [17] E. J. Hu et al. LoRA: Low-Rank Adaptation of Large Language Models. ICLR 2022.
- [18] T. Dettmers, A. Pagnoni, A. Holtzman, L. Zettlemoyer. QLoRA: Efficient Finetuning of Quantized LLMs. NeurIPS 2023.
- [19] S. Cronen-Townsend, Y. Zhou, W. B. Croft. Predicting Query Performance. SIGIR 2002.
- [20] A. Shtok, O. Kurland, D. Carmel, F. Raiber, G. Markovits. Predicting Query Performance by Query-Drift Estimation. ACM TOIS, 2012.
- [21] D. Carmel, E. Yom-Tov. Estimating the Query Difficulty for Information Retrieval. Morgan & Claypool, 2010.
- [22] S. Cronen-Townsend, Y. Zhou, W. B. Croft. A Framework for Selective Query Expansion. CIKM 2004.
- [23] N. Arabzadeh, X. Yan, C. L. A. Clarke. Predicting Efficiency/Effectiveness Trade-offs for Dense vs. Sparse Retrieval Strategy Selection. CIKM 2021.
