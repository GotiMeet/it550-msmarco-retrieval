# Query-Adaptive Retrieval on MS MARCO: Sparse, Dense, LLM Expansion, Fusion, Reranking and a Query-Level Router

IT550 Information Retrieval, course project. Team: Meet Goti, Poojan Satani.

## Abstract

We build retrieval pipelines over the full MS MARCO v1 passage collection (8,841,823 passages) from cached building
blocks: sparse retrieval (BM25, BM25+RM3, SPLADE++), dense retrieval (BGE-base), LLM query expansion (GPT-3.5
query2doc pseudo-documents, three prompts of our own with Qwen3-4B, and Qwen3-4B fine-tuned with LoRA and QLoRA to
imitate query2doc), reciprocal rank fusion and cross-encoder reranking. Every choice is made on a 300-query MS MARCO
dev set; TREC DL19 and DL20 are used once, for the final test. We then ask whether one fixed pipeline is best, or
whether a query-level router that picks a pipeline per query does better for its cost.
Over 384 pipelines, the best fixed pipeline chosen on dev, reciprocal rank fusion of BGE and BM25 with fine-tuned
expansion, reranked by a cross-encoder, reaches 0.750 nDCG@10 on DL19+DL20 (+0.26 over BM25); the much cheaper fusion of
BGE and BM25+RM3 with the same reranker is statistically tied with it (0.748 at about 344 ms per query). An LLM-expanded
fusion scores higher on DL (0.770, p = 0.09) but is not chosen on dev, and our router does not beat the fixed pipeline
(0.744, p = 0.21) although an oracle router shows large headroom (0.810). Fine-tuning the cross-encoder further on
MS MARCO improves dev but lowers DL nDCG@10 by about 0.02.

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
word is in the collection (inverse document frequency) and normalised by passage length. RM3 is pseudo-relevance
feedback: it assumes the top-ranked passages are relevant, adds their most typical words to the query and searches
again.

**Learned sparse and dense retrieval.** SPLADE [5] uses a BERT model to give every query and passage weights over
the whole vocabulary, including related words that do not appear in the text, and still searches an inverted index.
Dense retrievers encode the query and the passage as vectors and rank by their similarity; BGE [6] is
a strong general-purpose embedding model of this kind. Pyserini [7] provides prebuilt indexes and reproducible
baselines for all of these, which we use.

**LLM query expansion.** Query2doc [8] asks a large language model (GPT-3.5) to write a short passage that answers
the query (a *pseudo-document*) and appends it to the query; this gives large gains for BM25. HyDE follows the
same idea for dense retrieval, searching with the embedding of a generated passage. We compare the original GPT-3.5
pseudo-documents with prompts of our own on a small open model.

**Rank fusion and reranking.** Reciprocal rank fusion (RRF) [9] merges ranked lists by summing 1 / (k + rank), which
avoids comparing raw scores on different scales and is a strong, parameter-light method. Cross-encoders [10] read the
query and a passage together in one transformer and output a relevance score; they are far more accurate than
first-stage retrievers but too slow to apply to the whole collection, so they rerank the top candidates. We use a
small MiniLM cross-encoder trained on MS MARCO.

**Parameter-efficient fine-tuning.** LoRA [11] freezes a pretrained model and trains small low-rank matrices added to
some of its weight matrices, so only a fraction of a percent of the parameters change. QLoRA [12] stores the frozen
model in 4-bit precision (the NF4 data type) to save GPU memory, and trains LoRA adapters on top.

**Query performance prediction and routing.** Query performance prediction (QPP) estimates, before or after
retrieval, how well a system will do on a query: pre-retrieval predictors use query statistics such as word rarity,
post-retrieval ones use the score distribution of the result list, e.g. query clarity or the spread of the top scores
(NQC). Selective query expansion uses such predictions to decide per query whether
to expand. Closest to our router, Arabzadeh et al. [13] predict per query whether a sparse or a dense retriever is
the better choice, trading effectiveness against efficiency. Our router follows this line: it uses cheap pre- and
post-retrieval features (query words, word rarity, the shape of the BM25 scores) to choose among several full
pipelines, and we report its cost next to its quality.

### 2.1 Theory: the main formulas

**BM25.** For a query q and passage d, with f(t, d) the count of term t in d, |d| the passage length and avgdl the
average length:

<div class="eq">BM25(q, d) = &Sigma;<sub>t &isin; q</sub> IDF(t) &middot; f(t, d)(k<sub>1</sub> + 1) / ( f(t, d) + k<sub>1</sub>(1 &minus; b + b &middot; |d| / avgdl) )</div>

k<sub>1</sub> controls how quickly repeated terms stop adding score, b how strongly long passages are penalised.

**RM3 (pseudo-relevance feedback).** The top-k passages of a first search are treated as relevant; a feedback
language model P(t | R) is estimated from them and mixed with the original query model:
P'(t | q) = &lambda; &middot; P(t | q) + (1 &minus; &lambda;) &middot; P(t | R). The top expansion terms are added to the query.

**Dense retrieval.** A bi-encoder maps query and passage to vectors **q** = E(q), **d** = E(d); the score is
s(q, d) = **q** &middot; **d** (cosine similarity for normalised vectors). Passage vectors are computed once, so search
is a nearest-neighbour search.

**Learned sparse retrieval (SPLADE).** For each vocabulary term j, the weight is
w<sub>j</sub> = &Sigma;<sub>i &isin; text</sub> log(1 + ReLU(h<sub>ij</sub>)), where h<sub>ij</sub> is the masked-language-model
logit of term j at token position i. The result is a sparse vector that also contains related terms, searchable
with an inverted index.

**Query expansion with pseudo-documents.** For BM25 the expanded query is (q repeated n times) + pseudo-document,
so the original words keep their weight; for dense retrieval the pseudo-document is appended and the whole text
is encoded.

**Reciprocal rank fusion.** For runs R<sub>1</sub>, ..., R<sub>m</sub>:

<div class="eq">RRF(d) = &Sigma;<sub>i</sub> 1 / (k + rank<sub>i</sub>(d)),&nbsp;&nbsp; k = 60</div>

Only ranks are used, so runs with incomparable score scales can be merged, and passages that several runs agree
on rise to the top.

**Cross-encoder reranking.** The input is [CLS] query [SEP] passage [SEP]; a linear layer on the [CLS] output gives
the relevance score. Full attention between query and passage words makes it much more accurate than a bi-encoder,
but it must be run for every (query, passage) pair, so it is applied only to the top 100.

**LoRA and QLoRA.** A frozen weight matrix W is updated as W + &Delta;W with &Delta;W = B A, where
B &isin; &#8477;<sup>d&times;r</sup>, A &isin; &#8477;<sup>r&times;k</sup> and the rank r &laquo; min(d, k); only A and B are trained,
scaled by &alpha; / r. QLoRA stores W in 4-bit NormalFloat (NF4) and de-quantises it on the fly during the forward
pass, which cuts memory at the cost of speed.

**Evaluation measures.** With rel<sub>i</sub> the graded label of the passage at rank i:

<div class="eq">DCG@10 = &Sigma;<sub>i=1..10</sub> (2<sup>rel<sub>i</sub></sup> &minus; 1) / log<sub>2</sub>(i + 1),&nbsp;&nbsp;
nDCG@10 = DCG@10 / IDCG@10</div>

<div class="eq">MRR@10 = mean over queries of 1 / (rank of the first relevant passage, 0 if not in the top 10)</div>

Recall@k is the share of relevant passages found in the top k; MAP averages precision at the rank of every relevant
passage. On DL19/DL20, a passage counts as relevant for binary measures if its label is at least 2.

**Significance.** Two systems are compared with a paired t-test over the per-query differences
&delta;<sub>q</sub> = M<sub>A</sub>(q) &minus; M<sub>B</sub>(q): t = mean(&delta;) / (sd(&delta;) / &radic;n).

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
* **SPLADE++ EnsembleDistil** [5]: prebuilt impact index, query encoder `naver/splade-cocondenser-ensembledistil` on CPU.

### 4.2 Dense retrieval
**BGE-base-en-v1.5** [6] with Pyserini's prebuilt passage vectors (768 dimensions, normalised, so inner product =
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
| q2d | GPT-3.5 (text-davinci-003), released by the query2doc authors [8] | few-shot |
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
Reciprocal rank fusion [9]: score(p) = Σ over runs of 1 / (60 + rank of p in that run), with the constant 60 fixed
in advance (the standard value, not tuned). We fuse every pair of first-stage runs, plus triples of (one BM25-type
run, SPLADE++, one BGE-type run).

### 4.6 Reranking
Cross-encoder `cross-encoder/ms-marco-MiniLM-L-6-v2` (22M parameters) rescores the top 100 of a candidate run. Every
(query, passage) pair in the union of all candidates' top 100 (the *pool*) is scored once, so any pipeline can be
reranked later without running the model again. Optionally (notebook 04b) the cross-encoder is fine-tuned further on
10,000 MS MARCO train queries, with negatives sampled from BM25 ranks 21-100 and the learning rate (2e-6 or 7e-6)
chosen on dev (2e-6 won: dev MRR@10 0.3847 vs 0.3839 for the pretrained model; 7e-6 gave 0.3690). The fine-tuned
model (`>ceft`) scores the same pool, so it can be compared with the pretrained one (`>ce`) on every pipeline.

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
| BM25 + qeft / qeft4 (shorter pseudo-documents) | ~410 ms | Kaggle CPU (single-thread equivalent) |
| Pseudo-document qe1 / qe2 / qe3 | 1,550 / 830 / 1,190 ms | one T4 GPU, batch 16 (amortised) |
| Pseudo-document qeft (LoRA) / qeft4 (QLoRA) | 490 / 1,170 ms | one T4 GPU, batch 16 (amortised) |
| Cross-encoder, 100 passages | ~46 ms | two T4 GPUs |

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
  BM25 is unsure), in the spirit of post-retrieval QPP;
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
| BM25 + qeft (LoRA) | 0.2638 | 0.6086 | 0.5405 |
| BM25 + qeft4 (QLoRA) | 0.2573 | 0.6092 | 0.5353 |
| BGE | **0.3538** | 0.7016 | 0.6768 |
| BGE + q2d (GPT-3.5) | 0.3283 | 0.6996 | 0.6872 |
| BGE + qe1 (few-shot) | 0.3200 | 0.6832 | 0.6739 |
| BGE + qe2 (zero-shot) | 0.3214 | **0.7167** | 0.7004 |
| BGE + qe3 (BM25-grounded) | 0.3049 | 0.6982 | **0.7250** |
| BGE + qeft (LoRA) | 0.3292 | 0.6759 | 0.6476 |
| BGE + qeft4 (QLoRA) | 0.3097 | 0.6596 | 0.6581 |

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

**Retrieval quality of the fine-tuned expansions** (Table 2). Fine-tuning does not beat prompting. With BM25, qeft
reaches 0.2638 MRR@10 on dev (above GPT-3.5's 0.2558, below zero-shot qe2's 0.2735) but only 0.609 / 0.541 nDCG@10
on DL19 / DL20, the weakest of all expansions there (q2d: 0.675 / 0.637). With BGE, qeft and qeft4 lower the score on
dev (0.329 / 0.310 vs 0.354) and, unlike the prompted qe2 / qe3, also on DL (DL19 0.676 / 0.660 vs 0.702). The
fine-tuned model copies the short, MS MARCO-like answer style of its training pseudo-documents, which suits MS MARCO
dev queries but adds less useful vocabulary for the broader DL topics. LoRA and QLoRA give the same retrieval
quality (BM25: within 0.008 nDCG@10 on every set; BGE: mixed differences of up to 0.02), so QLoRA's 4-bit base costs
no quality here. The shorter fine-tuned pseudo-documents also make BM25 search cheaper (about 0.4 s per query on CPU
vs 0.7-0.8 s with our prompted ones).

### 6.4 Fusion (RQ3)

We fused all 120 pairs of the 16 first-stage runs and 56 triples (one BM25-type run, SPLADE++, one BGE-type run),
176 fusions in total.

Table 4. Fusion vs its parts.

| Run | dev MRR@10 | dev R@100 | DL19 nDCG@10 | DL20 nDCG@10 |
|---|---|---|---|---|
| BM25 | 0.2314 | 0.7292 | 0.4973 | 0.4876 |
| BGE | 0.3538 | 0.9283 | 0.7016 | 0.6768 |
| SPLADE++ | **0.4012** | 0.9333 | 0.7308 | 0.7197 |
| rrf(bge, bm25) | 0.3370 | 0.9092 | 0.6765 | 0.6251 |
| rrf(bge, splade) | 0.3919 | **0.9417** | 0.7539 | 0.7407 |
| rrf(bge+qe2, splade) | 0.3867 | 0.9367 | **0.7759** | **0.7650** |

* **Fusing two strong, different retrievers helps on DL:** rrf(bge, splade) beats both of its parts on DL19 and
  DL20 (0.7539 / 0.7407 vs SPLADE++ 0.7308 / 0.7197), and adding the zero-shot Qwen expansion to the BGE side gives
  the best DL numbers of the whole study (0.7759 / 0.7650).
* **On dev, no fusion beats SPLADE++ alone** at the top of the ranking (best fusion 0.3919 vs 0.4012 MRR@10).
* **Fusing with a weak run hurts:** rrf(bge, bm25) is worse than BGE alone on every set (DL20 0.6251 vs 0.6768).
* **Fusion mainly raises recall** (dev R@100 up to 0.947 vs 0.933 for SPLADE++), i.e. it gives a reranker more
  relevant passages to work with.

### 6.5 Reranking (RQ4)

The cross-encoder rescored a pool of 592,388 (query, passage) pairs, the union of the top 100 of all 192 lists
(16 first-stage runs + 176 fusions), about 420 passages per query. Reranking 100 passages costs about 46 ms per query
on two T4 GPUs.

Table 5. Candidate lists before → after cross-encoder reranking of their top 100.

| Candidates | dev R@100 | dev MRR@10 | DL19 nDCG@10 | DL20 nDCG@10 |
|---|---|---|---|---|
| BM25 | 0.7292 | 0.2314 → 0.3845 | 0.4973 → 0.7315 | 0.4876 → 0.6793 |
| BGE | 0.9283 | 0.3538 → 0.4147 | 0.7016 → 0.7463 | 0.6768 → 0.7449 |
| SPLADE++ | 0.9333 | 0.4012 → **0.4154** | 0.7308 → 0.7495 | 0.7197 → 0.7439 |
| rrf(bge, splade) | **0.9417** | 0.3919 → **0.4154** | **0.7539** → 0.7481 | 0.7407 → 0.7435 |
| BM25 + qe1 | 0.7933 | 0.2709 → 0.3997 | - | - |
| BM25 + q2d | 0.7708 | 0.2558 → 0.3902 | - | - |

* **Reranking helps every candidate list on dev, and weak lists most:** BM25 +0.153 MRR@10, BGE +0.061, SPLADE++
  +0.014. On DL it lifts every single retriever to about 0.68-0.75 nDCG@10 (BM25 +0.23 on DL19), but it does not
  improve the already strong fusion rrf(bge, splade) (-0.006 / +0.003).
* **After reranking, quality follows the candidates' recall:** the reranker can only reorder what the first stage
  found, so lists with R@100 ≈ 0.93-0.94 end at 0.415 MRR@10 and BM25 (R@100 0.73) at 0.385.
* **Expansion matters much less with a reranker:** BM25+qe1 is 0.040 MRR@10 above BM25 before reranking but only
  0.015 above after it.

Table 5b. Pretrained (`ce`) vs fine-tuned (`ceft`, notebook 04b) cross-encoder on the same candidate lists.

| Candidates | dev MRR@10 ce → ceft | DL19 nDCG@10 ce → ceft | DL20 nDCG@10 ce → ceft |
|---|---|---|---|
| BM25 | 0.3845 → 0.3866 | 0.7315 → 0.7259 | 0.6793 → 0.6710 |
| BGE | 0.4147 → **0.4206** | 0.7463 → 0.7265 | **0.7449** → 0.7269 |
| SPLADE++ | 0.4154 → 0.4192 | **0.7495** → 0.7299 | 0.7439 → 0.7260 |
| rrf(bge, splade) | 0.4154 → 0.4192 | 0.7481 → 0.7297 | 0.7435 → 0.7260 |

* **Further fine-tuning on MS MARCO helps on MS MARCO and hurts on TREC DL.** The fine-tuned reranker is better on dev
  for every list (+0.002 to +0.006 MRR@10) but worse on DL19 and DL20 for every list (-0.006 to -0.020 nDCG@10).
  The pretrained model was already trained on MS MARCO; more training on the same kind of data sharpens it for the
  dev measure (one judged passage at the top) but not for DL's deeper, graded judgments. We therefore keep the
  pretrained reranker in the main comparison (Section 6.6) and report the fine-tuned one as an ablation.

### 6.6 Best fixed pipeline vs router (RQ5)

Notebook 05 evaluated 384 pipelines with the pretrained reranker (192 candidate lists, each with and without
reranking).

Table 6. Dev leaderboard, top 5 of 384 by MRR@10 (cost = estimated ms per query, Section 4.7).

| Pipeline | dev MRR@10 | dev nDCG@10 | cost ms |
|---|---|---|---|
| rrf(bge, bm25+qeft4) > ce | **0.4177** | **0.4844** | 1,646 |
| rrf(bge, rm3) > ce | 0.4174 | 0.4835 | 344 |
| rrf(bge+qe2, rm3) > ce | 0.4173 | 0.4835 | 1,170 |
| rrf(bm25+qe2, splade, bge+qe2) > ce | 0.4171 | 0.4819 | 2,947 |
| rrf(bm25+qe3, splade, bge+qeft) > ce | 0.4171 | 0.4818 | 3,786 |

All of the top 25 are reranked pipelines and lie within 0.003 MRR@10 of each other: once the cross-encoder reorders a
good top 100, the candidate list barely matters on dev. The rule "highest dev MRR@10" picks
**rrf(bge, bm25+qeft4) > ce** as the best fixed pipeline, only 0.0003 ahead of the five times cheaper
rrf(bge, rm3) > ce, which is also the best pipeline without an LLM.

Table 7. Final test on DL19 + DL20 (97 queries). Each system is chosen on dev; p = paired t-test on nDCG@10 against
the best fixed pipeline; win/tie/loss = queries where the system is better / equal / worse than the best fixed one.

| System (chosen on dev) | DL19 nDCG@10 | DL20 nDCG@10 | both | p vs best fixed | win/tie/loss | cost ms |
|---|---|---|---|---|---|---|
| BM25 (baseline) | 0.4973 | 0.4876 | 0.4919 | 1.8e-16 | 14/0/83 | 222 |
| best without LLM or CE: SPLADE++ | 0.7308 | 0.7197 | 0.7246 | 0.002 | 32/9/56 | 1,304 |
| best with CE, no LLM: rrf(bge, rm3) > ce | 0.7506 | 0.7455 | 0.7478 | 0.20 | 3/89/5 | 344 |
| best with LLM, no CE: rrf(bge+qe2, splade) | **0.7759** | **0.7650** | **0.7698** | 0.093 | 49/8/40 | 2,147 |
| **best fixed (dev): rrf(bge, bm25+qeft4) > ce** | 0.7516 | 0.7480 | 0.7496 | - | - | 1,646 |
| router (ridge + dense features) | 0.7446 | 0.7436 | 0.7440 | 0.21 | 11/69/17 | 1,363 |
| oracle over the 5 router candidates (upper bound) | 0.8047 | 0.8134 | 0.8095 | 2.1e-8 | 60/37/0 | 1,266 |

Table 8. Router selection on dev (trained on rtrain; candidates = the five systems above without the oracle).

| Router | dev MRR@10 | dev nDCG@10 | mean cost ms | choices on the 300 dev queries |
|---|---|---|---|---|
| **ridge + dense features** | **0.4153** | **0.4794** | 1,319 | rm3 fusion 110, best fixed 104, SPLADE++ 76, LLM fusion 7, BM25 3 |
| ridge | 0.4110 | 0.4742 | 1,320 | best fixed 134, rm3 fusion 115, SPLADE++ 41, LLM fusion 7, BM25 3 |
| gradient-boosted trees | 0.3921 | 0.4568 | 1,451 | SPLADE++ 94, best fixed 92, rm3 fusion 80, LLM fusion 31, BM25 3 |
| gradient-boosted trees + dense | 0.3894 | 0.4571 | 1,494 | SPLADE++ 100, rm3 fusion 78, best fixed 74, LLM fusion 45, BM25 3 |

("rm3 fusion" = rrf(bge, rm3) > ce, "LLM fusion" = rrf(bge+qe2, splade).)

* **Best fixed pipeline:** BGE fused with BM25 + fine-tuned (QLoRA) expansion, then reranked: 0.750 nDCG@10 on
  DL19+DL20, +0.258 over BM25 (p < 1e-15) and +0.025 over the best single retriever SPLADE++ (p = 0.002).
* **The cheap alternative is as good:** rrf(bge, rm3) > ce scores 0.748 (p = 0.20 against the best fixed pipeline,
  identical nDCG@10 on 89 of 97 queries) at about 344 ms instead of 1,646 ms per query. For a real system it is the
  better choice: the LLM expansion adds 1.3 s per query for no measurable gain once the reranker runs.
* **The best system on DL is not the dev choice.** The LLM-expanded fusion rrf(bge+qe2, splade), without reranking,
  scores 0.770 (+0.020, p = 0.09, not significant at 0.05). Dev did not pick it (dev MRR@10 0.3867): the same
  dev-vs-DL disagreement about expansion as in Section 6.2.
* **The router does not beat the best fixed pipeline:** 0.744 vs 0.750 (p = 0.21). On dev it already scored slightly
  below the best fixed pipeline (0.4153 vs 0.4177 MRR@10), and on DL it ties with it on 69 of 97 queries, wins 11 and
  loses 17. Simple ridge regression beat gradient-boosted trees, and the "+dense" features helped a little.
* **The oracle shows large headroom:** picking the truly best of the 5 candidates per query would give 0.810 nDCG@10
  (+0.060; dev MRR@10 0.542 vs 0.418). The best pipeline really does differ from query to query, but our cheap
  features (query words, word rarity, BM25 and BGE score shape) cannot predict which one. This is a negative
  result for RQ5.

**With the fine-tuned reranker.** Adding `>ceft` to every candidate list gives 576 pipelines. Because `>ceft` is
better on dev (Table 5b), all top 25 dev pipelines then use it and the dev choice becomes rrf(bge+qe2, rm3) > ceft
(dev MRR@10 0.4226). On DL it scores 0.7542 / 0.7408 (both 0.747), slightly below the best fixed pipeline with the
pretrained reranker (0.750), and the router trained on those candidates drops to 0.727 (p = 0.02 against
that dev choice). The LLM fusion without reranking remains the best DL system (0.770) and the oracle stays at 0.811. Selecting
on MS MARCO dev therefore prefers the reranker that is worse on TREC DL: a second example of the dev-vs-DL gap.

### 6.7 Which queries gain (RQ6)

Table 9. Mean nDCG@10 difference per query type on MS MARCO rtrain + dev (1,300 queries; one judged passage per
query). Question types by first word; "other" = no question word.

| Query type | queries | BGE vs BM25 | BM25+qe2 vs BM25 | BGE+q2d vs BGE | rrf(bge, splade) vs BGE | best fixed vs BM25 |
|---|---|---|---|---|---|---|
| what | 492 | +0.166 | +0.033 | -0.052 | +0.044 | +0.224 |
| how | 182 | +0.199 | +0.060 | -0.041 | +0.033 | +0.249 |
| where | 57 | +0.222 | +0.035 | -0.068 | +0.052 | +0.266 |
| who | 56 | +0.241 | +0.032 | -0.036 | +0.053 | +0.318 |
| is | 45 | -0.023 | -0.053 | -0.039 | +0.028 | +0.046 |
| when | 37 | +0.186 | +0.063 | -0.046 | +0.030 | +0.221 |
| definition | 30 | +0.208 | +0.044 | -0.109 | -0.022 | +0.245 |
| which | 21 | +0.049 | -0.008 | -0.061 | +0.059 | +0.116 |
| define | 15 | **+0.342** | **+0.083** | -0.114 | +0.031 | **+0.355** |
| can | 14 | +0.193 | +0.038 | -0.062 | +0.040 | +0.258 |
| does | 14 | +0.077 | -0.049 | -0.130 | +0.037 | +0.158 |
| why | 13 | +0.127 | -0.007 | -0.004 | +0.018 | +0.151 |
| do | 9 | -0.074 | +0.059 | +0.058 | +0.102 | +0.144 |
| other | 315 | +0.169 | +0.028 | -0.035 | +0.046 | +0.234 |
| 1-3 words | 167 | +0.228 | +0.018 | -0.073 | +0.025 | +0.275 |
| 4-6 words | 678 | +0.166 | +0.033 | -0.046 | +0.046 | +0.232 |
| 7+ words | 455 | +0.153 | +0.037 | -0.040 | +0.040 | +0.205 |

* **Dense retrieval gains most on definitions and "who" / "where" questions** (BGE vs BM25 +0.21 to +0.34), where
  the answer passage often uses different words than the query. It gains nothing on yes/no questions starting with
  "is" or "do" (-0.02 / -0.07).
* **Yes/no questions are the hard case** for every method: there expansion of BM25 hurts ("is" -0.053, "does"
  -0.049; the LLM writes an answer that may take the wrong side), and the best fixed pipeline gains least ("is"
  +0.046, vs +0.22 or more for most other types).
* **GPT-3.5 expansion hurts BGE on 13 of 14 query types** on MS MARCO, most on "does" (-0.130), "define" (-0.114)
  and "definition" (-0.109); only the 9 "do" queries gain.
* **Fusing SPLADE++ into BGE helps almost every type** (all except "definition", -0.022).
* **Short queries gain most:** BGE and the best fixed pipeline improve over BM25 most for 1-3 word queries (+0.228 /
  +0.275) and least for 7+ words (+0.153 / +0.205); BM25 with expansion shows the opposite trend (+0.018 vs +0.037).
* Several groups are small (9-21 queries), so their numbers are noisy; the large groups (what, how, other, length
  bins) are reliable.

## 7. Discussion

* **RQ1, sparse vs dense.** Dense BGE beats BM25 by about 0.20 nDCG@10 on DL and 0.12 MRR@10 on dev, but the learned
  sparse SPLADE++ is the best single retriever on every set (0.731 / 0.720 on DL19 / DL20). Dense gains are largest
  for definitions and "who" / "where" questions and small or negative for yes/no questions.
* **RQ2, LLM expansion.** Expansion is the largest single gain for BM25 (+0.10 to +0.18 nDCG@10 on DL). GPT-3.5 is
  the best expander on DL, but our zero-shot Qwen3-4B prompt is best on dev and also the cheapest of our prompts.
  For BGE, expansion lowers dev MRR@10 but helps slightly on DL. Fine-tuning with LoRA makes Qwen write short,
  query2doc-style passages; QLoRA saves 35% GPU memory at 2.4 times slower generation. The fine-tuned expansions do
  not retrieve better than prompting: good on dev for BM25, the weakest expansion on DL, and harmful for BGE
  everywhere; LoRA and QLoRA retrieve equally well.
* **RQ3, fusion.** RRF of two strong and different retrievers (BGE + SPLADE++) beats both on DL and raises recall;
  fusing with a weak run (BM25) hurts. On dev no fusion beats SPLADE++ at the top of the ranking.
* **RQ4, reranking.** The cross-encoder improves every candidate list on dev, weak ones most, and after reranking the
  ranking quality follows the candidates' recall. With a reranker, expansion and the choice of candidate list matter
  much less: the top 25 dev pipelines are within 0.003 MRR@10. Fine-tuning the reranker further on MS MARCO raises
  dev MRR@10 slightly but lowers DL nDCG@10 by about 0.02 on every list, so the pretrained reranker is the better one.
* **RQ5, fixed pipeline vs router.** The best fixed pipeline chosen on dev, rrf(bge, bm25+qeft4) > ce, gives 0.750
  nDCG@10 on DL; the five times cheaper rrf(bge, rm3) > ce is tied with it (0.748, about 344 ms per query) and is
  our recommended fixed pipeline. Our router is not better (0.744), although an oracle router would reach 0.810. The
  headroom is real, but cheap pre-retrieval features cannot find it. The best DL system, LLM-expanded fusion without
  reranking (0.770), costs about 6 times more than the cheap pipeline and is not significantly better (p = 0.09).
* **RQ6, which queries gain.** Dense retrieval and the best pipeline help short and definitional queries most;
  yes/no questions gain least, and there expansion even hurts BM25. Expansion hurts BGE on MS MARCO for nearly every
  query type.
* **Dev and DL disagree about expansion and about reranker fine-tuning**, for BGE (Section 6.2), for the best overall
  system (Section 6.6) and for the fine-tuned cross-encoder (Table 5b). MS
  MARCO dev has about one judged passage per query and MRR@10 punishes any drift from it; DL judges many passages
  per query on a graded scale and rewards broader queries. Choices made on MS MARCO dev are therefore conservative
  about expansion.

## 8. Limitations

* **Optimistic dev winner.** With hundreds of pipelines compared on 300 dev queries, the dev winner's dev score is
  partly luck; the DL19/DL20 numbers are the honest estimate. The dev winner is within 0.003 MRR@10 of 24 other
  pipelines, so "best fixed" is really a near-tie; on DL it is tied with a five times cheaper pipeline.
* **Router negative result.** Our router does not beat the best fixed pipeline. It is trained on only 1,000 queries
  whose per-query scores rest on one judged passage each, so the regression targets are noisy, and its features
  are cheap query and score statistics. Richer features (e.g. post-retrieval QPP on several runs) might close part
  of the oracle gap; we did not test this.
* **Small test sets.** DL19 and DL20 have 43 and 54 queries, so small differences (a few hundredths of nDCG@10) are
  often not significant; we report paired t-test p-values in Section 6.6.
* **Dev vs DL disagree** on whether expansion helps dense retrieval (Section 6.2), so choices made on dev may not be
  the best choices on DL. The same holds for the fine-tuned reranker (Table 5b).
* **Cost estimates** mix CPU and GPU timings and use our own generation time as a stand-in for the GPT-3.5 API.
* **Small fine-tuning budget.** The LLM is fine-tuned on 2,000 pairs for one epoch, far less than query2doc's data.

## 9. Reproducibility

Notebooks are built from `src/` with `python build_notebooks.py`; `RUN_PLAN.md` lists the run order, hardware and
inputs. Every result is logged in `results/RESULTS.md`, with the raw tables in `results/raw/`. Large files (indexes,
vectors, run files, pseudo-documents, cross-encoder scores) live on Kaggle.

## References

- [1] P. Bajaj et al. MS MARCO: A Human Generated MAchine Reading COmprehension Dataset. arXiv:1611.09268, 2016.
- [2] N. Craswell, B. Mitra, E. Yilmaz, D. Campos, E. M. Voorhees. Overview of the TREC 2019 Deep Learning Track. TREC 2019.
- [3] N. Craswell, B. Mitra, E. Yilmaz, D. Campos. Overview of the TREC 2020 Deep Learning Track. TREC 2020.
- [4] S. Robertson, H. Zaragoza. The Probabilistic Relevance Framework: BM25 and Beyond. Foundations and Trends in IR, 2009.
- [5] T. Formal, C. Lassance, B. Piwowarski, S. Clinchant. From Distillation to Hard Negative Sampling: Making Sparse Neural IR Models More Effective. SIGIR 2022.
- [6] S. Xiao, Z. Liu, P. Zhang, N. Muennighoff. C-Pack: Packaged Resources to Advance General Chinese Embedding (BGE). arXiv:2309.07597, 2023.
- [7] J. Lin et al. Pyserini: A Python Toolkit for Reproducible Information Retrieval Research with Sparse and Dense Representations. SIGIR 2021.
- [8] L. Wang, N. Yang, F. Wei. Query2doc: Query Expansion with Large Language Models. EMNLP 2023.
- [9] G. V. Cormack, C. L. A. Clarke, S. Büttcher. Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods. SIGIR 2009.
- [10] R. Nogueira, K. Cho. Passage Re-ranking with BERT. arXiv:1901.04085, 2019.
- [11] E. J. Hu et al. LoRA: Low-Rank Adaptation of Large Language Models. ICLR 2022.
- [12] T. Dettmers, A. Pagnoni, A. Holtzman, L. Zettlemoyer. QLoRA: Efficient Finetuning of Quantized LLMs. NeurIPS 2023.
- [13] N. Arabzadeh, X. Yan, C. L. A. Clarke. Predicting Efficiency/Effectiveness Trade-offs for Dense vs. Sparse Retrieval Strategy Selection. CIKM 2021.
