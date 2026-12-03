# %% [markdown]
# # 01 · Sparse retrieval: BM25, BM25+RM3, SPLADE++, BM25 + query expansion
# *Sparse* retrievers represent a query and a passage as weights over vocabulary words and score passages by the words
# they share. This notebook makes the first-stage runs (top-1000 passages per query) for all four query splits.
#
# | Pipeline | What it is |
# |---|---|
# | `bm25` | **BM25**: classic word-matching score. Rewards query words that are rare in the collection and frequent in the passage, normalised by passage length (k1 = 0.82, b = 0.68). |
# | `rm3` | **BM25 + RM3** *pseudo-relevance feedback*: run BM25, assume the top passages are relevant, add their most typical words to the query, search again. Its 3 settings are tuned on **dev**. |
# | `splade` | **SPLADE++** (learned sparse): a BERT model gives each query/passage weights over the vocabulary, including related words that do not appear in the text. Prebuilt index, query encoder runs on CPU. |
# | `bm25+<qe>` | **BM25 + query expansion**: the query repeated *n* times plus an LLM-written pseudo-document. *n* is tuned on **dev** per expansion method. Now: `q2d` (GPT-3.5, from irp-base). After notebook 03 the same code runs our own prompts. |
#
# **Measures** (computed with `ir_measures`): **nDCG@10** = quality of the top 10, rewarding relevant passages near
# the top (uses graded labels on DL19/DL20; main measure); **MRR@10** = 1 / rank of the first relevant passage
# (0 if none in top 10); **R@k** = share of the relevant passages found in the top k (what a reranker can at most
# work with); **MAP** = average precision over the whole ranking. All tuning is on **dev** only.
#
# **Run on Kaggle:** Accelerator = **None (CPU)**, Internet = **On**. *Add Input*: the dataset **irp-base**
# (and, once it exists, the output of notebook 03; every `.jsonl` expansion file under /kaggle/input is used). About 30-45 min, mostly downloads and RM3.
# **Re-runs** (e.g. after a new expansion set): also attach this notebook's own earlier output; runs that exist there
# are copied instead of recomputed and only the new pipelines run (minutes instead of ~50 min).
# *Save Version → Save & Run All (Commit)*. Later notebooks attach this notebook's output directly
# (*Add Input → Your Work → Notebooks → 01_sparse*), so no new dataset is needed.

# %%
%pip install -q pyserini faiss-cpu ir-measures

# %% irlib

# %%
import pandas as pd
setup_java()
from pyserini.search.lucene import LuceneSearcher, LuceneImpactSearcher

BASE = find_input("irp-base", "manifest.json")
QUERIES, QRELS = load_splits(BASE)
EXP = load_expansions(INPUT_ROOT)          # q2d from irp-base + our own expansions once 03's output is attached
THREADS = os.cpu_count()
K1, B, DEPTH = 0.82, 0.68, 1000
RUNS = f"{OUT}/runs"
os.makedirs(RUNS, exist_ok=True); os.makedirs(f"{OUT}/results", exist_ok=True)
print(f"irp-base: {BASE}")
print({s: len(q) for s, q in QUERIES.items()})
print("expansion sets found:", {p: len(v) for p, v in EXP.items()})

RESULTS, COSTS = [], []          # one row per (split, pipeline): metrics; seconds per query

# Re-runs: attach this notebook's own earlier output as an input and every run that already exists there is copied
# instead of recomputed (runs are deterministic), together with its measured cost and the settings chosen on dev.
# Only new pipelines (e.g. a new expansion set) are computed.
_prev = sorted(glob.glob(f"{INPUT_ROOT}/**/results/01_settings.json", recursive=True))
PREV = os.path.dirname(os.path.dirname(_prev[0])) if _prev else None
PREV_SET = json.load(open(_prev[0])) if _prev else {}
PREV_COST = {}
if PREV and os.path.exists(f"{PREV}/results/01_sparse_costs.csv"):
    PREV_COST = {(r["split"], r["pipeline"]): r for r in pd.read_csv(f"{PREV}/results/01_sparse_costs.csv").to_dict("records")}
print(f"earlier 01 output: {PREV or 'none attached, everything is computed'}")

def have_prev(name):
    return PREV is not None and all(os.path.exists(f"{PREV}/runs/{s}__{name}.trec") for s in SPLIT_NAMES)

def copy_prev_csv(name):
    if PREV and os.path.exists(f"{PREV}/results/{name}"):
        shutil.copy(f"{PREV}/results/{name}", f"{OUT}/results/{name}")


def run_and_save(name, split, search_fn, texts):
    """search_fn(texts: list, qids: list) -> run. Saves runs/<split>__<name>.trec, scores it, logs time per query."""
    path = f"{RUNS}/{split}__{name}.trec"
    qids = list(QUERIES[split])
    t0 = time.time()
    if not os.path.exists(path) and PREV and os.path.exists(f"{PREV}/runs/{split}__{name}.trec"):
        shutil.copy(f"{PREV}/runs/{split}__{name}.trec", path)          # reuse the earlier, identical run
        if (split, name) in PREV_COST:
            COSTS.append(PREV_COST[(split, name)])
    if os.path.exists(path):
        run = read_run(path)
    else:
        run = search_fn([texts[q] for q in qids], qids)
        write_run(run, path, name)
        COSTS.append({"split": split, "pipeline": name, "queries": len(qids),
                      "ms per query": round((time.time() - t0) / len(qids) * 1000 * THREADS, 1)})
    m = evaluate(run, QRELS[split])
    RESULTS.append({"split": split, "pipeline": name, **{k: round(v, 4) for k, v in m.items()}})
    print(f"  {split:6s} {name:14s} " + "  ".join(f"{k} {v:.4f}" for k, v in m.items()) + f"   ({time.time() - t0:.0f}s)")
    return run

# %% [markdown]
# ## Part 1: BM25
# The prebuilt Lucene index `msmarco-v1-passage` (2.2 GB) is downloaded once per session into Pyserini's cache.
# Sanity check: published BM25 numbers are about nDCG@10 0.50 on DL19, 0.49 on DL20 and MRR@10 0.18-0.19 on dev.

# %%
with Timer("load BM25 index"):
    bm25 = with_retries(lambda: LuceneSearcher.from_prebuilt_index("msmarco-v1-passage"))
bm25.set_bm25(K1, B)
print(f"{bm25.num_docs:,} passages in the index")

def bm25_search(texts, qids, k=DEPTH):
    return hits_to_run(bm25.batch_search(texts, qids, k=k, threads=THREADS))

for split in SPLIT_NAMES:
    run_and_save("bm25", split, bm25_search, QUERIES[split])

# %% [markdown]
# ## Part 2: BM25 + RM3, tuned on dev
# RM3 settings: `fb_docs` = how many top passages are assumed relevant, `fb_terms` = how many new words are added,
# `w` = weight kept on the original query (the rest goes to the new words). We try 8 combinations on dev and keep the
# best by MRR@10 (the dev measure). RM3 usually raises recall but can lower precision at the top: that is a finding,
# not a bug.

# %%
RM3_GRID = [(d, t, w) for d in (5, 10) for t in (10, 20) for w in (0.5, 0.7)]
if have_prev("rm3") and "rm3" in PREV_SET:
    RM3_BEST = (PREV_SET["rm3"]["fb_docs"], PREV_SET["rm3"]["fb_terms"], PREV_SET["rm3"]["w"])
    copy_prev_csv("01_rm3_grid_dev.csv")
    print(f"RM3: reusing the earlier runs and dev choice {RM3_BEST}")
else:
    rows = []
    with Timer("RM3 grid on dev"):
        for d, t, w in RM3_GRID:
            bm25.set_rm3(fb_terms=t, fb_docs=d, original_query_weight=w)
            m = evaluate(bm25_search(list(QUERIES["dev"].values()), list(QUERIES["dev"])), QRELS["dev"])
            rows.append({"fb_docs": d, "fb_terms": t, "w": w, **{k: round(v, 4) for k, v in m.items()}})
            print(rows[-1])
    rm3_grid = pd.DataFrame(rows)
    rm3_grid.to_csv(f"{OUT}/results/01_rm3_grid_dev.csv", index=False)
    best = rm3_grid.loc[rm3_grid["MRR@10"].idxmax()]
    RM3_BEST = (int(best.fb_docs), int(best.fb_terms), float(best.w))
    print(f"best RM3 on dev: fb_docs={RM3_BEST[0]}, fb_terms={RM3_BEST[1]}, w={RM3_BEST[2]}")

bm25.set_rm3(fb_terms=RM3_BEST[1], fb_docs=RM3_BEST[0], original_query_weight=RM3_BEST[2])
for split in SPLIT_NAMES:
    run_and_save("rm3", split, bm25_search, QUERIES[split])
bm25.unset_rm3()

# %% [markdown]
# ## Part 3: SPLADE++ (EnsembleDistil)
# Prebuilt impact index `msmarco-v1-passage.splade-pp-ed` (2.1 GB). Queries are encoded on CPU by
# `naver/splade-cocondenser-ensembledistil`. Published numbers: about 0.73 nDCG@10 on DL19, 0.72 on DL20, 0.38 MRR@10 on dev.

# %%
splade = None                                   # only loaded if the SPLADE runs cannot be reused
if not have_prev("splade"):
    with Timer("load SPLADE++ index + query encoder"):
        splade = with_retries(lambda: LuceneImpactSearcher.from_prebuilt_index(
            "msmarco-v1-passage.splade-pp-ed", "naver/splade-cocondenser-ensembledistil"))

def splade_search(texts, qids, k=DEPTH):
    return hits_to_run(splade.batch_search(texts, qids, k=k, threads=THREADS))

for split in SPLIT_NAMES:
    run_and_save("splade", split, splade_search, QUERIES[split])

# %% [markdown]
# ## Part 4: BM25 + query expansion
# Expanded query = original query repeated *n* times + the pseudo-document. Repeating the query keeps its own words
# important, because a ~100-word pseudo-document would otherwise outweigh a 6-word query (the query2doc paper used
# n = 5). For every expansion set we pick n on dev, then run all splits with that n. If a query has no pseudo-document
# the original query is used and the number of such queries is printed.

# %%
N_GRID = (1, 3, 5, 10)

def expand(queries, pseudo, n):
    return {q: " ".join([t] * n + [pseudo.get(q, "")]) for q, t in queries.items()}

QE_CHOICE = {}
for pid, pseudo in EXP.items():
    missing = {s: sum(q not in pseudo for q in QUERIES[s]) for s in SPLIT_NAMES}
    print(f"\n=== expansion '{pid}' | queries without a pseudo-doc: {missing}")
    if have_prev(f"bm25+{pid}") and pid in PREV_SET.get("qe_n", {}):
        QE_CHOICE[pid] = PREV_SET["qe_n"][pid]
        copy_prev_csv(f"01_qe_{pid}_n_grid_dev.csv")
        print(f"  reusing the earlier runs, n = {QE_CHOICE[pid]} (chosen on dev before)")
    else:
        rows = []
        for n in N_GRID:
            m = evaluate(bm25_search(list(expand(QUERIES["dev"], pseudo, n).values()), list(QUERIES["dev"])), QRELS["dev"])
            rows.append({"expansion": pid, "n": n, **{k: round(v, 4) for k, v in m.items()}})
            print("  dev", rows[-1])
        grid = pd.DataFrame(rows)
        grid.to_csv(f"{OUT}/results/01_qe_{pid}_n_grid_dev.csv", index=False)
        QE_CHOICE[pid] = int(grid.loc[grid["MRR@10"].idxmax(), "n"])
        print(f"  best n on dev: {QE_CHOICE[pid]}")
    for split in SPLIT_NAMES:
        run_and_save(f"bm25+{pid}", split, bm25_search, expand(QUERIES[split], pseudo, QE_CHOICE[pid]))

# %% [markdown]
# ## Part 5: Summary
# One table per split. Remember: **only dev** may be used to choose between pipelines. DL19/DL20 are shown so we can
# compare our baselines with published numbers (sanity check), not to pick winners.

# %%
res = pd.DataFrame(RESULTS).drop_duplicates(["split", "pipeline"], keep="last")
res.to_csv(f"{OUT}/results/01_sparse_results.csv", index=False)
pd.DataFrame(COSTS).to_csv(f"{OUT}/results/01_sparse_costs.csv", index=False)
json.dump({"bm25": {"k1": K1, "b": B}, "rm3": dict(zip(("fb_docs", "fb_terms", "w"), RM3_BEST)),
           "qe_n": QE_CHOICE, "depth": DEPTH, "threads": THREADS, "timings_s": Timer.log},
          open(f"{OUT}/results/01_settings.json", "w"), indent=1)
for split in SPLIT_NAMES:
    print(f"\n{split} ({len(QUERIES[split])} queries)")
    print(res[res.split == split].drop(columns="split").to_string(index=False))
print("\nCost (CPU ms per query, single-thread equivalent):")
print(pd.DataFrame(COSTS).to_string(index=False))
print("\nFiles written:")
list_outputs()
