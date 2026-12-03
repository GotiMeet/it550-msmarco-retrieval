# %% [markdown]
# # 04 · Rank fusion and cross-encoder scores
# **Rank fusion (RRF, Reciprocal Rank Fusion):** combine several ranked lists by giving each passage
# `sum of 1 / (60 + its rank)` over the lists. It uses only ranks, so BM25 scores and cosine similarities (different
# scales) can be mixed. We fuse every *pair* of first-stage runs and every *triple* (one BM25-type run + SPLADE + one
# BGE-type run). The constant 60 is the standard value from the RRF paper, fixed in advance (nothing to tune).
#
# **Reranking with a cross-encoder:** a *bi-encoder* (BGE) encodes query and passage separately; a *cross-encoder*
# reads them together (`[CLS] query [SEP] passage`) and outputs one relevance score. It is much more accurate but far
# too slow for 8.8M passages, so it only re-orders the top 100 of a candidate list. Model:
# `cross-encoder/ms-marco-MiniLM-L-6-v2` (22M parameters, trained on MS MARCO train).
#
# To make *every* combination cheap later, we score each (query, passage) pair **once**: the *pool* is the union of
# the top-100 of every first-stage run and every fused run. Notebook 05 can then rerank any of them by looking scores
# up. Scores are appended to `ce/scores_pretrained.tsv` as they are computed; if this notebook's earlier output is
# attached, finished pairs are skipped. Order: dev, DL19, DL20, then rtrain.
#
# **Run on Kaggle:** Accelerator = **GPU T4 x2** (not TPU; also works on CPU, but takes hours: the ETA is printed),
# Internet = **On**. *Add Input*: **irp-base**, the outputs of **01_sparse** and **02b_dense** (their final versions,
# with the qe runs). *Save Version → Save & Run All (Commit)*.

# %%
%pip install -q ir-measures

# %% irlib

# %%
import numpy as np, pandas as pd, torch
from transformers import AutoModelForSequenceClassification

CE = "cross-encoder/ms-marco-MiniLM-L-6-v2"
DEPTH = 100
BASE = find_input("irp-base", "manifest.json")
QUERIES, QRELS = load_splits(BASE)
with Timer("load first-stage runs"):
    FIRST = load_first_stage()
print(f"{len(FIRST)} first-stage runs: {list(FIRST)}")
missing = [(n, s) for n in FIRST for s in SPLIT_NAMES if s not in FIRST[n]]
assert not missing, f"runs missing for some splits: {missing}"
os.makedirs(f"{OUT}/ce", exist_ok=True); os.makedirs(f"{OUT}/results", exist_ok=True)

# %% [markdown]
# ## Part 1: Fused runs and the pool of (query, passage) pairs

# %%
COMBOS = fusion_combos(FIRST)
print(f"{len(COMBOS)} fusion combinations, e.g. {[fused_name(c) for c in COMBOS[:3]]}")
pool = {q: set() for s in SPLIT_NAMES for q in QUERIES[s]}
fusion_dev = []
with Timer("RRF for all combinations + pool"):
    for name, by_split in FIRST.items():
        for s, run in by_split.items():
            for q, hits in run.items():
                pool[q].update(p for p, _ in hits[:DEPTH])
    for combo in COMBOS:
        for s in SPLIT_NAMES:
            fused = rrf([FIRST[n][s] for n in combo], k=DEPTH)
            for q, hits in fused.items():
                pool[q].update(p for p, _ in hits)
            if s == "dev":
                fusion_dev.append({"pipeline": fused_name(combo), **{k: round(v, 4) for k, v in evaluate(fused, QRELS["dev"]).items()}})
sizes = {s: sum(len(pool[q]) for q in QUERIES[s]) for s in SPLIT_NAMES}
print(f"pool: {sum(sizes.values()):,} pairs ({ {s: f'{v:,}' for s, v in sizes.items()} }), "
      f"{np.mean([len(v) for v in pool.values()]):.0f} passages per query on average")
with open(f"{OUT}/ce/pool.tsv", "w") as f:
    for q in pool:
        f.writelines(f"{q}\t{p}\n" for p in sorted(pool[q]))
fd = pd.DataFrame(fusion_dev).sort_values("MRR@10", ascending=False)
fd.to_csv(f"{OUT}/results/04_fusion_dev.csv", index=False)
print("Top fused runs on dev (top-100 only, so R@1000 = R@100):")
print(fd.head(10).to_string(index=False))

# %% [markdown]
# ## Part 2: Cross-encoder scores for the whole pool

# %%
SCORES = f"{OUT}/ce/scores_pretrained.tsv"
prev = sorted(glob.glob(f"{INPUT_ROOT}/**/ce/scores_pretrained.tsv", recursive=True))
done = read_scores(*prev) if prev else {}
if prev:
    with open(SCORES, "w") as f:
        for q, d in done.items():
            f.writelines(f"{q}\t{p}\t{v:.5f}\n" for p, v in d.items())
print(f"{sum(map(len, done.values())):,} pairs already scored (from earlier output)")
with Timer("read passage texts of the pool"):
    TEXTS = load_passages(BASE, {p for ps in pool.values() for p in ps})
split_of = {q: s for s in SPLIT_NAMES for q in QUERIES[s]}

def load_ce(dev):
    m = AutoModelForSequenceClassification.from_pretrained(CE).to(dev).eval()
    return m.half() if dev != "cpu" else m

SEC_PER_PAIR = {}
for s in ("dev", "dl19", "dl20", "rtrain"):
    items = [(q, p, QUERIES[s][q], TEXTS[p]) for q in QUERIES[s] for p in sorted(pool[q]) if p not in done.get(q, {})]
    print(f"\n{s}: {len(items):,} pairs to score")
    if items:
        with Timer(f"cross-encoder {s}"):
            SEC_PER_PAIR[s] = score_pairs(load_ce, CE, items, SCORES)

# %% [markdown]
# ## Part 3: First look on dev (notebook 05 does the full comparison)
# Each first-stage run before and after reranking its top 100. A reranker cannot find passages the first stage
# missed, so R@100 of the candidates is the ceiling for what it can fix.

# %%
CE_SCORES = read_scores(SCORES)
rows = []
for name in FIRST:
    run = FIRST[name]["dev"]
    m0, m1 = evaluate(run, QRELS["dev"]), evaluate(rerank(run, CE_SCORES), QRELS["dev"])
    rows.append({"candidates": name, "R@100": round(m0["R@100"], 4), "MRR@10 before": round(m0["MRR@10"], 4),
                 "MRR@10 after CE": round(m1["MRR@10"], 4), "nDCG@10 before": round(m0["nDCG@10"], 4),
                 "nDCG@10 after CE": round(m1["nDCG@10"], 4)})
dev_rr = pd.DataFrame(rows).sort_values("MRR@10 after CE", ascending=False)
dev_rr.to_csv(f"{OUT}/results/04_rerank_dev.csv", index=False)
print(dev_rr.to_string(index=False))
gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
sec = np.mean(list(SEC_PER_PAIR.values())) if SEC_PER_PAIR else None
json.dump({"cross_encoder": CE, "depth": DEPTH, "rrf_c": 60, "combos": [fused_name(c) for c in COMBOS],
           "pool_pairs": sizes, "hardware": f"{torch.cuda.device_count()} x {gpu}" if gpu != "CPU" else "CPU",
           "sec_per_pair": sec, "ms_per_query_rerank100": round(sec * 1000 * DEPTH, 1) if sec else None,
           "timings_s": Timer.log}, open(f"{OUT}/results/04_settings.json", "w"), indent=1)
list_outputs()
