# %% [markdown]
# # 02b · Dense retrieval runs: BGE and BGE + query expansion
# Uses the fp16 BGE passage vectors from notebook 02a. For each query we make a 768-number vector with the same
# encoder (`BAAI/bge-base-en-v1.5`, with the query instruction prefix), then take the 1,000 passages with the highest
# inner product (exact search over all 8.8M passages, shard by shard; on the GPU if there is one).
#
# | Pipeline | Query text given to the encoder |
# |---|---|
# | `bge` | the query |
# | `bge+<qe>` | the query followed by the pseudo-document of expansion `<qe>` (as in the query2doc paper for dense retrievers; no repetition) |
#
# Expansions: every `.jsonl` file under `/kaggle/input` (now `q2d` from irp-base; later also our own from notebook 03).
# Expansion can help dense retrieval less than BM25, or even hurt, because the generated text shifts the meaning of
# the query vector. That is one of the questions we test.
#
# **Run on Kaggle:** Accelerator = **GPU T4 x2** (about 10 min; costs a little GPU quota) or **None (CPU)** (same
# results, 20-40 min once our own expansions exist). Internet = **On** (to download the BGE query encoder).
# *Add Input*: dataset **irp-base** and the output of notebook **02a_dense_vectors** (*Add Input → Your Work →
# Notebooks*); after notebook 03 has run, also its output.
# *Save Version → Save & Run All (Commit)*.

# %%
%pip install -q ir-measures sentence-transformers

# %% irlib

# %%
import numpy as np, pandas as pd
from sentence_transformers import SentenceTransformer

BASE = find_input("irp-base", "manifest.json")
VEC = find_input("02a-dense-vectors", "bge_fp16.npy")
QUERIES, QRELS = load_splits(BASE)
EXP = load_expansions(INPUT_ROOT)
emb = np.load(f"{VEC}/bge_fp16.npy", mmap_mode="r")
docids = open(f"{VEC}/docids.txt").read().split()
meta = json.load(open(f"{VEC}/bge_meta.json"))
BGE_PREFIX = meta["query_prefix"]
RUNS = f"{OUT}/runs"
os.makedirs(RUNS, exist_ok=True); os.makedirs(f"{OUT}/results", exist_ok=True)
print(f"vectors: {emb.shape} {emb.dtype} from {VEC}")
print("expansion sets found:", {p: len(v) for p, v in EXP.items()})

# %% [markdown]
# ## Part 1: Encode all query variants
# One list holds every (pipeline, split, qid, text) we need, so the 13.6 GB of passage vectors is read only once
# for all of them in Part 2.

# %%
items = []                                   # (pipeline, split, qid, text for the encoder)
for split in SPLIT_NAMES:
    for q, t in QUERIES[split].items():
        items.append(("bge", split, q, t))
        for pid, pseudo in EXP.items():
            items.append((f"bge+{pid}", split, q, f"{t} {pseudo.get(q, '')}".strip()))
for pid, pseudo in EXP.items():
    print(f"  {pid}: queries without a pseudo-doc: {sum(q not in pseudo for s in SPLIT_NAMES for q in QUERIES[s])}")
print(f"{len(items):,} query texts to encode")

import torch
encoder = SentenceTransformer("BAAI/bge-base-en-v1.5", device="cuda" if torch.cuda.is_available() else "cpu")
encoder.max_seq_length = 512
t0 = time.time()
Q = encoder.encode([BGE_PREFIX + it[3] for it in items], batch_size=32, normalize_embeddings=True,
                   convert_to_numpy=True, show_progress_bar=False).astype(np.float32)
Timer.log["encode queries"] = round(time.time() - t0, 1)
print(f"encoded in {Timer.log['encode queries']:.0f}s")

# %% [markdown]
# ## Part 2: Exact search over all 8,841,823 passages

# %%
with Timer("exact dense search, all query variants"):
    S, I = dense_search(Q, emb, k=1000)

RESULTS, COSTS = [], []
pipelines = sorted({it[0] for it in items}, key=lambda p: (p != "bge", p))
search_ms = Timer.log["exact dense search, all query variants"] / len(items) * 1000
for name in pipelines:
    for split in SPLIT_NAMES:
        rows = [n for n, it in enumerate(items) if it[0] == name and it[1] == split]
        run = {items[n][2]: [(docids[i], float(s)) for s, i in zip(S[n], I[n])] for n in rows}
        write_run(run, f"{RUNS}/{split}__{name}.trec", name)
        m = evaluate(run, QRELS[split])
        RESULTS.append({"split": split, "pipeline": name, **{k: round(v, 4) for k, v in m.items()}})
        print(f"  {split:6s} {name:12s} " + "  ".join(f"{k} {v:.4f}" for k, v in m.items()))
    COSTS.append({"pipeline": name, "ms per query: encode + search":
                  round(Timer.log["encode queries"] / len(items) * 1000 + search_ms, 1)})

# %% [markdown]
# ## Part 3: Summary
# Only **dev** decides anything. Expected for plain `bge`: about 0.70 nDCG@10 on DL19 and 0.68 on DL20 (same as the
# check in 02a).

# %%
res = pd.DataFrame(RESULTS)
res.to_csv(f"{OUT}/results/02b_dense_results.csv", index=False)
pd.DataFrame(COSTS).to_csv(f"{OUT}/results/02b_dense_costs.csv", index=False)
json.dump({"encoder": meta["model"], "query_prefix": BGE_PREFIX, "depth": 1000, "timings_s": Timer.log},
          open(f"{OUT}/results/02b_settings.json", "w"), indent=1)
for split in SPLIT_NAMES:
    print(f"\n{split} ({len(QUERIES[split])} queries)")
    print(res[res.split == split].drop(columns="split").to_string(index=False))
print("\n" + pd.DataFrame(COSTS).to_string(index=False))
print("\nFiles written:")
list_outputs()
