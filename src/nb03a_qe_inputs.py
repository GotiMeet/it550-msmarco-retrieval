# %% [markdown]
# # 03a · Pack the inputs of the LLM notebook into one small file
# Notebooks 03 and 03b (Qwen on a GPU) need only: the queries of the four splits, the 4 few-shot examples and, for
# the grounded prompt qe3, the text of the top-3 BM25 passages of each query. This CPU notebook writes all of that to
# one file, `qe_inputs.json` (about 3 MB). So the GPU notebooks do not need the 3 GB collection, and the file can be
# uploaded anywhere else that has a free GPU (e.g. Google Colab) if Kaggle's GPU queue is too long.
#
# **Run on Kaggle:** Accelerator = **None (CPU)**, Internet = **Off** is fine. *Add Input*: dataset **irp-base**
# and the output of notebook **01_sparse**. About 2 min. *Save Version → Save & Run All (Commit)*.

# %% irlib

# %%
BASE = find_input("irp-base", "manifest.json")
SPARSE = find_input("01-sparse", "runs/dev__bm25.trec")
QUERIES, _ = load_splits(BASE)
top3 = {}
for split in SPLIT_NAMES:
    for q, hits in read_run(f"{SPARSE}/runs/{split}__bm25.trec").items():
        top3[q] = [p for p, _ in hits[:3]]
with Timer("read passage texts"):
    texts = load_passages(BASE, {p for ps in top3.values() for p in ps})
pack = {"queries": QUERIES,
        "fewshot": json.load(open(f"{BASE}/fewshot.json", encoding="utf-8")),
        "bm25_top3": {q: [{"pid": p, "text": texts[p]} for p in ps] for q, ps in top3.items()}}
missing = [q for s in SPLIT_NAMES for q in QUERIES[s] if q not in top3]
assert not missing, f"{len(missing)} queries have no BM25 run"
json.dump(pack, open(f"{OUT}/qe_inputs.json", "w", encoding="utf-8"), ensure_ascii=False)
print({s: len(q) for s, q in QUERIES.items()}, "| few-shot:", len(pack["fewshot"]), "| passages:", len(texts))
list_outputs()
