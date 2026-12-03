# %% [markdown]
# # 00 · Setup and data (IT550 project: query-adaptive retrieval on MS MARCO)
# This notebook downloads every *input* the later notebooks need and freezes the query splits, so every
# later experiment uses exactly the same queries and judgments.
#
# | Part | What it writes (under `/kaggle/working`) |
# |---|---|
# | 0 | `env.json`: the hardware and disk this Kaggle session actually got |
# | 1 | `msmarco/`: the 8.8M-passage collection and the MS MARCO train queries + judgments (for fine-tuning later) |
# | 2 | `queries/dev.tsv`, `queries/rtrain.tsv`, `qrels/dev.txt`, `qrels/rtrain.txt`, `devsmall_shuffled_qids.txt` |
# | 3 | `queries/dl19.tsv`, `queries/dl20.tsv`, `qrels/dl19.txt`, `qrels/dl20.txt` (final test sets) |
# | 4 | `fewshot.json`: 4 train examples (query + relevant passage) for the few-shot expansion prompt |
# | 5 | `q2d.jsonl`: ready-made GPT-3.5 query2doc pseudo-documents for all our queries |
# | 6 | `manifest.json`: counts, seed and sources of everything above |
#
# **Words used here.** A *query* (TREC calls it a *topic*) is one search request with an ID (qid). *Qrels* (query
# relevance judgments) say which passages a human judged relevant for a query: one line `qid 0 pid grade`.
# MS MARCO dev judgments are binary (1 = relevant, usually just one passage per query). TREC DL19/DL20 judgments are
# graded 0-3 (0 = irrelevant ... 3 = perfectly relevant), with many judged passages per query.
#
# **Run on Kaggle:** Accelerator = **None (CPU)**, Internet = **On**, no inputs. Takes about 10-15 min.
# Use *Save Version → Save & Run All (Commit)*. When it finishes: open the version → *Output* → *New Dataset*,
# name it **irp-base** (private).

# %%
%pip install -q pyserini faiss-cpu

# %% irlib

# %%
print("Session environment:")
ENV = env_report()
json.dump(ENV, open(f"{OUT}/env.json", "w"), indent=1)
setup_java()                       # pyserini needs Java 21; used below only for the DL19/DL20 topics and qrels

# %% [markdown]
# ## Part 1: MS MARCO passage collection, queries and judgments
# The official archive `collectionandqueries.tar.gz` (about 1 GB) has the collection (`collection.tsv`: pid → text)
# and the queries and qrels of the train and dev sets. We keep the collection so later notebooks can look up passage
# text (for reranking and for prompts) without internet.

# %%
import random, tarfile, urllib.request
import pandas as pd

DATA_URL = "https://msmarco.z22.web.core.windows.net/msmarcoranking/collectionandqueries.tar.gz"
RAW = f"{WORK}/msmarco"
if not os.path.exists(f"{RAW}/collection.tsv"):
    os.makedirs(RAW, exist_ok=True)
    with Timer("download + extract collectionandqueries.tar.gz"):
        tgz = f"{WORK}/collectionandqueries.tar.gz"
        urllib.request.urlretrieve(DATA_URL, tgz)
        with tarfile.open(tgz) as tf:
            tf.extractall(RAW, filter="data")
        os.remove(tgz)
for f in sorted(os.listdir(RAW)):
    print(f"  {f:28s} {os.path.getsize(f'{RAW}/{f}') / 1e6:9.1f} MB")

queries_devsmall = read_queries(f"{RAW}/queries.dev.small.tsv")
qrels_devsmall = read_qrels(f"{RAW}/qrels.dev.small.tsv")
queries_train = read_queries(f"{RAW}/queries.train.tsv")
qrels_train = read_qrels(f"{RAW}/qrels.train.tsv")
print(f"dev.small: {len(queries_devsmall):,} queries, {len(qrels_devsmall):,} with judgments, "
      f"{sum(map(len, qrels_devsmall.values())):,} judged-relevant passages")
print(f"train:     {len(queries_train):,} queries, {len(qrels_train):,} with judgments")

# %% [markdown]
# ## Part 2: Frozen splits from MS MARCO dev.small
# We shuffle the 6,980 judged dev.small queries once (seed 42) and save that order.
# * **dev** = first 300: every tuning decision (prompt choice, RRF constant, which pipeline is best) is made here.
# * **rtrain** = next 1,000: training data for the router.
#
# Why dev.small and not train queries for the router: BGE, SPLADE and the cross-encoder were trained on MS MARCO
# train queries, so they look unrealistically good on those queries. A router trained there would learn "always
# pick the neural model" and do worse on the real test sets. If we want more router data later, we take the next
# queries in the saved order (nothing else changes).

# %%
pool = sorted((q for q in qrels_devsmall if q in queries_devsmall), key=int)
random.Random(SEED).shuffle(pool)
with open(f"{OUT}/devsmall_shuffled_qids.txt", "w") as f:
    f.write("\n".join(pool) + "\n")

SPLITS = {"dev": pool[:300], "rtrain": pool[300:1300]}
for name, qids in SPLITS.items():
    write_queries({q: queries_devsmall[q] for q in qids}, f"{OUT}/queries/{name}.tsv")
    write_qrels({q: qrels_devsmall[q] for q in qids}, f"{OUT}/qrels/{name}.txt")
    n_rel = [len(qrels_devsmall[q]) for q in qids]
    print(f"{name:7s}: {len(qids):5,} queries | relevant passages per query: mean {sum(n_rel) / len(n_rel):.2f}, max {max(n_rel)}")
assert not set(SPLITS["dev"]) & set(SPLITS["rtrain"])

# %% [markdown]
# ## Part 3: Final test sets, TREC DL19 and DL20 (passage task)
# Pyserini ships the topics and qrels. DL19 has 43 judged queries and DL20 has 54 (the other topics in the files were
# never judged, so we drop them). These sets are only used once, for the final numbers. Nothing is tuned on them.

# %%
from pyserini.search import get_topics, get_qrels_file

for name, topic_name, qrels_name in (("dl19", "dl19-passage", "dl19-passage"), ("dl20", "dl20", "dl20-passage")):
    topics = {str(q): t["title"] for q, t in get_topics(topic_name).items()}
    qrels = read_qrels(get_qrels_file(qrels_name))
    qids = sorted((q for q in qrels if q in topics), key=int)
    SPLITS[name] = qids
    write_queries({q: topics[q] for q in qids}, f"{OUT}/queries/{name}.tsv")
    write_qrels({q: qrels[q] for q in qids}, f"{OUT}/qrels/{name}.txt")
    grades = pd.Series([g for q in qids for g in qrels[q].values()]).value_counts().sort_index().to_dict()
    print(f"{name}: {len(topics)} topics in file, {len(qids)} judged | judgments per query: "
          f"{sum(len(qrels[q]) for q in qids) / len(qids):.0f} | grade counts {grades}")

for name, qids in SPLITS.items():
    print(f"  example {name}: {qids[0]}\t{read_queries(f'{OUT}/queries/{name}.tsv')[qids[0]]}")

# %% [markdown]
# ## Part 4: Few-shot examples for the expansion prompt
# The query2doc prompt (QE1) shows the LLM four example (query, relevant passage) pairs. We pick them once from the
# MS MARCO *train* set (seed 42): queries with exactly one relevant passage of 40-120 words. They are never evaluated
# on, and the LoRA notebook (03b) excludes them from its training data.

# %%
rng = random.Random(SEED)
cands = [q for q in sorted(qrels_train, key=int) if len(qrels_train[q]) == 1 and len(queries_train[q].split()) >= 3]
cands = rng.sample(cands, 200)
want = {next(iter(qrels_train[q])): q for q in cands}           # pid -> qid
texts = {}
with Timer("scan collection for few-shot passages"):
    with open(f"{RAW}/collection.tsv", encoding="utf-8") as f:
        for line in f:
            pid, text = line.rstrip("\n").split("\t", 1)
            if pid in want:
                texts[pid] = text
fewshot = [{"qid": want[p], "query": queries_train[want[p]], "pid": p, "passage": texts[p]}
           for p in want if 40 <= len(texts[p].split()) <= 120][:4]
json.dump(fewshot, open(f"{OUT}/fewshot.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
for ex in fewshot:
    print(f"Q: {ex['query']}\nP: {ex['passage'][:200]}...\n")

# %% [markdown]
# ## Part 5: Ready-made query2doc pseudo-documents (no GPU needed)
# *Query expansion* adds text to a query so it matches more relevant passages. Query2doc asks an LLM to write a short
# passage that answers the query (a *pseudo-document*) and appends it to the query. The authors released the
# pseudo-documents GPT-3.5 (text-davinci-003) wrote for MS MARCO and DL19/DL20 (`intfloat/query2doc_msmarco`). We save
# the ones for our queries as the extra expansion method **QE-q2d**, in the same format our own LLM outputs will use.

# %%
# The dataset uses an old loading script that new `datasets` versions refuse to run, so we read the Parquet copy
# Hugging Face made of it. Only the splits holding our queries (the train split is fetched later, in 03b).
Q2D_URL = "https://huggingface.co/datasets/intfloat/query2doc_msmarco/resolve/refs%2Fconvert%2Fparquet/plain_text/{}/0000.parquet"
q2d = {}
with Timer("download query2doc_msmarco"):
    for split in ("validation", "trec_dl2019", "trec_dl2020"):
        path = f"{WORK}/q2d_{split}.parquet"
        urllib.request.urlretrieve(Q2D_URL.format(split), path)
        q2d[split] = pd.read_parquet(path)
        print(f"  {split:12s} {len(q2d[split]):6,} rows")

needed = {q: name for name, qids in SPLITS.items() for q in qids}
ours = {**queries_devsmall, **{q: t for n in ("dl19", "dl20") for q, t in read_queries(f"{OUT}/queries/{n}.tsv").items()}}
found, text_mismatch = {}, 0
for split, df in q2d.items():
    df = df[df["query_id"].astype(str).isin(needed.keys())]
    for row in df.itertuples():
        qid = str(row.query_id)
        found[qid] = {"model": "text-davinci-003", "prompt_id": "q2d", "qid": qid, "split": needed[qid],
                      "query": ours[qid], "text": row.pseudo_doc.strip(), "source": f"intfloat/query2doc_msmarco/{split}"}
        text_mismatch += row.query.strip() != ours[qid].strip()
with open(f"{OUT}/q2d.jsonl", "w", encoding="utf-8") as f:
    for rec in found.values():
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
for name, qids in SPLITS.items():
    print(f"{name:7s}: pseudo-docs for {sum(q in found for q in qids):,} / {len(qids):,} queries")
print(f"query text differs from ours for {text_mismatch} queries (should be 0 or tiny)")
ex = found[SPLITS["dl19"][0]]
print(f"\nexample: {ex['query']}\n -> {ex['text'][:300]}")

# %% [markdown]
# ## Part 6: Save the collection and the train files, write the manifest
# The collection and the train queries/judgments are copied into the output, so later notebooks need no internet
# for data (train is used for cross-encoder and LoRA fine-tuning).

# %%
os.makedirs(f"{OUT}/msmarco", exist_ok=True)
with Timer("copy collection + train files to output"):
    for f in ("collection.tsv", "queries.train.tsv", "qrels.train.tsv"):
        if not os.path.exists(f"{OUT}/msmarco/{f}"):
            shutil.copy(f"{RAW}/{f}", f"{OUT}/msmarco/{f}")

manifest = {
    "created": time.strftime("%Y-%m-%d %H:%M"), "seed": SEED,
    "source": DATA_URL, "dl_source": "pyserini topics dl19-passage / dl20, qrels dl19-passage / dl20-passage",
    "splits": {n: {"queries": len(q), "file": f"queries/{n}.tsv", "qrels": f"qrels/{n}.txt"} for n, q in SPLITS.items()},
    "split_rule": "dev.small judged qids, shuffled with random.Random(42); dev = [0:300], rtrain = [300:1300]",
    "fewshot_train_qids": [ex["qid"] for ex in fewshot],
    "q2d_pseudo_docs": len(found), "collection_passages": sum(1 for _ in open(f"{OUT}/msmarco/collection.tsv", encoding="utf-8")),
    "timings_s": Timer.log, "env": ENV,
}
json.dump(manifest, open(f"{OUT}/manifest.json", "w"), indent=1)
print(json.dumps({k: v for k, v in manifest.items() if k not in ("env", "timings_s")}, indent=1))
print("\nFiles in the output (this becomes the Dataset irp-base):")
list_outputs()
