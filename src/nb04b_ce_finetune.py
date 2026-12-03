# %% [markdown]
# # 04b · Fine-tune the cross-encoder on MS MARCO train queries
# The pretrained reranker (`ms-marco-MiniLM-L-6-v2`) was already trained on MS MARCO. Here we continue training it on
# 10,000 train queries with *hard negatives* and check on dev whether that helps (it may not: then that is the finding).
#
# * **Training pairs:** per query 1 judged-relevant passage (label 1) + 4 *hard negatives* (label 0): passages BM25
#   ranks 21-100 for that query. Hard negatives look relevant to BM25 and teach the model finer distinctions. The top
#   20 are skipped because MS MARCO judges only ~1 passage per query, so the top ranks contain unjudged relevant
#   passages (false negatives). Same recipe as Lab 12.
# * **Loss:** binary cross-entropy on the score. AdamW, 10% warm-up, fp16 mixed precision, 1 epoch, batch 32.
# * **Model selection on dev:** two learning rates (2e-6, 7e-6); each model reranks dev's BM25 top-100; the best dev
#   MRR@10 wins and must beat the pretrained model to be worth using.
# * The winner then scores the same pool as notebook 04 → `ce/scores_finetuned.tsv`, so notebook 05 can use `>ceft`.
#
# **Run on Kaggle:** Accelerator = **GPU T4 x2** (not TPU), Internet = **On** (BM25 index + model download).
# *Add Input*: **irp-base**, outputs of **01_sparse** and **04_fusion_rerank**. About 30-60 min.
# *Save Version → Save & Run All (Commit)*.

# %%
%pip install -q pyserini faiss-cpu ir-measures

# %% irlib

# %%
import math, random
import numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup

CE = "cross-encoder/ms-marco-MiniLM-L-6-v2"
N_TRAIN, NEG, NEG_FROM = 10_000, 4, 20
LRS, BATCH, MAX_LEN, WARMUP = (2e-6, 7e-6), 32, 256, 0.1
DEV = "cuda:0" if torch.cuda.is_available() else "cpu"
BASE = find_input("irp-base", "manifest.json")
SPARSE = find_input("01-sparse", "runs/dev__bm25.trec")
POOL_DIR = find_input("04-fusion-rerank", "ce/pool.tsv")
QUERIES, QRELS = load_splits(BASE)
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
print(f"device {DEV} ({torch.cuda.get_device_name(0) if DEV != 'cpu' else 'CPU'})")

# %% [markdown]
# ## Part 1: Training queries and BM25 hard negatives

# %%
q_train = read_queries(f"{BASE}/msmarco/queries.train.tsv")
qrels_train = read_qrels(f"{BASE}/msmarco/qrels.train.tsv")
fewshot = {ex["qid"] for ex in json.load(open(f"{BASE}/fewshot.json", encoding="utf-8"))}
cands = sorted((q for q in qrels_train if q in q_train and q not in fewshot), key=int)
train_qids = random.Random(SEED).sample(cands, N_TRAIN)

setup_java()
from pyserini.search.lucene import LuceneSearcher
bm25 = with_retries(lambda: LuceneSearcher.from_prebuilt_index("msmarco-v1-passage"))
bm25.set_bm25(0.82, 0.68)
with Timer("BM25 top-100 for training queries"):
    bm25_train = hits_to_run(bm25.batch_search([q_train[q] for q in train_qids], train_qids, k=100, threads=os.cpu_count()))

rng, rows = random.Random(SEED), []
for q in train_qids:
    pos = qrels_train[q]
    negs = [p for p, _ in bm25_train.get(q, [])[NEG_FROM:] if p not in pos]
    if len(negs) < NEG:
        continue
    rows.append((q, rng.choice(sorted(pos)), 1.0))
    rows += [(q, p, 0.0) for p in rng.sample(negs, NEG)]
pool = {}
for line in open(f"{POOL_DIR}/ce/pool.tsv"):
    q, p = line.split()
    pool.setdefault(q, []).append(p)
with Timer("read passage texts (training pairs + pool)"):
    TEXTS = load_passages(BASE, {p for _, p, _ in rows} | {p for ps in pool.values() for p in ps})
print(f"{len(rows):,} training pairs from {len(rows) // (NEG + 1):,} queries; pool {sum(map(len, pool.values())):,} pairs")

# %% [markdown]
# ## Part 2: Train (one model per learning rate) and select on dev

# %%
tok = AutoTokenizer.from_pretrained(CE)
bm25_dev = read_run(f"{SPARSE}/runs/dev__bm25.trec")

def batch_enc(qs, ps):
    return tok(qs, ps, truncation="longest_first", max_length=MAX_LEN, padding=True, return_tensors="pt").to(DEV)

@torch.no_grad()
def dev_mrr(model):
    model.eval(); scores = {}
    for q, hits in bm25_dev.items():
        ps = [p for p, _ in hits[:100]]
        with torch.autocast("cuda", dtype=torch.float16, enabled=DEV != "cpu"):
            s = model(**batch_enc([QUERIES["dev"][q]] * len(ps), [TEXTS[p] for p in ps])).logits[:, 0].float().tolist()
        scores[q] = dict(zip(ps, s))
    model.train()
    return evaluate(rerank(bm25_dev, scores), QRELS["dev"])["MRR@10"]

def train(lr):
    torch.manual_seed(SEED)
    model = AutoModelForSequenceClassification.from_pretrained(CE).to(DEV)
    steps = math.ceil(len(rows) / BATCH)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(WARMUP * steps), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=DEV != "cpu")
    loss_fn, losses, t0 = torch.nn.BCEWithLogitsLoss(), [], time.time()
    model.train()
    order = random.Random(SEED).sample(range(len(rows)), len(rows))
    for i in range(0, len(order), BATCH):
        b = [rows[j] for j in order[i:i + BATCH]]
        enc = batch_enc([q_train[q] for q, _, _ in b], [TEXTS[p] for _, p, _ in b])
        with torch.autocast("cuda", dtype=torch.float16, enabled=DEV != "cpu"):
            logits = model(**enc).logits[:, 0]
        loss = loss_fn(logits.float(), torch.tensor([y for _, _, y in b], device=DEV))
        opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update(); sched.step(); losses.append(loss.item())
        if (i // BATCH) % 300 == 0:
            print(f"  lr {lr:g} step {i // BATCH}/{steps} loss {np.mean(losses[-300:]):.4f} | {(time.time() - t0) / 60:.1f} min")
    return model, time.time() - t0, losses

base_model = AutoModelForSequenceClassification.from_pretrained(CE).to(DEV)
grid = [{"model": "pretrained", "lr": 0, "train_min": 0, "dev MRR@10 (BM25 top-100 reranked)": round(dev_mrr(base_model), 4)}]
print(grid[-1]); del base_model
best = None
for lr in LRS:
    model, sec, losses = train(lr)
    grid.append({"model": "fine-tuned", "lr": lr, "train_min": round(sec / 60, 1),
                 "dev MRR@10 (BM25 top-100 reranked)": round(dev_mrr(model), 4), "final loss": round(np.mean(losses[-300:]), 4)})
    print(grid[-1])
    if best is None or grid[-1]["dev MRR@10 (BM25 top-100 reranked)"] > best[1]:
        best = (lr, grid[-1]["dev MRR@10 (BM25 top-100 reranked)"])
        torch.save(model.state_dict(), f"{WORK}/ce_ft.pt")
    del model; torch.cuda.empty_cache()
os.makedirs(f"{OUT}/results", exist_ok=True); os.makedirs(f"{OUT}/ce", exist_ok=True)
pd.DataFrame(grid).to_csv(f"{OUT}/results/04b_ce_grid_dev.csv", index=False)
print(pd.DataFrame(grid).to_string(index=False))
print(f"selected lr {best[0]:g} (dev MRR@10 {best[1]:.4f} vs pretrained {grid[0]['dev MRR@10 (BM25 top-100 reranked)']:.4f})")

# %% [markdown]
# ## Part 3: Score the pool with the selected fine-tuned model

# %%
def load_ft(dev):
    m = AutoModelForSequenceClassification.from_pretrained(CE)
    m.load_state_dict(torch.load(f"{WORK}/ce_ft.pt", map_location="cpu"))
    m = m.to(dev).eval()
    return m.half() if dev != "cpu" else m

split_of = {q: s for s in SPLIT_NAMES for q in QUERIES[s]}
items = [(q, p, QUERIES[split_of[q]][q], TEXTS[p]) for q, ps in pool.items() for p in ps]
SCORES = f"{OUT}/ce/scores_finetuned.tsv"
open(SCORES, "w").close()
with Timer("score pool with fine-tuned CE"):
    sec = score_pairs(load_ft, CE, items, SCORES)
json.dump({"cross_encoder": CE, "train_queries": N_TRAIN, "pairs": len(rows), "negatives": f"BM25 ranks {NEG_FROM + 1}-100",
           "lr_grid": LRS, "selected_lr": best[0], "batch": BATCH, "epochs": 1, "sec_per_pair": sec,
           "timings_s": Timer.log}, open(f"{OUT}/results/04b_settings.json", "w"), indent=1)
list_outputs()
