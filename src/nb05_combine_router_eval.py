# %% [markdown]
# # 05 · All pipeline combinations, best fixed pipeline, query-level router, final evaluation
# Everything expensive is already cached (first-stage runs, pseudo-documents, cross-encoder scores), so here we build
# **every combination** on CPU:
#
# * candidates = each first-stage run (BM25, RM3, SPLADE, BGE, each with/without each expansion) and each RRF fusion
#   (all pairs; triples of BM25-type + SPLADE + BGE-type),
# * each candidate as is, reranked by the pretrained cross-encoder (`>ce`) and by the fine-tuned one (`>ceft`, if 04b ran).
#
# Then:
# 1. **Leaderboard on dev** with an estimated **cost** (time per query) for every pipeline.
# 2. **Best fixed pipeline** = highest dev MRR@10 (ties → cheaper). Chosen on dev only.
# 3. **Router**: for each query, predict which of a few candidate pipelines will do best, from features known *before*
#    running them (query words, word rarity, BM25 score shape, optionally BGE agreement). Trained on **rtrain**,
#    settings chosen on **dev**.
# 4. **Final test on DL19 and DL20** (used only here, once): fixed pipelines vs router vs *oracle* (always picking the
#    best candidate per query, an upper bound that no real system can reach). Paired t-tests and win/tie/loss counts.
# 5. Analysis per query type (research question 6).
#
# **Run on Kaggle:** Accelerator = **None (CPU)**, Internet = **On** (pip installs). *Add Input*: **irp-base** and the
# outputs of **01_sparse, 02b_dense, 03_llm_expansion, 04_fusion_rerank** (and **03b_llm_lora, 04b_ce_finetune** if
# they ran). About 30-60 min. *Save Version → Save & Run All (Commit)*.

# %%
%pip install -q ir-measures

# %% irlib

# %%
import re, math
import numpy as np, pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from IPython.display import Image, display

BASE = find_input("irp-base", "manifest.json")
QUERIES, QRELS = load_splits(BASE)
FIRST = load_first_stage()
assert all(s in FIRST[n] for n in FIRST for s in SPLIT_NAMES), "a first-stage run is missing for some split"
ce_files = {k: sorted(glob.glob(f"{INPUT_ROOT}/**/ce/scores_{v}.tsv", recursive=True))
            for k, v in (("ce", "pretrained"), ("ceft", "finetuned"))}
CE = {k: read_scores(*v) for k, v in ce_files.items() if v}
COMBOS = fusion_combos(FIRST)
R = f"{OUT}/results"; os.makedirs(R, exist_ok=True); os.makedirs(f"{OUT}/runs", exist_ok=True)
print(f"{len(FIRST)} first-stage runs, {len(COMBOS)} fusions, rerankers: {list(CE)}")

def find_csv(name):
    hits = sorted(glob.glob(f"{INPUT_ROOT}/**/{name}", recursive=True))      # also finds hand-uploaded files
    return hits[0] if hits else None

# %% [markdown]
# ## Part 1: Cost model (estimated milliseconds per query)
# Pipeline cost = its first-stage retrievals + generating each pseudo-document it uses + cross-encoder reranking of 100
# passages. Measured in our notebooks on the hardware stated there (retrieval on Kaggle CPU, LLM and cross-encoder on a
# T4 GPU). `q2d` was made with the GPT-3.5 API, which we cannot time; we use our own few-shot generation (qe1) as a
# stand-in. Costs are estimates for comparing pipelines, not production latencies.

# %%
cost_first = {}
for f, col in (("01_sparse_costs.csv", "ms per query"), ("02b_dense_costs.csv", "ms per query: encode + search")):
    if find_csv(f):
        c = pd.read_csv(find_csv(f))
        c = c.groupby("pipeline")[col].mean() if "split" in c else c.set_index("pipeline")[col]
        cost_first.update(c.to_dict())
cost_gen = {}
if find_csv("03_expansion_summary.csv"):
    cost_gen.update((pd.read_csv(find_csv("03_expansion_summary.csv")).set_index("prompt_id")["sec_per_query"] * 1000).to_dict())
for f in glob.glob(f"{INPUT_ROOT}/**/03b_*_summary.json", recursive=True):
    s = json.load(open(f)); cost_gen[s["prompt_id"]] = s["gen_sec_per_query"] * 1000
cost_gen.setdefault("q2d", cost_gen.get("qe1", float("nan")))
s04 = json.load(open(find_csv("04_settings.json")))
cost_rerank = s04.get("ms_per_query_rerank100") or float("nan")
print("first stage (ms):", {k: round(v, 1) for k, v in cost_first.items()})
print("generation (ms):", {k: round(v, 1) for k, v in cost_gen.items()}, "| rerank 100 (ms):", cost_rerank)

def parts(name):
    """'rrf(bm25+qe1,bge)>ce' -> (['bm25+qe1', 'bge'], 'ce')."""
    base, _, rr = name.partition(">")
    comps = base[4:-1].split(",") if base.startswith("rrf(") else [base]
    return comps, rr or None

def cost(name):
    comps, rr = parts(name)
    gens = {c.split("+", 1)[1] for c in comps if "+" in c}
    return (sum(cost_first.get(c, float("nan")) for c in comps) + sum(cost_gen.get(g, float("nan")) for g in gens)
            + (cost_rerank if rr else 0.0))

def uses_llm(name): return "+" in name.partition(">")[0]
def uses_ce(name): return ">" in name

# %% [markdown]
# ## Part 2: Evaluate every pipeline on every split
# Per-query scores are kept (they are what the router learns from and what the significance tests use).

# %%
CANDS = list(FIRST) + [fused_name(c) for c in COMBOS]

def base_run(name, split, k=1000):
    comps, _ = parts(name)
    return FIRST[name][split] if not name.startswith("rrf(") else rrf([FIRST[c][split] for c in comps], k=k)

def make_run(name, split):
    base, _, rr = name.partition(">")
    run = base_run(base, split)
    return rerank(run, CE[rr]) if rr else run

PQ, rows = {}, []                                   # PQ[name][split] = {metric: {qid: score}}
with Timer("evaluate all pipelines"):
    for n_done, cand in enumerate(CANDS):
        for split in SPLIT_NAMES:
            run = base_run(cand, split)
            for name, r in [(cand, run)] + [(f"{cand}>{k}", rerank(run, sc)) for k, sc in CE.items()]:
                means, pq = evaluate(r, QRELS[split], per_query=True)
                PQ.setdefault(name, {})[split] = pq
                rows.append({"pipeline": name, "split": split, **{m: round(v, 4) for m, v in means.items()}})
        if n_done % 20 == 0:
            print(f"  {n_done + 1} / {len(CANDS)} candidates")
ALL = pd.DataFrame(rows)
ALL["cost_ms"] = ALL.pipeline.map(cost).round(1)
ALL["llm"] = ALL.pipeline.map(uses_llm); ALL["ce"] = ALL.pipeline.map(uses_ce)
ALL.to_csv(f"{R}/05_all_pipelines.csv", index=False)
print(f"{ALL.pipeline.nunique()} pipelines x {len(SPLIT_NAMES)} splits evaluated")

# %% [markdown]
# ## Part 3: Dev leaderboard and the best fixed pipeline
# Reranked pipelines hold only the top 100, so their R@1000 equals R@100. With hundreds of pipelines and only 300 dev
# queries, the dev winner is partly lucky (its dev score is optimistic); DL19/DL20 give the honest number.

# %%
dev = ALL[ALL.split == "dev"].sort_values(["MRR@10", "cost_ms"], ascending=[False, True]).reset_index(drop=True)
dev.to_csv(f"{R}/05_dev_leaderboard.csv", index=False)
print(dev.head(25).drop(columns="split").to_string(index=False))

BEST = dev.pipeline[0]
FAMILY_BEST = {
    "BM25 (baseline)": "bm25",
    "best without LLM or CE": dev[~dev.llm & ~dev.ce].pipeline.iloc[0],
    "best with CE, no LLM": dev[~dev.llm & dev.ce].pipeline.iloc[0],
    "best with LLM, no CE": dev[dev.llm & ~dev.ce].pipeline.iloc[0],
    "best fixed (dev)": BEST,
}
print("\nchosen on dev:", json.dumps(FAMILY_BEST, indent=1))

fig, ax = plt.subplots(figsize=(8, 5))
for (l, c), g in dev.groupby(["llm", "ce"]):
    ax.scatter(g.cost_ms, g["MRR@10"], s=12, alpha=0.7, label=f"LLM={l}, CE={c}")
front = dev.dropna(subset=["cost_ms"]).sort_values("cost_ms")
front = front[front["MRR@10"] >= front["MRR@10"].cummax()]
ax.plot(front.cost_ms, front["MRR@10"], "k--", lw=1, label="best quality for its cost")
ax.set_xscale("log"); ax.set_xlabel("estimated cost per query (ms, log scale)"); ax.set_ylabel("dev MRR@10")
ax.set_title("Every pipeline on dev: quality vs cost"); ax.legend(fontsize=8); fig.tight_layout()
fig.savefig(f"{R}/05_dev_quality_vs_cost.png", dpi=150); plt.close(fig)
display(Image(f"{R}/05_dev_quality_vs_cost.png"))

# %% [markdown]
# ## Part 4: Research-question tables (dev and DL)
# RQ1 BM25 vs dense, RQ2 each expansion prompt, RQ3 fusion vs its parts, RQ4 reranking.

# %%
def table(names, splits=("dev", "dl19", "dl20"), metrics=("nDCG@10", "MRR@10", "R@100")):
    t = ALL[ALL.pipeline.isin(names)].pivot(index="pipeline", columns="split", values=list(metrics))
    t = t.reindex([n for n in names if n in set(ALL.pipeline)])
    t.columns = [f"{s} {m}" for m, s in t.columns]
    return t[[f"{s} {m}" for s in splits for m in metrics]]

exps = sorted({p.split("+", 1)[1] for p in FIRST if "+" in p})
best_fusion = dev[dev.pipeline.str.startswith("rrf(") & ~dev.ce].pipeline.iloc[0]
RQ = {"RQ1 sparse vs dense": ["bm25", "rm3", "splade", "bge"],
      "RQ2 expansion": ["bm25"] + [f"bm25+{e}" for e in exps] + ["bge"] + [f"bge+{e}" for e in exps],
      "RQ3 fusion": ["bm25", "bge", "rrf(bge,bm25)", best_fusion] + list(parts(best_fusion)[0]),
      "RQ4 reranking": [x for n in ("bm25", "bge", "splade", best_fusion) for x in (n, f"{n}>ce", f"{n}>ceft")]}
with open(f"{R}/05_rq_tables.md", "w") as f:
    for title, names in RQ.items():
        t = table(list(dict.fromkeys(names)))
        print(f"\n### {title}\n{t.round(4).to_string()}")
        f.write(f"\n### {title}\n\n{t.round(4).to_markdown()}\n")

# %% [markdown]
# ## Part 5: Router features (available before running the expensive pipelines)
# * query: number of words and characters, contains a digit, question word (what/how/who/...),
# * word rarity: IDF = log(N / number of passages containing the word); min / mean / max over the query words,
# * BM25 score shape (BM25 is cheap and runs first): top-1 score, gaps top1-top2 and top1-top10, mean and spread of
#   the top 10 (a flat top 10 suggests BM25 is unsure),
# * optional "+dense" set: BGE top-1 score, its top1-top10 gap, and how many of the top 10 BM25 and BGE share
#   (agreement); this needs the BGE search too, so its cost is added.

# %%
vocab = {w for s in SPLIT_NAMES for t in QUERIES[s].values() for w in re.findall(r"\w+", t.lower())}
DF, N_DOCS = dict.fromkeys(vocab, 0), 0
with Timer("document frequencies of query words (one pass over the collection)"):
    with open(f"{BASE}/msmarco/collection.tsv", encoding="utf-8") as f:
        for line in f:
            N_DOCS += 1
            for w in set(re.findall(r"\w+", line.split("\t", 1)[1].lower())) & vocab:
                DF[w] += 1
QWORDS = ["what", "how", "who", "when", "where", "why", "which", "define", "definition", "is", "does", "can", "do"]

def qtype(text):
    w = text.lower().split()
    return next((x for x in w[:2] if x in QWORDS), "other")

def features(split, dense):
    rows = []
    for q, text in QUERIES[split].items():
        words = re.findall(r"\w+", text.lower())
        idf = [math.log(N_DOCS / (1 + DF.get(w, 0))) for w in words] or [0.0]
        s = np.array([x for _, x in FIRST["bm25"][split].get(q, [])[:10]] + [0.0] * 10)[:10]
        r = {"qid": q, "n_words": len(words), "n_chars": len(text), "has_digit": int(any(c.isdigit() for c in text)),
             "idf_min": min(idf), "idf_mean": float(np.mean(idf)), "idf_max": max(idf),
             "bm25_top1": s[0], "bm25_gap12": s[0] - s[1], "bm25_gap1_10": s[0] - s[9], "bm25_mean10": s.mean(),
             "bm25_std10": s.std(), **{f"qw_{w}": int(qtype(text) == w) for w in QWORDS + ["other"]}}
        if dense:
            d = FIRST["bge"][split].get(q, [])
            r.update({"bge_top1": d[0][1], "bge_gap1_10": d[0][1] - d[9][1],
                      "overlap10": len({p for p, _ in d[:10]} & {p for p, _ in FIRST["bm25"][split][q][:10]})})
        rows.append(r)
    return pd.DataFrame(rows).set_index("qid")

FEATS = {(s, d): features(s, d) for s in SPLIT_NAMES for d in (False, True)}
print(FEATS[("rtrain", True)].describe().T[["mean", "std", "min", "max"]].round(2))

# %% [markdown]
# ## Part 6: Train the router on rtrain, choose its settings on dev
# Candidates = the family winners from Part 3 (cheap baseline, best without LLM/CE, best with CE, best with LLM, best
# fixed). For each candidate a regression model predicts its per-query nDCG@10 from the features; the router runs
# the candidate with the highest prediction. Model type (ridge regression or small gradient-boosted trees) and feature
# set are chosen on dev MRR@10. The *oracle* picks the truly best candidate per query: an upper bound for any router.

# %%
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

K = list(dict.fromkeys(FAMILY_BEST.values()))
print("router candidates:", K)

def label(name, split, metric="nDCG@10"):
    return pd.Series(PQ[name][split][metric]).reindex(QUERIES[split].keys()).fillna(0)

def routed(choice, split, metric):
    """Mean score when query q is answered by pipeline choice[q]."""
    return float(np.mean([PQ[choice[q]][split][metric][q] for q in QUERIES[split]]))

MODELS = {"ridge": lambda: make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
          "gbt": lambda: HistGradientBoostingRegressor(max_depth=3, max_iter=200, learning_rate=0.05, random_state=SEED)}
router_rows, ROUTERS = [], {}
for mname, mk in MODELS.items():
    for dense in (False, True):
        Xtr = FEATS[("rtrain", dense)]
        fitted = {c: mk().fit(Xtr.values, label(c, "rtrain").values) for c in K}
        def choose(split, fitted=fitted, dense=dense):
            X = FEATS[(split, dense)]
            pred = pd.DataFrame({c: m.predict(X.values) for c, m in fitted.items()}, index=X.index)
            return pred.idxmax(axis=1).to_dict()
        key = f"router-{mname}{'+dense' if dense else ''}"
        ROUTERS[key] = (choose, dense)
        ch = choose("dev")
        router_rows.append({"router": key, "dev MRR@10": round(routed(ch, "dev", "MRR@10"), 4),
                            "dev nDCG@10": round(routed(ch, "dev", "nDCG@10"), 4),
                            "dev mean cost ms": round(np.mean([cost(ch[q]) for q in ch]) + cost("bm25") +
                                                      (cost("bge") if dense else 0), 1),
                            "dev choices": pd.Series(ch).value_counts().to_dict()})
rt = pd.DataFrame(router_rows).sort_values("dev MRR@10", ascending=False)
rt.to_csv(f"{R}/05_router_selection_dev.csv", index=False)
print(rt.to_string(index=False))
ROUTER = rt.router.iloc[0]
oracle_dev = {q: max(K, key=lambda c: PQ[c]["dev"]["MRR@10"][q]) for q in QUERIES["dev"]}
print(f"\nselected: {ROUTER} | dev MRR@10 of best fixed {routed({q: BEST for q in QUERIES['dev']}, 'dev', 'MRR@10'):.4f}, "
      f"oracle over candidates {routed(oracle_dev, 'dev', 'MRR@10'):.4f}")

# %% [markdown]
# ## Part 7: Final test on DL19 and DL20 (first and only use of the test sets)
# nDCG@10 uses the graded labels; MRR@10 counts grade ≥ 2 as relevant. "both" = the 97 queries of DL19 and DL20
# together. p-values: paired two-sided t-test against the best fixed pipeline, over per-query nDCG@10.
# win/tie/loss = queries where the system's nDCG@10 is higher / equal / lower than the best fixed pipeline's.

# %%
choose, dense = ROUTERS[ROUTER]
SYSTEMS = {**{f"{k}: {v}": {s: {q: v for q in QUERIES[s]} for s in ("dl19", "dl20")} for k, v in FAMILY_BEST.items()},
           f"router ({ROUTER})": {s: choose(s) for s in ("dl19", "dl20")},
           "oracle over router candidates (upper bound)": {s: {q: max(K, key=lambda c: PQ[c][s]["nDCG@10"][q])
                                                               for q in QUERIES[s]} for s in ("dl19", "dl20")}}

def per_query(choice, s, metric="nDCG@10"):
    return np.array([PQ[choice[q]][s][metric][q] for q in QUERIES[s]])

ref = f"best fixed (dev): {BEST}"
final = []
for name, ch in SYSTEMS.items():
    row = {"system": name}
    for s in ("dl19", "dl20"):
        row[f"{s} nDCG@10"] = round(per_query(ch[s], s).mean(), 4)
        row[f"{s} MRR@10"] = round(per_query(ch[s], s, "MRR@10").mean(), 4)
    a = np.concatenate([per_query(ch[s], s) for s in ("dl19", "dl20")])
    b = np.concatenate([per_query(SYSTEMS[ref][s], s) for s in ("dl19", "dl20")])
    row["both nDCG@10"] = round(a.mean(), 4)
    row["p vs best fixed"] = float(f"{stats.ttest_rel(a, b).pvalue:.3g}") if np.any(a != b) else 1.0
    row["win/tie/loss vs best fixed"] = f"{(a > b).sum()}/{(a == b).sum()}/{(a < b).sum()}"
    row["mean cost ms"] = round(np.mean([cost(ch[s][q]) for s in ("dl19", "dl20") for q in QUERIES[s]]) +
                                ((cost("bm25") + (cost("bge") if dense else 0)) if name.startswith("router") else 0), 1)
    final.append(row)
FINAL = pd.DataFrame(final)
FINAL.to_csv(f"{R}/05_final_dl.csv", index=False)
with open(f"{R}/05_final_dl.md", "w") as f:
    f.write(FINAL.to_markdown(index=False))
print(FINAL.to_string(index=False))

for s in ("dl19", "dl20"):                       # TREC run files of the final systems on the test sets
    write_run(make_run(BEST, s), f"{OUT}/runs/{s}__final_best_fixed.trec", "best_fixed")
    ch = SYSTEMS[f"router ({ROUTER})"][s]
    runs = {name: make_run(name, s) for name in set(ch.values())}
    write_run({q: runs[ch[q]][q] for q in QUERIES[s]}, f"{OUT}/runs/{s}__final_router.trec", "router")

fig, ax = plt.subplots(figsize=(9, 4.5))
x = np.arange(len(FINAL)); w = 0.38
ax.bar(x - w / 2, FINAL["dl19 nDCG@10"], w, label="DL19"); ax.bar(x + w / 2, FINAL["dl20 nDCG@10"], w, label="DL20")
ax.set_xticks(x); ax.set_xticklabels([n.split(":")[0] for n in FINAL.system], rotation=25, ha="right", fontsize=8)
ax.set_ylabel("nDCG@10"); ax.set_title("Final test results"); ax.legend(); fig.tight_layout()
fig.savefig(f"{R}/05_final_dl.png", dpi=150); plt.close(fig)
display(Image(f"{R}/05_final_dl.png"))

# %% [markdown]
# ## Part 8: Which queries gain from what? (research question 6)
# Average change in nDCG@10 per query type and length, on rtrain + dev (1,300 MS MARCO queries; analysis only, no
# tuning). A positive number means the second system is better for that kind of query.

# %%
best_bm25_qe = dev[dev.pipeline.str.match(r"^bm25\+[^,>]+$")].pipeline.iloc[0]
best_bge_qe = dev[dev.pipeline.str.match(r"^bge\+[^,>]+$")].pipeline.iloc[0]
pairs = {f"{best_bm25_qe} vs bm25": (best_bm25_qe, "bm25"), f"{best_bge_qe} vs bge": (best_bge_qe, "bge"),
         "bge vs bm25": ("bge", "bm25"), f"{best_fusion} vs bge": (best_fusion, "bge"),
         f"{BEST} vs bm25": (BEST, "bm25")}
rows = []
for s in ("rtrain", "dev"):
    for q, t in QUERIES[s].items():
        n = len(t.split())
        r = {"type": qtype(t), "length": "1-3 words" if n <= 3 else "4-6 words" if n <= 6 else "7+ words"}
        for k, (a, b) in pairs.items():
            r[k] = PQ[a][s]["nDCG@10"][q] - PQ[b][s]["nDCG@10"][q]
        rows.append(r)
gain = pd.DataFrame(rows)
by = pd.concat([gain.groupby("type")[list(pairs)].mean().assign(queries=gain.groupby("type").size()),
                gain.groupby("length")[list(pairs)].mean().assign(queries=gain.groupby("length").size())]).round(3)
by.to_csv(f"{R}/05_gains_by_query_type.csv")
print(by.to_string())
json.dump({"best_fixed": BEST, "family_best": FAMILY_BEST, "router": ROUTER, "router_candidates": K,
           "rerankers": list(CE), "n_pipelines": int(ALL.pipeline.nunique()), "timings_s": Timer.log},
          open(f"{R}/05_summary.json", "w"), indent=1)
list_outputs()
