# %% [markdown]
# # 03 · LLM query expansion with Qwen3-4B-Instruct (our own pseudo-documents)
# For each query an LLM writes a short passage that could answer it (a *pseudo-document*). Notebooks 01 and 02b then
# add it to the query (`bm25+qe1`, `bge+qe1`, ...). The idea: the pseudo-document uses the words a real answer
# would use, so it matches relevant passages that share few words with the short query.
#
# | Prompt | Idea |
# |---|---|
# | `qe1` few-shot (query2doc) | 4 example (query, relevant passage) pairs from MS MARCO train, then "write a passage that answers the query" |
# | `qe2` zero-shot | instruction only, no examples |
# | `qe3` grounded | the query plus the top-3 BM25 passages; "write a passage that answers the query, using the context if useful" |
#
# Same model and decoding for all three, so only the prompt differs. Greedy decoding (`do_sample=False`, so the
# output is reproducible), at most 128 new tokens. Model: `Qwen/Qwen3-4B-Instruct-2507` in **fp16** (8 GB), one
# copy on each T4, the queries are split between the two GPUs. T4 GPUs cannot run bf16, the format the model was
# trained in; fp16 normally works, and Part 2 prints sample outputs so we can see it does. Works with 1 or 2 GPUs.
#
# Every finished batch is appended to `qe/qwen3-4b.jsonl` right away (raw output, cleaned text, token count, time,
# prompt hash). If this notebook's earlier output is attached as input, finished items are skipped.
#
# **Run on Kaggle:** Accelerator = **GPU T4 x2** (or a Colab T4 if Kaggle is queued; not TPU), Internet = **On**. *Add Input*:
# the output of notebook **03a_qe_inputs** (one file, `qe_inputs.json`). About 40-70 min on T4 x2, about twice that on
# one GPU. *Save Version → Save & Run All (Commit)*.
#
# **Run on Google Colab instead** (if Kaggle GPUs stay queued): see RUN_PLAN.md. In short: Runtime → T4 GPU, upload
# this notebook, put `qe_inputs.json` in `/content/inputs/`, run all, download `/content/outputs/qe/qwen3-4b.jsonl`
# and upload it to Kaggle as a dataset named **irp-qe**.

# %%
%pip install -q ir-measures

# %% irlib

# %%
import hashlib, inspect, threading
import transformers
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
MAX_NEW, BATCH = 128, 16
PACK = json.load(open(f"{find_input('03a-qe-inputs', 'qe_inputs.json')}/qe_inputs.json", encoding="utf-8"))
QUERIES, FEWSHOT, TOP3 = PACK["queries"], PACK["fewshot"], PACK["bm25_top3"]
CACHE = f"{OUT}/qe/qwen3-4b.jsonl"
os.makedirs(os.path.dirname(CACHE), exist_ok=True)
GPUS = [f"cuda:{i}" for i in range(torch.cuda.device_count())]
print(f"GPUs: {[torch.cuda.get_device_name(i) for i in range(len(GPUS))]} | transformers {transformers.__version__}")
assert GPUS, "No GPU: set Accelerator = GPU T4 x2 (not TPU)"

# %% [markdown]
# ## Part 1: Prompts
# qe3 uses the top-3 BM25 passages of each query (from notebook 01, packed by 03a), cut to 80 words each to keep
# prompts short.

# %%
def short(text, words=80):
    w = text.split()
    return " ".join(w[:words]) + (" ..." if len(w) > words else "")

def prompt_qe1(q, text):
    shots = "\n\n".join(f"Query: {ex['query']}\nPassage: {ex['passage']}" for ex in FEWSHOT)
    return f"Write a passage that answers the given query.\n\n{shots}\n\nQuery: {text}\nPassage:"

def prompt_qe2(q, text):
    return (f"Write a short passage of about 100 words that answers the following query, in the style of a web "
            f"page. Write only the passage.\n\nQuery: {text}")

def prompt_qe3(q, text):
    ctx = "\n".join(f"[{i + 1}] {short(h['text'])}" for i, h in enumerate(TOP3[q]))
    return (f"Here are search results for a query. Some may be irrelevant.\n\n{ctx}\n\nUsing them if they help, "
            f"write a short passage of about 100 words that answers the query. Write only the passage.\n\nQuery: {text}")

PROMPTS = {"qe1": prompt_qe1, "qe2": prompt_qe2, "qe3": prompt_qe3}
PROMPT_HASH = {pid: hashlib.md5(inspect.getsource(fn).encode()).hexdigest()[:8] for pid, fn in PROMPTS.items()}
print(prompt_qe1("0", "<query>")[-400:], "\n---\n", prompt_qe2("0", "<query>"))
q0 = next(iter(QUERIES["dev"]))
print("---\n", prompt_qe3(q0, QUERIES["dev"][q0]))

# %% [markdown]
# ## Part 2: Load the model on both GPUs and try 3 queries per prompt
# Look at the sample outputs: they should be fluent English passages. Garbage such as `!!!!` or empty text would
# mean fp16 overflow; then stop and tell Claude (fallback: 4-bit NF4 weights).

# %%
# one tokenizer per GPU thread: a fast tokenizer must not be used by two threads at once
toks = [AutoTokenizer.from_pretrained(MODEL, padding_side="left") for _ in GPUS]   # left padding for batched generation
tok = toks[0]
with Timer("load model on each GPU"):
    # newer transformers call the precision argument `dtype`, older ones `torch_dtype`
    kw = "dtype" if tuple(map(int, transformers.__version__.split(".")[:2])) >= (4, 56) else "torch_dtype"
    models = [AutoModelForCausalLM.from_pretrained(MODEL, **{kw: torch.float16}).to(d).eval() for d in GPUS]
print({d: f"{torch.cuda.memory_allocated(d) / 1e9:.1f} GB, {next(m.parameters()).dtype}" for d, m in zip(GPUS, models)})

def clean(raw):
    t = raw.strip()
    for prefix in ("Passage:", "passage:"):
        if t.startswith(prefix):
            t = t[len(prefix):].strip()
    return " ".join(t.split())

@torch.no_grad()
def generate(model, prompts, tok=tok):
    chats = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
             for p in prompts]
    enc = tok(chats, return_tensors="pt", padding=True).to(model.device)
    out = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False, temperature=None, top_p=None, top_k=None,
                         pad_token_id=tok.pad_token_id)
    new = out[:, enc["input_ids"].shape[1]:]
    return tok.batch_decode(new, skip_special_tokens=True), (new != tok.pad_token_id).sum(1).tolist()

for pid, fn in PROMPTS.items():
    qs = list(QUERIES["dev"])[:3]
    t0 = time.time()
    raws, ntok = generate(models[0], [fn(q, QUERIES["dev"][q]) for q in qs])
    print(f"\n=== {pid} ({time.time() - t0:.1f}s for 3)")
    for q, r in zip(qs, raws):
        print(f"Q: {QUERIES['dev'][q]}\nA: {clean(r)[:400]}\n")

# %% [markdown]
# ## Part 3: Generate for all queries (dev, rtrain, dl19, dl20) x 3 prompts
# Work items are sorted by prompt length so each batch has similar lengths (less padding, faster). The two GPUs take
# alternate batches; each finished batch is written to the cache file at once.

# %%
done = set()
for path in glob.glob(f"{INPUT_ROOT}/**/qe/qwen3-4b.jsonl", recursive=True) + [CACHE]:
    if os.path.exists(path):
        recs = [json.loads(l) for l in open(path, encoding="utf-8")]
        if path != CACHE:
            with open(CACHE, "a", encoding="utf-8") as f:
                for r in recs:
                    if (r["prompt_id"], r["qid"]) not in done:
                        f.write(json.dumps(r, ensure_ascii=False) + "\n")
        done |= {(r["prompt_id"], r["qid"]) for r in recs}
split_of = {q: s for s in SPLIT_NAMES for q in QUERIES[s]}
work = [(pid, q, PROMPTS[pid](q, QUERIES[s][q])) for pid in PROMPTS for s in SPLIT_NAMES for q in QUERIES[s]
        if (pid, q) not in done]
work.sort(key=lambda w: len(w[2]))
batches = [work[i:i + BATCH] for i in range(0, len(work), BATCH)]
print(f"{len(done):,} items already cached, {len(work):,} to generate in {len(batches)} batches")

lock, progress, t_start = threading.Lock(), [0], time.time()
def worker(g):
    for batch in batches[g::len(models)]:
        t0 = time.time()
        raws, ntok = generate(models[g], [w[2] for w in batch], toks[g])
        sec = (time.time() - t0) / len(batch)
        with lock:
            with open(CACHE, "a", encoding="utf-8") as f:
                for (pid, q, _), raw, n in zip(batch, raws, ntok):
                    f.write(json.dumps({"model": MODEL, "prompt_id": pid, "qid": q, "split": split_of[q],
                                        "query": QUERIES[split_of[q]][q], "raw": raw, "text": clean(raw),
                                        "new_tokens": n, "seconds": round(sec, 3), "gpu_batch": len(batch),
                                        "decoding": {"do_sample": False, "max_new_tokens": MAX_NEW, "dtype": "fp16"},
                                        "prompt_hash": PROMPT_HASH[pid]}, ensure_ascii=False) + "\n")
            progress[0] += len(batch)
            if progress[0] % (BATCH * 20) < BATCH:
                el = time.time() - t_start
                print(f"  {progress[0]:>5,} / {len(work):,} | {el / 60:5.1f} min | {progress[0] / el:.2f} items/s")

with Timer("generate all"):
    threads = [threading.Thread(target=worker, args=(g,)) for g in range(len(models))]
    for t in threads: t.start()
    for t in threads: t.join()

# %% [markdown]
# ## Part 4: Checks and summary
# Every (prompt, query) must have exactly one record. We also report length and how often generation hit the
# 128-token limit (cut off mid-sentence), and the average generation time per query (the cost of expansion).

# %%
import pandas as pd
recs = {}
for l in open(CACHE, encoding="utf-8"):
    r = json.loads(l); recs[(r["prompt_id"], r["qid"])] = r
df = pd.DataFrame(recs.values())
need = {(pid, q) for pid in PROMPTS for s in SPLIT_NAMES for q in QUERIES[s]}
print(f"records: {len(recs):,} | missing: {len(need - set(recs))} | empty texts: {(df.text.str.len() == 0).sum()}")
summary = df.groupby("prompt_id").agg(items=("qid", "size"), words=("text", lambda s: s.str.split().str.len().mean()),
                                      tokens=("new_tokens", "mean"), hit_limit=("new_tokens", lambda s: (s >= MAX_NEW).mean()),
                                      sec_per_query=("seconds", "mean")).round(3)
os.makedirs(f"{OUT}/results", exist_ok=True)
summary.to_csv(f"{OUT}/results/03_expansion_summary.csv")
print(summary)
json.dump({"model": MODEL, "dtype": "fp16", "max_new_tokens": MAX_NEW, "batch": BATCH, "gpus": len(models),
           "prompt_hash": PROMPT_HASH, "timings_s": Timer.log}, open(f"{OUT}/results/03_settings.json", "w"), indent=1)
for pid in PROMPTS:
    r = recs[(pid, next(iter(QUERIES["dl19"])))]
    print(f"\n[{pid}] {r['query']}\n -> {r['text'][:350]}")
print("\nFiles written:")
list_outputs()
