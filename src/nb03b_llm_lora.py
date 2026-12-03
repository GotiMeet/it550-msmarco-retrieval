# %% [markdown]
# # 03b · Fine-tune Qwen3-4B with LoRA to write query2doc-style pseudo-documents
# Notebook 03 *prompts* the LLM. Here we *fine-tune* it: we show it (MS MARCO train query → GPT-3.5 pseudo-document)
# pairs from the query2doc dataset, so it learns to write the kind of passage that helped BM25 most (`bm25+q2d`).
# Then it writes pseudo-documents for our queries: expansion **`qeft`**. This is a form of *distillation*: a small
# open model imitates a large closed one.
#
# **LoRA** (Low-Rank Adaptation): the 4B original weights stay frozen; next to some weight matrices we train two small
# matrices whose product is added to them (here rank 16, about 33M trainable numbers, under 1% of the model). That
# needs far less GPU memory than full fine-tuning, and the result is a small *adapter* file.
# **QLoRA** = the same, but the frozen weights are stored in 4-bit (NF4) instead of 16-bit: about 2.5 GB instead of
# 8 GB, a little slower and slightly less exact. `LORA_MODE` below picks one; running both gives the LoRA-vs-QLoRA
# comparison for the report (memory, time per step, retrieval quality of the resulting expansion).
#
# Training data: 2,000 train queries (seed 42), the 4 few-shot examples of qe1 excluded; 200 more are held out to
# report a validation loss. None of our evaluated queries (dev.small, DL19, DL20) is in the train set.
#
# **Run on Kaggle:** Accelerator = **GPU T4 x2** or a Colab T4 (one GPU is used; not TPU), Internet = **On**.
# *Add Input*: the output of **03a_qe_inputs**. About 30-60 min per mode. *Save Version → Save & Run All (Commit)*.
# (Or Colab, as for notebook 03: put `qe_inputs.json` in `/content/inputs/`.)

# %%
# Kaggle's image ships torchao 0.10, which new peft versions reject with an ImportError even though we never use it.
# Removing it lets peft skip its torchao support.
%pip uninstall -y -q torchao
%pip install -q peft bitsandbytes

# %% irlib

# %%
import math, random, threading
import numpy as np, pandas as pd, torch, transformers
from transformers import AutoTokenizer, AutoModelForCausalLM, get_linear_schedule_with_warmup
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

LORA_MODE = "lora16"            # "lora16" = LoRA on the fp16 model (main) | "qlora4" = QLoRA, 4-bit NF4 base model
PROMPT_ID = {"lora16": "qeft", "qlora4": "qeft4"}[LORA_MODE]
MODEL = "Qwen/Qwen3-4B-Instruct-2507"
N_TRAIN, N_VAL, MAX_LEN = 2000, 200, 320
MICRO, ACCUM, LR, EPOCHS = 4, 4, 2e-4, 1          # effective batch 16
LORA = dict(r=16, lora_alpha=32, lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
MAX_NEW, GEN_BATCH = 128, 16
DEV = "cuda:0"
assert torch.cuda.is_available(), "No GPU: set Accelerator = GPU"
random.seed(SEED); torch.manual_seed(SEED)

PACK = json.load(open(f"{find_input('03a-qe-inputs', 'qe_inputs.json')}/qe_inputs.json", encoding="utf-8"))
QUERIES = PACK["queries"]
exclude = {ex["qid"] for ex in PACK["fewshot"]} | {q for s in QUERIES.values() for q in s}
print(f"GPU {torch.cuda.get_device_name(0)} | transformers {transformers.__version__} | mode {LORA_MODE}")

# %% [markdown]
# ## Part 1: Training pairs from query2doc (GPT-3.5 pseudo-documents for MS MARCO train queries)

# %%
import urllib.request
URL = "https://huggingface.co/datasets/intfloat/query2doc_msmarco/resolve/refs%2Fconvert%2Fparquet/plain_text/train/0000.parquet"
path = f"{WORK}/q2d_train.parquet"
if not os.path.exists(path):
    with Timer("download query2doc train split (142 MB)"):
        urllib.request.urlretrieve(URL, path)
df = pd.read_parquet(path)
df = df[~df.query_id.astype(str).isin(exclude)].sample(N_TRAIN + N_VAL, random_state=SEED)
pairs = list(zip(df["query"], df["pseudo_doc"].str.strip()))
train_pairs, val_pairs = pairs[:N_TRAIN], pairs[N_TRAIN:]
print(f"{len(train_pairs)} train / {len(val_pairs)} validation pairs. Example:\nQ: {pairs[0][0]}\nD: {pairs[0][1][:300]}")

INSTRUCTION = "Write a passage that answers the given query.\n\nQuery: {}"
tok = AutoTokenizer.from_pretrained(MODEL)

def encode(query, doc):
    """Token ids of prompt + answer; labels = -100 on the prompt so only the answer is learned."""
    prompt = tok.apply_chat_template([{"role": "user", "content": INSTRUCTION.format(query)}],
                                     tokenize=False, add_generation_prompt=True)
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    a_ids = tok(doc + tok.eos_token, add_special_tokens=False)["input_ids"]
    ids = (p_ids + a_ids)[:MAX_LEN]
    labels = ([-100] * len(p_ids) + a_ids)[:MAX_LEN]
    return ids, labels

def collate(batch):
    n = max(len(i) for i, _ in batch)
    ids = torch.full((len(batch), n), tok.pad_token_id); lab = torch.full((len(batch), n), -100)
    att = torch.zeros((len(batch), n), dtype=torch.long)
    for r, (i, l) in enumerate(batch):
        ids[r, :len(i)] = torch.tensor(i); lab[r, :len(l)] = torch.tensor(l); att[r, :len(i)] = 1
    return ids.to(DEV), att.to(DEV), lab.to(DEV)

train_enc = [encode(q, d) for q, d in train_pairs]
val_enc = [encode(q, d) for q, d in val_pairs]
print(f"tokens per example: mean {np.mean([len(i) for i, _ in train_enc]):.0f}, "
      f"cut at {MAX_LEN}: {np.mean([len(i) >= MAX_LEN for i, _ in train_enc]):.1%}")

# %% [markdown]
# ## Part 2: Load the model and add LoRA adapters

# %%
kw = "dtype" if tuple(map(int, transformers.__version__.split(".")[:2])) >= (4, 56) else "torch_dtype"
torch.cuda.reset_peak_memory_stats(DEV)
with Timer("load model"):
    if LORA_MODE == "qlora4":
        from transformers import BitsAndBytesConfig
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                 bnb_4bit_compute_dtype=torch.float16)
        model = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=bnb, device_map={"": DEV}, **{kw: torch.float16})
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    else:
        model = AutoModelForCausalLM.from_pretrained(MODEL, **{kw: torch.float16}).to(DEV)
        model.gradient_checkpointing_enable()          # recompute activations in the backward pass: less memory
        model.enable_input_require_grads()
model.config.use_cache = False
model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", **LORA))
for p in model.parameters():                           # trainable adapter weights in fp32 for stable updates
    if p.requires_grad:
        p.data = p.data.float()
model.print_trainable_parameters()
N_TRAINABLE = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"GPU memory after loading: {torch.cuda.memory_allocated(DEV) / 1e9:.2f} GB")

# %% [markdown]
# ## Part 3: Train
# AdamW, learning rate 2e-4 with 5% warm-up then linear decay, fp16 autocast with loss scaling (fp16 gradients can
# underflow to zero without it), gradient clipping 1.0. Loss = cross-entropy on the pseudo-document tokens only.

# %%
@torch.no_grad()
def val_loss():
    model.eval(); tot, n = 0.0, 0
    for i in range(0, len(val_enc), MICRO):
        ids, att, lab = collate(val_enc[i:i + MICRO])
        with torch.autocast("cuda", dtype=torch.float16):
            tot += model(input_ids=ids, attention_mask=att, labels=lab).loss.item() * len(ids); n += len(ids)
    model.train(); return tot / n

opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.0)
steps = math.ceil(len(train_enc) / (MICRO * ACCUM)) * EPOCHS
sched = get_linear_schedule_with_warmup(opt, int(0.05 * steps), steps)
scaler = torch.amp.GradScaler("cuda")
log, t_train = [{"step": 0, "val_loss": round(val_loss(), 4)}], time.time()
print(log[-1])
model.train(); step = 0
for ep in range(EPOCHS):
    order = random.Random(SEED + ep).sample(range(len(train_enc)), len(train_enc))
    for b in range(0, len(order), MICRO * ACCUM):
        t0, losses = time.time(), []
        for m in range(b, min(b + MICRO * ACCUM, len(order)), MICRO):
            ids, att, lab = collate([train_enc[j] for j in order[m:m + MICRO]])
            with torch.autocast("cuda", dtype=torch.float16):
                loss = model(input_ids=ids, attention_mask=att, labels=lab).loss / ACCUM
            scaler.scale(loss).backward(); losses.append(loss.item() * ACCUM)
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step(); step += 1
        row = {"step": step, "train_loss": round(float(np.mean(losses)), 4), "sec_per_step": round(time.time() - t0, 2)}
        if step % 25 == 0 or step == steps:
            row["val_loss"] = round(val_loss(), 4)
        log.append(row)
        if step % 10 == 0 or "val_loss" in row:
            print(row)
train_s = time.time() - t_train
peak = torch.cuda.max_memory_allocated(DEV) / 1e9
os.makedirs(f"{OUT}/results", exist_ok=True)
pd.DataFrame(log).to_csv(f"{OUT}/results/03b_{LORA_MODE}_train_log.csv", index=False)
model.save_pretrained(f"{OUT}/lora_{LORA_MODE}")
print(f"trained {steps} steps in {train_s / 60:.1f} min ({train_s / steps:.1f} s/step), peak GPU memory {peak:.2f} GB")

# %% [markdown]
# ## Part 4: Write pseudo-documents for all our queries with the fine-tuned model
# Same decoding as notebook 03 (greedy, at most 128 new tokens), same prompt as in training.

# %%
model.eval(); model.config.use_cache = True
if LORA_MODE == "lora16":
    model = model.merge_and_unload()                   # fold the adapter into the weights: faster generation
gen_tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")

@torch.no_grad()
def generate(queries):
    chats = [gen_tok.apply_chat_template([{"role": "user", "content": INSTRUCTION.format(q)}], tokenize=False,
                                         add_generation_prompt=True) for q in queries]
    enc = gen_tok(chats, return_tensors="pt", padding=True).to(DEV)
    with torch.autocast("cuda", dtype=torch.float16):
        out = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False, temperature=None, top_p=None,
                             top_k=None, pad_token_id=gen_tok.pad_token_id)
    new = out[:, enc["input_ids"].shape[1]:]
    return gen_tok.batch_decode(new, skip_special_tokens=True), (new != gen_tok.pad_token_id).sum(1).tolist()

CACHE = f"{OUT}/qe/qwen3-4b-{PROMPT_ID}.jsonl"
os.makedirs(os.path.dirname(CACHE), exist_ok=True)
work = sorted(((s, q, t) for s in SPLIT_NAMES for q, t in QUERIES[s].items()), key=lambda w: len(w[2]))
t_gen = time.time()
with open(CACHE, "w", encoding="utf-8") as f:
    for i in range(0, len(work), GEN_BATCH):
        batch = work[i:i + GEN_BATCH]
        t0 = time.time()
        raws, ntok = generate([w[2] for w in batch])
        sec = (time.time() - t0) / len(batch)
        for (s, q, t), raw, n in zip(batch, raws, ntok):
            f.write(json.dumps({"model": f"{MODEL}+{LORA_MODE}", "prompt_id": PROMPT_ID, "qid": q, "split": s,
                                "query": t, "raw": raw, "text": " ".join(raw.split()), "new_tokens": n,
                                "seconds": round(sec, 3), "decoding": {"do_sample": False, "max_new_tokens": MAX_NEW}},
                               ensure_ascii=False) + "\n")
        if (i // GEN_BATCH) % 20 == 0:
            print(f"  {i + len(batch):,} / {len(work):,} | {(time.time() - t_gen) / 60:.1f} min")
gen_s = time.time() - t_gen
recs = [json.loads(l) for l in open(CACHE, encoding="utf-8")]
for r in recs[:2] + [r for r in recs if r["split"] == "dl19"][:2]:
    print(f"\nQ: {r['query']}\n-> {r['text'][:350]}")

summary = {"mode": LORA_MODE, "prompt_id": PROMPT_ID, "trainable_params": N_TRAINABLE, "train_pairs": N_TRAIN, "steps": steps,
           "train_min": round(train_s / 60, 1), "sec_per_step": round(train_s / steps, 2), "peak_gpu_gb": round(peak, 2),
           "val_loss_start": log[0]["val_loss"], "val_loss_end": [r for r in log if "val_loss" in r][-1]["val_loss"],
           "gen_sec_per_query": round(gen_s / len(work), 3),
           "words_per_doc": round(float(np.mean([len(r["text"].split()) for r in recs])), 1),
           "hit_limit": round(float(np.mean([r["new_tokens"] >= MAX_NEW for r in recs])), 3),
           "lora": LORA, "lr": LR, "effective_batch": MICRO * ACCUM, "gpu": torch.cuda.get_device_name(0)}
json.dump(summary, open(f"{OUT}/results/03b_{LORA_MODE}_summary.json", "w"), indent=1)
print(json.dumps(summary, indent=1))
list_outputs()
