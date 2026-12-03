# ---- irlib: shared helpers (source: src/irlib.py, inserted by build_notebooks.py; edit there, not here) ----
import os, glob, json, time, shutil, subprocess, platform

ON_KAGGLE = os.path.isdir("/kaggle/working")
# Elsewhere (e.g. Google Colab) set IRP_INPUT / IRP_OUT before running, e.g. to folders on Google Drive.
INPUT_ROOT = "/kaggle/input" if ON_KAGGLE else os.environ.get("IRP_INPUT", "inputs")    # attached inputs (read-only)
WORK = "/tmp/irp" if ON_KAGGLE else "work"                  # big scratch files, wiped when the session ends
OUT = "/kaggle/working" if ON_KAGGLE else os.environ.get("IRP_OUT", "outputs")   # saved with the notebook version
SEED = 42
os.makedirs(WORK, exist_ok=True); os.makedirs(OUT, exist_ok=True)


def find_input(slug, marker):
    """Folder of an attached Kaggle input (dataset or notebook output): first by name, then by a file only it has
    (marker), so a different dataset name or mount depth still works."""
    for pattern in (f"{INPUT_ROOT}/{slug}", f"{INPUT_ROOT}/*/{slug}", f"{INPUT_ROOT}/*/*/{slug}"):
        hits = [h for h in sorted(glob.glob(pattern)) if os.path.exists(f"{h}/{marker}")]
        if hits:
            return hits[0]
    hits = sorted(glob.glob(f"{INPUT_ROOT}/**/{marker}", recursive=True))
    if hits:
        return hits[0][:-len(marker) - 1]                     # marker may be a sub-path such as runs/dev__bm25.trec
    attached = sorted(glob.glob(f"{INPUT_ROOT}/*") + glob.glob(f"{INPUT_ROOT}/*/*"))
    raise FileNotFoundError(
        f"No attached input contains {marker} (looking for '{slug}'). Under {INPUT_ROOT}: {attached or 'nothing'}.\n"
        f"Fix: in the editor's right panel, Input -> '+ Add Input' -> Your Work -> add '{slug}', "
        f"check it is listed under Input, then Save Version again.")


class Timer:
    """with Timer("step"): ...  prints how long the step took and keeps it in Timer.log."""
    log = {}
    def __init__(self, name): self.name = name
    def __enter__(self): self.t0 = time.time(); return self
    def __exit__(self, *exc):
        Timer.log[self.name] = round(time.time() - self.t0, 1)
        print(f"[time] {self.name}: {Timer.log[self.name]:.1f}s")


def env_report():
    """Hardware and limits of this session (Kaggle changes them, so we record what we actually got)."""
    mem = {l.split(":")[0]: int(l.split()[1]) for l in open("/proc/meminfo")} if os.path.exists("/proc/meminfo") else {}
    info = {"python": platform.python_version(), "cpus": os.cpu_count(),
            "ram_total_gb": round(mem.get("MemTotal", 0) / 1e6, 1), "ram_free_gb": round(mem.get("MemAvailable", 0) / 1e6, 1)}
    for path in (OUT, WORK):
        du = shutil.disk_usage(path)
        info[f"disk_free_gb {path}"] = round(du.free / 1e9, 1)
        info[f"disk_total_gb {path}"] = round(du.total / 1e9, 1)
    try:
        import torch
        info["torch"] = torch.__version__
        info["gpus"] = [f"{torch.cuda.get_device_name(i)} ({torch.cuda.get_device_properties(i).total_memory / 1e9:.1f} GB)"
                        for i in range(torch.cuda.device_count())]
    except ImportError:
        info["gpus"] = "torch not installed"
    for k, v in info.items():
        print(f"  {k:32s} {v}")
    return info


def with_retries(make, tries=3, wait=60):
    """Call make() and return its result; on failure wait and try again (downloads from Hugging Face sometimes fail
    with a temporary 502). Pyserini returns None instead of raising for some download errors, so None also retries."""
    for attempt in range(1, tries + 1):
        try:
            result = make()
            if result is not None:
                return result
            error = "returned None"
        except Exception as e:                            # noqa: BLE001 (any download error is worth one more try)
            if attempt == tries:
                raise
            error = repr(e)
        if attempt == tries:
            raise RuntimeError(f"failed after {tries} attempts: {error}")
        print(f"  attempt {attempt} of {tries} failed ({error}); retrying in {wait} s")
        time.sleep(wait)


def setup_java():
    """Pyserini (Lucene) needs Java 21. Kaggle images don't ship it, so install it once per session (~1 min)."""
    ok = shutil.which("java") and b'version "21' in subprocess.run(["java", "-version"], capture_output=True).stderr
    if not ok:
        os.system("apt-get -qq update > /dev/null && apt-get -qq install -y openjdk-21-jdk-headless > /dev/null")
    jvms = sorted(glob.glob("/usr/lib/jvm/java-21-openjdk*"))
    if jvms:
        os.environ["JAVA_HOME"] = jvms[0]
        os.environ["PATH"] = jvms[0] + "/bin:" + os.environ["PATH"]
    print(subprocess.run(["java", "-version"], capture_output=True, text=True).stderr.splitlines()[0])


# ---- file formats ----
# queries: "qid<TAB>text" per line.   qrels (TREC): "qid 0 pid grade" per line.

def read_queries(path):
    with open(path, encoding="utf-8") as f:
        return dict(line.rstrip("\n").split("\t", 1) for line in f if line.strip())


def write_queries(queries, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for q, text in queries.items():
            f.write(f"{q}\t{text}\n")


def read_qrels(path):
    """{qid: {pid: grade}} with string ids. Keeps grade-0 judgments (they matter for nDCG on DL19/DL20)."""
    qrels = {}
    with open(path) as f:
        for line in f:
            q, _, p, g = line.split()
            qrels.setdefault(q, {})[p] = int(g)
    return qrels


def write_qrels(qrels, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        for q, judged in qrels.items():
            for p, g in judged.items():
                f.write(f"{q} 0 {p} {g}\n")


SPLIT_NAMES = ("dev", "rtrain", "dl19", "dl20")


def load_splits(base):
    """queries[split] = {qid: text} and qrels[split] = {qid: {pid: grade}} from the irp-base dataset folder."""
    queries = {s: read_queries(f"{base}/queries/{s}.tsv") for s in SPLIT_NAMES}
    qrels = {s: read_qrels(f"{base}/qrels/{s}.txt") for s in SPLIT_NAMES}
    return queries, qrels


def load_passages(base, pids):
    """{pid: text} for the given pids, read from irp-base's collection.tsv (one pass, ~30 s)."""
    pids, texts = set(map(str, pids)), {}
    with open(f"{base}/msmarco/collection.tsv", encoding="utf-8") as f:
        for line in f:
            pid, text = line.rstrip("\n").split("\t", 1)
            if pid in pids:
                texts[pid] = text
    return texts


def load_expansions(*folders):
    """{prompt_id: {qid: pseudo-doc text}} from every *.jsonl file under the given folders. Only expansion caches use
    .jsonl (irp-base's q2d.jsonl, notebook 03/03b outputs), so load_expansions(INPUT_ROOT) finds all of them."""
    exp = {}
    for folder in folders:
        for path in sorted(glob.glob(f"{folder}/**/*.jsonl", recursive=True)):
            with open(path, encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    exp.setdefault(r["prompt_id"], {})[r["qid"]] = r["text"]
    return exp


# ---- runs ----
# run = {qid: [(pid, score), ...]} sorted best first. Files are TREC format: "qid Q0 pid rank score tag".

def write_run(run, path, tag):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        for q, hits in run.items():
            for r, (p, s) in enumerate(hits, start=1):
                f.write(f"{q} Q0 {p} {r} {s:.6f} {tag}\n")


def read_run(path):
    run = {}
    with open(path) as f:
        for line in f:
            q, _, p, _, s, _ = line.split()
            run.setdefault(q, []).append((p, float(s)))
    return run


def hits_to_run(results):
    """Pyserini batch_search output -> run."""
    return {q: [(h.docid, float(h.score)) for h in hits] for q, hits in results.items()}


def rrf(runs, c=60, k=1000):
    """Reciprocal Rank Fusion: score(p) = sum over runs of 1 / (c + rank of p in that run); missing = 0.
    Uses ranks, not scores, so runs with different score scales (BM25, cosine) can be combined.
    Ties are broken by pid so the result is deterministic."""
    fused = {}
    for q in runs[0]:
        s = {}
        for run in runs:
            for rank, (p, _) in enumerate(run.get(q, []), start=1):
                s[p] = s.get(p, 0.0) + 1.0 / (c + rank)
        fused[q] = sorted(s.items(), key=lambda x: (-x[1], x[0]))[:k]
    return fused


def load_first_stage(root=None):
    """{name: {split: run}} for every first-stage run file runs/<split>__<name>.trec under root (default: all inputs).
    Fused and reranked runs are never stored as files; notebooks 04/05 rebuild them."""
    found = {}
    for path in sorted(glob.glob(f"{root or INPUT_ROOT}/**/runs/*__*.trec", recursive=True)):
        split, name = os.path.basename(path)[:-5].split("__", 1)
        if split in SPLIT_NAMES and name in found and split in found[name]:
            print(f"  warning: {split}__{name} found twice, keeping {found[name][split]}")
            continue
        found.setdefault(name, {})[split] = path
    return {n: {s: read_run(p) for s, p in d.items()} for n, d in sorted(found.items())}


def fusion_combos(names):
    """The RRF combinations we evaluate (c = 60, the standard value, fixed in advance):
    every pair of first-stage runs, plus every triple (one lexical BM25-type run, SPLADE, one BGE-type run)."""
    import itertools
    names = sorted(names)
    lexical = [n for n in names if n.startswith(("bm25", "rm3"))]
    dense = [n for n in names if n.startswith("bge")]
    triples = [(l, "splade", d) for l in lexical for d in dense] if "splade" in names else []
    return list(itertools.combinations(names, 2)) + triples


def fused_name(combo):
    return "rrf(" + ",".join(combo) + ")"


def rerank(run, scores, depth=100):
    """Re-order the top `depth` passages of each query by cross-encoder score. scores = {qid: {pid: score}}.
    The result holds only those `depth` passages (so its R@1000 equals the candidates' R@depth)."""
    out = {}
    for q, hits in run.items():
        cand = [p for p, _ in hits[:depth]]
        out[q] = sorted(((p, scores[q][p]) for p in cand), key=lambda x: -x[1])
    return out


# ---- evaluation (ir_measures) ----
# MS MARCO dev labels are binary (1 = relevant). DL19/DL20 labels are graded 0-3; there, binary measures count
# grade >= 2 as relevant (TREC convention), and nDCG@10 uses the grades.
METRIC_NAMES = ("nDCG@10", "MRR@10", "R@100", "R@1000", "MAP")


def _measures(graded):
    import ir_measures as M
    r = 2 if graded else 1
    return dict(zip(METRIC_NAMES, (M.nDCG @ 10, M.RR(rel=r) @ 10, M.R(rel=r) @ 100, M.R(rel=r) @ 1000, M.AP(rel=r))))


def evaluate(run, qrels, per_query=False):
    """Mean scores over the queries in qrels (a query missing from the run scores 0).
    per_query=True also returns {metric: {qid: score}}."""
    import ir_measures
    graded = max(g for j in qrels.values() for g in j.values()) > 1
    ms = _measures(graded)
    run_d = {q: {p: s for p, s in hits} for q, hits in run.items() if q in qrels}
    pq = {name: {q: 0.0 for q in qrels} for name in ms}
    names = {repr(m): name for name, m in ms.items()}
    for r in ir_measures.iter_calc(list(ms.values()), qrels, run_d):
        pq[names[repr(r.measure)]][r.query_id] = r.value
    means = {name: sum(v.values()) / len(v) for name, v in pq.items()}
    return (means, pq) if per_query else means


# ---- dense search ----

def dense_search(Q, emb, k=1000, shard=1_000_000, qbatch=256):
    """Exact inner-product top-k of query vectors Q (n x d, float32) against emb (N x d, any float dtype,
    e.g. a read-only fp16 memmap). Each shard of emb is read once; queries go through it in batches, so RAM stays
    bounded (shard 3 GB + batch scores 1 GB). Uses a GPU if there is one (same fp32 math, ~50x faster).
    Returns (scores, row indices), best first."""
    import numpy as np
    import torch
    if torch.cuda.is_available():
        Qt = torch.from_numpy(Q).float().cuda()
        best_s = torch.full((len(Q), k), -float("inf"), device="cuda")
        best_i = torch.zeros((len(Q), k), dtype=torch.long, device="cuda")
        for s in range(0, len(emb), shard):
            E = torch.from_numpy(np.ascontiguousarray(emb[s:s + shard])).cuda().float()
            for b in range(0, len(Q), qbatch):
                top_s, top_i = torch.topk(Qt[b:b + qbatch] @ E.T, k, dim=1)
                cand_s = torch.cat([best_s[b:b + qbatch], top_s], 1)
                cand_i = torch.cat([best_i[b:b + qbatch], top_i + s], 1)
                best_s[b:b + qbatch], keep = torch.topk(cand_s, k, dim=1)       # topk returns sorted, best first
                best_i[b:b + qbatch] = torch.gather(cand_i, 1, keep)
            del E
        return best_s.cpu().numpy(), best_i.cpu().numpy()
    best_s = np.full((len(Q), k), -np.inf, dtype=np.float32)
    best_i = np.zeros((len(Q), k), dtype=np.int64)
    for s in range(0, len(emb), shard):
        E = np.asarray(emb[s:s + shard], dtype=np.float32)
        for b in range(0, len(Q), qbatch):
            S = Q[b:b + qbatch] @ E.T                                         # batch x shard
            top = np.argpartition(-S, k - 1, axis=1)[:, :k]
            cand_s = np.concatenate([best_s[b:b + qbatch], np.take_along_axis(S, top, 1)], axis=1)
            cand_i = np.concatenate([best_i[b:b + qbatch], top + s], axis=1)
            keep = np.argpartition(-cand_s, k - 1, axis=1)[:, :k]
            best_s[b:b + qbatch] = np.take_along_axis(cand_s, keep, 1)
            best_i[b:b + qbatch] = np.take_along_axis(cand_i, keep, 1)
        del E
    order = np.argsort(-best_s, axis=1, kind="stable")
    return np.take_along_axis(best_s, order, 1), np.take_along_axis(best_i, order, 1)


def read_scores(*paths):
    """Cross-encoder score files ("qid<TAB>pid<TAB>score" lines) -> {qid: {pid: score}}."""
    scores = {}
    for path in paths:
        with open(path) as f:
            for line in f:
                q, p, s = line.split("\t")
                scores.setdefault(q, {})[p] = float(s)
    return scores


def score_pairs(load_model, tok_name, items, out_path, batch=256, max_len=256):
    """Cross-encoder scores for items = [(qid, pid, query text, passage text)], appended to out_path in chunks
    (so a stopped run keeps what it finished). One model copy per GPU (threads), or the CPU if there is no GPU.
    load_model(device) must return an eval-mode AutoModelForSequenceClassification. Returns seconds per pair."""
    import threading, torch
    from transformers import AutoTokenizer
    devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())] or ["cpu"]
    items = sorted(items, key=lambda it: len(it[2]) + len(it[3]))          # similar lengths per batch: less padding
    chunks = [items[i:i + batch] for i in range(0, len(items), batch)]
    lock, done, t0 = threading.Lock(), [0], time.time()

    def worker(w):
        dev = devices[w]
        model, tok = load_model(dev), AutoTokenizer.from_pretrained(tok_name)
        for chunk in chunks[w::len(devices)]:
            enc = tok([it[2] for it in chunk], [it[3] for it in chunk], truncation="longest_first",
                      max_length=max_len, padding=True, return_tensors="pt").to(dev)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=dev != "cpu"):
                s = model(**enc).logits[:, 0].float().cpu().tolist()
            with lock:
                with open(out_path, "a") as f:
                    f.writelines(f"{it[0]}\t{it[1]}\t{v:.5f}\n" for it, v in zip(chunk, s))
                done[0] += len(chunk)
                if done[0] % (batch * 200) < batch or done[0] == len(items):
                    el = time.time() - t0
                    print(f"  {done[0]:>9,} / {len(items):,} pairs | {el / 60:6.1f} min | {done[0] / el:,.0f} pairs/s | "
                          f"ETA {(len(items) - done[0]) / max(done[0] / el, 1e-9) / 60:.0f} min")

    print(f"scoring {len(items):,} pairs on {devices}")
    threads = [threading.Thread(target=worker, args=(w,)) for w in range(len(devices))]
    for t in threads: t.start()
    for t in threads: t.join()
    return (time.time() - t0) / max(len(items), 1)


def list_outputs(root=OUT):
    """Print every file under root with its size, so you can see what will be saved."""
    for dirpath, _, files in sorted(os.walk(root)):
        for name in sorted(files):
            p = os.path.join(dirpath, name)
            print(f"  {os.path.relpath(p, root):45s} {os.path.getsize(p) / 1e6:10.2f} MB")
# ---- end irlib ----
