# %% [markdown]
# # 02a · Dense vectors (one-time): BGE-base passage embeddings in fp16
# *Dense retrieval* turns the query and every passage into a vector (an *embedding*, here 768 numbers) with a neural
# encoder, and ranks passages by how close their vector is to the query's (inner product). Encoding 8.8M passages
# ourselves would take many GPU hours, so we download the vectors Pyserini already computed with
# **BAAI/bge-base-en-v1.5** (a strong, widely used open encoder).
#
# The download is a 25 GB Faiss "flat" index whose vectors are stored as fp32 (27 GB unpacked): too big for Kaggle's
# 33 GB RAM next to everything else. This notebook reads the archive as a stream, without unpacking it, converts every
# vector to **fp16** (half precision: 13.6 GB, practically no loss in ranking quality) and saves:
#
# | File | Contents |
# |---|---|
# | `bge_fp16.npy` | 8,841,823 x 768 float16 matrix, row i = passage `docids.txt[i]` |
# | `docids.txt` | passage id of each row |
# | `bge_meta.json` | source, shapes, checks, timings |
#
# At the end it checks the vectors by searching all 8.8M passages for the DL19/DL20 queries on CPU: nDCG@10 should
# be close to the published ~0.70 (DL19) and ~0.68 (DL20). It writes no runs; real dense runs are made in 02b.
#
# **Run on Kaggle:** Accelerator = **None (CPU)**, Internet = **On**, Add Input: **irp-base** (only for the check).
# About 40-90 min (mostly the 25 GB download). *Save Version → Save & Run All (Commit)*. Later notebooks attach this
# notebook's output (*Add Input → Your Work → Notebooks → 02a_dense_vectors*). Run it once; never again.

# %%
%pip install -q ir-measures sentence-transformers

# %% irlib

# %%
import struct, tarfile
import numpy as np

URL = ("https://rgw.cs.uwaterloo.ca/pyserini/indexes/faiss/"
       "faiss-flat.msmarco-v1-passage.bge-base-en-v1.5.20240107.tar.gz")
SIZE = 25_217_210_007                                  # bytes, from Pyserini's index list
TGZ = f"{WORK}/bge.tar.gz"
print("Session environment:"); env_report()

# %% [markdown]
# ## Part 1: Download (25 GB, resumable)
# `curl -C -` continues a broken download where it stopped instead of starting again; `--retry` retries on network errors.

# %%
with Timer("download BGE Faiss index"):
    for attempt in range(5):
        if os.path.exists(TGZ) and os.path.getsize(TGZ) == SIZE:
            break
        subprocess.run(["curl", "-sSL", "--retry", "10", "--retry-delay", "5", "-C", "-", "-o", TGZ, URL])
        print(f"  attempt {attempt + 1}: {os.path.getsize(TGZ) / 1e9:.2f} / {SIZE / 1e9:.2f} GB")
assert os.path.getsize(TGZ) == SIZE, "download incomplete: run this cell again"

# %% [markdown]
# ## Part 2: Stream the archive and convert fp32 → fp16
# The Faiss flat file is a 45-byte header (type code `IxFI` = flat inner-product index, dimension, number of vectors,
# ...) followed by all vectors back to back as fp32. We check the header, then copy the vectors in chunks into a
# memory-mapped fp16 `.npy` file in the output folder. gzip verifies its checksum at the end of the stream, so a
# corrupted download would fail here.

# %%
CHUNK = 200_000
emb_path, docid_path = f"{OUT}/bge_fp16.npy", f"{OUT}/docids.txt"
with Timer("stream + convert to fp16"), tarfile.open(TGZ, mode="r|gz") as tf:
    for member in tf:
        if member.name.endswith("/index"):
            f = tf.extractfile(member)
            head = f.read(45)
            fourcc, (d,), (n,) = head[:4], struct.unpack("<i", head[4:8]), struct.unpack("<q", head[8:16])
            assert fourcc == b"IxFI" and member.size == 45 + n * d * 4, (fourcc, d, n, member.size)
            print(f"  Faiss IndexFlatIP: {n:,} vectors x {d} dims")
            emb = np.lib.format.open_memmap(emb_path, mode="w+", dtype=np.float16, shape=(n, d))
            t0 = time.time()
            for s in range(0, n, CHUNK):
                rows = min(CHUNK, n - s)
                emb[s:s + rows] = np.frombuffer(f.read(rows * d * 4), dtype="<f4").reshape(rows, d)
                if (s // CHUNK) % 5 == 0:
                    print(f"  {s + rows:>10,} / {n:,} vectors | {(time.time() - t0) / 60:5.1f} min")
            emb.flush(); del emb
        elif member.name.endswith("/docid"):
            with open(docid_path, "wb") as out:
                shutil.copyfileobj(tf.extractfile(member), out)
os.remove(TGZ)

# %% [markdown]
# ## Part 3: Checks
# 1. One passage id per row, and the ids are 0..8,841,822 (MS MARCO pids).
# 2. BGE vectors are length-normalised, so every row should have norm ≈ 1 (inner product = cosine similarity).
# 3. Retrieval check on DL19/DL20 with the BGE query encoder. Queries get the instruction prefix BGE was trained with;
#    passages were encoded without one.

# %%
emb = np.load(emb_path, mmap_mode="r")
docids = open(docid_path).read().split()
assert len(docids) == len(emb), (len(docids), len(emb))
print(f"rows {len(emb):,}, dims {emb.shape[1]}, file {os.path.getsize(emb_path) / 1e9:.2f} GB")
print(f"docids: first {docids[:3]}, last {docids[-1]}, in order 0..N-1: {docids == [str(i) for i in range(len(docids))]}")
sample = np.asarray(emb[np.random.default_rng(SEED).choice(len(emb), 10_000, replace=False)], dtype=np.float32)
norms = np.linalg.norm(sample, axis=1)
print(f"vector norms on 10,000 random rows: min {norms.min():.4f}, mean {norms.mean():.4f}, max {norms.max():.4f}")

# %%
from sentence_transformers import SentenceTransformer

BASE = find_input("irp-base", "manifest.json")
QUERIES, QRELS = load_splits(BASE)
BGE_PREFIX = "Represent this sentence for searching relevant passages: "
encoder = SentenceTransformer("BAAI/bge-base-en-v1.5", device="cpu")
check = {}
for split in ("dl19", "dl20"):
    qids = list(QUERIES[split])
    with Timer(f"dense search {split} (CPU, exact, 8.8M passages)"):
        Q = encoder.encode([BGE_PREFIX + QUERIES[split][q] for q in qids], normalize_embeddings=True,
                           convert_to_numpy=True).astype(np.float32)
        S, I = dense_search(Q, emb, k=1000)
    run = {q: [(docids[i], float(s)) for s, i in zip(S[n], I[n])] for n, q in enumerate(qids)}
    check[split] = {k: round(v, 4) for k, v in evaluate(run, QRELS[split]).items()}
    print(f"  {split}: {check[split]}")

# %%
meta = {"source": URL, "model": "BAAI/bge-base-en-v1.5", "rows": len(emb), "dims": int(emb.shape[1]),
        "dtype": "float16", "query_prefix": BGE_PREFIX, "similarity": "inner product of normalised vectors",
        "norms_sample": [float(norms.min()), float(norms.mean()), float(norms.max())],
        "check_dl": check, "timings_s": Timer.log}
json.dump(meta, open(f"{OUT}/bge_meta.json", "w"), indent=1)
print(json.dumps(meta, indent=1))
print("\nFiles written:")
list_outputs()
