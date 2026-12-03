import os, json, random
R = random.Random(0)
root = "inputs"
base = f"{root}/irp-base"
os.makedirs(f"{base}/msmarco", exist_ok=True)
words = "what how who river car apple define cost price city history water energy dog cat music law court tax bank".split()
N = 600
with open(f"{base}/msmarco/collection.tsv", "w") as f:
    for p in range(N):
        f.write(f"{p}\t{' '.join(R.choice(words) for _ in range(30))}\n")
splits = {"dev": 30, "rtrain": 60, "dl19": 8, "dl20": 8}
qid = 1000
queries, qrels = {}, {}
for s, n in splits.items():
    os.makedirs(f"{base}/queries", exist_ok=True); os.makedirs(f"{base}/qrels", exist_ok=True)
    queries[s], qrels[s] = {}, {}
    for _ in range(n):
        qid += 1; q = str(qid)
        queries[s][q] = " ".join(R.choice(words) for _ in range(R.randint(2, 8))) + (" 2019" if R.random() < .2 else "")
        if s.startswith("dl"):
            qrels[s][q] = {str(R.randrange(N)): R.randint(0, 3) for _ in range(12)}
            qrels[s][q][str(R.randrange(N))] = 3
        else:
            qrels[s][q] = {str(R.randrange(N)): 1}
    with open(f"{base}/queries/{s}.tsv", "w") as f:
        f.writelines(f"{q}\t{t}\n" for q, t in queries[s].items())
    with open(f"{base}/qrels/{s}.txt", "w") as f:
        f.writelines(f"{q} 0 {p} {g}\n" for q, d in qrels[s].items() for p, g in d.items())
json.dump({"ok": 1}, open(f"{base}/manifest.json", "w"))
json.dump([{"qid": "1", "query": "x", "pid": "1", "passage": "y"}], open(f"{base}/fewshot.json", "w"))
with open(f"{base}/q2d.jsonl", "w") as f:
    for s in splits:
        for q in queries[s]:
            f.write(json.dumps({"prompt_id": "q2d", "qid": q, "text": "pseudo doc"}) + "\n")
def run(strength):
    out = {}
    for s in splits:
        out[s] = {}
        for q in queries[s]:
            rel = [p for p, g in qrels[s][q].items() if g > 0]
            pids = R.sample(range(N), 60)
            ranked = [str(p) for p in pids]
            for p in rel:
                if R.random() < strength and p not in ranked[:20]:
                    ranked.insert(R.randrange(0, 20), p)
            ranked = list(dict.fromkeys(ranked))[:50]
            out[s][q] = ranked
    return out
for folder, names in (("01-sparse", {"bm25": .4, "rm3": .45, "splade": .8, "bm25+q2d": .6}), ("02b-dense", {"bge": .75, "bge+q2d": .7})):
    os.makedirs(f"{root}/{folder}/runs", exist_ok=True); os.makedirs(f"{root}/{folder}/results", exist_ok=True)
    for name, st in names.items():
        r = run(st)
        for s in splits:
            with open(f"{root}/{folder}/runs/{s}__{name}.trec", "w") as f:
                for q, ps in r[s].items():
                    f.writelines(f"{q} Q0 {p} {i+1} {100 - i:.3f} {name}\n" for i, p in enumerate(ps))
with open(f"{root}/01-sparse/results/01_sparse_costs.csv", "w") as f:
    f.write("split,pipeline,queries,ms per query\n" + "".join(f"{s},{n},10,{c}\n" for s in splits for n, c in (("bm25", 20), ("rm3", 80), ("splade", 120), ("bm25+q2d", 60))))
with open(f"{root}/02b-dense/results/02b_dense_costs.csv", "w") as f:
    f.write("pipeline,ms per query: encode + search\nbge,40\nbge+q2d,45\n")
print("fixture ok")
