"""Loaders for all studies. Raw logs only; nothing is written."""
import collections, hashlib, json, os, re, tarfile
from pathlib import Path
import numpy as np
ROOT = Path(os.environ.get("RSI_RECORDS", Path(__file__).resolve().parents[3] / "rsi")); SUP = ROOT / "price-of-a-point/data/hu_tang/winners_curse_supplement"
PK = ROOT / "g300-evidence/2026-12-22-scaling/scaling-study/price-of-a-point"; RAW = PK / "data/private/route-transfer-v1"; OUT = Path(__file__).resolve().parents[1] / "generated"
EVE = ROOT / "g300-evidence/2026-12-22-evening"; RAW2 = EVE / "study/price-of-a-point/data/private/rescue-versions-v1"; SHORT = EVE / "site/records/price-of-a-point/results/explore_scaling_rescue_external_inputs.jsonl"
TASKS = ("banking77", "trec", "gsm8k"); bits = lambda b: (np.frombuffer(b.encode(), np.uint8) - 48).astype(float); tag = lambda s: hashlib.sha256(s.encode()).hexdigest()[:12]
def questions(): return {t: {q["id"]: q for q in map(json.loads, open(SUP / f"data/{t}.jsonl"))} for t in TASKS}
def embeddings(): return {q: e for f in ("embeddings.npz", "embeddings2.npz") for Z in [np.load(OUT / f)] for q, e in zip(Z["q"].tolist(), Z["e"].astype(float))}

def searches():
    """Study 1: complete public GEPA searches, every version scored on 256 validation and 600 test questions."""
    D = questions()
    for p in sorted((SUP / "results/runs").glob("[GS]_*.json")):
        r = json.load(open(p)); a, C = r["args"], r["candidates"]
        if a["n_val"] != 256 or not all(c.get("gold_bits") for c in C): continue
        q = D[a["task"]]; cum = [c["discovery_calls"] + 256 for c in C]; assert cum[-1] == r["total_metric_calls"] and int(np.argmax([c["val_score"] for c in C])) == r["best_idx"]
        yield dict(run=p.stem, task=a["task"], init="strong" if a.get("init_file") else "short", seed=a["seed"], calls=cum, V=np.array([[c["val_subscores"][str(j)] for j in range(256)] for c in C], float).T, G=np.stack([bits(c["gold_bits"]) for c in C], 1),
                   vq=[q[i]["question"] for i in r["val_ids"]], gq=[q[i]["question"] for i in r["gold_ids"]], vy=[q[i]["answer"] for i in r["val_ids"]], gy=[q[i]["answer"] for i in r["gold_ids"]])

def optimizers():
    """Partly scored GEPA archives and MIPROv2 archives: only versions with a test record can be used."""
    for l in open(PK / "results/explore_scaling_transfer_inputs.jsonl"):
        r = json.loads(l)
        if r["group"] != "gepa_complete": yield dict(run=r["run"], group=r["group"], task=r["task"], n=r["n"], V=np.stack([bits(b) for b in r["validation"]], 1), G=np.stack([bits(b) for b in r["audit"]], 1), tokens=r["tokens"], released=r["selected"])

squash = lambda s: re.sub(r"[^a-z0-9:]+", "", s.lower())
def number(s):
    try: return float(s.replace(",", "").rstrip("."))
    except ValueError: return None
def answer(task, text, labels):
    if task == "gsm8k":
        for pat, fl in ((r"####\s*(-?[\d,]*\.?\d+)", 0), (r"answer is[^\d-]*(-?[\d,]*\.?\d+)", re.I), (r"-?\d[\d,]*\.?\d*", 0)):
            m = re.findall(pat, text, fl)
            if m: return number(m[-1])
        return None
    t = text.strip(); first = squash(t.splitlines()[0]) if t else ""
    for l in labels:
        if squash(l) == first: return l
    pos, _, l = max((t.lower().rfind(l.lower()), len(l), l) for l in labels); return l if pos >= 0 else None

def outputs(path):
    """The answer files of one H100 job."""
    with tarfile.open(path) as t: return {m.name: json.load(t.extractfile(m)) for m in t if re.search(r"output/\w+-\d\d\.json$", m.name)}
def graded(task, files, pan, key):
    """One solver on one task: the answer of every version to every question, whether it is right, and its tokens."""
    rows = [files[n] for n in sorted(files) if f"/{task}-" in n]; assert all([r["id"] for r in R] == [q["id"] for q in pan["rows"]] for R in rows); ok = (lambda a, y: a is not None and abs(a - number(y)) < 1e-6) if task == "gsm8k" else (lambda a, y: a == y)
    ans = [[answer(task, r["text"], pan["labels"]) for r in R] for R in rows]; return dict(ans=ans, Y=np.array([[ok(a, y) for a, y in zip(R, key)] for R in ans]).T.astype(float), tok=np.array([[r["inputs"] + r["outputs"] for r in R] for R in rows]).T, q=[q["question"] for q in pan["rows"]], y=key)

def new_models():
    """Study 2: raw H100 answers, graded here. 256 validation and 512 test questions per task."""
    key = json.load(open(RAW / "key.json")); panel = {**json.load(open(RAW / "labels.json")), **json.load(open(RAW / "math.json"))}; out = {}
    for model in ("qwen", "qwen7"):
        for job in ("labels", "math"):
            files = outputs(RAW / f"{model}-{job}/records.tar.gz")
            for task in {re.search(r"output/(\w+)-", n)[1] for n in files}: out[task, model] = graded(task, files, panel[task], key[task])
    return {(t, m): out[t, m] for t in TASKS for m in ("qwen", "qwen7")}

def second_test():
    """Study 8: raw H100 answers of the second test, two other searches and three solvers, graded here. 256 validation and 512 test questions per task."""
    key, panel = (json.load(open(RAW2 / f)) for f in ("key.json", "labels.json")); files = {m: outputs(RAW2 / f"{m}/records.tar.gz") for m in ("qwen", "qwen7", "qwen14")}
    return {(t, m): graded(t, files[m], panel[t], key[t]) for t in ("banking77", "trec") for m in files}

def short_searches():
    """Study 9: 216 short searches on three further tasks, kept as word ids and outcomes. 96 checks and 144 test questions; three solvers share each block of questions."""
    for r in map(json.loads, open(SHORT)):
        for m, bank in r["models"].items(): yield dict(block=r["cell"], task=r["cell"].rsplit("-", 1)[0], solver=m, tokens=r["tokens"], Y=np.stack([bits(b) for _, _, b in bank], 1))

def loops():
    """Study 3: 682 loops on eight 600-question panels, every kept version scored on all 600."""
    pan, R = {}, []
    for l in open(PK / "results/explore_scaling_inputs.jsonl"):
        r = json.loads(l)
        if r["type"] == "panel": pan[r["pid"]] = r
        elif r["type"] == "path":
            v = list(dict.fromkeys(r["history"])); path = [r["history"][0]] + [b for a, b in zip(r["history"], r["history"][1:]) if a != b]
            R.append(dict(run=r["run"], task=r["task"], series=r["series"], solver=r["solver"].replace("-vllm", ""), pid=r["pid"], ids=v, path=path, bits=r["bits"]))
    return pan, R

def pools(smallest=60):
    """Study 4: every version found by any search or loop for the same solver, scored on the same 600 questions. `shipped` holds the version that each run returned."""
    pan, R = loops(); G = collections.defaultdict(dict); gold, end = {}, {}
    for r in R: G[r["solver"], r["task"], r["pid"]]["loop:" + r["run"]] = [(v, r["bits"][v]) for v in r["ids"]]; end["loop:" + r["run"]] = r["path"][-1]
    for p in sorted((SUP / "results/runs").glob("[GRSM]_*.json")):
        r = json.load(open(p)); t = r["args"]["task"]; gold[t] = r.get("gold_ids") or gold[t]; C = [(tag(json.dumps(c["instructions"])), c["gold_bits"]) for c in r["candidates"] if c.get("gold_bits")]
        pid = next(k for k, q in pan.items() if q["ids"] == gold[t])
        if C: G["qwen3.5-4b", t, pid]["search:" + p.stem] = C; end["search:" + p.stem] = tag(json.dumps(r["final_artifact"]))
    for (solver, task, pid), runs in sorted(G.items()):
        col, lib, lists = {}, [], []
        for n in sorted(runs):
            for v, b in runs[n]:
                if v not in col: col[v] = len(lib); lib.append(bits(b))
            lists.append(list(dict.fromkeys(col[v] for v, _ in runs[n])))
        if len(lib) >= smallest: yield dict(solver=solver, task=task, pid=pid, panel=pan[pid], origin=pan[pid]["origin"], lists=lists, shipped=[col.get(end[n]) for n in sorted(runs)], Y=np.stack(lib, 1))
