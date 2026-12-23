"""Checks quoted in the appendix: stricter math grading, leaving out cells or pools, questions that no public run used, and the time the router needs. Writes generated/robust.json."""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from data import *; from policies import *
C = new_models(); K = {}; key = json.load(open(RAW / "key.json"))["gsm8k"]
# strict, as in the frozen plan: the last line must be exactly "#### number"
def strict(text, y):
    m = re.fullmatch(r"####\s*(-?[\d,]*\.?\d+)", text.strip().splitlines()[-1].strip() if text.strip() else ""); return m is not None and abs(number(m[1]) - number(y)) < 1e-6
tot = {k: 0 for k in ("loose.winner", "loose.routing", "mixed.winner", "mixed.routing", "mixed.fixed", "strict.winner", "strict.routing", "strict.fixed")}
for model in ("qwen", "qwen7"):
    with tarfile.open(RAW / f"{model}-math/records.tar.gz") as t: files = {m.name: json.load(t.extractfile(m)) for m in t if re.search(r"output/gsm8k-\d\d\.json$", m.name)}
    S = np.array([[strict(r["text"], y) for r, y in zip(files[n], key)] for n in sorted(files)]).T.astype(float); c_ = C["gsm8k", model]; Y, q = c_["Y"], c_["q"]; P = Panel(*vectors(q[:256], q[256:])); L, X = Router(P, Y[:256]), Router(P, S[:256]); c = np.arange(Y.shape[1])
    for n, r, T in (("loose", L, Y), ("mixed", L, S), ("strict", X, S)):
        tot[f"{n}.winner"] += hits(T[256:], r.winner(c)).sum(); tot[f"{n}.routing"] += hits(T[256:], r.route(c)).sum()
        if n != "loose": tot[f"{n}.fixed"] += hits(T[256:], r.fixed(c)).sum()
K |= {f"math.{k}": [100 * v / 1024] for k, v in tot.items()}; print({k: int(v) for k, v in tot.items()})
c_ = C["banking77", "qwen7"]["Y"][:256].mean(0); K["cell.gap"] = [100 * (c_.max() - c_[0])]
s = np.load(OUT / "s2.npz"); n = list(s["names"]); X = 100 * s["X"].astype(float).mean(3); D = X[:, :, n.index("Version routing")] - X[:, :, n.index("One winner")]; loo = [np.delete(D[:, 5], i).mean() for i in range(6)]; gro = [np.delete(D[:, 5] - D[:, 3], i).mean() for i in range(6)]
K |= {"loo.s2.min": [min(loo)], "loo.s2.max": [max(loo)], "loo.s2.growth.min": [min(gro)], "loo.s2.growth.max": [max(gro)]}
F = json.load(open(OUT / "facts.json")); l8 = [F[k][0] for k in F if re.fullmatch(r"s8\.cell\..*\.lead", k)]; assert len(l8) == 6; l8 = [np.delete(l8, i).mean() for i in range(6)]; K |= {"loo.s8.min": [min(l8)], "loo.s8.max": [max(l8)]}; Z = json.load(open(OUT / "pools.json")); big = [i for i, z in enumerate(Z) if z["N"] > 64]; L = np.array([F[f"pool.{i}.lead"][0] for i in big]); l = [np.delete(L, i).mean() for i in range(len(L))]; K |= {"loo.s4.min": [min(l)], "loo.s4.max": [max(l)]}
g = np.array([Z[i]["pid"][:4] in ("4f99", "e936") for i in big]); K["loo.s4.no_trecA"] = [L[~g].mean()]; K["loo.s4.trecB"] = [L[[Z[i]["pid"][:4] == "e19a" for i in big]].mean()]
ALL = list(pools(65)); use, top, late = [], [], []                        # how many versions routing uses at full size, and how often a version found after the first 32
for g_ in ALL:
    X, _ = vectors(g_["panel"]["tokens"]); Y, N = g_["Y"], g_["Y"].shape[1]; rng = np.random.default_rng(20261222); seqs = [np.array(list(dict.fromkeys(v for j in rng.permutation(len(g_["lists"])) for v in g_["lists"][j]))) for _ in range(10)]
    for f, h in ((slice(0, None, 2), slice(1, None, 2)), (slice(1, None, 2), slice(0, None, 2))):
        r = Router(Panel(X[f], X[h]), Y[f])
        for q in seqs: v = r.route(q); n = np.bincount(v, minlength=N); use.append((n > 0).sum()); top.append(100 * n.max() / 300); late.append(100 * np.isin(v, q[32:]).mean())
K |= {"use.versions": [np.mean(use)], "use.top": [np.mean(top)], "use.late": [np.mean(late)]}; print("versions used", np.array(use).reshape(-1, 20).mean(1).round(1), "top share", np.array(top).reshape(-1, 20).mean(1).round(1), "after 32", np.array(late).reshape(-1, 20).mean(1).round(1))
q = [p for p in ALL if p["Y"].shape[1] == 493][0]; X, _ = vectors(q["panel"]["tokens"]); Y = q["Y"]; t = time.process_time(); p = Panel(X[::2], X[1::2]); r = Router(p, Y[::2]); v = r.route(np.arange(493)); K["time.fit"] = [time.process_time() - t]; print("router with 493 versions and 300 checks, fit, cross-validation and 300 routed questions, CPU seconds:", round(K["time.fit"][0], 2))
# both tests on new solvers without the test questions whose text occurs in the data of any public run
D, norm, used = questions(), lambda s: " ".join(re.findall(r"\w+", s.lower())), {t: set() for t in TASKS}
for p in sorted((SUP / "results/runs").glob("*.json")):
    j = json.load(open(p)); t = (j.get("args") or {}).get("task")
    if t: used[t] |= {norm(D[t][q]["question"]) for k in ("D_ids", "F_ids", "val_ids", "train_ids") for q in (j.get(k) or []) if q in D[t]}
for name, T in (("s2", C), ("s8", second_test())):
    s = np.load(OUT / f"{name}.npz"); n = list(s["names"]); d = 100 * (s["X"][:, 5, n.index("Version routing")].astype(float) - s["X"][:, 5, n.index("One winner")]); cells = list(T); assert s["cells"].tolist() == [f"{t}/{m}" for t, m in cells]; V, tasks = [], list(dict.fromkeys(t for t, _ in cells))
    for t in tasks: m = [i for i, c in enumerate(cells) if c[0] == t]; V.append(d[m].mean(0)[[norm(q) not in used[t] for q in T[cells[m[0]]]["q"][256:]]])
    left, g = sum(map(len, V)), np.random.default_rng(12); b = sum(v[g.integers(len(v), size=(10000, len(v)))].sum(1) for v in V) / left; K |= {f"clean.{name}.total": [512 * len(V)], f"clean.{name}.used": [512 * len(V) - left], f"clean.{name}.left": [left], f"clean.{name}.lead": [sum(v.sum() for v in V) / left, *np.percentile(b, [2.5, 97.5])]}
K = {k: [round(float(x), 6) for x in v] for k, v in K.items()}; json.dump(K, open(OUT / "robust.json", "w"), indent=0); print(json.dumps({k: round(v[0], 2) for k, v in K.items()}, indent=0))
