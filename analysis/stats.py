"""All numbers used in the paper. Reads generated/s*.npz|csv|json, writes generated/facts.json: key -> [value] or [value, low, high].

Intervals are 95% paired bootstrap intervals (10,000 draws). Questions are resampled within their panel, with one draw shared by every search, solver and pool that
answers the same questions; searches (study 1) and loops (study 3) are resampled as well, within task.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from data import *; from boot import cluster
import pandas as pd
B, rng, F = 10000, np.random.default_rng(20261222), {}
draw = lambda n, g=rng: g.multinomial(n, np.full(n, 1 / n), size=B).astype(np.float32) / n
def put(k, v, b=None): v = round(float(v), 6); F[k] = [float(v)] if b is None else [float(v), *np.percentile(b, [2.5, 97.5]).tolist()]
slug = lambda s: s.lower().replace(",", "").replace(" ", "_")

# study 1: 21 searches
s = np.load(OUT / "s1.npz"); X, names = 100 * s["X"].astype(np.float32), [slug(n) for n in s["names"]]; R = pd.read_csv(OUT / "s1_runs.csv"); task = R.task.values; DEP = ("1", "2", "4", "8", "12", "all"); ix = {n: i for i, n in enumerate(names)}
WQ = {t: draw(600) for t in TASKS}; WR = np.zeros((B, len(R)), np.float32)
for t in TASKS: m = np.flatnonzero(task == t); WR[:, m] = rng.multinomial(len(m), np.full(len(m), 1 / len(m)), size=B)
def b1(D, keep=None):
    keep = np.arange(len(R)) if keep is None else keep; out = np.zeros(B)
    for t in TASKS:
        m = [i for i in keep if task[i] == t]
        if m: out += ((WQ[t] @ D[m].T) * WR[:, m]).sum(1)
    return out / len(keep)
w, r = ix["one_winner"], ix["version_routing"]
for d, dn in enumerate(DEP):
    for n, i in ix.items():
        put(f"s1.{n}.{dn}", X[:, d, i].mean()); 
        if i != w and (dn in ("4", "8", "all") or i == r): D = X[:, d, i] - X[:, d, w]; put(f"s1.{n}.lead.{dn}", D.mean(), b1(D))
    put(f"s1.calls.{dn}", R[f"calls{99 if dn == 'all' else dn}"].sum())
for n, i in ix.items():
    if i != w: D = (X[:, 5, i] - X[:, 5, w]) - (X[:, 3, i] - X[:, 3, w]); put(f"s1.{n}.growth", D.mean(), b1(D))
for t in TASKS:
    m = np.flatnonzero(task == t); D = X[:, 5, r] - X[:, 5, w]; put(f"s1.task.{t}.lead", D[m].mean(), b1(D, m)); put(f"s1.task.{t}.one_winner", X[m][:, 5, w].mean()); put(f"s1.task.{t}.version_routing", X[m][:, 5, r].mean()); put(f"s1.task.{t}.searches", len(m))
D = X[:, 3, r] - X[:, 5, w]; put("s1.eight_vs_all", D.mean(), b1(D)); D = X[:, 5, r] - X[:, 5, ix["best_single_version"]]; put("s1.vs_best_single", D.mean(), b1(D)); [put(f"s1.vs_{n}", (X[:, 5, r] - X[:, 5, ix[n]]).mean(), b1(X[:, 5, r] - X[:, 5, ix[n]])) for n in ("past_winners", "as_many_best")]; D = X[:, 5, w] - X[:, 3, w]; put("s1.one_winner.gain8", D.mean(), b1(D)); D = X[:, 5, r] - X[:, 3, r]; put("s1.version_routing.gain8", D.mean(), b1(D))
A = X[:, 5].mean(2); put("s1.below.one_winner", (A[:, w] < A[:, ix["original"]]).sum()); put("s1.below.version_routing", (A[:, r] < A[:, ix["original"]]).sum()); put("s1.better", (A[:, r] > A[:, w]).sum()); put("s1.worse", (A[:, r] < A[:, w]).sum()); put("s1.searches", len(R)); put("s1.versions", R.versions.sum())
O = 100 * s["ODD"].astype(np.float32); D = O[:, 2] - O[:, 0]; WO = {t: draw(300) for t in TASKS}; put("s1.exit.tested", O[:, 0].mean()); put("s1.exit.routing", O[:, 2].mean()); put("s1.exit.winner", O[:, 1].mean()); put("s1.exit.diff", D.mean(), sum(((WO[t] @ D[task == t].T) * WR[:, task == t]).sum(1) for t in TASKS) / len(R)); put("s1.exit.checks", 300 * R.versions.sum())
Q = pd.read_csv(OUT / "s1_optimizers.csv"); DO = np.load(OUT / "s1_opt.npz")
for (g, m), q in Q.groupby(["group", "mode"]):
    d = 100 * (q.routing - q.winner).values; k = f"opt.{g}.{m}"; put(f"{k}.runs", len(q)); put(f"{k}.one_winner", 100 * q.winner.mean()); put(f"{k}.version_routing", 100 * q.routing.mean()); put(f"{k}.versions", q.versions.mean()); rng.integers(len(d), size=(B, len(d)))      # unused, keeps the random stream of the intervals below
    put(f"{k}.lead", d.mean(), cluster([100 * DO[f"D{i}"].astype(np.float32) for i in q.index], 1, q.task.values, q.task.values))

# studies 2 and 8: new solvers, 512 new questions per task
def solver_test(p, W):
    s = np.load(OUT / f"{p}.npz"); X, cells, names = 100 * s["X"].astype(np.float32), list(s["cells"]), [slug(n) for n in s["names"]]; ix = {n: i for i, n in enumerate(names)}; ct = [c.split("/")[0] for c in cells]; b2 = lambda D, m=range(len(cells)): sum(W[ct[i]] @ D[i] for i in m) / len(m); w, r = ix["one_winner"], ix["version_routing"]
    for d, dn in enumerate(DEP):
        for n, i in ix.items():
            put(f"{p}.{n}.{dn}", X[:, d, i].mean())
            if i != w and (dn in ("4", "8", "all") or i == r): D = X[:, d, i] - X[:, d, w]; put(f"{p}.{n}.lead.{dn}", D.mean(), b2(D))
    for n, i in ix.items():
        put(f"{p}.{n}.tokens", s["tok"][:, 5, i].sum())
        if i != w: D = (X[:, 5, i] - X[:, 5, w]) - (X[:, 3, i] - X[:, 3, w]); put(f"{p}.{n}.growth", D.mean(), b2(D))
    D = X[:, 5, r] - X[:, 5, w]
    for i, c in enumerate(cells):
        k = c.replace("/", "."); put(f"{p}.cell.{k}.lead", D[i].mean(), W[ct[i]] @ D[i]); put(f"{p}.cell.{k}.tokens", 100 * (s["tok"][i, 5, r] / s["tok"][i, 5, w] - 1))
        for n in ("original", "one_winner", "version_routing", "fixed_penalty", "best_single_version", "vote", "nearest_neighbors_embeddings"): put(f"{p}.cell.{k}.{n}", X[i, 5, ix[n]].mean())
    for n in ("vote", "best_single_version", "original", "past_winners", "as_many_best"): D = X[:, 5, r] - X[:, 5, ix[n]]; put(f"{p}.vs_{n}", D.mean(), b2(D))
    for n in ("one_winner", "version_routing"): D = X[:, 5, ix[n]] - X[:, 3, ix[n]]; put(f"{p}.{n}.gain8", D.mean(), b2(D))
    return s, X, cells, ix, ct, b2
s, X, cells, ix, ct, b2 = solver_test("s2", {t: draw(512) for t in TASKS}); w, r = ix["one_winner"], ix["version_routing"]
D = X[:, 5, r] - X[:, 5, w]; C, M = [i for i in range(6) if ct[i] != "gsm8k"], [i for i in range(6) if ct[i] == "gsm8k"]; put("s2.class.lead", D[C].mean(), b2(D, C)); put("s2.math.lead", D[M].mean(), b2(D, M)); f = X[:, 5, ix["fixed_penalty"]] - X[:, 5, w]; put("s2.class.fixed", f[C].mean(), b2(f, C)); put("s2.math.fixed", f[M].mean(), b2(f, M))
put("s2.answers", 70656)
g8 = np.random.default_rng(8); s, X, cells, ix, ct, b2 = solver_test("s8", {t: draw(512, g8) for t in ("banking77", "trec")}); D = X[:, 5, r] - X[:, 5, w]; V = X[:, 5, r] - X[:, 5, ix["best_single_version"]]      # its own random stream
for g in ("qwen", "qwen7", "qwen14", "banking77", "trec"): m = [i for i, c in enumerate(cells) if g in c.split("/")]; put(f"s8.{g}.lead", D[m].mean(), b2(D, m)); put(f"s8.{g}.vs_best", V[m].mean(), b2(V, m))
f = 100 * s["four"].astype(np.float32); put("s8.four.complement", f[:, 0].mean()); put("s8.four.scores", f[:, 1].mean()); put("s8.four.diff", (f[:, 0] - f[:, 1]).mean(), b2(f[:, 0] - f[:, 1])); put("s8.one_winner.gain4", (X[:, 5, w] - X[:, 2, w]).mean(), b2(X[:, 5, w] - X[:, 2, w])); put("s8.ahead", (D.mean(1) > 1e-9).sum()); put("s8.level", (np.abs(D.mean(1)) < 1e-9).sum())
put("s8.answers", 73728); put("solvers.answers", 70656 + 73728)

# study 3: 682 loops
pan, R3 = loops(); same = {k: tag(json.dumps(p["ids"])) for k, p in pan.items()}; H = np.load(OUT / "s3.npz")["H"].astype(np.float32) * 100; M = pd.read_csv(OUT / "s3_runs.csv"); E = pd.read_csv(OUT / "s3_edits.csv"); W3 = {h: draw(300) for h in sorted(set(same.values()))}
def b3(D, keep):
    num = np.zeros(B)
    for (_, _), g in M[keep].groupby(["task", "series"]):
        ii = g.index.values; wr = rng.multinomial(len(ii), np.full(len(ii), 1 / len(ii)), size=B).astype(np.float32)
        for p in g.pid.unique(): c = np.flatnonzero(g.pid.values == p); num += ((W3[same[p]] @ D[ii[c]].T) * wr[:, c]).sum(1)
    return num / keep.sum()
two = (M.versions >= 2).values; put("s3.loops", len(M)); put("s3.loops2", two.sum()); put("s3.versions", M.versions.sum())
Z = H[two].mean(2) if H.ndim == 3 else H[two].mean(3); put("s3.ahead", (Z[:, -1, 2] > Z[:, -1, 1]).sum()); put("s3.behind", (Z[:, -1, 2] < Z[:, -1, 1]).sum())
for j, n in enumerate(("last", "winner", "routing")): put(f"s3.below.{n}", (Z[:, -1, j] < Z[:, 0, 0]).sum())      # loops that end below their first version
for g, keep in (("all", two), ("class", two & (M.task != "gsm8k").values), ("math", two & (M.task == "gsm8k").values)):
    put(f"s3.{g}.loops", keep.sum())
    for k in range(8):
        for j, n in enumerate(("last", "winner", "routing", "fixed", "any")): put(f"s3.{g}.{n}.{k + 1}", H[keep][:, k, j].mean())
    for k in (1, 7): D = H[:, k, 2] - H[:, k, 1]; put(f"s3.{g}.lead.{k + 1}", D[keep].mean(), b3(D, keep))
    D = (H[:, 7, 2] - H[:, 7, 1]) - (H[:, 1, 2] - H[:, 1, 1]); put(f"s3.{g}.growth", D[keep].mean(), b3(D, keep))
G = E[E.series != "gated"]; put("edits.loops", G.run.nunique()); put("edits.total", len(G))
def edit(tagname, G, K):
    for k in range(1, K + 1):
        g = G[G.k == k]; n = len(g); j = rng.integers(n, size=(4000, n)); put(f"{tagname}.{k}.loops", n)
        for c in ("repairs", "breaks", "gain"): put(f"{tagname}.{k}.{c}", g[c].mean())
edit("edits", G, 8); edit("edits4", G[G.edits >= 4], 4); put("edits4.loops", G[G.edits >= 4].run.nunique())
late = G[G.k >= 5]; j = rng.integers(len(late), size=(4000, len(late))); put("edits.late.n", len(late)); [put(f"edits.late.{c}", late[c].mean()) for c in ("repairs", "breaks")]
L3 = [(r, np.diff(np.stack([bits(r["bits"][v]) for v in r["path"]]), axis=0)) for r in R3 if r["series"] != "gated" and len(r["path"]) > 1]; assert len(L3) == G.run.nunique() and sum(len(d) for _, d in L3) == len(G)
put("edits.late.gain", late.gain.mean(), cluster([100 * d[4:].sum(0) for _, d in L3], [[len(d[4:])] for _, d in L3], [r["task"] + r["series"] for r, _ in L3], [same[r["pid"]] for r, _ in L3]))

# study 4: pools of versions from many searches
Z = json.load(open(OUT / "s4.json")); N4 = np.load(OUT / "s4.npz"); W4 = {h: draw(600) for h in sorted({z["ids"] for z in Z})}; A = [100 * N4[f"A{i}"] for i in range(len(Z))]; big = [i for i, z in enumerate(Z) if z["N"] > 64]; NAMES = ("winner", "routing", "fixed", "best", "past", "many"); GRID = (1, 2, 4, 8, 16, 32, 64)
at = lambda i, k: A[i][Z[i]["ks"].index(k) if k != "all" else -1]; mean = lambda I, f: np.mean([f(i).mean() for i in I]); b4 = lambda I, f: np.mean([W4[Z[i]["ids"]] @ f(i).astype(np.float32) for i in I], 0)
put("s4.pools", len(big)); put("s4.pools_all", len(Z)); put("s4.versions", sum(Z[i]["N"] for i in big)); put("s4.min", min(Z[i]["N"] for i in big)); put("s4.max", max(Z[i]["N"] for i in big)); put("s4.searches", sum(Z[i]["searches"] for i in big))
sets = {"all": big, "all15": list(range(len(Z))), "class": [i for i in big if Z[i]["task"] != "gsm8k"], "math": [i for i in big if Z[i]["task"] == "gsm8k"], "qwen25": [i for i in big if "2.5" in Z[i]["solver"]], "qwen35": [i for i in big if "3.5" in Z[i]["solver"]], "trec": [i for i in big if Z[i]["task"] == "trec"], "banking77": [i for i in big if Z[i]["task"] == "banking77"]}
for g, I in sets.items():
    put(f"s4.{g}.pools", len(I)); put(f"s4.{g}.pos", sum((at(i, "all")[1] - at(i, "all")[0]).mean() > 1e-9 for i in I))
    for k in ([*GRID, "all"] if g != "all15" else ["all"]):
        for j, n in enumerate(NAMES): f = lambda i: at(i, k)[j]; put(f"s4.{g}.{n}.{k}", mean(I, f), b4(I, f))
        for n, j in (("lead", 1), ("lead_fixed", 2), ("lead_past", 4), ("lead_many", 5)): f = lambda i: at(i, k)[j] - at(i, k)[0]; put(f"s4.{g}.{n}.{k}", mean(I, f), b4(I, f))
        for n, j in (("over_past", 4), ("over_many", 5)): f = lambda i: at(i, k)[1] - at(i, k)[j]; put(f"s4.{g}.{n}.{k}", mean(I, f), b4(I, f))
        put(f"s4.{g}.past_count.{k}", np.mean([Z[i]["past"][Z[i]["ks"].index(k) if k != "all" else -1] for i in I]))
    if g != "all15":
        for a in (8, 32, 64):
            for n, j in (("winner", 0), ("routing", 1)): f = lambda i: at(i, "all")[j] - at(i, a)[j]; put(f"s4.{g}.{n}.gain{a}", mean(I, f), b4(I, f))
            f = lambda i: (at(i, "all")[1] - at(i, "all")[0]) - (at(i, a)[1] - at(i, a)[0]); put(f"s4.{g}.growth{a}", mean(I, f), b4(I, f))
        for a in (8, 16, 32): f = lambda i: at(i, a)[1] - at(i, "all")[0]; put(f"s4.{g}.routing{a}_vs_winner_all", mean(I, f), b4(I, f))
        f = lambda i: at(i, "all")[1] - at(i, "all")[3]; put(f"s4.{g}.vs_best", mean(I, f), b4(I, f))
peak = lambda i: A[i][:, 0].mean(1).max(); put("s4.ceiling32", sum(at(i, 32)[1].mean() > peak(i) + 1e-9 for i in big)); put("s4.ceiling64", sum(at(i, 64)[1].mean() > peak(i) + 1e-9 for i in big)); put("s4.within32", sum(max(at(i, k)[1].mean() for k in GRID if k <= 32) > at(i, "all")[0].mean() + 1e-9 for i in big)); put("s4.above_best", sum(at(i, "all")[1].mean() >= at(i, "all")[3].mean() - 1e-9 for i in big))
put("s4.ceiling32_max_versions", max(Z[i]["N"] for i in big if at(i, 32)[1].mean() > peak(i) + 1e-9)); put("s4.ahead8", sum((at(i, 8)[1] - at(i, 8)[0]).mean() > 0 for i in big)); put("s4.ahead64", sum((at(i, 64)[1] - at(i, 64)[0]).mean() > 0 for i in big))
for i, z in enumerate(Z):
    k = f"pool.{i}"; put(f"{k}.N", z["N"]); put(f"{k}.searches", z["searches"]); d = (at(i, "all")[1] - at(i, "all")[0]).astype(np.float32); put(f"{k}.lead", d.mean(), W4[z["ids"]] @ d); d = (at(i, "all")[2] - at(i, "all")[0]).astype(np.float32); put(f"{k}.lead_fixed", d.mean(), W4[z["ids"]] @ d); put(f"{k}.peak", peak(i))
    for a in (8, 32, "all"):
        if a == "all" or a in z["ks"]: [put(f"{k}.{n}.{a}", at(i, a)[j].mean()) for j, n in enumerate(NAMES)]
# fewer checks per version (study 7), other routers (study 6), and how many versions one winner needs to match routing
S7 = np.load(OUT / "s7.npz"); assert [Z[i]["pid"] for i in big] == S7["pid"].tolist() and [Z[i]["solver"] for i in big] == S7["solver"].tolist(); A7 = {i: 100 * S7["A"][j] for j, i in enumerate(big)}
for a, m in enumerate((25, 50, 100, 200, 300)):
    for c, k in enumerate((2, 4, 8, 16, 32, 64, "all")): f = lambda i: A7[i][a, c, 1] - A7[i][a, c, 0]; put(f"few.{m}.{k}", mean(big, f), b4(big, f))
    put(f"few.{m}.pos", sum((A7[i][a, 6, 1] - A7[i][a, 6, 0]).mean() > 0 for i in big))
S6 = np.load(OUT / "s6.npz"); assert [z["pid"] for z in Z] == S6["pid"].tolist() and [z["solver"] for z in Z] == S6["solver"].tolist(); N6 = [slug(n) for n in S6["names"]]; A6 = 100 * S6["A"]
for j, n in enumerate(N6):
    for c, k in enumerate((8, 32, "all")): put(f"s6.{n}.{k}", mean(big, lambda i: A6[i, c, j]))
    if j:
        f = lambda i: A6[i, 2, j] - A6[i, 2, 0]; put(f"s6.{n}.lead.all", mean(big, f), b4(big, f)); f = lambda i: A6[i, 2, 1] - A6[i, 2, j]; put(f"s6.{n}.behind", mean(big, f), b4(big, f)); put(f"s6.{n}.pos", sum((A6[i, 2, j] - A6[i, 2, 0]).mean() > 1e-9 for i in big))
        for i in range(len(Z)): put(f"pool.{i}.lead.{n}", (A6[i, 2, j] - A6[i, 2, 0]).mean())
f = lambda i: at(i, 1)[0] - at(i, "all")[0]; put("s4.all.original.lead", mean(big, f), b4(big, f)); f = lambda i: at(i, "all")[3] - at(i, "all")[0]; put("s4.all.best.lead", mean(big, f), b4(big, f))
low15 = [i for i in big if "1.5b" in Z[i]["solver"] and Z[i]["task"] != "gsm8k"]; others6 = [i for i in big if i not in low15]; f = lambda i: at(i, "all")[1] - at(i, "all")[0]; put("s4.low15.pools", len(low15)); put("s4.low15.share", 100 * len(low15) * mean(low15, f) / (len(big) * mean(big, f))); put("s4.others6.pools", len(others6)); put("s4.others6.lead", mean(others6, f), b4(others6, f))      # uses the weights drawn above, so no older number moves
FINE = [k for k in Z[big[0]]["ks"] if k <= 64]; lg = np.log2(FINE); need = lambda y, t: np.nan if t > y.max() else (lambda j: lg[0] if j == 0 else lg[j - 1] + (t - y[j - 1]) / (y[j] - y[j - 1]) * (lg[j] - lg[j - 1]))(int(np.argmax(y >= t)))
cur = lambda j: np.array([mean(big, lambda i: at(i, k)[j]) for k in FINE]); wc, rc = cur(0), cur(1); wb, rb = (np.stack([b4(big, lambda i: at(i, k)[j]) for k in FINE], 1) for j in (0, 1)); top, tb = F["s4.all.winner.all"][0], b4(big, lambda i: at(i, "all")[0])
for k in (2, 4, 8, 16):
    a = FINE.index(k); v = need(wc, rc[a]); u = np.array([need(y, t) for y, t in zip(wb, rb[:, a])]); put(f"match.{k}.never", 100 * np.mean(rb[:, a] > np.maximum(tb, wb.max(1))))
    if not np.isnan(v): F[f"match.{k}"] = [2 ** v, *(2 ** np.nanpercentile(np.where(np.isnan(u), 99, u), [2.5, 97.5])).tolist()]
sm = [Z[i]["N"] for i in range(len(Z)) if i not in big]; put("s4.small.min", min(sm)); put("s4.small.max", max(sm)); put("s4.mean_size", np.mean([Z[i]["N"] for i in big])); put("s4.all.routing16_minus_top", rc[FINE.index(16)] - top, rb[:, FINE.index(16)] - tb)
TY = [i for i in big if f"T{i}" in N4]; T = {i: 100 * N4[f"T{i}"].astype(np.float32) for i in TY}; put("types.pools", len(TY)); f = lambda i: T[i][0] - T[i][1]; put("types.oracle", mean(TY, f), b4(TY, f)); f = lambda i: at(i, "all")[1] - at(i, "all")[0]; put("types.routing", mean(TY, f), b4(TY, f)); put("types.share", 100 * F["types.routing"][0] / F["types.oracle"][0]); o = np.array([(T[i][0] - T[i][1]).mean() for i in TY]); q = np.array([(at(i, "all")[1] - at(i, "all")[0]).mean() for i in TY]); put("types.corr", np.corrcoef(o, q)[0, 1])
for i in TY: put(f"pool.{i}.types", (T[i][0] - T[i][1]).mean()); put(f"pool.{i}.types_acc", T[i][0].mean())
for i in big:
    b = N4[f"B{i}"]; g = Z[i]["ks"]; [put(f"pool.{i}.orders{a}", 100 * (b[:, g.index(a), 1] > b[:, g.index(a), 0]).mean()) for a in (8, 32, 64)]
# questions whose text also appears among the checks of the other half or in any search's own data
D = questions(); norm = lambda s: " ".join(re.findall(r"\w+", s.lower())); used = {t: set() for t in TASKS}; runs = 0
for p in sorted((SUP / "results/runs").glob("*.json")):
    j = json.load(open(p)); t = (j.get("args") or {}).get("task")
    if t: runs += 1; used[t] |= {norm(D[t][q]["question"]) for k in ("D_ids", "F_ids", "val_ids", "train_ids") for q in (j.get(k) or []) if q in D[t]}
clean = {}
for k, p in pan.items(): t = [norm(D[p["task"]][q]["question"]) for q in p["ids"]]; a, b = set(t[::2]), set(t[1::2]); clean[k] = np.array([x not in used[p["task"]] and x not in (b if i % 2 == 0 else a) for i, x in enumerate(t)])
f = lambda i: (at(i, "all")[1] - at(i, "all")[0])[clean[Z[i]["pid"]]]; put("s4.clean.lead", mean(big, f)); put("s4.clean.dropped", sum((~clean[Z[i]["pid"]]).sum() for i in big)); put("s4.clean.total", 600 * len(big)); put("s4.clean.share", 100 * F["s4.clean.dropped"][0] / F["s4.clean.total"][0])

# what the versions add that were never the best
put("s4.over_past.ahead", sum((at(i, "all")[1] - at(i, "all")[4]).mean() > 1e-9 for i in big)); [put(f"s4.over_past.share{n}", 100 * F[f"s4.all.over_past.{k}"][0] / F[f"s4.all.lead.{k}"][0]) for n, k in (("", "all"), ("4", 4), ("8", 8), ("16", 16))]; [put(f"{s}.never_share", 100 * (1 - F[f"{s}.past_winners.lead.all"][0] / F[f"{s}.version_routing.lead.all"][0])) for s in ("s1", "s2", "s8")]; F["s8.tokens.saving"] = [100 * (1 - F["s8.version_routing.tokens"][0] / F["s8.one_winner.tokens"][0])]
# study 9: 216 short searches, whole blocks of questions resampled within a task, one draw for the three solvers
s9 = np.load(OUT / "s9.npz"); D9 = 100 * (s9["D"][:, 1].astype(float) - s9["D"][:, 0]).sum(1); g9 = np.random.default_rng(9); T9 = sorted(set(s9["task"].tolist())); S9 = {t: np.array([D9[s9["block"] == b].sum() for b in sorted(set(s9["block"][s9["task"] == t].tolist()))]) for t in T9}; put("s9.lead", D9.sum() / s9["D"][:, 0].size, sum(S9[t][g9.integers(len(S9[t]), size=(B, len(S9[t])))].sum(1) for t in T9) / s9["D"][:, 0].size); put("s9.searches", len(D9)); put("s9.versions", s9["N"].mean()); put("s9.back", s9["inf"].sum()); put("s9.one_winner", 100 * s9["D"][:, 0].mean()); put("s9.version_routing", 100 * s9["D"][:, 1].mean())

# derived quantities quoted in the text
F["s1.calls.saving8"] = [100 * (1 - F["s1.calls.8"][0] / F["s1.calls.all"][0])]; F["s2.vote.ratio"] = [F["s2.vote.tokens"][0] / F["s2.version_routing.tokens"][0]]; F["s2.tokens.saving"] = [100 * (1 - F["s2.version_routing.tokens"][0] / F["s2.one_winner.tokens"][0])]; F["s2.tokens.fixed"] = [100 * (F["s2.fixed_penalty.tokens"][0] / F["s2.one_winner.tokens"][0] - 1)]
F["s4.max_lead"] = [max(F[f"pool.{i}.lead"][0] for i in big)]; F["s4.min_lead"] = [min(F[f"pool.{i}.lead"][0] for i in big)]; F["s4.vs_best_neg"] = [-F["s4.qwen35.vs_best"][0]]
LS = (1, 2, 4, 8, 16, 32, np.inf); put("s4.math.inf", 100 * np.mean([Z[i]["lam"][-1][-1] / sum(Z[i]["lam"][-1]) for i in sets["math"]])); put("s4.class.inf", 100 * np.mean([Z[i]["lam"][-1][-1] / sum(Z[i]["lam"][-1]) for i in sets["class"]]))
TT = np.mean([[np.mean([h["winner"][t][1] for h in Z[i]["heat"] if t in h["winner"]]) for t in ("DESC", "ENTY", "HUM", "LOC", "NUM", "ABBR")] for i in TY], 0); put("types.eff", 1 / ((TT / TT.sum()) ** 2).sum())
heat = {}
for i in TY:
    for row in ("winner", "DESC", "ENTY", "HUM", "LOC", "NUM"):
        for t in ("DESC", "ENTY", "HUM", "LOC", "NUM"):
            a = [h[row][t] for h in Z[i]["heat"] if row in h and t in h[row]]; heat.setdefault((row, t), []).append(100 * sum(x * n for x, n in a) / sum(n for _, n in a))
for (row, t), v in heat.items(): put(f"heat.{row}.{t}", np.mean(v))
put("heat.diag", np.mean([F[f"heat.{t}.{t}"][0] - F[f"heat.winner.{t}"][0] for t in ("DESC", "ENTY", "HUM", "LOC", "NUM")])); put("heat.off", np.mean([F[f"heat.{u}.{t}"][0] - F[f"heat.winner.{t}"][0] for t in ("DESC", "ENTY", "HUM", "LOC", "NUM") for u in ("DESC", "ENTY", "HUM", "LOC", "NUM") if u != t]))
e = next(i for i in TY if Z[i]["solver"] == "qwen2.5-7b" and Z[i]["pid"].startswith("e19a")); h = Z[e]["heat"][0]
for n, row, t in (("entity.spec", "ENTY", "ENTY"), ("entity.winner", "winner", "ENTY"), ("descr.spec", "ENTY", "DESC"), ("descr.winner", "winner", "DESC"), ("person.spec", "HUM", "HUM"), ("person.winner", "winner", "HUM")): put(f"ex.{n}", 100 * h[row][t][0])
put("s3.per_loop", M.versions.mean()); put("s1.per_search", R.versions.mean()); put("types.corr2", 100 * F["types.corr"][0] ** 2)
json.dump({f"{i}": {f"{r}|{t}": heat[r, t][j] for r, t in heat} for j, i in enumerate(TY)}, open(OUT / "heat.json", "w"))
# study 5: a classifier without a language model
C5 = pd.read_csv(OUT / "s5.csv")
for (st, t), g in C5.groupby(["study", "task"]): put(f"clf.{st}.{t}", 100 * g.correct.sum() / g.total.sum())
for n, g in C5[C5.study == "panel"].groupby("name"): put(f"clf.panel.{n}", 100 * g.correct.sum() / g.total.sum())
for i in big:
    if Z[i]["task"] != "gsm8k": put(f"pool.{i}.clf", F[f"clf.panel.{Z[i]['pid']}"][0])
json.dump(F, open(OUT / "facts.json", "w"), indent=0); json.dump([{k: z[k] for k in ("solver", "task", "pid", "origin", "searches", "N")} for z in Z], open(OUT / "pools.json", "w"))
if __name__ == "__main__":
    fm = lambda k: f"{F[k][0]:.2f}" + (f" [{F[k][1]:.2f}, {F[k][2]:.2f}]" if len(F[k]) == 3 else "")
    for k in F:
        if re.match(r"s4\.(all|all15|class|math|qwen25|qwen35|trec|banking77)\.(lead|gain|growth|winner|routing|routing\d+_vs_winner_all|vs_best|pos|pools)", k) and not re.search(r"\.(1|2|4|16)$", k): print(k, fm(k))
    for k in F:
        if re.match(r"(s4\.(ceil|with|above|ahead|clean|pools|versions|min|max|searches|mean_size)|types|pool\.\d+\.(lead|types|N|clf|peak)|s1\.(version_routing|below|better|worse|eight|vs|task|exit|one_winner\.gain|fixed_penalty)|s2\.(version_routing|class|math|cell.*lead|vs|one_winner\.(gain|tok)|vote\.(lead|tok)|fixed)|s8\.(version_routing|qwen|trec|banking77|four|ahead|level|vs|one_winner\.(gain|tok)|vote\.(lead|tok)|fixed|cell.*lead)|s9|s4\.over|s3\.(all|class|math)\.(lead|growth|loops)|s3\.(loops|versions|ahead|behind|below)|edits|clf|opt|few|s6|match)", k): print(k, fm(k))
