"""Study 4. Versions accumulated across many searches: same solver, same 600 questions, up to 493 versions, no new model call.

Searches arrive in random order (100 orders) and keep their own version order. Both rules use the same 300 checks per version and are scored on the other 300 questions, then the halves swap.
"""
import sys
from multiprocessing import Pool
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from data import *; from policies import *
import pandas as pd
KS_, ORDERS, NAMES = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384), 100, ["One winner", "Version routing", "Fixed penalty", "Best single version", "Past winners", "As many best"]; HALF = ((slice(0, None, 2), slice(1, None, 2)), (slice(1, None, 2), slice(0, None, 2)))
def run(g):
    X, _ = vectors(g["panel"]["tokens"]); Y, N = g["Y"], g["Y"].shape[1]; ks = [k for k in KS_ if k < N] + [N]; A = np.zeros((len(ks), 6, 600)); past = np.zeros(len(ks)); lam = np.zeros((len(ks), len(LAMBDAS))); D = questions()[g["task"]]
    rng = np.random.default_rng(20261222); seqs = [np.array(list(dict.fromkeys(v for j in rng.permutation(len(g["lists"])) for v in g["lists"][j]))) for _ in range(ORDERS)]; typ = np.zeros((2, 600)); heat = []; B = np.zeros((ORDERS, len(ks), 2))
    lab = np.array([D[i]["answer"].split(":")[0] for i in g["panel"]["ids"]]) if g["task"] == "trec" else None
    for f, s in HALF:
        w, T = Router(Panel(X[f], X[s]), Y[f]), Y[s]
        for o, q in enumerate(seqs):
            for i, k in enumerate(ks):
                c = q[:k]; l = w.penalty(c); lam[i, l] += 1; p = w.past(c); past[i] += len(p) / (2 * ORDERS); A[i][:, s] += np.stack([hits(T, w.winner(c)), hits(T, w.use(c, l)), hits(T, w.fixed(c)), T[:, c[T[:, c].sum(0).argmax()]], hits(T, w.route(p)), hits(T, w.route(w.top(c, len(p))))]); B[o, i] += hits(T, w.winner(c)).mean() / 2, hits(T, w.use(c, l)).mean() / 2
        if lab is not None:                      # diagnostic: the best version for the question's true type
            F, mu = Y[f], Y[f].mean(0); pick = {t: best((F[lab[f] == t].sum(0) + 10 * mu) / ((lab[f] == t).sum() + 10)) for t in set(lab)}; typ[0, s] = hits(T, np.array([pick[t] for t in lab[s]])); typ[1, s] = T[:, best(mu)]
            heat.append({"winner": {t: (float(T[lab[s] == t, best(mu)].mean()), int((lab[s] == t).sum())) for t in pick}, **{u: {t: (float(T[lab[s] == t, pick[u]].mean()), int((lab[s] == t).sum())) for t in pick} for u in pick}})
    return dict(B=B, solver=g["solver"], task=g["task"], pid=g["pid"], origin=g["origin"], searches=len(g["lists"]), N=N, ks=ks, A=(A / ORDERS).astype(np.float32), past=past, lam=lam, typ=typ if lab is not None else None, heat=heat, ids=tag(json.dumps(g["panel"]["ids"])))
if __name__ == "__main__":
    with Pool(4) as p: Z = p.map(run, list(pools(30)), chunksize=1)
    np.savez_compressed(OUT / "s4.npz", **{f"A{i}": z["A"] for i, z in enumerate(Z)}, **{f"B{i}": z["B"] for i, z in enumerate(Z)}, **{f"T{i}": z["typ"] for i, z in enumerate(Z) if z["typ"] is not None}); json.dump([{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in z.items() if k not in ("A", "B", "typ")} for z in Z], open(OUT / "s4.json", "w"))
    for z in Z:
        print(f"\n{z['solver']} {z['task']} {z['pid'][:4]} {z['origin']}: {z['searches']} searches, {z['N']} versions"); print("               ", *(f"{k:6d}" for k in z["ks"]))
        for i, n in enumerate(NAMES): print(f"  {n:20s}"[:17], *(f"{100 * v:6.2f}" for v in z["A"][:, i].mean(1)))
        if z["typ"] is not None: print(f"  best version per true type {100 * z['typ'][0].mean():.2f}")
        print("  orders with routing ahead", {k: float((z["B"][:, i, 1] > z["B"][:, i, 0]).mean().round(2)) for i, k in enumerate(z["ks"]) if k in (8, 64)})
    print("same questions, same order:", {z["pid"][:4]: z["ids"] for z in Z})
