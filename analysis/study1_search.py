"""Study 1. One search at a time: 21 complete GEPA searches, 294 versions, one solver."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from data import *; from policies import *
import pandas as pd
emb = embeddings(); DEPTHS = (1, 2, 4, 8, 12, 99); X, ODD, rows, lam = [], [], [], []
NAMES = ["One winner", "Version routing", "Fixed penalty", "Nearest neighbors", "Regions", "Version routing, embeddings", "Nearest neighbors, embeddings", "Regions, embeddings", "Original", "Best single version", "Any version", "Shifted", "First word", "Ten neighbors", "Past winners", "As many best"]
for r in searches():
    E = lambda q: np.array([emb[x] for x in q]); V, G = r["V"], r["G"]; w, e = Router(Panel(*vectors(r["vq"], r["gq"]), opening(r["vq"], r["gq"])), V), Router(Panel(E(r["vq"]), E(r["gq"])), V); H, L = [], []
    for d in DEPTHS:
        c = np.arange(min(d, V.shape[1])); ch = [w.winner(c), w.route(c), w.fixed(c), w.neighbors(c), w.regions(c), e.route(c), e.neighbors(c), e.regions(c), np.zeros(600, int), np.full(600, G[:, c].sum(0).argmax()), G[:, c].argmax(1)]
        ch += [np.roll(ch[1], 1), w.lookup(c), w.ten(c), w.route(w.past(c)), w.route(w.top(c, len(w.past(c))))]; H.append([hits(G, x) for x in ch]); L.append(LAMBDAS[w.penalty(c)])
    X.append(H); lam.append(L); c = np.arange(V.shape[1]); ODD.append([G[1::2, G[::2].sum(0).argmax()], hits(G, w.winner(c))[1::2], hits(G, w.route(c))[1::2], hits(G, w.fixed(c))[1::2]])
    rows.append(dict(run=r["run"], task=r["task"], init=r["init"], seed=r["seed"], versions=len(c), **{f"calls{d}": r["calls"][min(d, len(c)) - 1] for d in DEPTHS}))
X, R = np.array(X), pd.DataFrame(rows); np.savez_compressed(OUT / "s1.npz", X=X.astype(np.int8), ODD=np.array(ODD).astype(np.int8), names=NAMES, depths=DEPTHS, lam=np.array(lam)); R.to_csv(OUT / "s1_runs.csv", index=False)
print(pd.DataFrame(100 * X.mean((0, 3)), index=["1", "2", "4", "8", "12", "all"], columns=NAMES).T.round(2).to_string()); print("exit-tested winner, winner, routing, fixed on the other 300:", (100 * np.array(ODD).mean((0, 2))).round(2))
# other optimizers: partly scored GEPA archives and MIPROv2
O, DO = [], {}
for r in optimizers():
    for mode in ("validation", "retest"):
        F, T, t = (r["V"], r["G"], r["tokens"]) if mode == "validation" else (r["G"][::2], r["G"][1::2], r["tokens"][r["n"]::2] + r["tokens"][r["n"] + 1::2])
        q = Router(Panel(*vectors(t[:len(F)], t[len(F):])), F); c = np.arange(F.shape[1]); DO[f"D{len(O)}"] = (hits(T, q.route(c)) - hits(T, q.winner(c))).astype(np.int8); O.append(dict(run=r["run"], group=r["group"], task=r["task"], mode=mode, versions=len(c), winner=hits(T, q.winner(c)).mean(), routing=hits(T, q.route(c)).mean(), fixed=hits(T, q.fixed(c)).mean()))
O = pd.DataFrame(O); O.to_csv(OUT / "s1_optimizers.csv", index=False); np.savez_compressed(OUT / "s1_opt.npz", **DO); print((100 * O.groupby(["group", "mode"])[["winner", "routing", "fixed"]].mean()).round(2).assign(runs=O.groupby(["group", "mode"]).size()).to_string())
