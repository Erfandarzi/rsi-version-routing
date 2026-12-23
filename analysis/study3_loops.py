"""Study 3. What each kept edit repairs and breaks, and routing after each kept edit, in 682 self-improvement loops."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from data import *; from policies import *
import pandas as pd
pan, R = loops(); P = {}
for k, p in pan.items(): X, _ = vectors(p["tokens"]); P[k] = Panel(X[::2], X[1::2])
KM = 11; H = np.full((len(R), KM, 5, 300), -1, np.int8); M, E = [], []
for i, r in enumerate(R):
    Y = np.stack([bits(r["bits"][v]) for v in r["ids"]], 1); w, T = Router(P[r["pid"]], Y[::2]), Y[1::2]
    for k in range(KM):
        c = np.arange(min(k + 1, Y.shape[1])); H[i, k] = T[:, c[-1]], hits(T, w.winner(c)), hits(T, w.route(c)), hits(T, w.fixed(c)), T[:, c].max(1)
    M.append(dict(run=r["run"], task=r["task"], series=r["series"], solver=r["solver"], pid=r["pid"], versions=Y.shape[1])); S = [bits(r["bits"][v]) for v in r["path"]]
    E += [dict(run=r["run"], task=r["task"], series=r["series"], solver=r["solver"], k=k, edits=len(S) - 1, repairs=((v > u).sum()), breaks=((v < u).sum()), gain=100 * (v.mean() - u.mean())) for k, (u, v) in enumerate(zip(S, S[1:]), 1)]
M, E = pd.DataFrame(M), pd.DataFrame(E); np.savez_compressed(OUT / "s3.npz", H=H); M.to_csv(OUT / "s3_runs.csv", index=False); E.to_csv(OUT / "s3_edits.csv", index=False)
G = E[E.series != "gated"]; print(G.run.nunique(), "greedy loops with an edit,", len(G), "kept edits"); print(G.groupby("k").agg(runs=("k", "size"), repairs=("repairs", "mean"), breaks=("breaks", "mean"), gain=("gain", "mean")).round(2).head(8).T.to_string())
m = M.versions >= 2; print("loops with two or more versions", m.sum()); print(pd.DataFrame(100 * H[m].astype(float).mean((0, 3))[:8], columns=["last", "winner", "routing", "fixed", "any"], index=range(1, 9)).T.round(2).to_string())
