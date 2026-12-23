"""Study 6. Other routers in the pools of study 4: same checks, same orders of the runs (the first ten), sizes 8, 32 and all."""
import sys
from multiprocessing import Pool
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from data import *; from policies import *
from study4_pools import HALF, ORDERS
NAMES = ["One winner", "Version routing", "Fixed penalty", "Nearest neighbors", "Regions", "Version routing, embeddings", "Nearest neighbors, embeddings", "Regions, embeddings", "Shifted", "First word", "Ten neighbors"]; SIZES = (8, 32, None)
def run(g):
    emb = embeddings(); D = questions()[g["task"]]; X, _ = vectors(g["panel"]["tokens"]); E = np.array([emb[D[i]["question"]] for i in g["panel"]["ids"]]); Y, N = g["Y"], g["Y"].shape[1]; A = np.zeros((len(SIZES), len(NAMES), 600))
    rng = np.random.default_rng(20261222); seqs = [np.array(list(dict.fromkeys(v for j in rng.permutation(len(g["lists"])) for v in g["lists"][j]))) for _ in range(ORDERS)][:10]
    for f, s in HALF:
        w, e, T = Router(Panel(X[f], X[s], opening(g["panel"]["tokens"][f], g["panel"]["tokens"][s])), Y[f]), Router(Panel(E[f], E[s]), Y[f]), Y[s]
        for q in seqs:
            for i, k in enumerate(SIZES): c = q[:k]; ch = [w.winner(c), w.route(c), w.fixed(c), w.neighbors(c), w.regions(c), e.route(c), e.neighbors(c), e.regions(c)]; ch += [np.roll(ch[1], 1), w.lookup(c), w.ten(c)]; A[i][:, s] += np.stack([hits(T, x) for x in ch])
    return A / len(seqs)
if __name__ == "__main__":
    G = list(pools(30)); 
    with Pool(4) as p: A = np.array(p.map(run, G, chunksize=1))
    np.savez_compressed(OUT / "s6.npz", A=A.astype(np.float32), names=NAMES, pid=[g["pid"] for g in G], solver=[g["solver"] for g in G]); big = [i for i, g in enumerate(G) if g["Y"].shape[1] > 64]
    for i, n in enumerate(NAMES): print(f"{n:32s}", *(f"{100 * A[big][:, k, i].mean():6.2f}" for k in range(3)), " lead at full size", f"{100 * (A[big][:, 2, i] - A[big][:, 2, 0]).mean():+.2f}", " by pool", *(f"{100 * (A[j, 2, i] - A[j, 2, 0]).mean():+.1f}" for j in big))
