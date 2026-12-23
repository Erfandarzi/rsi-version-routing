"""Study 7. Fewer checks per version in the pools with more than 64 versions: 20 draws, each with its own subset of the checks and its own order of the runs."""
import sys
from multiprocessing import Pool
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from data import *; from policies import *
from study4_pools import HALF, ORDERS
CHECKS, SIZES, DRAWS = (25, 50, 100, 200, 300), (2, 4, 8, 16, 32, 64, None), 20
def run(g):
    X, _ = vectors(g["panel"]["tokens"]); Y = g["Y"]; A = np.zeros((len(CHECKS), len(SIZES), 2, 600)); rng = np.random.default_rng(20261222)
    seqs = [np.array(list(dict.fromkeys(v for j in rng.permutation(len(g["lists"])) for v in g["lists"][j]))) for _ in range(ORDERS)][:DRAWS]
    for i, m in enumerate(CHECKS):
        for q in seqs:
            z = np.sort(rng.permutation(300)[:m])
            for f, s in HALF:
                w, T = Router(Panel(X[f][z], X[s]), Y[f][z]), Y[s]
                for j, k in enumerate(SIZES): c = q[:k]; A[i, j][:, s] += np.stack([hits(T, w.winner(c)), hits(T, w.route(c))])
    return A / DRAWS
if __name__ == "__main__":
    G = [g for g in pools(30) if g["Y"].shape[1] > 64]
    with Pool(4) as p: A = np.array(p.map(run, G, chunksize=1))
    np.savez_compressed(OUT / "s7.npz", A=A.astype(np.float32), pid=[g["pid"] for g in G], solver=[g["solver"] for g in G], checks=CHECKS); L = 100 * (A[:, :, :, 1] - A[:, :, :, 0]).mean((0, 3)); print("checks", *("all" if k is None else k for k in SIZES))
    for m, l in zip(CHECKS, L): print(f"{m:5d}", *(f"{v:+6.2f}" for v in l))
