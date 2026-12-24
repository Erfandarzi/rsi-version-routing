"""The two terms of Theorem 2 at penalty 1 by number of checks, in the pools with more than 64 versions: the noise |w(x)| and the distance |X'w(x) - x|.
Neither uses an outcome. 20 draws of the checks per half. Writes generated/theorem2.json."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from data import *; from policies import *
CHECKS = (25, 50, 100, 200, 300)
def terms(X, rng):
    T = np.zeros((5, 2))
    for i, m in enumerate(CHECKS):
        for f, h in ((slice(0, None, 2), slice(1, None, 2)), (slice(1, None, 2), slice(0, None, 2))):
            for _ in range(20):
                A, B = X[f][np.sort(rng.permutation(300)[:m])], X[h]; s = np.linalg.solve(A @ A.T + np.eye(m), A @ B.T).T; w = 1 / m + s - s.mean(1, keepdims=True)
                T[i] += np.array([np.linalg.norm(w, axis=1).mean(), np.linalg.norm(w @ A - B, axis=1).mean()]) / 40
    return T
if __name__ == "__main__":
    D, T, size = {}, [], []
    for g in pools(65):
        if g["pid"] not in D: D[g["pid"]] = terms(vectors(g["panel"]["tokens"])[0], np.random.default_rng(20261222))
        T.append(D[g["pid"]])
        size.append(g["Y"].shape[1])
    T = np.array(T); assert T.shape == (11, 5, 2); M = T.mean(0); last = 100 * (np.sqrt(np.log(size) / 2)[:, None] * T[:, :, 0]).mean(0)      # the last term of the bound at full size, in points
    K = {f"th.{a}.{m}": [round(float(M[i, j]), 6)] for j, a in enumerate(("noise", "dist")) for i, m in enumerate(CHECKS)} | {f"th.term.{m}": [round(float(x), 6)] for m, x in zip(CHECKS, last)} | {"th.dist.falls": [float((np.diff(T[:, :, 1], axis=1) < 0).all())]}
    json.dump(K, open(OUT / "theorem2.json", "w"), indent=0); print(K)
