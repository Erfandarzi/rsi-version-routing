"""Study 8. A second test on new solvers: two other searches, Qwen2.5 1.5B, 7B and 14B (raw H100 answers, graded here).

The checks are the 256 validation questions of each search, answered again by the new solvers. The 512 test questions per task are new.

The plan of this test asked first whether four versions chosen to complement each other on the checks beat the four best scores. Routing over
all versions against one winner was among its other comparisons. Both are computed here, with every policy of study 2.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from study2_models import *
def complement(w, k):
    """Start from the winner and add, k - 1 times, the version that makes the most routed checks right out of fold at penalty 1. Ties: more correct checks, then earlier."""
    P, n, menu = np.zeros_like(w.Y), w.Y.sum(0), [int(w.Y.sum(0).argmax())]
    for va, S in w.cv: P[va] = S[0]
    while len(menu) < k:
        gain = {v: (hits(w.Y, m[P[:, m].argmax(1)]).sum(), n[v], -v) for v in range(w.Y.shape[1]) if v not in menu for m in [np.array(sorted(menu + [v]))]}; menu.append(max(gain, key=gain.get))
    return np.array(sorted(menu))
if __name__ == "__main__":
    C = second_test(); same_grades(C, EVE / "site/records/price-of-a-point/results/explore_scaling_loops_rescue_calls.csv"); X, tok, lam = every_policy(C); report(C, X, tok, lam); F = np.zeros((6, 2, 512))
    for i, c in enumerate(C.values()): w = Router(Panel(*vectors(c["q"][:256], c["q"][256:])), c["Y"][:256]); F[i] = hits(c["Y"][256:], w.route(complement(w, 4))), hits(c["Y"][256:], w.route(w.top(np.arange(16), 4)))
    print("four versions that complement each other, four best scores:", F.sum((0, 2)).astype(int), "of", 6 * 512)
    np.savez_compressed(OUT / "s8.npz", X=X.astype(np.int8), tok=tok, names=NAMES, depths=DEPTHS, cells=[f"{t}/{m}" for t, m in C], lam=np.array(lam), four=F.astype(np.int8))
