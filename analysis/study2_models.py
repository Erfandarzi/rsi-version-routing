"""Study 2. The archives of three searches on two new solvers and new questions (raw H100 answers, graded here)."""
import csv, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from data import *; from policies import *
import pandas as pd
def vote(ans, w0):
    out = []
    for q in range(256, 768):
        t = {}
        for a in ans:
            if a[q] is not None: t[a[q]] = t.get(a[q], 0) + 1
        top = max(t.values()) if t else 0; out.append(next((v for v in [w0, *range(len(ans))] if t.get(ans[v][q], -1) == top), w0))
    return np.array(out)
NAMES = ["One winner", "Version routing", "Fixed penalty", "Nearest neighbors", "Regions", "Version routing, embeddings", "Nearest neighbors, embeddings", "Regions, embeddings", "Original", "Best single version", "Any version", "Shifted", "Vote", "First word", "Ten neighbors", "Past winners", "As many best"]
DEPTHS = (1, 2, 4, 8, 12, 99)
def every_policy(C):
    """All policies at all depths for every pair of task and solver: outcomes on the 512 test questions, tokens, and the chosen penalty."""
    emb = embeddings(); X, tok, lam = np.zeros((len(C), 6, len(NAMES), 512)), np.zeros((len(C), 6, len(NAMES))), []; j = np.arange(256, 768)
    for i, c_ in enumerate(C.values()):
        E = lambda q: np.array([emb[x] for x in q]); q, Y = c_["q"], c_["Y"]; w, e = Router(Panel(*vectors(q[:256], q[256:]), opening(q[:256], q[256:])), Y[:256]), Router(Panel(E(q[:256]), E(q[256:])), Y[:256]); L = []
        for d, k in enumerate(DEPTHS):
            c = np.arange(min(k, Y.shape[1])); T = Y[256:]; p = w.past(c); ch = [w.winner(c), w.route(c), w.fixed(c), w.neighbors(c), w.regions(c), e.route(c), e.neighbors(c), e.regions(c), np.zeros(512, int), np.full(512, T[:, c].sum(0).argmax()), T[:, c].argmax(1)]
            ch += [np.roll(ch[1], 1), vote(c_["ans"][:len(c)], ch[0][0]), w.lookup(c), w.ten(c), w.route(p), w.route(w.top(c, len(p)))]; L.append(LAMBDAS[w.penalty(c)])
            for a, x in enumerate(ch): X[i, d, a] = Y[j, x]; tok[i, d, a] = c_["tok"][j][:, c].sum() if a == 12 else c_["tok"][j, x].sum()
        lam.append(L)
    return X, tok, lam
def report(C, X, tok, lam): print(pd.DataFrame(100 * X.mean((0, 3)), index=["1", "2", "4", "8", "12", "all"], columns=NAMES).T.round(2).to_string()); print("tokens at full depth", dict(zip(NAMES, tok[:, -1].sum(0).astype(int)))); print("penalties", dict(zip(C, lam)))
def same_grades(C, path):
    """Our grading against the grading in the packet, answer by answer."""
    n = bad = 0
    for r in csv.DictReader(open(path)): n += 1; bad += int(r["hit"]) != C[r["task"], r["model"]]["Y"][int(r["position"]), int(r["prompt"])]
    print("graded", n, "answers; disagreements with the packet", bad); assert not bad and n == sum(c["Y"].size for c in C.values())
if __name__ == "__main__":
    C = new_models(); same_grades(C, PK / "results/explore_scaling_loops_fresh_calls.csv"); X, tok, lam = every_policy(C); report(C, X, tok, lam)
    np.savez_compressed(OUT / "s2.npz", X=X.astype(np.int8), tok=tok, names=NAMES, depths=DEPTHS, cells=[f"{t}/{m}" for t, m in C], lam=np.array(lam))
