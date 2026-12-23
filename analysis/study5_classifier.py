"""Reference without a language model: a linear text classifier trained on the labels of the same checks (classification tasks only)."""
import sys, warnings
from multiprocessing import Pool
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from data import *; from policies import *
import pandas as pd
warnings.filterwarnings("ignore")
def job(a):
    from sklearn.linear_model import LogisticRegression
    study, name, task, tr, y, te, z = a; emb = embeddings(); W, WT = vectors(tr, te); F = {"words": (W, WT), "embeddings": (np.array([emb[q] for q in tr]), np.array([emb[q] for q in te]))}; y, z, f = np.array(y), np.array(z), np.arange(len(y)) % 5
    LR = lambda C: LogisticRegression(C=C, max_iter=200); cv = {(k, C): sum((LR(C).fit(A[f != i], y[f != i]).predict(A[f == i]) == y[f == i]).sum() for i in range(5)) for k, (A, _) in F.items() for C in (10, 100)}
    k, C = max(cv, key=cv.get); return dict(study=study, name=name, task=task, features=k, C=C, n=len(y), correct=int((LR(C).fit(F[k][0], y).predict(F[k][1]) == z).sum()), total=len(z))
if __name__ == "__main__":
    J = [("search", r["run"], r["task"], r["vq"], r["vy"], r["gq"], r["gy"]) for r in searches() if r["task"] != "gsm8k"]
    J += [("models", t, t, c["q"][:256], c["y"][:256], c["q"][256:], c["y"][256:]) for (t, m), c in new_models().items() if m == "qwen" and t != "gsm8k"]
    D = questions(); pan, _ = loops()
    for p in pan.values():
        if p["task"] != "gsm8k":
            q, y = [D[p["task"]][i]["question"] for i in p["ids"]], [D[p["task"]][i]["answer"] for i in p["ids"]]; J += [("panel", p["pid"], p["task"], q[s::2], y[s::2], q[1 - s::2], y[1 - s::2]) for s in (0, 1)]
    with Pool(4) as pool: R = pd.DataFrame(pool.map(job, J, chunksize=1))
    R.to_csv(OUT / "s5.csv", index=False); g = R.groupby(["study", "task", "name"] if False else ["study", "task"])[["correct", "total"]].sum(); print((100 * g.correct / g.total).round(2).to_string()); g = R[R.study == "panel"].groupby(["task", "name"])[["correct", "total"]].sum(); print((100 * g.correct / g.total).round(2).to_string()); print(R.groupby(["study", "task", "features", "C"]).size().to_string())
