"""The winner and the best version per question type in one pool, with the text of each instruction. Args: solver, panel prefix."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from data import *; from policies import best
solver, pre = sys.argv[1], sys.argv[2]; pan, R = loops(); text = {}
for p in (SUP / "results/runs").glob("*.json"):
    j = json.load(open(p)); a = j.get("artifacts")
    if isinstance(a, dict): text.update({k: (v if isinstance(v, str) else json.dumps(v)) for k, v in a.items()})
D = questions(); pid = next(k for k in pan if k.startswith(pre)); lib = {}
for r in R:
    if r["solver"] == solver and r["pid"] == pid:
        for v in r["ids"]: lib.setdefault(v, bits(r["bits"][v]))
V = list(lib); Y = np.stack([lib[v] for v in V], 1); t = pan[pid]["task"]; lab = np.array([D[t][i]["answer"].split(":")[0] for i in pan[pid]["ids"]]); T = ["DESC", "ENTY", "HUM", "LOC", "NUM"]
print(solver, t, len(V), "versions; labels", len({D[t][i]["answer"] for i in pan[pid]["ids"]})); F, S = slice(0, None, 2), slice(1, None, 2); mu = Y[F].mean(0)
def show(name, v): print(f"\n## {name}: " + ", ".join(f"{u} {100 * Y[S][lab[S] == u, v].mean():.0f}" for u in T) + f" | all {100 * Y[S][:, v].mean():.1f}\n" + str(text.get(V[v], "?"))[:900])
show("WINNER", best(mu))
for u in T: m = lab[F] == u; show("BEST FOR " + u, best((Y[F][m].sum(0) + 10 * mu) / (m.sum() + 10)))
