"""Figure 1 and the two simple routers, recomputed without the code that made them."""
import json, re, sys
from pathlib import Path
R = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R / "analysis"))
import pytest
from data import *; from policies import LAMBDAS, Panel, Router, opening, vectors, words
from fig_method import Q, example

@pytest.fixture(scope="module")
def E(): return example()

@pytest.fixture(scope="module")
def pool():
    """The pool again, straight from the loops: version ids in the order of the figure, answers and instruction texts."""
    pan, L = loops(); lib = {}
    for r in sorted((r for r in L if r["solver"] == "qwen2.5-7b" and r["pid"].startswith("e19a")), key=lambda r: "loop:" + r["run"]):
        for v in r["ids"]: lib.setdefault(v, [int(b) for b in r["bits"][v]])
    text = {}
    for p in (SUP / "results/runs").glob("*.json"):
        a = json.load(open(p)).get("artifacts")
        if isinstance(a, dict): text.update({k: v for k, v in a.items() if isinstance(v, str)})
    pid = next(k for k in pan if k.startswith("e19a")); D = {q["id"]: q for q in map(json.loads, open(SUP / "data/trec.jsonl"))}; return list(lib), np.array(list(lib.values())).T, text, [D[i] for i in pan[pid]["ids"]]

def direct(q, Y, new, l):
    """Equation (1), written out for one new question."""
    voc = sorted({w for s in q + [new] for w in words(s)}); x = lambda s: (lambda u: u / np.linalg.norm(u))(np.array([words(s).count(w) for w in voc], float)); X = np.stack([x(s) for s in q]); m = Y.mean(0)
    return m if np.isinf(l) else m + np.linalg.solve(X @ X.T + l * np.eye(len(q)), X @ x(new)) @ (Y - m)

def test_every_mark_in_the_figure(E, pool):
    ids, Y, _, D = pool; q = [d["question"] for d in D]; assert Y.shape == (600, E["N"]) == (600, 133); F, qf = Y[::2], q[::2]; w = max(range(133), key=lambda v: (F[:, v].sum(), -v)); assert E["best"] == w + 1
    def right(l):
        n = 0
        for i in range(5):
            tr = [j for j in range(300) if j % 5 != i]; va = [j for j in range(300) if j % 5 == i]; X, T = vectors([qf[j] for j in tr], [qf[j] for j in va]); m = F[tr].mean(0); P = np.tile(m, (60, 1)) if np.isinf(l) else m + (T @ X.T) @ np.linalg.inv(X @ X.T + l * np.eye(240)) @ (F[tr] - m); n += sum(F[j, np.round(p, 12).argmax()] for j, p in zip(va, P))
        return n
    l = max(LAMBDAS, key=lambda l: (right(l), l))
    for s, row in zip(Q, E["rows"]):
        i = q.index(s); assert i % 2 == 1; v = int(np.round(direct(qf, F, s, l), 12).argmax()); assert (row["v"], row["one"], row["routed"], row["text"]) == (v + 1, bool(Y[i, w]), bool(Y[i, v]), s.replace(" ?", "?"))

def test_the_accuracies_are_those_of_table_1(E):
    P = json.load(open(R / "generated/pools.json")); F = json.load(open(R / "generated/facts.json")); i = next(i for i, p in enumerate(P) if p["solver"] == "qwen2.5-7b" and p["pid"].startswith("e19a")); assert E["acc"] == pytest.approx((F[f"pool.{i}.winner.all"][0], F[f"pool.{i}.routing.all"][0]), abs=1e-4)

def test_what_the_caption_says(E, pool):
    ids, _, text, D = pool; assert "For 'where' or ambiguous questions, use LOC:other" in text[ids[75]] and "where" not in text[ids[E["best"] - 1]].lower() and [r["v"] for r in E["rows"] if r["text"].startswith("Where")] == [76]
    c = (R / "sections/intro.tex").read_text(); assert "version 76, which has a rule for \\emph{where} questions" in c and re.fullmatch(r"[A-Z]+", D[0]["answer"].split(":")[0]) and len({d["answer"].split(":")[0] for d in D}) == 6

def test_first_word_and_ten_neighbors_against_plain_loops():
    g = np.random.default_rng(4); W = ["who", "what", "where", "how", "name"]; q = [" ".join([str(g.choice(W))] + [str(x) for x in g.choice(list("abcdefgh"), 3)]) for _ in range(160)] + ["never seen a b"]; Y = (g.random((161, 7)) < .3 + .4 * (np.array([hash_(s) for s in q])[:, None] == np.arange(7))).astype(float); a, b = q[:100], q[100:]; T = Y[:100]
    r = Router(Panel(*vectors(a, b), opening(a, b)), T); c = np.array([6, 2, 0, 5]); m = T[:, c].mean(0); X, Z = vectors(a, b); L, N = r.lookup(c), r.ten(c)
    for i, s in enumerate(b):
        same = [j for j in range(100) if a[j].split()[0] == s.split()[0]]; assert L[i] == c[np.round([(sum(T[j, v] for j in same) + 10 * m[k]) / (len(same) + 10) for k, v in enumerate(c)], 12).argmax()]
        near = sorted(range(100), key=lambda j: (-round(float(X[j] @ Z[i]), 12), j))[:10]; assert N[i] == c[np.round([(sum(T[j, v] for j in near) + 10 * m[k]) / 20 for k, v in enumerate(c)], 12).argmax()]
    assert L[-1] == c[np.round(m, 12).argmax()]                                     # an unseen first word gets the winner
hash_ = lambda s: {"who": 0, "what": 1, "where": 2, "how": 3, "name": 4}.get(s.split()[0], 5)

def test_the_archived_controls_are_reproduced():
    """The first word and ten neighbors were named in the plan. Their archived accuracies on the new solvers are 62.17 and 64.49."""
    F = json.load(open(R / "generated/facts.json")); assert round(F["s2.first_word.all"][0], 2) == 62.17 and round(F["s2.ten_neighbors.all"][0], 2) == 64.49 and round(F["s1.first_word.all"][0], 2) == 68.84
