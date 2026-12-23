"""The second test on new solvers, the versions that never won and the short searches, each checked by a second route from the raw records."""
import ast, json, re, sys
from pathlib import Path
import numpy as np, pytest
R = Path(__file__).resolve().parents[1]; A, G = R / "analysis", R / "generated"; sys.path.insert(0, str(A))
from data import *; from policies import *
from study2_models import same_grades
from study8_second import complement
F = json.load(open(G / "facts.json")) | json.load(open(G / "explain.json")) | json.load(open(G / "robust.json")); norm = lambda s: " ".join(re.findall(r"\w+", s.lower()))

# the method once more, from the formulas of the paper: direct solves and plain loops
def direct(q, Y, t):
    """Predictions of every version for the checks (out of fold) and for the new questions, one matrix per penalty."""
    X, T = vectors(q, t); f = np.arange(len(q)) % 5; oof = []
    def predict(XA, YA, XB, l): m = YA.mean(0); return np.tile(m, (len(XB), 1)) if np.isinf(l) else m + XB @ XA.T @ np.linalg.solve(XA @ XA.T + l * np.eye(len(XA)), YA - m)
    for l in LAMBDAS:
        P = np.zeros_like(Y)
        for i in range(5): P[f == i] = predict(X[f != i], Y[f != i], X[f == i], l)
        oof.append(P)
    return oof, [predict(X, Y, T, l) for l in LAMBDAS]
def choose(P, c): c = np.asarray(c); return c[np.round(P[:, c], 10).argmax(1)]
def routed(oof, full, Y, c): s = [sum(Y[i, v] for i, v in enumerate(choose(P, c))) for P in oof]; return choose(full[max(range(len(s)), key=lambda j: (s[j], j))], c)
def past(Y, c):
    top, keep = -1, []
    for v in c:
        n = Y[:, v].sum()
        if n >= top: keep.append(int(v)); top = n
    return keep
def best_scores(Y, c, n): i = sorted(range(len(c)), key=lambda i: (-Y[:, c[i]].sum(), i))[:n]; return [int(c[j]) for j in sorted(i)]

@pytest.fixture(scope="module")
def C(): return second_test()

def test_the_questions_of_the_second_test():
    """Checks: the validation questions of the two searches. Test: 512 questions per task that neither the first test nor the search had seen, by id and by text."""
    lab, first, runs = json.load(open(RAW2 / "labels.json")), json.load(open(RAW / "labels.json")), {s["run"] for s in searches()}; D = questions()
    for t in ("banking77", "trec"):
        r = json.load(open(SUP / f"results/runs/{lab[t]['source']}.json")); ids, q = [x["id"] for x in lab[t]["rows"]], [norm(x["question"]) for x in lab[t]["rows"]]; assert lab[t]["source"] in runs and lab[t]["source"] != first[t]["source"] and len(set(ids)) == 768 and len(r["candidates"]) == 16
        assert set(ids[:256]) == set(r["val_ids"]) and len(r["train_ids"]) == 256; own = set(r["train_ids"]) | set(r["val_ids"]); one = first[t]["rows"]; assert not set(ids[256:]) & (own | set(r["gold_ids"]) | {x["id"] for x in one})
        assert not set(q[256:]) & ({norm(D[t][i]["question"]) for i in own} | {norm(x["question"]) for x in one} | set(q[:256])) and len(set(q[256:])) == 512
        flat = lambda s: re.sub(r"\s+", "", s); assert [flat("".join(c["instructions"])) for c in r["candidates"]] == [flat(p) for p in lab[t]["prompts"]]      # the 16 versions of the search, in its order

def test_the_questions_of_the_first_test():
    one = json.load(open(RAW / "labels.json")) | json.load(open(RAW / "math.json")); D = questions()
    for t, p in one.items():
        r = json.load(open(SUP / f"results/runs/{p['source']}.json")); own = set(r["train_ids"]) | set(r["val_ids"]) | set(r["gold_ids"]); ids, q = [x["id"] for x in p["rows"]], [norm(x["question"]) for x in p["rows"]]; assert len(set(q)) == 768 and not set(ids) & own and not set(q) & {norm(D[t][i]["question"]) for i in own}

def test_the_lead_on_questions_that_no_public_run_used(C):
    """Counts by id and text, and the lead per question, by plain loops."""
    D, seen = questions(), {t: set() for t in TASKS}
    for p in (SUP / "results/runs").glob("*.json"):
        r = json.load(open(p)); t = (r.get("args") or {}).get("task")
        for k in ("D_ids", "F_ids", "val_ids", "train_ids"): seen[t].update(r.get(k) or []) if t else None
    for name, T in (("s2", new_models()), ("s8", C)):
        S = np.load(G / f"{name}.npz"); n = list(S["names"]); X = S["X"][:, -1].astype(int); lead, left, used = 0.0, 0, 0
        for t in dict.fromkeys(t for t, _ in T):
            text = {norm(D[t][i]["question"]) for i in seen[t] if i in D[t]}; at = [i for i, c in enumerate(T) if c[0] == t]
            for j, q in enumerate(T[list(T)[at[0]]]["q"][256:]):
                if norm(q) in text: used += 1
                else: left += 1; lead += sum(X[i, n.index("Version routing"), j] - X[i, n.index("One winner"), j] for i in at) / len(at)
        assert (used, left, used + left) == tuple(F[f"clean.{name}.{k}"][0] for k in ("used", "left", "total")) and abs(100 * lead / left - F[f"clean.{name}.lead"][0]) < 1e-4

def test_grades_and_counts(C):
    same_grades(C, EVE / "site/records/price-of-a-point/results/explore_scaling_loops_rescue_calls.csv"); one = json.load(open(RAW / "labels.json")) | json.load(open(RAW / "math.json"))
    assert sum(c["Y"].size for c in C.values()) == F["s8.answers"][0] and sum(2 * len(p["prompts"]) * len(p["rows"]) for p in one.values()) == F["s2.answers"][0] and F["solvers.answers"][0] == F["s2.answers"][0] + F["s8.answers"][0]

def test_the_second_test_by_direct_solves(C):
    S = np.load(G / "s8.npz"); n = list(S["names"]); L = []
    for i, ((t, m), c) in enumerate(C.items()):
        q, Y, T, a = c["q"], c["Y"][:256], c["Y"][256:], np.arange(512); oof, full = direct(q[:256], Y, q[256:]); assert S["cells"][i] == f"{t}/{m}"
        for d, k in ((2, 4), (5, 16)):
            v = np.arange(k); p = past(Y, v); w = int(Y[:, v].sum(0).argmax())
            for name, ch in (("One winner", np.full(512, w)), ("Version routing", routed(oof, full, Y, v)), ("Past winners", routed(oof, full, Y, p)), ("As many best", routed(oof, full, Y, best_scores(Y, v, len(p)))), ("Fixed penalty", choose(full[0], v))): assert (S["X"][i, d, n.index(name)] == T[a, ch]).all(), (t, m, k, name)
        L.append(100 * (T[a, routed(oof, full, Y, np.arange(16))] - T[:, w]))
    L = np.array(L); lead = F["s8.version_routing.lead.all"]; assert abs(L.mean() - lead[0]) < 1e-4; g = np.random.default_rng(1); b = np.mean([[L[k:k + 3][:, j].mean() for j in g.integers(512, size=(4000, 512))] for k in (0, 3)], 0); assert np.abs(np.percentile(b, [2.5, 97.5]) - lead[1:]).max() < .15

def test_the_planned_comparison_by_a_plain_loop(C):
    S, hit = np.load(G / "s8.npz")["four"], []
    for i, c in enumerate(C.values()):
        q, Y, T, a = c["q"], c["Y"][:256], c["Y"][256:], np.arange(512); oof, full = direct(q[:256], Y, q[256:]); menu = [int(Y.sum(0).argmax())]
        while len(menu) < 4: menu.append(max((v for v in range(16) if v not in menu), key=lambda v: (sum(Y[u, x] for u, x in enumerate(choose(oof[0], sorted(menu + [v])))), Y[:, v].sum(), -v)))
        assert complement(Router(Panel(*vectors(q[:256], q[256:])), Y), 4).tolist() == sorted(menu); hit.append([T[a, routed(oof, full, Y, sorted(menu))], T[a, routed(oof, full, Y, best_scores(Y, np.arange(16), 4))]])
    hit = np.array(hit); assert (S == hit).all(); assert abs(100 * (hit[:, 0].mean() - hit[:, 1].mean()) - F["s8.four.diff"][0]) < 1e-4 and F["s8.four.diff"][1] < 0 < F["s8.four.diff"][2]

def test_the_method_was_fixed_before_the_second_test():
    """The router in the commit made before the answers were collected and the router of the paper are the same code."""
    def parts(p):
        tree = ast.parse(p.read_text()); out = {ast.dump(n.targets[0]): ast.dump(n.value) for n in tree.body if isinstance(n, ast.Assign)}; out |= {n.name: ast.dump(n) for n in tree.body if isinstance(n, ast.FunctionDef)}
        return out | {f"{c.name}.{n.name}": ast.dump(n) for c in tree.body if isinstance(c, ast.ClassDef) for n in c.body if isinstance(n, ast.FunctionDef)}
    old, new = parts(EVE / "study/price-of-a-point/data/private/version-routing-a917b36/policies.py"), parts(A / "policies.py"); assert {"vectors", "smoothers", "Router.__init__", "Router.use", "Router.penalty", "Router.winner", "Router.route"} <= set(old)
    assert {k for k, v in old.items() if new[k] != v} == {"Panel.__init__"}      # it only gained the first words, which another router uses
    sources = [re.sub(r", p\.first = (.*?), None, first$", r" = \1, None", re.sub(r", first=None\):", "):", l)) for p in (EVE / "study/price-of-a-point/data/private/version-routing-a917b36/policies.py", A / "policies.py") for l in p.read_text().splitlines() if "def __init__(p, A, B" in l or "p.A, p.B, p.S, p.O, p.km" in l]; assert sources[:2] == sources[2:]
    starts = [json.loads(l)["time"] for m in ("qwen", "qwen7", "qwen14") for t in [tarfile.open(RAW2 / f"{m}/records.tar.gz")] for l in t.extractfile("output/events.jsonl")]; assert min(starts) > "2026-12-23T00:22:01"      # the commit is from 19:22:01 -05:00 on 22 December

def test_past_winners_and_best_scores_on_random_scores():
    for seed in range(30):
        g = np.random.default_rng(seed); Y = (g.random((12, 9)) < .5).astype(float); r = Router(Panel(*vectors([f"w{i}" for i in range(12)], ["w1"])), Y); c = g.permutation(9)[:7]; assert r.past(c).tolist() == past(Y, c) and r.past(c)[0] == c[0]
        for n in (1, 3, 7): assert r.top(c, n).tolist() == best_scores(Y, c, n)

@pytest.mark.parametrize("size", [71, 92])
def test_versions_that_never_won_in_a_whole_pool(size):
    """All 100 orders of one math pool and one classification pool, from the raw outcomes."""
    Z = json.load(open(G / "s4.json")); i = next(i for i, z in enumerate(Z) if z["N"] == size); g = next(g for g in pools(65) if g["Y"].shape[1] == size); Y, tok = g["Y"], g["panel"]["tokens"]; assert (g["solver"], g["pid"]) == (Z[i]["solver"], Z[i]["pid"]); r = np.random.default_rng(20261222); orders = []
    for _ in range(100):
        seen = []
        for j in r.permutation(len(g["lists"])): seen += [v for v in g["lists"][j] if v not in seen]
        orders.append(seen)
    tot = np.zeros((3, 600)); count = 0
    for h in (0, 1):
        f, s = np.arange(h, 600, 2), np.arange(1 - h, 600, 2); oof, full = direct([tok[u] for u in f], Y[f], [tok[u] for u in s])
        for c in orders:
            p = past(Y[f], c); count += len(p) / 200
            for k, v in enumerate((c, p, best_scores(Y[f], c, len(p)))): tot[k, s] += Y[s, routed(oof, full, Y[f], v)] / 100
    N = np.load(G / "s4.npz")[f"A{i}"][-1]; assert abs(count - Z[i]["past"][-1]) < 1e-9 and np.abs(tot - N[[1, 4, 5]]).max() < 1e-5

def test_the_share_of_the_lead_from_saved_outcomes():
    Z, N = json.load(open(G / "s4.json")), np.load(G / "s4.npz"); big = [i for i, z in enumerate(Z) if z["N"] > 64]; M = 100 * np.array([N[f"A{i}"][-1].mean(1) for i in big]); lead, never, many = M[:, 1] - M[:, 0], M[:, 1] - M[:, 4], M[:, 1] - M[:, 5]; assert len(big) == 11
    for k, x in (("lead", lead), ("over_past", never), ("over_many", many)): v = F[f"s4.all.{k}.all"]; assert abs(x.mean() - v[0]) < 1e-3 and v[1] < x.mean() < v[2] and v[1] > 0
    assert abs(100 * never.mean() / lead.mean() - F["s4.over_past.share"][0]) < .01 and (never > 0).sum() == 10 == F["s4.over_past.ahead"][0]
    for s, share in (("s1", 30), ("s2", 40), ("s8", 20)): S = np.load(G / f"{s}.npz"); n = list(S["names"]); X = S["X"][:, -1].astype(float).mean((0, 2)); w, r, p = (X[n.index(k)] for k in ("One winner", "Version routing", "Past winners")); assert round(100 * (r - p) / (r - w)) == round(F[f"{s}.never_share"][0]) == share

def test_specialists_that_never_won_by_a_plain_loop():
    D, out = questions()["trec"], []
    for g in pools(65):
        if g["task"] != "trec": continue
        Y, kind = g["Y"], [D[i]["answer"].split(":")[0] for i in g["panel"]["ids"]]; r = np.random.default_rng(20261222); orders = [list(dict.fromkeys(v for j in r.permutation(len(g["lists"])) for v in g["lists"][j])) for _ in range(100)]
        for h in (0, 1):
            f = range(h, 600, 2); mean = Y[h::2].mean(0); spec = []
            for t in ("DESC", "ENTY", "HUM", "LOC", "NUM"): u = [i for i in f if kind[i] == t]; score = (Y[u].sum(0) + 10 * mean) / (len(u) + 10); spec.append(max(range(Y.shape[1]), key=lambda v: (round(score[v], 12), -v)))
            for c in orders: p = set(past(Y[h::2], c)); out.append(sum(v not in p for v in spec) / 5)
    assert len(out) == 1400 and abs(100 * np.mean(out) - F["special.never"][0]) < 1e-3

def test_the_short_searches():
    S = np.load(G / "s9.npz"); L = list(short_searches()); assert len(L) == 216 == F["s9.searches"][0] and {(s["task"], s["solver"]) for s in L} == {(t, m) for t in set(S["task"].tolist()) for m in set(S["solver"].tolist())} and len(set(S["task"].tolist())) == 3 == len(set(S["solver"].tolist()))
    assert abs(np.mean([s["Y"].shape[1] for s in L]) - F["s9.versions"][0]) < 1e-4 and max(s["Y"].shape[1] for s in L) <= 8 and all(s["Y"].shape[0] == 240 for s in L)
    for i, s in enumerate(L): Y, T = s["Y"][:96], s["Y"][96:]; c = np.arange(Y.shape[1]); assert (S["D"][i, 0] == T[:, Y.sum(0).argmax()]).all() and (S["D"][i, 1] == T[np.arange(144), routed(*direct(s["tokens"][:96], Y, s["tokens"][96:]), Y, c)]).all(), i
    v = F["s9.lead"]; assert abs(100 * (S["D"][:, 1].mean() - S["D"][:, 0].mean()) - v[0]) < 1e-4 and v[1] < 0 < v[2] and S["inf"].sum() == F["s9.back"][0]
