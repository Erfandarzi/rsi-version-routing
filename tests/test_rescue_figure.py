"""Figure 1 and what the text says about discarded versions, recomputed from the raw records without pools() or explanations.py."""
import collections, json, sys
from pathlib import Path
R = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R / "analysis"))
import numpy as np, pytest
from data import PK, SUP, questions, tag
from fig_method import Q, HUE, example
from fig_rescue import TYPES, draw, numbers
from policies import Panel, Router, vectors
F = json.load(open(R / "generated/facts.json")); X = json.load(open(R / "generated/explain.json")); T = ("DESC", "ENTY", "HUM", "LOC", "NUM")

@pytest.fixture(scope="module")
def raw():
    """{(solver, questions): runs in the order of their names, each with its versions, their answers and the version it returned}, for pools of more than 64 versions."""
    panel, runs = {}, collections.defaultdict(dict)
    for r in map(json.loads, open(PK / "results/explore_scaling_inputs.jsonl")):
        if r["type"] == "panel": panel[r["pid"]] = r
        elif r["type"] == "path": runs[r["solver"].replace("-vllm", ""), r["pid"]]["loop:" + r["run"]] = ([(v, r["bits"][v]) for v in r["history"]], r["history"][-1])
    ids = {}
    for p in sorted((SUP / "results/runs").glob("[GRSM]_*.json")):
        r = json.load(open(p)); t = r["args"]["task"]; ids[t] = r.get("gold_ids") or ids[t]; C = [(tag(json.dumps(c["instructions"])), c["gold_bits"]) for c in r["candidates"] if c.get("gold_bits")]
        if C: runs["qwen3.5-4b", next(k for k, q in panel.items() if q["ids"] == ids[t])]["search:" + p.stem] = (C, tag(json.dumps(r["final_artifact"])))
    out = {}
    for (solver, pid), group in sorted(runs.items()):
        Y = {}
        for name in sorted(group):
            for v, b in group[name][0]: Y.setdefault(v, [int(c) for c in b])
        if len(Y) > 64: out[solver, pid] = dict(ids=panel[pid]["ids"], tokens=panel[pid]["tokens"], runs=[group[n] for n in sorted(group)], names=list(Y), Y=np.array(list(Y.values())).T)
    return out

def chosen(Y, kind, half):
    """The winner on one half and, for each type, the best of the other versions: ten pseudo-checks at the version's own mean, ties to the earliest."""
    f = range(half, 600, 2); mean = [np.mean([Y[i, v] for i in f]) for v in range(Y.shape[1])]; w = max(range(len(mean)), key=lambda v: (round(mean[v], 12), -v)); E = []
    for t in T: u = [i for i in f if kind[i] == t]; score = [(Y[u, v].sum() + 10 * mean[v]) / (len(u) + 10) for v in range(len(mean))]; E.append(max((v for v in range(len(mean)) if v != w), key=lambda v: (round(score[v], 12), -v)))
    return w, E

@pytest.fixture(scope="module")
def experts(raw):
    D, out = questions()["trec"], []
    for (solver, pid), p in raw.items():
        if not all(i in D for i in p["ids"]): continue
        kind = [D[i]["answer"].split(":")[0] for i in p["ids"]]; out.append(dict(p, kind=kind, pick=[chosen(p["Y"], kind, h) for h in (0, 1)]))
    assert len(out) == 7; return out

def test_every_expert_was_discarded_and_is_ahead_on_its_own_type(experts):
    M = np.zeros((7, 6, 5))
    for k, p in enumerate(experts):
        for j, t in enumerate(T):
            q = [i for i in range(600) if p["kind"][i] == t]
            for u in range(6): M[k, u, j] = 100 * np.mean([p["Y"][i, ([p["pick"][1 - i % 2][0]] + p["pick"][1 - i % 2][1])[u]] for i in q])       # question i is scored with the choice of the other half
        assert all(w not in E for w, E in p["pick"])
    A = M.mean(0); own = np.diag(A[1:] - A[0]); other = (A[1:] - A[0])[~np.eye(5, dtype=bool)]
    for u, name in enumerate(("winner",) + T): assert np.allclose(A[u], [X[f"expert.{name}.{t}"][0] for t in T], atol=1e-4)
    assert np.allclose(own, [X[f"expert.gain.{t}"][0] for t in T], atol=1e-4) and (own > 0).all() and abs(own.mean() - X["expert.own"][0]) < 1e-4 and abs(other.mean() - X["expert.other"][0]) < 1e-4
    whole = np.mean([np.mean([p["Y"][i, v] - p["Y"][i, p["pick"][1 - i % 2][0]] for i in range(600) for v in p["pick"][1 - i % 2][1]]) for p in experts]); assert abs(100 * whole - X["expert.overall"][0]) < 1e-4 and whole < 0

def test_intervals_of_the_gains_with_a_plain_bootstrap(experts):
    g, sets, out = np.random.default_rng(5), sorted({tuple(p["ids"]) for p in experts}), []; assert len(sets) == 2
    D = [np.array([[p["Y"][i, v] - p["Y"][i, p["pick"][1 - i % 2][0]] for v in p["pick"][1 - i % 2][1]] for i in range(600)]) for p in experts]; K = [np.array([[k == t for t in T] for k in p["kind"]]) for p in experts]
    for _ in range(3000): draw_ = {s: g.integers(600, size=600) for s in sets}; out.append(np.mean([[100 * d[r := draw_[tuple(p["ids"])]][k[r, j], j].mean() for j in range(5)] for p, d, k in zip(experts, D, K)], 0))
    out = np.array(out)
    for j, t in enumerate(T): assert np.abs(np.percentile(out[:, j], [2.5, 97.5]) - X[f"expert.gain.{t}"][1:]).max() < .35 and np.percentile(out[:, j], 2.5) > 0
    assert np.abs(np.percentile(out.mean(1), [2.5, 97.5]) - X["expert.own"][1:]).max() < .15

def test_how_often_an_expert_never_won(raw, experts):
    n = []
    for p in experts:
        at = {v: k for k, v in enumerate(p["names"])}; r = np.random.default_rng(20261222); L = [[at[v] for v, _ in C] for C, _ in p["runs"]]
        for _ in range(100):
            order = list(dict.fromkeys(v for j in r.permutation(len(L)) for v in L[j]))
            for h, (_, E) in enumerate(p["pick"]):
                top, past, score = -1, set(), p["Y"][h::2].sum(0)
                for v in order:
                    if score[v] >= top: top = score[v]; past.add(v)
                n += [v not in past for v in E]
    assert len(n) == 7000 and abs(100 * np.mean(n) - X["expert.never"][0]) < 1e-3

def test_what_the_runs_had_shipped(raw):
    """A version counts as discarded only if no run in the pool returned it."""
    kept = [{end for _, end in p["runs"]} for p in raw.values()]; assert len(raw) == 11 and all(k <= set(p["names"]) for k, p in zip(kept, raw.values())) and sum(len(p["runs"]) for p in raw.values()) == F["s4.searches"][0] == 629
    assert (sum(map(len, kept)), sum(len(p["names"]) - len(k) for k, p in zip(kept, raw.values()))) == (X["shipped.versions"][0], X["shipped.discarded"][0]) == (535, 1400)
    share = []
    for k, p in zip(kept, raw.values()):
        at = {v: n for n, v in enumerate(p["names"])}; W, _ = vectors(p["tokens"]); r = np.random.default_rng(20261222); L = [[at[v] for v, _ in C] for C, _ in p["runs"]]; orders = [np.array(list(dict.fromkeys(v for j in r.permutation(len(L)) for v in L[j]))) for _ in range(100)]
        for h in (0, 1): w = Router(Panel(W[h::2], W[1 - h::2]), p["Y"][h::2].astype(float)); share += [np.mean([p["names"][v] not in k for v in w.route(c)]) for c in orders]
    assert len(share) == 2200 and abs(100 * np.mean(share) - X["shipped.routed"][0]) < 1e-3

def test_what_the_discarded_versions_add(raw):
    """Routing over all versions against routing over the shipped ones. The order of the runs only breaks ties, so one order is close in every pool; the two smallest pools are repeated with all 100 orders."""
    where = {(z["solver"], z["pid"]): i for i, z in enumerate(z for z in json.load(open(R / "generated/pools.json")) if z["N"] > 64)}; small, near = sorted(raw, key=lambda k: len(raw[k]["names"]))[:2], []
    for key, p in raw.items():
        at = {v: n for n, v in enumerate(p["names"])}; W, _ = vectors(p["tokens"]); ship = np.zeros(len(at), bool); ship[[at[end] for _, end in p["runs"]]] = True; L = [[at[v] for v, _ in C] for C, _ in p["runs"]]; r = np.random.default_rng(20261222)
        orders = [np.array(list(dict.fromkeys(v for j in r.permutation(len(L)) for v in L[j]))) for _ in range(100)] if key in small else [np.arange(len(at))]; gap = []
        for h in (0, 1):
            w = Router(Panel(W[h::2], W[1 - h::2]), p["Y"][h::2].astype(float)); T_ = p["Y"][1 - h::2]; right = lambda c: T_[np.arange(300), w.route(c)].mean(); gap += [100 * (right(c) - right(c[ship[c]])) for c in orders]
        d = np.mean(gap) - X[f"shipped.added.{where[key]}"][0]; assert abs(d) < (1e-3 if key in small else 1.2), (key, d); near.append(np.mean(gap))
    gain = [X[f"shipped.added.{i}"][0] for i in range(11)]; assert len(near) == 11 and min(gain) == 0 and sum(g > 0 for g in gain) == 10 == X["shipped.added.pools"][0] and abs(np.mean(near) - X["shipped.added"][0]) < .25 and X["shipped.added"][1] > 0
    assert abs(X["shipped.routing_all"][0] - F["s4.all.routing.all"][0]) < 1e-3 and abs(X["shipped.one_winner_all"][0] - F["s4.all.winner.all"][0]) < 1e-3 and abs(X["shipped.lead"][0] + X["shipped.added"][0] - F["s4.all.lead.all"][0]) < 1e-3

def test_the_figure_in_the_paper_is_drawn_from_these_numbers(tmp_path):
    Z, N = json.load(open(R / "generated/s4.json")), np.load(R / "generated/s4.npz"); M = 100 * np.mean([N[f"A{i}"][-1][:2].mean(1) for i, z in enumerate(Z) if z["N"] > 64], 0); E = numbers(); assert np.allclose((E["winner"], E["routing"]), M, atol=1e-3) and [f"{x:.1f}" for x in M] == ["53.3", "59.3"]
    draw(E, tmp_path / "f"); assert (tmp_path / "f.svg").read_text() == (R / "figures/fig_rescue.svg").read_text()
    t = (R / "sections/intro.tex").read_text(); assert "\\includegraphics[width=\\columnwidth]{figures/fig_rescue.pdf}" in t and t.index("fig_rescue.pdf") < t.index("fig_method.pdf")

def test_a_type_has_one_color_in_both_figures():
    E = example(); C = dict(zip(sorted(r["v"] for r in E["rows"]), HUE)); D = {q["question"]: q["answer"].split(":")[0] for q in questions()["trec"].values()}; assert {D[q]: C[r["v"]] for q, r in zip(Q, E["rows"])} == {t: c for t, _, c in TYPES}
