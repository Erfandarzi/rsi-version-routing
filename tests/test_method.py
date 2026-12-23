"""The method does what the paper says: planted cases, an independent re-implementation, and agreement with the released headline counts."""
import json, sys
from pathlib import Path
import numpy as np
A = Path(__file__).resolve().parents[1] / "analysis"; sys.path.insert(0, str(A))
from policies import LAMBDAS, Panel, Router, hits, vectors
G = A.parent / "generated"

def toy(n=100, seed=0, noise=0.0):
    r = np.random.default_rng(seed); who = r.random(n) < .55; q = [f"who is person{r.integers(9)}" if w else f"where is place{r.integers(9)}" for w in who]
    Y = np.stack([who, ~who], 1).astype(float); flip = r.random(Y.shape) < noise; return q, np.abs(Y - flip), who

def brute(q, Y, t, c):
    """Same method written from the formulas in the paper, with direct solves."""
    X, T = vectors(q, t); n = len(q); f = np.arange(n) % 5
    def predict(XA, YA, XB, l):
        m = YA.mean(0); return np.tile(m, (len(XB), 1)) if np.isinf(l) else m + XB @ XA.T @ np.linalg.solve(XA @ XA.T + l * np.eye(len(XA)), YA - m)
    pick = lambda P: np.array([max(c, key=lambda v: (round(p[v], 10), -list(c).index(v))) for p in P])
    score = [sum(Y[np.flatnonzero(f == i), pick(predict(X[f != i], Y[f != i], X[f == i], l))].sum() for i in range(5)) for l in LAMBDAS]
    l = max(range(len(LAMBDAS)), key=lambda j: (score[j], j)); return pick(predict(X, Y, T, LAMBDAS[l])), l

def test_planted_specialists():
    q, Y, _ = toy(); t, T, _ = toy(400, 1); r = Router(Panel(*vectors(q, t)), Y); c = np.arange(2)
    assert hits(T, r.route(c)).mean() == 1.0 and hits(T, r.winner(c)).mean() < .65

def test_infinite_penalty_is_one_winner():
    g = np.random.default_rng(3); q = [" ".join(g.choice(list("abcdefgh"), 4)) for _ in range(60)]; Y = (g.random((60, 7)) < .5).astype(float); r = Router(Panel(*vectors(q[:40], q[40:])), Y[:40]); c = np.array([4, 2, 6, 0])
    assert (r.winner(c) == c[Y[:40][:, c].sum(0).argmax()]).all()

def test_no_signal_falls_back():
    """Constant outcomes: every penalty ties, the largest wins, and the earliest version ships."""
    q, _, _ = toy(50); r = Router(Panel(*vectors(q[:40], q[40:])), np.ones((40, 3))); assert np.isinf(LAMBDAS[r.penalty(np.arange(3))]) and (r.route(np.array([2, 0, 1])) == 2).all()

def test_matches_direct_formula():
    for seed in range(6):
        g = np.random.default_rng(seed); q = [" ".join(g.choice([f"w{i}" for i in range(25)], 5)) for _ in range(110)]; k = np.array([int("w1" in s.split()) + int("w2" in s.split()) for s in q])
        Y = (g.random((110, 6)) < .3 + .15 * ((k[:, None] + np.arange(6)) % 3)).astype(float); r = Router(Panel(*vectors(q[:80], q[80:])), Y[:80]); c = g.permutation(6)[:5]; v, l = brute(q[:80], Y[:80], q[80:], c)
        assert r.penalty(c) == l and (r.route(c) == v).all()

def test_weights_sum_to_one_and_reproduce_prediction():
    g = np.random.default_rng(5); q = [" ".join(g.choice([f"w{i}" for i in range(15)], 4)) for _ in range(50)]; X, T = vectors(q[:40], q[40:]); Y = (g.random((40, 3)) < .5).astype(float); r = Router(Panel(X, T), Y)
    for j, l in enumerate(LAMBDAS[:-1]):
        s = np.linalg.solve(X @ X.T + l * np.eye(40), X @ T.T); w = 1 / 40 + s - s.mean(0); assert np.allclose(w.sum(0), 1) and np.allclose(w.T @ Y, r.full[j], atol=1e-9)

def test_headline_counts_match_the_released_report():
    s = np.load(G / "s2.npz"); n = list(s["names"]); X = s["X"][:, -1].astype(int).sum((0, 2)); assert X[n.index("One winner")] == 1902 and X[n.index("Fixed penalty")] == 2020
    s = np.load(G / "s2.npz"); X = s["X"][:, 3].astype(int).sum((0, 2)); assert X[n.index("One winner")] == 1888 and X[n.index("Fixed penalty")] == 1939
    s = np.load(G / "s1.npz"); n = list(s["names"]); X = s["X"][:, -1].astype(float).mean((0, 2)) * 100; assert round(X[n.index("One winner")], 2) == 68.25 and round(X[n.index("Fixed penalty")], 2) == 70.63

def test_facts_recomputed_from_saved_outcomes():
    F = json.load(open(G / "facts.json")); Z = json.load(open(G / "s4.json")); N = np.load(G / "s4.npz"); big = [i for i, z in enumerate(Z) if z["N"] > 64]; assert len(big) == 11 and sum(Z[i]["N"] for i in big) == F["s4.versions"][0]
    L = [100 * (N[f"A{i}"][-1, 1] - N[f"A{i}"][-1, 0]).mean() for i in big]; assert abs(np.mean(L) - F["s4.all.lead.all"][0]) < 1e-3 and F["s4.all.lead.all"][1] < np.mean(L) < F["s4.all.lead.all"][2]
