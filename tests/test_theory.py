"""Both theorems against simulation, including their proofs' intermediate steps."""
import re, sys
from math import comb
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
from policies import LAMBDAS, Panel, Router
R = np.random.default_rng(7)

def profiles(kind, reps, k, G, r):
    if kind == "two": return r * (R.integers(0, 2, (reps, k, G)) - .5)
    if kind == "uniform": return r * (R.random((reps, k, G)) - .5)
    if kind == "skewed": s = (R.random((reps, k, G)) < .1).astype(float); return r * (s - .1)
    s = r * (R.random((reps, 1, G)) - .5); return np.repeat(s, k, 1) * R.choice([-1, 1], (reps, k, 1))          # strongly dependent versions

def test_one_winner_bound():
    for kind in ("two", "uniform", "skewed", "dependent"):
        for pi in (np.full(6, 1 / 6), np.array([.4, .3, .2, .1])):
            for k in (1, 4, 32, 256):
                s, c = profiles(kind, 1500, k, len(pi), .8), .3 * R.random((1500, k)); W = (c + s @ pi).max(1); g = 1 / (pi ** 2).sum()
                assert W.mean() <= c.max(1).mean() + .8 * np.sqrt(np.log(k) / (2 * g)) + 4 * W.std() / 1500 ** .5

def test_exponential_requirement():
    for kind in ("two", "uniform"):
        G, r, k = 4, 1.0, 5; d = (profiles(kind, 40000, k, G, r).max(1).mean(1)).mean(); need = np.exp(2 * G * d ** 2 / r ** 2)
        for K in range(1, int(np.floor(need)) + 1): assert (profiles(kind, 20000, K, G, r).mean(2).max(1)).mean() < d + .01

def test_sufficiency_two_point():
    for G, k in ((3, 2), (4, 3), (5, 5)):
        K = int(np.ceil(k * np.log(2))) * 2 ** G; W = profiles("two", 20000, K, G, 1.0).mean(2).max(1); assert W.mean() >= .5 * (1 - 2.0 ** (1 - k)) - 4 * W.std() / 20000 ** .5
        m = profiles("two", 200000, k, 1, 1.0).max(1).mean(); assert abs(m - .5 * (1 - 2.0 ** (1 - k))) < .005

def test_negative_association():
    """Types that trade off against each other: every version is a random permutation of a balanced vector."""
    pi = np.array([.4, .3, .2, .1]); g = 1 / (pi ** 2).sum()
    for k in (1, 8, 64, 256): s = .8 * ((np.argsort(R.random((1500, k, 4)), axis=2) < 2) - .5); W = (s @ pi).max(1); assert W.mean() <= .8 * np.sqrt(np.log(k) / (2 * g)) + 4 * W.std() / 1500 ** .5

def test_example_in_the_text():
    """Twenty equal types, each version good at each with probability 1/2: exact shares of the possible gain, as printed in the paper."""
    F = [sum(comb(20, i) for i in range(j + 1)) / 2 ** 20 for j in range(21)]; one = lambda k: 100 * (2 * sum(1 - F[j - 1] ** k for j in range(1, 21)) / 20 - 1); text = (Path(__file__).resolve().parents[1] / "sections/theory.tex").read_text()
    m = re.search(r"twenty equally common types.*?routing over five versions collects (\d+)\\%.*?One winner collects (\d+)\\% from the same five versions and (\d+)\\% from (\d+)", text); assert m, "example not found"
    assert [int(v) for v in m.groups()] == [round(100 * (1 - 2.0 ** -4)), round(one(5)), round(one(493)), 493] and 1.32 < np.sqrt(np.log(493) / np.log(32)) < 1.35

def test_cost_bound():
    """Exact conditional expectations on a finite feature space; outcomes of versions are dependent."""
    for lam in (1.0, 8.0, np.inf):
        for k in (2, 16, 64):
            G, n, d = 5, 60, 5; P = np.eye(G)[:, :d]; mu = R.random((G, k)); gap = []
            for _ in range(400):
                g, x = R.integers(G, size=n), P; X = P[g]; u = R.random((n, 1)) * .5 + R.random((n, k)) * .5; Y = (np.apply_along_axis(lambda z: z, 0, u) < 0).astype(float)
                Y = (R.random((n, k)) < mu[g]).astype(float) if k % 2 else (np.minimum(R.random((n, 1)), .999999) < mu[g]).astype(float)       # second case: one shared draw per question
                S = np.zeros((G, n)) if np.isinf(lam) else np.linalg.solve(X @ X.T + lam * np.eye(n), X @ x.T).T; w = 1 / n + S - S.mean(1, keepdims=True); f = w @ Y; v = f.argmax(1); B = w @ mu[g] - mu; b = B.max(1) - B.min(1)
                gap.append((mu[np.arange(G), v] - (mu.max(1) - b - np.sqrt(np.log(k) / 2) * np.linalg.norm(w, axis=1))).mean())
            assert np.mean(gap) >= -4 * np.std(gap) / 20

def test_smoothing_bound_for_linear_success():
    """b(x) <= L |X'w(x) - x| when any two slopes differ by at most L, with equality when the difference points along the distance."""
    for lam in (1.0, 8.0, np.inf):
        for k in (2, 50, 2000):
            n, d, L = 40, 12, .7; X = R.random((n, d)); X /= np.linalg.norm(X, axis=1, keepdims=True); x = R.random((6, d)); x /= np.linalg.norm(x, axis=1, keepdims=True)
            S = np.zeros((6, n)) if np.isinf(lam) else np.linalg.solve(X @ X.T + lam * np.eye(n), X @ x.T).T; w = 1 / n + S - S.mean(1, keepdims=True); assert np.allclose(w.sum(1), 1) and ((w ** 2).sum(1) <= 1 / n + 1 / (4 * lam) + 1e-12).all()
            D = R.normal(size=(d, k)); D *= L / 2 * R.random(k) / np.linalg.norm(D, axis=0); shared = 5 * R.normal(size=(d, 1)); B = shared + D; a = R.normal(size=k); r = w @ X - x; E = w @ (a + X @ B) - (a + x @ B); b = E.max(1) - E.min(1)      # a slope shared by all versions cancels
            assert (b <= L * np.linalg.norm(r, axis=1) + 1e-9).all()
            for i in range(6): u = L * r[i] / np.linalg.norm(r[i]); P = np.stack([shared[:, 0] + u, shared[:, 0]], 1); E = w[i] @ (X @ P) - x[i] @ P; assert np.isclose(E.max() - E.min(), L * np.linalg.norm(r[i]))

def test_cost_bound_for_the_algorithm_as_run():
    """The released router: penalty picked by five-fold cross-validation on the same checks, then a refit. The loss passes b + tau |w| on at most a share 1/n of the questions."""
    n, m, d = 100, 60, 12
    for k in (2, 24):
        tau, over, gap, seen = np.sqrt(2 * np.log(k * len(LAMBDAS) * n)), [], [], set()
        for rep in range(40):
            X = R.poisson(.4, (n + m, d)) + 1e-9; X /= np.linalg.norm(X, axis=1, keepdims=True); mu = np.clip(.5 + X @ R.normal(0, .5 if rep % 2 else .05, (d, k)), 0, 1); Y = (R.random((n, 1)) < mu[:n]).astype(float) if rep % 4 < 2 else (R.random((n, k)) < mu[:n]).astype(float)
            p = Panel(X[:n], X[n:]); r = Router(p, Y); c = np.arange(k); l = r.penalty(c); v = r.route(c); seen.add(l); S = p.S[l]; w = 1 / n + S - S.mean(1, keepdims=True); B = w @ mu[:n] - mu[n:]; loss = mu[n:].max(1) - mu[n:][np.arange(m), v]; bound = B.max(1) - B.min(1) + tau * np.linalg.norm(w, axis=1)
            over += list(loss > bound + 1e-9); gap += list(bound + 1 / n - loss)
        assert np.mean(over) <= 1 / n and np.mean(gap) >= 0 and len(seen) > 1
