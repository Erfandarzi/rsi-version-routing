"""Ways to use the versions a search has accumulated.

Panel holds the question vectors only. Router fits every version on the checks once, for every penalty, and can then deploy any
subset c of the versions. Outcomes of new questions never enter. Ties go to the earliest version and to the larger penalty.
"""
import re
import numpy as np

LAMBDAS = (1, 2, 4, 8, 16, 32, np.inf)                 # an infinite penalty is one winner
KS, SMOOTH, CLUSTERS = (1, 3, 10, 30, 100, 256), (0, 10), (1, 2, 4, 8, 16)
words = lambda q: re.findall(r"\w+", q.lower())
best = lambda S: np.round(S, 12).argmax(-1)
hits = lambda Y, c: Y[np.arange(len(Y)), c]
opening = lambda *sets: [np.array([((words(q) if isinstance(q, str) else list(q)) or [""])[0] for q in s]) for s in sets]      # first word of every question

def vectors(train, test=()):
    """Unit word-count vectors. Inputs are strings or lists of word ids."""
    vocab = {}; T = [[vocab.setdefault(w, len(vocab)) for w in (words(q) if isinstance(q, str) else q)] for q in list(train) + list(test)]
    X = np.zeros((len(T), len(vocab)))
    for i, t in enumerate(T): np.add.at(X[i], t, 1)
    X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12); return X[:len(train)], X[len(train):]

def smoothers(A, B):
    """S with S @ (Y - mean) = kernel ridge prediction, one matrix per penalty."""
    w, U = np.linalg.eigh(A @ A.T); C = (B @ A.T) @ U
    return [np.zeros((len(B), len(A))) if np.isinf(l) else (C / (np.maximum(w, 0) + l)) @ U.T for l in LAMBDAS]

order = lambda A, B: np.argsort(-np.round(B @ A.T, 12), axis=1, kind="stable")
fit = lambda Y, S: Y.mean(0) + S @ (Y - Y.mean(0))
near = lambda Y, O, k, s: (Y[O[:, :k]].sum(1) + s * Y.mean(0)) / (min(k, len(Y)) + s)

class Panel:
    def __init__(p, A, B, first=None):
        f = np.arange(len(A)) % 5; p.A, p.B, p.S, p.O, p.km, p.first = A, B, smoothers(A, B), order(A, B), None, first
        p.cv = [(f != i, f == i, smoothers(A[f != i], A[f == i]), order(A[f != i], A[f == i])) for i in range(5)]

class Router:
    def __init__(r, p, Y): r.p, r.Y = p, Y; r.full = [np.round(fit(Y, S), 12) for S in p.S]; r.cv = [(va, [np.round(fit(Y[tr], S), 12) for S in Ss]) for tr, va, Ss, _ in p.cv]
    def use(r, c, l): return c[r.full[l][:, c].argmax(1)]
    def penalty(r, c):
        """Five-fold cross-validation on the same checks: the penalty whose routed answers are right most often."""
        s = [sum(hits(r.Y[va], c[P[l][:, c].argmax(1)]).sum() for va, P in r.cv) for l in range(len(LAMBDAS))]; return len(s) - 1 - int(np.argmax(s[::-1]))
    def winner(r, c): return r.use(c, -1)
    def route(r, c): return r.use(c, r.penalty(c))
    def fixed(r, c): return r.use(c, 0)
    def past(r, c): v = r.Y.sum(0)[c]; return c[v >= np.maximum.accumulate(v)]              # past winners: at least as many correct checks as every earlier version
    def top(r, c, n): return c[np.sort(np.argsort(-r.Y.sum(0)[c], kind="stable")[:n])]      # the n best scores, in order of arrival
    def lookup(r, c):
        """The simplest router: the best version for the first word of the question, with ten pseudo-checks at the mean. An unseen word gets the winner."""
        a, b = r.p.first; Y = r.Y[:, c]; mu = Y.mean(0); pick = {g: best((Y[a == g].sum(0) + 10 * mu) / ((a == g).sum() + 10)) for g in set(b.tolist())}; return c[[pick[g] for g in b.tolist()]]
    def ten(r, c): return c[best(near(r.Y[:, c], r.p.O, 10, 10))]          # ten neighbors, fixed in advance
    def neighbors(r, c):
        Y = r.Y[:, c]; score = {(i, j): sum(hits(Y[va], best(near(Y[tr], O, k, s))).sum() for tr, va, _, O in r.p.cv) for i, k in enumerate(KS) for j, s in enumerate(SMOOTH)}
        i, j = max(score, key=lambda t: (score[t], t)); return c[best(near(Y, r.p.O, KS[i], SMOOTH[j]))]
    def regions(r, c):
        """Cluster the questions, keep the best version per cluster (the routing step of Mixture-of-Prompts)."""
        p, Y = r.p, r.Y[:, c]
        if p.km is None:
            from sklearn.cluster import KMeans
            def km(A, B, g): m = KMeans(g, n_init=5, random_state=0).fit(A); return m.labels_, m.predict(B)
            p.km = {(f, g): km(p.A[tr], p.A[va], g) for f, (tr, va, _, _) in enumerate(p.cv) for g in CLUSTERS} | {(-1, g): km(p.A, p.B, g) for g in CLUSTERS}
        def use(Y, f, g): lab, new = p.km[f, g]; return np.array([best(Y[lab == u].sum(0) + 10 * Y.mean(0)) for u in range(g)])[new]
        cv = [sum(hits(Y[va], use(Y[tr], f, g)).sum() for f, (tr, va, _, _) in enumerate(p.cv)) for g in CLUSTERS]; return c[use(Y, -1, CLUSTERS[int(np.argmax(cv))])]
