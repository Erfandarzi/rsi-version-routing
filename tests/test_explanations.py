"""The reasons that the paper gives, and the bootstrap behind its intervals, checked by independent and simpler code."""
import json, sys
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R / "analysis"))
from boot import cluster
from data import bits, loops, optimizers, questions
from explanations import COMMON, split_by_sign
from policies import Panel, Router, hits, vectors
F = json.load(open(R / "generated/facts.json")); X = json.load(open(R / "generated/explain.json"))

def rates(D, lab): A, N = split_by_sign(D, lab, sorted(set(lab))); return 100 * A.sum(1) / N.sum(1)

def test_types_that_do_not_matter_show_no_gain_and_no_loss():
    g = np.random.default_rng(0); lab = g.choice(list("abcde"), 600); D = g.choice([-1, 0, 1], p=[.1, .8, .1], size=(4000, 600))
    assert np.abs(rates(D, lab)).max() < .3                                  # sorting by the sign on one half must not create an effect on the other

def test_types_that_matter_are_found_with_their_size():
    g = np.random.default_rng(1); lab = g.choice(list("ab"), 600); D = np.where(lab == "a", g.random((4000, 600)) < .10, -(g.random((4000, 600)) < .06).astype(int)).astype(int)
    up, down = rates(D, lab); assert abs(up - 10) < .3 and abs(down + 6) < .3

def test_gain_and_loss_by_type_with_a_plain_loop():
    pan, L = loops(); D = questions()["trec"]; got = {"gain": [0, 0], "lost": [0, 0]}
    for r in L:
        if r["task"] != "trec" or r["series"] == "gated": continue
        lab = [D[i]["answer"].split(":")[0] for i in pan[r["pid"]]["ids"]]
        for k, (u, v) in enumerate(zip(r["path"], r["path"][1:]), 1):
            if k < 5: continue
            d = bits(r["bits"][v]) - bits(r["bits"][u])
            for t in COMMON:
                q = [[i for i in range(600) if lab[i] == t and i % 2 == h] for h in (0, 1)]
                for a, b in (q, q[::-1]):
                    s = sum(d[i] for i in a)
                    if s: key = "gain" if s > 0 else "lost"; got[key][0] += sum(d[i] for i in b) * np.sign(s); got[key][1] += len(b)
    for k, (a, n) in got.items(): assert abs(100 * a / n - X[f"by_type.late.{k}"][0]) < 1e-4

def test_cluster_equals_a_plain_bootstrap():
    g = np.random.default_rng(2); D = g.normal(1, 2, (12, 40)) + g.normal(0, 1, (12, 1)) + g.normal(0, 1, 40); n = g.integers(1, 4, (12, 1)); s = np.array([0] * 7 + [1] * 5); q = np.array(["a", "b"] * 6); out = []
    for _ in range(4000):
        w = {p: g.integers(40, size=40) for p in "ab"}; runs = np.concatenate([g.choice(np.flatnonzero(s == u), (s == u).sum()) for u in (0, 1)]); out.append(sum(D[r, w[q[r]]].mean() for r in runs) / sum(n[r, 0] for r in runs))
    a, b = np.percentile(cluster(D, n, s, q), [2.5, 50, 97.5]), np.percentile(out, [2.5, 50, 97.5]); assert np.abs(a - b).max() < .06, (a, b)

def test_optimizer_interval_with_a_plain_bootstrap():
    g = np.random.default_rng(3); D = {}
    for r in optimizers():
        if r["group"] != "gepa_partial": continue
        t = r["tokens"][r["n"]:]; w = Router(Panel(*vectors(t[::2], t[1::2])), r["G"][::2]); c = np.arange(r["G"].shape[1]); D.setdefault(r["task"], []).append(100 * (hits(r["G"][1::2], w.route(c)) - hits(r["G"][1::2], w.winner(c))))
    D = {t: np.array(d) for t, d in D.items()}; n = sum(len(d) for d in D.values()); out = [sum(d[g.integers(len(d), size=len(d))][:, g.integers(300, size=300)].mean(1).sum() for d in D.values()) / n for _ in range(4000)]
    v, lo, hi = F["opt.gepa_partial.retest.lead"]; assert n == 16 and abs(sum(d.mean(1).sum() for d in D.values()) / n - v) < 1e-4; assert abs(np.percentile(out, 2.5) - lo) < .15 and abs(np.percentile(out, 97.5) - hi) < .15
