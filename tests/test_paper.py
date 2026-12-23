"""The paper against its data: the number checker works, the studies agree with each other, and the other routers do what the text says."""
import json, shutil, subprocess, sys
from pathlib import Path
import numpy as np, pytest
R = Path(__file__).resolve().parents[1]; A, G = R / "analysis", R / "generated"; sys.path.insert(0, str(A))
from policies import CLUSTERS, KS, SMOOTH, Panel, Router, vectors
F = json.load(open(G / "facts.json")); check = lambda root: subprocess.run([sys.executable, "-I", str(A / "check_text.py"), str(root)], capture_output=True, text=True)

def test_every_number_in_the_text():
    r = check(R); assert r.returncode == 0, r.stdout

@pytest.mark.parametrize("file,old,new", [
    ("abstract", r"\val{6.0}{s4.all.lead.all}", r"\val{6.1}{s4.all.lead.all}"), ("results", r"\ci{5.0}{7.0}{s4.all.lead.all}", r"\ci{5.0}{7.1}{s4.all.lead.all}"),
    ("results", r"\val{nine}{s4.ceiling32}", r"\val{ten}{s4.ceiling32}"), ("intro", "Theory explains both sides.", "Theory explains both sides and gains 7.3 points.")])
def test_checker_catches_a_wrong_number(tmp_path, file, old, new):
    shutil.copytree(R / "sections", tmp_path / "sections"); (tmp_path / "generated").symlink_to(G); p = tmp_path / f"sections/{file}.tex"; t = p.read_text(); assert old in t; p.write_text(t.replace(old, new, 1)); assert check(tmp_path).returncode == 1

def test_studies_agree():
    """Studies 6 and 7 use ten and twenty of the hundred orders of study 4, so their leads must agree closely."""
    assert abs(F["s6.version_routing.lead.all"][0] - F["s4.all.lead.all"][0]) < .15 and abs(F["few.300.all"][0] - F["s4.all.lead.all"][0]) < .15
    for k in (8, 16, 32, 64): assert abs(F[f"few.300.{k}"][0] - F[f"s4.all.lead.{k}"][0]) < .35

def test_versions_needed_to_match():
    Z = json.load(open(G / "s4.json")); N = np.load(G / "s4.npz"); big = [i for i, z in enumerate(Z) if z["N"] > 64]; ks = [k for k in Z[big[0]]["ks"] if k <= 64]
    c = np.array([[np.mean([100 * N[f"A{i}"][Z[i]["ks"].index(k), j].mean() for i in big]) for k in ks] for j in (0, 1)]); assert (np.diff(c[0]) > 0).all()
    for k in (2, 4, 8): assert abs(2 ** np.interp(c[1][ks.index(k)], c[0], np.log2(ks)) - F[f"match.{k}"][0]) < .02
    full = np.mean([100 * N[f"A{i}"][-1, 0].mean() for i in big]); assert c[0].max() < c[1][ks.index(16)] and full < c[1][ks.index(16)]

def data(seed, n=110, k=6):
    g = np.random.default_rng(seed); q = [" ".join(g.choice([f"w{i}" for i in range(20)], 5)) for _ in range(n)]; h = np.array([int("w1" in s.split()) + 2 * int("w2" in s.split()) for s in q]); Y = (g.random((n, k)) < .3 + .15 * ((h[:, None] + np.arange(k)) % 3)).astype(float)
    X, T = vectors(q[:80], q[80:]); return X, T, Y[:80], g.permutation(k)[:5]

def test_neighbors_against_a_plain_loop():
    def guess(XA, YA, x, k, s):
        near = sorted(range(len(XA)), key=lambda i: (-round(float(XA[i] @ x), 12), i))[:k]; return [(sum(YA[i, v] for i in near) + s * YA[:, v].mean()) / (len(near) + s) for v in range(YA.shape[1])]
    pick = lambda p: max(range(len(p)), key=lambda v: (round(p[v], 12), -v))
    for seed in range(3):
        X, T, Y, c = data(seed); Yc = Y[:, c]; f = np.arange(80) % 5; score = {(i, j): sum(Yc[u, pick(guess(X[f != f[u]], Yc[f != f[u]], X[u], k, s))] for u in range(80)) for i, k in enumerate(KS) for j, s in enumerate(SMOOTH)}
        i, j = max(score, key=lambda t: (score[t], t)); assert (Router(Panel(X, T), Y).neighbors(c) == np.array([c[pick(guess(X, Yc, x, KS[i], SMOOTH[j]))] for x in T])).all()

def test_regions_against_a_plain_loop():
    from sklearn.cluster import KMeans
    X, T, Y, c = data(4); Yc = Y[:, c]; f = np.arange(80) % 5
    def use(XA, YA, XB, g):
        m = KMeans(g, n_init=5, random_state=0).fit(XA); lab, new = m.labels_, m.predict(XB); return [max(range(5), key=lambda v: (round(YA[lab == u][:, v].sum() + 10 * YA[:, v].mean(), 12), -v)) for u in new]
    score = [sum(Yc[u, v] for i in range(5) for u, v in zip(np.flatnonzero(f == i), use(X[f != i], Yc[f != i], X[f == i], g))) for g in CLUSTERS]; assert (Router(Panel(X, T), Y).regions(c) == c[use(X, Yc, T, CLUSTERS[int(np.argmax(score))])]).all()
