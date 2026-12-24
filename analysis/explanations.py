"""Facts behind the explanations in the text, so that a reason is checked like a number. Writes generated/explain.json.

1. Repairs and breaks fall on different kinds of question: for every kept edit of a greedy TREC loop, the sign of a type is read off one half of its questions
   and the net change is measured on the other half (even and odd index, then swapped). Loops and the measured questions are resampled 10,000 times.
2. How far the words of a question say which version is right: correlation of predicted and true differences between versions on the test half, penalty 1.
3. In which pools one winner is strong on every common type, and where the accuracy of routing stops growing.
4. Length of the winner on the new solvers, and how the right answers that the strict grader refuses are written.
5. How far the best discarded version for a common type is ahead of the winner on it, how often it never held the best score, and how much routing uses versions that no run had shipped.
6. What the versions that no run had shipped add to routing over the shipped ones.
"""
import collections, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from data import *; from policies import *; from boot import cluster
COMMON, HALVES, K = ("DESC", "ENTY", "HUM", "LOC", "NUM"), ((slice(0, None, 2), slice(1, None, 2)), (slice(1, None, 2), slice(0, None, 2))), {}
put = lambda k, v, b=None: K.__setitem__(k, [round(float(v), 6)] + ([] if b is None else [round(float(x), 6) for x in np.percentile(b, [2.5, 97.5])]))

def split_by_sign(D, lab, types=COMMON):
    """D: edits x questions in {-1, 0, 1}. Per question, the summed change and the number of edits, for types that gained (0) and lost (1) on the other half."""
    A, N = np.zeros((2, D.shape[1])), np.zeros((2, D.shape[1]))
    for t in types:
        for f, h in HALVES:
            m, o = np.zeros(D.shape[1], bool), np.zeros(D.shape[1], bool); m[f] = o[h] = True; s = D[:, m & (lab == t)].sum(1); q = o & (lab == t)
            for j, e in enumerate((s > 0, s < 0)): A[j, q] += D[e][:, q].sum(0); N[j, q] += e.sum()
    return A, N

def edits_by_type():
    pan, R = loops(); D = questions()["trec"]; R = [r for r in R if r["task"] == "trec" and r["series"] != "gated" and len(r["path"]) > 1]; series = [r["series"] for r in R]
    lab = {p: np.array([D[i]["answer"].split(":")[0] for i in pan[p]["ids"]]) for p in {r["pid"] for r in R}}; same = [tag(json.dumps(pan[r["pid"]]["ids"])) for r in R]
    E = [np.diff(np.stack([bits(r["bits"][v]) for v in r["path"]]), axis=0) for r in R]
    for name, first in (("all", 1), ("late", 5)):
        A, N = zip(*(split_by_sign(e[first - 1:], lab[r["pid"]]) for e, r in zip(E, R))); A, N = np.array(A), np.array(N); put(f"by_type.{name}.edits", sum(len(e[first - 1:]) for e in E))
        for j, (k, sign) in enumerate((("gain", 100), ("lost", -100))): put(f"by_type.{name}.{k}", sign * A[:, j].sum() / N[:, j].sum(), sign * cluster(A[:, j], N[:, j], series, same))

def words_and_growth():
    Z = json.load(open(OUT / "s4.json")); N4 = np.load(OUT / "s4.npz"); H = json.load(open(OUT / "heat.json")); at = {(z["solver"], z["task"], z["pid"]): i for i, z in enumerate(Z)}
    dc = lambda M: M - M.mean(0) - M.mean(1, keepdims=True) + M.mean(); C, rising, peak, weak = {}, [], [], {}
    for g in pools(65):
        X, _ = vectors(g["panel"]["tokens"]); Y, i = g["Y"], at[g["solver"], g["task"], g["pid"]]
        C[i] = np.mean([np.corrcoef(dc(fit(Y[f], smoothers(X[f], X[h])[0])).ravel(), dc(Y[h]).ravel())[0, 1] for f, h in HALVES]); a = N4[f"A{i}"][:, 1].mean(1); ks = Z[i]["ks"]
        if g["task"] == "gsm8k": peak.append(ks[int(a.argmax())]); rising.append(-1)
        else: rising.append(int((np.diff(a) > 0).all()))
        if str(i) in H: weak[i] = min(H[str(i)][f"winner|{t}"] for t in COMMON)
    m, c = [C[i] for i in C if Z[i]["task"] == "gsm8k"], [C[i] for i in C if Z[i]["task"] != "gsm8k"]; assert len(m) == 2 and len(c) == 9 and len(weak) == 7
    put("words.math", np.mean(m)); put("words.class", np.mean(c)); put("words.math.max", max(m)); put("words.class.min", min(c)); put("rising.class", sum(r == 1 for r in rising)); put("peak.math.min", min(peak)); put("peak.math.max", max(peak))
    q = [i for i in weak if Z[i]["solver"] == "qwen3.5-4b"]; assert len(q) == 1; put("weak.qwen35", weak[q[0]]); put("weak.others", max(v for i, v in weak.items() if i not in q)); put("weak.others.min", min(v for i, v in weak.items() if i not in q))

def new_solvers():
    C, key = new_models(), json.load(open(RAW / "key.json"))["gsm8k"]; j = np.arange(256, 768)
    for (task, model), c in C.items():
        w = Router(Panel(*vectors(c["q"][:256], c["q"][256:])), c["Y"][:256]); v = np.arange(c["Y"].shape[1]); L = c["tok"][j].mean(0); win = w.winner(v)[0]; put(f"length.{task}.{model}.longest", L[win] == L.max()); put(f"length.{task}.{model}.shortest", L[win] == L.min())
        if (task, model) == ("gsm8k", "qwen"): ch = w.route(v); ok = c["Y"][j, ch] > 0
    with tarfile.open(RAW / "qwen-math/records.tar.gz") as t: files = {m.name: json.load(t.extractfile(m)) for m in t if re.search(r"output/gsm8k-\d\d\.json$", m.name)}
    rows, kinds = [files[n] for n in sorted(files)], collections.Counter()
    for v, i in zip(ch[ok], j[ok]):
        last = (rows[v][i]["text"].strip().splitlines() or [""])[-1].strip()
        if not re.fullmatch(r"####\s*-?[\d,]*\.?\d+", last): kinds["none" if "####" not in rows[v][i]["text"] else "words"] += 1
    put("marker.refused", sum(kinds.values())); put("marker.none", kinds["none"]); put("marker.words", kinds["words"])

def experts():
    """Among the versions that one winner discards, the best one for each common type: chosen on one half of the questions, scored on the other, then swapped.
    Also the versions that no run had shipped, and how many questions routing sends to them."""
    D, rows, never, share, count = questions()["trec"], [], [], [], np.zeros(2, int)
    for g in pools(65):
        Y, N, rng = g["Y"], g["Y"].shape[1], np.random.default_rng(20261222); X, _ = vectors(g["panel"]["tokens"]); seqs = [np.array(list(dict.fromkeys(v for j in rng.permutation(len(g["lists"])) for v in g["lists"][j]))) for _ in range(100)]
        assert None not in g["shipped"]; left = ~np.isin(np.arange(N), g["shipped"]); count += (~left).sum(), left.sum()
        for f, h in HALVES: r = Router(Panel(X[f], X[h]), Y[f]); share.append(np.mean([left[r.route(q)].mean() for q in seqs]))
        if g["task"] != "trec": continue
        lab, P = np.array([D[i]["answer"].split(":")[0] for i in g["panel"]["ids"]]), np.zeros((6, 600))      # right answers of the winner, then of the five experts
        for f, h in HALVES:
            C, mu, n = Y[f], Y[f].mean(0), Y[f].sum(0); w, S = int(best(mu)), []
            for t in COMMON: a = (C[lab[f] == t].sum(0) + 10 * mu) / ((lab[f] == t).sum() + 10); a[w] = -1; S.append(int(best(a)))
            P[0, h], P[1:, h] = Y[h][:, w], Y[h][:, S].T; never.append(np.mean([~np.isin(S, q[n[q] >= np.maximum.accumulate(n[q])]) for q in seqs]))
        rows.append((P, np.stack([lab == t for t in COMMON]), tag(json.dumps(g["panel"]["ids"]))))
    assert len(share) == 22 and len(rows) == 7; put("shipped.versions", count[0]); put("shipped.discarded", count[1]); put("shipped.routed", 100 * np.mean(share)); put("expert.never", 100 * np.mean(never))
    A = 100 * np.mean([P @ T.T / T.sum(1) for P, T, _ in rows], 0); put("expert.overall", 100 * np.mean([(P[1:] - P[0]).mean() for P, *_ in rows]))
    for u, name in enumerate(("winner",) + COMMON): [put(f"expert.{name}.{t}", A[u, j]) for j, t in enumerate(COMMON)]
    rng = np.random.default_rng(1); W = {s: rng.multinomial(600, np.full(600, 1 / 600), size=10000).astype(float) for s in sorted({s for *_, s in rows})}       # pools on the same questions share the draw
    G = 100 * np.mean([np.stack([W[s] @ ((P[1:] - P[0]) * m).T / (W[s] @ m)[:, None] for m in T.astype(float)], 2) for P, T, s in rows], 0); own = np.eye(5, dtype=bool); M = A[1:] - A[0]
    put("expert.own", M[own].mean(), G[:, own].mean(1)); put("expert.other", M[~own].mean(), G[:, ~own].mean(1)); [put(f"expert.gain.{t}", M[j, j], G[:, j, j]) for j, t in enumerate(COMMON)]

def shipped():
    """Routing over only the versions that the runs shipped, against one winner and routing over all versions, over the others and over random sets as large. Orders and halves of study 4."""
    A, sets = [], []
    for g in pools(65):
        Y, N, rng, B = g["Y"], g["Y"].shape[1], np.random.default_rng(20261222), np.zeros((6, 600)); X, _ = vectors(g["panel"]["tokens"]); own = np.isin(np.arange(N), g["shipped"])
        seqs = [np.array(list(dict.fromkeys(v for j in rng.permutation(len(g["lists"])) for v in g["lists"][j]))) for _ in range(100)]
        for f, h in HALVES:
            r, T = Router(Panel(X[f], X[h]), Y[f]), Y[h]
            for q in seqs: s = q[own[q]]; B[:, h] += np.stack([hits(T, v) for v in (r.winner(q), r.route(q), r.winner(s), r.route(s), r.route(q[~own[q]]), r.route(q[np.sort(rng.choice(N, len(s), replace=False))]))]) / len(seqs)
        A.append(100 * B); sets.append(tag(json.dumps(g["panel"]["ids"])))
    A = np.array(A); assert A.shape == (11, 6, 600); [put(f"shipped.{n}", A[:, i].mean()) for i, n in enumerate(("one_winner_all", "routing_all", "one_winner", "routing", "routing_others", "routing_random"))]
    rng = np.random.default_rng(1); W = {s: rng.multinomial(600, np.full(600, 1 / 600), size=10000) / 600 for s in sorted(set(sets))}      # pools on the same questions share the draw
    for n, a, b in (("lead", 3, 0), ("added", 1, 3), ("over_random", 3, 5), ("all_over_random", 1, 5)): D = A[:, a] - A[:, b]; put(f"shipped.{n}", D.mean(), np.mean([W[s] @ d for d, s in zip(D, sets)], 0))
    put("shipped.added.pools", ((A[:, 1] - A[:, 3]).mean(1) > 1e-6).sum()); [put(f"shipped.added.{i}", d) for i, d in enumerate((A[:, 1] - A[:, 3]).mean(1))]

if __name__ == "__main__":
    edits_by_type(); words_and_growth(); new_solvers(); experts(); shipped(); json.dump(K, open(OUT / "explain.json", "w"), indent=0)
    for k, v in K.items(): print(k, *(f"{x:.3f}" for x in v))
