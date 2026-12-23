"""Figure 1: five real test questions, the versions that answer them, and whether each answer is right. Everything shown is computed from the records of one pool."""
import math
from data import *; from policies import *; from draw import *
FIG = Path(__file__).resolve().parents[1] / "figures"; SOLVER, PANEL, D = "qwen2.5-7b", "e19a", questions()["trec"]
Q = ("What is acetaminophen ?", "Who is the mayor of Marbella ?", "How much does a poodle weigh ?", "Where was George Washington born ?", "What are fingernails made of ?"); HUE = ("#0072B2", "#C98A00", "#B0478C", "#00936B", "#5AAFE6")

def example():
    """One winner and version routing in the pool, learned on one half of the 600 questions and scored on the other, then swapped (as in Table 1). Versions are numbered from 1, the original."""
    g = next(g for g in pools() if g["task"] == "trec" and g["solver"] == SOLVER and g["pid"].startswith(PANEL)); Y, q = g["Y"], [D[i]["question"] for i in g["panel"]["ids"]]; X, _ = vectors(g["panel"]["tokens"]); c = np.arange(Y.shape[1]); win, rou = np.zeros(600, int), np.zeros(600, int)
    for f, h in ((slice(0, None, 2), slice(1, None, 2)), (slice(1, None, 2), slice(0, None, 2))): r = Router(Panel(X[f], X[h]), Y[f]); win[h], rou[h] = r.winner(c), r.route(c)
    k = [q.index(s) for s in Q]; assert len(set(win[k])) == 1                       # one version answers all five on the left
    return dict(rows=[dict(text=q[i].replace(" ?", "?"), v=int(rou[i]) + 1, one=bool(Y[i, win[i]]), routed=bool(Y[i, rou[i]])) for i in k], best=int(win[k[0]]) + 1, N=Y.shape[1], runs=len(g["lists"]), acc=(100 * hits(Y, win).mean(), 100 * hits(Y, rou).mean()), Y=Y, q=q, win=win, rou=rou, right=[int(Y[i].sum()) for i in k])

def draw(E, out):
    R = E["rows"]; order = sorted(r["v"] for r in R); C = dict(zip(order, HUE)); assert len(C) == 5; W, H = 236, 169; A = Art(W, H); tint = lambda c, a=.86: mix(c, "#FFFFFF", a); dark = lambda c: mix(c, INK, .35); fs = 6.6; pw = max(A.width(r["text"], fs, "m") for r in R) + 9; px = (W - pw) / 2
    # top: one model writes many versions of its instruction
    A.text(0, 7, "Self-improvement", 8, INK, "b"); A.text(W, 7, f"one model, {E['N']} versions of its instruction", 6.8, GREY, anchor="end"); sy = 25; A.rect(0, sy - 8, 25, 16, 4, INK); A.text(12.5, sy + 2.6, "LLM", 7.4, "#FFFFFF", "b", "middle"); A.arrow(27.5, sy, 37.5, sy, INK, 1)
    show = [1, 0, order[0], 0, order[1], order[2], 0, order[3], order[4], 0, E["best"], 0]
    for v, x in zip(show, (45.5 + 16.2 * i for i in range(12))):
        on = v in C or v == E["best"]; c = C.get(v, INK if on else MID); A.sheet(x, sy, 10.5, 14, c, sw=1.1 if on else .8, fill=tint(c) if on else "#FFFFFF")
        if v: A.text(x, sy + 15.2, f"v{v}", fs, dark(c) if on else GREY, "s" if on else "r", "middle")
    e, b = W - 1, sy + 21; A.path(f"M{e - 5} {sy}H{e - 3}Q{e} {sy} {e} {sy + 3}V{b - 3}Q{e} {b} {e - 3} {b}H15.5Q12.5 {b} 12.5 {b - 3}V{sy + 11.5}", MID, .9); A.head(12.5, sy + 9.2, -math.pi / 2, MID, 3)
    # below: two ways to use them
    hy, y0, dy = 63, 79, 15.4; my = y0 + 2 * dy; lx, rx = 9.5, 216.5; A.text(0, hy, "One winner", 8.6, GREY, "b"); A.text(W / 2, hy, "Questions", 6.8, GREY, anchor="middle"); A.text(W, hy, "Version routing", 8.6, TEAL, "b", "end")
    for i, r in enumerate(R):
        y = y0 + i * dy; c = C[r["v"]]; A.flow(px - 13, y, lx + 10.5, my, MID, 1.5); A.flow(px + pw + 13, y, rx - 7, y0 + order.index(r["v"]) * dy, c, 1.8); A.rect(px, y - 6.2, pw, 12.4, 6.2, tint(c)); A.text(W / 2, y + 2.3, r["text"], fs, INK, "m", "middle")
        for x, ok in ((px - 7, r["one"]), (px + pw + 7, r["routed"])): (A.tick if ok else A.cross)(x, y, 4.4, INK if ok else ORANGE)
    A.sheet(lx, my, 17, 22, INK, sw=1.2, fill=tint(INK, .9)); A.text(lx, my + 19.3, f"v{E['best']}", 6.9, INK, "s", "middle")
    for i, v in enumerate(order): A.sheet(rx, y0 + i * dy, 9.4, 12, C[v], sw=1.1, fill=tint(C[v])); A.text(W, y0 + i * dy + 2.3, f"v{v}", fs, dark(C[v]), "s", "end")
    y = y0 + 5 * dy + 3; A.rect(px, y - 6.2, pw, 12.4, 6.2, FAINT); A.text(W / 2, y + 2.3, "All 600 questions", fs, INK, "m", "middle"); A.text(px - 4, y + 3, f"{E['acc'][0]:.1f}%", 8.4, GREY, "b", "end"); A.text(px + pw + 4, y + 3, f"{E['acc'][1]:.1f}%", 8.4, TEAL, "b"); A.save(out)

if __name__ == "__main__":
    E = example(); draw(E, FIG / "fig_method"); print({k: E[k] for k in ("rows", "best", "N", "runs", "acc", "right")})
