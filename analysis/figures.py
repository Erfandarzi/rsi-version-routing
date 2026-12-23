"""Figures 2 and 3 and the appendix figure, from generated/facts.json."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import matplotlib as mpl; mpl.use("Agg")
import matplotlib.pyplot as plt, matplotlib.ticker, numpy as np
from matplotlib import font_manager as fm
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
R = Path(__file__).resolve().parents[1]; F = json.load(open(R / "generated/facts.json")); P = json.load(open(R / "generated/pools.json")); O = R / "figures"
from draw import F as LATO, GREY, INK, ORANGE, TEAL, MID as PALE
for n in ("Regular", "Bold", "Italic"): fm.fontManager.addfont(str(LATO / f"Lato-{n}.ttf"))
mpl.rcParams.update({"font.family": "Lato", "font.size": 7.6, "axes.titlesize": 8.4, "axes.labelsize": 7.6, "xtick.labelsize": 7.2, "ytick.labelsize": 7.2, "axes.edgecolor": GREY, "axes.labelcolor": INK, "xtick.color": GREY, "ytick.color": GREY, "xtick.labelcolor": INK, "ytick.labelcolor": INK, "axes.linewidth": .7, "xtick.major.width": .7, "ytick.major.width": .7, "xtick.major.size": 2.6, "ytick.major.size": 2.6, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "axes.titlelocation": "left", "axes.titleweight": "bold", "axes.titlepad": 7, "text.color": INK})
g = lambda k: F[k][0]
def save(f, n): f.savefig(O / f"{n}.pdf"); f.savefig(O / f"{n}.png", dpi=300); plt.close(f); print(n)
def panel(ax, xs, labels, win, rou, lo, hi, best, title, gap, dotted):
    x = np.array(xs, float); n = len(x)
    for y, c, m, z in ((best, PALE, None, 2), (win, GREY, "s", 3), (rou, TEAL, "o", 4)):
        kw = dict(color=c, zorder=z, clip_on=False, lw=1.7 if m else 1.1); mk = dict(marker=m, ms=4.4 if m == "o" else 3.9, mec="white", mew=.6) if m else {}
        ls = "-" if m else (0, (3, 2)); s = n - 1 if dotted else n; ax.plot(x[:s], y[:s], ls=ls, **kw, **mk)
        if dotted: ax.plot(x[-2:], y[-2:], ls=(0, (1, 1.2)), **{**kw, "zorder": z - .5}); ax.plot(x[-1:], y[-1:], ls="none", **kw, **mk)
    ax.fill_between(x, np.array(win) + lo, np.array(win) + hi, color=TEAL, alpha=.16, lw=0, zorder=1); ax.set_xticks(x, labels); ax.set_title(title); ax.set_xlim(x[0], x[-1]); ax.margins(y=.05)
    ax.annotate("", (x[-1] + gap, rou[-1]), (x[-1] + gap, win[-1]), arrowprops=dict(arrowstyle="<->", color=INK, lw=.8, shrinkA=0, shrinkB=0, mutation_scale=6), annotation_clip=False); ax.text(x[-1] + 1.55 * gap, (rou[-1] + win[-1]) / 2, f"+{rou[-1] - win[-1]:.1f}", va="center", fontweight="bold", fontsize=8.2)
fig, A = plt.subplots(1, 4, figsize=(6.75, 1.92), width_ratios=(1.38, 1, 1, 1)); K = [1, 2, 4, 8, 16, 32, 64, "all"]; q = lambda n, i=0: [F[f"s4.all.{n}.{k}"][i] for k in K]
panel(A[0], range(8), K, q("winner"), q("routing"), q("lead", 1), q("lead", 2), q("best"), "a  Many searches", .30, True); A[0].set_ylabel("Accuracy (%)")
A[0].text(5.15, q("routing")[5] + 1.6, "version routing", color=TEAL, fontweight="bold", ha="right"); A[0].text(4.9, q("winner")[5] - 3.2, "one winner", color=GREY, fontweight="bold", ha="left"); A[0].annotate("best single version*", (3.0, q("best")[3]), (3.2, 41.2), color="#8A93A0", ha="left", fontsize=7.2, arrowprops=dict(arrowstyle="-", color=PALE, lw=.7, shrinkB=1.5))
D = ["1", "2", "4", "8", "12", "all"]
for ax, s, t in ((A[1], "s1", "b  One search"), (A[2], "s2", "c  New solvers"), (A[3], "s8", "d  Second test")):
    h = lambda n, i=0: [F[f"{s}.{n}.{d}"][i] if f"{s}.{n}.{d}" in F else 0 for d in D]; panel(ax, range(6), D, h("one_winner"), h("version_routing"), h("version_routing.lead", 1), h("version_routing.lead", 2), h("best_single_version"), t, .22, False)
for a in A: a.set_xlabel("Versions kept")
A[0].set_yticks([35, 40, 45, 50, 55, 60]); A[1].set_yticks([64, 66, 68, 70, 72]); A[2].set_yticks([56, 58, 60, 62, 64, 66]); A[3].set_yticks([42, 46, 50, 54, 58]); fig.subplots_adjust(left=.062, right=.948, top=.87, bottom=.205, wspace=.50); save(fig, "fig_results")
# where the lead comes from
fig, ax = plt.subplots(figsize=(3.25, 1.42)); K = [4, 8, 16, 32, 64, "all"]; lo, up = (np.array([g(f"s4.all.{n}.{k}") for k in K]) for n in ("lead_past", "over_past")); LIGHT = "#93C3BC"
ax.bar(range(6), lo, .64, color=LIGHT, label="past winners"); ax.bar(range(6), up, .64, bottom=lo, color=TEAL, edgecolor="white", lw=.8, label="versions that never won"); ax.text(5, lo[-1] / 2, f"{lo[-1]:.1f}", ha="center", va="center", fontweight="bold", fontsize=7.6); ax.text(5, lo[-1] + up[-1] / 2, f"{up[-1]:.1f}", ha="center", va="center", fontweight="bold", fontsize=7.6, color="white")
h, l = ax.get_legend_handles_labels(); ax.legend(h[::-1], l[::-1], loc="upper left", bbox_to_anchor=(.02, 1.0), frameon=False, fontsize=7.6, handlelength=.9, handleheight=.9, handletextpad=.6, labelspacing=.55); ax.set_xticks(range(6), K); ax.tick_params(axis="x", length=0); ax.set_yticks([0, 2, 4, 6]); ax.set_ylim(0, 6.3); ax.set_xlabel("Versions kept"); ax.set_ylabel("Lead of routing (points)"); fig.subplots_adjust(left=.112, right=.995, top=.975, bottom=.235); save(fig, "fig_source")
# why
fig, A = plt.subplots(1, 3, figsize=(6.75, 2.12), width_ratios=(1, 1.12, .92)); ax = A[0]; k = np.arange(1, 9); up, dn = [g(f"edits.{i}.repairs") for i in k], [g(f"edits.{i}.breaks") for i in k]
ax.bar(k, up, .68, color=TEAL); ax.bar(k, [-d for d in dn], .68, color=ORANGE); ax.axhline(0, color=INK, lw=.7); ax.plot(k, np.subtract(up, dn), color=INK, marker="o", ms=3.6, mec="white", mew=.6, lw=1.2)
ax.set_yticks([-40, 0, 40, 80], ["40", "0", "40", "80"]); ax.set_ylim(-58, 92); ax.set_xticks(k); ax.set_xlabel("Kept edit"); ax.set_ylabel("Questions (of 600)"); ax.set_title("a  Repairs and breaks"); ax.text(8.5, 60, "repaired", color=TEAL, fontweight="bold", ha="right"); ax.text(8.5, -51, "broken", color=ORANGE, fontweight="bold", ha="right")
ax.annotate("net", (1.0, up[0] - dn[0]), (1.62, 60), fontsize=7.4, arrowprops=dict(arrowstyle="-", color=INK, lw=.6, shrinkB=2)); ax.tick_params(axis="x", length=0); ax.spines["bottom"].set_visible(False)
ax = A[1]; T = ["DESC", "ENTY", "HUM", "LOC", "NUM"]; NM = ["Description", "Entity", "Person", "Place", "Number"]; M = np.array([[g(f"heat.{u}.{t}") - g(f"heat.winner.{t}") for t in T] for u in T]); cm = LinearSegmentedColormap.from_list("d", [ORANGE, "#F3C9A0", "#FFFFFF", "#8FC7C0", TEAL]); ax.imshow(M, cmap=cm, norm=TwoSlopeNorm(0, -20, 15), aspect="auto")
for i in range(5):
    for j in range(5): v = M[i, j]; t = f"{abs(v):.0f}"; ax.text(j, i, t if t == "0" else ("+" if v > 0 else "−") + t, ha="center", va="center", fontsize=7.4, color="white" if v > 10 else INK, fontweight="bold" if i == j else "normal")
ax.set_xticks(range(5), ["Descr."] + NM[1:]); ax.set_yticks(range(5), NM); ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]; ax.set_xticks(np.arange(-.5, 5), minor=True); ax.set_yticks(np.arange(-.5, 5), minor=True); ax.grid(which="minor", color="white", lw=1.6); ax.tick_params(which="minor", length=0); ax.set_title("b  Specialists against the winner"); ax.set_xlabel("Question type"); ax.set_ylabel("Best version for")
ax = A[2]; I = [i for i in range(len(P)) if f"pool.{i}.types" in F]; x, y = [g(f"pool.{i}.types") for i in I], [g(f"pool.{i}.lead") for i in I]; ax.plot([-1, 19], [-1, 19], color=PALE, lw=1, ls=(0, (3, 2)), zorder=1); ax.axhline(0, color=LINE if (LINE := "#D5D9DF") else None, lw=.7, zorder=0)
ax.scatter(x, y, s=30, color=TEAL, edgecolor="white", lw=.7, zorder=3); j = [n for n, i in enumerate(I) if "3.5" in P[i]["solver"]][0]; ax.annotate("Qwen3.5 4B", (x[j], y[j]), (5.0, -1.3), va="center", fontsize=7.2, color=INK, arrowprops=dict(arrowstyle="-", color=GREY, lw=.6, shrinkB=3)); ax.set_xlim(0, 19); ax.set_ylim(-2.6, 19); ax.set_xticks([0, 5, 10, 15]); ax.set_yticks([0, 5, 10, 15]); ax.set_xlabel("Gain from the true type (points)"); ax.set_ylabel("Lead of routing (points)"); ax.set_title("c  Seven TREC pools")
fig.subplots_adjust(left=.062, right=.992, top=.885, bottom=.185, wspace=.52); save(fig, "fig_why")
# the two theorems in the pools
fig, A = plt.subplots(1, 2, figsize=(3.25, 2.09), width_ratios=(1, 1.12)); ax = A[0]; k = [2, 4, 8]; m = [F[f"match.{i}"] for i in k]; top = g("s4.mean_size")
ax.plot([1.6, 24], [1.6, 24], color=PALE, lw=1, ls=(0, (3, 2)), zorder=1); ax.errorbar(k, [v[0] for v in m], yerr=[[v[0] - v[1] for v in m], [v[2] - v[0] for v in m]], color=GREY, marker="s", ms=4.4, mec="white", mew=.6, lw=1.5, elinewidth=.9, zorder=3)
ax.plot([8, 16], [m[-1][0], top], color=GREY, lw=1.5, ls=(0, (1, 1.2)), zorder=2); ax.annotate("", (16, 330), (16, top * .93), arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.5, mutation_scale=8, shrinkA=0, shrinkB=0), zorder=3); ax.text(13.2, 205, "more than\nthe pool", ha="right", va="center", fontsize=6.9, color=INK, linespacing=1.05); ax.text(12.0, 7.4, "same number", fontsize=6.8, color="#8A93A0", ha="center", rotation=29, va="center")
ax.set_xscale("log", base=2); ax.set_yscale("log", base=2); ax.set_xlim(1.6, 21); ax.set_ylim(1.5, 340); ax.set_xticks([2, 4, 8, 16], ["2", "4", "8", "16"]); ax.set_yticks([2, 8, 32, 128], ["2", "8", "32", "128"]); ax.minorticks_off(); ax.set_xlabel("Versions routed"); ax.set_ylabel("Versions one winner needs", labelpad=2); ax.set_title("a  Matching routing", fontsize=7.8, pad=5)
ax = A[1]; K = [2, 4, 8, 16, 32, 64, "all"]; C = {25: "#BFDAD6", 50: "#93C3BC", 100: "#5FA59C", 200: "#2F8A80", 300: TEAL}
for c, col in C.items(): y = [g(f"few.{c}.{i}") for i in K]; ax.plot(range(7), y, color=col, lw=1.5, marker="o", ms=3.2, mec="white", mew=.4, clip_on=False, zorder=3); ax.text(6.3, y[-1] + (.12 if c == 50 else -.14 if c == 25 else 0), str(c), color=col if c > 50 else "#6FA9A1", fontsize=6.9, va="center", fontweight="bold")
ax.text(7.75, 6.45, "checks", color=TEAL, fontsize=6.9, va="center", ha="right", fontweight="bold"); ax.set_xticks(range(7), K); ax.set_xlim(0, 6); ax.set_ylim(0, 6.6); ax.set_yticks([0, 2, 4, 6]); ax.set_xlabel("Versions kept"); ax.set_ylabel("Lead of routing (points)", labelpad=2); ax.set_title("b  Lead by checks", fontsize=7.8, pad=5)
fig.subplots_adjust(left=.138, right=.902, top=.906, bottom=.162, wspace=.46); save(fig, "fig_theory")
# every pool: the 11 large ones in the text, the four small ones in the appendix
from tables import SOL, SET, rows
Z = json.load(open(R / "generated/s4.json")); N4 = np.load(R / "generated/s4.npz"); SHOW = {1, 2, 4, 8, 16, 32, 64, 128, 256}
def small(ax, i):
    ks = Z[i]["ks"]; j = [n for n, k in enumerate(ks) if k in SHOW or k == ks[-1]]; Y = 100 * N4[f"A{i}"].mean(2)[j]; x = np.log2([ks[n] for n in j]); ax.fill_between(x, Y[:, 0], Y[:, 1], color=TEAL, alpha=.14, lw=0); ax.plot(x, Y[:, 0], color=GREY, lw=1.4, marker="s", ms=2.8, mec="white", mew=.4, clip_on=False); ax.plot(x, Y[:, 1], color=TEAL, lw=1.4, marker="o", ms=3.1, mec="white", mew=.4, clip_on=False)
    t = np.arange(0, 10, 2 if ks[-1] < 60 else 3); ax.set_xticks(t, [str(2 ** v) for v in t]); ax.set_xlim(0, x[-1] + .1); ax.set_title(SOL[P[i]["solver"]].replace(", 8-bit", " 8-bit") + "\n" + SET[P[i]["pid"][:4]].replace(", new loops", ", new"), fontsize=6.8, fontweight="normal", pad=3); ax.tick_params(labelsize=6.6); lo, hi = Y[:, :2].min(), Y[:, :2].max(); m = max(0, 6 - (hi - lo)) / 2; ax.set_ylim(lo - m - .04 * (hi - lo), hi + m + .06 * (hi - lo)); ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(3, integer=True))
H = [mpl.lines.Line2D([], [], color=TEAL, marker="o", ms=4, mec="white", mew=.5, lw=1.5, label="version routing"), mpl.lines.Line2D([], [], color=GREY, marker="s", ms=3.6, mec="white", mew=.5, lw=1.5, label="one winner")]
fig, A = plt.subplots(2, 6, figsize=(6.75, 2.45)); A = A.ravel(); L = [i for i in rows if P[i]["N"] > 64]
for ax, i in zip(A, L): small(ax, i)
A[11].axis("off"); A[11].legend(handles=H, loc="center", frameon=False, fontsize=7.4, bbox_to_anchor=(.42, .5), handlelength=1.8, labelspacing=.9)
fig.supxlabel("Versions kept", fontsize=7.6, y=.012); fig.supylabel("Accuracy (%)", fontsize=7.6, x=.006); fig.subplots_adjust(left=.062, right=.992, top=.875, bottom=.155, wspace=.42, hspace=.78); save(fig, "fig_pools")
fig, A = plt.subplots(1, 5, figsize=(6.75, 1.36))
for ax, i in zip(A, [i for i in rows if P[i]["N"] <= 64]): small(ax, i)
A[4].axis("off"); A[4].legend(handles=H, loc="center", frameon=False, fontsize=7.4, bbox_to_anchor=(.42, .5), handlelength=1.8, labelspacing=.9); fig.supxlabel("Versions kept", fontsize=7.6, y=.02); fig.supylabel("Accuracy (%)", fontsize=7.6, x=.006); fig.subplots_adjust(left=.068, right=.992, top=.77, bottom=.285, wspace=.4); save(fig, "fig_pools_small")
