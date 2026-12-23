"""Figure 1: one winner is kept and the experts are discarded; version routing takes them back. All numbers are read from the computed facts."""
import json, math
from pathlib import Path
from draw import *
from fig_method import HUE
R = Path(__file__).resolve().parents[1]
# question type, name in the figure, color (the same as for the questions of this type in Figure 2)
TYPES = (("HUM", "people", HUE[2]), ("LOC", "places", HUE[3]), ("NUM", "numbers", HUE[4]), ("ENTY", "things", HUE[1]), ("DESC", "descriptions", HUE[0]))

def numbers():
    """Accuracy of both rules, averaged over the pools of Table 1. The line under the experts holds only if the best discarded version for every type is ahead of the winner on this type."""
    F = json.load(open(R / "generated/facts.json")) | json.load(open(R / "generated/explain.json")); assert all(F[f"expert.gain.{t}"][1] > 0 for t, *_ in TYPES); return dict(winner=F["s4.all.winner.all"][0], routing=F["s4.all.routing.all"][0])

def sign(A, t, x, y, r, c, hole):
    """What a version is good at, as a sign on its page."""
    if t == "HUM": A.circle(x, y - .48 * r, .40 * r, c); A.path(f"M{x - .78 * r:.2f} {y + .86 * r:.2f}C{x - .78 * r:.2f} {y - .02 * r:.2f} {x + .78 * r:.2f} {y - .02 * r:.2f} {x + .78 * r:.2f} {y + .86 * r:.2f}Z", c, .1, c)
    elif t == "LOC": A.path(f"M{x:.2f} {y + .98 * r:.2f}C{x - .25 * r:.2f} {y + .45 * r:.2f} {x - .68 * r:.2f} {y + .12 * r:.2f} {x - .68 * r:.2f} {y - .30 * r:.2f}A{.68 * r:.2f} {.68 * r:.2f} 0 1 1 {x + .68 * r:.2f} {y - .30 * r:.2f}C{x + .68 * r:.2f} {y + .12 * r:.2f} {x + .25 * r:.2f} {y + .45 * r:.2f} {x:.2f} {y + .98 * r:.2f}Z", c, .1, c); A.circle(x, y - .30 * r, .27 * r, hole)
    elif t == "ENTY": a, b, u, d = .80 * r, .46 * r, y - .88 * r, y + .88 * r; A.path(f"M{x:.2f} {u:.2f}L{x + a:.2f} {u + b:.2f}V{d - b:.2f}L{x:.2f} {d:.2f}L{x - a:.2f} {d - b:.2f}V{u + b:.2f}Z", c, .1, c); A.path(f"M{x - a:.2f} {u + b:.2f}L{x:.2f} {u + 2 * b:.2f}L{x + a:.2f} {u + b:.2f}M{x:.2f} {u + 2 * b:.2f}V{d:.2f}", hole, .13 * r)
    elif t == "NUM": A.text(x, y + .56 * r, "123", 1.22 * r, c, "h", "middle")
    else: A.text(x, y + .60 * r, "Aa", 1.62 * r, c, "h", "middle")

def page(A, t, x, y, h, c, ink=None, sw=1.3, rot=0):
    """One version. Without a type it is the winner, a page of plain text."""
    A.raw(f'<g transform="rotate({rot} {x:.2f} {y:.2f})">'); A.sheet(x, y, .8 * h, h, c, sw=sw, body=t is None)
    if t: sign(A, t, x, y + .07 * h, .27 * h, ink or mix(c, INK, .12), "#FFFFFF")
    A.raw("</g>")

def crown(A, x, y, w, c): a, h = w / 2, .62 * w; A.path(f"M{x - a:.2f} {y:.2f}V{y - .8 * h:.2f}L{x - .45 * a:.2f} {y - .36 * h:.2f}L{x:.2f} {y - h:.2f}L{x + .45 * a:.2f} {y - .36 * h:.2f}L{x + a:.2f} {y - .8 * h:.2f}V{y:.2f}Z", c, .7, c)

def waste_bin(A, x, y, w, h, c):
    """(x, y) is the middle of the rim."""
    t, b = .46 * w, .35 * w; A.path(f"M{x - t:.2f} {y + 1:.2f}L{x - b:.2f} {y + h - 2:.2f}Q{x - b + .4:.2f} {y + h:.2f} {x - b + 2.6:.2f} {y + h:.2f}H{x + b - 2.6:.2f}Q{x + b - .4:.2f} {y + h:.2f} {x + b:.2f} {y + h - 2:.2f}L{x + t:.2f} {y + 1:.2f}Z", c, 1.2, "#D9DDE3")
    for q in (-.52, 0, .52): A.path(f"M{x + q * t:.2f} {y + 8.5:.2f}L{x + q * b:.2f} {y + h - 5:.2f}", c, 1.2)
    A.rect(x - .54 * w, y - 2.4, 1.08 * w, 5.4, 2.4, "#BCC3CC", c, 1.2)

def draw(E, out):
    W, H, m = 236, 172, 118; A = Art(W, H); A.rect(0, 0, W, 77, 5, "#F3F4F6"); A.rect(0, 94, W, 78, 5, "#E8F3F1")
    # above: the winner is kept, the experts go to the bin
    A.text(7, 12.5, "Usual: one winner", 8.4, GREY, "b"); A.text(W - 7, 12.5, f"{E['winner']:.1f}% correct", 8.4, GREY, "b", "end"); page(A, None, 26, 50, 29, INK, sw=1.25); crown(A, 26, 33, 13.5, "#D9A400"); A.text(42, 54, "kept", 7.8, INK, "b")
    for i in (0, 4, 1, 3, 2): a = math.radians((i - 2) * 33); page(A, TYPES[i][0], m + 29.6 * math.sin(a), 44.2 - 26 * math.cos(a), 22, "#76808D", "#808A97", .95, (i - 2) * 16.5)
    waste_bin(A, m, 46, 38, 27, GREY); A.text(m + 25, 66.5, "discarded experts", 7.8, INK, "b")
    # between: taken back
    A.path(f"M{m - 3} 79V85.2H{m - 7.5}L{m} 93.2L{m + 7.5} 85.2H{m + 3}V79Z", TEAL, .8, TEAL); A.text(m + 12, 88.6, "rescued", 7.8, TEAL, "b")
    # below: each expert on its own questions
    A.text(7, 107, "Ours: version routing", 8.4, TEAL, "b"); A.text(W - 7, 107, f"{E['routing']:.1f}% correct", 8.4, TEAL, "b", "end")
    for (t, name, c), x in zip(TYPES, range(26, W, 46)): page(A, t, x, 131, 31, c); A.text(x, 156, name, 7.4, INK, "b", "middle")
    A.text(m, 167, "each better than the winner on its own questions", 7, INK, anchor="middle"); A.save(out)

if __name__ == "__main__": E = numbers(); draw(E, R / "figures/fig_rescue"); print(E)
