"""Small SVG toolkit. Text becomes outlines (Lato from TeX Live), so the files need no fonts."""
import math, os, subprocess
from pathlib import Path
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextPath
from matplotlib.path import Path as MP
F = Path(subprocess.run(["kpsewhich", "Lato-Regular.ttf"], capture_output=True, text=True, check=True, env={**os.environ, "PATH": "/usr/local/texlive/2024/bin/universal-darwin:" + os.environ["PATH"]}).stdout.strip()).parent; FP = {k: FontProperties(fname=str(F / f"Lato-{n}.ttf")) for k, n in dict(r="Regular", m="Medium", s="Semibold", b="Bold", i="Italic", h="Heavy").items()}
INK, GREY, MID, PALE, FAINT, TEAL, ORANGE = "#1F2933", "#6B7280", "#A9B0BA", "#D5D9DF", "#EEF0F3", "#0F766E", "#D95F1E"
mix = lambda c, t, a: "#%02x%02x%02x" % tuple(round(int(c[i:i + 2], 16) * (1 - a) + int(t[i:i + 2], 16) * a) for i in (1, 3, 5))
class Art:
    def __init__(s, w, h): s.w, s.h, s.o = w, h, []
    def raw(s, x): s.o.append(x)
    def width(s, t, size, f="r"): return TextPath((0, 0), t, size=size, prop=FP[f]).get_extents().width if t.strip() else 0
    def text(s, x, y, t, size=7, fill=INK, f="r", anchor="start", rot=0):
        p = TextPath((0, 0), t, size=size, prop=FP[f]); e = p.get_extents(); dx = {"start": 0, "middle": -(e.x0 + e.x1) / 2, "end": -e.x1}[anchor]; d = []; i = 0; V, C = p.vertices, p.codes
        while i < len(C):
            c = C[i]
            if c == MP.MOVETO: d.append("M%.2f %.2f" % (V[i][0], -V[i][1])); i += 1
            elif c == MP.LINETO: d.append("L%.2f %.2f" % (V[i][0], -V[i][1])); i += 1
            elif c == MP.CURVE3: d.append("Q%.2f %.2f %.2f %.2f" % (V[i][0], -V[i][1], V[i + 1][0], -V[i + 1][1])); i += 2
            elif c == MP.CURVE4: d.append("C%.2f %.2f %.2f %.2f %.2f %.2f" % (V[i][0], -V[i][1], V[i + 1][0], -V[i + 1][1], V[i + 2][0], -V[i + 2][1])); i += 3
            else: d.append("Z"); i += 1
        r = f" rotate({rot})" if rot else ""; s.o.append(f'<path transform="translate({x:.2f} {y:.2f}){r} translate({dx:.2f} 0)" d="{"".join(d)}" fill="{fill}"/>'); return e.width
    def rect(s, x, y, w, h, r=0, fill="none", stroke="none", sw=.8, extra=""): s.o.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" rx="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}" {extra}/>')
    def circle(s, x, y, r, fill="none", stroke="none", sw=.8, extra=""): s.o.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r:.2f}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}" {extra}/>')
    def path(s, d, stroke=INK, sw=.8, fill="none", extra=""): s.o.append(f'<path d="{d}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}" stroke-linecap="round" stroke-linejoin="round" {extra}/>')
    def flow(s, x0, y0, x1, y1, c, sw=1.4, k=.55, extra=""): d = (x1 - x0) * k; s.path(f"M{x0:.2f} {y0:.2f}C{x0 + d:.2f} {y0:.2f} {x1 - d:.2f} {y1:.2f} {x1:.2f} {y1:.2f}", c, sw, extra=extra)
    def tick(s, x, y, r, c): s.path(f"M{x - .62 * r:.2f} {y + .05 * r:.2f}L{x - .12 * r:.2f} {y + .55 * r:.2f}L{x + .7 * r:.2f} {y - .55 * r:.2f}", c, .42 * r)
    def cross(s, x, y, r, c): q = .52 * r; s.path(f"M{x - q:.2f} {y - q:.2f}L{x + q:.2f} {y + q:.2f}M{x + q:.2f} {y - q:.2f}L{x - q:.2f} {y + q:.2f}", c, .42 * r)
    def sheet(s, x, y, w, h, c, line=None, sw=.9, fill="#FFFFFF", n=3, body=True):
        """A page with a folded corner; (x, y) is its center."""
        x, y, f = x - w / 2, y - h / 2, .3 * w; s.path(f"M{x:.2f} {y:.2f}H{x + w - f:.2f}L{x + w:.2f} {y + f:.2f}V{y + h:.2f}H{x:.2f}Z", c, sw, fill); s.path(f"M{x + w - f:.2f} {y:.2f}V{y + f:.2f}H{x + w:.2f}", c, sw, mix(c, "#FFFFFF", .55))
        if body:
            for k in range(n): yy = y + h * (.42 + .19 * k); s.path(f"M{x + .2 * w:.2f} {yy:.2f}H{x + w * (.8 if k < n - 1 else .56):.2f}", line or c, .8 * sw)
    def arrow(s, x0, y0, x1, y1, c, sw=.9, head=3.0): a = math.atan2(y1 - y0, x1 - x0); s.path(f"M{x0:.2f} {y0:.2f}L{x1 - .8 * head * math.cos(a):.2f} {y1 - .8 * head * math.sin(a):.2f}", c, sw); s.head(x1, y1, a, c, head)
    def head(s, x, y, a, c, h=3.0): p = [(x, y)] + [(x - h * math.cos(a + t), y - h * math.sin(a + t)) for t in (.42, -.42)]; s.path("M" + "L".join(f"{u:.2f} {v:.2f}" for u, v in p) + "Z", c, .3, c)
    def save(s, out, dpi=330):
        out = Path(out); out.with_suffix(".svg").write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="{s.w}pt" height="{s.h}pt" viewBox="0 0 {s.w} {s.h}">' + "".join(s.o) + "</svg>"); raw = out.with_name(out.name + "_raw.pdf")
        subprocess.run(["rsvg-convert", "-f", "pdf", "-o", raw, out.with_suffix(".svg")], check=True); subprocess.run(["gs", "-q", "-o", out.with_suffix(".pdf"), "-dNoOutputFonts", "-sDEVICE=pdfwrite", raw], check=True); raw.unlink(); subprocess.run(["pdftoppm", "-r", str(dpi), "-png", "-singlefile", out.with_suffix(".pdf"), out], check=True)
