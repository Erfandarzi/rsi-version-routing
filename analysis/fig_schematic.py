"""Figure 1, drawn as SVG and converted to PDF with outlined text. Schematic: shades are illustrative."""
import subprocess
from pathlib import Path
O = Path(__file__).resolve().parents[1] / "figures"; TEAL, INK, GREY, LINE = "#0F766E", "#1F2933", "#6B7280", "#C9CED6"
S = [[.35, .85, .50, .30, .45, .40], [.30, .35, .55, .40, .90, .50], [.25, .40, .35, .60, .45, .90], [.40, .30, .60, .92, .35, .30]]      # rows: question types, columns: versions
ROW = ["Who", "Where", "How many", "What is"]; C, H = 15.2, 15.2; X0, X1, Y0 = 46, 146.5, 35; o = []
def mix(a): t = (255, 255, 255); c = (15, 118, 110); a = .06 + .80 * a; return "#%02x%02x%02x" % tuple(round(t[i] + (c[i] - t[i]) * a) for i in range(3))
def grey(a): c = (75, 85, 99); a = .05 + .72 * a; return "#%02x%02x%02x" % tuple(round(255 + (c[i] - 255) * a) for i in range(3))
def text(x, y, s, size=7.6, fill=INK, anchor="middle", weight="normal", style=""): o.append(f'<text x="{x:.2f}" y="{y:.2f}" font-family="Arial" font-size="{size}" fill="{fill}" text-anchor="{anchor}" font-weight="{weight}" {style}>{s}</text>')
def matrix(x0, title, color, pick, one):
    text(x0 + 3 * C, 9.5, title, 8.6, color, weight="bold")
    for v in range(6):
        cx = x0 + (v + .5) * C; text(cx, 28.5, f'<tspan font-style="italic">v</tspan><tspan font-size="5.2" dy="1.6">{v}</tspan>', 7.6, INK)
    for r in range(4):
        for v in range(6):
            chosen = v in pick[r]; o.append(f'<rect x="{x0 + v * C + .7:.2f}" y="{Y0 + r * H + .7:.2f}" width="{C - 1.4}" height="{H - 1.4}" rx="1.6" fill="{(grey if one else mix)(S[r][v]) if chosen else grey(S[r][v] * .55)}"/>')
    if one: v = pick[0][0]; o.append(f'<rect x="{x0 + v * C - .6:.2f}" y="{Y0 - .6}" width="{C + 1.2}" height="{4 * H + 1.2}" rx="2.6" fill="none" stroke="{color}" stroke-width="1.7"/>')
    else:
        for r in range(4): v = pick[r][0]; o.append(f'<rect x="{x0 + v * C - .2:.2f}" y="{Y0 + r * H - .2:.2f}" width="{C + .4}" height="{H + .4}" rx="2.4" fill="none" stroke="{color}" stroke-width="1.7"/>')
    a = sum(S[r][pick[r][0]] for r in range(4)) / 4; y = Y0 + 4 * H + 7; o.append(f'<rect x="{x0}" y="{y}" width="{6 * C}" height="6.4" rx="1.4" fill="#EEF0F3"/><rect x="{x0}" y="{y}" width="{6 * C * a:.2f}" height="6.4" rx="1.4" fill="{color}"/>')
for r, t in enumerate(ROW): text(X0 - 5, Y0 + (r + .5) * H + 2.7, t + "?", 7.4, INK, "end")
text(X0 - 5, 28.5, "Versions", 7.4, GREY, "end"); text(X0 - 5, Y0 + 4 * H + 12.6, "Accuracy", 7.4, GREY, "end")
best = max(range(6), key=lambda v: sum(S[r][v] for r in range(4))); matrix(X0, "One winner", GREY, [[best]] * 4, True); matrix(X1, "Version routing", TEAL, [[max(range(6), key=lambda v: S[r][v])] for r in range(4)], False)
W, HH = 239, 110; svg = f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}pt" height="{HH}pt" viewBox="0 0 {W} {HH}">' + "".join(o) + "</svg>"
(O / "fig_schematic.svg").write_text(svg); raw = O / "raw.pdf"
subprocess.run(["rsvg-convert", "-f", "pdf", "-o", raw, O / "fig_schematic.svg"], check=True); subprocess.run(["gs", "-q", "-o", O / "fig_schematic.pdf", "-dNoOutputFonts", "-sDEVICE=pdfwrite", raw], check=True); raw.unlink()
subprocess.run(["pdftoppm", "-r", "330", "-png", "-singlefile", O / "fig_schematic.pdf", O / "fig_schematic"], check=True); print("fig_schematic", best)
