"""LaTeX tables from generated/facts.json and explain.json. Accuracies in %, leads in points."""
import json
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
G = Path(__file__).resolve().parents[1] / "generated"; F = json.load(open(G / "facts.json")) | json.load(open(G / "explain.json")); P = json.load(open(G / "pools.json"))
def r(x, d=1): return str(Decimal(repr(round(float(x), 8))).quantize(Decimal(1).scaleb(-d), ROUND_HALF_UP))
def num(x, d=1, sign=False):
    s = r(abs(x), d); neg = x < 0 and float(s) != 0; return f"$-${s}" if neg else (f"$+${s}" if sign and float(s) != 0 else s)
f = lambda k, d=1: num(F[k][0], d)
lead = lambda k, d=1: rf"\ld{{{num(F[k][0], d, True)}}}{{[{num(F[k][1], d)}, {num(F[k][2], d)}]}}"
w = lambda n, L: (G / n).write_text("\n".join(L) + "\n") if __name__ == "__main__" else None
SOL = {"qwen2.5-1.5b": "Qwen2.5 1.5B", "qwen2.5-1.5b-q8": "Qwen2.5 1.5B, 8-bit", "qwen2.5-7b": "Qwen2.5 7B", "qwen3.5-4b": "Qwen3.5 4B"}
SET = {"4f99": "TREC A", "e19a": "TREC B", "e936": "TREC A, new loops", "4ecc": "Banking77 A", "7cd1": "Banking77 B", "c883": "Banking77 B, new loops", "5588": "GSM8K A", "f062": "GSM8K B"}
ORD = {"4ecc": 0, "7cd1": 1, "c883": 2, "4f99": 3, "e936": 4, "e19a": 5, "5588": 6, "f062": 7}; SO = ["qwen2.5-1.5b", "qwen2.5-1.5b-q8", "qwen2.5-7b", "qwen3.5-4b"]
rows = sorted(range(len(P)), key=lambda i: (SO.index(P[i]["solver"]), ORD[P[i]["pid"][:4]]))
def line(i, last):
    p = P[i]; a, b = F[f"pool.{i}.winner.all"][0], F[f"pool.{i}.routing.all"][0]; A, B = f(f"pool.{i}.winner.all"), f(f"pool.{i}.routing.all")
    if b - a > 1e-6: B = rf"\textbf{{{B}}}"
    elif a - b > 1e-6: A = rf"\textbf{{{A}}}"
    k = f"pool.{i}"; return f"{'' if p['solver'] == last else SOL[p['solver']]} & {SET[p['pid'][:4]]} & {p['N']} & {f(k + '.winner.8')} & {f(k + '.winner.32') if k + '.winner.32' in F else '--'} & {A} & {f(k + '.routing.8')} & {f(k + '.routing.32') if k + '.routing.32' in F else '--'} & {B} & {f(k + '.best.all')} & {lead(k + '.lead')} \\\\"
def avg(name, g): k = f"s4.{g}"; return rf"\multicolumn{{2}}{{@{{}}l}}{{{name}}} & & {f(k + '.winner.8')} & {f(k + '.winner.32')} & {f(k + '.winner.all')} & {f(k + '.routing.8')} & {f(k + '.routing.32')} & \textbf{{{f(k + '.routing.all')}}} & {f(k + '.best.all')} & {lead(k + '.lead.all')} \\"
head = [r"\begin{tabular}{@{}llr ccc ccc c l@{}}", r"\toprule", r"& & & \multicolumn{3}{c}{One winner} & \multicolumn{3}{c}{Version routing} & Best single & \multicolumn{1}{c}{Lead of routing,} \\", r"\cmidrule(lr){4-6}\cmidrule(lr){7-9}", r"Solver & Questions & Versions & 8 & 32 & all & 8 & 32 & all & version$^{*}$ & \multicolumn{1}{c}{all versions [95\% CI]} \\", r"\midrule"]
L, last = list(head), None
for i in rows:
    if P[i]["N"] <= 64: continue
    if last and P[i]["solver"] != last and SO.index(P[i]["solver"]) >= 2 : L.append(r"\addlinespace[2pt]")
    L.append(line(i, last)); last = P[i]["solver"]
L += [r"\midrule", r"\rowcolor{mist}" + avg("Average of the 11 pools", "all"), r"\bottomrule", r"\end{tabular}"]; w("tab_pools.tex", L)
# table 2: ways to use the same versions, in four settings
POOL = {"original": "s4.all.original.lead", "shipped": "shipped.lead", "best_single_version": "s4.all.best.lead", "past_winners": "s4.all.lead_past.all", "as_many_best": "s4.all.lead_many.all", "fixed_penalty": "s4.all.lead_fixed.all", "version_routing": "s4.all.lead.all"}
def pol(name, k, shade=False): return (r"\rowcolor{mist}" if shade else "") + f"{name} & " + " & ".join(lead(x) if x in F else r"\ld{--}{}" for x in [POOL.get(k, f"s6.{k}.lead.all")] + [f"{s}.{k}.lead.all" for s in ("s1", "s2", "s8")]) + r" \\"
L = [r"\begin{tabular}{@{}l llll@{}}", r"\toprule", r"& \multicolumn{1}{c}{Many searches,} & \multicolumn{1}{c}{One search,} & \multicolumn{2}{c}{One search, new solvers} \\", r"\cmidrule(l){4-5}", r"What is shipped & \multicolumn{1}{c}{11 pools} & \multicolumn{1}{c}{Qwen3.5 4B} & \multicolumn{1}{c}{first test} & \multicolumn{1}{c}{second test} \\", r"\midrule",
     r"One winner \citep{agrawal2026gepa}, accuracy & " + " & ".join(rf"\ld{{{f(k)}}}{{\%}}" for k in ("s4.all.winner.all", "s1.one_winner.all", "s2.one_winner.all", "s8.one_winner.all")) + r" \\", r"\midrule", pol("Original instruction", "original"), pol("Best single version$^{*}$", "best_single_version"), r"\addlinespace[2pt]", pol("Routing over shipped versions", "shipped"), pol("Routing over past winners", "past_winners"), pol("Routing over as many best scores", "as_many_best"), r"\addlinespace[2pt]",
     pol(r"Vote \citep{wang2023selfconsistency}", "vote"), pol("First word of the question", "first_word"), pol(r"Regions \citep{wang2024mop}", "regions_embeddings"), pol(r"\quad with word counts", "regions"), pol(r"Neighbors \citep{shnitzer2023routing}", "nearest_neighbors_embeddings"), pol(r"\quad with word counts", "nearest_neighbors"), r"\addlinespace[2pt]",
     pol("Version routing", "version_routing", shade=True), pol(r"\quad with embeddings", "version_routing_embeddings"), pol(r"\quad with $\lambda=1$", "fixed_penalty"), r"\addlinespace[2pt]", pol("Control: shifted choices", "shifted"), r"\bottomrule", r"\end{tabular}"]; w("tab_search.tex", L)
# appendix tables
L, last = [r"\begin{tabular}{@{}llrr cc c l l cc@{}}", r"\toprule", r"& & & & One & Version & Best single & \multicolumn{1}{c}{Lead,} & \multicolumn{1}{c}{Lead,} & Best version & Linear \\", r"Solver & Questions & Searches & Versions & winner & routing & version$^{*}$ & \multicolumn{1}{c}{cross-validated $\lambda$} & \multicolumn{1}{c}{$\lambda=1$} & per true type & classifier \\", r"\midrule"], None
for i in rows:
    p, k = P[i], f"pool.{i}"; c = F.get(f"clf.panel.{p['pid']}")
    if last and p["solver"] != last: L.append(r"\addlinespace[2pt]")
    L.append(f"{'' if p['solver'] == last else SOL[p['solver']]} & {SET[p['pid'][:4]]} & {p['searches']} & {p['N']} & {f(k + '.winner.all')} & {f(k + '.routing.all')} & {f(k + '.best.all')} & {lead(k + '.lead')} & {lead(k + '.lead_fixed')} & {f(k + '.types_acc') if k + '.types_acc' in F else '--'} & {num(c[0]) if c else '--'} \\\\"); last = p["solver"]
A = lambda n, g: rf"\multicolumn{{4}}{{@{{}}l}}{{{n}}} & {f(f's4.{g}.winner.all')} & {f(f's4.{g}.routing.all')} & {f(f's4.{g}.best.all')} & {lead(f's4.{g}.lead.all')} & {lead(f's4.{g}.lead_fixed.all')} & & \\"
L += [r"\midrule", A("Average, 11 pools with more than 64 versions", "all"), A("Average, all 15 pools", "all15"), A("Average, 9 classification pools", "class"), A("Average, 2 math pools", "math"), r"\bottomrule", r"\end{tabular}"]; w("tab_pools_full.tex", L)
D = ("2", "4", "8", "12", "all"); N = [("Original instruction", "original"), ("One winner", "one_winner"), ("Best single version$^{*}$", "best_single_version"), ("Past winners", "past_winners"), ("As many best scores", "as_many_best"), ("Vote", "vote"), ("First word", "first_word"), ("Ten neighbors", "ten_neighbors"), ("Regions", "regions_embeddings"), (r"\quad with word counts", "regions"), ("Neighbors", "nearest_neighbors_embeddings"), (r"\quad with word counts", "nearest_neighbors"), ("Version routing", "version_routing"), (r"\quad with embeddings", "version_routing_embeddings"), (r"\quad with $\lambda=1$", "fixed_penalty"), ("Shifted choices", "shifted"), ("Any version correct$^{*}$", "any_version")]
L = [r"\begin{tabular}{@{}l" + " ccccc l" * 3 + "@{}}", r"\toprule", r"& \multicolumn{6}{c}{Searches on Qwen3.5 4B} & \multicolumn{6}{c}{New solvers, first test} & \multicolumn{6}{c}{New solvers, second test} \\", r"\cmidrule(lr){2-7}\cmidrule(lr){8-13}\cmidrule(l){14-19}", "Versions kept" + (" & " + " & ".join(D) + r" & \multicolumn{1}{c}{growth}") * 3 + r" \\", r"\midrule"]
for n, k in N:
    c = []
    for s in ("s1", "s2", "s8"): c += [f(f"{s}.{k}.{d}") for d in D] + ([lead(f"{s}.{k}.growth")] if f"{s}.{k}.growth" in F and k not in ("original", "any_version") else [""]) if f"{s}.{k}.all" in F else ["--"] * 5 + [""]
    L.append(f"{n} & " + " & ".join(c) + r" \\")
w("tab_depth.tex", L + [r"\bottomrule", r"\end{tabular}"])
L = [r"\begin{tabular}{@{}ll cccccc l@{}}", r"\toprule", r"& & Original & One & Version & Routing, & Neighbors, & Best single & \multicolumn{1}{c}{Lead of routing} \\", r"Task & Solver & instruction & winner & routing & $\lambda=1$ & embeddings & version$^{*}$ & \multicolumn{1}{c}{[95\% CI]} \\"]; MN = {"qwen": "Qwen2.5 1.5B", "qwen7": "Qwen2.5 7B", "qwen14": "Qwen2.5 14B"}
for s, head_, ts, ms in (("s2", "First test", (("banking77", "Banking77"), ("trec", "TREC"), ("gsm8k", "GSM8K")), ("qwen", "qwen7")), ("s8", "Second test", (("banking77", "Banking77"), ("trec", "TREC")), ("qwen", "qwen7", "qwen14"))):
    L += [r"\midrule", rf"\multicolumn{{9}}{{@{{}}l}}{{\emph{{{head_}}}}} \\"]
    for t, tn in ts:
        for m in ms: k = f"{s}.cell.{t}.{m}"; L.append(f"{tn if m == 'qwen' else ''} & {MN[m]} & " + " & ".join(f(f"{k}.{n}") for n in ("original", "one_winner", "version_routing", "fixed_penalty", "nearest_neighbors_embeddings", "best_single_version")) + f" & {lead(k + '.lead')} \\\\")
w("tab_cells.tex", L + [r"\bottomrule", r"\end{tabular}"])
J, GR = (1, 2, 3, 4, 6, 8), (("all", "All"), ("class", "Classification"), ("math", "Math"))
L = [r"\begin{tabular}{@{}l" + " cccccc" * 3 + "@{}}", r"\toprule", " ".join(rf"& \multicolumn{{6}}{{c}}{{{gn}, {int(F[f's3.{g}.loops'][0])} loops}}" for g, gn in GR) + r" \\", r"\cmidrule(lr){2-7}\cmidrule(lr){8-13}\cmidrule(l){14-19}", "Versions kept & " + " & ".join(map(str, J * 3)) + r" \\", r"\midrule"]
for n, k in (("Last version", "last"), ("One winner", "winner"), ("Version routing", "routing"), ("Any version correct$^{*}$", "any")): L.append(f"{n} & " + " & ".join(f(f"s3.{g}.{k}.{j}") for g, _ in GR for j in J) + r" \\")
L += [r"\addlinespace[2pt]", r"Lead of routing at 8 [95\% CI] " + " ".join(rf"& \multicolumn{{6}}{{c}}{{{lead(f's3.{g}.lead.8')}}}" for g, _ in GR) + r" \\"]
w("tab_loops.tex", L + [r"\bottomrule", r"\end{tabular}"])
KK = (2, 4, 8, 16, 32, 64, "all"); L = [r"\begin{tabular}{@{}r cccccc l@{}}", r"\toprule", r"Checks per & \multicolumn{7}{c}{Versions kept} \\", r"\cmidrule(l){2-8}", r"version & " + " & ".join(map(str, KK[:-1])) + r" & \multicolumn{1}{c}{all [95\% CI]} \\", r"\midrule"]
for m in (25, 50, 100, 200, 300): L.append(f"{m} & " + " & ".join(num(F[f"few.{m}.{k}"][0], 1, True) for k in KK[:-1]) + f" & {lead(f'few.{m}.all')}" + r" \\")
w("tab_checks.tex", L + [r"\bottomrule", r"\end{tabular}"])
RT = [("version_routing", "Version", "routing"), ("fixed_penalty", "Version", r"routing, $\lambda=1$"), ("version_routing_embeddings", "Version", "routing, emb."), ("first_word", "First", "word"), ("ten_neighbors", "Ten", "neighbors"), ("nearest_neighbors", "Neighbors,", "words"), ("nearest_neighbors_embeddings", "Neighbors,", "emb."), ("regions", "Regions,", "words"), ("regions_embeddings", "Regions,", "emb."), ("shifted", "Shifted", "choices")]
L, last = [r"\begin{tabular}{@{}llr " + "c" * len(RT) + "@{}}", r"\toprule", "& & & " + " & ".join(x[1] for x in RT) + r" \\", "Solver & Questions & Versions & " + " & ".join(x[2] for x in RT) + r" \\", r"\midrule"], None
for i in rows:
    p = P[i]; v = [F[f"pool.{i}.lead.{x[0]}"][0] for x in RT]
    if last and p["solver"] != last: L.append(r"\addlinespace[2pt]")
    L.append(f"{'' if p['solver'] == last else SOL[p['solver']]} & {SET[p['pid'][:4]]} & {p['N']} & " + " & ".join(num(x, 1, True) for x in v) + r" \\"); last = p["solver"]
L += [r"\midrule", r"\multicolumn{3}{@{}l}{Average, 11 pools with more than 64 versions} & " + " & ".join(num(F[f"s6.{x[0]}.lead.all"][0], 1, True) for x in RT) + r" \\", r"\bottomrule", r"\end{tabular}"]; w("tab_routers.tex", L)
L = [r"\begin{tabular}{@{}l l r r cc l@{}}", r"\toprule", r"Optimizer & Checks used & Runs & Versions & One winner & Routing & \multicolumn{1}{c}{Lead [95\% CI]} \\", r"\midrule"]
for g, gn in (("gepa_partial", "GEPA, partly scored"), ("mipro_partial", "MIPROv2")):
    for m, mn in (("validation", "its own validation set"), ("retest", "300 new questions")): k = f"opt.{g}.{m}"; L.append(f"{gn if m == 'validation' else ''} & {mn} & {int(F[k + '.runs'][0])} & {f(k + '.versions')} & {f(k + '.one_winner')} & {f(k + '.version_routing')} & {lead(k + '.lead')} \\\\")
w("tab_optim.tex", L + [r"\bottomrule", r"\end{tabular}"])
Q = [("Best overall", "winner", "Use the first matching label from the provided list."), ("Best for description", "DESC", "For 'what' questions, determine if they seek an entity or product (ENTY), a definition (DESC:def), or an explanation (DESC:desc)."), ("Best for entity", "ENTY", 'For cultural, artistic, or literary works, use "ENTY:cremat". For drinks, foods, or consumables, use "ENTY:food".'), ("Best for person", "HUM", "For identities/roles, use HUM:ind. If asking about a group or organization, use HUM:gr."), ("Best for place", "LOC", "Consider the context and intent behind the question to choose the most appropriate label.")]
Z = json.load(open(G / "s4.json")); h = next(z for z in Z if z["solver"] == "qwen2.5-7b" and z["pid"].startswith("e19a"))["heat"][0]; T = ("DESC", "ENTY", "HUM", "LOC", "NUM")
def tex(q): q = q.replace("'what'", "`what'"); return "``" + q.replace('"ENTY:cremat"', "ENTY:cremat").replace('"ENTY:food"', "ENTY:food") + "''"
L = [r"\begin{tabular}{@{}l p{8.2cm} ccccc@{}}", r"\toprule", r"Version & From its instruction & Descr. & Entity & Person & Place & Number \\", r"\midrule"]
for n, k, q in Q: L.append(f"{n} & {tex(q)} & " + " & ".join((lambda x: rf"\textbf{{{x}}}" if t == k else x)(num(100 * h[k][t][0], 0)) for t in T) + r" \\")
w("tab_examples.tex", L + [r"\bottomrule", r"\end{tabular}"])
if __name__ == "__main__": print("tables written:", *sorted(p.name for p in G.glob("tab_*.tex")))
