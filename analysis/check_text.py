"""Every number in the paper against the computed facts. Exits with an error if anything disagrees or is unsourced."""
import json, re, sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
R = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]; F = json.load(open(R / "generated/facts.json")) | json.load(open(R / "generated/robust.json")) | json.load(open(R / "generated/theorem2.json")) | json.load(open(R / "generated/explain.json")); WORD = dict(zip("zero one two three four five six seven eight nine ten eleven".split(), range(12)))
def clean(s): return s.replace("{,}", "").replace("$", "").replace("{", "").replace("}", "").replace("+", "").strip()
def show(x, like):
    d = len(like.split(".")[1]) if "." in like else 0; v = Decimal(repr(round(float(x), 8))).quantize(Decimal(1).scaleb(-d), ROUND_HALF_UP); return v
bad, n = [], 0
def comp(shown, key, j, where):
    global n; n += 1; neg = key.startswith("-"); k = key[1:] if neg else key
    if k not in F: bad.append(f"{where}: unknown key {k}"); return
    if j >= len(F[k]): bad.append(f"{where}: {k} has no interval"); return
    s = clean(shown); want = show(-F[k][j] if neg else F[k][j], s); got = Decimal(WORD[s]) if s in WORD else Decimal(s)
    if got != want: bad.append(f"{where}: shows {shown} but {key}[{j}] = {F[k][j]:.4f}")
A = r"((?:[^{}]|\{,\})*)"
# numbers that describe the design rather than a result: checked by the tests or fixed by the protocol
OK = {"abstract": "600 16 95", "intro": "7 600 32 11 21 16 4 8", "method": "0 1 2 4 8 16 32", "theory": "0 1 2 4 8 94 26 65 32 493", "proofs": "0 1 2 4 8", "statements": "", "related": "", "results": "24 600 8 32 300 100 95 21 1.5 7 4 256 512 77 50 16 14 64 25 0.0 1 2.5 3.5 11 32 5 2 6", "appendix": "12 650 298 352 32 1.5 2.5 3.5 3.8 27 4 7 16 64 25 600 256 3000 4000 28 100 14 768 512 1 3 10 30 2 8 384 10000 300 15 11 95 6 20 21 5"}
for p in sorted((R / "sections").glob("*.tex")):
    t = re.sub(r"(?<!\\)%.*", "", p.read_text())
    for m in re.finditer(r"\\val\{" + A + r"\}\{([^}]*)\}", t): comp(m[1], m[2], 0, p.stem)
    for m in re.finditer(r"\\ci\{" + A + r"\}\{" + A + r"\}\{([^}]*)\}", t): comp(m[1], m[3], 1, p.stem); comp(m[2], m[3], 2, p.stem)
    u = re.sub(r"\\val\{" + A + r"\}\{[^}]*\}|\\ci\{" + A + r"\}\{" + A + r"\}\{[^}]*\}|\\(?:c|C)ref\{[^}]*\}|\\cite\w*\{[^}]*\}|\\label\{[^}]*\}|\\input\{[^}]*\}|\\includegraphics\[[^]]*\]\{[^}]*\}|\\setlength\{[^}]*\}\{[^}]*\}|\\begin\{itemize\}\[[^]]*\]", " ", t).replace("{,}", "")
    for x in set(re.findall(r"(?<![A-Za-z\d.])\d+(?:\.\d+)?", u)) - set(OK[p.stem].split()): bad.append(f"{p.stem}: number {x} has no source: ..." + re.sub(r"\s+", " ", u[max(0, u.find(x) - 50):u.find(x) + 30]))
# claims in words, including the reasons that the text gives
f = lambda k: F[k][0]; P = json.load(open(R / "generated/pools.json")); big = [i for i, z in enumerate(P) if z["N"] > 64]; cl = [i for i in big if P[i]["task"] != "gsm8k"]
cell = {k: f(k) for k in F if re.fullmatch(r"s2\.cell\..*\.tokens", k)}
for ok, what in ((f("s4.ahead64") == 11, "routing leads in all pools at 64"),
    (f("rising.class") == len(cl) == 9 and f("peak.math.min") == f("peak.math.max") == 64, "routing rises at every size in the nine classification pools and peaks at 64 versions on math"),
    (F["by_type.late.gain"][1] > 0 and F["by_type.late.lost"][1] > 0, "late edits gain on some types and lose on others"), (f("weak.qwen35") > 2 * f("weak.others"), "one version strong on every type for Qwen3.5 4B only"), (f("words.math.max") < f("words.class.min"), "words say less about math than about any classification pool"),
    (min(cell, key=cell.get) == "s2.cell.gsm8k.qwen.tokens" and max(cell, key=cell.get) == "s2.cell.banking77.qwen.tokens" and f("length.gsm8k.qwen.longest") == f("length.banking77.qwen.shortest") == 1, "tokens fall most where the winner is the longest version and rise most where it is the shortest"),
    (min(f("marker.none"), f("marker.words")) > f("marker.refused") / 4 and f("marker.none") + f("marker.words") == f("marker.refused"), "refused answers add words to the marker or leave it out"), (f("s4.ceiling32") == 9, "nine ceilings"), (all(f(f"pool.{i}.routing.all") > f(f"pool.{i}.clf") for i in cl if P[i]["solver"] in ("qwen2.5-7b", "qwen3.5-4b")) and sum(P[i]["solver"] in ("qwen2.5-7b", "qwen3.5-4b") for i in cl) == 4, "above the classifier in all four pools of 7B and 4B"), (all(f(f"pool.{i}.routing.all") < f(f"pool.{i}.clf") for i in cl if "1.5b" in P[i]["solver"]) and sum("1.5b" in P[i]["solver"] for i in cl) == 5, "below it in five pools of 1.5B"),
    (all(f(f"{s}.{r}.lead.all") > 0 for s in ("s1", "s2", "s6") for r in ("regions", "regions_embeddings", "nearest_neighbors", "nearest_neighbors_embeddings", "version_routing_embeddings", "fixed_penalty", "version_routing")), "all seven routers ahead in all three settings"), (max(f(f"s2.{r}.all") for r in ("regions", "regions_embeddings", "nearest_neighbors", "version_routing_embeddings", "fixed_penalty", "version_routing")) < f("s2.nearest_neighbors_embeddings.all"), "neighbors on embeddings best on new solvers"), (abs(f("s2.vs_vote")) < .05, "vote as accurate as routing"), (max(f(f"s6.{r}.all") for r in ("regions", "regions_embeddings", "nearest_neighbors", "nearest_neighbors_embeddings", "version_routing_embeddings", "fixed_penalty")) < f("s6.version_routing.all"), "version routing best of the routers in the pools"), (f("s6.nearest_neighbors_embeddings.all") > max(f(f"s6.{r}.all") for r in ("regions", "regions_embeddings", "nearest_neighbors")), "neighbors on embeddings the closest other kind"), (F["s4.all.routing16_minus_top"][1] < 0 < f("s4.all.routing16_minus_top"), "16 routed versions match the full pools"), (f("match.16.never") > 50, "full pools not quite enough for 16"), (all(f(f"few.25.{k}") < 1 for k in (2, 4, 8, 16, 32, 64, "all")), "below one point with 25 checks"), (all(f(f"few.300.{a}") < f(f"few.300.{b}") for a, b in zip((2, 4, 8, 16, 32, 64), (4, 8, 16, 32, 64, "all"))), "rises at every step with 300 checks"), (all(f(f"few.{m}.all") >= max(f(f"few.{m}.{k}") for k in (2, 4, 8, 16, 32, 64)) for m in (50, 100, 200, 300)), "full pools have the largest lead from 50 checks on"), (f("s2.nearest_neighbors_embeddings.all") > f("s2.version_routing.all"), "neighbors ahead on new solvers"), (f("s1.exit.diff") > 0, "routing above the re-tested winner"), (f("time.fit") < .6, "router time"), (f("th.dist.falls") == 1, "the distance of Theorem 2 falls in every pool"), (abs(f("th.noise.25") - f("th.noise.300")) < .03, "the noise at penalty 1 barely moves"), (f("s1.shifted.lead.all") < .3 and f("s2.shifted.lead.all") < 0, "shifted choices lose the lead")):
    n += 1; bad += [] if ok else [f"claim fails: {what}"]
print(f"{n} numbers and claims checked, {len(bad)} problems"); print("\n".join(bad)); sys.exit(bool(bad))
