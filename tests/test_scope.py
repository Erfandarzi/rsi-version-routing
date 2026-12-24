"""Where one winner levels off and where it does not, from the size curves of the 11 large pools, and the size of the last term of Theorem 2."""
import json
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[1]; G = R / "generated"; F = json.load(open(G / "facts.json")); T = json.load(open(G / "theorem2.json"))
Z, N = json.load(open(G / "s4.json")), np.load(G / "s4.npz"); BIG = [i for i, z in enumerate(Z) if z["N"] > 64]
curve = lambda i, policy: 100 * N[f"A{i}"][:, policy].mean(1); at32 = lambda i: Z[i]["ks"].index(32); new = lambda i: Z[i]["solver"] == "qwen3.5-4b"

def test_the_ceiling_holds_in_exactly_the_qwen25_pools():
    below = {i for i in BIG if curve(i, 0).max() < curve(i, 1)[at32(i)]}
    assert below == {i for i in BIG if not new(i)} and len(below) == 9 == F["s4.ceiling32"][0] and all(Z[i]["solver"].startswith("qwen2.5") for i in below)

def test_one_winner_gains_more_than_routing_in_exactly_the_two_largest_pools():
    gain = {i: [curve(i, p)[-1] - curve(i, p)[at32(i)] for p in (0, 1)] for i in BIG}
    assert {i for i in BIG if gain[i][0] > gain[i][1]} == set(sorted(BIG, key=lambda i: Z[i]["N"])[-2:]) == {i for i in BIG if new(i)}
    for name, group in (("qwen25", [i for i in BIG if not new(i)]), ("qwen35", [i for i in BIG if new(i)])):
        for p, policy in enumerate(("winner", "routing")): assert abs(np.mean([gain[i][p] for i in group]) - F[f"s4.{name}.{policy}.gain32"][0]) < 1e-3
    assert F["s4.qwen25.winner.gain32"][1] < 0 < F["s4.qwen25.winner.gain32"][2] and F["s4.qwen25.routing.gain32"][1] > 0 and F["s4.qwen35.lead.all"][1] < 0 < F["s4.qwen35.lead.all"][2]

def test_qwen35_is_the_most_accurate_solver_on_its_questions():
    for i in filter(new, BIG): assert all(curve(i, 0)[-1] > curve(j, 0)[-1] for j in range(len(Z)) if j != i and Z[j]["pid"] == Z[i]["pid"])

def test_the_primary_test_of_the_second_plan_failed():
    assert F["s8.four.diff"][0] < 0 < F["s8.four.diff"][2] and abs(F["s8.four.complement"][0] - F["s8.four.scores"][0] - F["s8.four.diff"][0]) < 1e-3

def test_last_term_of_theorem_2_from_the_noise_and_the_pool_sizes():
    k = np.array([Z[i]["N"] for i in BIG]); bound = 100 * T["th.noise.300"][0] * np.sqrt(np.log(k) / 2).mean()      # the noise hardly differs between pools, so the product of the means is close
    assert abs(T["th.term.300"][0] - bound) < 1 and T["th.term.300"][0] > 5 * F["s4.all.lead.all"][0] and T["th.term.25"][0] > T["th.term.300"][0]

def test_the_share_of_the_1_5b_solvers_and_the_lead_without_them():
    lead = {i: 100 * (N[f"A{i}"][-1][1].astype(float) - N[f"A{i}"][-1][0]) for i in BIG}; low = [i for i in BIG if Z[i]["solver"].startswith("qwen2.5-1.5b") and Z[i]["task"] != "gsm8k"]; rest = [i for i in BIG if i not in low]
    assert len(low) == 5 and len(rest) == 6 and abs(100 * sum(lead[i].mean() for i in low) / sum(lead[i].mean() for i in BIG) - F["s4.low15.share"][0]) < 1e-3
    rng, draws = np.random.default_rng(1), 0      # questions shared by several pools are resampled together
    for panel in {Z[i]["pid"] for i in rest}: draws = draws + (sum(lead[i] for i in rest if Z[i]["pid"] == panel) / len(rest))[rng.integers(600, size=(10000, 600))].mean(1)
    assert np.allclose([np.mean([lead[i].mean() for i in rest]), *np.quantile(draws, [.025, .975])], F["s4.others6.lead"], atol=.08) and F["s4.others6.lead"][1] > 1
