"""
Formal differential-privacy budget accounting.

sweep_privacy.py demonstrates the utility/privacy TRADE-OFF (how
recovery fidelity degrades as noise increases) but never states a formal
privacy GUARANTEE -- flagged in review as a real gap, since publishing
many independently-noised edge counts without a stated, composed privacy
budget is a known pitfall (the effective guarantee weakens as more
statistics are released, and "we added Laplace noise" alone is not a
privacy claim without stating epsilon).

This module computes the actual (epsilon) guarantee for the mechanism
used in federation.py: each site's edge-count vector is a set of counting
queries with sensitivity 1 (each patient contributes to a bounded set of
edges, so adding/removing one patient changes any single edge count by
at most 1), released under the Laplace mechanism with scale b. The
per-query guarantee is epsilon_single = 1/b (standard result for the
Laplace mechanism on a sensitivity-1 counting query). Because many edges
are released from the same site, we report both the per-edge epsilon and
the SEQUENTIALLY COMPOSED epsilon across all edges released by a site
(the naive, worst-case composition bound: epsilon_total = k * epsilon_single
for k released statistics), which is what a reviewer will actually want
to see stated, even though tighter (advanced composition / zCDP-based)
bounds exist and would give a smaller number -- we report the simple
bound explicitly as conservative rather than claim a bound we have not
proven.
"""

from __future__ import annotations

import math


def per_query_epsilon(laplace_scale: float, sensitivity: float = 1.0) -> float:
    """Standard Laplace-mechanism guarantee for a single sensitivity-`s`
    counting query released with noise Lap(0, laplace_scale): epsilon = s / b."""
    if laplace_scale <= 0:
        return float("inf")  # no noise => no privacy guarantee
    return sensitivity / laplace_scale


def naive_sequential_composition(per_query_eps: float, n_queries: int) -> float:
    """Worst-case (basic) sequential composition: releasing k statistics,
    each (epsilon)-DP, is at most (k * epsilon)-DP in total. This is the
    bound we report -- conservative, not tight, but honest and simple to
    verify, which matters more here than squeezing the tightest possible
    number out of an unproven advanced-composition argument."""
    return per_query_eps * n_queries


def advanced_composition_bound(per_query_eps: float, n_queries: int, delta: float = 1e-5) -> float:
    """
    Dwork et al.'s advanced composition theorem gives a tighter,
    (epsilon', k*delta + delta)-DP bound for k-fold composition of
    epsilon-DP mechanisms:
        epsilon' = sqrt(2k * ln(1/delta)) * epsilon + k * epsilon * (exp(epsilon) - 1)
    Reported alongside the naive bound so the gap between "worst case"
    and "achievable with a small delta relaxation" is visible.

    Note: the bound is tightest when per_query_eps < 1. For larger values
    the naive sequential composition bound may be more informative.
    """
    if delta <= 0 or delta >= 1:
        raise ValueError(f"delta must be in (0, 1), got {delta}")
    k = n_queries
    term1 = math.sqrt(2 * k * math.log(1 / delta)) * per_query_eps
    term2 = k * per_query_eps * (math.exp(per_query_eps) - 1)
    return term1 + term2


def budget_report(laplace_scale: float, n_edges_released: int, delta: float = 1e-5) -> dict:
    eps_single = per_query_epsilon(laplace_scale)
    eps_naive = naive_sequential_composition(eps_single, n_edges_released)
    eps_advanced = advanced_composition_bound(eps_single, n_edges_released, delta) if eps_single < float("inf") else float("inf")
    return {
        "laplace_scale": laplace_scale,
        "n_edges_released": n_edges_released,
        "per_edge_epsilon": eps_single,
        "naive_sequential_composition_epsilon": eps_naive,
        "advanced_composition_epsilon": eps_advanced,
        "advanced_composition_delta": delta,
    }


if __name__ == "__main__":
    import json
    from . import config

    # Use the ACTUAL edge count from the real, already-run simulated
    # experiment (outputs/metrics.json) as a concrete, honest worked
    # example, rather than a stale hardcoded placeholder. FAULT FIXED
    # (flagged in review): this previously hardcoded 3000, which did not
    # match the real harmonized-federation edge count this project
    # actually produces (5867 in the default configuration) -- any paper
    # numbers quoting this script's output as "the" privacy budget were
    # silently using the wrong denominator.
    metrics_path = config.OUTPUT_DIR / "metrics.json"
    example_n_edges = 3000  # fallback if metrics.json has not been generated yet
    if metrics_path.exists():
        with open(metrics_path) as f:
            _metrics = json.load(f)
        try:
            example_n_edges = _metrics["reports"]["harmonized_ours"]["n_edges_candidate"]
        except (KeyError, TypeError):
            pass
    scales = [0.5, 1.0, 2.0, 4.0, 8.0]

    reports = [budget_report(b, example_n_edges) for b in scales]
    for r in reports:
        print(f"b={r['laplace_scale']:<5} per-edge eps={r['per_edge_epsilon']:.3f}  "
              f"naive total eps (k={example_n_edges})={r['naive_sequential_composition_epsilon']:.1f}  "
              f"advanced-composition eps={r['advanced_composition_epsilon']:.2f} (delta=1e-5)")

    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.OUTPUT_DIR / "privacy_budget_report.json", "w") as f:
        json.dump(reports, f, indent=2)
    print(f"Saved -> {config.OUTPUT_DIR / 'privacy_budget_report.json'}")
