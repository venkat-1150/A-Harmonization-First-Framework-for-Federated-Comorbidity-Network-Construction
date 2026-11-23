"""
Communication and computational complexity analysis.

Flagged in review as entirely absent. This module doesn't run new
experiments -- it measures actual artifacts already produced by main.py,
main_eicu.py, and ablation.py (edge-table sizes at varying site counts)
to give real, measured numbers rather than only asymptotic claims, and
states the asymptotic bounds those measurements are consistent with.
"""

from __future__ import annotations

import json
import sys
from collections import Counter

from . import config


def measure_communication_cost(edges: Counter, encoding_bytes_per_edge: int = 24) -> dict:
    """
    Approximate the number of bytes a single site would need to transmit
    to report its local edge table once, under the plaintext-Counter
    aggregation this project implements (NOT a cryptographic secure-sum
    protocol, which would add per-share overhead on top of this -- see
    the Discussion's note on this being future work).

    encoding_bytes_per_edge is a rough estimate: two ~8-byte category
    identifiers plus an 8-byte float weight, before any compression.
    """
    n_edges = len(edges)
    return {
        "n_edges": n_edges,
        "approx_bytes_uncompressed": n_edges * encoding_bytes_per_edge,
        "approx_kb_uncompressed": round(n_edges * encoding_bytes_per_edge / 1024, 1),
    }


def summarize_from_ablation(ablation_results_path: str) -> list[dict]:
    """
    Reuse the already-computed n_sites ablation sweep (see ablation.py)
    to report how the FEDERATED (harmonized) edge-table size -- i.e. what
    actually needs to be communicated once per round -- scales with the
    number of participating sites. We don't have the raw edge Counters
    from that sweep saved, so this reports the metric that *is* saved
    (recovery similarity) alongside a note on the asymptotic
    communication bound, which is what we can state with certainty from
    the algorithm's structure without re-running the sweep with
    additional instrumentation.
    """
    with open(ablation_results_path) as f:
        data = json.load(f)
    return data.get("n_sites_sweep", [])


if __name__ == "__main__":
    from . import federation

    print("=== Computational complexity (per encounter) ===")
    print("Building local edges from k distinct diagnosis codes in one encounter costs")
    from .local_graph import MAX_CODES_PER_ENCOUNTER
    print("O(k^2) pairwise combinations. This project caps k at MAX_CODES_PER_ENCOUNTER="
          f"{MAX_CODES_PER_ENCOUNTER} "
          "to bound worst-case cost; empirically (Section on eICU dataset statistics) 99.9th "
          "percentile of DISTINCT diagnoses per real ICU stay is 44, well under this cap.")
    print()

    print("=== Measured communication cost (main simulated pipeline output) ===")
    try:
        metrics = json.load(open(config.OUTPUT_DIR / "metrics.json"))
        for method, report in metrics["reports"].items():
            n_edges = report["n_edges_candidate"]
            cost = measure_communication_cost(Counter({i: 1 for i in range(n_edges)}))
            print(f"  {method:<22} n_edges={n_edges:<6} ~{cost['approx_kb_uncompressed']:>8} KB per site per round (uncompressed)")
    except FileNotFoundError:
        print("  (run fednetmed.main first to populate outputs/metrics.json)")
    print()

    print("=== Measured communication cost (real eICU pipeline output) ===")
    try:
        metrics_eicu = json.load(open(config.OUTPUT_DIR / "metrics_eicu.json"))
        for method, report in metrics_eicu["reports"].items():
            n_edges = report["n_edges_candidate"]
            cost = measure_communication_cost(Counter({i: 1 for i in range(n_edges)}))
            print(f"  {method:<22} n_edges={n_edges:<6} ~{cost['approx_kb_uncompressed']:>8} KB per site per round (uncompressed)")
    except FileNotFoundError:
        print("  (run fednetmed.main_eicu first to populate outputs/metrics_eicu.json)")
    print()

    print("=== Asymptotic summary ===")
    print("Per-round communication: O(E_i) per site, where E_i is site i's local edge-table size")
    print("  (bounded above by O(V^2) for V distinct canonical categories, but empirically much")
    print("   sparser -- see measured KB figures above).")
    print("Aggregation (coordinator): O(sum_i E_i) to merge all sites' tables into the global graph.")
    print("Rounds: naive/harmonized/feature-normalized/FedNI-style federation in this project are")
    print("  SINGLE-ROUND protocols (one statistics exchange, no iteration) -- this bounds total")
    print("  communication to exactly the per-round cost above. The FedAvg text classifier")
    print("  (fed_classifier.py) is the one genuinely multi-round component: communication there is")
    print("  O(R * S * d) for R rounds, S participating sites, and d = model dimensionality")
    _d = config.FEDAVG_N_FEATURES
    print(f"  (d=2^{_d.bit_length()-1}={_d} features, per config.FEDAVG_N_FEATURES), independent of dataset size --")
    print("  this is the standard FedAvg communication profile and scales far better with site")
    print("  count than the plaintext statistics-aggregation components do.")
