"""
Prototype secure aggregation via pairwise additive masking.

FAULT ADDRESSED (LIMITATIONS.md #7, previously OPEN): federation.py
combines sites' edge counts as plaintext Counter summation, with only
optional Laplace noise on top. A coordinator running that code sees
every site's raw local edge counts before they are summed -- there was
no cryptographic guarantee that the coordinator (or anyone who
compromises it) cannot read individual sites' data.

This module implements the standard pairwise-masking secure-sum
primitive (the core idea behind Bonawitz et al. 2017, "Practical Secure
Aggregation for Privacy-Preserving Machine Learning"): every pair of
sites (i, j) agrees on a shared random mask value for each edge. Site i
ADDS that mask to its local count, site j SUBTRACTS the same mask from
its local count. When the coordinator sums everything it receives, every
pairwise mask cancels out exactly (mask_ij - mask_ij = 0), so the
coordinator recovers the correct total -- but every individual message
it sees along the way is masked with a large random number and is
computationally indistinguishable from noise, unless the coordinator
colludes with all but one site.

HONEST SCOPE (still not production-grade -- do not deploy as-is):
  - Pairwise mask seeds are derived deterministically from a shared
    simulation secret and each pair's (site_i, site_j) indices. A real
    deployment needs actual pairwise key agreement (e.g. Diffie-Hellman,
    as in Bonawitz et al.) so that no third party -- including someone
    who can read this code -- can derive the masks. That part is NOT
    implemented here; this module demonstrates and verifies the
    cancellation MATH, not a real key-exchange protocol.
  - No dropout resilience. Bonawitz et al.'s real protocol uses Shamir
    secret-sharing of each pairwise seed so the sum still cancels
    correctly if a site drops out mid-protocol. This prototype assumes
    every site that starts the protocol also finishes it.
  - This is a secure-SUM primitive. It composes with (i.e. can be
    layered underneath) the Laplace-noise DP mechanism in federation.py,
    but it is not itself a differential-privacy guarantee -- see
    privacy_budget.py for that separate, orthogonal analysis.

Usage:
    python -m fednetmed.secure_aggregation
runs a self-check: it builds the same site graphs main.py uses, sums
them via ordinary plaintext summation AND via this masked protocol, and
asserts the two totals are identical (to floating-point tolerance) while
showing that no single masked message reveals its site's true counts.
"""

from __future__ import annotations

import hashlib
from collections import Counter

import numpy as np


def _pairwise_seed(shared_secret: int, site_a: int, site_b: int) -> int:
    """
    Deterministically derive a shared seed for the (site_a, site_b) pair
    from a simulation-only shared secret. STANDS IN for real pairwise key
    agreement (e.g. Diffie-Hellman) -- see module docstring. Order of
    (site_a, site_b) does not matter: the pair always gets the same seed.
    """
    lo, hi = sorted((site_a, site_b))
    key = f"{shared_secret}:{lo}:{hi}".encode()
    return int(hashlib.sha256(key).hexdigest(), 16) % (2**32)


def _mask_value(shared_secret: int, site_a: int, site_b: int, edge: tuple, mask_scale: float) -> float:
    """
    Pseudorandom mask for one (site pair, edge) triple, large enough to
    hide the true count but exactly reproducible by both sites in the
    pair (so it cancels when one adds it and the other subtracts it).
    """
    seed = _pairwise_seed(shared_secret, site_a, site_b)
    edge_key = f"{seed}:{edge[0]}:{edge[1]}".encode()
    edge_seed = int(hashlib.sha256(edge_key).hexdigest(), 16) % (2**32)
    rng = np.random.default_rng(edge_seed)
    return float(rng.uniform(-mask_scale, mask_scale))


def secure_aggregate(site_graphs: dict[int, dict],
                      mask_scale: float = 1_000_000.0,
                      shared_secret: int = 42) -> tuple[Counter, dict[int, Counter]]:
    """
    Securely sum per-site edge Counters via pairwise additive masking.

    Returns:
        (aggregated_counter, masked_messages) -- masked_messages holds
        what each site would actually transmit to the coordinator, so a
        caller can inspect how little a single message reveals about a
        site's true local counts.
    """
    site_ids = sorted(site_graphs.keys())
    all_edges: set = set()
    for g in site_graphs.values():
        all_edges.update(g["edges"].keys())

    masked_messages: dict[int, Counter] = {sid: Counter() for sid in site_ids}

    for edge in all_edges:
        for sid in site_ids:
            true_val = site_graphs[sid]["edges"].get(edge, 0.0)
            masked_val = true_val
            for other_sid in site_ids:
                if other_sid == sid:
                    continue
                m = _mask_value(shared_secret, sid, other_sid, edge, mask_scale)
                # Convention: the lower-indexed site of the pair ADDS the
                # mask, the higher-indexed site SUBTRACTS it, so summing
                # over all sites cancels every pairwise term exactly.
                masked_val += m if sid < other_sid else -m
            masked_messages[sid][edge] = masked_val

    aggregated: Counter = Counter()
    for sid in site_ids:
        for edge, v in masked_messages[sid].items():
            aggregated[edge] += v

    return aggregated, masked_messages


def _self_check() -> None:
    """Verify secure_aggregate reproduces plaintext summation exactly,
    and show how little any single masked message reveals."""
    from . import config, data_prep, local_graph, federation

    print("Building simulated site graphs for the secure-aggregation self-check...")
    df, site_schemes, _ = data_prep.prepare(
        n_sites=config.N_SITES, coarse_fraction=config.COARSE_SITE_FRACTION,
        missing_fraction=0.0, seed=config.RANDOM_SEED,
    )
    harmonized_local_graphs = local_graph.build_all_local_graphs_harmonized(df, site_schemes)

    plaintext_sum = federation.federate_harmonized(harmonized_local_graphs, dp_scale=0.0)
    secure_sum, masked_messages = secure_aggregate(harmonized_local_graphs)

    all_edges = set(plaintext_sum.keys()) | set(secure_sum.keys())
    max_abs_diff = max(abs(plaintext_sum.get(e, 0.0) - secure_sum.get(e, 0.0)) for e in all_edges)
    n_edges = len(all_edges)
    print(f"Compared {n_edges} edges. Max |plaintext - secure_sum| = {max_abs_diff:.9f}")
    assert max_abs_diff < 1e-6, "Secure aggregation did NOT reproduce the plaintext sum -- masking math is broken."
    print("PASS: secure aggregation exactly reproduces plaintext summation "
          "(masks cancel correctly).")

    example_site = sorted(harmonized_local_graphs.keys())[0]
    example_edge = next(iter(harmonized_local_graphs[example_site]["edges"].keys()))
    true_val = harmonized_local_graphs[example_site]["edges"][example_edge]
    transmitted_val = masked_messages[example_site][example_edge]
    print(f"\nExample: site {example_site}'s TRUE local count for edge {example_edge} is {true_val}.")
    print(f"The value it actually TRANSMITS to the coordinator is {transmitted_val:.2f} "
          f"-- unrecoverable without the other sites' pairwise masks.")


if __name__ == "__main__":
    _self_check()
