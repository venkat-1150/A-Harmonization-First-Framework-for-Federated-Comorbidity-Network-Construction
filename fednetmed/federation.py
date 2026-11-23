"""
Federated aggregation of per-site comorbidity graphs.

This is the core methodological piece of the project: instead of
federating a downstream classifier, we federate the GRAPH ITSELF. Two
aggregation pathways are implemented so they can be compared:

1. `federate_naive`      -- sites just sum whatever local edge tables
                             they have, with no attempt to reconcile
                             differing coding schemes. This reproduces
                             the "topology mismatch" failure mode the
                             2026 survey describes: a full-precision
                             site's "250.83" node and a coarse site's
                             "250" node are treated as unrelated, so the
                             same underlying disease gets fragmented
                             across incompatible nodes.

2. `federate_harmonized` -- every site canonicalizes its local codes to
                             the shared 3-digit category BEFORE its
                             statistics are aggregated. This is the
                             "federating the construction process
                             itself" idea: harmonization is part of the
                             federated protocol, not an afterthought
                             bolted onto predictions.

Both pathways only ever consume the small, already-aggregated
{ (code_a, code_b): count } tables produced locally in `local_graph.py`
-- never patient-level rows -- which is what makes this a genuine
federated / privacy-preserving aggregation rather than a centralization
in disguise.

NOTE on plaintext aggregation: the summation in this module is plaintext
-- a coordinator running federate_naive/federate_harmonized sees every
site's local edge counts before summing them. See secure_aggregation.py
for a prototype pairwise-masking protocol that performs the identical
sum without any single message revealing a site's true local counts to
the coordinator (LIMITATIONS.md #7). It is not wired in here by default
because it is a verified prototype, not a production-hardened protocol
(no real key exchange, no dropout resilience) -- see its own docstring
for the exact, honest scope of what it does and does not provide.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from . import config


def _add_laplace_noise(counter: Counter, scale: float, seed: int) -> Counter:
    """Optionally perturb a site's local counts before they leave the site
    (simple differential-privacy-style protection). scale=0 disables it.

    Note: truncating negative noised values to zero via max(0, .) introduces
    a small upward bias on low counts. This is standard practice for DP
    count-release mechanisms and does not invalidate the privacy guarantee
    (it is a post-processing step); however, it may slightly inflate very
    small edge weights in the aggregated graph."""
    if scale <= 0:
        return counter
    rng = np.random.default_rng(seed)
    noisy = Counter()
    for k, v in counter.items():
        noisy_val = v + rng.laplace(loc=0.0, scale=scale)
        noisy[k] = max(0.0, noisy_val)
    return noisy


def federate_naive(site_graphs: dict[int, dict],
                    dp_scale: float = config.DP_NOISE_SCALE,
                    seed_offset: int = 0) -> Counter:
    """
    Sum local edge tables directly, with no cross-site schema
    reconciliation. Sites keep whatever granularity they locally use.

    `seed_offset` shifts every site's noise seed by the same amount,
    producing an independent Laplace noise draw while leaving dp_scale=0
    behavior (no noise) completely unaffected. This lets sweep_privacy.py
    average utility over several independent noise realizations per noise
    scale instead of reporting a single arbitrary draw.
    """
    global_edges: Counter = Counter()
    for site_id, g in site_graphs.items():
        local_edges = _add_laplace_noise(g["edges"], dp_scale, seed=1000 + site_id + seed_offset)
        for edge, w in local_edges.items():
            global_edges[edge] += w
    return global_edges


def federate_harmonized(harmonized_site_graphs: dict[int, dict],
                         dp_scale: float = config.DP_NOISE_SCALE,
                         seed_offset: int = 0) -> Counter:
    """
    Sum per-site edge tables that were ALREADY built by canonicalizing
    each site's local codes before pairing them up within an encounter
    (see local_graph.build_all_local_graphs_harmonized). Canonicalizing
    at the encounter level first -- rather than remapping already-paired
    edges afterwards -- avoids double-counting encounters whose several
    full-precision codes collapse onto the same shared category, and
    guarantees this recovers exactly the centralized gold-standard graph
    when dp_scale=0.

    `seed_offset`: see federate_naive() docstring.
    """
    global_edges: Counter = Counter()
    for site_id, g in harmonized_site_graphs.items():
        noisy = _add_laplace_noise(g["edges"], dp_scale, seed=2000 + site_id + seed_offset)
        for edge, w in noisy.items():
            global_edges[edge] += w
    return global_edges


def build_centralized_gold_standard(canonical_site_graphs: dict[int, dict]) -> Counter:
    """
    The "if we could just pool everyone's raw data" baseline: sum the
    already-canonical per-site edge tables with no federation protocol
    at all. In this simulation this is mathematically identical to
    federate_harmonized() with dp_scale=0 -- which is the whole point:
    the harmonized federated aggregation should recover the same graph
    a real centralized pool would have produced, without ever moving
    patient-level data. This function exists as an explicit, separately
    computed baseline for that comparison.
    """
    global_edges: Counter = Counter()
    for g in canonical_site_graphs.values():
        for edge, w in g["edges"].items():
            global_edges[edge] += w
    return global_edges


def filter_min_weight(edges: Counter, min_weight: int = config.MIN_EDGE_WEIGHT) -> Counter:
    return Counter({e: w for e, w in edges.items() if w >= min_weight})


def map_graph_to_canonical(edges: Counter) -> Counter:
    from .data_prep import canonical_category
    mapped = Counter()
    for (a, b), w in edges.items():
        ca = canonical_category(a)
        cb = canonical_category(b)
        if ca is None or cb is None or ca == cb:
            continue
        edge = tuple(sorted([ca, cb]))
        mapped[edge] += w
    return mapped
