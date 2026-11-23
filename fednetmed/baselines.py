"""
Baseline federation strategies, standing in for the families of prior
work the paper positions itself against:

  - `federate_feature_normalized`: represents the "feature normalization /
    distributional alignment" family (the standard fix in federated
    healthcare ML). It corrects for site-size imbalance -- a
    DISTRIBUTIONAL mismatch -- by rescaling each site's raw edge counts
    to a common encounter-volume basis before summing. It does NOT
    reconcile differing code vocabularies, so it should still suffer
    from the same topology fragmentation as naive federation. Comparing
    it to our harmonized method is the direct test of the paper's claim
    that distributional alignment alone doesn't fix topology mismatch.

  - `federate_fedni_heuristic`: a simplified reimplementation of FedNI's
    core idea -- filling in a site's "missing neighbors" using the mean
    weight reported by other sites -- WITHOUT any schema/vocabulary
    harmonization step. This is the lightweight, non-learned version.

  - `federate_fedni_gan`: a faithful reimplementation of the original
    FedNI paper's Graph-GAN architecture (Peng et al. 2023, IEEE TMI).
    A Generator learns to predict missing edges via FedAvg-trained
    adversarial training, then inpaints each site's graph before
    summation. Still operates on unharmonized vocabularies, so it tests
    whether LEARNED imputation (vs. heuristic imputation) closes the gap
    with harmonization. See `fedni_gan.py` for the full implementation.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from . import config


def federate_feature_normalized(site_graphs: dict[int, dict],
                                 dp_scale: float = config.DP_NOISE_SCALE,
                                 seed_offset: int = 0) -> Counter:
    """
    Distributional alignment baseline: rescale each site's raw local edge
    counts by that site's encounter volume before summing, so a small
    site's comorbidity patterns aren't drowned out by a large site's
    (and vice versa isn't inflated). Codes are used exactly as each site
    locally reports them -- no cross-site vocabulary reconciliation.

    `seed_offset`: see federation.federate_naive() docstring.
    """
    total_encounters = sum(g["n_encounters"] for g in site_graphs.values())
    n_sites = len(site_graphs)
    global_edges: Counter = Counter()

    for site_id, g in site_graphs.items():
        if g["n_encounters"] == 0:
            continue
        # Rescale so every site contributes as if it had the network's
        # average encounter volume -- classic distributional-alignment move.
        avg_encounters = total_encounters / n_sites
        scale_factor = avg_encounters / g["n_encounters"]

        rng = np.random.default_rng(3000 + site_id + seed_offset)
        for edge, w in g["edges"].items():
            scaled_w = w * scale_factor
            if dp_scale > 0:
                scaled_w = max(0.0, scaled_w + rng.laplace(0.0, dp_scale))
            global_edges[edge] += scaled_w

    return global_edges


def federate_fedni_heuristic(site_graphs: dict[int, dict],
                              min_other_sites: int = 2,
                              dp_scale: float = config.DP_NOISE_SCALE,
                              seed_offset: int = 0) -> Counter:
    """
    Missing-neighbor imputation baseline (FedNI-inspired), operating in
    each site's own unharmonized code space.

    Protocol (all cross-site exchange is aggregate statistics only):
      1. Every site shares its local edge table (as in naive federation).
      2. For any edge (a, b) that appears at >= `min_other_sites` OTHER
         sites but is absent locally at a site where BOTH a and b are
         otherwise-observed nodes, that site "imputes" the missing edge
         using the mean weight reported by the sites that do have it,
         scaled to this site's encounter volume -- mirroring FedNI's
         idea of filling in a population graph's missing neighbors from
         federated signal rather than leaving gaps.
      3. Imputed + observed local edges are then summed across sites.

    Crucially, step 2 never merges "250.83" and "250" into the same
    node -- it only fills gaps WITHIN a fixed vocabulary. That's exactly
    the scope FedNI addresses in the literature (missing neighbors, not
    schema mismatch), so this baseline is still expected to inherit the
    topology-mismatch problem across coarse vs. full-precision sites.
    """
    # Node sets per site, so we know what each site "could plausibly" have an edge for.
    node_sets = {sid: set(g["nodes"].keys()) for sid, g in site_graphs.items()}
    avg_encounters = np.mean([g["n_encounters"] for g in site_graphs.values()])

    # Pool: for each edge, which sites reported it and at what weight.
    edge_reporters: dict[tuple, list[tuple[int, float, int]]] = {}
    for sid, g in site_graphs.items():
        for edge, w in g["edges"].items():
            edge_reporters.setdefault(edge, []).append((sid, w, g["n_encounters"]))

    global_edges: Counter = Counter()
    rng = np.random.default_rng(4000 + seed_offset)

    for sid, g in site_graphs.items():
        local_edges = Counter(g["edges"])  # start from what this site actually observed
        my_nodes = node_sets[sid]

        for edge, reporters in edge_reporters.items():
            if edge in local_edges:
                continue
            a, b = edge
            if a not in my_nodes or b not in my_nodes:
                continue  # this site has never seen these nodes at all -- not a "missing neighbor", genuinely absent
            other_reporters = [r for r in reporters if r[0] != sid]
            if len(other_reporters) < min_other_sites:
                continue
            # Impute: mean rate-per-encounter across reporting sites, scaled to this site's volume
            rates = [w / n for (_, w, n) in other_reporters if n > 0]
            if not rates:
                continue
            imputed_rate = float(np.mean(rates))
            imputed_weight = imputed_rate * g["n_encounters"]
            local_edges[edge] += imputed_weight

        for edge, w in local_edges.items():
            noisy_w = w
            if dp_scale > 0:
                noisy_w = max(0.0, w + rng.laplace(0.0, dp_scale))
            global_edges[edge] += noisy_w

    return global_edges


# Keep the old name as an alias for backward compatibility
federate_fedni_style = federate_fedni_heuristic


def federate_fedni_gan(site_graphs: dict[int, dict],
                       dp_scale: float = config.DP_NOISE_SCALE,
                       seed_offset: int = 0) -> Counter:
    """Full FedNI-GAN baseline (Peng et al. 2023, IEEE TMI).

    Thin wrapper around fedni_gan.federate_fedni_gan() so that
    baselines.py remains the single entry point for all baselines.
    See fedni_gan.py for the complete implementation and docstring.
    """
    from .fedni_gan import federate_fedni_gan as _impl
    return _impl(site_graphs, dp_scale=dp_scale, seed_offset=seed_offset)
