"""
Evaluation: how well does a federated comorbidity network recover the
structure of the centralized "gold standard" network?

This is the paper's central piece of evidence, so several complementary
angles are computed rather than a single score:

  1. Edge-set Jaccard similarity        (do the same code-pairs appear at all?)
  2. Top-K "backbone" overlap           (do the strongest comorbidities agree?)
  3. Edge-weight correlation            (Spearman, on the shared edges)
  4. Disease-module agreement           (Adjusted Rand Index / NMI between
                                          community-detection partitions --
                                          this is the network-medicine-
                                          relevant metric: do the two graphs
                                          imply the same disease modules?)
  5. Degree-distribution similarity     (Spearman correlation of node degree)
"""

from __future__ import annotations

from collections import Counter
import warnings

import networkx as nx
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score


def edges_to_graph(edges: Counter) -> nx.Graph:
    G = nx.Graph()
    for (a, b), w in edges.items():
        G.add_edge(a, b, weight=w)
    return G


def relative_risk_weights(edges: Counter, nodes: Counter, n_total_encounters: int) -> dict:
    """
    Relative-risk (RR) normalized edge weights, following the convention
    used in the foundational Phenotypic Disease Network literature this
    project cites (Hidalgo et al. 2009) rather than raw co-occurrence
    counts. Raw counts are dominated by prevalence -- two very common
    conditions will co-occur often simply by chance, not because they
    are clinically related, which is exactly the critique the network-
    medicine literature raised against naive co-occurrence counting and
    the reason RR/phi-correlation normalization became standard practice.

        RR(a, b) = (C_ab * N) / (C_a * C_b)

    where C_ab is the raw co-occurrence count, C_a and C_b are each
    code's individual encounter frequency, and N is the total number of
    encounters. RR > 1 indicates the pair co-occurs MORE than chance
    would predict; RR ~= 1 indicates no real association; RR < 1
    indicates the pair co-occurs LESS than chance.

    Provided as an ALTERNATIVE edge-weighting scheme for robustness-
    checking the main results (raw-count graphs), not a replacement --
    both are reported so a reader can judge whether the paper's
    structural-recovery findings depend on which weighting convention is
    used.
    """
    rr_weights = {}
    for (a, b), c_ab in edges.items():
        c_a = nodes.get(a, 0)
        c_b = nodes.get(b, 0)
        if c_a == 0 or c_b == 0:
            continue
        rr_weights[(a, b)] = (c_ab * n_total_encounters) / (c_a * c_b)
    return rr_weights


def edges_from_rr_weights(rr_weights: dict, min_rr: float = 1.0) -> Counter:
    """Filter to statistically-interesting edges (RR > min_rr) and
    package as a Counter so the rest of this module's Counter-typed
    machinery can be reused without modification."""
    return Counter({e: w for e, w in rr_weights.items() if w > min_rr})


def edge_jaccard(edges_a: Counter, edges_b: Counter) -> float:
    set_a, set_b = set(edges_a.keys()), set(edges_b.keys())
    if not set_a and not set_b:
        return 1.0
    return len(set_a & set_b) / len(set_a | set_b)


def top_k_overlap(edges_a: Counter, edges_b: Counter, k: int) -> float:
    top_a = {e for e, _ in edges_a.most_common(k)}
    top_b = {e for e, _ in edges_b.most_common(k)}
    if not top_a or not top_b:
        return 0.0
    return len(top_a & top_b) / len(top_a | top_b)


def shared_edge_weight_correlation(edges_a: Counter, edges_b: Counter) -> tuple[float, float, int]:
    shared = set(edges_a.keys()) & set(edges_b.keys())
    if len(shared) < 3:
        return float("nan"), float("nan"), len(shared)
    wa = [edges_a[e] for e in shared]
    wb = [edges_b[e] for e in shared]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        rho, pval = spearmanr(wa, wb)
    # spearmanr returns NaN when input is constant (zero variance)
    if np.isnan(rho):
        return float("nan"), float("nan"), len(shared)
    return rho, pval, len(shared)


def detect_communities(G: nx.Graph) -> dict[str, int]:
    """Greedy modularity communities -> {node: community_id} label map."""
    communities = nx.algorithms.community.greedy_modularity_communities(G, weight="weight")
    labels = {}
    for cid, comm in enumerate(communities):
        for node in comm:
            labels[node] = cid
    return labels


RELIABILITY_MIN_SHARED_NODES = 30
"""Minimum number of shared nodes for a module-agreement ARI/NMI value to
be considered statistically trustworthy. Below this, ARI/NMI are still
computed (so nothing is hidden) but flagged reliable=False, since cluster
agreement scores on a handful of nodes are dominated by noise and should
not be reported as headline evidence (flagged in review: the original
eICU baseline comparison reported ARI on n_shared_nodes=10 without any
such flag)."""


def module_agreement(edges_a: Counter, edges_b: Counter) -> dict:
    """
    Compare disease-module structure between two graphs. Communities are
    detected independently on each graph, then compared (via ARI / NMI)
    restricted to the set of nodes both graphs actually share -- this is
    the network-medicine-relevant question: "do the two networks group
    diseases into the same modules?", not just "do they have the same
    edges?".
    """
    Ga, Gb = edges_to_graph(edges_a), edges_to_graph(edges_b)
    labels_a = detect_communities(Ga)
    labels_b = detect_communities(Gb)

    shared_nodes = sorted(set(labels_a) & set(labels_b))
    if len(shared_nodes) < 5:
        return {"ari": float("nan"), "nmi": float("nan"), "n_shared_nodes": len(shared_nodes),
                "reliable": False,
                "n_communities_a": len(set(labels_a.values())),
                "n_communities_b": len(set(labels_b.values()))}

    la = [labels_a[n] for n in shared_nodes]
    lb = [labels_b[n] for n in shared_nodes]
    return {
        "ari": adjusted_rand_score(la, lb),
        "nmi": normalized_mutual_info_score(la, lb),
        "n_shared_nodes": len(shared_nodes),
        "reliable": len(shared_nodes) >= RELIABILITY_MIN_SHARED_NODES,
        "n_communities_a": len(set(labels_a.values())),
        "n_communities_b": len(set(labels_b.values())),
    }


def degree_distribution_correlation(edges_a: Counter, edges_b: Counter) -> tuple[float, int]:
    Ga, Gb = edges_to_graph(edges_a), edges_to_graph(edges_b)
    shared_nodes = sorted(set(Ga.nodes()) & set(Gb.nodes()))
    if len(shared_nodes) < 3:
        return float("nan"), len(shared_nodes)
    deg_a = [Ga.degree(n, weight="weight") for n in shared_nodes]
    deg_b = [Gb.degree(n, weight="weight") for n in shared_nodes]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        rho, _ = spearmanr(deg_a, deg_b)
    if np.isnan(rho):
        return float("nan"), len(shared_nodes)
    return rho, len(shared_nodes)


def full_report(edges_candidate: Counter, edges_gold: Counter, top_k: int, label: str) -> dict:
    """Run every metric comparing a candidate graph against the gold standard."""
    jaccard = edge_jaccard(edges_candidate, edges_gold)
    backbone = top_k_overlap(edges_candidate, edges_gold, top_k)
    rho_w, pval_w, n_shared_edges = shared_edge_weight_correlation(edges_candidate, edges_gold)
    modules = module_agreement(edges_candidate, edges_gold)
    rho_deg, n_shared_nodes = degree_distribution_correlation(edges_candidate, edges_gold)

    return {
        "label": label,
        "n_edges_candidate": len(edges_candidate),
        "n_edges_gold": len(edges_gold),
        "edge_jaccard": jaccard,
        f"top_{top_k}_backbone_overlap": backbone,
        "shared_edge_weight_spearman_rho": rho_w,
        "shared_edge_weight_spearman_pval": pval_w,
        "n_shared_edges": n_shared_edges,
        "degree_spearman_rho": rho_deg,
        "n_shared_nodes_degree": n_shared_nodes,
        **{f"module_{k}": v for k, v in modules.items()},
    }
