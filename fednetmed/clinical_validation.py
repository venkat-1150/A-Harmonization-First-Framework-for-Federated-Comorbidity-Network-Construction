"""
Downstream clinical interpretability check against the Elixhauser comorbidity
taxonomy.

Everywhere else in this project, "does the recovered network match X"
compares one graph-construction method against another (naive vs.
harmonized vs. centralized reference) -- a structural self-comparison,
not a clinical one. This module instead asks whether the disease modules
this project's graph-construction method discovers via UNSUPERVISED
community detection correspond to a REAL, independently-published clinical
comorbidity taxonomy (Quan et al. 2005's Elixhauser categories), which
was derived by clinical consensus, not from this project's data.

To keep this independent of the Elixhauser-aware canonicalization used
elsewhere in the pipeline (data_prep.py), this module builds its OWN
graph using plain 3-digit ICD-9 truncation (the pre-Elixhauser
canonicalization).
"""

from __future__ import annotations

from collections import Counter

import numpy as np
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
import logging

logger = logging.getLogger(__name__)

from . import config
from . import data_prep
from . import local_graph
from . import federation
from . import elixhauser
from .evaluate import edges_to_graph, detect_communities


def plain_icd9_truncate(code: str) -> str | None:
    """Canonicalization WITHOUT the Elixhauser bridge -- plain 3-digit
    truncation only, used solely to keep this validation's node
    definitions independent of the ground-truth label source.

    This is a thin alias for data_prep.granularity_only_category rather
    than a separate re-implementation: an earlier version of this file
    hand-duplicated the same truncation logic here, which is exactly the
    kind of thing that silently drifts out of sync with the real
    canonicalizer over time (e.g. if the ICD-10 fallback branch changes
    in data_prep.py but not here). Reusing the single source of truth
    guarantees "plain truncation" always means the same thing everywhere
    in this project.
    """
    return data_prep.granularity_only_category(code)


def build_plain_gold_graph(n_sites: int = config.N_SITES,
                            coarse_fraction: float = config.COARSE_SITE_FRACTION,
                            seed: int = config.RANDOM_SEED):
    """Build the centralized reference graph using ONLY plain 3-digit
    ICD-9 truncation (bypassing the Elixhauser bridge in
    data_prep.canonical_category), for use as this validation's node
    definitions."""
    df, site_schemes, site_missing = data_prep.prepare(
        n_sites=n_sites, coarse_fraction=coarse_fraction, missing_fraction=0.0, seed=seed)

    for col in config.DIAG_COLS:
        df[f"{col}_canon"] = df[col].apply(plain_icd9_truncate)

    canonical_local_graphs = local_graph.build_all_local_graphs_canonical(df)
    gold_edges = federation.filter_min_weight(
        federation.build_centralized_gold_standard(canonical_local_graphs), config.MIN_EDGE_WEIGHT)
    return gold_edges


def run_validation(min_category_size: int = 3) -> dict:
    """
    Build the plain (non-Elixhauser-collapsed) reference graph, run
    UNSUPERVISED community detection on it, assign each node its REAL
    Elixhauser category where one exists (independently, via direct
    lookup -- not derived from the detected communities in any way), and
    compute ARI/NMI between the two. This is the paper's genuine
    downstream clinical validation.
    """
    gold_edges = build_plain_gold_graph()
    G = edges_to_graph(gold_edges)
    detected_labels = detect_communities(G)  # {node: community_id}, unsupervised

    # Independent ground truth: real Elixhauser category, looked up directly.
    ground_truth = {}
    for node in G.nodes():
        cat = elixhauser.elixhauser_category(node, "icd9")
        if cat is not None:
            ground_truth[node] = cat

    # Restrict to nodes that HAVE a defined ground-truth category, and
    # drop categories with too few represented nodes to be meaningful.
    cat_counts = Counter(ground_truth.values())
    valid_cats = {c for c, n in cat_counts.items() if n >= min_category_size}
    eval_nodes = sorted(n for n, c in ground_truth.items() if c in valid_cats)

    if len(eval_nodes) < 5:
        logger.warning(
            "Too few Elixhauser-labeled nodes (%d) for meaningful clinical validation.",
            len(eval_nodes),
        )
        return {
            "n_total_nodes_in_graph": G.number_of_nodes(),
            "n_elixhauser_labeled_nodes": len(ground_truth),
            "n_nodes_evaluated": len(eval_nodes),
            "n_elixhauser_categories_evaluated": 0,
            "n_detected_communities": len(set(detected_labels.values())),
            "ari_vs_real_elixhauser_taxonomy": float("nan"),
            "nmi_vs_real_elixhauser_taxonomy": float("nan"),
            "random_baseline_ari_mean": float("nan"),
            "random_baseline_ari_std": float("nan"),
            "random_baseline_nmi_mean": float("nan"),
            "random_baseline_nmi_std": float("nan"),
            "random_baseline_ari_pvalue": float("nan"),
            "random_baseline_nmi_pvalue": float("nan"),
            "n_permutations": 0,
            "warning": "too few Elixhauser-labeled nodes for a meaningful comparison",
        }

    detected = [detected_labels[n] for n in eval_nodes]
    truth = [ground_truth[n] for n in eval_nodes]

    ari = adjusted_rand_score(truth, detected)
    nmi = normalized_mutual_info_score(truth, detected)

    # Random-baseline comparison: repeatedly shuffle the detected labels
    # and recompute ARI/NMI, building an empirical null distribution for
    # "what any random partition of this size would achieve by chance."
    # A single shuffle (as an earlier version of this file used) gives
    # one arbitrary draw from that null distribution, not a defensible
    # baseline; a permutation test (many shuffles, then compare the true
    # score's position in the null distribution) is the standard way to
    # show an agreement score is unlikely under chance alone.
    n_permutations = 200
    rng = np.random.default_rng(config.RANDOM_SEED)
    shuffled_aris = np.empty(n_permutations)
    shuffled_nmis = np.empty(n_permutations)
    detected_arr = np.array(detected)
    for i in range(n_permutations):
        shuffled = detected_arr.copy()
        rng.shuffle(shuffled)
        shuffled_aris[i] = adjusted_rand_score(truth, shuffled)
        shuffled_nmis[i] = normalized_mutual_info_score(truth, shuffled)
    random_ari, random_ari_std = float(shuffled_aris.mean()), float(shuffled_aris.std(ddof=1))
    random_nmi, random_nmi_std = float(shuffled_nmis.mean()), float(shuffled_nmis.std(ddof=1))
    # Empirical one-sided p-value: fraction of null-distribution draws
    # that matched or beat the true (unshuffled) score by chance alone.
    # Standard (count+1)/(n+1) correction: with a finite number of
    # permutations, a raw count of 0 does NOT mean p=0 (that would claim
    # an impossible certainty) -- it means p < 1/(n_permutations+1).
    ari_pvalue = float((np.sum(shuffled_aris >= ari) + 1) / (n_permutations + 1))
    nmi_pvalue = float((np.sum(shuffled_nmis >= nmi) + 1) / (n_permutations + 1))

    return {
        "n_total_nodes_in_graph": G.number_of_nodes(),
        "n_elixhauser_labeled_nodes": len(ground_truth),
        "n_nodes_evaluated": len(eval_nodes),
        "n_elixhauser_categories_evaluated": len(valid_cats),
        "n_detected_communities": len(set(detected_labels.values())),
        "ari_vs_real_elixhauser_taxonomy": ari,
        "nmi_vs_real_elixhauser_taxonomy": nmi,
        "random_baseline_ari_mean": random_ari,
        "random_baseline_ari_std": random_ari_std,
        "random_baseline_nmi_mean": random_nmi,
        "random_baseline_nmi_std": random_nmi_std,
        "random_baseline_ari_pvalue": ari_pvalue,
        "random_baseline_nmi_pvalue": nmi_pvalue,
        "n_permutations": n_permutations,
    }


if __name__ == "__main__":
    import json
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    result = run_validation()
    print(json.dumps(result, indent=2))
    with open(config.OUTPUT_DIR / "elixhauser_clinical_validation.json", "w") as f:
        json.dump(result, f, indent=2)
