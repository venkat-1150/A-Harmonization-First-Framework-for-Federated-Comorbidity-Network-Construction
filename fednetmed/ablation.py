"""
Component Ablation Study.

IMPORTANT DISTINCTION FROM main.py:
main.py compares OUR method (harmonized federation) against OTHER
people's methods (naive federation, a feature-normalization baseline,
a FedNI-style imputation baseline). Those are competing approaches, not
components of our pipeline -- comparing against them is a baseline
comparison, not an ablation.

An ablation study instead asks: which internal pieces of OUR OWN method
are actually doing the work? This module answers that by progressively
removing/adding components of the harmonized-federation canonicalization
pipeline (data_prep.canonical_category) itself, all evaluated against the
SAME centralized gold standard used throughout the paper:

  Stage 1 (floor):     Naive aggregation, no harmonization of any kind.
                        Same operating point as main.py's naive baseline;
                        included here purely as the ablation's zero point.
  Stage 2 (partial):   Harmonize using GRANULARITY ALIGNMENT ONLY --
                        decimal ICD-9 -> 3-digit category, ICD-10 codes
                        namespaced separately -- with the Elixhauser
                        cross-condition bridge switched OFF
                        (data_prep.granularity_only_category).
  Stage 3 (full, ours): Granularity alignment + the Elixhauser ICD-9<->
                        ICD-10 reconciliation bridge switched back on
                        (data_prep.canonical_category, the production
                        pipeline used everywhere else in this project).

The gap between Stage 1 -> Stage 2 isolates the contribution of fixing
coding-granularity mismatch alone. The gap between Stage 2 -> Stage 3
isolates the marginal contribution of the Elixhauser bridge specifically
(the genuinely novel-ish piece of the canonicalization function, since
granularity truncation by itself is a much more standard fix). Both gaps
are meaningful even on an ICD-9-only dataset (like the UCI simulated
pipeline used here) because several Elixhauser categories span multiple
distinct 3-digit ICD-9 prefixes (e.g. congestive heart failure spans
"398", "402", "404", ...), so the bridge does real consolidation work
beyond granularity truncation even without any ICD-10 codes present.

Run at DP noise scale = 0.0 throughout, matching main.py's headline
configuration, so this isolates the canonicalization components
specifically rather than mixing in noise effects (which are already
swept separately in sweep_privacy.py / privacy_budget.py).
"""

from __future__ import annotations

import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import config
from . import data_prep
from . import local_graph
from . import federation
from . import evaluate

STAGE_ORDER = ["1_naive", "2_granularity_only", "3_full_harmonized"]
STAGE_LABELS = {
    "1_naive": "1. Naive\n(no harmonization)",
    "2_granularity_only": "2. + Granularity\nalignment only",
    "3_full_harmonized": "3. + Elixhauser bridge\n(full method, ours)",
}


def run_ablation() -> dict:
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Preparing simulated multi-hospital data...")
    df, site_schemes, site_missing = data_prep.prepare()

    print("Building local graphs for each ablation stage...")
    local_graphs_unharmonized = local_graph.build_all_local_graphs(df, site_schemes)
    local_graphs_granularity_only = local_graph.build_all_local_graphs_harmonized(
        df, site_schemes, canon_fn=data_prep.granularity_only_category
    )
    local_graphs_full = local_graph.build_all_local_graphs_harmonized(
        df, site_schemes, canon_fn=data_prep.canonical_category
    )

    # Gold standard uses the SAME full canonicalization as the rest of the
    # paper (main.py), so all three stages are scored against one
    # consistent target throughout the project.
    canonical_local_graphs = local_graph.build_all_local_graphs_canonical(df)
    gold_edges = federation.filter_min_weight(
        federation.build_centralized_gold_standard(canonical_local_graphs), config.MIN_EDGE_WEIGHT
    )

    print("Running ablation stages...")
    results = {}

    print("  1. Naive aggregation (no harmonization)...")
    edges_naive = federation.filter_min_weight(
        federation.federate_naive(local_graphs_unharmonized, dp_scale=0.0), config.MIN_EDGE_WEIGHT)
    results["1_naive"] = evaluate.full_report(edges_naive, gold_edges, config.TOP_K_EDGES, "naive")

    print("  2. + granularity alignment only (no Elixhauser bridge)...")
    edges_gran = federation.filter_min_weight(
        federation.federate_harmonized(local_graphs_granularity_only, dp_scale=0.0), config.MIN_EDGE_WEIGHT)
    results["2_granularity_only"] = evaluate.full_report(edges_gran, gold_edges, config.TOP_K_EDGES, "granularity_only")

    print("  3. + Elixhauser bridge (full method, ours)...")
    edges_full = federation.filter_min_weight(
        federation.federate_harmonized(local_graphs_full, dp_scale=0.0), config.MIN_EDGE_WEIGHT)
    results["3_full_harmonized"] = evaluate.full_report(edges_full, gold_edges, config.TOP_K_EDGES, "full_harmonized")

    return results


def plot_ablation(results: dict, out_name: str = "ablation_components.png"):
    labels = [STAGE_LABELS[k] for k in STAGE_ORDER]
    jaccard_scores = [results[k]["edge_jaccard"] for k in STAGE_ORDER]
    ari_scores = [results[k]["module_ari"] for k in STAGE_ORDER]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 6))
    rects1 = ax.bar(x - width/2, jaccard_scores, width, label='Edge Jaccard (Topology)', color='#4c72b0')
    rects2 = ax.bar(x + width/2, ari_scores, width, label='Module ARI (Disease Clusters)', color='#dd8452')

    ax.set_ylabel('Similarity to Centralized Gold Standard')
    ax.set_title('Component Ablation: Harmonization Pipeline Internals (DP Noise = 0.0)')
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend(loc='upper left')
    ax.set_ylim(0, 1.1)

    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f'{height:.3f}',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=9)

    autolabel(rects1)
    autolabel(rects2)

    fig.tight_layout()
    out_path = config.OUTPUT_DIR / out_name
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f"Saved ablation plot -> {out_path}")

    json_path = config.OUTPUT_DIR / "ablation_components.json"
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved ablation results -> {json_path}")


if __name__ == "__main__":
    config.setup_logging()
    results = run_ablation()
    plot_ablation(results)
