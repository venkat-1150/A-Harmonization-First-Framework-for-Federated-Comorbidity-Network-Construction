"""
Utility-vs-privacy sweep.

Runs all four federation pathways (naive, feature-normalization baseline,
FedNI-style baseline, harmonized) at several differential-privacy noise
scales and plots how similarity-to-gold-standard degrades as more Laplace
noise is added to each site's local edge counts before aggregation. This
is the natural companion experiment to the main harmonization result:
harmonization fixes the topology-mismatch problem, but privacy noise
reintroduces a (tunable) gap, letting you report a utility/privacy
tradeoff curve in the paper.

Each noise scale is evaluated over config.N_ABLATION_SEEDS independent
Laplace noise draws (via the `seed_offset` parameter added to
federate_naive/federate_harmonized/federate_feature_normalized/
federate_fedni_style), and we report mean +/- std. A single noise draw
per scale would report one arbitrary realization of a random mechanism,
which is not defensible as a "utility at noise scale X" claim on its own.

    python -m fednetmed.sweep_privacy
"""

from __future__ import annotations

import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import config
from . import data_prep
from . import local_graph
from . import federation
from . import baselines
from . import evaluate


def run_sweep(noise_scales: list[float] = config.NOISE_SCALES,
              n_seeds: int = config.N_ABLATION_SEEDS) -> dict:
    df, site_schemes, site_missing = data_prep.prepare()
    local_graphs_unharmonized = local_graph.build_all_local_graphs(df, site_schemes)
    harmonized_local_graphs = local_graph.build_all_local_graphs_harmonized(df, site_schemes)
    canonical_local_graphs = local_graph.build_all_local_graphs_canonical(df)
    gold_edges = federation.build_centralized_gold_standard(canonical_local_graphs)
    gold_edges = federation.filter_min_weight(gold_edges, config.MIN_EDGE_WEIGHT)

    methods = ["harmonized", "naive", "featnorm", "fedni_heuristic", "fedni_gan"]
    results = {m: {"mean": [], "std": []} for m in methods}

    for scale in noise_scales:
        print(f"Running sweep for noise scale {scale} ({n_seeds} noise draws)...")
        per_method_draws = {m: [] for m in methods}

        for i in range(n_seeds):
            # scale=0 is deterministic (no noise added regardless of
            # seed_offset), so we only need one "draw" in that case --
            # still loop for code simplicity, it's cheap and harmless.
            h_edges = federation.filter_min_weight(
                federation.federate_harmonized(harmonized_local_graphs, dp_scale=scale, seed_offset=i),
                config.MIN_EDGE_WEIGHT)
            per_method_draws["harmonized"].append(
                evaluate.full_report(h_edges, gold_edges, config.TOP_K_EDGES, label="harmonized")["edge_jaccard"])

            n_edges = federation.filter_min_weight(
                federation.federate_naive(local_graphs_unharmonized, dp_scale=scale, seed_offset=i),
                config.MIN_EDGE_WEIGHT)
            per_method_draws["naive"].append(
                evaluate.full_report(n_edges, gold_edges, config.TOP_K_EDGES, label="naive")["edge_jaccard"])

            fn_edges = federation.filter_min_weight(
                baselines.federate_feature_normalized(local_graphs_unharmonized, dp_scale=scale, seed_offset=i),
                config.MIN_EDGE_WEIGHT)
            per_method_draws["featnorm"].append(
                evaluate.full_report(fn_edges, gold_edges, config.TOP_K_EDGES, label="featnorm")["edge_jaccard"])

            fni_h_edges = federation.filter_min_weight(
                baselines.federate_fedni_heuristic(local_graphs_unharmonized, dp_scale=scale, seed_offset=i),
                config.MIN_EDGE_WEIGHT)
            per_method_draws["fedni_heuristic"].append(
                evaluate.full_report(fni_h_edges, gold_edges, config.TOP_K_EDGES, label="fedni_heuristic")["edge_jaccard"])

            fni_g_edges = federation.filter_min_weight(
                baselines.federate_fedni_gan(local_graphs_unharmonized, dp_scale=scale, seed_offset=i),
                config.MIN_EDGE_WEIGHT)
            per_method_draws["fedni_gan"].append(
                evaluate.full_report(fni_g_edges, gold_edges, config.TOP_K_EDGES, label="fedni_gan")["edge_jaccard"])

        for m in methods:
            vals = np.array(per_method_draws[m], dtype=float)
            results[m]["mean"].append(float(vals.mean()))
            results[m]["std"].append(float(vals.std(ddof=1)) if n_seeds > 1 else 0.0)

    results["noise_scales"] = list(noise_scales)
    results["n_seeds"] = n_seeds
    return results


def plot_sweep(results: dict, out_name: str = "privacy_utility_comparison.png"):
    noise_scales = results["noise_scales"]
    n_seeds = results["n_seeds"]
    fig, ax = plt.subplots(figsize=(8, 6))

    style = {
        "harmonized": dict(marker="o", linestyle="-", linewidth=2.5, label="Harmonized (ours)", color="#4c72b0"),
        "naive": dict(marker="s", linestyle="--", label="Naive baseline", color="#c44e52"),
        "featnorm": dict(marker="^", linestyle="--", label="Feature-norm baseline", color="#dd8452"),
        "fedni_heuristic": dict(marker="d", linestyle="--", label="FedNI-heuristic baseline", color="#55a868"),
        "fedni_gan": dict(marker="v", linestyle="-.", label="FedNI-GAN baseline", color="#7b68a5"),
    }
    for m, kw in style.items():
        ax.errorbar(noise_scales, results[m]["mean"], yerr=results[m]["std"], capsize=4, **kw)

    ax.set_xlabel("Laplace DP noise scale added per site before aggregation")
    ax.set_ylabel("Edge Jaccard similarity to gold standard")
    ax.set_title(f"Privacy/Utility Tradeoff: Method Comparison\n(mean +/- std over {n_seeds} noise draws)")
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.grid(True, linestyle=":", alpha=0.6)
    fig.tight_layout()

    out_path = config.OUTPUT_DIR / out_name
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results = run_sweep()
    json_path = config.OUTPUT_DIR / "privacy_utility_sweep.json"
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved -> {json_path}")
    path = plot_sweep(results)
    print(f"saved -> {path}")
