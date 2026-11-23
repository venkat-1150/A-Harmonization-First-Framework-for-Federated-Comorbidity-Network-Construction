"""
Robustness sweeps: naive vs. harmonized federation as a function of
(1) number of simulated hospital sites, (2) coding-granularity-mismatch
severity, and (3) schema-depth-mismatch severity (config.ABLATION_N_SITES /
ABLATION_COARSE_FRACTION / ABLATION_MISSING_FRACTION).

Every sweep point is run over config.N_ABLATION_SEEDS independent random
seeds (varying the site-assignment RNG only; the underlying patient data
is fixed). We report mean +/- std across seeds rather than a single run,
because a single seed cannot distinguish a genuine trend from sampling
noise in which patients land at which site -- this was a real gap in an
earlier version of this module (single-seed sweeps produced numbers that
did not reproduce run-to-run and were not suitable for a journal-level
claim about monotonic trends).

    python -m fednetmed.ablation_sweeps
"""

from __future__ import annotations

import json
import logging

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import config, data_prep, local_graph, federation, evaluate

logger = logging.getLogger(__name__)

_METRIC_KEYS = ("naive_jaccard", "harmonized_jaccard", "naive_module_ari", "harmonized_module_ari")


def _run_once(n_sites: int, coarse_fraction: float, missing_fraction: float, seed: int) -> dict:
    df, site_schemes, site_missing = data_prep.prepare(
        n_sites=n_sites, coarse_fraction=coarse_fraction,
        missing_fraction=missing_fraction, seed=seed,
    )
    local_graphs = local_graph.build_all_local_graphs(df, site_schemes)
    harmonized_local_graphs = local_graph.build_all_local_graphs_harmonized(df, site_schemes)
    canonical_local_graphs = local_graph.build_all_local_graphs_canonical(df)

    gold = federation.filter_min_weight(
        federation.build_centralized_gold_standard(canonical_local_graphs), config.MIN_EDGE_WEIGHT)
    naive = federation.filter_min_weight(
        federation.federate_naive(local_graphs), config.MIN_EDGE_WEIGHT)
    harmon = federation.filter_min_weight(
        federation.federate_harmonized(harmonized_local_graphs), config.MIN_EDGE_WEIGHT)

    rn = evaluate.full_report(naive, gold, config.TOP_K_EDGES, label="naive")
    rh = evaluate.full_report(harmon, gold, config.TOP_K_EDGES, label="harmonized")
    return {
        "naive_jaccard": rn["edge_jaccard"], "harmonized_jaccard": rh["edge_jaccard"],
        "naive_module_ari": rn["module_ari"], "harmonized_module_ari": rh["module_ari"],
    }


def _run_replicated(n_sites: int, coarse_fraction: float, missing_fraction: float,
                     n_seeds: int = config.N_ABLATION_SEEDS,
                     base_seed: int = config.RANDOM_SEED) -> dict:
    """Run n_seeds independent replicates of one sweep point and aggregate mean+-std."""
    runs = [
        _run_once(n_sites, coarse_fraction, missing_fraction, seed=base_seed + i)
        for i in range(n_seeds)
    ]
    agg: dict = {"n_seeds": n_seeds}
    for key in _METRIC_KEYS:
        vals = np.array([r[key] for r in runs], dtype=float)
        agg[f"{key}_mean"] = float(vals.mean())
        agg[f"{key}_std"] = float(vals.std(ddof=1)) if n_seeds > 1 else 0.0
    return agg


def sweep_n_sites(coarse_fraction: float = config.COARSE_SITE_FRACTION) -> list[dict]:
    results = []
    for n in config.ABLATION_N_SITES:
        r = _run_replicated(n, coarse_fraction, 0.0)
        r["n_sites"] = n
        results.append(r)
        logger.info("n_sites=%s naive_ARI=%.3f+-%.3f harmonized_ARI=%.3f+-%.3f (n_seeds=%d)",
                     n, r["naive_module_ari_mean"], r["naive_module_ari_std"],
                     r["harmonized_module_ari_mean"], r["harmonized_module_ari_std"], r["n_seeds"])
    return results


def sweep_coarse_fraction(n_sites: int = config.N_SITES) -> list[dict]:
    results = []
    for cf in config.ABLATION_COARSE_FRACTION:
        r = _run_replicated(n_sites, cf, 0.0)
        r["coarse_fraction"] = cf
        results.append(r)
        logger.info("coarse_fraction=%.2f naive_ARI=%.3f+-%.3f harmonized_ARI=%.3f+-%.3f (n_seeds=%d)",
                     cf, r["naive_module_ari_mean"], r["naive_module_ari_std"],
                     r["harmonized_module_ari_mean"], r["harmonized_module_ari_std"], r["n_seeds"])
    return results


def sweep_missing_fraction(n_sites: int = config.N_SITES,
                            coarse_fraction: float = config.COARSE_SITE_FRACTION) -> list[dict]:
    results = []
    for mf in config.ABLATION_MISSING_FRACTION:
        r = _run_replicated(n_sites, coarse_fraction, mf)
        r["missing_fraction"] = mf
        results.append(r)
        logger.info("missing_fraction=%.2f naive_ARI=%.3f+-%.3f harmonized_ARI=%.3f+-%.3f (n_seeds=%d)",
                     mf, r["naive_module_ari_mean"], r["naive_module_ari_std"],
                     r["harmonized_module_ari_mean"], r["harmonized_module_ari_std"], r["n_seeds"])
    return results


def _plot_sweep(results: list[dict], x_key: str, x_label: str, title: str, out_name: str) -> None:
    """Line plot of naive vs. harmonized module ARI with +-1 std error bands, vs. one swept parameter."""
    xs = [r[x_key] for r in results]
    naive_mean = [r["naive_module_ari_mean"] for r in results]
    naive_std = [r["naive_module_ari_std"] for r in results]
    harm_mean = [r["harmonized_module_ari_mean"] for r in results]
    harm_std = [r["harmonized_module_ari_std"] for r in results]
    n_seeds = results[0]["n_seeds"]

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.errorbar(xs, naive_mean, yerr=naive_std, marker="o", capsize=4,
                label="Naive federation", color="#c44e52")
    ax.errorbar(xs, harm_mean, yerr=harm_std, marker="o", capsize=4,
                label="Harmonized federation (ours)", color="#4c72b0")
    ax.set_xlabel(x_label)
    ax.set_ylabel("Disease-Module ARI vs. gold standard")
    ax.set_title(f"{title}\n(mean +/- std over {n_seeds} seeds)")
    ax.set_ylim(-0.05, 1.05)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out_path = config.OUTPUT_DIR / out_name
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    n_sites_results = sweep_n_sites()
    coarse_results = sweep_coarse_fraction()
    missing_results = sweep_missing_fraction()

    all_results = {
        "n_seeds": config.N_ABLATION_SEEDS,
        "n_sites_sweep": n_sites_results,
        "coarse_fraction_sweep": coarse_results,
        "missing_fraction_sweep": missing_results,
    }
    out_path = config.OUTPUT_DIR / "ablation_sweeps.json"
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"Saved -> {out_path}")

    _plot_sweep(n_sites_results, "n_sites", "Number of simulated hospital sites",
                "Recovery vs. number of sites", "ablation_n_sites.png")
    _plot_sweep(coarse_results, "coarse_fraction", "Fraction of sites using coarse coding",
                "Recovery vs. coding-granularity-mismatch severity", "ablation_coarse_fraction.png")
    _plot_sweep(missing_results, "missing_fraction", "Fraction of sites missing diag_3",
                "Recovery vs. schema-depth-mismatch severity", "ablation_missing_fraction.png")
