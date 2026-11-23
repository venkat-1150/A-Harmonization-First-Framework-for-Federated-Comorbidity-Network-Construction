"""
End-to-end pipeline for the Federated Network Medicine simulation.

    python -m fednetmed.main

What it does, in order:
  1. Load the UCI diabetes dataset and split patients across N_SITES
     simulated hospitals. Two independent axes of topology mismatch are
     introduced: coding-granularity mismatch (some sites report full
     ICD-9 precision, others only the 3-digit category) and schema-depth
     mismatch (some sites never record a 3rd diagnosis field at all).
  2. Build each site's LOCAL comorbidity graph, entirely locally.
  3. Federate those local graphs FOUR ways:
       (a) naively (straight sum, no reconciliation of any kind)
       (b) feature-normalization baseline (fixes site-size skew only --
           stand-in for the "distributional alignment" family of prior
           federated-healthcare work)
       (c) FedNI-style baseline (missing-neighbor imputation within each
           site's own unharmonized vocabulary -- stand-in for the closest
           related work named in the project brief)
       (d) harmonized (ours): canonicalize codes before aggregating
  4. Build the centralized "gold standard" graph -- what you'd get if
     everyone pooled raw, canonical data at one site.
  5. Score all four federated graphs against the gold standard on edge
     overlap, edge-weight correlation, disease-module agreement (ARI/NMI),
     and degree-distribution correlation.
  6. Save metrics as JSON, a paper-ready results table (Markdown + CSV),
     and comparison + network figures.

Every function called on per-site data below only ever touches ONE
site's rows at a time, and only ever passes small aggregate
{ (code_a, code_b): count } tables between "sites" -- never raw
patient-level records -- which is the actual federated-AGGREGATION
constraint this project is simulating. NOTE: this pipeline (harmonize-
then-sum) is federated aggregation of deterministic statistics, not
federated learning in the model-training sense -- there is no model, no
gradient, no local training loop here. See fed_classifier.py for the
project's genuine federated-learning (FedAvg) component.

CIRCULARITY CAVEAT (flagged in review): the "gold standard" graph built
in step 4 is produced by applying the same canonical_category()
function that federate_harmonized() also applies before summing.
Because summation commutes with any deterministic mapping applied
before it, harmonized federation recovering the gold standard exactly
is partly an algebraic identity, not solely an empirical finding. See
robustness.py for a non-circular check using corruption the
canonicalization function cannot undo.
"""

from __future__ import annotations

import json
import logging

from . import config
from . import data_prep
from . import local_graph
from . import federation
from . import baselines
from . import evaluate
from . import visualize
from ._results_utils import write_results_table

logger = logging.getLogger(__name__)


def run(n_sites: int = config.N_SITES,
        coarse_fraction: float = config.COARSE_SITE_FRACTION,
        missing_fraction: float = config.MISSING_DIAG3_SITE_FRACTION,
        dp_scale: float = config.DP_NOISE_SCALE,
        min_edge_weight: int = config.MIN_EDGE_WEIGHT,
        top_k: int = config.TOP_K_EDGES) -> dict:

    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # ---- 1. Data prep / simulated federation setup -------------------
    logger.info("Loading data and assigning patients to simulated hospital sites...")
    df, site_schemes, site_missing = data_prep.prepare(
        n_sites=n_sites, coarse_fraction=coarse_fraction, missing_fraction=missing_fraction)
    scheme_counts = {s: sum(1 for v in site_schemes.values() if v == s) for s in ("full", "coarse")}
    n_missing_sites = sum(site_missing.values())
    logger.info(f"  {n_sites} sites created -> {scheme_counts['full']} full-precision, "
        f"{scheme_counts['coarse']} coarse-only (coding-granularity mismatch); "
        f"{n_missing_sites} sites never record a 3rd diagnosis (schema-depth mismatch)")
    for site_id in sorted(site_schemes):
        n = (df["site_id"] == site_id).sum()
        logger.info(f"    site {site_id}: scheme={site_schemes[site_id]:<6}  "
            f"drops_diag3={site_missing[site_id]!s:<5}  n_encounters={n}")

    # ---- 2. Local graph construction (per-site, never pooled) --------
    logger.info("Building local comorbidity graphs at each site (local-precision codes)...")
    local_graphs = local_graph.build_all_local_graphs(df, site_schemes)

    logger.info("Building local comorbidity graphs at each site (pre-canonicalized codes)...")
    canonical_local_graphs = local_graph.build_all_local_graphs_canonical(df)

    logger.info("Building local comorbidity graphs at each site (harmonize-then-build, per site)...")
    harmonized_local_graphs = local_graph.build_all_local_graphs_harmonized(df, site_schemes)

    # ---- 3. Federation: our method + baselines --------------------------
    logger.info("Federating: naive aggregation (no reconciliation of any kind)...")
    naive_edges = federation.filter_min_weight(
        federation.federate_naive(local_graphs, dp_scale=dp_scale), min_edge_weight)

    logger.info("Federating: feature-normalization baseline (fixes site-size skew only)...")
    featnorm_edges = federation.filter_min_weight(
        baselines.federate_feature_normalized(local_graphs, dp_scale=dp_scale), min_edge_weight)

    logger.info("Federating: FedNI-style heuristic missing-neighbor imputation baseline...")
    fedni_heuristic_edges = federation.filter_min_weight(
        baselines.federate_fedni_heuristic(local_graphs, dp_scale=dp_scale), min_edge_weight)

    logger.info("Federating: FedNI-GAN learned network inpainting baseline (Peng et al. 2023)...")
    fedni_gan_edges = federation.filter_min_weight(
        baselines.federate_fedni_gan(local_graphs, dp_scale=dp_scale), min_edge_weight)

    logger.info("Federating: harmonized aggregation (our method)...")
    harmonized_edges = federation.filter_min_weight(
        federation.federate_harmonized(harmonized_local_graphs, dp_scale=dp_scale), min_edge_weight)

    # ---- 4. Centralized gold standard ----------------------------------
    logger.info("Building centralized gold-standard graph (hypothetical full data pool)...")
    gold_edges = federation.filter_min_weight(
        federation.build_centralized_gold_standard(canonical_local_graphs), min_edge_weight)

    logger.info(f"  naive:              {len(naive_edges)} edges")
    logger.info(f"  feature-normalized: {len(featnorm_edges)} edges")
    logger.info(f"  FedNI-heuristic:    {len(fedni_heuristic_edges)} edges")
    logger.info(f"  FedNI-GAN:          {len(fedni_gan_edges)} edges")
    logger.info(f"  harmonized (ours):  {len(harmonized_edges)} edges")
    logger.info(f"  centralized gold:   {len(gold_edges)} edges")

    # ---- 5. Evaluation ---------------------------------------------------
    candidates = {
        "naive": naive_edges,
        "mapped_naive": federation.map_graph_to_canonical(naive_edges),
        "feature_normalized": featnorm_edges,
        "mapped_featnorm": federation.map_graph_to_canonical(featnorm_edges),
        "fedni_heuristic": fedni_heuristic_edges,
        "mapped_fedni_heuristic": federation.map_graph_to_canonical(fedni_heuristic_edges),
        "fedni_gan": fedni_gan_edges,
        "mapped_fedni_gan": federation.map_graph_to_canonical(fedni_gan_edges),
        "harmonized_ours": harmonized_edges,
    }
    reports = {}
    for name, edges in candidates.items():
        logger.info(f"Scoring '{name}' against gold standard...")
        reports[name] = evaluate.full_report(edges, gold_edges, top_k, label=name)

    results = {
        "config": {
            "n_sites": n_sites,
            "coarse_fraction": coarse_fraction,
            "missing_fraction": missing_fraction,
            "dp_noise_scale": dp_scale,
            "min_edge_weight": min_edge_weight,
            "top_k_edges": top_k,
            "site_schemes": site_schemes,
            "site_missing_diag3": site_missing,
        },
        "reports": reports,
    }

    metrics_path = config.OUTPUT_DIR / "metrics.json"
    try:
        with open(metrics_path, "w") as f:
            json.dump(results, f, indent=2, default=str)
    except OSError as e:
        logger.error("Failed to write metrics: %s", e)
        raise
    logger.info(f"Saved metrics -> {metrics_path}")

    # ---- 6. Results table (paper-ready) --------------------------------
    circularity_footer = [
        "**Circularity caveat:** the gold-standard graph above is built with the same "
        "`canonical_category()` function that harmonized federation also applies before "
        "summing, so harmonized federation recovering it near-exactly is expected by "
        "construction (summation commutes with a deterministic mapping applied before it), "
        "not solely an empirical finding. See `robustness.py` / `outputs/robustness_*` for a "
        "non-circular check under corruption the canonicalization function cannot undo.",
    ]
    table_path = write_results_table(reports, top_k, footer_lines=circularity_footer)
    logger.info(f"Saved results table -> {table_path}")

    # ---- 7. Figures --------------------------------------------------
    logger.info("Rendering figures...")
    fig1 = visualize.plot_baseline_comparison(reports, top_k,
                                               out_name="baseline_comparison.png", use_mapped_keys=True)
    fig2 = visualize.plot_network(gold_edges, "Centralized gold-standard comorbidity network",
                                   out_name="network_gold_standard.png")
    fig3 = visualize.plot_network(harmonized_edges, "Harmonized federated comorbidity network (ours)",
                                   out_name="network_federated_harmonized.png")
    fig4 = visualize.plot_degree_scatter(harmonized_edges, gold_edges,
                                          "Node degree: harmonized federation (ours) vs. gold standard",
                                          out_name="degree_scatter_harmonized.png")
    for f in (fig1, fig2, fig3, fig4):
        logger.info(f"  saved {f}")

    logger.info("Done.")
    return results


if __name__ == "__main__":
    config.setup_logging()
    config.validate()
    args = config.parse_args()
    run(
        n_sites=args.n_sites,
        coarse_fraction=args.coarse_fraction,
        missing_fraction=args.missing_fraction,
        dp_scale=args.dp_scale,
        min_edge_weight=args.min_edge_weight,
        top_k=args.top_k,
    )
