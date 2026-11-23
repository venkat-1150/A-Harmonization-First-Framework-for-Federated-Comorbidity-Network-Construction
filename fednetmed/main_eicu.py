"""
End-to-end pipeline for the REAL multi-hospital experiment, using the
eICU Collaborative Research Database in place of the simulated UCI-based
partitioning used by fednetmed.main.

    python -m fednetmed.main_eicu /path/to/eicu/data/dir

Requires patient_csv.gz, diagnosis_csv.gz, hospital_csv.gz (or their
uncompressed .csv equivalents) in the given directory -- obtain these
yourself via a credentialed PhysioNet account; they are not distributed
with this code (see eicu_prep.py docstring and the project README for
the Data Use Agreement implications).

What it does, in order:
  1. Load real eICU diagnosis/patient/hospital tables and compute each
     hospital's REAL, MEASURED structured-code coverage rate (this
     replaces the simulated "coarse vs. full" site assignment used by
     the UCI pipeline -- here the mismatch is measured, not injected).
  2. Build each real hospital's local comorbidity graph two ways: from
     its own maximal-precision local view ("naive" input), and from the
     harmonized canonical view ("harmonized" input).
  3. Federate four ways, identically to main.py: naive, feature-
     normalization baseline, FedNI-style baseline, harmonized (ours).
  4. Build the centralized reference graph -- pooling ALL real hospitals'
     canonical statistics. NOTE: unlike the simulated pipeline, this is
     not a "gold standard" that harmonization is guaranteed to recover
     exactly, because real data has no synthetic ground truth and no
     ICD-9<->ICD-10 crosswalk is applied here. It is simply the best
     achievable reference: what full centralization of real, already-
     canonicalized data would look like.
  5. Score all four federated graphs against that reference.
  6. Save metrics, a results table, and figures -- including a real
     hospital-coverage-heterogeneity histogram not present in the
     simulated pipeline.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from . import config
from . import eicu_prep
from . import federation
from . import baselines
from . import evaluate
from . import visualize
from ._results_utils import write_results_table

logger = logging.getLogger(__name__)


def run(data_dir: str,
        min_stays_per_site: int = 20,
        dp_scale: float = config.DP_NOISE_SCALE,
        min_edge_weight: int = config.MIN_EDGE_WEIGHT,
        top_k: int = config.TOP_K_EDGES) -> dict:

    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # ---- 1. Load real data ---------------------------------------------
    logger.info(f"Loading real eICU data from {data_dir} ...")
    diag, hospital_meta = eicu_prep.prepare(data_dir)
    n_hospitals = diag["hospitalid"].nunique()
    n_stays = diag["patientunitstayid"].nunique()
    logger.info(f"  {n_hospitals} real hospitals, {n_stays} real ICU stays, {len(diag)} diagnosis records")
    logger.info(f"  structured-code coverage rate: mean={hospital_meta['icd_coverage_rate'].mean():.3f} "
        f"min={hospital_meta['icd_coverage_rate'].min():.3f} "
        f"max={hospital_meta['icd_coverage_rate'].max():.3f} (real, measured -- not simulated)")

    # ---- 2. Local graph construction (per real hospital) -----------------
    logger.info("Building local comorbidity graphs at each real hospital (local/unharmonized view)...")
    local_graphs = eicu_prep.build_all_site_graphs(diag, "local_code", min_stays=min_stays_per_site)

    logger.info("Building local comorbidity graphs at each real hospital (harmonized view)...")
    harmonized_local_graphs = eicu_prep.build_all_site_graphs(diag, "canon_code", min_stays=min_stays_per_site)

    logger.info(f"  {len(local_graphs)} hospitals retained after min_stays={min_stays_per_site} filter")

    # ---- 3. Federation: our method + baselines --------------------------
    logger.info("Federating: naive aggregation (no reconciliation of any kind)...")
    naive_edges = federation.filter_min_weight(
        federation.federate_naive(local_graphs, dp_scale=dp_scale), min_edge_weight)

    logger.info("Federating: feature-normalization baseline...")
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

    # ---- 4. Centralized reference (pooled real canonical data) -----------
    logger.info("Building centralized reference graph (pooled real canonical data across all hospitals)...")
    gold_edges = federation.filter_min_weight(
        federation.build_centralized_gold_standard(harmonized_local_graphs), min_edge_weight)

    logger.info(f"  naive:              {len(naive_edges)} edges")
    logger.info(f"  feature-normalized: {len(featnorm_edges)} edges")
    logger.info(f"  FedNI-heuristic:    {len(fedni_heuristic_edges)} edges")
    logger.info(f"  FedNI-GAN:          {len(fedni_gan_edges)} edges")
    logger.info(f"  harmonized (ours):  {len(harmonized_edges)} edges")
    logger.info(f"  centralized ref.:   {len(gold_edges)} edges")

    def _map_to_canonical(edges, diag_df):
        import collections
        mapping = dict(zip(diag_df["local_code"], diag_df["canon_code"]))
        mapped_edges = collections.Counter()
        for (u, v), w in edges.items():
            cu = mapping.get(u)
            cv = mapping.get(v)
            if not cu or not cv or cu == cv:
                continue
            c_edge = tuple(sorted([cu, cv]))
            mapped_edges[c_edge] += w
        return mapped_edges

    # ---- 5. Evaluation ---------------------------------------------------
    candidates = {
        "naive": naive_edges,
        "mapped_naive": _map_to_canonical(naive_edges, diag),
        "feature_normalized": featnorm_edges,
        "mapped_featnorm": _map_to_canonical(featnorm_edges, diag),
        "fedni_heuristic": fedni_heuristic_edges,
        "mapped_fedni_heuristic": _map_to_canonical(fedni_heuristic_edges, diag),
        "fedni_gan": fedni_gan_edges,
        "mapped_fedni_gan": _map_to_canonical(fedni_gan_edges, diag),
        "harmonized_ours": harmonized_edges,
    }
    reports = {}
    for name, edges in candidates.items():
        logger.info(f"Scoring '{name}' against centralized reference...")
        reports[name] = evaluate.full_report(edges, gold_edges, top_k, label=name)

    results = {
        "data_source": "eICU-CRD (real hospitals)",
        "config": {
            "n_hospitals_total": int(n_hospitals),
            "n_hospitals_after_filter": len(local_graphs),
            "min_stays_per_site": min_stays_per_site,
            "n_stays": int(n_stays),
            "dp_noise_scale": dp_scale,
            "min_edge_weight": min_edge_weight,
            "top_k_edges": top_k,
            "icd_coverage_rate_mean": float(hospital_meta["icd_coverage_rate"].mean()),
            "icd_coverage_rate_min": float(hospital_meta["icd_coverage_rate"].min()),
            "icd_coverage_rate_max": float(hospital_meta["icd_coverage_rate"].max()),
        },
        "reports": reports,
    }

    metrics_path = config.OUTPUT_DIR / "metrics_eicu.json"
    try:
        with open(metrics_path, "w") as f:
            json.dump(results, f, indent=2, default=str)
    except OSError as e:
        logger.error("Failed to write metrics: %s", e)
        raise
    logger.info(f"Saved metrics -> {metrics_path}")

    # ---- 6. Results table + figures --------------------------------------
    table_path = _write_eicu_results_table(reports, top_k)
    logger.info(f"Saved results table -> {table_path}")

    logger.info("Rendering figures...")
    fig1 = visualize.plot_baseline_comparison(reports, top_k, out_name="eicu_baseline_comparison.png", use_mapped_keys=True)
    fig2 = visualize.plot_hospital_coverage(hospital_meta, out_name="eicu_hospital_coverage.png")
    fig3 = visualize.plot_network(gold_edges, "Centralized reference comorbidity network (real eICU hospitals)",
                                   out_name="eicu_network_reference.png")
    fig4 = visualize.plot_network(harmonized_edges, "Harmonized federated comorbidity network (real eICU hospitals)",
                                   out_name="eicu_network_federated_harmonized.png")
    for f in (fig1, fig2, fig3, fig4):
        logger.info(f"  saved {f}")

    logger.info("Done.")
    return results


def _write_eicu_results_table(reports: dict, top_k: int) -> Path:
    """Write eICU-specific results table with extra columns and caveats."""
    extra_cols = [
        ("n_shared_edges", "n_shared_edges"),
        ("module_n_shared_nodes", "n_shared_nodes"),
    ]
    footer = [
        "**Caution:** for rows with very low n_shared_edges, the edge-weight-correlation, "
        "degree-correlation, and module-agreement columns are computed on a very "
        "small shared-edge/shared-node sample and should not be reported without "
        "this caveat. Edge Jaccard and backbone overlap are reliable regardless of "
        "sample size and are the metrics that should anchor any headline claim.",
    ]
    return write_results_table(
        reports, top_k,
        md_filename="results_table_eicu.md",
        csv_filename="results_table_eicu.csv",
        extra_cols=extra_cols,
        footer_lines=footer,
    )


if __name__ == "__main__":
    config.setup_logging()
    config.validate()
    parser = argparse.ArgumentParser(description="Run the federated network medicine pipeline on real eICU data.")
    parser.add_argument("data_dir", type=str, help="Directory containing patient_csv.gz, diagnosis_csv.gz, hospital_csv.gz")
    parser.add_argument("--min-stays", type=int, default=20, help="Drop hospitals with fewer stays than this")
    args = parser.parse_args()
    run(args.data_dir, min_stays_per_site=args.min_stays)
