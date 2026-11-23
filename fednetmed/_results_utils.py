"""Shared results-table writing utilities used by main.py and main_eicu.py."""

from __future__ import annotations

import logging
from pathlib import Path

from . import config

logger = logging.getLogger(__name__)

# Display names shared across both pipelines
DISPLAY_NAMES = {
    "naive": "Naive federation (raw codes)",
    "mapped_naive": "Naive* (mapped after aggregation)",
    "feature_normalized": "Feature-norm. baseline (raw)",
    "mapped_featnorm": "Feature-norm.* (mapped)",
    "fedni_heuristic": "FedNI-heuristic (raw)",
    "mapped_fedni_heuristic": "FedNI-heur.* (mapped)",
    "fedni_gan": "FedNI-GAN baseline (raw)",
    "mapped_fedni_gan": "FedNI-GAN* (mapped)",
    "harmonized_ours": "Harmonized federation (ours)",
}


def metric_keys(top_k: int) -> list[tuple[str, str]]:
    """Return the standard list of (key, display_name) metric pairs."""
    return [
        ("edge_jaccard", "Edge Jaccard"),
        (f"top_{top_k}_backbone_overlap", "Top-K Backbone Overlap"),
        ("shared_edge_weight_spearman_rho", "Edge-Weight Correlation (rho)"),
        ("module_ari", "Disease-Module ARI"),
        ("module_nmi", "Disease-Module NMI"),
        ("degree_spearman_rho", "Degree Correlation (rho)"),
    ]


def write_results_table(
    reports: dict,
    top_k: int,
    md_filename: str = "results_table.md",
    csv_filename: str = "results_table.csv",
    extra_cols: list[tuple[str, str]] | None = None,
    footer_lines: list[str] | None = None,
) -> Path:
    """Write Markdown + CSV results tables.

    Parameters
    ----------
    reports : dict mapping method key -> full_report dict
    top_k : int for backbone overlap key construction
    md_filename, csv_filename : output file names
    extra_cols : optional list of (report_key, display_name) for additional columns
    footer_lines : optional list of markdown lines appended after the table
    """
    keys = metric_keys(top_k)
    extra = extra_cols or []

    header_parts = [m[1] for m in keys] + [e[1] for e in extra]
    lines_md = [
        "| Method | " + " | ".join(header_parts) + " |",
        "|---" * (len(header_parts) + 1) + "|",
    ]
    csv_header = [m[0] for m in keys] + [e[0] for e in extra]
    lines_csv = ["method," + ",".join(csv_header)]

    for method, name in DISPLAY_NAMES.items():
        if method not in reports:
            continue
        r = reports[method]
        vals = [r.get(k[0], float("nan")) for k in keys]
        extra_vals = [r.get(e[0], float("nan")) for e in extra]
        all_vals = vals + extra_vals

        lines_md.append(
            "| " + name + " | " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in all_vals) + " |"
        )
        lines_csv.append(
            name + "," + ",".join(f"{v:.4f}" if isinstance(v, float) else str(v) for v in all_vals)
        )

    if footer_lines:
        lines_md.extend([""] + footer_lines)

    md_path = config.OUTPUT_DIR / md_filename
    csv_path = config.OUTPUT_DIR / csv_filename
    try:
        md_path.write_text("\n".join(lines_md))
        csv_path.write_text("\n".join(lines_csv))
    except OSError as e:
        logger.error("Failed to write results table: %s", e)
        raise
    return md_path
