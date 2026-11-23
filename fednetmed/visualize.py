"""
Plotting helpers. All functions save a PNG into config.OUTPUT_DIR and
return the path, so main.py can log what was produced.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from . import config
from .evaluate import edges_to_graph, detect_communities


def plot_baseline_comparison(reports: dict, top_k: int, out_name: str, use_mapped_keys: bool = False) -> Path:
    """
    Grouped bar chart matching the manuscript layout: Methods on the X-axis,
    with 3 bars per method (Jaccard, Backbone Overlap, ARI).
    """
    metrics = [
        ("edge_jaccard", "Edge Jaccard"),
        (f"top_{top_k}_backbone_overlap", "Top-300 backbone overlap"),
        ("module_ari", "Disease-module ARI"),
    ]
    
    if use_mapped_keys:
        methods = [
            ("mapped_naive", "Naive*", "#c0553f"),
            ("mapped_featnorm", "Feat.-norm.*", "#d9a441"),
            ("mapped_fedni_heuristic", "FedNI-heur.*", "#5b7fb5"),
            ("mapped_fedni_gan", "FedNI-GAN*", "#7b68a5"),
            ("harmonized_ours", "Ours", "#2f6f4f"),
        ]
    else:
        methods = [
            ("naive", "Naive", "#c0553f"),
            ("feature_normalized", "Feat.-norm.", "#d9a441"),
            ("fedni_heuristic", "FedNI-heur.", "#5b7fb5"),
            ("fedni_gan", "FedNI-GAN", "#7b68a5"),
            ("harmonized_ours", "Ours", "#2f6f4f"),
        ]

    # Filter out missing methods (e.g. if GAN hasn't run)
    methods = [(k, n, c) for k, n, c in methods if k in reports]

    method_labels = [m[1] for m in methods]
    x = np.arange(len(methods))
    n_metrics = len(metrics)
    width = 0.8 / n_metrics

    # Colors for the metrics to match manuscript
    metric_colors = ["#4c72b0", "#55a868", "#dd8452"]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    
    for i, (metric_key, metric_name) in enumerate(metrics):
        vals = [reports[meth_key].get(metric_key, np.nan) for meth_key, _, _ in methods]
        offset = (i - (n_metrics - 1) / 2) * width
        ax.bar(x + offset, vals, width, label=metric_name, color=metric_colors[i])

    ax.set_ylabel("Similarity to gold standard")
    ax.set_xticks(x)
    ax.set_xticklabels(method_labels, rotation=20, ha="right")
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.2)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3, fontsize=8.5, frameon=True)
    fig.tight_layout()

    out_path = config.OUTPUT_DIR / out_name
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_hospital_coverage(hospital_meta, out_name: str) -> Path:
    """
    Histogram of each real hospital's structured-code (ICD-9/10) coverage
    rate -- i.e. the fraction of that hospital's diagnosis records that
    carry a machine-readable code rather than relying solely on free-text.
    This is MEASURED heterogeneity across real institutions, included as
    direct evidence that the topology-mismatch problem this project
    studies is not just a simulated scenario.
    """
    rates = hospital_meta["icd_coverage_rate"].dropna()

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.hist(rates, bins=25, color="#3a6ea5", edgecolor="white")
    ax.axvline(rates.mean(), color="#c0553f", linestyle="--",
               label=f"mean = {rates.mean():.2f}")
    ax.set_xlabel("Fraction of a hospital's diagnosis records with a structured ICD code")
    ax.set_ylabel("Number of hospitals")
    ax.set_title(f"Real, measured coding heterogeneity across {len(rates)} eICU hospitals")
    ax.legend()
    fig.tight_layout()

    out_path = config.OUTPUT_DIR / out_name
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def plot_metric_comparison(naive_report: dict, harmonized_report: dict, out_name: str) -> Path:
    """
    Bar chart: for each similarity-to-gold-standard metric, compare the
    naive (unharmonized) federation vs the harmonized federation. This is
    the headline figure -- it's the direct evidence that solving the
    topology-mismatch problem matters.
    """
    metrics = [
        ("edge_jaccard", "Edge Jaccard"),
        (f"top_{config.TOP_K_EDGES}_backbone_overlap", "Top-K Backbone\nOverlap"),
        ("shared_edge_weight_spearman_rho", "Edge-Weight\nCorrelation (ρ)"),
        ("module_ari", "Disease-Module\nAgreement (ARI)"),
        ("module_nmi", "Disease-Module\nAgreement (NMI)"),
        ("degree_spearman_rho", "Degree\nCorrelation (ρ)"),
    ]

    labels = [m[1] for m in metrics]
    naive_vals = [naive_report.get(m[0], np.nan) for m in metrics]
    harm_vals = [harmonized_report.get(m[0], np.nan) for m in metrics]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.bar(x - width / 2, naive_vals, width, label="Naive federation\n(no schema harmonization)",
           color="#c0553f")
    ax.bar(x + width / 2, harm_vals, width, label="Harmonized federation\n(canonicalized before aggregation)",
           color="#2f6f4f")

    ax.set_ylabel("Similarity to centralized gold standard")
    ax.set_title("Federated network recovery vs. the centralized-pool baseline")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.05)
    ax.axhline(1.0, color="gray", linestyle="--", linewidth=0.8)
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()

    out_path = config.OUTPUT_DIR / out_name
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def plot_network(edges: Counter, title: str, out_name: str, top_k: int = 120) -> Path:
    """Draw the strongest top_k edges of a comorbidity graph, colored by
    detected disease module."""
    top_edges = Counter(dict(edges.most_common(top_k)))
    G = edges_to_graph(top_edges)
    if G.number_of_nodes() == 0:
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.text(0.5, 0.5, "No edges to display", ha="center")
        out_path = config.OUTPUT_DIR / out_name
        fig.savefig(out_path, dpi=160)
        plt.close(fig)
        return out_path

    labels = detect_communities(G)
    n_comms = len(set(labels.values()))
    cmap = plt.get_cmap("tab20", max(n_comms, 1))
    node_colors = [cmap(labels[n] % 20) for n in G.nodes()]

    weights = np.array([G[u][v]["weight"] for u, v in G.edges()])
    edge_widths = 0.4 + 3.0 * (weights - weights.min()) / (weights.max() - weights.min() + 1e-9)

    pos = nx.spring_layout(G, seed=config.RANDOM_SEED, k=0.6 / np.sqrt(max(G.number_of_nodes(), 1)))

    fig, ax = plt.subplots(figsize=(11, 9))
    nx.draw_networkx_edges(G, pos, width=edge_widths, alpha=0.35, ax=ax)
    nx.draw_networkx_nodes(G, pos, node_size=140, node_color=node_colors, ax=ax, linewidths=0.5,
                            edgecolors="white")
    # Label only higher-degree nodes to keep the plot legible
    degrees = dict(G.degree(weight="weight"))
    top_nodes = sorted(degrees, key=degrees.get, reverse=True)[:25]
    nx.draw_networkx_labels(G, pos, labels={n: n for n in top_nodes}, font_size=7, ax=ax)

    ax.set_title(f"{title}\n(top {top_k} edges by co-occurrence weight, "
                 f"{n_comms} detected disease modules)")
    ax.axis("off")
    fig.tight_layout()

    out_path = config.OUTPUT_DIR / out_name
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def plot_degree_scatter(edges_candidate: Counter, edges_gold: Counter, title: str, out_name: str) -> Path:
    Ga, Gb = edges_to_graph(edges_candidate), edges_to_graph(edges_gold)
    shared = sorted(set(Ga.nodes()) & set(Gb.nodes()))
    deg_a = [Ga.degree(n, weight="weight") for n in shared]
    deg_b = [Gb.degree(n, weight="weight") for n in shared]

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(deg_b, deg_a, alpha=0.6, s=25, color="#3a6ea5")
    lims = [0, max(max(deg_a, default=1), max(deg_b, default=1)) * 1.05]
    ax.plot(lims, lims, linestyle="--", color="gray", linewidth=1)
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("Weighted node degree — centralized gold standard")
    ax.set_ylabel("Weighted node degree — federated network")
    ax.set_title(title)
    fig.tight_layout()

    out_path = config.OUTPUT_DIR / out_name
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path
