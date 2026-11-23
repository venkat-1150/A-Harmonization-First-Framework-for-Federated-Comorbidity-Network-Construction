"""
Non-circular robustness experiment.

The main comparison in main.py has a structural weakness flagged in
external review: the "gold standard" is built by applying
canonical_category() to the true data, and harmonized federation
recovers it exactly BECAUSE it applies the same deterministic function
before summing -- summation commutes with any deterministic per-record
mapping applied before it. That makes perfect recovery (ARI=1.0,
Jaccard=1.0) an algebraic identity, not evidence the method handles
genuine uncertainty.

This module fixes that by injecting a SECOND, non-invertible corruption
that harmonization has no oracle knowledge of: for a configurable
fraction of diagnosis records, the true code is replaced with a
plausible but WRONG neighboring code (same first digit, different
category -- e.g. a true "428" (heart failure) reported as "427"
(cardiac dysrhythmias) by coding error/ambiguity). canonical_category()
cannot undo this, because it has no way to know the substitution
happened -- exactly the situation a real coding-error/ambiguity process
would create. Recovery scores under this corruption are therefore
genuine empirical measurements, not guaranteed-by-construction values.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from . import data_prep
from . import local_graph
from . import federation
from . import evaluate


def inject_label_noise(df: pd.DataFrame, noise_rate: float, seed: int,
                        cols: list[str] = None) -> pd.DataFrame:
    """
    For `noise_rate` fraction of (non-missing) diagnosis entries in each
    of the given columns, replace the TRUE code with a neighboring but
    incorrect 3-digit category (+/- 1-3, wrapped to stay in a plausible
    numeric ICD-9 range), independently of the coarse/full scheme
    already assigned. This simulates coding ambiguity/error that no
    amount of canonicalization can undo, since the corruption doesn't
    correspond to any known, invertible transformation.

    Applied to the TRUE underlying columns (diag_1/2/3) before the
    existing scheme-based local/canon columns are derived, so both the
    "local" view and the "canonical" ground truth are built from the
    SAME (now-corrupted) reality -- this is what makes the corruption
    genuinely unrecoverable rather than another invertible mapping.
    """
    if cols is None:
        cols = config.DIAG_COLS
    rng = np.random.default_rng(seed)
    df = df.copy()

    for col in cols:
        values = df[col].astype(str).to_numpy(dtype=object)
        n = len(values)
        corrupt_mask = rng.random(n) < noise_rate

        for i in np.where(corrupt_mask)[0]:
            code = values[i]
            if code in ("?", "nan", "None") or code is None:
                continue
            integer_part = code.split(".")[0]
            if not integer_part.isdigit():
                continue
            shift = rng.choice([-3, -2, -1, 1, 2, 3])
            new_code = max(1, min(999, int(integer_part) + shift))
            values[i] = str(new_code)

        df[col] = values

    return df


def _run_noise_once(df, site_schemes, gold_edges, noise_rate: float, seed: int) -> dict:
    """One replicate: corrupt with the given noise-injection seed, score both methods."""
    observed_df = df.copy()
    if noise_rate > 0:
        observed_df = inject_label_noise(observed_df, noise_rate, seed=seed)
    for col in config.DIAG_COLS:
        canon_series = observed_df[col].apply(data_prep.canonical_category)
        full_series = observed_df[col].apply(data_prep.full_precision_code)
        observed_df[f"{col}_canon"] = canon_series
        is_coarse = (observed_df["scheme"] == "coarse")
        observed_df[f"{col}_local"] = full_series.where(~is_coarse, canon_series)

    local_graphs = local_graph.build_all_local_graphs(observed_df, site_schemes)
    harmonized_local_graphs = local_graph.build_all_local_graphs_harmonized(observed_df, site_schemes)

    naive_edges = federation.filter_min_weight(
        federation.federate_naive(local_graphs), config.MIN_EDGE_WEIGHT)
    harmonized_edges = federation.filter_min_weight(
        federation.federate_harmonized(harmonized_local_graphs), config.MIN_EDGE_WEIGHT)

    naive_report = evaluate.full_report(naive_edges, gold_edges, config.TOP_K_EDGES, "naive")
    harmonized_report = evaluate.full_report(harmonized_edges, gold_edges, config.TOP_K_EDGES, "harmonized")
    return {
        "naive_edge_jaccard": naive_report["edge_jaccard"],
        "naive_module_ari": naive_report["module_ari"],
        "harmonized_edge_jaccard": harmonized_report["edge_jaccard"],
        "harmonized_module_ari": harmonized_report["module_ari"],
    }


def run_noise_sweep(noise_rates: list[float] = (0.0, 0.05, 0.1, 0.2, 0.3, 0.4),
                     n_sites: int = config.N_SITES,
                     coarse_fraction: float = config.COARSE_SITE_FRACTION,
                     seed: int = config.RANDOM_SEED,
                     n_seeds: int = config.N_ABLATION_SEEDS) -> list[dict]:
    """
    For each noise rate, build TWO parallel views from the same patient
    population:
      - the TRUE view (uncorrupted), used ONLY to build the gold-standard
        reference graph -- this represents the actual underlying disease
        reality, which no method in this experiment is allowed to see
        directly.
      - the OBSERVED view, in which a `noise_rate` fraction of diagnosis
        entries are corrupted with a coding error BEFORE any site-level
        scheme (full/coarse) or harmonization logic is applied. Every
        candidate method -- naive AND harmonized -- only ever sees this
        observed, imperfect view, exactly as a real hospital would only
        ever record what its coders actually entered, not the platonic
        true diagnosis.

    Because harmonization canonicalizes the OBSERVED (already-corrupted)
    code, it has no way to recover the TRUE category once a corruption
    has changed which 3-digit bucket a record falls into -- there is no
    oracle information linking corrupted-code back to true-code. Recovery
    scores under noise_rate>0 are therefore genuine measurements of how
    much harmonization's advantage survives realistic coding error, not
    an algebraic guarantee.

    Site assignment (site_schemes) is fixed across replicates so this
    isolates variance due to the corruption draw specifically; each of
    `n_seeds` replicates uses an independent noise-injection seed, and we
    report mean +/- std (a single draw cannot distinguish a genuine
    noise-robustness trend from one arbitrary corruption realization).
    """
    df, site_schemes, site_missing = data_prep.prepare(
        n_sites=n_sites, coarse_fraction=coarse_fraction, missing_fraction=0.0, seed=seed)

    # TRUE view: build the gold-standard reference ONCE from the
    # UNCORRUPTED diag_1/2/3 columns (shared across every noise_rate and
    # every replicate -- it must never depend on the corruption draw).
    canonical_local_graphs = local_graph.build_all_local_graphs_canonical(df)
    gold_edges = federation.filter_min_weight(
        federation.build_centralized_gold_standard(canonical_local_graphs), config.MIN_EDGE_WEIGHT)

    results = []
    for noise_rate in noise_rates:
        _NOISE_SEED_BASE = 500
        replicates = [
            _run_noise_once(df, site_schemes, gold_edges, noise_rate,
                             seed=seed + _NOISE_SEED_BASE + i * 97 + int(noise_rate * 10000))
            for i in range(n_seeds if noise_rate > 0 else 1)
        ]
        agg = {"noise_rate": noise_rate, "n_seeds": len(replicates)}
        for key in ("naive_edge_jaccard", "naive_module_ari", "harmonized_edge_jaccard", "harmonized_module_ari"):
            vals = np.array([r[key] for r in replicates], dtype=float)
            agg[f"{key}_mean"] = float(vals.mean())
            agg[f"{key}_std"] = float(vals.std(ddof=1)) if len(replicates) > 1 else 0.0
        results.append(agg)
        print(f"noise_rate={noise_rate:<5} "
              f"naive: jaccard={agg['naive_edge_jaccard_mean']:.3f}+-{agg['naive_edge_jaccard_std']:.3f} "
              f"ari={agg['naive_module_ari_mean']:.3f}+-{agg['naive_module_ari_std']:.3f}  "
              f"harmonized: jaccard={agg['harmonized_edge_jaccard_mean']:.3f}+-{agg['harmonized_edge_jaccard_std']:.3f} "
              f"ari={agg['harmonized_module_ari_mean']:.3f}+-{agg['harmonized_module_ari_std']:.3f}")

    return results


def plot_noise_sweep(results: list[dict], out_name: str = "robustness_noise_sweep.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rates = [r["noise_rate"] for r in results]
    n_seeds = results[-1]["n_seeds"]  # last point is noise_rate>0, so uses full replication count
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.errorbar(rates, [r["naive_edge_jaccard_mean"] for r in results],
                yerr=[r["naive_edge_jaccard_std"] for r in results],
                marker="o", linestyle="--", capsize=3,
                color="#c0553f", label="Naive federation — edge Jaccard")
    ax.errorbar(rates, [r["naive_module_ari_mean"] for r in results],
                yerr=[r["naive_module_ari_std"] for r in results],
                marker="o", capsize=3,
                color="#c0553f", label="Naive federation — module ARI")
    ax.errorbar(rates, [r["harmonized_edge_jaccard_mean"] for r in results],
                yerr=[r["harmonized_edge_jaccard_std"] for r in results],
                marker="s", linestyle="--", capsize=3,
                color="#2f6f4f", label="Harmonized federation — edge Jaccard")
    ax.errorbar(rates, [r["harmonized_module_ari_mean"] for r in results],
                yerr=[r["harmonized_module_ari_std"] for r in results],
                marker="s", capsize=3,
                color="#2f6f4f", label="Harmonized federation — module ARI")
    ax.set_xlabel("Fraction of diagnosis records with a non-invertible coding error")
    ax.set_ylabel("Similarity to TRUE (uncorrupted) reference graph")
    ax.set_title(f"Non-circular robustness check: performance under genuine,\nunrecoverable coding-error noise (mean +/- std, {n_seeds} seeds)")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8)
    fig.tight_layout()

    out_path = config.OUTPUT_DIR / out_name
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    import json
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results = run_noise_sweep()
    with open(config.OUTPUT_DIR / "robustness_noise_sweep.json", "w") as f:
        json.dump(results, f, indent=2)
    plot_path = plot_noise_sweep(results)
    print(f"Saved -> {config.OUTPUT_DIR / 'robustness_noise_sweep.json'}, {plot_path}")
