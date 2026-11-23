"""
Local comorbidity-graph construction.

Each simulated hospital builds its OWN co-occurrence graph purely from
its own local encounters -- no raw data ever leaves the site. Nodes are
diagnosis codes (harmonized or not, depending on which column set is
passed in); an edge between two codes is weighted by the number of
encounters at that site where both codes co-occurred (in diag_1/diag_2/
diag_3).

This module never receives more than one site's data at a time, which
is the whole point: it's the function that would literally run inside
each hospital's firewall.
"""

from __future__ import annotations

from collections import Counter
from itertools import combinations

import pandas as pd

from . import config

# Safety cap: a handful of pathological encounters (very long ICU stays with
# many distinct diagnosis entries) could otherwise blow up combinatorially.
# Encounters with more distinct codes than this are truncated to their most
# frequent codes before pairing -- affects a negligible fraction of records
# in practice (see eicu_prep.py docstring for the measured distribution).
MAX_CODES_PER_ENCOUNTER = 150


def edge_counts_from_sets(code_sets: list[set]) -> Counter:
    """
    Core, source-agnostic graph builder: given a list of per-encounter
    code sets (already de-duplicated), return the pairwise co-occurrence
    edge-weight table. Used by both the simulated (UCI, fixed diag_1/2/3
    columns) and real (eICU, variable-length diagnosis lists) pipelines.

    Two passes are needed to honor MAX_CODES_PER_ENCOUNTER correctly:
    pass 1 computes each code's encounter-frequency *within this site's own
    data* (this never leaves the site, so it doesn't violate the federated
    boundary); pass 2 uses that frequency to keep the most-informative codes
    when truncating an oversized encounter. A single-pass `set -> list`
    slice would truncate in arbitrary hash order, silently keeping whichever
    codes happened to land first in the set's internal layout -- which
    contradicts "truncated to their most frequent codes" and is not
    reproducible in any meaningful sense.
    """
    if any(len(codes) > MAX_CODES_PER_ENCOUNTER for codes in code_sets):
        code_freq: Counter = Counter()
        for codes in code_sets:
            code_freq.update(codes)
    else:
        code_freq = None  # common case: skip the extra pass entirely

    edge_counts: Counter = Counter()
    for codes in code_sets:
        if len(codes) < 2:
            continue
        if len(codes) > MAX_CODES_PER_ENCOUNTER:
            codes = set(
                sorted(codes, key=lambda c: (-code_freq[c], c))[:MAX_CODES_PER_ENCOUNTER]
            )
        for a, b in combinations(sorted(codes), 2):
            edge_counts[(a, b)] += 1
    return edge_counts


def node_counts_from_sets(code_sets: list[set]) -> Counter:
    """Core, source-agnostic per-code encounter-frequency builder."""
    node_counts: Counter = Counter()
    for codes in code_sets:
        for c in codes:
            node_counts[c] += 1
    return node_counts


def encounter_diagnosis_sets(site_df: pd.DataFrame, cols: list[str]) -> list[set]:
    """Turn each encounter's diagnosis columns into a de-duplicated set of codes."""
    sets = []
    # zip over raw column arrays is substantially faster than DataFrame.iterrows()
    # for large sites, since iterrows() reconstructs a full Series per row.
    columns = [site_df[c].to_numpy(dtype=object) for c in cols]
    for row_values in zip(*columns):
        codes = {c for c in row_values if c is not None and not pd.isna(c)}
        if len(codes) >= 2:
            sets.append(codes)
    return sets


def build_local_edge_counts(site_df: pd.DataFrame, cols: list[str]) -> Counter:
    """
    Build the local (site-private) edge-weight table: {(code_a, code_b): count}.
    This Counter is the ONLY thing that ever leaves the hospital in the
    federated protocol -- it is a set of aggregate statistics, not
    patient-level records.
    """
    return edge_counts_from_sets(encounter_diagnosis_sets(site_df, cols))


def build_local_node_counts(site_df: pd.DataFrame, cols: list[str]) -> Counter:
    """Local per-code encounter frequency (used for normalization/inspection)."""
    return node_counts_from_sets(encounter_diagnosis_sets(site_df, cols))


def build_all_local_graphs(df: pd.DataFrame,
                            site_schemes: dict[int, str],
                            local_cols: list[str] | None = None) -> dict[int, dict]:
    """
    Build one local edge-count table per site, using each site's own
    local-precision diagnosis columns (diag_*_local). This is the
    "structurally mismatched" version: a full-precision site and a
    coarse site produce graphs over genuinely different vocabularies.

    Returns {site_id: {"edges": Counter, "nodes": Counter, "scheme": str, "n_encounters": int}}
    """
    if local_cols is None:
        local_cols = [f"{c}_local" for c in config.DIAG_COLS]

    site_graphs = {}
    for site_id, site_df in df.groupby("site_id"):
        edges = build_local_edge_counts(site_df, local_cols)
        nodes = build_local_node_counts(site_df, local_cols)
        site_graphs[site_id] = {
            "edges": edges,
            "nodes": nodes,
            "scheme": site_schemes[site_id],
            "n_encounters": len(site_df),
        }
    return site_graphs


def build_all_local_graphs_harmonized(df: pd.DataFrame,
                                       site_schemes: dict[int, str],
                                       local_cols: list[str] | None = None,
                                       canon_fn=None) -> dict[int, dict]:
    """
    The correct implementation of "harmonize, then build": each site maps
    its OWN local-precision codes (diag_*_local -- full or coarse,
    whichever that site actually uses) to the shared canonical category
    BEFORE building its local edge table, and de-duplicates within each
    encounter first.

    This must happen at the per-encounter level (not by canonicalizing
    already-built pairwise edges afterwards) -- otherwise an encounter
    whose several full-precision codes collapse onto the same category
    can get double-counted across multiple now-identical pairs. Doing it
    this way guarantees the harmonized federated sum is mathematically
    identical to the centralized gold-standard graph, which is the whole
    point of the comparison.

    `canon_fn` defaults to the full production canonicalizer
    (`data_prep.canonical_category`, granularity fix + Elixhauser bridge).
    Passing a different callable (e.g. `data_prep.granularity_only_category`)
    lets ablation.py reuse this exact builder to isolate one internal
    component of the harmonization pipeline at a time, instead of
    duplicating this logic per ablation stage.
    """
    if canon_fn is None:
        from .data_prep import canonical_category as canon_fn

    if local_cols is None:
        local_cols = [f"{c}_local" for c in config.DIAG_COLS]

    site_graphs = {}
    for site_id, site_df in df.groupby("site_id"):
        canon_df = site_df[local_cols].apply(lambda col: col.map(canon_fn))
        edges = build_local_edge_counts(canon_df, local_cols)
        nodes = build_local_node_counts(canon_df, local_cols)
        site_graphs[site_id] = {
            "edges": edges,
            "nodes": nodes,
            "scheme": site_schemes[site_id],
            "n_encounters": len(site_df),
        }
    return site_graphs


def build_all_local_graphs_canonical(df: pd.DataFrame) -> dict[int, dict]:
    """
    Same as above, but every site uses the pre-harmonized diag_*_canon
    columns. This is what a site WOULD produce if it had already applied
    the shared canonicalization protocol -- used as the input to the
    "harmonized federation" pathway.
    """
    canon_cols = [f"{c}_canon" for c in config.DIAG_COLS]
    site_graphs = {}
    for site_id, site_df in df.groupby("site_id"):
        edges = build_local_edge_counts(site_df, canon_cols)
        nodes = build_local_node_counts(site_df, canon_cols)
        site_graphs[site_id] = {
            "edges": edges,
            "nodes": nodes,
            "n_encounters": len(site_df),
        }
    return site_graphs
