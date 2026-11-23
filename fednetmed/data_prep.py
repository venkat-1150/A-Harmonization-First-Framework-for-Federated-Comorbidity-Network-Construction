"""
Data loading, ICD-9 code harmonization, and simulated multi-hospital
partitioning of the UCI "Diabetes 130-US hospitals" dataset.

The public dataset ships as one pooled file (no hospital ID column), so we
simulate a federated, multi-institution setting in the way the project
description calls for: patients are assigned to synthetic "sites", and a
subset of sites are given a coarser diagnosis-coding convention than
others. That coding-granularity gap is a stand-in for the real-world
ICD-9-vs-ICD-10 / schema mismatch problem described in the write-up.
"""

from __future__ import annotations

import re
import numpy as np
import pandas as pd
import logging

logger = logging.getLogger(__name__)

from . import config
from . import elixhauser


# ----------------------------------------------------------------------
# ICD-9 harmonization
# ----------------------------------------------------------------------
def canonical_category(code: str, use_elixhauser_bridge: bool = True) -> str | None:
    """
    Map a raw ICD-9/ICD-10-ish code string to its canonical category.

    As of this revision, canonicalization first attempts a genuine
    ICD-9<->ICD-10 RECONCILIATION for the 31 clinically-important chronic
    conditions covered by the Quan et al. (2005) Elixhauser comorbidity
    algorithm (see elixhauser.py): an ICD-9 code and an ICD-10 code that
    both indicate, e.g., congestive heart failure are mapped to the SAME
    canonical label ("ELIX:CHF"), because Quan et al. publish independent,
    validated mappings from each coding system into the same 31
    categories. This is a genuine (if partial) crosswalk, not merely a
    namespace separator -- but it only covers those 31 categories; codes
    outside them fall through to the coding-granularity-only behavior
    below, where ICD-9 and ICD-10 remain in separate namespaces. We
    consider this an honest partial fix: real, but not a universal
    ICD-9<->ICD-10 crosswalk (which would require the full CMS General
    Equivalence Mappings, not used here).

    Fallback behavior for codes outside the 31 Elixhauser categories:
        "250.83" -> "250"          (ICD-9 numeric)
        "250"    -> "250"
        "V27.0"  -> "V27"          (ICD-9 V-code)
        "E909"   -> "E909"         (ICD-9 E-code)
        "I42.0"  -> "ICD10:I42"    (generic ICD-10, still namespaced
                                     separately since no crosswalk exists
                                     for this specific code)
        "?"      -> None           (missing)

    `use_elixhauser_bridge=False` disables the cross-system reconciliation
    step above and falls straight through to the granularity-only fallback
    for every code. This exists so `ablation.py` can genuinely isolate the
    Elixhauser bridge's contribution to the full method (rather than
    approximating it some other way) -- the production pipeline always
    calls this with the default `True`.
    """
    if code is None:
        return None
    code = str(code).strip()
    if code == "" or code == "?" or code.lower() == "nan":
        return None

    # IMPORTANT: this function must be idempotent -- canonical_category(x)
    # can be applied a second time to its own output elsewhere in this
    # project's architecture (coarse-scheme sites pre-canonicalize once in
    # data_prep.prepare(), then local_graph.build_all_local_graphs_harmonized
    # canonicalizes again). The numeric/V/E branches below are naturally
    # idempotent (truncating an already-3-digit code returns itself), but
    # the Elixhauser/"ICD10:" outputs are NOT valid raw-code input formats,
    # so we short-circuit them here rather than let a second pass silently
    # fail to re-match and return None (a real bug caught during testing).
    if code.startswith("ELIX:") or code.startswith("ICD10:"):
        return code

    # First, attempt genuine ICD-9<->ICD-10 reconciliation via Elixhauser
    # (unless explicitly disabled -- see docstring).
    if use_elixhauser_bridge:
        icd_version = elixhauser.detect_icd_version(code)
        elix_category = elixhauser.elixhauser_category(code, icd_version)
        if elix_category is not None:
            return f"ELIX:{elix_category}"

    if code[0] == "V":
        digits = re.findall(r"\d+", code)
        if not digits:
            return None
        return f"V{digits[0][:2].zfill(2)}"

    if code[0] == "E":
        digits = re.findall(r"\d+", code)
        if not digits:
            return None
        return f"E{digits[0][:3]}"

    if code[0].isdigit():
        # Standard numeric ICD-9: keep the integer part (3 digits)
        integer_part = code.split(".")[0]
        if not integer_part.isdigit():
            return None
        return integer_part.zfill(3)

    # Anything else alphabetic (I42.0, R56.9, F19.939, S14.1, T51.0, ...)
    # is a generic ICD-10 code outside the Elixhauser categories.
    # Namespace it separately since no crosswalk covers it here.
    if code[0].isalpha():
        prefix_match = re.match(r"^[A-Za-z]\d{1,3}", code)
        if prefix_match:
            return f"ICD10:{prefix_match.group(0).upper()}"
        return None

    return None


def granularity_only_category(code: str) -> str | None:
    """
    Ablation helper: same as canonical_category() but with the Elixhauser
    cross-system bridge disabled, i.e. ONLY the coding-granularity fix
    (decimal ICD-9 -> 3-digit category, ICD-10 -> namespaced prefix) is
    applied, with no cross-condition reconciliation. Used by ablation.py
    to isolate how much of harmonized federation's benefit comes from
    granularity alignment alone vs. the added Elixhauser bridge.
    """
    return canonical_category(code, use_elixhauser_bridge=False)


def full_precision_code(code: str) -> str | None:
    """Return the code as-is (decimal-level precision), or None if missing."""
    if code is None:
        return None
    code = str(code).strip()
    if code == "" or code == "?" or code.lower() == "nan":
        return None
    return code


# ----------------------------------------------------------------------
# Loading + site assignment
# ----------------------------------------------------------------------
def load_raw() -> pd.DataFrame:
    if not config.DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at {config.DATA_PATH}. "
            f"Download the UCI Diabetes 130-US hospitals dataset and place it at that path."
        )
    df = pd.read_csv(config.DATA_PATH)
    return df


def assign_sites(df: pd.DataFrame, n_sites: int, seed: int) -> pd.DataFrame:
    """
    Deterministically assign each patient (not each encounter) to one
    simulated hospital site, so a given patient's records always live at
    the same "institution" -- mirroring how real patients don't split
    their care randomly across hospitals encounter-by-encounter.
    """
    rng = np.random.default_rng(seed)
    unique_patients = df["patient_nbr"].unique()
    site_for_patient = rng.integers(0, n_sites, size=len(unique_patients))
    patient_to_site = dict(zip(unique_patients, site_for_patient))

    df = df.copy()
    df["site_id"] = df["patient_nbr"].map(patient_to_site)
    return df


def assign_coding_scheme(n_sites: int, coarse_fraction: float, seed: int) -> dict[int, str]:
    """
    Decide, per site, whether it reports FULL-precision or COARSE-only
    ICD-9 codes. This is the deliberate source of topology/schema
    mismatch between "hospitals".
    """
    rng = np.random.default_rng(seed + 1)
    n_coarse = round(n_sites * coarse_fraction)
    site_ids = list(range(n_sites))
    coarse_sites = set(rng.choice(site_ids, size=n_coarse, replace=False))
    return {
        s: ("coarse" if s in coarse_sites else "full")
        for s in site_ids
    }


def assign_missingness_scheme(n_sites: int, missing_fraction: float, seed: int) -> dict[int, bool]:
    """
    Decide, per site, whether it records a third diagnosis field at all.
    A True value means that site's EHR schema simply never captures
    diag_3 -- every encounter at that site is missing it, regardless of
    the code's true value. This is a second, independent axis of
    topology mismatch (schema DEPTH, not coding GRANULARITY), and it's
    common in real multi-hospital data: not every system records the
    same number of diagnosis slots per encounter.
    """
    rng = np.random.default_rng(seed + 2)
    n_missing = round(n_sites * missing_fraction)
    site_ids = list(range(n_sites))
    missing_sites = set(rng.choice(site_ids, size=n_missing, replace=False))
    return {s: (s in missing_sites) for s in site_ids}


def prepare(n_sites: int = config.N_SITES,
            coarse_fraction: float = config.COARSE_SITE_FRACTION,
            missing_fraction: float = config.MISSING_DIAG3_SITE_FRACTION,
            seed: int = config.RANDOM_SEED
            ) -> tuple[pd.DataFrame, dict[int, str], dict[int, bool]]:
    """
    Full data-prep pipeline: load raw data, assign sites, assign each
    site's coding scheme AND missingness scheme, and attach a
    site-local view per diagnosis field (what that hospital would
    actually observe), plus the fully-harmonized 3-digit category used
    to build the centralized gold-standard graph.

    Returns
    -------
    df : DataFrame with added columns:
         site_id, scheme, drops_diag3,
         diag_1_local / diag_2_local / diag_3_local   (site's own view)
         diag_1_canon / diag_2_canon / diag_3_canon    (harmonized 3-digit,
                                                         computed from the
                                                         TRUE underlying data,
                                                         used only for the
                                                         gold-standard baseline)
    site_schemes  : dict mapping site_id -> "full" | "coarse"
    site_missing  : dict mapping site_id -> bool (True = site never records diag_3)
    """
    df = load_raw()
    df = assign_sites(df, n_sites, seed)
    site_schemes = assign_coding_scheme(n_sites, coarse_fraction, seed)
    site_missing = assign_missingness_scheme(n_sites, missing_fraction, seed)
    df["scheme"] = df["site_id"].map(site_schemes)
    df["drops_diag3"] = df["site_id"].map(site_missing)

    for col in config.DIAG_COLS:
        canon_series = df[col].apply(canonical_category)
        full_series = df[col].apply(full_precision_code)
        df[f"{col}_canon"] = canon_series

        # Vectorized (Series-only) construction of each site's local view --
        # avoids a slow row-wise apply(axis=1) that would otherwise touch
        # all 50 columns of the dataframe per row.
        is_coarse = (df["scheme"] == "coarse")
        local_series = full_series.where(~is_coarse, canon_series)
        if col == "diag_3":
            local_series = local_series.where(~df["drops_diag3"], None)
        df[f"{col}_local"] = local_series

    return df, site_schemes, site_missing
