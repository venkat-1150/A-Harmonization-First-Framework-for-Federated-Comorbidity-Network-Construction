"""
Real multi-hospital data ingestion: eICU Collaborative Research Database.

Unlike fednetmed.data_prep (which SIMULATES multiple hospitals by
partitioning one pooled dataset with an artificially-injected schema
mismatch), this module reads GENUINELY separate hospitals: eICU-CRD
contains diagnosis records from ~208 independently-operated US hospitals,
each with its own `hospitalid`, contributed to a shared research database
but never centrally harmonized by the contributing institutions.

Two real, MEASURED (not simulated) sources of topology mismatch appear
directly in this data:

  1. Coding-system / coding-completeness mismatch: about 16% of diagnosis
     records across the dataset have no structured ICD-9/ICD-10 code at
     all (only a free-text, pipe-delimited `diagnosisstring` hierarchy,
     e.g. "cardiovascular|chest pain / ASHD|coronary artery disease").
     The rate at which a hospital's records carry a structured code
     varies substantially by hospital (measured range across the 208
     hospitals in this cohort: ~32% to ~98%) -- this is real institutional
     heterogeneity, not an assigned simulation parameter.

  2. ICD-9 / ICD-10 coexistence: the `icd9code` field mixes both coding
     systems (structured codes transitioned mid-collection-period), so
     even records WITH a structured code aren't on a single shared
     vocabulary. `data_prep.canonical_category` namespaces ICD-10 codes
     separately (`ICD10:<category>`) since no crosswalk is applied here --
     an explicit, documented scope limit (see project README).

Required files (NOT included/redistributed here -- obtain via a
credentialed PhysioNet account and place locally; do not commit them to
version control, per the eICU-CRD Data Use Agreement):
    patient.csv[.gz]      -- patientunitstayid, hospitalid, uniquepid, ...
    diagnosis.csv[.gz]    -- patientunitstayid, diagnosisstring, icd9code, ...
    hospital.csv[.gz]     -- hospitalid, numbedscategory, teachingstatus, region
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import logging

logger = logging.getLogger(__name__)

from . import config
from .data_prep import canonical_category
from .local_graph import edge_counts_from_sets, node_counts_from_sets


# ----------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------
def _resolve_eicu_file(data_dir: Path, key: str, default_name: str) -> Path:
    fpath = data_dir / default_name
    if fpath.exists():
        return fpath
    for candidate in [f"{key}.csv", f"{key}_csv.gz", f"{key}.csv.gz"]:
        cpath = data_dir / candidate
        if cpath.exists():
            return cpath
    raise FileNotFoundError(
        f"Required eICU file for '{key}' not found in {data_dir}. "
        f"Expected '{default_name}' or '{key}.csv' / '{key}_csv.gz'."
    )


def load_eicu(data_dir: Path | str,
              patient_file: str = "patient_csv.gz",
              diagnosis_file: str = "diagnosis_csv.gz",
              hospital_file: str = "hospital_csv.gz") -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load the three required eICU-CRD tables, trimmed to needed columns."""
    data_dir = Path(data_dir)
    if not data_dir.is_dir():
        raise FileNotFoundError(
            f"eICU data directory not found: {data_dir}. "
            f"Provide a valid directory containing the eICU-CRD CSV files."
        )

    patient_path = _resolve_eicu_file(data_dir, "patient", patient_file)
    diagnosis_path = _resolve_eicu_file(data_dir, "diagnosis", diagnosis_file)
    hospital_path = _resolve_eicu_file(data_dir, "hospital", hospital_file)

    patient = pd.read_csv(patient_path,
                           usecols=["patientunitstayid", "hospitalid", "uniquepid"])
    diagnosis = pd.read_csv(diagnosis_path,
                             usecols=["patientunitstayid", "diagnosisstring",
                                      "icd9code", "diagnosispriority"])
    hospital = pd.read_csv(hospital_path)

    return patient, diagnosis, hospital



# ----------------------------------------------------------------------
# Per-record code extraction
# ----------------------------------------------------------------------
def _first_icd_token(icd9code_field) -> str | None:
    """eICU's icd9code field holds comma-separated codes (ICD-9 then/or
    ICD-10 variants of the same diagnosis, occasionally several of each).
    We take the first token as the record's primary structured code."""
    if icd9code_field is None or pd.isna(icd9code_field):
        return None
    s = str(icd9code_field).strip()
    if s == "" or s.lower() == "nan":
        return None
    return s.split(",")[0].strip()


def local_code(icd9code_field, diagnosisstring: str) -> str | None:
    """
    The maximal-precision representation actually available for this
    record: the raw structured code if present (full ICD-9/ICD-10
    precision), otherwise the full diagnosisstring hierarchy as a
    fallback. This mirrors each hospital's own local view -- no
    reconciliation applied.
    """
    token = _first_icd_token(icd9code_field)
    if token is not None:
        return token
    if diagnosisstring is None or pd.isna(diagnosisstring):
        return None
    return diagnosisstring


def canon_code(icd9code_field, diagnosisstring: str, string_levels: int = 2) -> str | None:
    """
    The harmonized representation: canonicalize the structured code if
    present (see data_prep.canonical_category); otherwise fall back to
    the top `string_levels` segments of the diagnosisstring hierarchy as
    a coarse, shared categorical label (namespaced "SYS:" so it can never
    collide with a numeric ICD-9 category or an "ICD10:" one).
    """
    token = _first_icd_token(icd9code_field)
    if token is not None:
        canon = canonical_category(token)
        if canon is not None:
            return canon
    if diagnosisstring is None or pd.isna(diagnosisstring):
        return None
    levels = str(diagnosisstring).split("|")[:string_levels]
    return "SYS:" + "|".join(levels)


# ----------------------------------------------------------------------
# Per-stay aggregation and per-hospital graph construction
# ----------------------------------------------------------------------
def prepare(data_dir: Path | str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load and pre-process eICU into a per-stay table with both local and
    canonical code assigned to every diagnosis record, joined to each
    stay's real hospitalid.

    Returns
    -------
    diag : DataFrame, one row per diagnosis record, columns include
           patientunitstayid, hospitalid, local_code, canon_code
    hospital_meta : DataFrame of per-hospital metadata (region, teaching
           status, bed count) plus a measured ICD-9/10 structured-code
           coverage rate per hospital, for reporting real heterogeneity.
    """
    patient, diagnosis, hospital = load_eicu(data_dir)

    diagnosis = diagnosis.merge(patient[["patientunitstayid", "hospitalid"]],
                                 on="patientunitstayid", how="inner")

    diagnosis["local_code"] = [
        local_code(icd, s) for icd, s in zip(diagnosis["icd9code"], diagnosis["diagnosisstring"])
    ]
    diagnosis["canon_code"] = [
        canon_code(icd, s) for icd, s in zip(diagnosis["icd9code"], diagnosis["diagnosisstring"])
    ]
    diagnosis["has_structured_code"] = diagnosis["icd9code"].apply(
        lambda x: _first_icd_token(x) is not None)

    coverage = diagnosis.groupby("hospitalid")["has_structured_code"].mean().rename("icd_coverage_rate")
    n_stays = diagnosis.groupby("hospitalid")["patientunitstayid"].nunique().rename("n_stays")
    hospital_meta = hospital.merge(coverage, on="hospitalid", how="left") \
                             .merge(n_stays, on="hospitalid", how="left")

    return diagnosis, hospital_meta


def _stay_code_sets(site_diag: pd.DataFrame, code_col: str) -> list[set]:
    """Group a hospital's diagnosis rows by stay, returning one
    de-duplicated code set per stay (variable length, unlike the fixed
    3-column UCI format)."""
    grouped = site_diag.groupby("patientunitstayid")[code_col].apply(
        lambda s: {c for c in s if c is not None and not pd.isna(c)}
    )
    return [codes for codes in grouped if len(codes) >= 2]


def build_all_site_graphs(diag: pd.DataFrame, code_col: str, min_stays: int = 20) -> dict:
    """
    Build one real per-hospital graph, using whichever code column is
    passed in ("local_code" for the unharmonized/naive pathway,
    "canon_code" for the harmonized pathway).

    Hospitals with fewer than `min_stays` stays are dropped -- eICU
    includes some very low-volume contributing sites where per-site
    statistics would be too sparse to be meaningful (and, incidentally,
    too easy to re-identify from aggregate counts alone).

    Returns {hospitalid: {"edges": Counter, "nodes": Counter, "n_encounters": int}}
    """
    site_graphs = {}
    for hospital_id, site_diag in diag.groupby("hospitalid"):
        n_stays = site_diag["patientunitstayid"].nunique()
        if n_stays < min_stays:
            continue
        code_sets = _stay_code_sets(site_diag, code_col)
        edges = edge_counts_from_sets(code_sets)
        nodes = node_counts_from_sets(code_sets)
        site_graphs[hospital_id] = {
            "edges": edges,
            "nodes": nodes,
            "n_encounters": n_stays,
        }
    return site_graphs
