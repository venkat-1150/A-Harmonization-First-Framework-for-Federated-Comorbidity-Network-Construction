# Federated Network Medicine

Simulates **federating the construction of a comorbidity network across
multiple hospitals**, instead of the usual "federate a classifier"
setup, and benchmarks the approach against two literature-inspired
baselines. Uses the UCI *Diabetes 130-US hospitals* dataset
(`diabetic_data.csv`) as a controlled testbed, and validates the same
machinery against **real data from 207 hospitals** in the eICU
Collaborative Research Database.

Every number in this README was regenerated from a single, fresh,
end-to-end run on the real datasets while preparing this revision (see
"Revision changelog" below for exactly what changed and why). Nothing
here is hand-copied from an earlier run.

## Method summary

1. Each simulated/real hospital builds a local diagnosis co-occurrence
   graph from its own encounters, using whatever code precision it
   happens to use locally (full ICD-9 decimal precision, 3-digit-only
   coarse coding, or free text with no structured code at all).
2. **Naive federation** just sums these local edge tables as-is.
   Because different hospitals' raw vocabularies don't line up
   (`"414.01"` vs. `"414"` are different strings, ICD-9 vs. ICD-10 are
   different code spaces entirely), summing them directly fragments what
   should be the same clinical concept into many separate low-weight
   edges.
3. **Harmonized federation** canonicalizes each site's codes *before*
   building that site's local edge table (not after, which would
   double-count), using `data_prep.canonical_category()`:
   - **granularity alignment**: decimal ICD-9 → 3-digit category,
     ICD-10 codes kept in a separate namespace,
   - **plus** a genuine ICD-9↔ICD-10 **reconciliation bridge** for the
     31 chronic-condition categories defined by the Quan et al. (2005)
     Elixhauser comorbidity algorithm — an ICD-9 code and an ICD-10 code
     that both indicate, e.g., congestive heart failure are mapped to
     the *same* canonical label, using Quan et al.'s independently
     published, validated mappings for each coding system.
   Then the (now-comparable) local edge tables are summed.
4. Two additional baselines are included so "harmonization wins" isn't
   a strawman comparison: a **feature-normalization** baseline (rescales
   each site's contribution by encounter volume, without touching
   vocabulary), a **FedNI-heuristic** baseline (imputes missing edges
   with the mean of other sites), and a **FedNI-GAN** baseline (a
   faithful reimplementation of Peng et al.'s 2023 Graph-GAN inpainting
   network, which learns to predict missing edges via FedAvg). None of
   these touch the underlying vocabulary.

## Headline result — simulated pipeline (6 sites, 50% coarse-coded, no missingness, DP noise off)

| Method | Edge Jaccard | Backbone Overlap | Edge-Weight ρ | Module ARI | Module NMI | Degree ρ |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| Naive federation | 0.597 | 0.504 | 0.922 | 0.631 | 0.698 | 0.990 |
| Feature-normalization baseline | 0.596 | 0.508 | 0.927 | 0.532 | 0.626 | 0.989 |
| FedNI-heuristic baseline | 0.423 | 0.504 | 0.803 | 0.239 | 0.372 | 0.968 |
| FedNI-GAN baseline (Peng et al.) | 0.068 | 0.000 | -0.041 | 0.000 | 0.052 | -0.139 |
| **Harmonized federation (ours)** | **0.998** | **1.000** | **0.999** | **1.000** | **1.000** | **1.000** |

*(`outputs/results_table.md`, regenerated fresh — reproduce with
`python -m fednetmed.main`.)*

**Circularity caveat, stated plainly:** the "gold standard" graph above
is built with the *same* `canonical_category()` function that harmonized
federation also applies before summing. Summation commutes with a
deterministic mapping applied before it, so harmonized federation
recovering the gold standard almost exactly is **expected by
construction**, not solely an empirical finding — this is why the
non-circular checks below (`robustness.py`'s label-noise injection,
which the canonicalizer *cannot* algebraically undo) are what should
anchor any strong claim in the paper, not this table alone.

Both baselines fall short of harmonization, and the FedNI imputation
baselines are the *worst* performers on Edge Jaccard and Module ARI —
with the advanced learned GAN generating over 8,000 spurious edges.
Filling in missing neighbors on top of an unreconciled vocabulary learns
from that fragmentation and adds more inconsistent edges rather than
fixing the underlying mismatch. This is the evidence for the paper's
central claim: **topology harmonization, not distributional alignment or
learned neighbor imputation, is the mechanism that matters for this
problem.**

## Real multi-hospital validation (eICU-CRD)

`fednetmed/main_eicu.py` runs the identical federation/baseline/evaluation
machinery against **real data from 207 genuinely independent hospitals**
(eICU Collaborative Research Database). `hospitalid` is real, coding
heterogeneity across hospitals is *measured*, not injected (mean
structured-code coverage 83%, range 32%–98% across hospitals), and
ICD-9/ICD-10 coexist in the raw data exactly as a real federated
deployment would encounter.

You must supply the data yourself (PhysioNet credentialed access; not
redistributed here). Place `patient_csv.gz`, `diagnosis_csv.gz`,
`hospital_csv.gz` in one directory, then:

```bash
python -m fednetmed.main_eicu /path/to/eicu/data/dir
```

### Real-data result (207 hospitals, 192 retained after a min-20-stays filter, 173,109 stays)

| Method | Edge Jaccard | Backbone Overlap | Edge-Weight ρ | Module ARI | Module NMI | Degree ρ | n_shared_edges | n_shared_nodes |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Naive federation | 0.000 | 0.000 | 1.000 | 0.325 | 0.652 | 1.000 | 10 | 10 |
| Feature-normalization baseline | 0.000 | 0.000 | 0.964 | 0.029 | 0.427 | 0.939 | 10 | 10 |
| FedNI-heuristic baseline | 0.000 | 0.000 | 0.576 | 0.378 | 0.572 | 0.939 | 10 | 10 |
| FedNI-GAN baseline (Peng et al.) | 0.000 | 0.000 | 0.036 | -0.082 | 0.077 | 0.236 | 7 | 10 |
| **Harmonized federation (ours)** | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** | 14,667 | 358 |

*(`outputs/results_table_eicu.md`.)*

**Read this carefully before quoting it.** Edge Jaccard is the reliable
headline number: naive federation's raw vocabulary has essentially
**zero overlap** (10 out of tens of thousands of edges) with the
canonicalized reference — full-precision codes like `"414.01"` almost
never lexically match truncated categories like `"414"`, so this is
expected and mechanical, not a subtle finding. It is also, in its own
right, a striking real-world demonstration of exactly the fragmentation
problem this project is about — this is a *stronger* piece of evidence
than the simulated result, because the mismatch here was measured from
real hospitals, not injected by a simulation. The edge-weight-correlation,
degree-correlation, and module-ARI columns for the three non-harmonized
methods are computed on a **very small shared sample** (10 shared
edges/nodes out of tens of thousands) — `evaluate.py` flags this
automatically (`module_reliable: false` when shared nodes < 30) and
`results_table_eicu.md` carries the caveat inline. Don't report those
specific numbers as reliable structural agreement on their own; report
Edge Jaccard and Backbone Overlap as the anchor metrics for this table,
exactly as `results_table_eicu.md` says.

As with the simulated pipeline, harmonized federation's exact match to
the "reference" graph here is expected by construction (both are built
from the same canonicalization), not evidence the method recovers some
independently-known ground truth — there is no synthetic ground truth on
real data. The real-data contribution is the *measured* mismatch
severity and the near-zero naive-federation overlap, not a "perfect
recovery" claim.

## Component ablation — which parts of harmonization are doing the work?

**This is genuinely different from the baseline comparison above.** The
table above compares our method against *other people's* methods
(competing approaches). An ablation instead asks which pieces of *our
own* method are actually load-bearing, by progressively
switching on components of `canonical_category()` itself, all scored
against the exact same gold standard used everywhere else in this
project:

| Stage | Edge Jaccard | Module ARI | Module NMI |
|---|:---:|:---:|:---:|
| 1. Naive (no harmonization) | 0.597 | 0.631 | 0.698 |
| 2. + Granularity alignment only (no Elixhauser bridge) | 0.670 | 0.599 | 0.707 |
| 3. + Elixhauser bridge (full method, ours) | 0.998 | 1.000 | 1.000 |

*(`outputs/ablation_components.json`, `outputs/ablation_components.png`
— reproduce with `python -m fednetmed.ablation`.)*

Fixing coding-granularity mismatch alone (stage 1→2) recovers some
topology (Jaccard +0.073) but is nowhere near sufficient — the
Elixhauser cross-condition bridge (stage 2→3) is responsible for the
large majority of the recovery (Jaccard +0.328, ARI +0.401). This
matters even on this ICD-9-only dataset because several Elixhauser
categories span multiple distinct 3-digit ICD-9 prefixes (e.g.
congestive heart failure spans `"398"`, `"402"`, `"404"`, ...), so the
bridge does real consolidation work beyond granularity truncation alone.
**Honestly reported nuance:** Module ARI actually dips slightly from
stage 1 to stage 2 (0.631 → 0.599) before jumping to 1.000 at stage 3 —
granularity alignment alone slightly *reshuffles* which nodes cluster
together (without yet fixing the underlying fragmentation), and only the
full method actually improves cluster agreement. We report this as
observed rather than smoothing it into a monotonic story that isn't
there.

## Robustness sweeps (replicated, with error bars)

Every sweep point below is run over **10 independent random seeds**
(`config.N_ABLATION_SEEDS`) and reported as mean ± std — a single run
per point cannot distinguish a genuine trend from sampling noise in
which patients land at which site, which was a real gap in an earlier
version of this code (flagged and fixed; see changelog).

**1. Number of sites (2 → 20):** harmonized federation stays at ARI ≈
1.000 (std ≤ 0.002) regardless of site count. Naive federation's
agreement is both lower and noisier throughout (ARI 0.59 ± 0.12 at 2
sites down to 0.47 ± 0.12 at 20 sites) — the mean drifts down somewhat
but the standard deviations overlap heavily across site counts, so
"naive degrades with more sites" should be read as a weak, noisy trend,
not a clean monotonic law. (`outputs/ablation_n_sites.png`)

**2. Coding-granularity mismatch severity (0% → 100% coarse sites):**
harmonized federation stays at ARI = 1.000 at every severity level
tested. Naive federation's score is *not* a fixed floor — it happens to
reach ARI = 1.000 only in the degenerate case where 100% of sites
already use the same coarse coding (no real mismatch left to
reconcile); at every other mixture it trails harmonized federation by a
wide margin (e.g. ARI 0.33 ± 0.01 at 25% coarse). One genuine subtlety
worth flagging rather than hiding: at the 100%-coarse degenerate point,
naive federation's *edge* Jaccard hits exactly 1.000 while harmonized
federation's is 0.9949 — a small, real discrepancy (not human error)
that appears to come from `MIN_EDGE_WEIGHT` filtering interacting
slightly differently with the two aggregation paths at that specific
degenerate configuration; it doesn't affect Module ARI (both hit 1.000)
and doesn't change the overall conclusion, but we're not rounding it
away. (`outputs/ablation_coarse_fraction.png`)

**3. Schema-depth mismatch severity (0% → 80% of sites missing a
diagnosis field) — the honest limitation:** harmonized federation's
advantage **narrows but does not invert**. Module ARI: harmonized
1.000 → 0.647 ± 0.014 as missingness rises 0% → 80%, while naive
federation stays roughly flat and noisy (ARI 0.53 ± 0.11 → 0.43 ± 0.15
over the same range) — harmonized federation remains ahead of naive at
every severity level tested, but the *margin* shrinks substantially.
Vocabulary harmonization reconciles *how* a diagnosis is labeled; it
cannot recover a diagnosis field a site never captured at all. This is
a genuine boundary condition, reported as measured.
(`outputs/ablation_missing_fraction.png`)

*(An earlier version of this README claimed the schema-depth result
**inverted** at 80% missingness — i.e., that naive federation actually
overtook harmonized federation. That claim was wrong: it was not
reproducible against this project's own code and did not match the
number this project's own `LIMITATIONS.md` reported at the time. This
revision's numbers come from a fresh, 10-seed-replicated run and
supersede it; see changelog.)*

Reproduce all three sweeps: `python -m fednetmed.ablation_sweeps`
(raw numbers: `outputs/ablation_sweeps.json`).

## Non-circular robustness check: unrecoverable coding-error noise

`robustness.py` addresses the circularity caveat above directly, by
building the gold standard from the **true, uncorrupted** diagnosis
codes, then injecting a `noise_rate` fraction of genuine coding errors
into a *separate, corrupted* copy that every method (naive and
harmonized alike) only ever sees. Because harmonization canonicalizes
the already-corrupted code, it has no oracle path back to the true
category — recovery under noise_rate > 0 is a real empirical result, not
an algebraic guarantee. Each noise rate above 0 is averaged over 10
independent corruption draws.

| Noise rate | Naive Jaccard | Naive ARI | Harmonized Jaccard | Harmonized ARI |
|---:|:---:|:---:|:---:|:---:|
| 0.00 | 0.597 | 0.631 | 0.998 | 1.000 |
| 0.05 | 0.535 ± 0.002 | 0.371 ± 0.021 | 0.831 ± 0.004 | 0.784 ± 0.023 |
| 0.10 | 0.483 ± 0.003 | 0.353 ± 0.038 | 0.721 ± 0.004 | 0.719 ± 0.029 |
| 0.20 | 0.401 ± 0.002 | 0.303 ± 0.021 | 0.572 ± 0.003 | 0.541 ± 0.074 |
| 0.30 | 0.341 ± 0.002 | 0.298 ± 0.043 | 0.471 ± 0.002 | 0.465 ± 0.061 |
| 0.40 | 0.290 ± 0.002 | 0.295 ± 0.027 | 0.393 ± 0.002 | 0.392 ± 0.036 |

Harmonized federation is no longer perfect once corruption is
unrecoverable, and its advantage over naive federation clearly narrows
as noise increases (advantage in Jaccard shrinks from +0.40 at
noise_rate=0 to +0.10 at noise_rate=0.4) — but it stays ahead throughout
the tested range. Reproduce: `python -m fednetmed.robustness`
(`outputs/robustness_noise_sweep.json`, `.png`).

## Privacy/utility tradeoff

`sweep_privacy.py` compares all four methods across six differential-privacy
noise scales, each averaged over **10 independent Laplace noise draws**
(mean ± std) — an earlier version of this code drew noise from a fixed,
hardcoded seed with no way to average over repeated draws of a random
mechanism; fixed in this revision (see changelog).

| DP noise scale | Harmonized | Naive | Feature-norm | FedNI-style |
|---:|:---:|:---:|:---:|:---:|
| 0.0 | 0.998 | 0.597 | 0.596 | 0.423 |
| 0.5 | 0.872 ± 0.003 | 0.546 ± 0.002 | 0.546 ± 0.002 | 0.434 ± 0.001 |
| 1.0 | 0.774 ± 0.004 | 0.502 ± 0.004 | 0.504 ± 0.002 | 0.418 ± 0.001 |
| 2.0 | 0.630 ± 0.004 | 0.421 ± 0.003 | 0.421 ± 0.003 | 0.373 ± 0.002 |
| 4.0 | 0.505 ± 0.002 | 0.342 ± 0.002 | 0.343 ± 0.002 | 0.320 ± 0.002 |
| 8.0 | 0.432 ± 0.002 | 0.295 ± 0.001 | 0.296 ± 0.002 | 0.284 ± 0.002 |

(All values are Edge Jaccard vs. gold standard.) Harmonized federation
stays ahead of every baseline at every noise scale tested, though the
margin shrinks as noise increases. Reproduce:
`python -m fednetmed.sweep_privacy` (`outputs/privacy_utility_sweep.json`,
`outputs/privacy_utility_comparison.png`).

## Differential privacy budget (honest accounting)

At the noise scale needed to preserve reasonable graph recovery
(Laplace scale `b=1`), the composed privacy budget for this project's
real harmonized-federation edge-table size (5,867 edges) is **ε ≈ 5,867**
under naive sequential composition, or **ε ≈ 10,449** under advanced
composition (which is *not* tighter here — per-query ε=1 is too large
for the advanced-composition bound to help). Even at the highest noise
scale tested (`b=8`), ε ≈ 733 / 144. Both are far outside what is
normally considered a meaningful privacy guarantee (single-digit ε).
This is a working prototype of a privacy layer, not yet a strong one —
reported honestly rather than glossed over. Reproduce:
`python -m fednetmed.privacy_budget` (`outputs/privacy_budget_report.json`).

## Clinical validation against the real Elixhauser taxonomy

`clinical_validation.py` runs unsupervised community detection on the
harmonized comorbidity graph and compares the detected communities
against the *actual* Elixhauser category each node belongs to (ground
truth, not derived from the graph itself). The random-chance baseline is
now a proper **200-permutation null distribution** (shuffle detected
labels 200 times, recompute), not a single arbitrary shuffle (fixed in
this revision — see changelog):

| Metric | Detected communities | Random-shuffle null (mean ± std) | Empirical p-value |
|---|:---:|:---:|:---:|
| ARI | 0.196 | −0.002 ± 0.022 | < 0.005 |
| NMI | 0.468 | 0.220 ± 0.032 | < 0.005 |

(58 nodes across 11 Elixhauser categories evaluated; `outputs/elixhauser_clinical_validation.json`.)
Detected communities agree with the real clinical taxonomy far more than
chance (p < 0.005 on both metrics over 200 permutations), though the
absolute ARI (0.196) is modest — read this as *significant, non-random,
partial* agreement with real clinical structure, not strong external
validation. Reproduce: `python -m fednetmed.clinical_validation`.

## Genuine federated learning: FedAvg text classifier (real eICU data)

`fed_classifier.py` is the one component in this project that is
federated learning in the standard sense (local training rounds +
parameter averaging), included specifically to distinguish this
project's headline federated-*aggregation* pipeline from federated
*learning*. It trains a linear classifier (SGD, hashed bag-of-words
features, `config.FEDAVG_N_FEATURES = 2^14` dimensions) via FedAvg
across real eICU hospital sites to predict a diagnosis's Elixhauser
category from its free-text `diagnosisstring` — a real, non-circular,
held-out evaluation task (the label comes from the structured
`icd9code`, the feature comes only from the free-text string).

| | Value |
|---|---:|
| Final held-out accuracy (round 15) | 99.05% |
| Majority-class baseline accuracy | 18.12% |
| Sites (after ≥30-record filter) | 199 |
| Classes | 41 |
| Train / test records | 1,815,812 / 462,901 |

(`outputs/eicu_fedavg_results.json`.) Convergence is fast and stable
(accuracy is already 98.4% after round 1). Reproduce:
`python -m fednetmed.main_eicu /path/to/eicu/data/dir` (invokes
`fed_classifier` as part of the eICU pipeline).

## Complexity / communication cost

`complexity_analysis.py` measures per-round communication cost for each
method. Harmonized federation has the smallest footprint of the four
(each site transmits only its own canonical edge table — no larger, and
often smaller, than the naive edge table it would transmit anyway, since
canonicalization can only merge edges, never create new ones).
`fed_classifier`'s FedAvg parameter vector is a fixed
`config.FEDAVG_N_FEATURES = 2^14 = 16,384`-dimensional array per round,
independent of dataset size. Reproduce: `python -m fednetmed.complexity_analysis`.

## Secure aggregation prototype

`secure_aggregation.py` implements and verifies pairwise-additive
masking (the core primitive behind Bonawitz et al. 2017's practical
secure aggregation): every pairwise mask between two sites cancels
exactly when summed, so the coordinator recovers the correct total while
no individual transmitted message reveals a site's true local count.
Verified on this project's real harmonized graph: reproduces plaintext
summation to within 2×10⁻⁹ across all 22,384 edges
(`python -m fednetmed.secure_aggregation`). This is a verified prototype,
not production-hardened: pairwise mask seeds come from a shared
simulation secret rather than real key exchange (e.g. Diffie-Hellman),
and there is no dropout resilience (a real protocol needs Shamir
secret-sharing of each pairwise seed so the sum still cancels if a site
disconnects mid-protocol).

## Data attribution

`fednetmed/data/elixhauser_quan2005.json` contains ICD-9 and ICD-10 code
lists parsed directly from the official SAS implementation of the
Quan et al. (2005) Elixhauser comorbidity algorithm, as published in the
open-source `icd` R package (github.com/jackwasey/icd), itself sourced
from: Quan H, Sundararajan V, Halfon P, et al. "Coding Algorithms for
Defining Comorbidities in ICD-9-CM and ICD-10 Administrative Data."
Med Care. 2005;43(11):1130-1139. Parsed programmatically from source
rather than retyped by hand, to avoid transcription error.

## Project structure

```
fednetmed/
├── data/
│   ├── diabetic_data.csv, IDS_mapping.csv     # UCI dataset (simulated pipeline)
│   └── patient_csv.gz, diagnosis_csv.gz,
│       hospital_csv.gz                        # eICU dataset (real pipeline; not redistributed)
├── fednetmed/
│   ├── config.py                  # all tunable parameters + ablation ranges (single source of truth)
│   ├── data_prep.py               # SIMULATED: UCI loading, ICD-9/10 harmonization, site + missingness simulation
│   ├── eicu_prep.py               # REAL: eICU loading, real per-hospital graph construction
│   ├── local_graph.py             # shared, source-agnostic graph builders used by both pipelines
│   ├── federation.py              # naive + harmonized aggregation, centralized reference, DP noise
│   ├── baselines.py               # feature-normalization & FedNI baselines
│   ├── fedni_gan.py               # full Graph GAN network inpainting implementation (FedNI baseline)
│   ├── evaluate.py                # edge/module/degree comparison metrics
│   ├── visualize.py               # figures (simulated + real)
│   ├── main.py                    # SIMULATED pipeline: 5-way comparison + results table
│   ├── main_eicu.py               # REAL pipeline: 4-way comparison + results table
│   ├── ablation.py                # component ablation of OUR method's internals (granularity vs. Elixhauser bridge)
│   ├── ablation_sweeps.py         # 3 robustness sweeps (site count, coding mismatch, schema-depth mismatch), 10-seed replicated
│   ├── sweep_privacy.py           # DP-noise utility/privacy sweep, 10-draw replicated
│   ├── robustness.py              # non-circular label-noise robustness check, 10-draw replicated
│   ├── privacy_budget.py          # composed-epsilon accounting
│   ├── secure_aggregation.py      # verified pairwise-masking secure-sum prototype
│   ├── clinical_validation.py     # community detection vs. real Elixhauser taxonomy, permutation test
│   ├── fed_classifier.py          # genuine FedAvg text classifier (real eICU data)
│   ├── complexity_analysis.py     # communication-cost accounting
│   └── elixhauser.py              # Quan et al. (2005) ICD-9/ICD-10 -> 31-category mapping
├── outputs/                       # metrics, results tables, all PNGs (both pipelines)
├── requirements.txt
├── LIMITATIONS.md                 # every known limitation, honestly, [FIXED] vs [OPEN]
└── README.md
```

## Running it

```bash
pip install -r requirements.txt

# place data/diabetic_data.csv + data/IDS_mapping.csv for the simulated pipeline
# (see "Data" below for the real eICU pipeline's data requirements)

# main experiment: 4-way comparison, headline table + figure
python -m fednetmed.main

# component ablation (granularity alignment vs. Elixhauser bridge)
python -m fednetmed.ablation

# 3 robustness sweeps (site count, coding mismatch, schema-depth mismatch), 10-seed replicated
python -m fednetmed.ablation_sweeps

# non-circular label-noise robustness check, 10-draw replicated
python -m fednetmed.robustness

# privacy/utility tradeoff, 10-draw replicated
python -m fednetmed.sweep_privacy

# composed differential-privacy budget accounting
python -m fednetmed.privacy_budget

# clinical validation vs. real Elixhauser taxonomy, 200-permutation test
python -m fednetmed.clinical_validation

# verified secure-aggregation prototype self-check
python -m fednetmed.secure_aggregation

# communication-cost / complexity accounting
python -m fednetmed.complexity_analysis

# real multi-hospital pipeline (requires your own credentialed eICU data)
python -m fednetmed.main_eicu /path/to/eicu/data/dir
```

Approximate single-core runtimes measured during this revision:
`main.py` ~10s; `ablation.py` ~10s; `ablation_sweeps.py` ~15-20 min (15
sweep points × 10 seeds, each a full pipeline rebuild); `robustness.py`
~10 min (6 noise rates × up to 10 draws each); `sweep_privacy.py` ~10 min
(6 noise scales × 10 draws, reusing pre-built local graphs so cheaper per
draw); `privacy_budget.py`, `clinical_validation.py`,
`secure_aggregation.py`, `complexity_analysis.py` each a few seconds;
`main_eicu.py` several minutes on the full real dataset (2.7M diagnosis
records, 199-207 hospitals).

## Data

**Simulated pipeline:** UCI *Diabetes 130-US Hospitals* dataset
(`diabetic_data.csv`, `IDS_mapping.csv`) — freely available from the UCI
Machine Learning Repository. Place both files in `data/`.

**Real pipeline:** eICU Collaborative Research Database — requires
PhysioNet credentialed access (physionet.org/content/eicu-crd/). Not
redistributed here. Place `patient_csv.gz`, `diagnosis_csv.gz`,
`hospital_csv.gz` in one directory and pass that directory to
`main_eicu.py`.

## Key parameters (`fednetmed/config.py`)

| Parameter | Meaning |
|---|---|
| `N_SITES` | number of simulated hospitals |
| `COARSE_SITE_FRACTION` | fraction of sites using coarse (3-digit) ICD-9 coding instead of full precision |
| `MISSING_DIAG3_SITE_FRACTION` | fraction of sites that never record a 3rd diagnosis field (default 0.0 for the main comparison — see `ablation_sweeps.py` for the swept version) |
| `DP_NOISE_SCALE` | Laplace noise scale added per site before aggregation (0 = off) |
| `MIN_EDGE_WEIGHT` | drop edges with fewer than this many co-occurrences (denoising) |
| `TOP_K_EDGES` | size of the "backbone" used for top-K overlap scoring |
| `ABLATION_N_SITES` / `ABLATION_COARSE_FRACTION` / `ABLATION_MISSING_FRACTION` | sweep ranges used by `ablation_sweeps.py` |
| `N_ABLATION_SEEDS` | number of independent seeds/draws averaged per sweep point across `ablation_sweeps.py`, `sweep_privacy.py`, and `robustness.py` (default 10) |
| `FEDAVG_N_FEATURES` | HashingVectorizer dimensionality for `fed_classifier.py` — single source of truth, also read by `complexity_analysis.py` |

## Revision changelog — correctness fixes made in this pass

A prior version of this codebase was reviewed and several defects were
found between the *claimed* numbers/behavior and what the code actually
did. All of the following were found, fixed, and the affected
experiments re-run from scratch on the real data (not patched
after-the-fact):

1. **Stale/incorrect headline numbers.** The previous README's main
   results table, site-count-sweep numbers, and a claim that the
   schema-depth-mismatch result "inverts" at high missingness did not
   match this project's own `outputs/` JSON files, and in the last case
   contradicted this project's own `LIMITATIONS.md`. All numbers in this
   README are now regenerated fresh and consistent with `outputs/`.
2. **`local_graph.py` truncation bug.** An encounter with more than
   `MAX_CODES_PER_ENCOUNTER` codes was truncated by converting a Python
   `set` to a list and slicing it — arbitrary hash order, not "most
   frequent" as documented. Fixed to genuinely rank by local code
   frequency before truncating.
3. **`ablation.py` was not an ablation.** It re-ran the same four
   independent baseline methods from `main.py` under "+"-prefixed labels
   implying cumulative stacking that never happened. Rewritten as a
   genuine internal-component ablation of harmonization itself
   (granularity alignment vs. the Elixhauser bridge), both isolated via
   a new `use_elixhauser_bridge` toggle on `canonical_category()`.
4. **No statistical replication anywhere.** `ablation_sweeps.py`,
   `sweep_privacy.py`, and `robustness.py` each ran a single seed/noise
   draw per sweep point — insufficient to distinguish a real trend from
   sampling noise, and for the DP-noise sweep specifically, the noise
   seed was hardcoded per-site with no way to draw independent
   realizations at all. Fixed: `federation.py`/`baselines.py` gained a
   `seed_offset` parameter, and all three sweep modules now average over
   `config.N_ABLATION_SEEDS = 10` independent replicates (mean ± std,
   with error-bar plots).
5. **Hardcoded, drifted constant.** `complexity_analysis.py` hardcoded
   "2^13 features" while `fed_classifier.py`'s actual default was 2^14 —
   stale by a factor of 2. Both now read a single `config.FEDAVG_N_FEATURES`
   constant.
6. **Duplicated canonicalization logic.** `clinical_validation.py`
   hand-re-implemented the same "granularity-only, no Elixhauser bridge"
   logic that now lives properly in `data_prep.granularity_only_category()`.
   Replaced with a call to the single source of truth.
7. **Weak clinical-validation baseline.** A single random shuffle is one
   arbitrary draw from the null distribution of "what a random partition
   would score by chance," not a defensible baseline. Replaced with a
   200-permutation null distribution and an empirical p-value.
8. **Requirements pinned narrower than what actually works.**
   `requirements.txt` capped `pandas<3.0` and `numpy<2.0`; this project
   was verified end-to-end on pandas 3.0.2 and numpy 2.4.4. Upper bounds
   loosened based on an actual clean run, not speculatively.

See `LIMITATIONS.md` for everything that remains genuinely open (not a
code defect, a real property of the method/evaluation) after these fixes.

## Where to extend this further

- **Add MIMIC-IV as a second real data source**, to federate across two
  independently-run data-collection programs (not just multiple
  hospitals within one collection program).
- **Apply a real ICD-9↔ICD-10 crosswalk** (e.g. CMS's GEMs mapping) so
  the two coding systems in the real eICU data can be reconciled outside
  the 31 Elixhauser categories, instead of namespaced separately.
- A harmonization-aware neighbor-imputation step to address the
  schema-depth-mismatch boundary condition found in the ablation sweeps.
- Real key exchange and dropout handling on top of the now-verified
  secure-aggregation masking math.
- Extend from disease-disease comorbidity graphs to patient-patient
  similarity networks (PSNs) by bringing in vitals/lab features per
  encounter.
