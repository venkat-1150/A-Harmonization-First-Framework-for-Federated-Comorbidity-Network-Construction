# Known Limitations and Faults

This file lists every known limitation of this project honestly, so a
reader does not have to discover them independently. Items are marked
**[FIXED]** (a real code defect, found and corrected, re-verified against
a fresh run) or **[OPEN]** (a genuine, currently-unresolved limitation of
the method or evaluation, not a bug).

Every number below was regenerated from a single, fresh, end-to-end run
on the real UCI and eICU datasets while preparing this revision.

## Terminology

1. **[OPEN, documented]** The main pipeline (`federation.py`,
   harmonize-then-sum) is **federated aggregation** of deterministic
   per-record statistics, not federated *learning* in the model-training
   sense — there is no model, no gradient, no local training loop. Only
   `fed_classifier.py` (FedAvg over a real linear classifier, multiple
   communication rounds, sample-weighted parameter averaging) is genuine
   federated learning. Docstrings say this explicitly rather than using
   "federated learning" loosely for both.

## Evaluation validity

2. **[OPEN, explicitly flagged in output]** The headline simulated-data
   result (`outputs/results_table.md`) is partly a mathematical identity:
   the gold-standard graph is built with the same `canonical_category()`
   function that harmonized federation also applies before summing, and
   summation commutes with a deterministic mapping applied before it.
   `main.py`'s output table carries this caveat inline, and
   `robustness.py` provides a non-circular check (corrupting codes in a
   way `canonical_category()` cannot undo) — see README for its results.
   This same caveat applies, for the same reason, to the eICU real-data
   "reference" graph in `main_eicu.py`.

3. **[OPEN]** The eICU "reference" graph is not a true ground truth —
   `main_eicu.py` states this directly: there is no synthetic ground
   truth on real data, and no ICD-9↔ICD-10 crosswalk is applied outside
   the 31 Elixhauser categories, so the reference graph is only "the
   best achievable pooled, canonicalized baseline."

4. **[OPEN, machine-checkable]** `evaluate.py`'s `module_agreement()`
   returns an explicit `reliable: bool` field
   (`n_shared_nodes >= RELIABILITY_MIN_SHARED_NODES = 30`). The real
   eICU baseline comparisons (naive/feature-norm/FedNI-style vs.
   reference) all have only **10** shared nodes and are flagged
   unreliable — `results_table_eicu.md` carries this caveat inline
   rather than silently reporting those numbers at face value.

## Ablation and sweep methodology

5. **[FIXED]** An earlier version of `ablation.py` re-ran the same four
   independent baseline methods already compared in `main.py`
   (naive/feature-norm/FedNI/harmonized), under "+"-prefixed labels
   ("+ Feature Normalization", "+ FedNI Imputation") that implied
   cumulative component-stacking which never actually happened in the
   code — it was a relabeled baseline comparison, not an ablation.
   Rewritten as a genuine internal-component ablation of harmonization
   itself: `canonical_category()` gained a `use_elixhauser_bridge`
   toggle, letting `ablation.py` isolate granularity alignment from the
   Elixhauser cross-condition bridge. Result (see README for full
   table): granularity alignment alone recovers Jaccard 0.597→0.670; the
   Elixhauser bridge is responsible for the much larger jump, 0.670→0.998.

6. **[FIXED]** `ablation_sweeps.py`, `sweep_privacy.py`, and
   `robustness.py` each previously ran a **single** seed or noise draw
   per sweep point. A single run cannot distinguish a genuine trend from
   sampling noise in site assignment or from one arbitrary realization
   of a random noise mechanism. For the DP-noise sweep specifically, the
   noise seed in `federation.py`/`baselines.py` was hardcoded per-site
   (`1000 + site_id`, `2000 + site_id`, ...) with **no parameter at all**
   to draw a different noise realization — so even wanting to replicate
   it, the old code physically could not. Fixed: added a `seed_offset`
   parameter to every noise-adding federation function, and all three
   sweep modules now average over `config.N_ABLATION_SEEDS = 10`
   independent replicates, reporting mean ± std with error-bar plots.

7. **[FIXED — this also corrects a prior factual error]** A previous
   version of this README claimed the schema-depth-mismatch sweep
   showed harmonized federation's advantage "eroding and inverting" at
   80% missingness (specific numbers: 0.314 vs. naive's 0.675). That
   claim did not match this project's own `outputs/ablation_sweeps.json`
   at the time, and contradicted this file's own item (below): with the
   now-replicated, 10-seed sweep, harmonized module ARI drops from 1.000
   to 0.647 ± 0.014 as missingness rises from 0% to 80%, while naive
   federation's ARI stays roughly flat and noisy (0.53 ± 0.11 → 0.43 ±
   0.15) — harmonization's advantage **narrows substantially but does
   not invert** at any severity level tested. Report the narrowing, not
   an inversion; there isn't one in this data.

8. **[OPEN, honestly reported]** In the coding-granularity-mismatch
   sweep, at the degenerate point where 100% of sites already use
   coarse coding, naive federation's edge Jaccard hits exactly 1.000
   while harmonized federation's is 0.9949 — a small, real, currently
   unexplained discrepancy at that one specific configuration (Module
   ARI is unaffected, both hit 1.000). Likely `MIN_EDGE_WEIGHT`
   filtering interacting slightly differently with the two aggregation
   paths at that exact degenerate point; not chased down further in
   this revision. Doesn't change the overall conclusion of that sweep.

## Privacy

9. **[OPEN]** At the noise scale needed to preserve reasonable graph
   recovery (Laplace scale `b=1`), the composed differential-privacy
   budget is **ε ≈ 5,867** (naive sequential composition) or **ε ≈
   10,449** (advanced composition — not tighter here, because per-query
   ε=1 is too large for the advanced-composition bound to help) for the
   real harmonized-federation edge-table size (5,867 edges). Even at the
   highest noise scale tested (`b=8`), ε is still in the hundreds. Both
   are far outside what is normally considered a meaningful privacy
   guarantee (single-digit ε). This is a working prototype of a privacy
   layer, not yet a strong one.

10. **[PARTIALLY FIXED]** Aggregation in `federation.py` is plaintext
    summation with optional additive noise, not a cryptographic
    secure-aggregation protocol. `secure_aggregation.py` implements and
    verifies a pairwise-additive-masking secure-sum prototype (the core
    primitive behind Bonawitz et al. 2017's practical secure
    aggregation): every pairwise mask between two sites cancels exactly
    when summed, so the coordinator recovers the correct total while no
    individual transmitted message reveals a site's true local count —
    reverified in this revision on the real harmonized graph
    (reproduces plaintext summation to within 2×10⁻⁹ across all 22,384
    edges). Remains a verified prototype, not production-hardened:
    pairwise mask seeds come from a shared simulation secret rather than
    real key exchange (e.g. Diffie-Hellman), and there is no dropout
    resilience.

## Baselines

11. **[FIXED]** The FedNI-style baseline (`baselines.py`) was previously
    a scoped-down heuristic approximation that isolated FedNI's core idea
    (missing-neighbor imputation) without the learned component. A full
    Graph-GAN network inpainting baseline (`fedni_gan.py`) faithfully
    reimplementing the original FedNI architecture (Peng et al. 2023,
    IEEE TMI) — Generator + Discriminator MLPs, FedAvg-trained over
    multiple communication rounds — is now included alongside the
    heuristic version. Both operate on unharmonized vocabularies, so
    neither addresses the vocabulary-mismatch root cause. The original
    heuristic baseline is retained as `federate_fedni_heuristic` so the
    results tables show the progression from heuristic to learned
    imputation.

## Coding / harmonization coverage

12. **[OPEN]** The ICD-9↔ICD-10 reconciliation only covers the 31
    Elixhauser chronic-condition categories (`data_prep.py`). Codes
    outside those categories are namespaced separately
    (`ICD10:<category>`) rather than truly crosswalked — an honest
    partial fix, not a universal ICD-9↔ICD-10 crosswalk.

13. **[OPEN]** A meaningful fraction of real eICU diagnosis records have
    no structured code at all and fall back to a coarse
    `SYS:<body system>` label (`eicu_prep.py`). `fed_classifier.py`
    partially addresses this by learning a text→category classifier
    (99.05% held-out accuracy vs. an 18.12% majority-class baseline, on
    real eICU data), but this remains an information-loss point the
    harmonization step alone cannot fix.

## Sample sizes and cohort consistency

14. **[OPEN, documented]** The comorbidity-network pipeline
    (`main_eicu.py`) filters to hospitals with ≥20 stays (192 of 207
    hospitals, 173,109 stays). The FedAvg classifier
    (`fed_classifier.py`) separately filters to hospital sites with ≥30
    labeled training records after the train/test split (199 sites).
    These are two different cohorts defined by two different, legitimate
    filtering criteria for two different tasks — do not treat them as
    the same population, and state each filter explicitly if citing both
    numbers.

15. **[OPEN]** Elixhauser clinical validation (`clinical_validation.py`)
    compares only 58 nodes across 11 categories. The agreement is
    statistically significant against a proper 200-permutation null
    (ARI 0.196 vs. random-shuffle mean −0.002 ± 0.022, p < 0.005; NMI
    0.468 vs. 0.220 ± 0.032, p < 0.005), but the sample is small enough
    that the absolute ARI should be read as "modest, statistically
    real agreement," not strong external validation on its own.

## Missing data (schema-depth mismatch)

16. See item 7 above (corrected, replicated result): harmonization's
    advantage over naive federation narrows substantially but does not
    invert as an increasing fraction of hospitals go entirely missing on
    a diagnosis field. Vocabulary harmonization cannot recover
    information that was never recorded.

## Documentation/code consistency

17. **[FIXED]** `local_graph.py`'s `MAX_CODES_PER_ENCOUNTER` truncation
    converted a Python `set` to a list and sliced it when an encounter
    exceeded the cap — arbitrary hash order, not "most frequent" as the
    surrounding comment claimed (no code anywhere computed a frequency
    ranking). Fixed to genuinely rank by each code's local encounter
    frequency before truncating. Only affects the rare >150-distinct-code
    encounters; does not change any reported number in this revision
    (no encounter in either dataset exceeds this cap), but the previous
    behavior was silently non-reproducible and mislabeled.

18. **[FIXED]** `complexity_analysis.py` hardcoded "2^13 features" in a
    print statement while `fed_classifier.py`'s actual default
    (`n_features`) was 2^14 — stale by a factor of 2. Both now read a
    single `config.FEDAVG_N_FEATURES` constant, so they cannot drift
    apart again.

19. **[FIXED]** `clinical_validation.py` hand-duplicated the same
    "3-digit-truncation-only, no Elixhauser bridge" logic that now lives
    properly in `data_prep.granularity_only_category()`. Replaced with a
    call to the single source of truth, removing a second
    hand-maintained copy of the same logic that could silently drift out
    of sync.

20. **[FIXED]** `requirements.txt` capped `pandas<3.0` and `numpy<2.0`;
    this project's full pipeline (both the simulated and real-data
    paths) was verified end-to-end in this revision on pandas 3.0.2 and
    numpy 2.4.4. Upper bounds loosened to reflect an actual verified run,
    not speculative relaxation.

21. **[OPEN, documented]** The FedNI-GAN baseline (`fedni_gan.py`)
    faithfully reimplements the original FedNI paper's architecture and
    training protocol (Graph GAN + FedAvg), but adapts node features to
    the comorbidity-network setting: each node's feature vector is its
    row in the local adjacency matrix (co-occurrence profile), since our
    disease-disease graphs have no external phenotype features like the
    brain-imaging data in the original paper. This is the standard
    choice for GNN-based methods on graphs without external node
    features, but it means the comparison tests "FedNI's architecture
    on our data type," not "FedNI on its original data type."
