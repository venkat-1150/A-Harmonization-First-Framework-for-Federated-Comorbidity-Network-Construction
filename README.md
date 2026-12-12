# A Harmonization-First Framework for Federated Comorbidity Network Construction

Official code repository for **ICMLDE 2026** (*Procedia Computer Science*, Elsevier).

**Authors:** Pusarla Surabhi Veda Rao, Enaganti Venkat Reddy, Kiran P  
*Amrita School of Computing, Amrita Vishwa Vidyapeetham, Amritapuri, India*

---

## Overview

Hospitals recording electronic health records (EHRs) often use heterogeneous diagnosis code systems (ICD-9-CM vs. ICD-10-CM) and varying coding granularities (full decimal precision vs. 3-digit codes). Aggregating local comorbidity networks directly fragments identical conditions across distinct nodes.

This repository implements a **harmonization-first** federated framework in which each site deterministically aligns local diagnosis granularity and maps codes to the **31 Elixhauser comorbidity categories** (Quan et al., 2005) *before* computing and aggregating local co-occurrence statistics in a single communication round.

---

## Key Results

### Simulated 6-Site Federation (UCI Diabetes, 101,766 Encounters)

| Method | Edge Jaccard | Top-300 Backbone | Spearman $\rho_w$ | Module ARI | Module NMI | Degree $\rho_{\text{deg}}$ |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| Naive* | 0.884 | 0.974 | 0.971 | 0.822 | 0.835 | 0.994 |
| Feature-norm.* | 0.828 | 0.967 | 0.968 | 0.785 | 0.807 | 0.992 |
| FedNI-heuristic* | 0.574 | 0.974 | 0.913 | 0.606 | 0.639 | 0.976 |
| FedNI-GAN* | 0.110 | 0.105 | 0.270 | 0.009 | 0.061 | 0.012 |
| **Harmonized (ours)** | **0.998** | **1.000** | **0.999** | **1.000** | **1.000** | **1.000** |

### Real-World Multi-Hospital Federation (eICU-CRD, 192 Hospitals, 173,109 Stays)

| Method | Edge Jaccard | Top-300 Backbone | Module ARI | Shared Edges |
|---|:---:|:---:|:---:|:---:|
| Naive* | 0.814 | 0.846 | 0.587 | 11,938 |
| Feature-norm.* | 0.637 | 0.802 | 0.676 | 9,690 |
| FedNI-heuristic* | 0.782 | 0.408 | 0.305 | 14,276 |
| FedNI-GAN* | 0.188 | 0.033 | 0.019 | 6,345 |
| **Harmonized (ours)** | **1.000** | **1.000** | **1.000** | **14,667** |

*\*Evaluated after granularity alignment / canonical mapping for fair comparison.*

---

## Repository Structure

```text
fednetmed/
├── fednetmed/
│   ├── config.py                # Experiment parameters and sweep configurations
│   ├── data_prep.py             # UCI loading, canonical mapping, site simulation
│   ├── eicu_prep.py             # eICU-CRD loading and per-hospital graph construction
│   ├── elixhauser.py            # Quan et al. (2005) 31-category ICD-9/10 mapper
│   ├── local_graph.py           # Encounter-level co-occurrence graph builder
│   ├── federation.py            # Naive & harmonized aggregation, DP noise, mapping
│   ├── baselines.py             # Feature-normalization and FedNI-heuristic baselines
│   ├── fedni_gan.py             # FedNI-GAN network-inpainting baseline (PyTorch)
│   ├── evaluate.py              # Jaccard, backbone, Spearman, Louvain ARI/NMI metrics
│   ├── visualize.py             # Paper figure generation
│   ├── main.py                  # Simulated 6-site federation pipeline (Table 1, Fig. 1)
│   ├── main_eicu.py             # Real 192-hospital eICU pipeline (Table 3, Fig. 5)
│   ├── ablation.py              # Component ablation (Table 2, Fig. 2)
│   ├── ablation_sweeps.py       # Site count, granularity, & missingness sweeps (Fig. 4)
│   ├── robustness.py            # Non-invertible miscoding noise sweep (Fig. 3)
│   ├── sweep_privacy.py         # Differential privacy utility tradeoff (Fig. 6)
│   ├── privacy_budget.py        # Sequential & advanced DP composition accounting
│   ├── secure_aggregation.py    # Pairwise-additive masking verification (Bonawitz et al.)
│   ├── clinical_validation.py   # Preliminary clinical interpretability (Section 4.7)
│   ├── fed_classifier.py        # Reference FedAvg text classifier on eICU (Fig. 7)
│   └── complexity_analysis.py   # Communication and memory footprint analysis (Section 4.8)
├── outputs/                     # Saved metrics (JSON/CSV/MD) and paper figures (PNG)
├── DATA_NOTICE.txt              # Dataset access instructions
├── LIMITATIONS.md               # Detailed methodological scope and limitations
└── requirements.txt             # Python dependencies
```

---

## Setup & Datasets

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Download the datasets into `./data/`** *(raw patient CSVs are excluded from this repository per GitHub file limits and PhysioNet's Data Use Agreement; see [DATA_NOTICE.txt](DATA_NOTICE.txt))*:

   | Dataset | Official Source | Access Type | Required Files in `./data/` | Reference |
   |---|---|---|---|---|
   | **Diabetes 130-US Hospitals (1999–2008)** | [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008) | Public (Open Access) | `diabetic_data.csv`, `IDS_mapping.csv` | Strack et al. (2014) |
   | **eICU Collaborative Research Database (eICU-CRD)** | [PhysioNet eICU-CRD](https://physionet.org/content/eicu-crd/) | Credentialed (DUA required) | `patient.csv`, `diagnosis.csv`, `hospital.csv` | Pollard et al. (2018) |

---

## Reproducing Paper Experiments

```bash
# Simulated 6-site comparison (Table 1, Fig. 1)
python -m fednetmed.main

# Component ablation (Table 2, Fig. 2)
python -m fednetmed.ablation

# Robustness to miscoding (Fig. 3) and missingness / site sweeps (Fig. 4)
python -m fednetmed.robustness
python -m fednetmed.ablation_sweeps

# Real eICU-CRD 192-hospital federation (Table 3, Fig. 5)
python -m fednetmed.main_eicu ./data

# Privacy-utility tradeoff, DP budget, and secure aggregation (Fig. 6, Sec. 4.6)
python -m fednetmed.sweep_privacy
python -m fednetmed.privacy_budget
python -m fednetmed.secure_aggregation

# Preliminary clinical interpretability & complexity analysis (Sec. 4.7, 4.8, Fig. 7)
python -m fednetmed.clinical_validation
python -m fednetmed.complexity_analysis
```

---

## License

See [LICENSE](LICENSE).
