"""
Central configuration for the Federated Network Medicine simulation.
Edit these constants to change the experiment without touching pipeline code.
"""

from pathlib import Path
import logging
import argparse

# ----------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "diabetic_data.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

# ----------------------------------------------------------------------
# Federation simulation
# ----------------------------------------------------------------------
N_SITES = 6                # number of simulated "hospitals"
RANDOM_SEED = 42

# Fraction of sites that report diagnoses at COARSE granularity
# (3-digit ICD-9 category only, e.g. "250") vs FULL granularity
# (decimal-level ICD-9 code, e.g. "250.83"). This is what creates the
# topology mismatch described in the paper: two hospitals encoding
# "the same" diabetes diagnosis at different levels of resolution.
COARSE_SITE_FRACTION = 0.5

# Fraction of sites that simply don't record a third diagnosis field at
# all (diag_3 always missing at that site). This is a second,
# independent source of topology mismatch: schema-depth mismatch rather
# than coding-granularity mismatch. Real EHR systems commonly differ in
# how many diagnosis slots they capture per encounter.
#
# Default is 0.0 for the MAIN comparison (main.py) so the headline
# result isolates the coding-granularity-mismatch mechanism cleanly.
# This dimension is instead swept explicitly in ablation.py, because
# schema-depth mismatch is a genuine information-loss problem (not just
# a reconciliation problem) and produces a more nuanced result that
# belongs in the robustness section, not the headline figure.
MISSING_DIAG3_SITE_FRACTION = 0.0

# Diagnosis columns used to build the comorbidity (co-occurrence) network
DIAG_COLS = ["diag_1", "diag_2", "diag_3"]

# Minimum edge weight (global co-occurrence count) to keep in the final
# graphs -- filters out noise from very rare code pairs.
MIN_EDGE_WEIGHT = 5

# Differential-privacy noise scale (Laplace) added to each site's local
# edge counts before aggregation, simulating a privacy-preserving
# statistic-sharing protocol. Set to 0.0 to disable.
DP_NOISE_SCALE = 0.0
PRIVACY_DELTA = 1e-5

# How many of the strongest edges to compare when computing "backbone"
# overlap between the federated and centralized graphs.
TOP_K_EDGES = 300

# ----------------------------------------------------------------------
# Ablation sweep ranges (used by ablation.py)
# ----------------------------------------------------------------------
ABLATION_N_SITES = [2, 4, 6, 10, 20]
ABLATION_COARSE_FRACTION = [0.0, 0.25, 0.5, 0.75, 1.0]
ABLATION_MISSING_FRACTION = [0.0, 0.2, 0.4, 0.6, 0.8]
NOISE_SCALES = [0.0, 0.5, 1.0, 2.0, 4.0, 8.0]

# Number of independent random seeds averaged at each sweep point in
# ablation_sweeps.py. A single seed per point cannot distinguish a real
# trend from sampling noise in the site-assignment RNG; journal-level
# reporting requires mean +/- std across repeated draws.
N_ABLATION_SEEDS = 10

# ----------------------------------------------------------------------
# FedAvg text classifier (fed_classifier.py / complexity_analysis.py)
# ----------------------------------------------------------------------
# Single source of truth for the HashingVectorizer dimensionality, so the
# reported communication-cost/complexity numbers can never silently drift
# out of sync with the value actually used to train the classifier.
FEDAVG_N_FEATURES = 2 ** 14

# ----------------------------------------------------------------------
# FedNI-GAN baseline (fedni_gan.py)
# ----------------------------------------------------------------------
# Hyperparameters for the Graph-GAN network inpainting baseline, a
# faithful reimplementation of the core mechanism from Peng et al. (2023),
# "FedNI: Federated Graph Learning with Network Inpainting for Population-
# Based Disease Prediction," IEEE Trans. Med. Imaging. See fedni_gan.py
# docstring for what is and is not included from the original paper.
FEDNI_GAN_ROUNDS = 10           # FedAvg communication rounds
FEDNI_GAN_LOCAL_EPOCHS = 5      # local GAN training epochs per round
FEDNI_GAN_HIDDEN_DIM = 128      # hidden layer dimension for Generator/Discriminator
FEDNI_GAN_LR = 0.001            # learning rate (Adam)
FEDNI_GAN_DROPOUT = 0.3         # dropout rate
FEDNI_GAN_EDGE_THRESHOLD = 0.3  # probability threshold for inpainted edges


def validate() -> None:
    """Validate configuration parameter ranges."""
    if N_SITES < 1:
        raise ValueError(f"N_SITES must be >= 1, got {N_SITES}")
    if not 0.0 <= COARSE_SITE_FRACTION <= 1.0:
        raise ValueError(f"COARSE_SITE_FRACTION must be in [0, 1], got {COARSE_SITE_FRACTION}")
    if not 0.0 <= MISSING_DIAG3_SITE_FRACTION <= 1.0:
        raise ValueError(f"MISSING_DIAG3_SITE_FRACTION must be in [0, 1], got {MISSING_DIAG3_SITE_FRACTION}")
    if DP_NOISE_SCALE < 0.0:
        raise ValueError(f"DP_NOISE_SCALE must be >= 0, got {DP_NOISE_SCALE}")
    if MIN_EDGE_WEIGHT < 0:
        raise ValueError(f"MIN_EDGE_WEIGHT must be >= 0, got {MIN_EDGE_WEIGHT}")
    if TOP_K_EDGES < 1:
        raise ValueError(f"TOP_K_EDGES must be >= 1, got {TOP_K_EDGES}")


def setup_logging(level: int = logging.INFO) -> None:
    """Configure the logging module for the project."""
    logging.basicConfig(
        level=level,
        format="[%(asctime)s] %(name)s — %(message)s",
        datefmt="%H:%M:%S",
    )


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the main simulated pipeline."""
    parser = argparse.ArgumentParser(
        description="Run the Federated Network Medicine simulation pipeline."
    )
    parser.add_argument("--n-sites", type=int, default=N_SITES,
                        help="Number of simulated hospital sites")
    parser.add_argument("--coarse-fraction", type=float, default=COARSE_SITE_FRACTION,
                        help="Fraction of sites with coarse coding")
    parser.add_argument("--missing-fraction", type=float, default=MISSING_DIAG3_SITE_FRACTION,
                        help="Fraction of sites missing diag_3")
    parser.add_argument("--dp-scale", type=float, default=DP_NOISE_SCALE,
                        help="Laplace DP noise scale (0 = disabled)")
    parser.add_argument("--min-edge-weight", type=int, default=MIN_EDGE_WEIGHT,
                        help="Minimum edge weight to keep")
    parser.add_argument("--top-k", type=int, default=TOP_K_EDGES,
                        help="Number of top edges for backbone comparison")
    return parser.parse_args()
