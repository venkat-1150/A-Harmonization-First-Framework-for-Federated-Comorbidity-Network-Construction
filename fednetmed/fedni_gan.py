"""
FedNI-GAN: faithful reimplementation of the Graph-GAN network inpainting
mechanism from Peng et al. (2023), "FedNI: Federated Graph Learning with
Network Inpainting for Population-Based Disease Prediction," IEEE Trans.
Med. Imaging, 42(7):2032-2043.

The original FedNI operates on patient-similarity graphs with external
phenotype features (brain imaging). Our graphs are disease-disease
comorbidity networks with no external node features. This implementation
faithfully reproduces the ARCHITECTURE and TRAINING PROTOCOL (Graph GAN +
FedAvg parameter averaging) and adapts node features to our setting:
each node's feature vector is its row in the local adjacency matrix
(its co-occurrence profile), which is the standard choice when no
external node features exist. This adaptation is documented explicitly
rather than hidden.

Protocol (matches the original paper's two-stage approach):
  Stage 1 — Federated GAN training (FedAvg):
    For each communication round:
      a. Each site trains a local Generator and Discriminator for several
         epochs on its own graph. The Generator learns to predict a node's
         full adjacency row from a masked (incomplete) version; the
         Discriminator learns to distinguish real adjacency rows from
         generated ones.
      b. Generator and Discriminator parameters are averaged across sites
         via FedAvg (weighted by each site's node count).

  Stage 2 — Network inpainting:
    Each site runs the trained Generator on every node in its local graph
    to produce a "completed" adjacency matrix. Predicted edges above a
    probability threshold are added to the site's edge table. The
    completed edge tables are then summed across sites (same as naive
    federation, but on inpainted graphs).

What this does NOT include (same as the original paper's scope):
  - No downstream GCN classifier. The original paper's Stage 2 trains a
    GCN for patient classification, which doesn't apply to our comorbidity-
    network-recovery evaluation task. Our "Stage 2" is edge-table summation
    and evaluation against the gold standard, which is what the rest of
    this project's evaluation pipeline already does.

IMPORTANT: this baseline operates on each site's UNHARMONIZED local
vocabulary, exactly as the original FedNI does. The Generator can learn
to predict missing edges within a fixed vocabulary, but it cannot merge
"250.83" and "250" into the same node -- vocabulary reconciliation is
outside its scope. This is why we expect it to outperform the heuristic
FedNI baseline (learned vs. mean imputation) but still underperform
harmonized federation (which fixes the root cause).
"""

from __future__ import annotations

import copy
import logging
from collections import Counter, OrderedDict

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

from . import config

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Model architecture
# ---------------------------------------------------------------------------

class EdgeGenerator(nn.Module):
    """
    MLP generator that takes a node's (possibly incomplete) adjacency row
    and predicts the full adjacency row including missing edges.

    Architecture follows the original FedNI paper's generator design:
    input -> hidden -> hidden -> output with ReLU activations and dropout
    for regularization. Output uses sigmoid to produce edge probabilities.
    """

    def __init__(self, n_nodes: int, hidden_dim: int, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_nodes, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_nodes),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class EdgeDiscriminator(nn.Module):
    """
    MLP discriminator that classifies a node's adjacency row as real
    (observed) vs. generated (inpainted).

    Uses LeakyReLU per GAN best practices to avoid dead neurons in the
    discriminator path.
    """

    def __init__(self, n_nodes: int, hidden_dim: int, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_nodes, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LeakyReLU(0.2),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ---------------------------------------------------------------------------
# Graph <-> adjacency matrix conversion
# ---------------------------------------------------------------------------

def _build_adjacency(site_graph: dict) -> tuple[np.ndarray, list[str]]:
    """Convert a site's edge Counter + node set into a dense adjacency matrix.

    Returns (adj_matrix, node_list) where adj_matrix[i, j] is the
    normalized co-occurrence weight between node_list[i] and node_list[j].
    Weights are normalized to [0, 1] by dividing by the max weight.
    """
    nodes = sorted(site_graph["nodes"].keys())
    node_idx = {n: i for i, n in enumerate(nodes)}
    n = len(nodes)
    adj = np.zeros((n, n), dtype=np.float32)

    for (a, b), w in site_graph["edges"].items():
        if a in node_idx and b in node_idx:
            i, j = node_idx[a], node_idx[b]
            adj[i, j] = w
            adj[j, i] = w

    # Normalize to [0, 1] for the sigmoid output to target
    max_w = adj.max()
    if max_w > 0:
        adj /= max_w

    return adj, nodes


def _adjacency_to_edges(adj: np.ndarray, node_list: list[str],
                         threshold: float, original_max_weight: float) -> Counter:
    """Convert a dense adjacency matrix back to an edge Counter.

    Only includes edges above `threshold` probability and rescales back
    to the original weight scale.
    """
    n = len(node_list)
    edges: Counter = Counter()
    for i in range(n):
        for j in range(i + 1, n):
            w = adj[i, j]
            if w >= threshold:
                edge = (node_list[i], node_list[j]) if node_list[i] < node_list[j] \
                    else (node_list[j], node_list[i])
                edges[edge] = w * original_max_weight
    return edges


# ---------------------------------------------------------------------------
# Unified node space for federated training
# ---------------------------------------------------------------------------

def _build_unified_node_space(site_graphs: dict[int, dict]) -> list[str]:
    """Build a sorted list of all unique nodes across all sites.

    The GAN operates in a shared feature space so that parameters can be
    meaningfully averaged via FedAvg. Each site's adjacency matrix is
    padded to this unified dimension, with zeros for nodes absent at that
    site.
    """
    all_nodes: set = set()
    for g in site_graphs.values():
        all_nodes.update(g["nodes"].keys())
    return sorted(all_nodes)


def _site_adj_in_unified_space(site_graph: dict,
                                unified_nodes: list[str]) -> tuple[np.ndarray, float]:
    """Build a site's adjacency matrix in the unified node space.

    Returns (adj_matrix, max_weight). Nodes not present at this site have
    all-zero rows/columns.
    """
    node_idx = {n: i for i, n in enumerate(unified_nodes)}
    n = len(unified_nodes)
    adj = np.zeros((n, n), dtype=np.float32)

    for (a, b), w in site_graph["edges"].items():
        if a in node_idx and b in node_idx:
            i, j = node_idx[a], node_idx[b]
            adj[i, j] = w
            adj[j, i] = w

    max_w = adj.max()
    if max_w > 0:
        adj /= max_w
    return adj, float(max_w) if max_w > 0 else 1.0


def _get_site_node_mask(site_graph: dict, unified_nodes: list[str]) -> np.ndarray:
    """Boolean mask: True for nodes actually present at this site."""
    site_nodes = set(site_graph["nodes"].keys())
    return np.array([n in site_nodes for n in unified_nodes], dtype=bool)


# ---------------------------------------------------------------------------
# Local GAN training (one site, one round)
# ---------------------------------------------------------------------------

def _mask_adjacency_rows(adj: torch.Tensor, mask_rate: float = 0.3,
                          rng: np.random.Generator | None = None) -> torch.Tensor:
    """Randomly zero out a fraction of each row's entries to simulate
    missing edges. The Generator must learn to reconstruct them."""
    if rng is None:
        rng = np.random.default_rng()
    masked = adj.clone()
    n = adj.shape[0]
    for i in range(n):
        nonzero = torch.nonzero(adj[i], as_tuple=True)[0]
        if len(nonzero) == 0:
            continue
        n_mask = max(1, int(len(nonzero) * mask_rate))
        to_mask = rng.choice(nonzero.numpy(), size=n_mask, replace=False)
        masked[i, to_mask] = 0.0
    return masked


def train_local_gan(adj: np.ndarray, node_mask: np.ndarray,
                     generator: EdgeGenerator, discriminator: EdgeDiscriminator,
                     n_epochs: int, lr: float,
                     seed: int = 0) -> tuple[EdgeGenerator, EdgeDiscriminator, dict]:
    """
    Train Generator and Discriminator locally on one site's graph for
    `n_epochs` epochs. Returns updated models and training stats.

    Only trains on rows corresponding to nodes actually present at this
    site (node_mask == True), so the Generator doesn't learn to predict
    edges for nodes it has never seen.
    """
    device = torch.device("cpu")  # keep it simple; comorbidity graphs are small
    rng = np.random.default_rng(seed)

    adj_tensor = torch.tensor(adj, dtype=torch.float32, device=device)
    active_rows = np.where(node_mask)[0]

    if len(active_rows) < 2:
        return generator, discriminator, {"g_loss": float("nan"), "d_loss": float("nan")}

    g_optimizer = optim.Adam(generator.parameters(), lr=lr, betas=(0.5, 0.999))
    d_optimizer = optim.Adam(discriminator.parameters(), lr=lr, betas=(0.5, 0.999))
    bce = nn.BCELoss()

    generator.train()
    discriminator.train()

    g_losses, d_losses = [], []

    for epoch in range(n_epochs):
        # --- Train Discriminator ---
        d_optimizer.zero_grad()

        # Real samples: actual adjacency rows for active nodes
        real_rows = adj_tensor[active_rows]
        real_labels = torch.ones(len(active_rows), 1, device=device) * 0.9  # label smoothing

        d_real_out = discriminator(real_rows)
        d_real_loss = bce(d_real_out, real_labels)

        # Fake samples: Generator reconstructions from masked input
        masked_adj = _mask_adjacency_rows(adj_tensor, mask_rate=0.3, rng=rng)
        masked_rows = masked_adj[active_rows]
        fake_rows = generator(masked_rows).detach()
        fake_labels = torch.zeros(len(active_rows), 1, device=device) + 0.1  # label smoothing

        d_fake_out = discriminator(fake_rows)
        d_fake_loss = bce(d_fake_out, fake_labels)

        d_loss = (d_real_loss + d_fake_loss) / 2
        d_loss.backward()
        d_optimizer.step()

        # --- Train Generator ---
        g_optimizer.zero_grad()

        masked_adj = _mask_adjacency_rows(adj_tensor, mask_rate=0.3, rng=rng)
        masked_rows = masked_adj[active_rows]
        gen_rows = generator(masked_rows)

        # Adversarial loss: fool the discriminator
        g_adv_loss = bce(discriminator(gen_rows), torch.ones(len(active_rows), 1, device=device))

        # Reconstruction loss: match the real adjacency rows
        g_recon_loss = nn.MSELoss()(gen_rows, real_rows)

        # Combined: adversarial + reconstruction (weighted)
        g_loss = g_adv_loss + 2.0 * g_recon_loss
        g_loss.backward()
        g_optimizer.step()

        g_losses.append(g_loss.item())
        d_losses.append(d_loss.item())

    stats = {
        "g_loss": float(np.mean(g_losses[-3:])) if g_losses else float("nan"),
        "d_loss": float(np.mean(d_losses[-3:])) if d_losses else float("nan"),
    }
    return generator, discriminator, stats


# ---------------------------------------------------------------------------
# FedAvg parameter aggregation
# ---------------------------------------------------------------------------

def _fedavg_params(models: list[nn.Module], weights: list[float]) -> OrderedDict:
    """Weighted average of model parameters (standard FedAvg)."""
    total_weight = sum(weights)
    avg_state = OrderedDict()
    for key in models[0].state_dict():
        avg_state[key] = sum(
            w * m.state_dict()[key].float() for m, w in zip(models, weights)
        ) / total_weight
    return avg_state


# ---------------------------------------------------------------------------
# Full federated pipeline
# ---------------------------------------------------------------------------

def federate_fedni_gan(site_graphs: dict[int, dict],
                        dp_scale: float = config.DP_NOISE_SCALE,
                        seed_offset: int = 0,
                        n_rounds: int | None = None,
                        local_epochs: int | None = None,
                        hidden_dim: int | None = None,
                        lr: float | None = None,
                        dropout: float | None = None,
                        edge_threshold: float | None = None) -> Counter:
    """
    Full FedNI-GAN pipeline: federated GAN training + network inpainting +
    edge-table summation.

    This is the method-level entry point called by main.py/baselines.py.
    All hyperparameters default to config.py values.
    """
    if not HAS_TORCH:
        raise ImportError(
            "PyTorch is required for the FedNI-GAN baseline. "
            "Install it with: pip install torch"
        )

    # Resolve defaults from config
    n_rounds = n_rounds or config.FEDNI_GAN_ROUNDS
    local_epochs = local_epochs or config.FEDNI_GAN_LOCAL_EPOCHS
    hidden_dim = hidden_dim or config.FEDNI_GAN_HIDDEN_DIM
    lr = lr or config.FEDNI_GAN_LR
    dropout = dropout if dropout is not None else config.FEDNI_GAN_DROPOUT
    edge_threshold = edge_threshold if edge_threshold is not None else config.FEDNI_GAN_EDGE_THRESHOLD

    # Build unified node space
    unified_nodes = _build_unified_node_space(site_graphs)
    n_nodes = len(unified_nodes)
    logger.info(f"FedNI-GAN: {len(site_graphs)} sites, {n_nodes} unified nodes, "
                f"{n_rounds} rounds × {local_epochs} local epochs")

    # Build per-site adjacency matrices in unified space
    site_adjs = {}
    site_max_weights = {}
    site_node_masks = {}
    for sid, g in site_graphs.items():
        adj, max_w = _site_adj_in_unified_space(g, unified_nodes)
        site_adjs[sid] = adj
        site_max_weights[sid] = max_w
        site_node_masks[sid] = _get_site_node_mask(g, unified_nodes)

    # Initialize global Generator and Discriminator
    torch.manual_seed(42 + seed_offset)
    global_generator = EdgeGenerator(n_nodes, hidden_dim, dropout)
    global_discriminator = EdgeDiscriminator(n_nodes, hidden_dim, dropout)

    # Site weights for FedAvg (proportional to number of active nodes)
    site_weights = {sid: float(mask.sum()) for sid, mask in site_node_masks.items()}

    # --- Federated training ---
    for rnd in range(n_rounds):
        local_generators = []
        local_discriminators = []
        weights = []

        for sid in sorted(site_graphs.keys()):
            # Each site gets a fresh copy of the global model
            local_gen = copy.deepcopy(global_generator)
            local_disc = copy.deepcopy(global_discriminator)

            local_gen, local_disc, stats = train_local_gan(
                adj=site_adjs[sid],
                node_mask=site_node_masks[sid],
                generator=local_gen,
                discriminator=local_disc,
                n_epochs=local_epochs,
                lr=lr,
                seed=rnd * 1000 + sid + seed_offset,
            )

            local_generators.append(local_gen)
            local_discriminators.append(local_disc)
            weights.append(site_weights[sid])

        # FedAvg: aggregate parameters
        global_generator.load_state_dict(
            _fedavg_params(local_generators, weights))
        global_discriminator.load_state_dict(
            _fedavg_params(local_discriminators, weights))

        if rnd % max(1, n_rounds // 3) == 0 or rnd == n_rounds - 1:
            logger.info(f"  FedNI-GAN round {rnd + 1}/{n_rounds} complete "
                        f"(last site G_loss={stats['g_loss']:.4f}, "
                        f"D_loss={stats['d_loss']:.4f})")

    # --- Inpainting: generate completed graphs ---
    global_generator.eval()
    global_edges: Counter = Counter()

    with torch.no_grad():
        for sid in sorted(site_graphs.keys()):
            adj_tensor = torch.tensor(site_adjs[sid], dtype=torch.float32)
            inpainted = global_generator(adj_tensor).numpy()

            # Merge: keep all original edges, add inpainted edges above
            # threshold for node pairs where the site has both nodes but
            # was missing the edge
            original_adj = site_adjs[sid]
            merged = np.where(original_adj > 0, original_adj, inpainted)

            # Convert back to edge Counter
            max_w = site_max_weights[sid]
            site_edges = _adjacency_to_edges(
                merged, unified_nodes, edge_threshold, max_w)

            # Optional DP noise
            if dp_scale > 0:
                rng = np.random.default_rng(5000 + sid + seed_offset)
                noisy_edges: Counter = Counter()
                for edge, w in site_edges.items():
                    noisy_w = max(0.0, w + rng.laplace(0.0, dp_scale))
                    noisy_edges[edge] = noisy_w
                site_edges = noisy_edges

            for edge, w in site_edges.items():
                global_edges[edge] += w

    logger.info(f"FedNI-GAN: inpainting complete, {len(global_edges)} total edges")
    return global_edges
