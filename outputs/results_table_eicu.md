| Method | Edge Jaccard | Top-K Backbone Overlap | Edge-Weight Correlation (rho) | Disease-Module ARI | Disease-Module NMI | Degree Correlation (rho) | n_shared_edges | n_shared_nodes |
|---|---|---|---|---|---|---|---|---|
| Naive federation (raw codes) | 0.000 | 0.000 | 1.000 | 0.325 | 0.652 | 1.000 | 10 | 10 |
| Naive* (mapped after aggregation) | 0.814 | 0.846 | 0.966 | 0.587 | 0.653 | 0.995 | 11938 | 341 |
| Feature-norm. baseline (raw) | 0.000 | 0.000 | 0.964 | 0.029 | 0.427 | 0.939 | 10 | 10 |
| Feature-norm.* (mapped) | 0.637 | 0.802 | 0.890 | 0.676 | 0.609 | 0.959 | 9690 | 333 |
| FedNI-heuristic (raw) | 0.000 | 0.000 | 0.576 | 0.378 | 0.572 | 0.939 | 10 | 10 |
| FedNI-heur.* (mapped) | 0.782 | 0.408 | 0.835 | 0.305 | 0.300 | 0.979 | 14276 | 355 |
| FedNI-GAN baseline (raw) | 0.000 | 0.000 | 0.036 | -0.082 | 0.077 | 0.236 | 7 | 10 |
| FedNI-GAN* (mapped) | 0.188 | 0.033 | 0.050 | 0.019 | 0.035 | 0.382 | 6345 | 358 |
| Harmonized federation (ours) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 14667 | 358 |