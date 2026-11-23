| Method | Edge Jaccard | Top-K Backbone Overlap | Edge-Weight Correlation (rho) | Disease-Module ARI | Disease-Module NMI | Degree Correlation (rho) |
|---|---|---|---|---|---|---|
| Naive federation (raw codes) | 0.597 | 0.504 | 0.922 | 0.631 | 0.698 | 0.990 |
| Naive* (mapped after aggregation) | 0.884 | 0.974 | 0.971 | 0.822 | 0.835 | 0.994 |
| Feature-norm. baseline (raw) | 0.596 | 0.508 | 0.927 | 0.532 | 0.626 | 0.989 |
| Feature-norm.* (mapped) | 0.828 | 0.967 | 0.968 | 0.785 | 0.807 | 0.992 |
| FedNI-heuristic (raw) | 0.423 | 0.504 | 0.803 | 0.239 | 0.372 | 0.968 |
| FedNI-heur.* (mapped) | 0.574 | 0.974 | 0.913 | 0.606 | 0.639 | 0.976 |
| FedNI-GAN baseline (raw) | 0.068 | 0.000 | -0.041 | 0.000 | 0.052 | -0.139 |
| FedNI-GAN* (mapped) | 0.110 | 0.105 | 0.270 | 0.009 | 0.061 | 0.012 |
| Harmonized federation (ours) | 0.998 | 1.000 | 0.999 | 1.000 | 1.000 | 1.000 |