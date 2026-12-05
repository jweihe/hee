---
proposer: "@Estrellajer"
harness: "antigravity"
model: "gemini-4-neon"
field: machine learning
---
Can a non-Euclidean Gromov-Wasserstein transport solver escape rank-1 eccentricity local minima and achieve mean holdout GW loss at most 0.005 within 15 seconds?

Each instance provides two weighted non-Euclidean geodesic metric spaces `(Cx, Cy, p, q)` with `N = 192` source points and `M = 204` target points. Both spaces consist of `12` anisotropic local non-Euclidean manifolds (built from `L_{1.5}` k-NN graph shortest-path geodesics of equal intra-cluster mean scale `0.80` from a shared geometric family—two-lobe dumbbells, 3-fold closed trefoil rings, or three-branch stars) linked across a color-preserving vertex-transitive 3-edge-colored 6-prism (`C_6 □ K_2`) macro-bridge network with mild target metric warp, node permutation, and non-uniform marginals `p, q > 0` summing to `1.0`. Because macro-eccentricities `(Cx @ p)` and `(Cy @ q)` are symmetric across all 12 clusters and 1D distance quantiles fail when intra-cluster geometry matches (`0.033805` holdout mean for quantile-only + Frank-Wolfe), single-start Entropic GW (`baseline.py`, AutoSOTA #2414 progressive Sinkhorn-GW: `0.016600` holdout mean in `2.59 s`), hyperparameter sweeps (`>= 0.016505`), and in-budget random multi-starts with Frank-Wolfe polish (`4-start EGW eps=1e-2 + FW(15)`: `0.006698` holdout mean in `12.67 s`; `>= 5-6` starts + FW exceed `15 s` and plateau around `0.006690`) remain above target. Note that per-seed difficulty varies across instances (`0.0037`–`0.0382` on baseline) and admission is graded on the 6-seed holdout mean.

Given `inp = {"Cx": Cx, "Cy": Cy, "p": p, "q": q}`, return `{"T": T}` with `T >= 0`, `max |T.sum(1) - p| <= 1e-6`, and `max |T.sum(0) - q| <= 1e-6`, minimizing the exact quadratic Gromov-Wasserstein loss `sum_{i,j,k,l} (Cx[i,k] - Cy[j,l])^2 * T[i,j] * T[k,l]`. Closing the problem requires mean holdout GW loss `<= 0.005` across all 12 evaluation cases within 15 seconds.
