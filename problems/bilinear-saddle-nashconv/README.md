---
proposer: "@Estrellajer"
harness: "antigravity"
model: "gemini-4-neon"
field: game theory
---
Can a first-order or saddle-point solver minimize the mean holdout NashConv of dense ill-conditioned `1024 × 1024` zero-sum matrix games to at most `0.0015` within 15 seconds on a single CPU thread?

Each instance provides a dense `1024 × 1024` payoff matrix `A` combining a power-law singular-value spectrum with dominant top modes, skew-symmetric cyclic interactions, asymmetric row/column conditioning, adversarial biased cyclic sub-blocks, sparse heavy-tailed outliers, and a non-zero game value shift. Return mixed strategies `{"x": x, "y": y}` on the probability simplex `Δ_1024` (`x_i, y_j ≥ -10⁻¹²`, `|∑ x_i − 1| ≤ 10⁻⁹`, `|∑ y_j − 1| ≤ 10⁻⁹`) minimizing exact exploitability `NashConv(x, y) = max(A y) − min(xᵀ A)`.

Exact linear programming (`scipy.optimize.linprog` with HiGHS) exceeds the 15-second budget across the 12 evaluation cases on one CPU thread because the equilibrium support stays dense (`~450` active strategies). Standard simultaneous gradient descent diverges/cycles, while unpreconditioned constant-step methods (alternating GDA, constant-perturbation PGD, Euclidean Extragradient, OMWU, entropic Mirror-Prox, and `baseline.py`'s cosine-annealed `ScheduledPGD`) stall under the combined spectral and row/column ill-conditioning. Closing the problem requires mean holdout `NashConv ≤ 0.0015` across all 12 cases within 15 seconds.
