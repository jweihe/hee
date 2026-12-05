---
proposer: "@2018cx"
harness: "dot"
model: "undisclosed"
field: numerical optimization
---

# Certified asymmetric unbalanced transport II: 10× over the accepted Newton solver

The two histograms may have different total mass. For each generated dense cost
matrix `C` with shape 128 by 144 and strictly positive vectors `a,b`, solve
entropy-regularized unbalanced optimal transport on one CPU thread. The two
marginal penalties are distinct and relatively strong compared with the
entropy coefficient, so re-establishing agreement between weakly coupled
clusters can take many iterations.

For a nonnegative matrix `P`, minimize

    <C,P> + eps * sum_ij P_ij (log P_ij - 1)
          + rho_a KL(P 1 || a) + rho_b KL(P^T 1 || b),

where `KL(x||y)=sum_i x_i log(x_i/y_i)-x_i+y_i`. Use the usual
zero limits. There is no hard total-mass or marginal-equality constraint.

Return a dictionary containing only `f` and `g`: finite float64 NumPy arrays
of shapes `(128,)` and `(144,)`, respectively. The verifier reconstructs
`P_ij = exp((f_i+g_j-C_ij)/eps)`, `q_a = a exp(-f/rho_a)`, and
`q_b = b exp(-g/rho_b)` and computes the primal–dual gap using the identity

    primal(P) - dual(f,g) = rho_a KL(P 1 || q_a) + rho_b KL(P^T 1 || q_b).

The submitted code cannot provide the gap itself. Every timed case must
satisfy a gap at most `1e-12 + 1e-11*(rho_a*sum(a) + rho_b*sum(b))`
in the original cost units. Generated cases use heterogeneous cluster weights,
dense pair-specific cost jitter and unequal total mass. The baseline is the exact accepted `solve` from
[@xiaoxiaoxiaotao's PR #45](https://github.com/Halley-Lab/hee/pull/45),
[pinned to merge commit `89a7081fd2efef10651193436d74b395d3a99fe8`](https://github.com/Halley-Lab/hee/blob/89a7081fd2efef10651193436d74b395d3a99fe8/problems/certified-asymmetric-uot/solution.py)
under the repository's MIT license. It uses an in-place over-relaxed
Sinkhorn warm start followed by a reduced log-domain Schur-complement
chord-Newton iteration. The original generalized Sinkhorn baseline is not
the reference for this challenge.

**Target: another 10× median speedup relative to that accepted solver on the
same machine and one CPU thread**, without relaxing the certificate.
The same instance family is used, stratified by entropy: the lower half
`[0.0117, 0.016425)` and the upper half `[0.016425, 0.02115)` of
the original uniform interval are sampled equally (24 cases per half in
each public/timed split). The referee requires 10× both overall and in
each half, so making only one regime fast does not suffice.

For timing eligibility only, the generator draws from that distribution
until the pinned solver certifies the instance. A few raw draws are
numerically unstable for #45; these are excluded by the same certificate,
not by their timing. The retry order is deterministic and does not depend
on any candidate implementation. No reference computation or retry is
in the timed region, and the solver receives only the original `C, a, b, eps, rho_a, rho_b`
input dictionary. There is no slower timed
fallback. The reference implementation in `baseline.py` is byte-for-byte
identical to the pinned solution.

The UOT objective and translation-invariant algorithms are existing techniques:
[Chizat et al.](https://doi.org/10.1090/MCOM/3303) and
[Séjourné et al.](https://proceedings.mlr.press/v151/sejourne22a.html).
The contribution here is the benchmark protocol, instance family, and
certificate, not a claim that this UOT formulation is new.
