# fatrop_qp_lean_fused.patch

Speeds up the Fatrop QP solver (`MehrotraQpAlgorithm`, used by `fatrop-qp` and
`fatrop-qp-fast`) without changing what it computes: same iterates up to rounding, same
iteration counts. The NLP solver (`fatrop`, `fatrop-opti`) is not affected.

**Applies to:** `fatrop-qp-interfacing` @ `67289864` (already includes `fatrop_qp_fast.patch`),
with `git apply patches/fatrop_qp_lean_fused.patch` in the Fatrop source tree.

## What it changes

Changed files: `include/fatrop/qp/fatrop_qp.hpp` and `include/fatrop/qp/fatrop_qp.hxx`, plus two lines in
`c_interface/src/OCPCInterface.cpp` that declare the new options as bool for the C/CasADi
interface. The code shared with the NLP solver (`IpIterate`, `IpNlpOrig`, `PdSolverOrig`,
`AugSystemSolver`) is untouched. The QP algorithm only reads it through public
accessors.

| option (bool) | default | effect |
|---|---|---|
| `qp_fused_residuals` | true | KKT residuals (Hx+q+Jᵀλ, Jx+c−[x₊;0;s], z_u−z_l−λ_s) computed in one pass per stage: `dsymv_l` for Hx and one `dgemv_nt` per constraint block, so Jx and Jᵀλ need one read of the matrix. The constant terms q, c are evaluated once per solve (NLP evaluation at x=0, s=0). Replaces the generic `IpIterate` evaluations (constraint violation, gradient, Jᵀλ as separate passes). Implemented for OCPs only. |
| `qp_lean_bookkeeping` | true | Index lists of the bounded slacks instead of `std::vector<bool>` tests. Primal and dual fraction-to-boundary step lengths in one branch-free pass: α = min(1, τ/maxᵢ(−dsᵢ/dlᵢ)), which avoids the mispredicted sign branches. μ and the complementarity inf-norm in one loop. The step-length norms that are only printed are skipped unless verbose. A redundant `set_Dx`/`set_De` is dropped. |
| `qp_check_residuals` | false | Debug: prints the max difference between the fused and the `IpIterate` residuals every iteration. |

Setting both options to false restores the previous code path.

## Effect

Measured on 24 cold random OCP-QPs from `benchmark_suite`, `fatrop-qp-fast`, `t_algorithm`
(Fatrop's `optimize()`), pinned to one core, geometric mean:

| | vs both off | vs `hpipm-speed-none`: total = iterations × per iteration |
|---|---|---|
| both off | 1.000 | 0.997 = 0.648 × 1.539 |
| `qp_lean_bookkeeping` only | 0.982 | 0.979 |
| `qp_fused_residuals` only | 0.934 | 0.931 |
| both (default) | **0.916** | **0.913 = 0.648 × 1.409** |

Iterations were identical on 24/24 problems, objectives equal to 4e-15, and the fused
residuals match the original ones to ≤2e-13 relative. Against the installed library,
measured in separate processes, the gain is 0.926.

Scripts, data and the full analysis: `analysis/fqp_gap/` (`NOTES.md`).
