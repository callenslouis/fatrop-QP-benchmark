# Riccati recursion: Fatrop-QP vs HPIPM

**Fatrop (classic form)** stores P. Per stage:
- W = [B A]ᵀP₊ (`gemm`)
- M = H̃ + W[B A] (`syrk`), plus one `syrk` each for equality and inequality rows
- Cholesky of the u-block only (`potrf`)
- P = Q̃′ − L_xu L_xuᵀ (`syrk`), then mirror P (`trtr`)

**HPIPM (square-root form)** stores L, with P = LLᵀ. Per stage:
- W = [B A]ᵀL₊ (`trmm`, half the cost of `gemm`)
- one fused `syrk_dpotrf` that builds and factorizes M = H̃ + WWᵀ + CᵀΓC over the whole (u, x) block; its x-block is L for the next stage

The square-root form needs P ≻ 0, which holds for a convex QP. The classic form only needs the u-block positive definite, which Fatrop's NLP solver relies on for inertia correction.

**Effect** (two random QPs: N49 nx18 nu14 / N28 nx10 nu18, µs per iteration):
- core factorization kernels: Fatrop 163 / 68, HPIPM 113 / 46, so 1.45×
  - about 1.1× from extra flops (`gemm` instead of `trmm`, separate Schur `syrk`)
  - the rest from a lower flop rate: 5–6 small separate BLASFEO calls per stage instead of 2
- corrector solve: +16 / +4 µs, same cause (full P instead of L)

Estimate, not implemented: switching only the QP path to the square-root form removes about 40–60% of the remaining per-iteration gap on medium and large problems.
