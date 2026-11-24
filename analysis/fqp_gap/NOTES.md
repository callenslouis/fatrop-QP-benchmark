# fatrop-qp-fast vs hpipm-speed-none: where does the time go

Metric: `t_algorithm` only (Fatrop `optimize()` / acados `time_tot`). Cold start, random OCP-QPs
(`benchmark_suite` generator, fixed seeds 1-24), pinned to core 40, machine otherwise idle.

## Summary
- Fatrop needs fewer iterations (0.65x) but each costs 1.53x HPIPM's; same per-iteration
  algorithm (1 factorization + 2 solves, HPIPM never takes its conditional third solve here).
- `patches/fatrop_qp_lean_fused.patch` (QP path only): -8% `t_algorithm`, per iteration 1.54x -> 1.41x.
- Remaining per-iteration gap: Riccati variant (classic vs square-root with fused
  `syrk_dpotrf`, see `riccati_square_root.md`) 20-60%, the rest is code shared with the NLP solver
  (constant H/J copies, slack reduce/expand, initialization, iterate bookkeeping).
- Polish (`qp_polish`) costs 14% geomean (5/24 seeds); not changed.
- Build flags `-Wl,-Bsymbolic-functions -march=native`: -3%, library-wide.
- DAOCP also uses the classic Riccati form, but factorizes once per solve (dual active set).

## Setup and reproduce
The container is started with `--rm`: its `/tmp` (tools, builds, perf data) is gone when it
stops. Recreate it from the repo root on the host (~2 min):

    bash analysis/fqp_gap/setup.sh            # /tmp/perf_host/p, /tmp/fatrop_dbg/build_*

Then inside the container, from `/fatrop-QP-benchmark/analysis/fqp_gap` (each about 1-2 min):

    # Phase 2: baseline
    taskset -c 40 python3 baseline.py --seeds $(seq 1 24) --reps 10 \
        --solvers fatrop-qp-fast fatrop-qp-fast-nopolish fatrop-qp hpipm-speed-none \
        --out out/baseline_cold_s1-24.csv
    python3 analyze_baseline.py out/baseline_cold_s1-24.csv
    # Phase 3: per-iteration split, installed code (PLT-free -g build)
    bash run_profiles.sh 1 7 5
    # Phase 4: build flags
    bash compare_builds.sh flags stock symb native symb_native
    # Phase 4: patch options (patched build), and patch vs installed library
    for r in 1 2; do LD_LIBRARY_PATH=/tmp/fatrop_dbg/build_qp/src:$LD_LIBRARY_PATH taskset -c 40 \
        python3 baseline.py --seeds $(seq 1 24) --reps 5 --solvers fatrop-qp-fast-old \
        fatrop-qp-fast-lean fatrop-qp-fast-fused fatrop-qp-fast hpipm-speed-none \
        --out out/cmp_qpopts2_$r.csv; done
    python3 compare_solvers.py "out/cmp_qpopts2_*.csv" fatrop-qp-fast-old
    bash compare_builds.sh patched stock qp
    # remaining gap with the patch
    bash run_profiles_patched.sh 1 7 5 && python3 gap_table.py 1 7 5

`fold_perf.py DATA --root ... [--focus ...]` gives call-path and leaf splits of a perf recording
(e.g. the kernel split of the factorization). Build variants `build_symb`/`build_native`/
`build_symb_native` are only used by `compare_builds.sh`. `run_profiles.sh` uses `build_symb`
(direct calls, cleaner attribution; same code otherwise).

## Phase 2: baseline (out/baseline_cold_s1-24.csv)
geomean over 24 seeds, fatrop-qp-fast / hpipm-speed-none:
total 0.993 = iterations 0.648 x per-iteration 1.533
(no polish: 0.872 = 0.587 x 1.486; fatrop-qp exact: 1.378 = 0.587 x 2.349)
full parallel benchmark log (4946 QPs): 1.061 = 0.647 x 1.639
polish triggers on 5/24 seeds; Fatrop share: compute_sd 70%, evals 15%, other 16%.

## Phase 3: profiling the installed code
- The `-g` build has identical machine code to the installed lib (normalized objdump diff empty).
- PLT: every Fatrop->BLASFEO call and Fatrop-internal call goes through the PLT;
  relinking with -Bsymbolic-functions gives t_alg 0.977 geomean (out/cmp_flags_*.csv). LBR call
  stacks label many samples of X as X@plt; the folding scripts merge them into X.
- HPIPM (uprobes): 1 fact_solve_kkt_step + 1 solve_kkt_step per iteration, no conditional
  third solve on seeds 1, 7, 5 (each probe counts twice: function + its @plt stub).

us per iteration (perf run, ~2% overhead), Fatrop / HPIPM:

| category | s1 (N9 nx3 nu14) | s7 (N28 nx10 nu18, 16 ineq) | s5 (N49 nx18 nu14, 13 eq) |
|---|---|---|---|
| factorize + predictor solve | 15.8 / 14.6 | 106.4 / 79.8 | 244.4 / 199.7 |
| corrector solve | 6.4 / 5.6 | 24.3 / 23.8 | 67.8 / 52.9 |
| residuals | 5.2 / 4.7 | 36.1 / 17.1 | 83.2 / 40.4 |
| pd reduce/dereduce + const H/J copies (HPIPM: acados cond.) | 2.5 / 1.3 | 16.7 / 4.2 | 24.6 / 5.0 |
| other (rhs, step length, mu, update) | 7.0 / 2.8 | 45.3 / 9.2 | 22.4 / 14.2 |
| init | 0.5 / 0.4 | 1.9 / 0.9 | 5.3 / 0.9 |
| total | 37.3 / 29.4 | 230.6 / 134.9 | 447.7 / 313.1 |

Seed 5 factorization internals: Fatrop syrk_ln_mn 43%, gemm_nt (BAbt*P) 16%, gemv_t 11%,
potrf 8%, copies (gecp/colsc/rowin/rowex/trtr) ~10%; HPIPM fused syrk_dpotrf 44%,
trmm_rlnn 12%, trcp/gecp 13%, gemm_nd 3%.

## Phase 4: fixes (polish changes and Riccati rewrite skipped)
Build flags (library-wide, also affect NLP Fatrop; out/cmp_flags_*.csv):
-Bsymbolic-functions 0.977, -march=native 0.988, both 0.968 (geomean t_alg vs stock).

QP-only patch `patches/fatrop_qp_lean_fused.patch` (see `patches/fatrop_qp_lean_fused.md`):
- qp_lean_bookkeeping: bounded-slack index lists, one branch-free primal+dual step-length
  pass, mu + complementarity max in one loop, no print-only norms, no redundant set_Dx/De
- qp_fused_residuals: q, c once per solve (NLP eval at 0), then per stage dsymv_l (Hx) and
  dgemv_nt per constraint block (Jx and J^T lam in one read)
- qp_check_residuals (debug): fused vs IpIterate residuals agree to <= 2e-13 relative
Same build (out/cmp_qpopts2_*.csv), vs both off: lean 0.982, fused 0.934, both 0.916;
per-iteration vs HPIPM 1.539 -> 1.409, total vs HPIPM 0.997 -> 0.913.
Patched (defaults) vs installed library: 0.926 (out/cmp_patched_*.csv).
Iterations identical on 24/24, objectives equal to 4e-15.

## Remaining per-iteration gap with the patch (out/pcat_*, gap_table.py)
us/it Fatrop / HPIPM (diff): s1 35.3/29.4 (+5.9), s7 208.4/134.6 (+73.8), s5 420.4/311.9 (+108.5)
share of gap s1 / s7 / s5:
- Riccati factorize+predictor 32/36/46%, corrector -12/5/15% (core kernels: Fatrop gemm+syrk+potrf
  vs HPIPM trmm+fused syrk_dpotrf: s5 163 vs 113 us/it, s7 68 vs 46; copies/forward subst. ~equal)
- copy const H/J into the 2 iterate buffers 19/10/14%
- init (IpInitializer + constant terms, per solve, amortized) 19/5/7%; constant terms alone ~1% of t
- KKT reduce/expand (PdSolverOrig) 17/11/6%
- residuals -7/7/11%
- step length + mu/safeguard + iterate update + rest (rhs, Dx/De, conv. test) 58/32/6%
- acados condensing (HPIPM only) -25/-6/-5%
