"""Phase 2 baseline: fatrop-qp(-fast) vs HPIPM on fixed random OCP-QPs, cold start.

Uses the benchmark's own wrappers (QpsolSolver / AcadosSolver from solver_base.py,
options from solver_meta.yaml), so t_algorithm has exactly the benchmark's scope:
  fatrop: stats['fatrop']['time_total'] (MehrotraQpAlgorithm::optimize)
  hpipm : acados time_tot (reduce_eq_dof + part. cond. with N2=N + HPIPM + expansion)
Solvers are interleaved inside every repetition so clock drift hits all equally.

Run inside the container, pinned:
  taskset -c 40 python3 baseline.py --seeds 1 2 3 --reps 10 --out out/baseline.csv
"""
import argparse, os, sys, time, csv
sys.path.insert(0, '/fatrop-QP-benchmark')
os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np
from benchmark_suite import *  # noqa: F401,F403  (OptiGenerator, SolverSuite, ...)
from benchmark_suite.problem_solving import solver_base

# --- capture extra acados stats (time_qp_solver_call, time_qp_xcond) ---------
_acados_extra = {}
_Base = solver_base.AcadosOcpQpSolver


class _AcadosWithStats(_Base):
    def solve(self):
        status = super().solve()
        _acados_extra.clear()
        for f in ('time_tot', 'time_qp_solver_call', 'time_qp_xcond', 'iter'):
            try:
                _acados_extra[f] = float(self.get_stats(f))
            except Exception:
                pass
        return status


solver_base.AcadosOcpQpSolver = _AcadosWithStats

# --- build every qpsol once per (problem, plugin, options) -----------------------
# QpsolSolver.solve constructs a new qpsol (structure_detection='auto') on every call,
# ~2 s for N=49, nx=18. That is outside t_algorithm (Fatrop's optimize()); the plugin
# still runs fatrop_ocp_c_create + load_data on every call, so reusing the Function
# does not change what is timed. The cache is cleared for every new problem.
_qpsol_cache = {}
_qpsol_orig = solver_base.qpsol


def _qpsol_cached(name, plugin, qp, opts):
    # no problem identity in the key (opti.x is a new MX object on every access):
    # main() clears the cache before every new problem
    key = (plugin, repr(sorted((k, repr(v)) for k, v in opts.items())))
    if key not in _qpsol_cache:
        _qpsol_cache[key] = _qpsol_orig(name, plugin, qp, opts)
    return _qpsol_cache[key]


solver_base.qpsol = _qpsol_cached

VARIANTS = {
    # name: (meta solver name, extra solver_opts overriding solver_meta.yaml)
    'fatrop-qp-fast': ('fatrop-qp-fast', {}),
    'fatrop-qp-fast-nopolish': ('fatrop-qp-fast', {'qp_polish': False}),
    'fatrop-qp': ('fatrop-qp', {}),
    # options of fatrop_patch/ (patched library only, e.g. /tmp/fatrop_dbg/build_qp)
    'fatrop-qp-fast-old': ('fatrop-qp-fast', {'qp_lean_bookkeeping': False, 'qp_fused_residuals': False}),
    'fatrop-qp-fast-lean': ('fatrop-qp-fast', {'qp_lean_bookkeeping': True, 'qp_fused_residuals': False}),
    'fatrop-qp-fast-fused': ('fatrop-qp-fast', {'qp_lean_bookkeeping': False, 'qp_fused_residuals': True}),
    'hpipm-speed-none': ('hpipm-speed-none', {}),
}


def build_solvers(names):
    suite = SolverSuite(list(dict.fromkeys(VARIANTS[n][0] for n in names)), initial_guesses=('zero',),
                        reference_solver=VARIANTS[names[0]][0])
    out = {}
    import copy
    for n in names:
        base = suite.solvers[VARIANTS[n][0]]
        s = copy.copy(base)
        s.solver_opts = dict(base.solver_opts, **VARIANTS[n][1])
        out[n] = s
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--seeds', type=int, nargs='+', required=True)
    p.add_argument('--reps', type=int, default=10)
    # default: the variants that work with the installed library
    p.add_argument('--solvers', nargs='+',
                   default=['fatrop-qp-fast', 'fatrop-qp-fast-nopolish', 'fatrop-qp', 'hpipm-speed-none'])
    p.add_argument('--out', required=True)
    a = p.parse_args()

    solvers = build_solvers(a.solvers)
    og = OptiGenerator(use_last_seed=False, save_seed=False)
    rows = []
    t0 = time.time()
    for seed in a.seeds:
        og.sampler._seed = seed
        _qpsol_cache.clear()
        og.generate()
        og.generate_acados()
        sm = og.sampler
        N = sm.N
        dims = dict(seed=seed, N=N, nx=int(np.max(sm.nx)), nu=int(np.max(sm.nu)),
                    ng_eq=int(np.max(sm.ng_eq)) if hasattr(sm, 'ng_eq') else -1,
                    ng_ineq=int(np.max(sm.ng_ineq)) if hasattr(sm, 'ng_ineq') else -1)
        for rep in range(a.reps + 1):  # rep 0 = warm-up, dropped in analysis
            for name in a.solvers:
                s = solvers[name]
                with open(os.devnull, 'w') as dn:
                    fd = os.dup(1); os.dup2(dn.fileno(), 1)
                    try:
                        s.solve(og, None)
                    finally:
                        os.dup2(fd, 1); os.close(fd)
                r = dict(dims, rep=rep, solver=name, status=s.return_status, iters=s.nb_iter,
                         t_alg=s.t_algorithm, obj=s.obj_val)
                st = s.solver_stats or {}
                for k in ('time_total', 'compute_sd_time', 'eval_cv_time', 'eval_grad_time',
                          'eval_hess_time', 'eval_jac_time', 'eval_obj_time', 'duinf_time',
                          'initialization_time', 'load_data_time', 'iterations_count'):
                    if k in st:
                        r['f_' + k] = st[k]
                if name.startswith('hpipm'):
                    for k, v in _acados_extra.items():
                        r['a_' + k] = v
                rows.append(r)
        print(f"seed {seed}: N={N} nx={dims['nx']} nu={dims['nu']} done ({time.time()-t0:.1f}s)",
              file=sys.stderr, flush=True)
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in rows[0], k))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {a.out} in {time.time()-t0:.1f}s", file=sys.stderr)


if __name__ == '__main__':
    main()
