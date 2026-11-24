"""Solve one random QP (seed) with one solver variant in a loop, for perf profiling.

Same wrappers/options/timer scope as baseline.py (imports it for the qpsol cache and
the acados stats hook). Prints median t_algorithm and iterations.

  LD_LIBRARY_PATH=/tmp/fatrop_dbg/build/src:$LD_LIBRARY_PATH \
  taskset -c 40 /tmp/perf_host/p record --call-graph lbr -o out/x.data -- \
      python3 profile_loop.py --seed 5 --solver fatrop-qp-fast --reps 300
"""
import argparse, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import baseline as B  # applies the qpsol cache and acados stats hook

p = argparse.ArgumentParser()
p.add_argument('--seed', type=int, required=True)
p.add_argument('--solver', required=True, choices=list(B.VARIANTS))
p.add_argument('--reps', type=int, default=200)
p.add_argument('--opt', nargs='*', default=[], help='extra solver opts key=value (float/int/bool)')
a = p.parse_args()


def parse(v):
    if v in ('True', 'False'):
        return v == 'True'
    try:
        return int(v)
    except ValueError:
        return float(v)


s = B.build_solvers([a.solver])[a.solver]
s.solver_opts = dict(s.solver_opts, **{k: parse(v) for k, v in (o.split('=') for o in a.opt)})
og = B.OptiGenerator(use_last_seed=False, save_seed=False)
og.sampler._seed = a.seed
og.generate()
og.generate_acados()
t, it = [], []
dn = open(os.devnull, 'w')
for r in range(a.reps + 1):
    fd = os.dup(1); os.dup2(dn.fileno(), 1)
    try:
        s.solve(og, None)
    finally:
        os.dup2(fd, 1); os.close(fd)
    if r > 0:
        t.append(s.t_algorithm); it.append(s.nb_iter)
print(f'{a.solver} seed {a.seed} {a.opt}: status {s.return_status}, iters {np.median(it):.0f}, '
      f't_alg median {1e6*np.median(t):.1f} us (IQR {1e6*(np.percentile(t,75)-np.percentile(t,25)):.1f}), '
      f'per it {1e6*np.median(t)/np.median(it):.2f} us', file=sys.stderr)
