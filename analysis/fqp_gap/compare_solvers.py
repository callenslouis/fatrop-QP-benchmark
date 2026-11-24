"""Compare solver variants run in the same process(es) (baseline.py CSVs), vs a reference.

  python3 compare_solvers.py 'out/cmp_TAG_*.csv' REF [--hpipm hpipm-speed-none]
"""
import argparse, glob
import numpy as np
import pandas as pd

p = argparse.ArgumentParser()
p.add_argument('pattern')
p.add_argument('ref')
p.add_argument('--hpipm', default='hpipm-speed-none')
a = p.parse_args()
gm = lambda x: float(np.exp(np.mean(np.log(x))))
d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(a.pattern))])
d = d[d.rep > 0]
r = {s: g.groupby('seed').agg(t=('t_alg', 'median'), it=('iters', 'median'), obj=('obj', 'median'),
                              ok=('status', lambda x: (x == 'SOLVER_RET_SUCCESS').all()))
     for s, g in d.groupby('solver')}
r0 = r[a.ref]
for s, x in r.items():
    if s == a.ref or s == a.hpipm:
        continue
    q = x.t / r0.t
    relobj = (x.obj - r0.obj).abs() / np.maximum(r0.obj.abs(), 1)
    print(f'{s:28s} / {a.ref}: t_alg geomean {gm(q):.3f} (min {q.min():.3f}, max {q.max():.3f}), '
          f'iters equal {int((x.it == r0.it).sum())}/{len(q)}, failures {int((~x.ok).sum())}, '
          f'max rel obj diff {relobj.max():.1e}')
if a.hpipm in r:
    h = r[a.hpipm]
    for s, x in r.items():
        if s == a.hpipm:
            continue
        q, qi = x.t / h.t, x.it / h.it
        print(f'{s:28s} / {a.hpipm}: total {gm(q):.3f} = iters {gm(qi):.3f} x per-it {gm(q / qi):.3f}')
