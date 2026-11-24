"""Summarize compare_builds.sh output: per variant vs the first variant (reference).

  python3 compare_builds.py TAG ref_variant other_variant ...
"""
import glob, sys
import numpy as np
import pandas as pd

tag, variants = sys.argv[1], sys.argv[2:]
gm = lambda x: float(np.exp(np.mean(np.log(x))))
res = {}
for v in variants:
    d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'out/cmp_{tag}_{v}_*.csv'))])
    d = d[d.rep > 0]
    for s, g in d.groupby('solver'):
        res[(v, s)] = g.groupby('seed').agg(t=('t_alg', 'median'), it=('iters', 'median'),
                                            obj=('obj', 'median'),
                                            ok=('status', lambda x: (x == 'SOLVER_RET_SUCCESS').all()),
                                            sd=('f_compute_sd_time', 'median'))
ref = variants[0]
for (v, s), r in res.items():
    if v == ref:
        continue
    r0 = res[(ref, s)]
    q = r.t / r0.t
    relobj = (r.obj - r0.obj).abs() / np.maximum(r0.obj.abs(), 1)
    print(f'{s}: {v} / {ref}: t_alg geomean {gm(q):.3f} (min {q.min():.3f}, max {q.max():.3f}), '
          f'compute_sd {gm(r.sd / r0.sd):.3f}, iters equal on {int((r.it == r0.it).sum())}/{len(q)}, '
          f'failures {int((~r.ok).sum())}, max |obj diff|/max(|obj|,1) {relobj.max():.1e}')
