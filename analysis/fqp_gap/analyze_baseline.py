"""Summarize a baseline.py CSV: per problem medians, Fatrop/HPIPM ratios split into
iteration-count x per-iteration factors, Fatrop internal breakdown, polish frequency.

  python3 analyze_baseline.py out/baseline_cold_s1-24.csv [--ref hpipm-speed-none]
"""
import argparse
import numpy as np
import pandas as pd

p = argparse.ArgumentParser()
p.add_argument('csv')
p.add_argument('--ref', default='hpipm-speed-none')
p.add_argument('--fat', default='fatrop-qp-fast')
a = p.parse_args()
pd.set_option('display.width', 250)
pd.set_option('display.max_columns', 50)

d = pd.read_csv(a.csv)
d = d[d.rep > 0]  # drop warm-up
ok = d.groupby(['seed', 'solver']).status.agg(lambda s: (s == 'SOLVER_RET_SUCCESS').all())
print('failed (seed, solver):', list(ok[~ok].index))


def q(x, p):
    return np.percentile(x, p)


g = d.groupby(['seed', 'solver']).agg(
    N=('N', 'first'), nx=('nx', 'first'), nu=('nu', 'first'), ng_eq=('ng_eq', 'first'),
    ng_ineq=('ng_ineq', 'first'), iters=('iters', 'median'), it_var=('iters', 'nunique'),
    t_us=('t_alg', lambda x: 1e6 * np.median(x)),
    iqr_pct=('t_alg', lambda x: 100 * (q(x, 75) - q(x, 25)) / np.median(x)))
g['us_per_it'] = g.t_us / g.iters
print('\nmedian IQR/median over all (seed, solver): %.1f%%, max %.1f%%' % (g.iqr_pct.median(), g.iqr_pct.max()))
print('iteration count varies between reps for', int((g.it_var > 1).sum()), 'cells')

w = g.reset_index().pivot(index='seed', columns='solver')
dims = g.xs(a.ref, level='solver')[['N', 'nx', 'nu', 'ng_eq', 'ng_ineq']]
tab = dims.copy()
for s in [a.fat, a.ref]:
    tab[f'it[{s[:10]}]'] = w['iters'][s]
    tab[f'us[{s[:10]}]'] = w['t_us'][s].round(0)
tab['ratio_t'] = w['t_us'][a.fat] / w['t_us'][a.ref]
tab['ratio_it'] = w['iters'][a.fat] / w['iters'][a.ref]
tab['ratio_per_it'] = tab.ratio_t / tab.ratio_it
if 'fatrop-qp-fast-nopolish' in w['iters']:
    tab['polish'] = (w['iters'][a.fat] - w['iters']['fatrop-qp-fast-nopolish']).astype(int)
print('\n' + tab.round(2).sort_values('ratio_t').to_string())

gm = lambda x: float(np.exp(np.mean(np.log(x))))
print(f'\ngeomean {a.fat} / {a.ref}: total {gm(tab.ratio_t):.3f} = iterations {gm(tab.ratio_it):.3f}'
      f' x per-iteration {gm(tab.ratio_per_it):.3f}')
print('sum of medians: %s %.0f us, %s %.0f us' % (a.fat, w['t_us'][a.fat].sum(), a.ref, w['t_us'][a.ref].sum()))
for s in w['t_us'].columns:
    if s not in (a.fat, a.ref):
        r = w['t_us'][s] / w['t_us'][a.ref]
        ri = w['iters'][s] / w['iters'][a.ref]
        print(f'geomean {s} / {a.ref}: total {gm(r):.3f}, iterations {gm(ri):.3f}, per-iteration {gm(r / ri):.3f}')

# Fatrop internal breakdown (medians per seed, then share of time_total, summed over seeds)
f = d[d.solver == a.fat].groupby('seed').median(numeric_only=True)
ev = f[['f_eval_cv_time', 'f_eval_grad_time', 'f_eval_hess_time', 'f_eval_jac_time', 'f_eval_obj_time']].sum(axis=1)
br = pd.DataFrame({'compute_sd': f.f_compute_sd_time, 'evals(cv,grad,hess,jac)': ev,
                   'init': f.f_initialization_time})
br['other'] = f.f_time_total - br.sum(axis=1)
print(f'\n{a.fat} time_total breakdown (share of sum over seeds):')
print((100 * br.sum() / f.f_time_total.sum()).round(1).to_string())
print('load_data (outside t_algorithm) / time_total: %.1f%%' % (100 * f.f_load_data_time.sum() / f.f_time_total.sum()))
h = d[d.solver == a.ref].groupby('seed').median(numeric_only=True)
if 'a_time_qp_xcond' in h:
    print(f'{a.ref}: condensing+expansion share of time_tot: %.1f%%' % (100 * (h.a_time_tot - h.a_time_qp_solver_call).sum() / h.a_time_tot.sum()))
# per-iteration compute_sd of Fatrop vs whole HPIPM iteration
cmp = pd.DataFrame({'fat_sd_per_it_us': 1e6 * f.f_compute_sd_time / f.iters,
                    'fat_rest_per_it_us': 1e6 * (f.f_time_total - f.f_compute_sd_time) / f.iters,
                    'hpipm_per_it_us': 1e6 * h.t_alg / h.iters})
cmp['sd/hpipm'] = cmp.fat_sd_per_it_us / cmp.hpipm_per_it_us
print('\nper iteration (us):')
print(cmp.round(2).to_string())
print('geomean Fatrop compute_sd per it / HPIPM per it: %.3f' % gm(cmp['sd/hpipm']))
