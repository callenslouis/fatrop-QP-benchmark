import numpy as np
import pandas as pd

from benchmark_suite.post_processing.plot_style import line_kwargs

PROFILES = ('performance', 'absolute')


def check_profile(profile):
    if profile not in PROFILES:
        raise ValueError(f"profile must be one of {PROFILES}, got {profile!r}")


def performance_ratios(df, field, shift=0.0):
    """Dolan-More performance ratios r[p, s] = (v[p, s] + shift) / (min_s v[p, s] + shift)
    of the metric `field` (e.g. solve time, iteration count), as a DataFrame with one
    row per problem and one column per solver.

    Only successful solves count: failed or missing (NaN) entries get r = inf, and so
    do all solvers on a problem that no solver solved. Every problem in df is a row,
    so it counts in the denominator of the profile. Solvers without any successful,
    non-NaN value (e.g. no iteration data) are left out, also from the minimum.

    `shift` > 0 makes the ratio defined when the best value is 0 (e.g. an active-set
    solver that needs 0 iterations from a warm start); shift=1 for iteration counts
    is the usual choice.

    df must hold at most one record per (problem, solver), i.e. a single
    initial-guess mode (see per_mode.split_by_mode).
    """
    ok = df[df['success']].dropna(subset=[field])
    values = ok.pivot(index='problem', columns='solver', values=field) + shift
    values = values.reindex(df['problem'].unique())
    best = values.min(axis=1)
    if (best <= 0).any():
        raise ValueError(f"{field} has values <= {-shift} after shifting: performance ratios "
                         f"are undefined, pass a shift > 0 (e.g. shift=1 for iteration counts)")
    return values.div(best, axis=0).fillna(np.inf)


def draw_performance_profile(ax, df, field, styles, shift=0.0, tau_max=None):
    """Draw the performance profile of `field` on ax: for each solver, the percentage of
    problems it solved within a factor tau of the best solver (rho_s(tau), Dolan & More
    2002), against tau on a log x-axis starting at 1. The value at tau = 1 is the share
    of problems on which the solver was (one of) the best; the plateau at the right is
    the share of problems it solved at all. The curves run up to tau_max (default:
    just past the largest finite ratio), which is returned."""
    ratios = performance_ratios(df, field, shift=shift)
    nb_problems = len(ratios)
    if tau_max is None:
        finite = ratios.values[np.isfinite(ratios.values)]
        tau_max = max(finite.max(), 1.0) * 1.05 if finite.size else 2.0

    # enumerate over all solvers in df (sorted, as df.groupby does) so that marker
    # offsets match the absolute profiles
    for index, solver_name in enumerate(sorted(df['solver'].unique())):
        if solver_name not in ratios.columns:
            continue
        r = np.sort(ratios[solver_name].values)
        r = r[np.isfinite(r)]
        if len(r) == 0:
            tau, pct = np.array([1.0, tau_max]), np.zeros(2)
        else:
            # one step per distinct ratio (ties, e.g. tau = 1 where the solver is the
            # best, would otherwise draw a vertical run of points that collects markers)
            r_unique = np.unique(r)
            pct_solved = 100.0 * np.searchsorted(r, r_unique, side='right') / nb_problems
            # start at tau = 1 (at rho(1) if the solver is ever the best) and continue
            # the final plateau to tau_max
            tau = np.concatenate([[1.0], r_unique, [tau_max]])
            pct = np.concatenate([[0.0 if r_unique[0] > 1.0 else pct_solved[0]], pct_solved, [pct_solved[-1]]])
        ax.step(tau, pct, where='post', label=solver_name,
                **line_kwargs(styles.get(solver_name, {}), index))

    ax.set_xscale('log')
    ax.set_xlim(1.0, tau_max)
    return tau_max
