import io
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_LOG_DIR = Path(__file__).resolve().parents[2] / "benchmark_suite" / "logs"

# initial-guess modes, in the order they are run and reported (see SolverSuite)
INITIAL_GUESS_MODES = ('zero', 'warm')


def add_initial_guess_column(df):
    """Logs written before the warm-start benchmark have no 'initial_guess'
    column: all their records are cold (zero initial guess) solves."""
    if 'initial_guess' not in df.columns:
        df = df.assign(initial_guess='zero')
    else:
        df = df.assign(initial_guess=df['initial_guess'].fillna('zero'))
    return df


def read_log_csv(path):
    """Read a log CSV written by Logger.save / Logger.to_csv (old logs included)."""
    return add_initial_guess_column(pd.read_csv(path))


def initial_guess_modes(df):
    """Initial-guess modes present in df, in INITIAL_GUESS_MODES order."""
    present = list(df['initial_guess'].unique())
    return [m for m in INITIAL_GUESS_MODES if m in present] + \
           sorted(m for m in present if m not in INITIAL_GUESS_MODES)


class Logger():
    def __init__(self, reference_solver='ipopt-accurate'):
        self.records = []
        self.problem_idx = -1
        self.reference_solver = reference_solver
        # problems whose warm run was skipped because the reference solve failed
        self.nb_warm_skipped = 0

    def log(self, solver_suite, problem=None):
        """Log the results of one SolverSuite.solve() call, i.e. one problem.

        All initial-guess modes of the problem get the same 'problem' index, so
        zero and warm runs can be compared pair by pair. Accuracy (rel_err_norm,
        rel_obj_diff, ref_success) is measured against the reference solver's
        cold (zero initial guess) solve in both modes. Modes that were skipped
        (no warm start because the reference failed) have no records."""
        self.problem_idx += 1
        if self.problem_idx == 0 and solver_suite.reference_solver != self.reference_solver:
            print(f"WARNING: Logger reference solver '{self.reference_solver}' differs from the "
                  f"SolverSuite's '{solver_suite.reference_solver}', which builds the warm start")
        reference = solver_suite.get_cold_result(self.reference_solver)
        x_ref = reference.x_sol if reference is not None else None
        ref_norm = np.linalg.norm(x_ref) if x_ref is not None else None
        obj_ref = reference.obj_val if reference is not None else None
        ref_success = reference.return_status == 'SOLVER_RET_SUCCESS' if reference is not None else None
        dims = self._problem_dims(problem)
        is_eq = self._equality_mask(problem)
        warm_start = solver_suite.warm_start_settings
        if 'warm' in solver_suite.initial_guesses and 'warm' not in solver_suite.results:
            self.nb_warm_skipped += 1

        for mode, results in solver_suite.results.items():
            for name in solver_suite.solver_names:
                solver = results[name]
                rel_err_norm = None
                if solver.x_sol is not None and x_ref is not None and ref_norm:
                    rel_err_norm = np.linalg.norm(solver.x_sol - x_ref) / ref_norm
                rel_obj_diff = None
                if solver.obj_val is not None and obj_ref is not None and obj_ref:
                    rel_obj_diff = abs(solver.obj_val - obj_ref) / abs(obj_ref)
                record = {
                    'problem': self.problem_idx,
                    'solver': name,
                    'initial_guess': mode,
                    **dims,
                    'return_status': solver.return_status,
                    'success': solver.return_status == 'SOLVER_RET_SUCCESS',
                    'ref_success': ref_success or reference is None,
                    'nb_iter': solver.nb_iter,
                    't_total': solver.t_total,
                    't_solver_func_call': solver.t_solver_func_call,
                    't_algorithm': solver.t_algorithm,
                    't_func_eval': solver.t_func_eval,
                    'obj_val': solver.obj_val,
                    'rel_err_norm': rel_err_norm,
                    'rel_obj_diff': rel_obj_diff,
                    **self._constraint_violation(problem, solver.x_sol, is_eq),
                    'err_msg': solver.err_msg,
                    # what the solver consumed of the warm start: 'none' (zero mode,
                    # or a solver that ignores it), 'primal', 'dual' or 'primal+dual'
                    'warm_start_used': solver.warm_start_used,
                    # warm-start settings of the run; they only affect 'warm' records
                    'ws_primal_perturbation': warm_start['primal_perturbation'],
                    'ws_dual_perturbation': warm_start['dual_perturbation'],
                    'ws_seed': solver_suite.warm_start.seed if mode == 'warm' else None,
                }
                if solver.solver_stats is not None:
                    for k, v in solver.solver_stats.items():
                        if k == 'return_flag':
                            continue
                        record[f'{solver.name}_{k}'] = v
                self.records.append(record)

    @staticmethod
    def _equality_mask(problem):
        """Boolean mask of the equality constraints (lbg == ubg) of the problem,
        in opti.g order; None if the problem cannot report its violation."""
        if problem is None or not hasattr(problem, 'get_constraint_violation'):
            return None
        return np.asarray(problem.lbg, dtype=float).flatten() == np.asarray(problem.ubg, dtype=float).flatten()

    @staticmethod
    def _constraint_violation(problem, x_sol, is_eq):
        """Absolute constraint violation of x_sol (see the generators'
        get_constraint_violation), reduced to its infinity norm over all
        constraints (max_viol), the equalities (max_viol_eq) and the
        inequalities (max_viol_ineq). A group without constraints is NaN;
        all are None when there is no solution or no problem."""
        if x_sol is None or is_eq is None:
            return {'max_viol': None, 'max_viol_eq': None, 'max_viol_ineq': None}
        viol = problem.get_constraint_violation(x_sol)

        def inf_norm(v):
            return float(np.max(v)) if v.size else np.nan

        return {
            'max_viol': inf_norm(viol),
            'max_viol_eq': inf_norm(viol[is_eq]),
            'max_viol_ineq': inf_norm(viol[~is_eq]),
        }

    @staticmethod
    def _problem_dims(problem):
        """Summarize a problem's dimensions from its DimensionSampler
        (problem.sampler; duck-typed the same way by OptiGenerator and
        HangingChainQPGenerator). nx/nu/ng_eq/ng_ineq are per-stage arrays
        of length N+1, so they are reduced to total (sum over stages) and
        max (largest single stage) counts."""
        empty = {
            'N': None,
            'total_nx': None, 'max_nx': None,
            'total_nu': None, 'max_nu': None,
            'total_ng_eq': None, 'max_ng_eq': None,
            'total_ng_ineq': None, 'max_ng_ineq': None,
        }
        sampler = getattr(problem, 'sampler', None)
        if sampler is None:
            return empty

        def total_max(arr):
            arr = np.asarray(arr)
            if arr.size == 0:
                return None, None
            return int(arr.sum()), int(arr.max())

        total_nx, max_nx = total_max(sampler.nx)
        total_nu, max_nu = total_max(sampler.nu)
        total_ng_eq, max_ng_eq = total_max(sampler.ng_eq)
        total_ng_ineq, max_ng_ineq = total_max(sampler.ng_ineq)

        return {
            'N': int(sampler.N),
            'total_nx': total_nx, 'max_nx': max_nx,
            'total_nu': total_nu, 'max_nu': max_nu,
            'total_ng_eq': total_ng_eq, 'max_ng_eq': max_ng_eq,
            'total_ng_ineq': total_ng_ineq, 'max_ng_ineq': max_ng_ineq,
        }

    def to_dataframe(self):
        return add_initial_guess_column(pd.DataFrame(self.records))

    def to_csv(self, path):
        self.to_dataframe().to_csv(path, index=False)

    def summary_text(self):
        df = self.to_dataframe()
        if df.empty:
            return "No data logged yet"
        lines = []
        for mode in initial_guess_modes(df):
            df_mode = df[df['initial_guess'] == mode]
            df_ok = df_mode[df_mode['success'] & df_mode['ref_success']]
            summary = df_mode.groupby('solver').agg(
                nb_problems=('problem', 'count'),
                nb_success=('success', 'sum'),
            )
            # logs written before the constraint violation was logged have no max_viol
            viol_aggs = {'worst_max_viol': ('max_viol', 'max')} if 'max_viol' in df_ok.columns else {}
            summary_ok = df_ok.groupby('solver').agg(
                mean_nb_iter=('nb_iter', 'mean'),
                mean_t_total=('t_total', 'mean'),
                mean_t_solver_func_call=('t_solver_func_call', 'mean'),
                mean_t_algorithm=('t_algorithm', 'mean'),
                mean_rel_err_norm=('rel_err_norm', 'mean'),
                mean_rel_obj_diff=('rel_obj_diff', 'mean'),
                **viol_aggs,
            )
            summary = summary.join(summary_ok)
            lines.append(f"\n\n=== initial guess: {mode} ({df_mode['problem'].nunique()} problems) ===")
            if mode == 'warm':
                lines.append(self._warm_start_text(df))
            lines.append(f"{summary}")
        if 'warm' not in initial_guess_modes(df) and self.nb_warm_skipped:
            lines.append(f"\n\nwarm mode skipped for all {self.nb_warm_skipped} problems "
                         f"(reference failed, no warm start)")
        return "\n".join(lines)

    @staticmethod
    def _warm_start_text(df):
        """Warm-start settings and the number of problems whose warm run was
        skipped because the reference solve failed (problems logged in zero
        mode without warm records)."""
        df_warm = df[df['initial_guess'] == 'warm']
        lines = []
        if 'ws_primal_perturbation' in df_warm.columns:
            sizes = df_warm[['ws_primal_perturbation', 'ws_dual_perturbation']].drop_duplicates()
            for _, row in sizes.iterrows():
                lines.append(f"warm start perturbation: primal {row['ws_primal_perturbation']}, "
                             f"dual {row['ws_dual_perturbation']} (relative)")
        zero_problems = set(df.loc[df['initial_guess'] == 'zero', 'problem'])
        nb_skipped = len(zero_problems - set(df_warm['problem']))
        lines.append(f"problems without warm records (reference failed, no warm start): {nb_skipped}")
        if 'warm_start_used' in df_warm.columns:
            used = df_warm.groupby('solver')['warm_start_used'].first()
            ignored = sorted(used[used == 'none'].index)
            if ignored:
                lines.append(f"solvers that ignore the warm start: {', '.join(ignored)}")
        return "\n".join(lines)

    def print_summary(self):
        print(self.summary_text())

    def error_messages_text(self):
        df = self.to_dataframe()
        if df.empty:
            return "No data logged yet"

        lines = []
        for mode in initial_guess_modes(df):
            df_mode = df[df['initial_guess'] == mode]
            for s in df_mode['solver'].unique():
                df_err_msg = df_mode[(df_mode['solver'] == s) & (df_mode['err_msg'].notna())]
                if not df_err_msg.empty:
                    lines.append(f"\nError messages for solver: {s} (initial guess: {mode})")
                    with pd.option_context('display.max_colwidth', None):
                        lines.append(df_err_msg[['problem', 'err_msg']].to_string(index=False))
        return "\n".join(lines)

    def print_all_error_messages(self):
        text = self.error_messages_text()
        if text:
            print(text)

    def save(self, log_dir=DEFAULT_LOG_DIR, name=None):
        """Save the logged records to a timestamped CSV plus a companion
        .txt summary (solver summary table + all error messages) in
        `log_dir` (default: benchmark_suite/logs/).

        Returns (csv_path, summary_path) as Path objects.
        """
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime("%Y_%m_%d_%H%M%S")
        base = name or f"run_{timestamp}"

        csv_path = log_dir / f"{base}.csv"
        summary_path = log_dir / f"{base}_summary.txt"

        self.to_csv(csv_path)

        buf = io.StringIO()
        buf.write(f"Run timestamp: {timestamp}\n")
        buf.write(f"Reference solver: {self.reference_solver}\n")
        buf.write(f"Number of problems logged: {self.problem_idx + 1}\n")
        buf.write(f"Initial guesses: {', '.join(initial_guess_modes(self.to_dataframe()))}\n")
        buf.write(self.summary_text())
        buf.write("\n")
        error_text = self.error_messages_text()
        if error_text and error_text != "No data logged yet":
            buf.write(error_text)
            buf.write("\n")
        summary_path.write_text(buf.getvalue())

        return csv_path, summary_path
