import io
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_LOG_DIR = Path(__file__).resolve().parents[2] / "benchmark_suite" / "logs"


class Logger():
    def __init__(self, reference_solver='ipopt-accurate'):
        self.records = []
        self.problem_idx = -1
        self.reference_solver = reference_solver

    def log(self, solver_suite, problem=None):
        self.problem_idx += 1
        reference = solver_suite.solvers.get(self.reference_solver)
        x_ref = reference.x_sol if reference is not None else None
        ref_norm = np.linalg.norm(x_ref) if x_ref is not None else None
        obj_ref = reference.obj_val if reference is not None else None
        ref_success = reference.return_status == 'SOLVER_RET_SUCCESS' if reference is not None else None
        dims = self._problem_dims(problem)

        for name in solver_suite.solver_names:
            solver = solver_suite.solvers[name]
            rel_err_norm = None
            if solver.x_sol is not None and x_ref is not None and ref_norm:
                rel_err_norm = np.linalg.norm(solver.x_sol - x_ref) / ref_norm
            rel_obj_diff = None
            if solver.obj_val is not None and obj_ref is not None and obj_ref:
                rel_obj_diff = abs(solver.obj_val - obj_ref) / abs(obj_ref)
            record = {
                'problem': self.problem_idx,
                'solver': name,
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
                'err_msg': solver.err_msg
            }
            solver_stats = getattr(solver, 'solver_stats', None)
            if solver_stats is not None:
                for k, v in solver_stats.items():
                    if k == 'return_flag':
                        continue
                    record[f'{solver.name}_{k}'] = v
            self.records.append(record)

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
        return pd.DataFrame(self.records)

    def to_csv(self, path):
        self.to_dataframe().to_csv(path, index=False)

    def summary_text(self):
        df = self.to_dataframe()
        if df.empty:
            return "No data logged yet"
        df_ok = df[df['success'] & df['ref_success']]
        summary = df.groupby('solver').agg(
            nb_problems=('problem', 'count'),
            nb_success=('success', 'sum'),
        )
        summary_ok = df_ok.groupby('solver').agg(
            mean_nb_iter=('nb_iter', 'mean'),
            mean_t_total=('t_total', 'mean'),
            mean_t_solver_func_call=('t_solver_func_call', 'mean'),
            mean_t_algorithm=('t_algorithm', 'mean'),
            mean_rel_err_norm=('rel_err_norm', 'mean'),
            mean_rel_obj_diff=('rel_obj_diff', 'mean'),
        )
        summary = summary.join(summary_ok)
        return f"\n\n{summary}"

    def print_summary(self):
        print(self.summary_text())

    def error_messages_text(self):
        df = self.to_dataframe()
        if df.empty:
            return "No data logged yet"

        lines = []
        solvers = df['solver'].unique()
        for s in solvers:
            df_err_msg = df[(df['solver'] == s) & (df['err_msg'].notna())]
            if not df_err_msg.empty:
                lines.append(f"\nError messages for solver: {s}")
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
        buf.write(self.summary_text())
        buf.write("\n")
        error_text = self.error_messages_text()
        if error_text and error_text != "No data logged yet":
            buf.write(error_text)
            buf.write("\n")
        summary_path.write_text(buf.getvalue())

        return csv_path, summary_path
