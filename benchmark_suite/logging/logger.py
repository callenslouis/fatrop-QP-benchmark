import numpy as np
import pandas as pd


class Logger():
    def __init__(self, reference_solver='ipopt-accurate'):
        self.records = []
        self.problem_idx = -1
        self.reference_solver = reference_solver

    def log(self, solver_suite):
        self.problem_idx += 1
        reference = solver_suite.solvers.get(self.reference_solver)
        x_ref = reference.x_sol if reference is not None else None
        ref_norm = np.linalg.norm(x_ref) if x_ref is not None else None
        obj_ref = reference.obj_val if reference is not None else None
        ref_success = reference.return_status == 'SOLVER_RET_SUCCESS' if reference is not None else None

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
                'return_status': solver.return_status,
                'success': solver.return_status == 'SOLVER_RET_SUCCESS',
                'ref_success': ref_success or reference is None,
                'nb_iter': solver.nb_iter,
                't_total': solver.t_total,
                't_solver_func_call': solver.t_solver_func_call,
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

    def to_dataframe(self):
        return pd.DataFrame(self.records)

    def to_csv(self, path):
        self.to_dataframe().to_csv(path, index=False)

    def print_summary(self):
        df = self.to_dataframe()
        if df.empty:
            print("No data logged yet")
            return
        df_ok = df[df['success'] & df['ref_success']]
        summary = df.groupby('solver').agg(
            nb_problems=('problem', 'count'),
            nb_success=('success', 'sum'),
        )
        summary_ok = df_ok.groupby('solver').agg(
            mean_nb_iter=('nb_iter', 'mean'),
            mean_t_total=('t_total', 'mean'),
            mean_t_solver_func_call=('t_solver_func_call', 'mean'),
            mean_rel_err_norm=('rel_err_norm', 'mean'),
            mean_rel_obj_diff=('rel_obj_diff', 'mean'),
        )
        summary = summary.join(summary_ok)
        print(f"\n\n")
        print(summary)
        
    def print_all_error_messages(self):
        df = self.to_dataframe()
        if df.empty:
            print("No data logged yet")
            return
        
        solvers = df['solver'].unique()
        for s in solvers:
            df_err_msg = df[(df['solver'] == s) & (df['err_msg'].notna())]
            if not df_err_msg.empty:
                print(f"\nError messages for solver: {s}")
                with pd.option_context('display.max_colwidth', None):
                    print(df_err_msg[['problem', 'err_msg']].to_string(index=False))

        # print(f"\n\n")
        # print(df_err_msg)
        # print(df_err_msg.groupby('solver'))
