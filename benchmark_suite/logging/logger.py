import pandas as pd


class Logger():
    def __init__(self):
        self.records = []
        self.problem_idx = -1

    def log(self, solver_suite):
        self.problem_idx += 1
        for name in solver_suite.solver_names:
            solver = solver_suite.solvers[name]
            self.records.append({
                'problem': self.problem_idx,
                'solver': name,
                'return_status': solver.return_status,
                'success': solver.return_status == 'SOLVER_RET_SUCCESS',
                'nb_iter': solver.nb_iter,
                't_total': solver.t_total,
                't_solver_func_call': solver.t_solver_func_call,
                't_func_eval': solver.t_func_eval,
                'obj_val': solver.obj_val,
            })

    def to_dataframe(self):
        return pd.DataFrame(self.records)

    def to_csv(self, path):
        self.to_dataframe().to_csv(path, index=False)

    def print_summary(self):
        df = self.to_dataframe()
        if df.empty:
            print("No data logged yet")
            return
        summary = df.groupby('solver').agg(
            nb_problems=('problem', 'count'),
            nb_success=('success', 'sum'),
            mean_nb_iter=('nb_iter', 'mean'),
            mean_t_total=('t_total', 'mean'),
            mean_t_solver_func_call=('t_solver_func_call', 'mean'),
        )
        print(f"\n\n")
        print(summary)
