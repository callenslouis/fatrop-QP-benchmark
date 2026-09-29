import yaml
import os
import sys
import contextlib
import pandas as pd

from .solver_base import *

@contextlib.contextmanager
def suppress_output():
    """Redirect stdout/stderr at the OS file-descriptor level, so native
    C/C++ library output (IPOPT, HPIPM, qpOASES, ...) is silenced too,
    not just Python-level prints."""
    stdout_fd = sys.stdout.fileno()
    stderr_fd = sys.stderr.fileno()
    saved_stdout_fd = os.dup(stdout_fd)
    saved_stderr_fd = os.dup(stderr_fd)
    with open(os.devnull, 'wb') as devnull:
        os.dup2(devnull.fileno(), stdout_fd)
        os.dup2(devnull.fileno(), stderr_fd)
        try:
            yield
        finally:
            os.dup2(saved_stdout_fd, stdout_fd)
            os.dup2(saved_stderr_fd, stderr_fd)
            os.close(saved_stdout_fd)
            os.close(saved_stderr_fd)

class SolverSuite:
    def __init__(self, solvers, silent=False):
        self.solver_names = []
        self.solvers = {}
        self.silent = silent
        
        # load meta data
        meta_path = os.path.join(os.path.dirname(__file__), 'solver_meta.yaml')
        with open(meta_path) as f:
            self.solver_meta = yaml.safe_load(f)
    
        self.add_solvers(solvers)
                    
    def add_solvers(self, solvers):
        default_interface_type = self.solver_meta['casadi_interface_type']['default']        
        for name in solvers:
            if name in self.solver_names:
                print(f"Warning: already added solver {name}. Skipping second entry")
            
            self.solver_names.append(name)
            plugin_name = self.solver_meta['casadi_plugin_name'].get(name, name)
            solver_opts = self.solver_meta['solver_opts'].get(name, {})
            extra_casadi_opts = self.solver_meta['extra_casadi_opts'].get(name, {})
            interface_type = self.solver_meta['casadi_interface_type'].get(name, default_interface_type)
            
            if interface_type == 'qpsol':
                self.solvers[name] = QpsolSolver(plugin_name, solver_opts, extra_casadi_opts)
            elif interface_type == 'nlpsol':
                self.solvers[name] = NlpsolSolver(plugin_name, solver_opts, extra_casadi_opts)
            elif interface_type == 'acados':
                self.solvers[name] = AcadosSolver(plugin_name, name, solver_opts, extra_casadi_opts)
            else:
                self.solvers[name] = OptiSolver(plugin_name, solver_opts, extra_casadi_opts)
            self.solvers[name].algorithm_time_stats = \
                self.solver_meta.get('algorithm_time_stats', {}).get(plugin_name)
                
    def add_hpipm_variants(self, modes=['speed', 'robust', 'balance'], 
                           condensing=['none', 'full', 'partial']):
        hpipm_solvers = []
        for m in modes:
            for c in condensing:
                hpipm_solvers.append(f'hpipm-{m}-{c}')
        self.add_solvers(hpipm_solvers)
        
    def solve(self, opti_generator):
        if self.silent:
            with suppress_output():
                for solver_name, solver_obj in self.solvers.items():
                    solver_obj.solve(opti_generator)
        else:
            for solver_name, solver_obj in self.solvers.items():
                print(f"Solving with {solver_name}")
                solver_obj.solve(opti_generator)
                
            # for solver_name, solver_obj in self.solvers.items():
            #     print(solver_name, solver_obj.x_sol, solver_obj.obj_val)
            
    def print_summary(self):
        data = {
            'solver': self.solver_names,
            'return stats' : [self.solvers[n].return_status for n in self.solver_names],
            'number of iterations' : [self.solvers[n].nb_iter for n in self.solver_names],            
            'total solver time [us]' : [int(1e6*self.solvers[n].t_total) if self.solvers[n].t_total else None for n in self.solver_names],
            'total time' : [self.solvers[n].t_solver_func_call for n in self.solver_names],
            'algorithm time' : [self.solvers[n].t_algorithm for n in self.solver_names],
            'func eval time' : [self.solvers[n].t_func_eval for n in self.solver_names],
            'objective value' : [self.solvers[n].obj_val for n in self.solver_names]
        }
        
        df = pd.DataFrame(data)
        print(f"\n\n")
        print(df)
        
    def print_solutions(self):
        for n in self.solver_names:
            print(f"{n:10}: {np.round(self.solvers[n].x_sol, 2)}")