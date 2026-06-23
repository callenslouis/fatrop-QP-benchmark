import yaml
import os
import pandas as pd

from .solver_base import *

class SolverSuite:
    def __init__(self, solvers):
        self.solver_names = solvers
        self.solvers = {}
        
        # load meta data
        meta_path = os.path.join(os.path.dirname(__file__), 'solver_meta.yaml')
        with open(meta_path) as f:
            self.solver_meta = yaml.safe_load(f)
        
        default_interface_type = self.solver_meta['casadi_interface_type']['default']        
        for name in solvers:
            plugin_name = self.solver_meta['casadi_plugin_name'].get(name, name)
            solver_opts = self.solver_meta['solver_opts'].get(name, {})
            extra_casadi_opts = self.solver_meta['extra_casadi_opts'].get(name, {})
            interface_type = self.solver_meta['casadi_interface_type'].get(name, default_interface_type)
            
            if interface_type == 'qpsol':
                self.solvers[name] = QpsolSolver(plugin_name, solver_opts, extra_casadi_opts)
            elif interface_type == 'nlpsol':
                self.solvers[name] = NlpsolSolver(plugin_name, solver_opts, extra_casadi_opts)
            elif interface_type == 'acados':
                self.solvers[name] = AcadosSolver(plugin_name, solver_opts, extra_casadi_opts)
            else:
                self.solvers[name] = OptiSolver(plugin_name, solver_opts, extra_casadi_opts)
                    
        
    def solve(self, opti_generator):
        for solver_name, solver_obj in self.solvers.items():
            solver_obj.solve(opti_generator)
            
    def print_summary(self):
        data = {
            'solver': self.solver_names,
            'return stats' : [self.solvers[n].return_status for n in self.solver_names],
            'number of iterations' : [self.solvers[n].nb_iter for n in self.solver_names],            
            'total solver time [us]' : [int(1e6*self.solvers[n].t_total) if self.solvers[n].t_total else None for n in self.solver_names],
            'total time' : [self.solvers[n].t_solver_func_call for n in self.solver_names],
            'func eval time' : [self.solvers[n].t_func_eval for n in self.solver_names],
            'objective value' : [self.solvers[n].obj_val for n in self.solver_names]
        }
        
        df = pd.DataFrame(data)
        print(f"\n\n")
        print(df)
        
    def print_solutions(self):
        for n in self.solver_names:
            print(f"{n:10}: {np.round(self.solvers[n].x_sol, 2)}")