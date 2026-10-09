import yaml
import os
import sys
import contextlib
import pandas as pd

from .solver_base import *
from .warm_start import build_warm_start
from ..logging.logger import INITIAL_GUESS_MODES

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
    """Solves every problem with all solvers, for each initial-guess mode in
    initial_guesses:
      'zero': no initial guess (zero primal and dual), solver options as in
              solver_opts / extra_casadi_opts of solver_meta.yaml
      'warm': warm start from the perturbed solution (primal and multipliers) of
              the reference solver's 'zero' solve, with the warm_start_opts /
              warm_start_extra_casadi_opts of solver_meta.yaml added on top
    The 'zero' solves always run first. If the reference solve fails, there is no
    warm start and the 'warm' mode is skipped for that problem.

    warm_start_perturbation / warm_start_seed override the 'warm_start_settings'
    of solver_meta.yaml (perturbation: relative size, applied to the primal and
    the duals; seed: base seed, the seed of a problem is seed * 1e6 + the
    problem counter of this suite).
    """
    def __init__(self, solvers, silent=False, initial_guesses=INITIAL_GUESS_MODES,
                 reference_solver='ipopt-accurate', warm_start_perturbation=None, warm_start_seed=None):
        self.solver_names = []
        self.solvers = {}
        self.silent = silent
        
        # load meta data
        meta_path = os.path.join(os.path.dirname(__file__), 'solver_meta.yaml')
        with open(meta_path) as f:
            self.solver_meta = yaml.safe_load(f)
    
        self.add_solvers(solvers)

        self.initial_guesses = tuple(initial_guesses)
        for mode in self.initial_guesses:
            assert mode in INITIAL_GUESS_MODES, f"unknown initial guess mode '{mode}'"
        self.reference_solver = reference_solver
        if 'warm' in self.initial_guesses and reference_solver not in self.solver_names:
            print(f"Adding reference solver {reference_solver}: it builds the warm start")
            self.add_solvers([reference_solver])

        settings = self.solver_meta['warm_start_settings']
        self.warm_start_settings = {
            'primal_perturbation': settings['primal_perturbation'],
            'dual_perturbation': settings['dual_perturbation'],
            'seed': settings['seed'],
        }
        if warm_start_perturbation is not None:
            self.warm_start_settings['primal_perturbation'] = warm_start_perturbation
            self.warm_start_settings['dual_perturbation'] = warm_start_perturbation
        if warm_start_seed is not None:
            self.warm_start_settings['seed'] = warm_start_seed

        self.nb_problems = 0     # problem counter, offsets the warm-start seed
        self.results = {}        # mode -> {solver name: result of solver.result()}
        self.cold_results = {}   # 'zero' solves of the last problem (also if 'zero' is not logged)
        self.warm_start = None   # WarmStart of the last problem, None if not built
                    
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
            # only used in 'warm' mode, on top of solver_opts / extra_casadi_opts
            warm_solver_opts = self.solver_meta['warm_start_opts'].get(name, {})
            warm_extra_casadi_opts = self.solver_meta['warm_start_extra_casadi_opts'].get(name, {})
            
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
            self.solvers[name].warm_solver_opts = warm_solver_opts
            self.solvers[name].warm_extra_casadi_opts = warm_extra_casadi_opts
            self.solvers[name].warm_start_support = self.solver_meta['warm_start_used'].get(name, 'none')
                
    def add_hpipm_variants(self, modes=['speed', 'robust', 'balance'], 
                           condensing=['none']):
                        #    condensing=['none', 'full', 'partial']):
        hpipm_solvers = []
        for m in modes:
            for c in condensing:
                hpipm_solvers.append(f'hpipm-{m}-{c}')
        self.add_solvers(hpipm_solvers)
        
    def solve(self, opti_generator):
        if self.silent:
            with suppress_output():
                self._solve(opti_generator)
        else:
            self._solve(opti_generator)

    def _solve(self, opti_generator):
        self.results = {}
        self.cold_results = {}
        self.warm_start = None
        problem_counter = self.nb_problems
        self.nb_problems += 1

        # cold solves: all solvers, or only the reference if 'zero' is not benchmarked.
        # The reference's cold solution is the reference for both modes
        cold_names = self.solver_names if 'zero' in self.initial_guesses else [self.reference_solver]
        self.cold_results = self._solve_all(opti_generator, cold_names, 'zero')
        if 'zero' in self.initial_guesses:
            self.results['zero'] = self.cold_results

        if 'warm' not in self.initial_guesses:
            return
        # built outside of all timed regions; per-problem seed, unique across suites
        # with different base seeds (e.g. parallel workers) up to 1e6 problems each
        self.warm_start = build_warm_start(self.cold_results.get(self.reference_solver),
                                           self.warm_start_settings['primal_perturbation'],
                                           self.warm_start_settings['dual_perturbation'],
                                           self.warm_start_settings['seed'] * 1_000_000 + problem_counter)
        if self.warm_start is None:
            print(f"Reference solver {self.reference_solver} failed: no warm start, skipping 'warm' mode")
            return
        self.results['warm'] = self._solve_all(opti_generator, self.solver_names, 'warm', self.warm_start)

    def _solve_all(self, opti_generator, names, mode, warm_start=None):
        results = {}
        for solver_name in names:
            if not self.silent:
                print(f"Solving with {solver_name} ({mode} initial guess)")
            solver_obj = self.solvers[solver_name]
            solver_obj.solve(opti_generator, warm_start)
            results[solver_name] = solver_obj.result()
        return results

    def get_cold_result(self, solver_name):
        """Result of solver_name's 'zero' solve of the last problem (None if not solved)."""
        return self.cold_results.get(solver_name)
            
    def print_summary(self):
        for mode, results in self.results.items():
            data = {
                'solver': self.solver_names,
                'return stats' : [results[n].return_status for n in self.solver_names],
                'number of iterations' : [results[n].nb_iter for n in self.solver_names],            
                'total solver time [us]' : [int(1e6*results[n].t_total) if results[n].t_total else None for n in self.solver_names],
                'total time' : [results[n].t_solver_func_call for n in self.solver_names],
                'algorithm time' : [results[n].t_algorithm for n in self.solver_names],
                'func eval time' : [results[n].t_func_eval for n in self.solver_names],
                'objective value' : [results[n].obj_val for n in self.solver_names],
                'warm start used' : [results[n].warm_start_used for n in self.solver_names],
            }
            
            df = pd.DataFrame(data)
            print(f"\n\n=== initial guess: {mode} ===")
            print(df)
        
    def print_solutions(self):
        for mode, results in self.results.items():
            print(f"=== initial guess: {mode} ===")
            for n in self.solver_names:
                print(f"{n:10}: {np.round(results[n].x_sol, 2)}")
