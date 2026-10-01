import numpy as np
from casadi import *
from acados_template import AcadosOcpQpOptions, AcadosOcpQpSolver
import time
from ctypes import c_void_p

class SolverBase:
    def __init__(self, name, solver_opts={}, extra_casadi_opts={}):
        self.name = name
        self.opts_casadi = {
            'expand':True,
            'error_on_fail':False
        }
        for n, v in extra_casadi_opts.items():
            self.opts_casadi[n] = v
        self.solver_opts = solver_opts
        # dotted paths into the solver stats whose sum is the solver's own
        # algorithm time (see 'algorithm_time_stats' in solver_meta.yaml)
        self.algorithm_time_stats = None
    
    def reset(self):    
        self.nb_iter = None
        self.t_total = None
        self.t_func_eval = None
        self.return_status = None
        self.x_sol = None
        self.t_solver_func_call = None
        self.t_algorithm = None
        self.obj_val = None
        self.err_msg = None
        self.solver_stats = None
    
    def solve(self, opti_generator):
        raise NotImplementedError("This function must be implemented by a specific solver class")
    
    def get_algorithm_time(self, stats):
        """Sum the stats entries listed in self.algorithm_time_stats, e.g.
        'fatrop.time_total' -> stats['fatrop']['time_total']. Returns None if
        no entries are configured or one of them is missing."""
        if not self.algorithm_time_stats:
            return None
        total = 0.0
        for path in self.algorithm_time_stats:
            value = stats
            for key in path.split('.'):
                if not isinstance(value, dict) or key not in value:
                    print(f"WARNING: solver {self.name} has no stats entry '{path}'")
                    return None
                value = value[key]
            total += value
        return total
    
class OptiSolver(SolverBase):
    def __init__(self, name, solver_opts={}, extra_casadi_opts={}):
        super().__init__(name, solver_opts, extra_casadi_opts)
                
    def solve(self, opti_generator):
        assert opti_generator.generated
        self.reset()
        opti_generator.opti.solver(self.name, self.opts_casadi, self.solver_opts)
        opti_f = opti_generator.opti.to_function('opti_f', [], 
                                                 [opti_generator.opti.x, 
                                                  opti_generator.opti.f], [],
                                                 ['x', 'obj'])
        try:
            start_time = time.time()
            res = opti_f()
            x_sol = res['x'].full().flatten()
            obj_val = res['obj'].full().flatten()[0]
            stop_time = time.time()
            self.t_solver_func_call = stop_time - start_time
        except Exception as e:
            print(f"Solver {self.name}: FAILED (error: {e})")
            self.err_msg = str(e)
            return     
        # stats = sol.stats()
        stats = opti_f.stats()
        # print(stats.keys())
        # print(stats['return_status'])
        self.nb_iter = stats['iter_count']
        self.t_total = stats['t_wall_total']
        self.t_func_eval = np.sum([stats[k] for k in stats.keys() if 't_wall_' in k and 'total' not in k])
        self.return_status = stats['unified_return_status']
        # some plugins (e.g. fatrop) nest their own sub-timings/counters
        # under a dict keyed by the plugin name
        if self.name in stats and isinstance(stats[self.name], dict):
            self.solver_stats = stats[self.name]
        self.t_algorithm = self.get_algorithm_time(stats)
        if self.return_status != 'SOLVER_RET_SUCCESS' and self.err_msg is None:
            if self.solver_stats is not None and 'return_flag' in self.solver_stats:
                self.err_msg = self.solver_stats['return_flag']
            else:
                self.err_msg = self.return_status
        # self.x_sol = sol.value(opti_generator.opti.x)
        # self.obj_val = sol.value(opti_generator.opti.f)
        self.x_sol = x_sol
        self.obj_val = obj_val
        
class QpsolSolver(SolverBase):
    def __init__(self, name, solver_opts={}, extra_casadi_opts={}):
        super().__init__(name, solver_opts, extra_casadi_opts)
    
    def solve(self, opti_generator):
        assert opti_generator.generated
        self.reset()
        qp = {
            'x':opti_generator.opti.x, 'f':opti_generator.opti.f, 'g':opti_generator.opti.g
        }
        if len(self.solver_opts) > 0:
            self.opts_casadi[self.name] = self.solver_opts
        # opts['printLevel'] = 'none'
        # for option_name, option_value in self.solver_opts.items():
        #     opts[option_name] = option_value
        S = qpsol(self.name, self.name, qp, self.opts_casadi)
        try:
            start_time = time.time()
            r = S(lbg=opti_generator.lbg, ubg=opti_generator.ubg)        
            stop_time = time.time()
            self.t_solver_func_call = stop_time - start_time
        except Exception as e:
            print(f"Solver {self.name}: FAILED (error: {e})")
            self.err_msg = str(e)
            return
        x_sol = r['x'].full().flatten()

        stats = S.stats()
        self.nb_iter = stats['iter_count']
        try:
            self.t_total = stats['t_wall_preprocessing'] + stats['t_wall_solver'] + stats['t_wall_postprocessing']
        except:
            print(f"WARNING: was unable to extract total computation time")
            self.t_total = None
        self.t_func_eval = None
        self.return_status = stats['unified_return_status']
        # plugin-specific stats (e.g. the solver's own timers), keyed by plugin name
        if self.name in stats and isinstance(stats[self.name], dict):
            self.solver_stats = stats[self.name]
        self.t_algorithm = self.get_algorithm_time(stats)
        self.x_sol = x_sol
        self.obj_val = opti_generator.get_obj_val(self.x_sol)
        
        if self.return_status != 'SOLVER_RET_SUCCESS' and self.err_msg is None:
            self.err_msg = self.return_status
        
class NlpsolSolver(SolverBase):
    def __init__(self, name, solver_opts={}, extra_casadi_opts={}):
        super().__init__(name, solver_opts, extra_casadi_opts)
        
    def solve(self, opti_generator):
        assert opti_generator.generated
        self.reset()
        qp = {
            'x':opti_generator.opti.x, 'f':opti_generator.opti.f, 'g':opti_generator.opti.g
        }
        opts = {'expand':True}
        if len(self.solver_opts) > 0:
            opts[self.name] = self.solver_opts
        S = nlpsol(self.name, self.name, qp, opts)
        try:
            start_time = time.time()
            r = S(lbg=opti_generator.lbg, ubg=opti_generator.ubg)        
            stop_time = time.time()
            self.t_solver_func_call = stop_time - start_time
        except Exception as e:
            print(f"Solver {self.name}: FAILED (error: {e})")
            self.err_msg = str(e)
            return
        x_sol = r['x'].full().flatten()
        self.x_sol = x_sol
        self.obj_val = opti_generator.get_obj_val(self.x_sol)

        stats = S.stats()
        self.nb_iter = stats['iter_count']
        try:
            self.t_total = stats['t_wall_preprocessing'] + stats['t_wall_solver'] + stats['t_wall_postprocessing']
        except:
            self.t_total = None
        self.t_func_eval = None
        self.return_status = stats['unified_return_status']
        self.t_algorithm = self.get_algorithm_time(stats)
        
        if self.return_status != 'SOLVER_RET_SUCCESS' and self.err_msg is None:
            self.err_msg = self.return_status
        
class AcadosSolver(SolverBase):
    def __init__(self, name, full_name, solver_opts={}, extra_casadi_opts={}):
        super().__init__(name, solver_opts, extra_casadi_opts)
        name_elements = full_name.split('-')
        assert len(name_elements) == 3 # expect name-mode-condensing
        assert name_elements[0] == 'hpipm'
        
        self.condensing = name_elements[2]
        assert self.condensing in ['none', 'partial', 'full']
        
        self.mode = name_elements[1]
        assert self.mode in ['speed', 'robust', 'balance']
        
    def solve(self, opti_generator):
        assert opti_generator.generated
        self.reset()
        
        solver_opts = AcadosOcpQpOptions()

        # set hpipm mode
        match self.mode:
            case 'speed':
                solver_opts.hpipm_mode = 'SPEED'
            case 'robust':
                solver_opts.hpipm_mode = 'ROBUST'
            case 'balance':
                solver_opts.hpipm_mode = 'BALANCE'
            
        # set condensing mode
        match self.condensing:
            case 'partial':
                solver_opts.qp_solver = 'PARTIAL_CONDENSING_HPIPM'
                solver_opts.qp_solver_cond_N = int(opti_generator.sampler.N/2)
            case 'full':
                solver_opts.qp_solver = 'FULL_CONDENSING_HPIPM'
            case 'none':
                solver_opts.qp_solver = 'PARTIAL_CONDENSING_HPIPM'
                solver_opts.qp_solver_cond_N = opti_generator.sampler.N
            case _:
                print("Warning: condensing mode not properly set")
                
        # set tolerance: all four HPIPM tolerances, otherwise eq/ineq/comp keep the
        # acados default (1e-6) and HPIPM solves to a tighter tolerance than the other solvers
        if 'tolerance' in self.solver_opts:
            solver_opts.tol_stat = self.solver_opts['tolerance']
            solver_opts.tol_eq = self.solver_opts['tolerance']
            solver_opts.tol_ineq = self.solver_opts['tolerance']
            solver_opts.tol_comp = self.solver_opts['tolerance']
            
        # set max iter
        if 'max_iter' in self.solver_opts:
            solver_opts.qp_solver_iter_max = self.solver_opts['max_iter']
            solver_opts.iter_max = self.solver_opts['max_iter']
            
        solver = AcadosOcpQpSolver(opti_generator.ocp_acados, solver_opts)
        try:
            start_time = time.time()
            status = solver.solve()
            stop_time = time.time()
            self.t_solver_func_call = stop_time - start_time
            self.return_status = self.status_to_casadi_status(status)
            self.nb_iter = solver.get_stats("iter")
            self.t_total = solver.get_stats("time_tot")
            # condensing + HPIPM + expansion, timed inside acados
            self.t_algorithm = self.t_total
            self.x_sol = self.assemble_solution_vector(solver.get_iterate().x,
                                                       solver.get_iterate().u)
            self.obj_val = opti_generator.get_obj_val(self.x_sol)
                        
            if self.return_status != 'SOLVER_RET_SUCCESS' and self.err_msg is None:
                self.err_msg = self.return_status
        except Exception as e:
            print(f"Acados Solver failed! (error: {e})")
            self.err_msg = str(e)
        finally:
            self.free_acados_solver(solver)

    @staticmethod
    def free_acados_solver(solver):
        """AcadosOcpQpSolver has no destructor: without this, every instance
        leaks its C config/dims/opts/solver memory/qp_in/qp_out (several
        hundred KB to MBs, i.e. GBs over a benchmark run). The solver object
        must not be used afterwards."""
        lib = solver._AcadosOcpQpSolver__acados_lib
        for fn, ptr in [('ocp_qp_solver_destroy', solver.c_solver),
                        ('ocp_qp_in_free', solver.c_in),
                        ('ocp_qp_out_free', solver.c_out),
                        ('ocp_qp_xcond_solver_opts_free', solver.c_opts),
                        ('ocp_qp_xcond_solver_dims_free', solver.c_dims),
                        ('ocp_qp_xcond_solver_config_free', solver.c_config)]:
            f = getattr(lib, fn)
            f.argtypes = [c_void_p]  # 64-bit pointers, not ctypes' default int
            f.restype = None
            f(ptr)
        solver.c_solver = solver.c_in = solver.c_out = None
        solver.c_opts = solver.c_dims = solver.c_config = None

    def assemble_solution_vector(self, x, u):
        result = np.array([])
        for i in range(len(x)):
            result = np.append(result, np.array(x[i]))
            if i < len(u):
                result = np.append(result, np.array(u[i]))
        return result
    
    def status_to_casadi_status(self, status):
        match status:
            case 0:
                return 'SOLVER_RET_SUCCESS'
            case 2: # max iter
                return 'SOLVER_RET_LIMITED'
            case 6: # unbounded
                return 'SOLVER_RET_INFEASIBLE'
            case 9: # infeasible
                return 'SOLVER_RET_INFEASIBLE'
            case -1:
                return 'SOLVER_RET_UNKNOWN'
            case _:
                return self.get_acados_status_string(status)
        
    def get_acados_status_string(self, status):
        match status:
            case -1: 
                return "ACADOS_UNKNOWN"
            case 0: 
                return "ACADOS_SUCCESS"
            case 1: 
                return "ACADOS_NAN_DETECTED"
            case 2: 
                return "ACADOS_MAXITER"
            case 3: 
                return "ACADOS_MINSTEP"
            case 4: 
                return "ACADOS_QP_FAILURE"
            case 5: 
                return "ACADOS_READY"
            case 6: 
                return "ACADOS_UNBOUNDED"
            case 7: 
                return "ACADOS_TIMEOUT"
            case 8: 
                return "ACADOS_QPSCALING_BOUNDS_NOT_SATISFIED"
            case 9: 
                return "ACADOS_INFEASIBLE"
        
        return None
                
    
# class FatropSolver(OptiSolver):
#     def __init__(self):
#         super().__init__("fatrop")
        
# class FatropQPSolver(OptiSolver):
#     def __init__(self):
#         super().__init__("fatrop", {'qp':True})
        
# class QPoasesSolver(QpsolSolver):
#     def __init__(self):
#         super().__init__("qpoases")
        
# class OSQPSolver(QpsolSolver):
#     def __init__(self):
#         super().__init__("osqp")
        
# class DAQPSolver(QpsolSolver):
#     def __init__(self):
#         super().__init__("daqp")
        
# class HPIPMSolver(QpsolSolver):
#     def __init__(self):
#         super().__init__("hpipm")
    
# class ClarabelSolver(QpsolSolver):
#     def __init__(self):
#         super().__init__("clarabel")