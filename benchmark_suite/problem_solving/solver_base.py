import numpy as np
from casadi import *
from acados_template import AcadosOcpQpOptions, AcadosOcpQpSolver
import time
from ctypes import Structure, POINTER, byref, c_bool, c_double, c_int, c_size_t, c_void_p
from types import SimpleNamespace

# results of a solve, see SolverBase.reset() and SolverBase.result()
RESULT_FIELDS = ['nb_iter', 't_total', 't_func_eval', 'return_status', 'x_sol', 'lam_g_sol', 'lam_x_sol',
                 't_solver_func_call', 't_algorithm', 'obj_val', 'err_msg', 'solver_stats', 'warm_start_used']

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
        # added to solver_opts / opts_casadi in 'warm' mode only (see
        # 'warm_start_opts' / 'warm_start_extra_casadi_opts' in solver_meta.yaml)
        self.warm_solver_opts = {}
        self.warm_extra_casadi_opts = {}
        # what the solver uses of a warm start: 'none', 'primal', 'dual' or 'primal+dual'
        # (see 'warm_start_used' in solver_meta.yaml)
        self.warm_start_support = 'none'
    
    def reset(self):    
        self.nb_iter = None
        self.t_total = None
        self.t_func_eval = None
        self.return_status = None
        self.x_sol = None
        self.lam_g_sol = None  # CasADi sign convention, see WarmStart
        self.lam_x_sol = None
        self.t_solver_func_call = None
        self.t_algorithm = None
        self.obj_val = None
        self.err_msg = None
        self.solver_stats = None
        self.warm_start_used = 'none'
    
    def result(self):
        """Snapshot of the results of the last solve (the solver object is
        reused for the next solve / initial-guess mode)."""
        return SimpleNamespace(name=self.name, **{f: getattr(self, f) for f in RESULT_FIELDS})
    
    def get_opts(self, warm_start):
        """(solver_opts, casadi_opts) for a solve: the warm-start options are
        only added in 'warm' mode, so 'zero' mode keeps the original options."""
        solver_opts = dict(self.solver_opts)
        casadi_opts = dict(self.opts_casadi)
        if warm_start is not None:
            solver_opts.update(self.warm_solver_opts)
            casadi_opts.update(self.warm_extra_casadi_opts)
            self.warm_start_used = self.warm_start_support
        return solver_opts, casadi_opts
    
    def solve(self, opti_generator, warm_start=None):
        """Solve the problem of opti_generator, from a zero initial guess if
        warm_start is None, else warm-started from warm_start (a WarmStart)."""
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
                
    def solve(self, opti_generator, warm_start=None):
        assert opti_generator.generated
        self.reset()
        opti = opti_generator.opti
        solver_opts, opts_casadi = self.get_opts(warm_start)
        opti.solver(self.name, opts_casadi, solver_opts)
        # Initial guess of the nlpsol call (x0, lam_g0). to_function with no inputs
        # bakes the current set_initial values into opti_f as constants, so they
        # must be set before it. opti.lam_g is the raw nlpsol lam_g (CasADi sign,
        # opti.g order, never sign-flipped, unlike opti.dual). Opti has no simple
        # bounds, so there is no lam_x0. The values persist in opti, so 'zero'
        # resets them explicitly (zero is also Opti's default)
        if warm_start is None:
            opti.set_initial(opti.x, np.zeros(opti.x.numel()))
            opti.set_initial(opti.lam_g, np.zeros(opti.lam_g.numel()))
        else:
            opti.set_initial(opti.x, warm_start.x)
            opti.set_initial(opti.lam_g, warm_start.lam_g)
        opti_f = opti.to_function('opti_f', [], 
                                  [opti.x, 
                                   opti.f,
                                   opti.lam_g], [],
                                  ['x', 'obj', 'lam_g'])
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
        self.lam_g_sol = res['lam_g'].full().flatten()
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
        self._conic_options = None  # option names of the plugin, see drop_unknown_warm_opts
        self._warned_unknown_warm_opts = False
    
    def solve(self, opti_generator, warm_start=None):
        assert opti_generator.generated
        self.reset()
        qp = {
            'x':opti_generator.opti.x, 'f':opti_generator.opti.f, 'g':opti_generator.opti.g
        }
        solver_opts, opts_casadi = self.get_opts(warm_start)
        if warm_start is not None:
            self.drop_unknown_warm_opts(opts_casadi)
        if len(solver_opts) > 0:
            opts_casadi[self.name] = solver_opts
        # opts['printLevel'] = 'none'
        # for option_name, option_value in self.solver_opts.items():
        #     opts[option_name] = option_value
        S = qpsol(self.name, self.name, qp, opts_casadi)
        args = {'lbg': opti_generator.lbg, 'ubg': opti_generator.ubg}
        if warm_start is not None:
            # qpsol has the nlpsol signature and forwards x0 / lam_x0 / lam_g0 to the
            # conic plugin as its x0 / lam_x0 / lam_a0 (CasADi signs, no conversion);
            # whether the plugin uses them: see 'warm_start_used' in solver_meta.yaml.
            # The QP data does not depend on x0 (it is extracted at x = 0)
            args.update(x0=warm_start.x, lam_g0=warm_start.lam_g)
            if warm_start.lam_x is not None:
                args['lam_x0'] = warm_start.lam_x
        try:
            start_time = time.time()
            r = S(**args)        
            stop_time = time.time()
            self.t_solver_func_call = stop_time - start_time
        except Exception as e:
            print(f"Solver {self.name}: FAILED (error: {e})")
            self.err_msg = str(e)
            return
        x_sol = r['x'].full().flatten()
        self.lam_g_sol = r['lam_g'].full().flatten()
        self.lam_x_sol = r['lam_x'].full().flatten()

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
        
    def drop_unknown_warm_opts(self, opts_casadi):
        """Warm-start options the plugin does not have (an image built without
        patches/casadi_warm_start.patch or casadi_piqp_warm_start.patch) make qpsol
        throw: drop them, and log that the warm start is not used. (proxqp's
        warm_start_* options also exist, unused, without the patch: not detectable.)"""
        if self._conic_options is None:
            self._conic_options = set(conic_options(self.name))
        unknown = [k for k in self.warm_extra_casadi_opts if k not in self._conic_options]
        if not unknown:
            return
        for k in unknown:
            del opts_casadi[k]
        self.warm_start_used = 'none'
        if not self._warned_unknown_warm_opts:
            print(f"WARNING: qpsol plugin '{self.name}' has no option(s) {unknown} "
                  f"(image without the warm-start patches?): not warm-started")
            self._warned_unknown_warm_opts = True

class NlpsolSolver(SolverBase):
    def __init__(self, name, solver_opts={}, extra_casadi_opts={}):
        super().__init__(name, solver_opts, extra_casadi_opts)
        
    def solve(self, opti_generator, warm_start=None):
        assert opti_generator.generated
        self.reset()
        qp = {
            'x':opti_generator.opti.x, 'f':opti_generator.opti.f, 'g':opti_generator.opti.g
        }
        opts = {'expand':True}
        solver_opts, _ = self.get_opts(warm_start)
        if len(solver_opts) > 0:
            opts[self.name] = solver_opts
        S = nlpsol(self.name, self.name, qp, opts)
        args = {'lbg': opti_generator.lbg, 'ubg': opti_generator.ubg}
        if warm_start is not None:
            args.update(x0=warm_start.x, lam_g0=warm_start.lam_g)
            if warm_start.lam_x is not None:
                args['lam_x0'] = warm_start.lam_x
        try:
            start_time = time.time()
            r = S(**args)        
            stop_time = time.time()
            self.t_solver_func_call = stop_time - start_time
        except Exception as e:
            print(f"Solver {self.name}: FAILED (error: {e})")
            self.err_msg = str(e)
            return
        x_sol = r['x'].full().flatten()
        self.lam_g_sol = r['lam_g'].full().flatten()
        self.lam_x_sol = r['lam_x'].full().flatten()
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
        
class _BlasfeoDvec(Structure):
    # leading members of struct blasfeo_dvec (identical in blasfeo's HP and
    # REFERENCE builds, blasfeo_common.h); the struct is never indexed by size
    _fields_ = [('mem', c_void_p), ('pa', POINTER(c_double))]

class _HpipmOcpQpSol(Structure):
    # struct d_ocp_qp_sol (hpipm_d_ocp_qp_sol.h), acados' ocp_qp_out
    _fields_ = [('dim', c_void_p), ('ux', c_void_p), ('pi', c_void_p), ('lam', c_void_p),
                ('t', c_void_p), ('misc', c_void_p), ('memsize', c_size_t)]

class AcadosSolver(SolverBase):
    _warned_no_keep_primal_guess = False

    def __init__(self, name, full_name, solver_opts={}, extra_casadi_opts={}):
        super().__init__(name, solver_opts, extra_casadi_opts)
        name_elements = full_name.split('-')
        assert len(name_elements) == 3 # expect name-mode-condensing
        assert name_elements[0] == 'hpipm'
        
        self.condensing = name_elements[2]
        assert self.condensing in ['none', 'partial', 'full']
        
        self.mode = name_elements[1]
        assert self.mode in ['speed', 'robust', 'balance']
        
    def solve(self, opti_generator, warm_start=None):
        assert opti_generator.generated
        self.reset()
        warm_opts, _ = self.get_opts(warm_start)
        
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
            
        # HPIPM warm-start level, 'zero' mode keeps the default (0)
        if 'warm_start' in warm_opts:
            solver_opts.warm_start = warm_opts['warm_start']
            
        solver = AcadosOcpQpSolver(opti_generator.ocp_acados, solver_opts)
        try:
            if warm_start is not None:
                # outside of the timed region
                self.set_initial_iterate(solver, opti_generator, warm_start, warm_opts)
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

    def set_initial_iterate(self, solver, opti_generator, warm_start, warm_opts):
        """Write the warm start into the solver's qp_out before solve().

        AcadosOcpQpSolver has no iterate setter, so ux, pi, lam and t are written
        directly into qp_out (an HPIPM d_ocp_qp_sol: {dim, ux, pi, lam, t, ...},
        each an array of blasfeo_dvec whose data are contiguous, stage-ordered
        buffers; hpipm x_ocp_qp_sol.c). 'initialize_next_xcond_qp_from_qp_out'
        makes the xcond solver condense qp_out into the iterate of the
        (partially / fully) condensed QP before the HPIPM call (one-shot flag,
        acados ocp_qp_xcond_solver.c); without it, qp_out is ignored. HPIPM's
        warm_start level decides what it keeps: 1 the primal, 2 also pi, lam, t
        (lam, t clipped from below at 0.1), 3 everything (lam, t clipped at
        lam0_min, t0_min).

        acados zeroes the primal right before every HPIPM call (QPs in an SQP are
        in delta space); 'keep_primal_guess' (patches/acados_warm_start.patch)
        turns that off. Without the patch only the duals are used. Full
        condensing keeps the primal (controls and x0) and lam/t only (the dense
        QP has no pi); partial condensing with cond_N < N keeps the pi of each
        block's last stage only.
        """
        ws = self.hpipm_warm_start(opti_generator, warm_start)
        N = len(ws['x']) - 1
        # ux of a stage is [u, x] (no slacks)
        ux = [np.concatenate([ws['u'][k], ws['x'][k]]) if k < N else ws['x'][N] for k in range(N + 1)]
        sol = _HpipmOcpQpSol.from_address(solver.c_out)
        for field, values in [('ux', ux), ('pi', ws['pi']), ('lam', ws['lam']), ('t', ws['t'])]:
            data = np.concatenate(values) if len(values) else np.zeros(0)
            if data.size == 0:
                continue
            # pa of stage 0 = start of the contiguous buffer of all stages
            pa = _BlasfeoDvec.from_address(getattr(sol, field)).pa
            np.ctypeslib.as_array(pa, shape=(data.size,))[:] = data

        lib = solver._AcadosOcpQpSolver__acados_lib
        def opts_set(field, value):
            # set after construction, so the hpipm_mode preset does not overwrite it
            lib.ocp_qp_xcond_solver_opts_set(solver.c_config, solver.c_opts, field.encode('utf-8'), byref(value))
        opts_set('initialize_next_xcond_qp_from_qp_out', c_bool(True))
        for field in ['lam0_min', 't0_min']:
            if field in warm_opts:
                opts_set(field, c_double(warm_opts[field]))
        if warm_opts.get('keep_primal_guess', False):
            # an option unknown to an unpatched acados makes HPIPM exit(), so check first
            try:
                lib.ocp_qp_hpipm_has_keep_primal_guess
            except AttributeError:
                if not AcadosSolver._warned_no_keep_primal_guess:
                    print("WARNING: acados lacks 'keep_primal_guess' (patches/acados_warm_start.patch): "
                          "hpipm is warm-started with the duals only")
                    AcadosSolver._warned_no_keep_primal_guess = True
                self.warm_start_used = 'dual'
            else:
                opts_set('keep_primal_guess', c_int(1))

    def hpipm_warm_start(self, opti_generator, warm_start):
        """The warm start in HPIPM's per-stage layout (WarmStart.hpipm_stages);
        the generators here put every constraint in the general rows."""
        qp = opti_generator.ocp_acados
        return warm_start.hpipm_stages(opti_generator.sampler, qp.lg, qp.ug, qp.C, qp.D)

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