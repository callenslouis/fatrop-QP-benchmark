"""
Build-once solvers for MPC loops on a ParametricOcpQp (parametric_ocp_qp.py).

`make_mpc_solver(name, meta, problem, warm)` builds solver `name` once
(options from solver_meta.yaml, as SolverSuite.add_solvers) for the structure
of `problem`; `solver.solve(problem, warm_start)` then solves the problem's
current data (problem.set_data) without rebuilding anything:
  - qpsol solvers: one qpsol on (w, p) -> called with p, lbg, ubg (+ x0, lam_g0)
  - 'opti' / 'nlpsol' solvers (ipopt): one nlpsol on (w, p), as Opti would build it
  - hpipm-* (acados): one AcadosOcpQpSolver; the problem's AcadosOcpQp (bounds
    as box bounds, x0 as equality bounds, see parametric_ocp_qp.py) is
    rewritten into its qp_in before every solve (outside of the timed region)

`warm` selects the options, as the 'zero' / 'warm' modes of SolverSuite: the
warm_start_opts / warm_start_extra_casadi_opts of solver_meta.yaml are added on
top for warm=True. The cold instance is used for the first MPC step, the warm
one for all later steps (with the shifted solution of the previous step).

The wrappers subclass the benchmark_suite solvers to reuse their options, stats
extraction and warm-start conversion; results have the fields of
SolverBase.result() plus lam_g_sol in CasADi convention for every solver (also
hpipm), which shifted_warm_start() needs.
"""

import time

import numpy as np
from casadi import nlpsol, qpsol
from acados_template import AcadosOcpQpOptions, AcadosOcpQpSolver

from benchmark_suite.problem_solving.solver_base import AcadosSolver, QpsolSolver, SolverBase

_WARM = object()  # non-None marker for SolverBase.get_opts: add the warm-mode options


def _qp_dict(problem):
    return {'x': problem.w, 'p': problem.p, 'f': problem.f, 'g': problem.g}


class _MpcMixin:
    """setup() once, solve() per step; t_setup is the build time."""
    t_setup = None

    def _set_warm_mode(self, warm):
        # get_opts sets warm_start_used as a side effect; remember the warm value
        self._warm_start_used_warm = self.warm_start_used if warm else 'none'

    def _start(self, warm_start):
        self.reset()
        self.warm_start_used = self._warm_start_used_warm if warm_start is not None else 'none'

    def close(self):
        """Free native memory (only acados needs it)."""


class MpcQpsolSolver(_MpcMixin, QpsolSolver):
    def setup(self, problem, warm):
        solver_opts, opts = self.get_opts(_WARM if warm else None)
        if warm:
            self.drop_unknown_warm_opts(opts)  # may set warm_start_used = 'none'
        self._set_warm_mode(warm)
        if solver_opts:
            opts[self.name] = solver_opts
        t = time.perf_counter()
        self.S = qpsol(self.name, self.name, _qp_dict(problem), opts)
        self.t_setup = time.perf_counter() - t

    def solve(self, problem, warm_start=None):
        self._start(warm_start)
        args = {'p': problem.p_val, 'lbg': problem.lbg, 'ubg': problem.ubg}
        if warm_start is not None:
            args.update(x0=warm_start.x, lam_g0=warm_start.lam_g)
        try:
            t = time.time()
            r = self.S(**args)
            self.t_solver_func_call = time.time() - t
        except Exception as e:
            print(f"Solver {self.name}: FAILED (error: {e})")
            self.err_msg = str(e)
            return
        self.x_sol = r['x'].full().ravel()
        self.lam_g_sol = r['lam_g'].full().ravel()
        self.lam_x_sol = r['lam_x'].full().ravel()
        stats = self.S.stats()
        self.nb_iter = stats['iter_count']
        try:
            self.t_total = stats['t_wall_preprocessing'] + stats['t_wall_solver'] + stats['t_wall_postprocessing']
        except KeyError:
            print("WARNING: was unable to extract total computation time")
        self.return_status = stats['unified_return_status']
        if self.name in stats and isinstance(stats[self.name], dict):
            self.solver_stats = stats[self.name]
        self.t_algorithm = self.get_algorithm_time(stats)
        self.obj_val = problem.get_obj_val(self.x_sol)
        if self.return_status != 'SOLVER_RET_SUCCESS':
            self.err_msg = self.return_status


class MpcNlpsolSolver(_MpcMixin, SolverBase):
    """'opti' and 'nlpsol' solvers of solver_meta.yaml. opti_stats: report the
    stats like OptiSolver (t_total = t_wall_total, t_func_eval = the callbacks),
    else like NlpsolSolver."""

    def __init__(self, name, solver_opts={}, extra_casadi_opts={}, opti_stats=True):
        super().__init__(name, solver_opts, extra_casadi_opts)
        self.opti_stats = opti_stats

    def setup(self, problem, warm):
        solver_opts, opts = self.get_opts(_WARM if warm else None)
        self._set_warm_mode(warm)
        if solver_opts:
            opts[self.name] = solver_opts
        t = time.perf_counter()
        self.S = nlpsol(self.name, self.name, _qp_dict(problem), opts)
        self.t_setup = time.perf_counter() - t

    def solve(self, problem, warm_start=None):
        self._start(warm_start)
        args = {'p': problem.p_val, 'lbg': problem.lbg, 'ubg': problem.ubg}
        if warm_start is not None:
            args.update(x0=warm_start.x, lam_g0=warm_start.lam_g)
        else:
            args.update(x0=np.zeros(problem.n_w), lam_g0=np.zeros(problem.n_g))
        try:
            t = time.time()
            r = self.S(**args)
            self.t_solver_func_call = time.time() - t
        except Exception as e:
            print(f"Solver {self.name}: FAILED (error: {e})")
            self.err_msg = str(e)
            return
        self.x_sol = r['x'].full().ravel()
        self.lam_g_sol = r['lam_g'].full().ravel()
        self.lam_x_sol = r['lam_x'].full().ravel()
        stats = self.S.stats()
        self.nb_iter = stats['iter_count']
        if self.opti_stats:
            self.t_total = stats['t_wall_total']
            self.t_func_eval = np.sum([v for k, v in stats.items() if 't_wall_' in k and 'total' not in k])
        else:
            try:
                self.t_total = stats['t_wall_preprocessing'] + stats['t_wall_solver'] + stats['t_wall_postprocessing']
            except KeyError:
                self.t_total = None
        self.return_status = stats['unified_return_status']
        if self.name in stats and isinstance(stats[self.name], dict):
            self.solver_stats = stats[self.name]
        self.t_algorithm = self.get_algorithm_time(stats)
        self.obj_val = problem.get_obj_val(self.x_sol)
        if self.return_status != 'SOLVER_RET_SUCCESS':
            if self.solver_stats is not None and 'return_flag' in self.solver_stats:
                self.err_msg = self.solver_stats['return_flag']
            else:
                self.err_msg = self.return_status


class MpcAcadosSolver(_MpcMixin, AcadosSolver):
    solver = None

    def setup(self, problem, warm):
        warm_opts, _ = self.get_opts(_WARM if warm else None)
        self._set_warm_mode(warm)
        self._warm_opts = warm_opts
        opts = AcadosOcpQpOptions()
        opts.hpipm_mode = self.mode.upper()
        N = problem.N
        if self.condensing == 'partial':
            opts.qp_solver = 'PARTIAL_CONDENSING_HPIPM'
            opts.qp_solver_cond_N = int(N / 2)
        elif self.condensing == 'full':
            opts.qp_solver = 'FULL_CONDENSING_HPIPM'
        else:  # 'none'
            opts.qp_solver = 'PARTIAL_CONDENSING_HPIPM'
            opts.qp_solver_cond_N = N
        if 'tolerance' in self.solver_opts:
            tol = self.solver_opts['tolerance']
            opts.tol_stat = opts.tol_eq = opts.tol_ineq = opts.tol_comp = tol
        if 'max_iter' in self.solver_opts:
            opts.qp_solver_iter_max = opts.iter_max = self.solver_opts['max_iter']
        if 'warm_start' in warm_opts:
            opts.warm_start = warm_opts['warm_start']
        t = time.perf_counter()
        # keeps a reference to problem.ocp_acados, which set_data() updates in place
        self.solver = AcadosOcpQpSolver(problem.ocp_acados, opts)
        self.t_setup = time.perf_counter() - t
        self._problem = problem

    def solve(self, problem, warm_start=None):
        assert problem is self._problem, "an acados solver is tied to the problem it was built for"
        self._start(warm_start)
        try:
            self.solver._set_initial_qp_data_in_c()  # the current data -> qp_in
            if warm_start is not None:
                self.set_initial_iterate(self.solver, problem, warm_start, self._warm_opts)
            t = time.time()
            status = self.solver.solve()
            self.t_solver_func_call = time.time() - t
        except Exception as e:
            print(f"Acados Solver failed! (error: {e})")
            self.err_msg = str(e)
            return
        self.return_status = self.status_to_casadi_status(status)
        self.nb_iter = self.solver.get_stats('iter')
        self.t_total = self.solver.get_stats('time_tot')
        self.t_algorithm = self.t_total
        it = self.solver.get_iterate()
        self.x_sol = self.assemble_solution_vector(it.x, it.u)
        self.lam_g_sol = self._casadi_lam_g(problem)
        self.obj_val = problem.get_obj_val(self.x_sol)
        if self.return_status != 'SOLVER_RET_SUCCESS':
            self.err_msg = self.return_status

    def hpipm_warm_start(self, problem, warm_start):
        """WarmStart.hpipm_stages on the rows in problem.rows order (all as general
        rows, problem.acados_rows), then lam / t reordered into HPIPM's layout
        [lower; upper] of [box bounds; general rows] (problem.hpipm_pos)."""
        rv = problem.acados_rows
        ws = warm_start.hpipm_stages(problem.sampler, rv.lg, rv.ug, rv.C, rv.D)
        for field in ('lam', 't'):
            for k, v in enumerate(ws[field]):
                n = len(problem.rows[k])
                out = np.empty(2 * n)
                out[problem.hpipm_pos[k]] = v[:n]
                out[n + problem.hpipm_pos[k]] = v[n:]
                ws[field][k] = out
        return ws

    def _casadi_lam_g(self, problem):
        """HPIPM multipliers -> CasADi lam_g (inverse of WarmStart.hpipm_stages):
        lam_dyn = -pi, a row's signed multiplier = lam_upper - lam_lower (lam per
        stage is [lower; upper] of [box bounds; general rows], problem.hpipm_pos,
        no slacks)."""
        parts = []
        for k in range(problem.N + 1):
            if k < problem.N:
                parts.append(-self.solver.get(k, 'pi'))
            n = len(problem.rows[k])
            lam = self.solver.get(k, 'lam', unique_duals=False)
            pos = problem.hpipm_pos[k]
            parts.append(lam[n + pos] - lam[pos])
        return np.concatenate(parts)

    def close(self):
        if self.solver is not None:
            self.free_acados_solver(self.solver)
            self.solver = None


def make_mpc_solver(name, meta, problem, warm):
    """Solver `name` (a solver_meta.yaml name) built for problem's structure."""
    interface = meta['casadi_interface_type'].get(name, meta['casadi_interface_type']['default'])
    plugin = meta['casadi_plugin_name'].get(name, name)
    solver_opts = meta['solver_opts'].get(name, {})
    extra = meta['extra_casadi_opts'].get(name, {})
    if interface == 'qpsol':
        s = MpcQpsolSolver(plugin, solver_opts, extra)
    elif interface == 'acados':
        s = MpcAcadosSolver(plugin, name, solver_opts, extra)
    elif interface in ('opti', 'nlpsol'):
        s = MpcNlpsolSolver(plugin, solver_opts, extra, opti_stats=interface == 'opti')
    else:
        raise ValueError(f"{name}: unknown interface type {interface}")
    s.algorithm_time_stats = meta.get('algorithm_time_stats', {}).get(plugin)
    s.warm_solver_opts = meta['warm_start_opts'].get(name, {})
    s.warm_extra_casadi_opts = meta['warm_start_extra_casadi_opts'].get(name, {})
    s.warm_start_support = meta['warm_start_used'].get(name, 'none')
    s.setup(problem, warm)
    return s
