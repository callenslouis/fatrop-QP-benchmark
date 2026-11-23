"""
Generic stage-wise OCP-QP generator for the existing benchmark infrastructure.

`OcpQpData` holds one OCP-structured QP in the DAOCP / HPIPM form

    min  sum_{k<N} 0.5 [x;u]' [[Q_k, S_k'], [S_k, R_k]] [x;u] + q_k' x + r_k' u
         + 0.5 x_N' Q_N x_N + q_N' x_N
    s.t. x_{k+1} = A_k x_k + B_k u_k + b_k            k = 0..N-1
         x_0 = x0 (given)
         lbx_k <= x_k <= ubx_k                        k = 1..N
         lbu_k <= u_k <= ubu_k                        k = 0..N-1
         lg_k <= C_k x_k + D_k u_k <= ug_k            k = 0..N (no D_N)

(S_k is nu x nx, as in HPIPM / acados; infinite bounds mean "no bound").

`OcpQpGenerator.generate(data)` turns it into a CasADi Opti problem and a
sampler-like namespace, following the conventions of `OptiGenerator` and
`HangingChainQPGenerator` (benchmark_suite/problem_generation), so that
`SolverSuite`, `Logger`, `WarmStart` and `AcadosSolver` can consume it as is:

  - variables in the order x0, u0, x1, u1, ..., xN (one Opti variable each)
  - opti.g per stage k < N: [dynamics (nx[k+1] rows), equalities (ng_eq[k]),
    inequalities (ng_ineq[k])], then the terminal [equalities, inequalities]
  - x0 is fixed by the first nx[0] equality rows of stage 0, [I 0] w_0 = x0
  - every bound / general row with lb == ub is an equality, the rest are
    inequalities; box bounds become selection rows (Opti has no simple bounds)
  - sampler fields: N, nx, nu, ng_eq, ng_ineq, fixed_size, dynamics_matrix
    ([A B] on w = [x; u]), dynamics_vector, eq_constr_matrix, eq_constr_vec,
    ineq_constr_matrix, lb, ub, quadratic_cost, linear_cost (columns)

`generate_acados()` builds the equivalent AcadosOcpQp (all constraints general
rows [equalities; inequalities] per stage, no box bounds, no slacks), the form
`WarmStart.hpipm_stages` expects. Infinite bounds are masked out with
lg_mask / ug_mask; their value is replaced by -+ACADOS_INFTY (acados' own
convention for "no bound"), which keeps lg <= ug and only enters the slack t of
the HPIPM warm start (masked rows have no effect on the solution).
"""

from dataclasses import dataclass, replace
from types import SimpleNamespace

import numpy as np
import casadi as ca

ACADOS_INFTY = 1e10  # value acados uses for unbounded constraints


def _vec(v, n, fill):
    """1-D float array of length n; None -> filled with `fill`."""
    if v is None:
        return np.full(n, fill, dtype=float)
    v = np.asarray(v, dtype=float).reshape(-1)
    assert v.size == n, f"expected a vector of length {n}, got {v.size}"
    return v


def _mat(M, rows, cols, name):
    M = np.asarray(M, dtype=float)
    if M.ndim == 1 and M.size == 0:
        M = M.reshape(rows, cols)
    assert M.shape == (rows, cols), f"{name}: expected shape {(rows, cols)}, got {M.shape}"
    return M


def _per_stage(value, n_stages, name):
    """A per-stage list of length n_stages, or None."""
    if value is None:
        return None
    assert isinstance(value, (list, tuple)), f"{name} must be a list (one entry per stage)"
    assert len(value) == n_stages, f"{name}: expected {n_stages} stages, got {len(value)}"
    return list(value)


@dataclass
class OcpQpData:
    """One OCP-structured QP (see the module docstring). Per-stage lists:
    A, B, b, R, r, S, lbu, ubu: N entries (stages 0..N-1)
    Q, q, C, lg, ug:            N+1 entries (stages 0..N)
    D:                          N+1 entries, D[N] must be None (or have 0 columns)
    lbx, ubx:                   N+1 entries, entry 0 must be None (x0 is fixed)
    Optional lists may be None (zero / unbounded / no rows); inside a list an
    entry may be None as well."""
    A: list
    B: list
    Q: list
    R: list
    x0: np.ndarray
    b: list = None
    S: list = None
    q: list = None
    r: list = None
    lbx: list = None
    ubx: list = None
    lbu: list = None
    ubu: list = None
    C: list = None
    D: list = None
    lg: list = None
    ug: list = None
    name: str = 'ocp_qp'

    @property
    def N(self):
        return len(self.A)

    def validated(self):
        """Copy with every optional entry filled in (float arrays of the right
        shape) and the data checked: shapes, symmetric Q/R, lb <= ub."""
        N = self.N
        assert N >= 1, "need a horizon N >= 1"
        A = _per_stage(self.A, N, 'A')
        B = _per_stage(self.B, N, 'B')
        nx = [np.asarray(A[0]).shape[1]] + [np.asarray(A[k]).shape[0] for k in range(N)]
        nu = [np.asarray(B[k]).shape[1] for k in range(N)] + [0]
        for k in range(N):
            assert nu[k] > 0, f"stage {k} has no controls"
        A = [_mat(A[k], nx[k + 1], nx[k], f'A[{k}]') for k in range(N)]
        B = [_mat(B[k], nx[k + 1], nu[k], f'B[{k}]') for k in range(N)]

        def opt(field, n_stages):
            v = _per_stage(getattr(self, field), n_stages, field)
            return [None] * n_stages if v is None else v

        b = [_vec(v, nx[k + 1], 0.0) for k, v in enumerate(opt('b', N))]
        Q = [_mat(v, nx[k], nx[k], f'Q[{k}]') for k, v in enumerate(_per_stage(self.Q, N + 1, 'Q'))]
        R = [_mat(v, nu[k], nu[k], f'R[{k}]') for k, v in enumerate(_per_stage(self.R, N, 'R'))]
        S = [np.zeros((nu[k], nx[k])) if v is None else _mat(v, nu[k], nx[k], f'S[{k}]')
             for k, v in enumerate(opt('S', N))]
        q = [_vec(v, nx[k], 0.0) for k, v in enumerate(opt('q', N + 1))]
        r = [_vec(v, nu[k], 0.0) for k, v in enumerate(opt('r', N))]
        for k in range(N + 1):
            assert np.allclose(Q[k], Q[k].T, rtol=0, atol=1e-12 * max(1.0, np.abs(Q[k]).max(initial=0))), \
                f"Q[{k}] is not symmetric"
        for k in range(N):
            assert np.allclose(R[k], R[k].T, rtol=0, atol=1e-12 * max(1.0, np.abs(R[k]).max(initial=0))), \
                f"R[{k}] is not symmetric"

        lbx, ubx = opt('lbx', N + 1), opt('ubx', N + 1)
        assert lbx[0] is None and ubx[0] is None, "x0 is fixed: lbx[0] / ubx[0] must be None"
        lbx = [None] + [_vec(lbx[k], nx[k], -np.inf) for k in range(1, N + 1)]
        ubx = [None] + [_vec(ubx[k], nx[k], np.inf) for k in range(1, N + 1)]
        lbu = [_vec(v, nu[k], -np.inf) for k, v in enumerate(opt('lbu', N))]
        ubu = [_vec(v, nu[k], np.inf) for k, v in enumerate(opt('ubu', N))]

        Cl, Dl, lgl, ugl = opt('C', N + 1), opt('D', N + 1), opt('lg', N + 1), opt('ug', N + 1)
        C, D, lg, ug = [], [], [], []
        for k in range(N + 1):
            if Cl[k] is None and Dl[k] is None:
                ng = 0 if lgl[k] is None and ugl[k] is None else \
                    np.asarray(lgl[k] if lgl[k] is not None else ugl[k]).size
                assert ng == 0, f"stage {k}: bounds given without C / D"
            else:
                ng = np.asarray(Cl[k] if Cl[k] is not None else Dl[k]).shape[0]
            if k == N:
                assert Dl[N] is None or np.asarray(Dl[N]).size == 0, "D[N] must be None (no terminal controls)"
            C.append(np.zeros((ng, nx[k])) if Cl[k] is None else _mat(Cl[k], ng, nx[k], f'C[{k}]'))
            D.append(np.zeros((ng, nu[k])) if (Dl[k] is None or k == N) else _mat(Dl[k], ng, nu[k], f'D[{k}]'))
            lg.append(_vec(lgl[k], ng, -np.inf))
            ug.append(_vec(ugl[k], ng, np.inf))

        x0 = _vec(self.x0, nx[0], np.nan)
        for name, lo, hi in [('x', lbx[1:], ubx[1:]), ('u', lbu, ubu), ('g', lg, ug)]:
            for k, (l, u) in enumerate(zip(lo, hi)):
                assert not np.any(np.isnan(l)) and not np.any(np.isnan(u)), f"NaN bound in {name} stage {k}"
                assert np.all(l <= u), f"infeasible bounds (lb > ub) in {name} stage {k}"
        for name, arrs in [('A', A), ('B', B), ('b', b), ('Q', Q), ('R', R), ('S', S), ('q', q),
                           ('r', r), ('C', C), ('D', D), ('x0', [x0])]:
            for k, a in enumerate(arrs):
                assert np.all(np.isfinite(a)), f"non-finite entry in {name}[{k}]"

        return replace(self, A=A, B=B, b=b, Q=Q, R=R, S=S, q=q, r=r, x0=x0,
                       lbx=lbx, ubx=ubx, lbu=lbu, ubu=ubu, C=C, D=D, lg=lg, ug=ug)


class OcpQpGenerator:
    """Duck-types OptiGenerator for SolverSuite / Logger (see module docstring).

    sparse:    pass the QP matrices to CasADi as sparse constants (structural
               zeros removed), so sparse solvers see the problem's real sparsity
    inf_bound: if not None, infinite bounds are replaced by +-inf_bound, for
               solvers that turn out not to handle inf (it must exceed every
               finite bound, which is asserted)
    """

    def __init__(self, sparse=True, inf_bound=None):
        self.sparse = sparse
        self.inf_bound = inf_bound
        self.generated = False
        self.data = None

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    def _dm(self, M):
        M = ca.DM(np.asarray(M, dtype=float))
        return ca.sparsify(M) if self.sparse else M

    def _stage_rows(self, d, k):
        """Constraint rows of stage k on w_k = [x_k; u_k], split into
        (M_eq, e, M_ineq, lb, ub). Order: x0 rows (k = 0), state bounds, input
        bounds, general rows; then stably split on lb == ub."""
        nx_k = d.A[0].shape[1] if k == 0 else d.A[k - 1].shape[0]
        nu_k = d.B[k].shape[1] if k < d.N else 0
        nw = nx_k + nu_k
        M_rows, lo, hi = [], [], []
        if k == 0:
            M_rows.append(np.hstack([np.eye(nx_k), np.zeros((nx_k, nu_k))]))
            lo.append(d.x0)
            hi.append(d.x0)
        else:
            keep = np.isfinite(d.lbx[k]) | np.isfinite(d.ubx[k])
            M_rows.append(np.hstack([np.eye(nx_k)[keep], np.zeros((int(keep.sum()), nu_k))]))
            lo.append(d.lbx[k][keep])
            hi.append(d.ubx[k][keep])
        if k < d.N:
            keep = np.isfinite(d.lbu[k]) | np.isfinite(d.ubu[k])
            M_rows.append(np.hstack([np.zeros((int(keep.sum()), nx_k)), np.eye(nu_k)[keep]]))
            lo.append(d.lbu[k][keep])
            hi.append(d.ubu[k][keep])
        keep = np.isfinite(d.lg[k]) | np.isfinite(d.ug[k])
        CD = np.hstack([d.C[k], d.D[k]]) if k < d.N else d.C[k]
        M_rows.append(CD[keep])
        lo.append(d.lg[k][keep])
        hi.append(d.ug[k][keep])

        M = np.vstack(M_rows).reshape(-1, nw)
        lo = np.concatenate(lo)
        hi = np.concatenate(hi)
        if self.inf_bound is not None:
            # only the infinite entries; finite bounds (incl. x0) stay as they are
            assert np.all(np.abs(lo[np.isfinite(lo)]) < self.inf_bound) and \
                np.all(np.abs(hi[np.isfinite(hi)]) < self.inf_bound), \
                f"inf_bound {self.inf_bound} does not exceed all finite bounds of stage {k}"
            lo = np.where(np.isfinite(lo), lo, -self.inf_bound)
            hi = np.where(np.isfinite(hi), hi, self.inf_bound)
        is_eq = lo == hi
        return M[is_eq], lo[is_eq], M[~is_eq], lo[~is_eq], hi[~is_eq]

    # ------------------------------------------------------------------
    # problem generation
    # ------------------------------------------------------------------
    def generate(self, data: OcpQpData):
        d = data.validated()
        self.data = d
        N = d.N
        self.N = N
        nx = np.array([d.A[0].shape[1]] + [d.A[k].shape[0] for k in range(N)], dtype=np.int64)
        nu = np.array([d.B[k].shape[1] for k in range(N)] + [0], dtype=np.int64)

        # sampler-like namespace (Logger, AcadosSolver, WarmStart)
        s = SimpleNamespace()
        s.N = N
        s.nx = nx
        s.nu = nu
        s.fixed_size = True
        s.dynamics_matrix = [np.hstack([d.A[k], d.B[k]]) for k in range(N)]
        s.dynamics_vector = [d.b[k].copy() for k in range(N)]
        s.eq_constr_matrix, s.eq_constr_vec = [], []
        s.ineq_constr_matrix, s.lb, s.ub = [], [], []
        s.quadratic_cost, s.linear_cost = [], []
        for k in range(N + 1):
            M_eq, e, M_in, lb, ub = self._stage_rows(d, k)
            s.eq_constr_matrix.append(M_eq)
            s.eq_constr_vec.append(e.reshape(-1, 1))
            s.ineq_constr_matrix.append(M_in)
            s.lb.append(lb.reshape(-1, 1))
            s.ub.append(ub.reshape(-1, 1))
            if k < N:
                H = np.block([[d.Q[k], d.S[k].T], [d.S[k], d.R[k]]])
                h = np.concatenate([d.q[k], d.r[k]])
            else:
                H = d.Q[N]
                h = d.q[N]
            s.quadratic_cost.append(H)
            s.linear_cost.append(h.reshape(-1, 1))
        s.ng_eq = np.array([m.shape[0] for m in s.eq_constr_matrix], dtype=np.int64)
        s.ng_ineq = np.array([m.shape[0] for m in s.ineq_constr_matrix], dtype=np.int64)
        self.sampler = s

        # Opti problem, constraints added in the opti.g order of the module docstring
        opti = ca.Opti()
        xx, uu, ww = [], [], []
        for k in range(N):
            xx.append(opti.variable(int(nx[k])))
            uu.append(opti.variable(int(nu[k])))
            ww.append(ca.vertcat(xx[k], uu[k]))
        xx.append(opti.variable(int(nx[N])))
        ww.append(xx[N])

        lbg, ubg = [], []
        obj = 0
        for k in range(N + 1):
            if k < N:
                # g = x_{k+1} - ([A B] w + b), bounds 0
                opti.subject_to(xx[k + 1] == ca.mtimes(self._dm(s.dynamics_matrix[k]), ww[k])
                                + ca.DM(s.dynamics_vector[k]))
                lbg.append(np.zeros(nx[k + 1]))
                ubg.append(np.zeros(nx[k + 1]))
            if s.ng_eq[k] > 0:
                # g = M w, bounds e
                e = s.eq_constr_vec[k].ravel()
                opti.subject_to(ca.mtimes(self._dm(s.eq_constr_matrix[k]), ww[k]) == ca.DM(e))
                lbg.append(e)
                ubg.append(e)
            if s.ng_ineq[k] > 0:
                lb, ub = s.lb[k].ravel(), s.ub[k].ravel()
                opti.subject_to(opti.bounded(ca.DM(lb), ca.mtimes(self._dm(s.ineq_constr_matrix[k]), ww[k]),
                                             ca.DM(ub)))
                lbg.append(lb)
                ubg.append(ub)
            obj += 0.5 * ca.bilin(self._dm(s.quadratic_cost[k]), ww[k], ww[k]) \
                + ca.dot(self._dm(s.linear_cost[k]), ww[k])
        opti.minimize(obj)

        self.opti = opti
        self.xx, self.uu = xx, uu
        self.lbg = np.concatenate(lbg)
        self.ubg = np.concatenate(ubg)
        # the manual lbg/ubg must be what Opti itself passes to the solvers
        assert np.array_equal(ca.evalf(opti.lbg).full().ravel(), self.lbg) and \
            np.array_equal(ca.evalf(opti.ubg).full().ravel(), self.ubg), \
            "lbg/ubg do not match Opti's own constraint bounds (convention mismatch)"
        assert opti.x.numel() == int(nx.sum() + nu.sum())

        self._f_fun = None
        self._g_fun = None
        self.ocp_acados = None
        self.generated = True

    def generate_acados(self):
        """Equivalent AcadosOcpQp (for the hpipm-* solvers), see module docstring."""
        assert self.generated
        from acados_template import AcadosOcpQp  # lazy: the Opti part does not need acados

        s, d, N = self.sampler, self.data, self.N
        qp = AcadosOcpQp(N)
        for k in range(N):
            qp.A[k] = d.A[k]
            qp.B[k] = d.B[k]
            qp.b[k] = d.b[k]
        for k in range(N + 1):
            nx_k = int(s.nx[k])
            nu_k = int(s.nu[k])
            M = np.vstack([s.eq_constr_matrix[k], s.ineq_constr_matrix[k]])
            lg = np.vstack([s.eq_constr_vec[k], s.lb[k]])
            ug = np.vstack([s.eq_constr_vec[k], s.ub[k]])
            lg_mask = np.isfinite(lg).ravel().astype(float)
            ug_mask = np.isfinite(ug).ravel().astype(float)
            qp.C[k] = M[:, :nx_k]
            if k < N:
                qp.D[k] = M[:, nx_k:nx_k + nu_k]
            qp.lg[k] = np.where(np.isfinite(lg), lg, -ACADOS_INFTY)
            qp.ug[k] = np.where(np.isfinite(ug), ug, ACADOS_INFTY)
            qp.idxs_rev[k] = -np.ones(M.shape[0], dtype=int)
            qp.lg_mask[k] = lg_mask
            qp.ug_mask[k] = ug_mask
            qp.Q[k] = d.Q[k]
            qp.q[k] = d.q[k]
            if k < N:
                qp.R[k] = d.R[k]
                qp.r[k] = d.r[k]
                qp.S[k] = d.S[k]
        self.ocp_acados = qp

    # ------------------------------------------------------------------
    # evaluation (same interface as OptiGenerator / HangingChainQPGenerator)
    # ------------------------------------------------------------------
    def get_obj_val(self, x_sol):
        assert self.generated
        if self._f_fun is None:
            self._f_fun = ca.Function('f_fun', [self.opti.x], [self.opti.f])
        return self._f_fun(x_sol).full().flatten()[0]

    def get_constraint_violation(self, x_sol):
        """Per-constraint violation max(lbg - g, 0, g - ubg) of x_sol, in opti.g
        order (the constraints the qpsol solvers get with self.lbg / self.ubg)."""
        assert self.generated
        if self._g_fun is None:
            self._g_fun = ca.Function('g_fun', [self.opti.x], [self.opti.g])
        g = self._g_fun(x_sol).full().flatten()
        return np.maximum(np.maximum(self.lbg - g, g - self.ubg), 0.0)

    def extract_trajectory(self, x_sol):
        """Split a solution vector (opti.x order) into x[0..N] and u[0..N-1]."""
        x_sol = np.asarray(x_sol, dtype=float).ravel()
        x_traj, u_traj = [], []
        i = 0
        for k in range(self.N + 1):
            nx_k, nu_k = int(self.sampler.nx[k]), int(self.sampler.nu[k])
            x_traj.append(x_sol[i:i + nx_k]); i += nx_k
            if k < self.N:
                u_traj.append(x_sol[i:i + nu_k]); i += nu_k
        assert i == x_sol.size
        return x_traj, u_traj

    def assemble_solution(self, x_traj, u_traj):
        """Inverse of extract_trajectory: x[0..N], u[0..N-1] -> opti.x order."""
        parts = []
        for k in range(self.N + 1):
            parts.append(np.asarray(x_traj[k], dtype=float).ravel())
            if k < self.N:
                parts.append(np.asarray(u_traj[k], dtype=float).ravel())
        return np.concatenate(parts)
