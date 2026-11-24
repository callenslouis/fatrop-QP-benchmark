"""
OCP-QP with a fixed structure and parametric data, for MPC loops in which every
solver is built once and then re-solved with new data at every step.

`ParametricOcpQp(patterns)` fixes the structure from one or more pattern QPs
(`OcpQpData`, see ocp_qp_generator.py):
  - matrix sparsity: the union of the nonzeros of A, B, [[Q, S'], [S, R]], C, D
    over the patterns. Every structural nonzero is a CasADi parameter, so data
    with an exact zero at a structural nonzero is fine, but data with a nonzero
    outside the structure is rejected by set_data()
  - constraint rows: a bound / general row exists if it is finite in any
    pattern. It is an equality if lb == ub in every pattern, otherwise an
    inequality, also at steps where its data has lb == ub (as go2's swing feet,
    whose forces are fixed to 0 by bounds, the way the real controller does)
  - b, q, r are dense parameter vectors; bounds and x0 are numeric lbg / ubg

Layout (the conventions of OcpQpGenerator, so WarmStart, WarmStart.hpipm_stages,
AcadosSolver.set_initial_iterate and the Logger work as is):
  - variables w = [x0, u0, x1, u1, ..., xN]
  - g per stage k < N: [dynamics x_{k+1} - (A x + B u + b) (nx[k+1] rows),
    equalities (ng_eq[k]), inequalities (ng_ineq[k])], then the terminal
    [equalities, inequalities]. Constraint rows of a stage, before the eq/ineq
    split, are: x0 rows (k = 0), state bounds (k >= 1), input bounds (k < N),
    general rows
  - ocp_acados: the equivalent AcadosOcpQp, updated in place by set_data():
    x0 rows, state bounds and input bounds as box bounds (idxb, u bounds before
    x bounds), the x0 rows marked as equalities (idxe), so that acados lets
    HPIPM eliminate x_0 (d_ocp_qp_reduce_eq_dof) instead of treating it as two
    inequalities with zero distance between them, which costs HPIPM about
    twice the iterations; general rows as general constraints; masks for
    infinite bounds. Other rows with lb == ub stay inequalities with zero
    distance between their bounds for HPIPM (acados marks only x bounds as
    equalities and only eliminates them at stage 0).
    hpipm_pos[k][r] is the position of row r of self.rows[k] among HPIPM's
    stage-k constraints [box; general] (its lam / t are [lower; upper] of those)
    and acados_rows (lg, ug, C, D per stage, rows in self.rows order, all as
    general rows) the layout WarmStart.hpipm_stages expects

`shifted_warm_start()` turns the solution of the previous MPC step into the
initial guess of the current one: primal and multipliers shifted by one stage
(the last stage duplicated), constraint rows matched by identity (state bound
i, input bound i, general row i), x_0 set to the new initial state, and the
multiplier of the x0 rows taken from the old stage-0 dynamics multiplier (the
constraint that fixed the old x_1, which is the new x_0).
"""

from types import SimpleNamespace

import numpy as np
import casadi as ca

from .ocp_qp_generator import ACADOS_INFTY, OcpQpData

# row kinds of the constraint rows (see shifted_warm_start)
X0, XB, UB, GEN = 'x0', 'xb', 'ub', 'g'


def _union_mask(mats):
    mask = None
    for M in mats:
        m = np.asarray(M) != 0
        mask = m if mask is None else (mask | m)
    return mask


def _sparsity(mask):
    rows, cols = np.nonzero(mask.T)  # column-major nonzero order, as CasADi
    return ca.Sparsity.triplet(mask.shape[0], mask.shape[1], cols.tolist(), rows.tolist())


class ParametricOcpQp:
    """See the module docstring. inf_bound as in OcpQpGenerator."""

    def __init__(self, patterns, inf_bound=None, name='ocp_qp'):
        if isinstance(patterns, OcpQpData):
            patterns = [patterns]
        pats = [p.validated() for p in patterns]
        d0 = pats[0]
        N = d0.N
        nx = [d0.A[0].shape[1]] + [d0.A[k].shape[0] for k in range(N)]
        nu = [d0.B[k].shape[1] for k in range(N)] + [0]
        for d in pats[1:]:
            assert d.N == N and all(d.A[k].shape == d0.A[k].shape and d.B[k].shape == d0.B[k].shape
                                    for k in range(N)), "patterns differ in dimensions"
            assert all(d.C[k].shape == d0.C[k].shape for k in range(N + 1)), "patterns differ in general rows"
        self.N, self.nx, self.nu = N, nx, nu
        self.inf_bound = inf_bound
        self.name = name

        # ---- parameters: (field, k) -> (mask, slice into p) ----
        self._params = {}
        n_p = 0

        def add(field, k, mask):
            nonlocal n_p
            nnz = int(mask.sum())
            self._params[(field, k)] = (mask, slice(n_p, n_p + nnz))
            n_p += nnz

        for k in range(N):
            add('A', k, _union_mask(d.A[k] for d in pats))
            add('B', k, _union_mask(d.B[k] for d in pats))
            add('b', k, np.ones((nx[k + 1], 1), dtype=bool))
        for k in range(N + 1):
            add('H', k, _union_mask(self._H(d, k) for d in pats))
            add('h', k, np.ones((nx[k] + nu[k], 1), dtype=bool))
            if d0.C[k].shape[0]:
                add('C', k, _union_mask(d.C[k] for d in pats))
                if k < N:
                    add('D', k, _union_mask(d.D[k] for d in pats))
        self.n_p = n_p

        # ---- constraint rows per stage: keys, eq/ineq split ----
        # self.rows[k]: list of (kind, i) in g order ([eq; ineq]); self.n_eq[k]
        self.rows, self.n_eq = [], []
        for k in range(N + 1):
            keys, is_eq = [], []
            for kind, i, lo, hi in self._candidate_rows(pats, k):
                finite = np.isfinite(lo) | np.isfinite(hi)
                if kind != X0 and not finite.any():
                    continue  # never bounded: no row
                keys.append((kind, i))
                is_eq.append(kind == X0 or bool(np.all(lo == hi)))
            eq = [key for key, e in zip(keys, is_eq) if e]
            ineq = [key for key, e in zip(keys, is_eq) if not e]
            self.rows.append(eq + ineq)
            self.n_eq.append(len(eq))

        # ---- HPIPM layout per stage: box rows (u bounds, then x0 rows / x bounds, by
        # index) and general rows; hpipm_pos[k][r]: position of row r in [box; general] ----
        self.hpipm_pos, self._box, self._gen = [], [], []
        for k in range(N + 1):
            rows = self.rows[k]
            box_u = sorted((i, r) for r, (kind, i) in enumerate(rows) if kind == UB)
            box_x = sorted((i, r) for r, (kind, i) in enumerate(rows) if kind in (X0, XB))
            gen = [r for r, (kind, _) in enumerate(rows) if kind == GEN]
            order = [r for _, r in box_u] + [r for _, r in box_x] + gen
            pos = np.empty(len(rows), dtype=int)
            pos[order] = np.arange(len(rows))
            self.hpipm_pos.append(pos)
            # (rows of the box bounds, their idxb into [u; x] of the stage, number of u bounds)
            self._box.append(([r for _, r in box_u] + [r for _, r in box_x],
                              np.array([i for i, _ in box_u] + [nu[k] + i for i, _ in box_x], dtype=int),
                              len(box_u)))
            self._gen.append(gen)

        # ---- symbolic QP ----
        self.p = ca.MX.sym('p', n_p)
        xx, uu, ww = [], [], []
        for k in range(N + 1):
            xx.append(ca.MX.sym(f'x{k}', nx[k]))
            uu.append(ca.MX.sym(f'u{k}', nu[k]) if k < N else ca.MX(0, 1))
            ww.append(ca.vertcat(xx[k], uu[k]))
        self.w = ca.vertcat(*[v for k in range(N + 1) for v in ([xx[k], uu[k]] if k < N else [xx[k]])])

        g, f = [], 0
        self._g_slices = []  # per stage: (dyn slice or None, constraint-row slice)
        n_g = 0
        for k in range(N + 1):
            dyn = None
            if k < N:
                g.append(xx[k + 1] - (ca.mtimes(self._P('A', k), xx[k]) + ca.mtimes(self._P('B', k), uu[k])
                                      + self._P('b', k)))
                dyn = slice(n_g, n_g + nx[k + 1])
                n_g += nx[k + 1]
            rows = self._row_exprs(k, xx[k], uu[k])
            g.append(rows)
            self._g_slices.append((dyn, slice(n_g, n_g + len(self.rows[k]))))
            n_g += len(self.rows[k])
            f += 0.5 * ca.bilin(self._P('H', k), ww[k], ww[k]) + ca.dot(self._P('h', k), ww[k])
        self.g = ca.vertcat(*g)
        self.f = f
        self.n_w, self.n_g = self.w.numel(), n_g
        self._f_fun = ca.Function('f_fun', [self.w, self.p], [self.f])
        self._g_fun = ca.Function('g_fun', [self.w, self.p], [self.g])

        # sampler-like namespace (Logger, WarmStart, AcadosSolver)
        self.sampler = SimpleNamespace(
            N=N, nx=np.array(nx, dtype=np.int64), nu=np.array(nu, dtype=np.int64), fixed_size=True,
            ng_eq=np.array(self.n_eq, dtype=np.int64),
            ng_ineq=np.array([len(r) - e for r, e in zip(self.rows, self.n_eq)], dtype=np.int64))

        self.ocp_acados = None
        self.acados_rows = None
        self.data = None
        self.p_val = self.lbg = self.ubg = None

    # ------------------------------------------------------------------
    # structure helpers
    # ------------------------------------------------------------------
    def _H(self, d, k):
        if k < self.N:
            return np.block([[d.Q[k], d.S[k].T], [d.S[k], d.R[k]]])
        return d.Q[k]

    def _P(self, field, k):
        """Parameter matrix / vector of (field, k), with its structural sparsity."""
        mask, sl = self._params[(field, k)]
        return ca.MX(_sparsity(mask), self.p[sl])

    def _candidate_rows(self, pats, k):
        """(kind, i, lo, hi) of every possible constraint row of stage k, lo / hi
        the bound of the row over the patterns (arrays)."""
        nx_k, nu_k = self.nx[k], self.nu[k]
        out = []
        if k == 0:
            out += [(X0, i, np.array([0.0]), np.array([0.0])) for i in range(nx_k)]
        else:
            out += [(XB, i, np.array([d.lbx[k][i] for d in pats]), np.array([d.ubx[k][i] for d in pats]))
                    for i in range(nx_k)]
        if k < self.N:
            out += [(UB, i, np.array([d.lbu[k][i] for d in pats]), np.array([d.ubu[k][i] for d in pats]))
                    for i in range(nu_k)]
        out += [(GEN, i, np.array([d.lg[k][i] for d in pats]), np.array([d.ug[k][i] for d in pats]))
                for i in range(pats[0].C[k].shape[0])]
        return out

    def _row_exprs(self, k, x, u):
        """Constraint rows of stage k (self.rows[k] order) as an MX column."""
        exprs = []
        gen = None
        if any(kind == GEN for kind, _ in self.rows[k]):
            gen = ca.mtimes(self._P('C', k), x)
            if k < self.N:
                gen += ca.mtimes(self._P('D', k), u)
        for kind, i in self.rows[k]:
            if kind in (X0, XB):
                exprs.append(x[i])
            elif kind == UB:
                exprs.append(u[i])
            else:
                exprs.append(gen[i])
        return ca.vertcat(*exprs) if exprs else ca.MX(0, 1)

    def _row_bounds(self, d, k):
        lo, hi = [], []
        for kind, i in self.rows[k]:
            if kind == X0:
                lo.append(d.x0[i]); hi.append(d.x0[i])
            elif kind == XB:
                lo.append(d.lbx[k][i]); hi.append(d.ubx[k][i])
            elif kind == UB:
                lo.append(d.lbu[k][i]); hi.append(d.ubu[k][i])
            else:
                lo.append(d.lg[k][i]); hi.append(d.ug[k][i])
        return np.array(lo, dtype=float), np.array(hi, dtype=float)

    # ------------------------------------------------------------------
    # data
    # ------------------------------------------------------------------
    def set_data(self, data: OcpQpData):
        """Load the data of one MPC step (must fit the structure)."""
        d = data.validated()
        N = self.N
        assert d.N == N and all(d.A[k].shape == (self.nx[k + 1], self.nx[k]) for k in range(N)) and \
            all(d.B[k].shape == (self.nx[k + 1], self.nu[k]) for k in range(N)), \
            f"{d.name}: dimensions differ from the structure"
        p = np.zeros(self.n_p)
        values = {}
        for k in range(N):
            values[('A', k)] = d.A[k]
            values[('B', k)] = d.B[k]
            values[('b', k)] = d.b[k].reshape(-1, 1)
        for k in range(N + 1):
            values[('H', k)] = self._H(d, k)
            values[('h', k)] = (np.concatenate([d.q[k], d.r[k]]) if k < N else d.q[k]).reshape(-1, 1)
            if ('C', k) in self._params:
                values[('C', k)] = d.C[k]
                if k < N:
                    values[('D', k)] = d.D[k]
            else:
                assert d.C[k].shape[0] == 0, f"{d.name}: general rows at stage {k} are not in the structure"
        for key, M in values.items():
            mask, sl = self._params[key]
            M = np.asarray(M, dtype=float)
            assert M.shape == mask.shape, f"{d.name}: {key} has shape {M.shape}, structure {mask.shape}"
            assert not np.any(M[~mask]), f"{d.name}: {key} has nonzeros outside the structure"
            p[sl] = M.T[mask.T]  # column-major, as _sparsity

        lbg, ubg = [], []
        for k in range(N + 1):
            if k < N:
                lbg.append(np.zeros(self.nx[k + 1]))
                ubg.append(np.zeros(self.nx[k + 1]))
            lo, hi = self._row_bounds(d, k)
            n_eq = self.n_eq[k]
            assert np.all(lo[:n_eq] == hi[:n_eq]), \
                f"{d.name}: stage {k} has an equality row of the structure with lb != ub"
            kept = set(self.rows[k])
            for kind, i, l, u in self._candidate_rows([d], k):
                if (kind, i) not in kept:
                    assert not (np.isfinite(l).any() or np.isfinite(u).any()), \
                        f"{d.name}: stage {k} bounds {kind}[{i}], which is not in the structure"
            if self.inf_bound is not None:
                assert np.all(np.abs(lo[np.isfinite(lo)]) < self.inf_bound) and \
                    np.all(np.abs(hi[np.isfinite(hi)]) < self.inf_bound), \
                    f"inf_bound {self.inf_bound} does not exceed all finite bounds of stage {k}"
                lo = np.where(np.isfinite(lo), lo, -self.inf_bound)
                hi = np.where(np.isfinite(hi), hi, self.inf_bound)
            lbg.append(lo)
            ubg.append(hi)
        self.data = d
        self.p_val = p
        self.lbg = np.concatenate(lbg)
        self.ubg = np.concatenate(ubg)
        self._update_acados()

    def _update_acados(self):
        """AcadosOcpQp of the current data (created on first use, then updated in
        place: the hpipm solvers keep a reference to it), and acados_rows."""
        from acados_template import AcadosOcpQp  # lazy: only the hpipm solvers need acados
        d, N = self.data, self.N
        fresh = self.ocp_acados is None
        qp = AcadosOcpQp(N) if fresh else self.ocp_acados
        rows_view = SimpleNamespace(lg=[], ug=[], C=[], D=[])
        ig = 0
        for k in range(N + 1):
            nx_k, nu_k = self.nx[k], self.nu[k]
            if k < N:
                qp.A[k] = d.A[k]
                qp.B[k] = d.B[k]
                qp.b[k] = d.b[k]
                ig += self.nx[k + 1]  # dynamics rows
            n_rows = len(self.rows[k])
            lo, hi = self.lbg[ig:ig + n_rows], self.ubg[ig:ig + n_rows]
            ig += n_rows
            # all rows as general rows C x + D u (self.rows order), for the warm start
            C = np.zeros((n_rows, nx_k))
            D = np.zeros((n_rows, nu_k))
            for r, (kind, i) in enumerate(self.rows[k]):
                if kind in (X0, XB):
                    C[r, i] = 1.0
                elif kind == UB:
                    D[r, i] = 1.0
                else:
                    C[r] = d.C[k][i]
                    if k < N:
                        D[r] = d.D[k][i]
            lo_a = np.where(np.isfinite(lo), lo, -ACADOS_INFTY)
            hi_a = np.where(np.isfinite(hi), hi, ACADOS_INFTY)
            rows_view.lg.append(lo_a)
            rows_view.ug.append(hi_a)
            rows_view.C.append(C)
            rows_view.D.append(D)

            # HPIPM: box bounds [u bounds; x bounds] and the general rows
            box, idxb, nbu = self._box[k]
            gen = self._gen[k]
            bu, bx = box[:nbu], box[nbu:]
            qp.idxb[k] = idxb
            qp.lbu[k], qp.ubu[k] = lo_a[bu], hi_a[bu]
            qp.lbx[k], qp.ubx[k] = lo_a[bx], hi_a[bx]
            qp.lbu_mask[k], qp.ubu_mask[k] = np.isfinite(lo[bu]).astype(float), np.isfinite(hi[bu]).astype(float)
            qp.lbx_mask[k], qp.ubx_mask[k] = np.isfinite(lo[bx]).astype(float), np.isfinite(hi[bx]).astype(float)
            qp.C[k] = C[gen]
            if k < N:
                qp.D[k] = D[gen]
            qp.lg[k], qp.ug[k] = lo_a[gen], hi_a[gen]
            qp.lg_mask[k], qp.ug_mask[k] = np.isfinite(lo[gen]).astype(float), np.isfinite(hi[gen]).astype(float)
            if fresh:
                qp.idxs_rev[k] = -np.ones(n_rows, dtype=int)
                if k == 0:  # the x0 rows: equality bounds, eliminated by acados / HPIPM
                    qp.idxe[k] = np.array([p for p, r in enumerate(box) if self.rows[k][r][0] == X0], dtype=int)
            qp.Q[k] = d.Q[k]
            qp.q[k] = d.q[k]
            if k < N:
                qp.R[k] = d.R[k]
                qp.r[k] = d.r[k]
                qp.S[k] = d.S[k]
        assert ig == self.n_g
        self.ocp_acados = qp
        self.acados_rows = rows_view

    # ------------------------------------------------------------------
    # evaluation (interface of OcpQpGenerator, for the Logger)
    # ------------------------------------------------------------------
    def get_obj_val(self, x_sol):
        return float(self._f_fun(x_sol, self.p_val))

    def get_constraint_violation(self, x_sol):
        g = self._g_fun(x_sol, self.p_val).full().ravel()
        return np.maximum(np.maximum(self.lbg - g, g - self.ubg), 0.0)

    def extract_trajectory(self, x_sol):
        """Split a solution vector (w order) into x[0..N] and u[0..N-1]."""
        x_sol = np.asarray(x_sol, dtype=float).ravel()
        x_traj, u_traj, i = [], [], 0
        for k in range(self.N + 1):
            x_traj.append(x_sol[i:i + self.nx[k]]); i += self.nx[k]
            if k < self.N:
                u_traj.append(x_sol[i:i + self.nu[k]]); i += self.nu[k]
        assert i == x_sol.size
        return x_traj, u_traj

    def assemble_solution(self, x_traj, u_traj):
        parts = []
        for k in range(self.N + 1):
            parts.append(np.asarray(x_traj[k], dtype=float).ravel())
            if k < self.N:
                parts.append(np.asarray(u_traj[k], dtype=float).ravel())
        return np.concatenate(parts)

    # ------------------------------------------------------------------
    # MPC warm start
    # ------------------------------------------------------------------
    def shifted_warm_start(self, x_sol, lam_g_sol, x0_new):
        """(x, lam_g) initial guess for the current step from the solution
        (x_sol, lam_g_sol; CasADi sign convention, lam_g may be None) of the
        previous step, see the module docstring."""
        N = self.N
        assert len(set(self.nx)) == 1 and len(set(self.nu[:N])) == 1, \
            "shifting needs the same nx / nu at every stage"
        xs, us = self.extract_trajectory(x_sol)
        xs_new = [np.asarray(x0_new, dtype=float)] + [xs[k + 1] for k in range(1, N)] + [xs[N]]
        us_new = [us[k + 1] for k in range(N - 1)] + [us[N - 1]]
        # deliberately not clipped into the current bounds: on go2 (bounds that
        # become lb == ub when a foot goes into swing) clipping made HPIPM's
        # warm-started slacks zero and its solves fail
        x_ws = self.assemble_solution(xs_new, us_new)
        if lam_g_sol is None:
            return x_ws, np.zeros(self.n_g)

        lam = np.asarray(lam_g_sol, dtype=float).ravel()
        assert lam.size == self.n_g
        old_dyn = [lam[self._g_slices[k][0]] for k in range(N)]
        old_rows = [dict(zip(self.rows[k], lam[self._g_slices[k][1]])) for k in range(N + 1)]
        lam_ws = np.zeros(self.n_g)
        for k in range(N + 1):
            dyn_sl, rows_sl = self._g_slices[k]
            src = k + 1 if k < N - 1 else k  # stage N-1 / N: duplicated
            if k < N:
                lam_ws[dyn_sl] = old_dyn[src] if src < N else old_dyn[N - 1]
            vals = []
            for kind, i in self.rows[k]:
                if kind == X0:
                    vals.append(old_dyn[0][i])  # old constraint on x_1 = new x_0
                else:
                    vals.append(old_rows[src].get((kind, i), 0.0))
            lam_ws[rows_sl] = vals
        return x_ws, lam_ws
