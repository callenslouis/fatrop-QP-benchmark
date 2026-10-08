import numpy as np


class WarmStart:
    """Initial guess for the 'warm' mode: the (perturbed) solution of the
    reference solver's cold solve, shared by all solvers of a problem.

    Conventions (CasADi, used by every casadi-based solver as is):
      x      primal, in opti.x order: x0, u0, x1, u1, ..., xN (the same order
             as AcadosSolver.assemble_solution_vector)
      lam_g  multipliers of opti.g, in opti.g order, with CasADi's sign: the
             Lagrangian is f + lam_g' g, so lam_g > 0 if the upper bound ubg is
             active and lam_g < 0 if the lower bound lbg is active
      lam_x  multipliers of the simple bounds (same sign convention), or None:
             Opti problems put every constraint in g and have no simple bounds

    opti.g is ordered per stage k = 0..N-1 as [dynamics (nx[k+1] rows),
    equalities (ng_eq[k]), inequalities (ng_ineq[k])], followed by the terminal
    [equalities (ng_eq[N]), inequalities (ng_ineq[N])], see OptiGenerator and
    HangingChainQPGenerator. stages() splits x and lam_g accordingly.
    """
    def __init__(self, x, lam_g, lam_x=None, primal_perturbation=0.0, dual_perturbation=0.0, seed=None):
        self.x = x
        self.lam_g = lam_g
        self.lam_x = lam_x
        self.primal_perturbation = primal_perturbation
        self.dual_perturbation = dual_perturbation
        self.seed = seed

    def stages(self, sampler):
        """Split the warm start per stage, using the stage dimensions of the
        problem's sampler. Returns a dict of lists (length N+1, except u, lam_dyn: N):
          x[k], u[k]        primal state / control of stage k
          lam_dyn[k]        CasADi multiplier of the dynamics rows of stage k
          lam_eq[k]         CasADi multipliers of the stage-k equalities
          lam_ineq[k]       CasADi multipliers of the stage-k inequalities
        """
        N = int(sampler.N)
        nx = [int(n) for n in sampler.nx]
        nu = [int(n) for n in sampler.nu]
        ng_eq = [int(n) for n in sampler.ng_eq]
        ng_ineq = [int(n) for n in sampler.ng_ineq]
        assert self.x.size == sum(nx) + sum(nu[:N]), "warm start x does not match the stage dimensions"
        assert self.lam_g.size == sum(nx[1:]) + sum(ng_eq) + sum(ng_ineq), \
            "warm start lam_g does not match the stage dimensions"

        out = {'x': [], 'u': [], 'lam_dyn': [], 'lam_eq': [], 'lam_ineq': []}
        ix = 0
        ig = 0
        for k in range(N + 1):
            out['x'].append(self.x[ix:ix + nx[k]]); ix += nx[k]
            if k < N:
                out['u'].append(self.x[ix:ix + nu[k]]); ix += nu[k]
                out['lam_dyn'].append(self.lam_g[ig:ig + nx[k + 1]]); ig += nx[k + 1]
            out['lam_eq'].append(self.lam_g[ig:ig + ng_eq[k]]); ig += ng_eq[k]
            out['lam_ineq'].append(self.lam_g[ig:ig + ng_ineq[k]]); ig += ng_ineq[k]
        return out

    def hpipm_stages(self, sampler, lg, ug, C, D):
        """Warm start per stage in HPIPM's convention, for the AcadosOcpQp of
        generate_acados() (all constraints general, C_k x_k + D_k u_k in
        [lg_k, ug_k], rows [equalities; inequalities], no box bounds, no slacks).
        lg, ug, C, D are the per-stage lists of the AcadosOcpQp (D[N] unused).

        HPIPM's Lagrangian (hpipm x_ocp_qp_res.c), with lam, t >= 0:
            f + sum_k pi_k' (A_k x_k + B_k u_k + b_k - x_{k+1})
              + lam_ug' (C x + D u - ug) + lam_lg' (lg - C x - D u)
        and slacks t_lg = C x + D u - lg, t_ug = ug - C x - D u. Conversion
        from CasADi (Lagrangian f + lam_g' g):
          - Opti's dynamics row is g = x_{k+1} - (A_k x_k + B_k u_k + b_k)
            (lhs - rhs of 'x_{k+1} == ...'), so pi_k = -lam_dyn_k
          - constraint rows have g = C x + D u (OptiGenerator equalities:
            C x + D u - e with bounds 0, the same multiplier), so a signed lam
            splits into lam_ug = max(lam, 0), lam_lg = max(-lam, 0); for an
            equality (lg == ug) HPIPM sees two inequalities, both with t = 0
          - t from the warm-start primal, clipped at 0 (HPIPM clips lam and t
            from below itself, see AcadosSolver)
        Returns a dict of lists: x, u (N), pi (N), lam and t (N+1, each stage
        [lg rows, ug rows] as in HPIPM's d_ocp_qp_sol).
        """
        st = self.stages(sampler)
        N = int(sampler.N)
        out = {'x': st['x'], 'u': st['u'], 'pi': [], 'lam': [], 't': []}
        for k in range(N + 1):
            if k < N:
                out['pi'].append(-st['lam_dyn'][k])
            lam = np.concatenate([st['lam_eq'][k], st['lam_ineq'][k]])
            out['lam'].append(np.concatenate([np.maximum(-lam, 0.0), np.maximum(lam, 0.0)]))
            assert lam.size == np.ravel(lg[k]).size, "warm start lam_g does not match the acados constraints"
            Cw = np.zeros(lam.size)
            if lam.size:
                Cw = np.asarray(C[k]) @ st['x'][k]
                if k < N and st['u'][k].size:
                    Cw = Cw + np.asarray(D[k]) @ st['u'][k]
            out['t'].append(np.maximum(np.concatenate([Cw - np.ravel(lg[k]), np.ravel(ug[k]) - Cw]), 0.0))
        return out


def perturb_primal(x, size, rng):
    """Relative noise: x_i (1 + size e_i), e_i ~ N(0, 1)."""
    return x * (1.0 + size * rng.standard_normal(x.shape))


def perturb_dual(lam, size, rng):
    """Multiplicative noise with a positive factor: lam_i exp(size e_i),
    e_i ~ N(0, 1). Keeps the sign and the zero/nonzero (active-set) pattern of
    every multiplier; to first order the same relative size as perturb_primal."""
    return lam * np.exp(size * rng.standard_normal(lam.shape))


def build_warm_start(reference, primal_perturbation, dual_perturbation, seed):
    """WarmStart from a reference solver result (solver.result()), or None if
    the reference failed or has no multipliers. The perturbation is seeded with
    seed, so a run is reproducible per problem."""
    if reference is None or reference.return_status != 'SOLVER_RET_SUCCESS' \
            or reference.x_sol is None or reference.lam_g_sol is None:
        return None
    rng = np.random.default_rng(seed)
    x = perturb_primal(np.asarray(reference.x_sol, dtype=float), primal_perturbation, rng)
    lam_g = perturb_dual(np.asarray(reference.lam_g_sol, dtype=float), dual_perturbation, rng)
    lam_x = None
    if reference.lam_x_sol is not None:
        lam_x = perturb_dual(np.asarray(reference.lam_x_sol, dtype=float), dual_perturbation, rng)
    return WarmStart(x, lam_g, lam_x, primal_perturbation, dual_perturbation, seed)
