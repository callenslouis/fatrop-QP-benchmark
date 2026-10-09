"""
Hanging chain of masses connected by springs.

Model taken from:
    Wirsching, Bock, Diehl, "Fast NMPC of a chain of masses connected by
    springs", IEEE CACSD 2006.

Used as the NMPC benchmark example reproduced in:
    Frison et al., "HPIPM: a high-performance quadratic programming
    framework for model predictive control", IFAC 2020.

A chain of `n_mass` free masses hangs from a fixed wall. The last mass in
the chain is velocity controlled (the control input directly sets its
velocity), all other masses are connected to their neighbours by a
nonlinear spring and are subject to gravity. The NMPC problem is to steer
the chain from a hanging equilibrium to a new equilibrium (obtained by
displacing the fixed end / controlled mass) while regulating the states
around a moving reference trajectory.

Every MPC iteration solves a single QP: the nonlinear (RK4-discretized)
dynamics are linearized around a given trajectory (real-time-iteration /
one-SQP-step scheme), while the tracking objective is already quadratic.
The resulting `HangingChainQPGenerator` duck-types the `OptiGenerator`
interface (`opti`, `lbg`, `ubg`, `generated`, `sampler`, `get_obj_val`,
`generate_acados`) so it can be solved and logged with the existing
`SolverSuite` / `Logger` infrastructure.
"""

import numpy as np
from casadi import *
from types import SimpleNamespace
from acados_template import AcadosOcpQp


class ChainMassModel:
    def __init__(self, n_mass=5, m=0.033, D=1.0, L=0.033,
                 g=np.array([0.0, 0.0, -9.81]), Ts=0.2, n_rk4=5,
                 wall_norm_vector=np.array([0.0, 0.0, 0.0])):
        """
        n_mass: number of *free* masses (i.e. excluding the fixed wall).
                The last of these masses is velocity controlled.
        m:      mass of each free mass [kg] (equal for all free masses).
        D:      spring constant [N/m].
        L:      spring rest length [m].
        g:      gravitational acceleration vector.
        Ts:     MPC / simulation sampling time [s].
        n_rk4:  number of RK4 sub-steps used per sampling interval.
        """
        assert n_mass >= 2, "need at least one free mass plus the controlled one"
        self.n_mass = n_mass
        self.n_free = n_mass - 1          # masses with their own p, v dynamics
        self.m = m
        self.D = D
        self.L = L
        self.g = g
        self.Ts = Ts
        self.n_rk4 = n_rk4
        self.wall_norm_vector = wall_norm_vector

        self.nx = 6 * self.n_free + 3     # (p, v) for free masses + p for controlled mass
        self.nu = 3

        self._build_dynamics()

    # ------------------------------------------------------------------
    # state layout helpers
    # ------------------------------------------------------------------
    def unpack(self, x):
        """Return list of positions p[0..n_mass-1] and velocities v[0..n_free-1]."""
        p = []
        v = []
        for i in range(self.n_free):
            p.append(x[6 * i:6 * i + 3])
            v.append(x[6 * i + 3:6 * i + 6])
        p.append(x[6 * self.n_free:6 * self.n_free + 3])  # controlled mass position
        return p, v

    def spring_force(self, p_a, p_b):
        delta = p_a - p_b
        dist = sqrt(sumsqr(delta) + 1e-9)
        return self.D * (1 - self.L / dist) * delta

    def _build_dynamics(self):
        x = MX.sym('x', self.nx)
        u = MX.sym('u', self.nu)

        p, v = self.unpack(x)
        p_full = [self.wall_norm_vector] + p  # p_full[0] = wall, p_full[i] = mass i

        xdot = []
        for i in range(self.n_free):
            f = self.spring_force(p_full[i], p_full[i + 1]) \
                - self.spring_force(p_full[i + 1], p_full[i + 2]) \
                + self.m * self.g
            xdot.append(v[i])           # dp_i/dt
            xdot.append(f / self.m)     # dv_i/dt
        xdot.append(u)                  # dp_last/dt = u (velocity controlled)

        xdot = vertcat(*xdot)
        self.f_cont = Function('f_cont', [x, u], [xdot])

        # RK4 discretization over one sampling interval, with n_rk4 sub-steps
        h = self.Ts / self.n_rk4
        x_next = x
        for _ in range(self.n_rk4):
            k1 = self.f_cont(x_next, u)
            k2 = self.f_cont(x_next + h / 2 * k1, u)
            k3 = self.f_cont(x_next + h / 2 * k2, u)
            k4 = self.f_cont(x_next + h * k3, u)
            x_next = x_next + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        self.f_disc = Function('f_disc', [x, u], [x_next])

        # jacobians of the discrete dynamics, used to build the QP-linearization
        A = jacobian(x_next, x)
        B = jacobian(x_next, u)
        self.f_disc_jac = Function('f_disc_jac', [x, u], [x_next, A, B])

    # ------------------------------------------------------------------
    # equilibria
    # ------------------------------------------------------------------
    def compute_equilibrium(self, p_last, x_guess=None):
        """
        Solve f_cont(x, 0) = 0 for the free-mass states, with the controlled
        mass held fixed at position `p_last`.
        """
        n_free_states = 6 * self.n_free
        x = MX.sym('x', n_free_states)
        x_full = vertcat(x, MX(p_last))
        resid = self.f_cont(x_full, np.zeros(self.nu))[:n_free_states]

        g = Function('g', [x], [resid])
        rf = rootfinder('rf', 'newton', g)

        if x_guess is None:
            # straight line from wall to p_last as an initial guess
            x_guess = np.zeros(n_free_states)
            for i in range(self.n_free):
                alpha = (i + 1) / self.n_mass
                x_guess[6 * i:6 * i + 3] = (1 - alpha) * self.wall_norm_vector + alpha * np.asarray(p_last)

        sol = rf(x_guess)
        x_eq = np.concatenate([np.asarray(sol).flatten(), np.asarray(p_last).flatten()])
        return x_eq


class HangingChainQPGenerator:
    """
    Builds, at every MPC iteration, a single QP approximating the NMPC
    problem for the hanging chain: quadratic tracking objective + dynamics
    linearized (RK4 + AD jacobians) around a supplied trajectory.
    """

    def __init__(self, model: ChainMassModel, N=10,
                 Q_weight=1.0, R_weight=1e-1, Qf_weight=1e2,
                 u_max=1.0):
        self.model = model
        self.N = N
        self.nx = model.nx
        self.nu = model.nu
        self.u_max = u_max

        self.Q = Q_weight * np.eye(self.nx)
        self.R = R_weight * np.eye(self.nu)
        self.Qf = Qf_weight * np.eye(self.nx)

        self.generated = False
        
    def _build_sampler(self, x0, x_ref, u_ref, x_lin, u_lin):
        """Populate a sampler-like namespace so AcadosSolver (HPIPM) can
        also consume this problem, mirroring OptiGenerator's convention."""
        N = self.N
        nx = self.nx
        nu = self.nu
        s = SimpleNamespace()
        s.N = N
        s.nx = np.array([nx] * N + [nx], dtype=np.int64)
        s.nu = np.array([nu] * N + [0], dtype=np.int64)
        s.ng_eq = np.array([nx] + [0] * N, dtype=np.int64)
        s.ng_ineq = np.array([nu] * N + [0], dtype=np.int64)
        
        s.fixed_size = True
        
        # dynamics
        s.dynamics_matrix = []
        s.dynamics_vector = []
        for k in range(self.N):
            x_bar = np.asarray(x_lin[k]).flatten()
            u_bar = np.asarray(u_lin[k]).flatten()
            
            # dynamics
            x_next_bar, A_k, B_k = self.model.f_disc_jac(x_bar, u_bar)
            x_next_bar = np.asarray(x_next_bar).flatten()
            A_k = np.asarray(A_k)
            B_k = np.asarray(B_k)
            b_k = x_next_bar - A_k @ x_bar - B_k @ u_bar
            
            s.dynamics_matrix.append(np.hstack([A_k, B_k]))            
            s.dynamics_vector.append(b_k)

        # constraints      
        s.eq_constr_matrix = []
        s.eq_constr_vec = []
        s.ineq_constr_matrix = []
        s.lb = []
        s.ub = []
        for k in range(self.N+1):
            if k == 0:
                # s.eq_constr_matrix.append(np.eye(nx))
                C = np.zeros((nx, nx + nu))
                C[:nx, :nx] = np.eye(nx)
                s.eq_constr_matrix.append(C)
                v = np.asarray(x0).flatten().reshape((nx, 1))
                s.eq_constr_vec.append(v)
                
            else:
                s.eq_constr_matrix.append(np.zeros((0, nx + nu)))
                s.eq_constr_vec.append(np.zeros((0,1)))
                
            if k < self.N:
                nb_wall_constraints = 3*self.model.n_free + 3
                C = np.zeros((nu + nb_wall_constraints, nx + nu)) # box constraints on control + wall constraints
                C[:nu, nx:nx + nu] = np.eye(nu)
                C[nu:nu + 3*self.model.n_free, :3] = np.eye(3)  # wall constraints on first mass
                for i in range(1, self.model.n_free):
                    C[nu + 3*i:nu + 3*(i+1), 6*i:6*i + 3] = np.eye(3)  # wall constraints on free masses                
                s.ineq_constr_matrix.append(C)                
                s.lb.append(-self.u_max * np.ones((nu,1)))
                s.ub.append(self.u_max * np.ones((nu,1)))
            else:
                s.ineq_constr_matrix.append(np.zeros((0, nx + nu)))
                s.lb.append(np.zeros((0,1)))
                s.ub.append(np.zeros((0,1)))
                
        # objective
        s.quadratic_cost = []
        s.linear_cost = []
        for k in range(self.N):
            M = np.zeros((nx + nu, nx + nu))
            M[:nx, :nx] = self.Q
            M[nx:nx + nu, nx:nx + nu] = self.R
            s.quadratic_cost.append(M)
            m = np.vstack(-np.vstack([x_ref.reshape(nx,1), u_ref.reshape(nu,1)]).T @ M)
            s.linear_cost.append(m.T)
        s.quadratic_cost.append(self.Qf)
        s.linear_cost.append((-x_ref.reshape(nx,1).T @ self.Qf).T)
                    
        self.sampler = s

    def generate(self, x0, x_ref, u_ref, x_lin, u_lin):
        """
        x0:    current (measured/simulated) state, enforced as initial condition.
        x_ref: reference state to track (constant over the horizon here).
        u_ref: reference control.
        x_lin: list of N+1 linearization states (previous solution, shifted).
        u_lin: list of N linearization controls (previous solution, shifted).
        """
        self._build_sampler(x0, x_ref, u_ref, x_lin, u_lin)
        N = self.sampler.N

        self.opti = Opti()
        xx = []
        uu = []
        ww = []
        for k in range(N):
            xx.append(self.opti.variable(self.sampler.nx[k]))
            uu.append(self.opti.variable(self.sampler.nu[k]))
            ww.append(vertcat(xx[k], uu[k]))
        xx.append(self.opti.variable(self.sampler.nx[N]))
        ww.append(xx[N]) 

        lbg = []
        ubg = []

        obj = 0.0
        for k in range(N):
            # dynamics
            if self.sampler.nx[k+1] > 0:
                self.opti.subject_to(xx[k+1] == mtimes(self.sampler.dynamics_matrix[k], ww[k]) + self.sampler.dynamics_vector[k])
                lbg = np.append(lbg, np.zeros((self.sampler.nx[k+1], 1)))
                ubg = np.append(ubg, np.zeros((self.sampler.nx[k+1], 1)))
                               
            # constraints
            if self.sampler.ng_eq[k] > 0:
                self.opti.subject_to(mtimes(self.sampler.eq_constr_matrix[k], ww[k]) == self.sampler.eq_constr_vec[k])
                # lbg = np.append(lbg, np.zeros((self.sampler.ng_eq[k], 1)))
                # ubg = np.append(ubg, np.zeros((self.sampler.ng_eq[k], 1)))
                lbg = np.append(lbg, self.sampler.eq_constr_vec[k])
                ubg = np.append(ubg, self.sampler.eq_constr_vec[k])
            
            # inequality constraints
            if self.sampler.ng_ineq[k] > 0:
                self.opti.subject_to(self.sampler.lb[k] <= (mtimes(self.sampler.ineq_constr_matrix[k], ww[k]) <= self.sampler.ub[k]))
                lbg = np.append(lbg, self.sampler.lb[k])
                ubg = np.append(ubg, self.sampler.ub[k])

            # objective
            obj += 0.5 * mtimes(ww[k].T, mtimes(self.sampler.quadratic_cost[k], ww[k])) + mtimes(self.sampler.linear_cost[k].T, ww[k])
        
        # terminal constraint
        if self.sampler.ng_eq[N] > 0:
            self.opti.subject_to(mtimes(self.sampler.eq_constr_matrix[N], xx[N]) == self.sampler.eq_constr_vec[N])
            # lbg = np.append(lbg, np.zeros((self.sampler.ng_eq[N], 1)))
            # ubg = np.append(ubg, np.zeros((self.sampler.ng_eq[N], 1)))
            lbg = np.append(lbg, self.sampler.eq_constr_vec[N])
            ubg = np.append(ubg, self.sampler.eq_constr_vec[N])
        if self.sampler.ng_ineq[N] > 0:
            self.opti.subject_to(self.sampler.lb[N] <= (mtimes(self.sampler.ineq_constr_matrix[N], xx[N]) <= self.sampler.ub[N]))
            lbg = np.append(lbg, self.sampler.lb[N])
            ubg = np.append(ubg, self.sampler.ub[N])
        
        # terminal cost
        obj += 0.5 * mtimes(xx[N].T, mtimes(self.sampler.quadratic_cost[N], xx[N])) + mtimes(self.sampler.linear_cost[N].T, xx[N])
        
        self.opti.minimize(obj)
        
        # no initial guess (x_lin/u_lin are only the linearization point): the
        # SolverSuite sets it, zero in 'zero' mode and the perturbed reference
        # solution in 'warm' mode, like for every other generator

        self.lbg = lbg
        self.ubg = ubg
        self.xx = xx
        self.uu = uu

        self.generated = True
        

    def get_obj_val(self, x_sol):
        assert self.generated
        tmp = Function('tmp', [self.opti.x], [self.opti.f])
        return tmp(x_sol).full().flatten()[0]
        # N = self.N
        # nx = self.nx
        # nu = self.nu
        # obj = 0.0
        # for k in range(N):
        #     xk = x_sol[k * (nx + nu):k * (nx + nu) + nx]
        #     uk = x_sol[k * (nx + nu) + nx:(k + 1) * (nx + nu)]
        #     w_k = np.vstack([xk.reshape(-1, 1), uk.reshape(-1, 1)])
        #     obj += 0.5 * w_k.T @ self.sampler.quadratic_cost[k] @ w_k + self.sampler.linear_cost[k].T @ w_k
        # xN = x_sol[N * (nx + nu):N * (nx + nu) + nx]
        # obj += 0.5 * xN.T @ self.sampler.quadratic_cost[N] @ xN + self.sampler.linear_cost[N].T @ xN
        # return obj

    def get_constraint_violation(self, x_sol):
        """Per-constraint violation max(lbg - g, 0, g - ubg) of x_sol, in opti.g
        order (the constraints the qpsol solvers get with self.lbg / self.ubg)."""
        assert self.generated
        # one Function per generated problem, shared by the x_sol of all solvers
        if getattr(self, '_g_fun_opti', None) is not self.opti:
            self._g_fun = Function('g_fun', [self.opti.x], [self.opti.g])
            self._g_fun_opti = self.opti
        g = self._g_fun(x_sol).full().flatten()
        lbg = np.asarray(self.lbg, dtype=float).flatten()
        ubg = np.asarray(self.ubg, dtype=float).flatten()
        return np.maximum(np.maximum(lbg - g, g - ubg), 0.0)

    def extract_trajectory(self, x_sol):
        N = self.N
        nx = self.nx
        nu = self.nu
        x_traj = [x_sol[k * (nx + nu):k * (nx + nu) + nx] for k in range(N)]
        x_traj.append(x_sol[N * (nx + nu):N * (nx + nu) + nx])
        u_traj = [x_sol[k * (nx + nu) + nx:(k + 1) * (nx + nu)] for k in range(N)]
        return x_traj, u_traj

    def generate_acados(self):
        """Build the equivalent AcadosOcpQp for solving with HPIPM."""

        N = self.N
        nx = self.nx
        nu = self.nu
        qp = AcadosOcpQp(N)

        # dynamics
        for k in range(N):
            nx_k = int(self.sampler.nx[k])
            nx_k1 = int(self.sampler.nx[k + 1])
            nu_k = int(self.sampler.nu[k])
            
            A_k = self.sampler.dynamics_matrix[k][:nx_k1, :nx_k]
            B_k = self.sampler.dynamics_matrix[k][:nx_k1, nx_k:nx_k + nu_k]
            qp.A[k] = A_k
            qp.B[k] = B_k
            qp.b[k] = self.sampler.dynamics_vector[k]  # affine term is the dynamics vector (linearized dynamics)
            
        # constraints
        for k in range(N):
            nx_k = int(self.sampler.nx[k])
            nu_k = int(self.sampler.nu[k])
            
            C_k = np.vstack([
                self.sampler.eq_constr_matrix[k][:,:nx_k],
                self.sampler.ineq_constr_matrix[k][:,:nx_k]
            ])
            D_k = np.vstack([
                self.sampler.eq_constr_matrix[k][:,nx_k:nx_k+nu_k],
                self.sampler.ineq_constr_matrix[k][:,nx_k:nx_k+nu_k]
            ])
            lg_k = np.vstack([
                self.sampler.eq_constr_vec[k],
                self.sampler.lb[k]
            ])
            ug_k = np.vstack([
                self.sampler.eq_constr_vec[k],
                self.sampler.ub[k]
            ])
            qp.C[k] = C_k
            qp.D[k] = D_k
            qp.lg[k] = lg_k
            qp.ug[k] = ug_k
            qp.idxs_rev[k] = -np.ones(C_k.shape[0], dtype=int)
            qp.lg_mask[k] = np.ones(C_k.shape[0])
            qp.ug_mask[k] = np.ones(C_k.shape[0])
            
        # terminal constraints
        nx_N = int(self.sampler.nx[N])
        C_N = np.vstack([
            self.sampler.eq_constr_matrix[N][:,:nx_N],
            self.sampler.ineq_constr_matrix[N][:,:nx_N]
        ])
        lg_N = np.vstack([
            self.sampler.eq_constr_vec[N],
            self.sampler.lb[N]
        ])
        ug_N = np.vstack([
            self.sampler.eq_constr_vec[N],
            self.sampler.ub[N]
        ])
        qp.C[N] = C_N
        qp.lg[N] = lg_N
        qp.ug[N] = ug_N
        qp.idxs_rev[N] = -np.ones(C_N.shape[0], dtype=int)
        qp.lg_mask[N] = np.ones(C_N.shape[0])
        qp.ug_mask[N] = np.ones(C_N.shape[0])
        
        # cost matrices
        for k in range(N+1):
            nx_k = int(self.sampler.nx[k])
            nu_k = int(self.sampler.nu[k])
            Q_k = self.sampler.quadratic_cost[k][:nx_k, :nx_k]
            q_k = self.sampler.linear_cost[k][:nx_k].flatten()
            R_k = self.sampler.quadratic_cost[k][nx_k:nx_k+nu_k, nx_k:nx_k+nu_k]
            r_k = self.sampler.linear_cost[k][nx_k:nx_k+nu_k].flatten()
            S_k = self.sampler.quadratic_cost[k][:nx_k, nx_k:nx_k+nu_k].T
            qp.Q[k] = Q_k
            qp.q[k] = q_k
            qp.R[k] = R_k
            qp.r[k] = r_k
            qp.S[k] = S_k
        
        # terminal cost
        nx_N = int(self.sampler.nx[N])
        Q_N = self.sampler.quadratic_cost[N][:nx_N, :nx_N]
        q_N = self.sampler.linear_cost[N][:nx_N].flatten()
        qp.Q[N] = Q_N
        qp.q[N] = q_N

        self.ocp_acados = qp
        self.generated = True
        
        return
