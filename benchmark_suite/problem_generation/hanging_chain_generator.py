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


class ChainMassModel:
    def __init__(self, n_mass=5, m=0.033, D=1.0, L=0.033,
                 g=np.array([0.0, 0.0, -9.81]), Ts=0.2, n_rk4=5,
                 wall_pos=np.array([0.0, 0.0, 0.0])):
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
        self.wall_pos = wall_pos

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
        p_full = [self.wall_pos] + p  # p_full[0] = wall, p_full[i] = mass i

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
                x_guess[6 * i:6 * i + 3] = (1 - alpha) * self.wall_pos + alpha * np.asarray(p_last)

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
                 Q_weight=1.0, R_weight=1e-1, Qf_weight=10.0,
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

    def generate(self, x0, x_ref, u_ref, x_lin, u_lin):
        """
        x0:    current (measured/simulated) state, enforced as initial condition.
        x_ref: reference state to track (constant over the horizon here).
        u_ref: reference control.
        x_lin: list of N+1 linearization states (previous solution, shifted).
        u_lin: list of N linearization controls (previous solution, shifted).
        """
        N = self.N
        nx = self.nx
        nu = self.nu
        model = self.model

        opti = Opti()
        # variables must be created in stage order (x0, u0, x1, u1, ..., xN)
        # so that the flat decision vector opti.x matches the layout assumed
        # by extract_trajectory()/get_obj_val() and the acados QP export.
        xx = []
        uu = []
        for _ in range(N):
            xx.append(opti.variable(nx))
            uu.append(opti.variable(nu))
        xx.append(opti.variable(nx))

        lbg = []
        ubg = []

        # initial condition
        opti.subject_to(xx[0] == x0)
        lbg += list(np.asarray(x0).flatten())
        ubg += list(np.asarray(x0).flatten())

        dynamics_matrix = []
        dynamics_offset = []
        obj = 0.0
        for k in range(N):
            x_bar = np.asarray(x_lin[k]).flatten()
            u_bar = np.asarray(u_lin[k]).flatten()
            x_next_bar, A_k, B_k = model.f_disc_jac(x_bar, u_bar)
            x_next_bar = np.asarray(x_next_bar).flatten()
            A_k = np.asarray(A_k)
            B_k = np.asarray(B_k)

            b_k = x_next_bar - A_k @ x_bar - B_k @ u_bar

            opti.subject_to(
                xx[k + 1] == x_next_bar
                + A_k @ (xx[k] - x_bar)
                + B_k @ (uu[k] - u_bar))
            lbg += list(b_k)
            ubg += list(b_k)

            dynamics_matrix.append(np.hstack([A_k, B_k]))
            dynamics_offset.append(b_k)

            # input bounds
            opti.subject_to(-self.u_max <= (uu[k] <= self.u_max))
            lbg += [-self.u_max] * nu
            ubg += [self.u_max] * nu

            dx = xx[k] - x_ref
            du = uu[k] - u_ref
            obj += 0.5 * dx.T @ self.Q @ dx + 0.5 * du.T @ self.R @ du

        dxN = xx[N] - x_ref
        obj += 0.5 * dxN.T @ self.Qf @ dxN

        opti.minimize(obj)

        for k in range(N + 1):
            opti.set_initial(xx[k], x_lin[k])
        for k in range(N):
            opti.set_initial(uu[k], u_lin[k])

        self.opti = opti
        self.lbg = lbg
        self.ubg = ubg
        self.xx = xx
        self.uu = uu
        self.dynamics_matrix = dynamics_matrix
        self.dynamics_offset = dynamics_offset
        self.x_ref = np.asarray(x_ref).flatten()
        self.u_ref = np.asarray(u_ref).flatten()

        self._build_sampler(x0)
        self.generated = True

    def _build_sampler(self, x0):
        """Populate a sampler-like namespace so AcadosSolver (HPIPM) can
        also consume this problem, mirroring OptiGenerator's convention."""
        N = self.N
        nx = self.nx
        nu = self.nu
        s = SimpleNamespace()
        s.N = N
        s.nx = np.array([nx] * N + [nx], dtype=np.int64)
        s.nu = np.array([nu] * N + [0], dtype=np.int64)
        s.fixed_size = True
        self.sampler = s

    def get_obj_val(self, x_sol):
        N = self.N
        nx = self.nx
        nu = self.nu
        obj = 0.0
        for k in range(N):
            xk = x_sol[k * (nx + nu):k * (nx + nu) + nx]
            uk = x_sol[k * (nx + nu) + nx:(k + 1) * (nx + nu)]
            dx = xk - self.x_ref
            du = uk - self.u_ref
            obj += 0.5 * dx @ self.Q @ dx + 0.5 * du @ self.R @ du
        xN = x_sol[N * (nx + nu):N * (nx + nu) + nx]
        dxN = xN - self.x_ref
        obj += 0.5 * dxN @ self.Qf @ dxN
        return obj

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
        from acados_template import AcadosOcpQp

        N = self.N
        nx = self.nx
        nu = self.nu
        qp = AcadosOcpQp(N)

        for k in range(N):
            AB = self.dynamics_matrix[k]
            qp.A[k] = AB[:, :nx]
            qp.B[k] = AB[:, nx:nx + nu]
            qp.b[k] = self.dynamics_offset[k]

            # input bounds -u_max <= u_k <= u_max
            qp.idxb[k] = np.arange(nu)
            qp.lbu[k] = -self.u_max * np.ones(nu)
            qp.ubu[k] = self.u_max * np.ones(nu)
            qp.lbx[k] = np.array([])
            qp.ubx[k] = np.array([])
            qp.idxs_rev[k] = -np.ones(nu, dtype=int)
            qp.lbu_mask[k] = np.ones(nu)
            qp.ubu_mask[k] = np.ones(nu)
            qp.lbx_mask[k] = np.array([])
            qp.ubx_mask[k] = np.array([])

            qp.Q[k] = self.Q
            qp.q[k] = -self.Q @ self.x_ref
            qp.R[k] = self.R
            qp.r[k] = -self.R @ self.u_ref
            qp.S[k] = np.zeros((nu, nx))

        qp.Q[N] = self.Qf
        qp.q[N] = -self.Qf @ self.x_ref
        qp.lbx[N] = np.array([])
        qp.ubx[N] = np.array([])
        qp.idxb[N] = np.array([], dtype=int)
        qp.idxs_rev[N] = np.array([], dtype=int)
        qp.lbu_mask[N] = np.array([])
        qp.ubu_mask[N] = np.array([])
        qp.lbx_mask[N] = np.array([])
        qp.ubx_mask[N] = np.array([])

        # stage 0 has both the fixed initial state (x_0 == measured state,
        # as an equality bound) and the input bounds: idxb indexes into the
        # combined [u_0; x_0] stage vector, so x indices are offset by nu
        x0 = np.array(self.lbg[:nx])
        qp.idxb[0] = np.concatenate([np.arange(nu), nu + np.arange(nx)])
        qp.lbu[0] = -self.u_max * np.ones(nu)
        qp.ubu[0] = self.u_max * np.ones(nu)
        qp.lbx[0] = x0
        qp.ubx[0] = x0
        qp.idxs_rev[0] = -np.ones(nu + nx, dtype=int)
        qp.lbu_mask[0] = np.ones(nu)
        qp.ubu_mask[0] = np.ones(nu)
        qp.lbx_mask[0] = np.ones(nx)
        qp.ubx_mask[0] = np.ones(nx)
        qp.idxe[0] = nu + np.arange(nx)  # only the x part is an equality bound

        self.ocp_acados = qp
        return qp
