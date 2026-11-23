"""
Quadruped with a manipulator on its back: port of DAOCP's
examples/python/quadruped.py (in the stage layout of DAOCP's
tests/test_examples.py, which the solver wrapper accepts).

Data/quadruped.npz (from ReLUQP.jl): nx = 52, nu = 32 (20 joint torques + 12
contact forces), N = 15, time invariant.
  - cost: Q, R from the file, terminal DARE solution (the file's own 'P' is a
    different matrix and is not used, as upstream)
  - torque bounds on u[0:20] (the last 20 entries of the file's l / u); the
    contact forces u[20:32] have no bounds
  - 20 normal-force / friction rows C_nf u >= l_nf (upper bound inf) at
    stages 0..N-1
  - 12 pinned-foot equalities Cd x = 0 at stages 1..N (not at stage 0: x0 is
    data and violates them by ~1e-2)

Open loop as upstream: step t solves the QP for the recorded state
x0 = dX[52 t : 52 (t+1)], t = 0..299 (dX holds 400 states plus zero padding).
"""

import numpy as np

from ..ocp_qp_generator import OcpQpData
from .common import Scenario, dare, load_npz


class QuadrupedArmScenario(Scenario):
    name = 'quadruped_arm'
    default_steps = 300
    closed_loop = False

    def __init__(self, N=15):
        data = load_npz('quadruped.npz')
        self.N = N
        self.A = data['Ad']
        self.B = data['Bd']
        self.nx, self.nu = self.B.shape
        self.Q = data['Q']
        self.R = data['R']
        self.P = dare(self.A, self.B, self.Q, self.R)

        n_tau = 20
        self.lbu = np.full(self.nu, -np.inf)
        self.ubu = np.full(self.nu, np.inf)
        self.lbu[:n_tau] = data['l'][-n_tau:]
        self.ubu[:n_tau] = data['u'][-n_tau:]

        # C_pf / C_nf act on [u; x]; the dropped blocks are zero (checked)
        C_pf, C_nf = data['C_pf'], data['C_nf']
        assert not np.any(C_pf[:, :self.nu]) and not np.any(C_nf[:, self.nu:]), \
            "unexpected quadruped.npz constraint structure"
        self.Cx_eq = C_pf[:, self.nu:]
        self.Du_ineq = C_nf[:, :self.nu]
        self.l_nf = data['l_nf']

        self.dX = data['dX']
        # the last stored state is zero padding (not a recorded state)
        self.n_states = self.dX.size // self.nx - 1
        self.max_steps = self.n_states

        n_eq, n_nf = self.Cx_eq.shape[0], self.Du_ineq.shape[0]
        self.C, self.D, self.lg, self.ug = [], [], [], []
        for t in range(N + 1):
            C_rows, D_rows, lo, hi = [], [], [], []
            if t < N:
                C_rows.append(np.zeros((n_nf, self.nx)))
                D_rows.append(self.Du_ineq)
                lo.append(self.l_nf)
                hi.append(np.full(n_nf, np.inf))
            if t > 0:
                C_rows.append(self.Cx_eq)
                D_rows.append(np.zeros((n_eq, self.nu)))
                lo.append(np.zeros(n_eq))
                hi.append(np.zeros(n_eq))
            self.C.append(np.vstack(C_rows))
            self.D.append(np.vstack(D_rows) if t < N else None)
            self.lg.append(np.concatenate(lo))
            self.ug.append(np.concatenate(hi))

    def qp_data(self, step):
        assert 0 <= step < self.n_states, f"quadruped_arm has {self.n_states} recorded states"
        N = self.N
        x0 = self.dX[step * self.nx:(step + 1) * self.nx]
        return OcpQpData(A=[self.A] * N, B=[self.B] * N,
                         Q=[self.Q] * N + [self.P], R=[self.R] * N,
                         lbu=[self.lbu] * N, ubu=[self.ubu] * N,
                         C=self.C, D=self.D, lg=self.lg, ug=self.ug,
                         x0=x0.copy(), name=f'{self.name}_{step}')

    def describe(self):
        return (f"{self.name}: nx={self.nx}, nu={self.nu}, N={self.N}, torque bounds, "
                f"{self.Du_ineq.shape[0]} friction rows, {self.Cx_eq.shape[0]} pinned-foot equalities, "
                f"open loop over recorded states")
