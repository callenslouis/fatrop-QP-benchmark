"""
Atlas humanoid balance MPC: port of DAOCP's examples/python/atlas.py (the QP of
the paper's Atlas benchmark, github.com/AlbertoZaupa/icra2027_atlasbench).

Linearized Atlas model (data/atlas.npz, from ReLUQP.jl), in deviation
coordinates around (x_ref, u_ref): nx = 58, nu = 29, N = 30, time invariant.
Cost Q = diag(data.Q), R = diag(data.R), terminal DARE solution P. Input bounds
only: -d_u - u_ref <= u <= d_u - u_ref. Initial state dx0 = x0 - x_ref.

Closed loop as upstream (300 steps): the plant is the linear model itself,
x <- A x + B clip(u_0, lbu, ubu).
"""

import numpy as np

from ..ocp_qp_generator import OcpQpData
from .common import Scenario, dare, load_npz


class AtlasScenario(Scenario):
    name = 'atlas'
    default_steps = 300
    closed_loop = True

    def __init__(self, N=30):
        data = load_npz('atlas.npz')
        self.N = N
        self.A = data['A']
        self.B = data['B']
        self.nx, self.nu = self.B.shape
        self.Q = np.diag(data['Q'])
        self.R = np.diag(data['R'])
        self.P = dare(self.A, self.B, self.Q, self.R)
        self.P_stored = data['P']  # only used by check_problems.py
        u_ref = data['u_ref']
        self.lbu = -data['d_u'] - u_ref
        self.ubu = data['d_u'] - u_ref
        self.dx0 = data['x0'] - data['x_ref']
        self.reset()

    def reset(self):
        self.x = self.dx0.copy()

    def qp_data(self, step):
        N = self.N
        return OcpQpData(A=[self.A] * N, B=[self.B] * N,
                         Q=[self.Q] * N + [self.P], R=[self.R] * N,
                         lbu=[self.lbu] * N, ubu=[self.ubu] * N,
                         x0=self.x.copy(), name=f'{self.name}_{step}')

    def advance(self, step, x_traj, u_traj):
        self.x = self.A @ self.x + self.B @ np.clip(u_traj[0], self.lbu, self.ubu)

    def describe(self):
        return f"{self.name}: nx={self.nx}, nu={self.nu}, N={self.N}, input bounds, closed loop (linear plant)"
