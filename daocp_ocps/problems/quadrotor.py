"""
Quadrotor figure-8 reference tracking: port of DAOCP's examples/python/quad_tv.py
and quad_model.py.

Model linearized around hover, implicit-Euler discretization with Ts = 0.02:
A = inv(I - Ts A_c), B = Ts A B_c, nx = 12 ([x, dx, y, dy, z, dz, phi, dphi,
theta, dtheta, psi, dpsi]), nu = 4 rotor thrust deviations from hover, N = 40.
Cost Q = diag(100, 1, 100, 1, 200, 1, 10, 1, 10, 1, 10, 1), R = 0.1 I, terminal
DARE solution; the linear terms q_k = -Q_k x_ref(t + k) follow the figure-8
reference (time varying, as upstream). Input bounds: 0 <= u + u_hover <=
1.8 u_hover. x0 = 0.

Closed loop on the nonlinear model (RK4, one step per Ts) for T = 10 s, i.e.
500 QPs. Deviation from upstream: quad_tv.py propagates
rk4(f, x, clip(u_0 + u_hover, lbu, ubu)), i.e. it clips the absolute thrust
against the deviation bounds, which caps the thrust at 0.8 u_hover. Here the
deviation is clipped and the hover thrust is added afterwards:
rk4(f, x, clip(u_0, lbu, ubu) + u_hover).
"""

import numpy as np

from ..ocp_qp_generator import OcpQpData
from .common import Scenario, dare, rk4

# --- quad_model.py ---------------------------------------------------------
nx = 12
nu = 4
g = 9.81
mass = 1.5
Jx_ = Jy_ = 0.03
Jz_ = 0.06
l = 0.225
c = 0.015
Ts = 0.02

A_c = np.zeros((nx, nx))
A_c[0, 1] = A_c[2, 3] = A_c[4, 5] = A_c[6, 7] = A_c[8, 9] = A_c[10, 11] = 1.0
A_c[1, 8] = g
A_c[3, 6] = -g
B_body = np.zeros((nx, nu))
B_body[5, 0] = 1 / mass
B_body[7, 1] = 1 / Jx_
B_body[9, 2] = 1 / Jy_
B_body[11, 3] = 1 / Jz_
M_mix = np.array([[1, 1, 1, 1],
                  [0, l, 0, -l],
                  [-l, 0, l, 0],
                  [-c, c, -c, c]], dtype=float)
B_c = B_body @ M_mix
A_d = np.linalg.inv(np.eye(nx) - Ts * A_c)
B_d = Ts * A_d @ B_c
u_hover = np.full(nu, g * mass / 4)


def f(x, u):
    """Nonlinear quadrotor dynamics, u = absolute rotor thrusts (quad_model.f)."""
    T = np.sum(u)
    tau_phi = l * (u[1] - u[3])
    tau_th = l * (u[2] - u[0])
    tau_psi = c * (-u[0] - u[2] + u[1] + u[3])
    phi, th, psi = x[6], x[8], x[10]
    sphi, cphi = np.sin(phi), np.cos(phi)
    sth, cth = np.sin(th), np.cos(th)
    spsi, cpsi = np.sin(psi), np.cos(psi)
    dphi, dth, dpsi = x[7], x[9], x[11]
    ddx = T * (spsi * sphi + cpsi * sth * cphi) / mass
    ddy = T * (spsi * sth * cphi - cpsi * sphi) / mass
    ddz = T * cth * cphi / mass - g
    ddphi = (Jy_ - Jz_) / Jx_ * dth * dpsi + tau_phi / Jx_
    ddth = (Jz_ - Jx_) / Jy_ * dpsi * dphi + tau_th / Jy_
    ddpsi = (Jx_ - Jy_) / Jz_ * dphi * dth + tau_psi / Jz_
    return np.array([x[1], ddx, x[3], ddy, x[5], ddz, dphi, ddphi, dth, ddth, dpsi, ddpsi])


def reference(k):
    """Figure-8 reference state at sample k (quad_model.generate_ref, closed form)."""
    t = k * Ts
    x_ref = np.zeros(nx)
    x_ref[0] = 2.0 * np.sin(1.0 * t)
    x_ref[2] = 2.0 * np.sin(2.0 * t) / 2.0
    x_ref[4] = 1.0 + 0.5 * np.sin(0.5 * t)
    return x_ref


class QuadrotorScenario(Scenario):
    name = 'quadrotor'
    default_steps = 500  # T = 10 s at Ts = 0.02
    closed_loop = True

    def __init__(self, N=40):
        self.N = N
        self.nx, self.nu = nx, nu
        self.A, self.B = A_d, B_d
        self.Q = np.diag([100.0, 1, 100, 1, 200, 1, 10, 1, 10, 1, 10, 1])
        self.R = 0.1 * np.eye(nu)
        self.P = dare(self.A, self.B, self.Q, self.R)
        self.Ql = [self.Q] * N + [self.P]
        self.lbu = np.zeros(nu) - u_hover
        self.ubu = 1.8 * u_hover - u_hover
        self.reset()

    def reset(self):
        self.x = np.zeros(nx)

    def qp_data(self, step):
        N = self.N
        q = [-self.Ql[k] @ reference(step + k) for k in range(N + 1)]
        return OcpQpData(A=[self.A] * N, B=[self.B] * N, Q=self.Ql, R=[self.R] * N, q=q,
                         lbu=[self.lbu] * N, ubu=[self.ubu] * N,
                         x0=self.x.copy(), name=f'{self.name}_{step}')

    def advance(self, step, x_traj, u_traj):
        u_abs = np.clip(u_traj[0], self.lbu, self.ubu) + u_hover
        self.x = rk4(f, self.x, u_abs, Ts)

    def describe(self):
        return (f"{self.name}: nx={self.nx}, nu={self.nu}, N={self.N}, input bounds, time-varying q, "
                f"closed loop (nonlinear RK4 plant)")
