"""
SYNTHETIC Go2 convex MPC, with the QP structure of the DAOCP paper's quadruped
benchmark (github.com/AlbertoZaupa/dfki-quad-daocp, branch daocp-benchmark,
ws/src/controllers/src/mit_controller/mpc.cpp; MIT-cheetah style convex MPC).

The paper's QPs only exist inside the ROS2 simulation (contacts, footholds and
states come from the simulator and whole-body controller). Here the QP matrices
are built exactly as in mpc.cpp, but the gait, the footholds, the reference and
the plant are a scripted simplification, so the QP *sequence* is synthetic.

QP (mpc.cpp), dt = 0.05, N = 20:
  - state x = [roll, pitch, yaw, p (3), omega_world (3), v (3), g] (nx = 13),
    input = ground reaction forces of the feet fl, fr, bl, br (nu = 12)
  - A = I; A[3:6, 9:12] = dt I; A[11, 12] = -dt; A[0:3, 6:9] = dt R(psi),
    psi = current yaw (same A at every stage), R(psi) = [[c, s, 0], [-s, c, 0],
    [0, 0, 1]] (MPC::GetR)
  - B_k[9:12, 3f:3f+3] = dt/m I for all feet; B_k[6:9, 3f:3f+3] =
    inv(R I_body R') skew(r_fk) dt if foot f is in contact at step k (else 0),
    R = R(desired yaw at k), r_fk = foothold - reference CoM position at k
  - cost: Q = diag(state weights, 0) at every stage incl. the terminal one,
    R = alpha I, q_k = -Q x_target,k, no S
  - input bounds: in contact fx, fy in [-fmax, fmax], fz in [fmin, fmax]; in
    swing all three fixed to 0 (lb == ub); friction pyramid as general rows
    on u only (16 per stage, k < N), one-sided (the +-99999999 of mpc.cpp are
    +-inf here); no terminal constraints; x0 fixed (x0[12] = 9.8067)
  - Go2 parameters (QuadModelSymbolic UNITREE_QUAD, mit_controller_sim_go2.yaml):
    m = 15.019, I_body below, mu = 0.6, fmin = 0, fmax = 400, alpha = 1e-5,
    stand / move state weights, shoulder positions

Synthetic part:
  - t < t_stand: all feet in contact, stand weights, reference = initial pose
  - then a trot (period 0.5 s, duty factor 0.5, phase offsets {0, .5, .5, 0}),
    move weights, forward speed v_fwd and yaw rate ramped up over t_ramp; the
    reference height stays at 0.30 m
  - foothold of a stance phase: shoulder position at mid-stance of the
    reference trajectory (rotated by the reference yaw), on the ground z = 0;
    feet that are still planted from the stand phase keep the stand foothold
  - plant: the stage-0 model of the QP, x <- A x + B_0 clip(u_0, lbu_0, ubu_0)
  - one QP per dt (the paper's controller runs at 100 Hz with dt = 0.05)
"""

import numpy as np

from ..ocp_qp_generator import OcpQpData
from .common import Scenario

NX, NU = 13, 12
GRAVITY = 9.8067
MASS = 15.019
I_BODY = np.array([[0.202755, 0.00012166, -0.0143742],
                   [0.00012166, 0.490926, -3.12e-05],
                   [-0.0143742, -3.12e-05, 0.52697]])
MU = 0.6
FMIN, FMAX = 0.0, 400.0
ALPHA = 1e-5
#                      roll, pitch, yaw, x,   y,   z,   wx,  wy,  wz,  vx,  vy,  vz
STAND_WEIGHTS = np.array([30.0, 30.0, 30.0, 30.0, 30.0, 30.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
MOVE_WEIGHTS = np.array([20.0, 200.0, 50.0, 0.0001, 0.0001, 100.0, 0.2, 0.2, 0.8, 20.0, 20.0, 0.3])
FEET = ('fl', 'fr', 'bl', 'br')
SHOULDERS = np.array([[0.167, 0.1738, 0.0],
                      [0.167, -0.1738, 0.0],
                      [-0.197, 0.1738, 0.0],
                      [-0.197, -0.1738, 0.0]])
PHASE_OFFSETS = (0.0, 0.5, 0.5, 0.0)


def mpc_R(psi, multiply_with=1.0):
    """MPC::GetR: [[c, s, 0], [-s, c, 0], [0, 0, 1]] * multiply_with."""
    c, s = np.cos(psi), np.sin(psi)
    return multiply_with * np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])


def rot_z(psi):
    """Proper rotation about z (body -> world)."""
    c, s = np.cos(psi), np.sin(psi)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def skew(v):
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def get_A(psi, dt):
    A = np.eye(NX)
    A[3:6, 9:12] = dt * np.eye(3)
    A[11, 12] = -dt
    A[0:3, 6:9] = mpc_R(psi, dt)
    return A


def get_B(psi, r, contact, dt, m=MASS, inertia=I_BODY):
    B = np.zeros((NX, NU))
    R = mpc_R(psi)
    I_rot_inv = np.linalg.inv(R @ inertia @ R.T)
    for f in range(4):
        B[9:12, 3 * f:3 * f + 3] = dt / m * np.eye(3)
        if contact[f]:
            B[6:9, 3 * f:3 * f + 3] = I_rot_inv @ skew(r[f]) * dt
    return B


def get_friction_rows(mu=MU):
    """MPC::GetC / GetCbounds: per foot fx - mu fz <= 0, fx + mu fz >= 0,
    fy - mu fz <= 0, fy + mu fz >= 0."""
    D = np.zeros((16, NU))
    lg = np.zeros(16)
    ug = np.zeros(16)
    for f in range(4):
        D[4 * f:4 * f + 4, 3 * f:3 * f + 3] = [[1, 0, -mu], [1, 0, mu], [0, 1, -mu], [0, 1, mu]]
        lg[4 * f:4 * f + 4] = [-np.inf, 0.0, -np.inf, 0.0]
        ug[4 * f:4 * f + 4] = [0.0, np.inf, 0.0, np.inf]
    return D, lg, ug


def get_u_bounds(contact, fmin=FMIN, fmax=FMAX):
    lb = np.zeros(NU)
    ub = np.zeros(NU)
    for f in range(4):
        if contact[f]:
            lb[3 * f:3 * f + 3] = [-fmax, -fmax, fmin]
            ub[3 * f:3 * f + 3] = [fmax, fmax, fmax]
    return lb, ub


class Go2Scenario(Scenario):
    name = 'go2'
    default_steps = 300
    closed_loop = True

    def __init__(self, N=20, dt=0.05, height=0.30, t_stand=1.0, t_ramp=1.0,
                 v_fwd=0.5, yaw_rate=0.2, gait_period=0.5, duty_factor=0.5):
        self.N = N
        self.nx, self.nu = NX, NU
        self.dt = dt
        self.height = height
        self.v_fwd = v_fwd
        self.yaw_rate = yaw_rate
        # gait in integer samples (avoids floating-point phase boundaries)
        self.j_stand = int(round(t_stand / dt))
        self.j_ramp = max(int(round(t_ramp / dt)), 1)
        self.P = int(round(gait_period / dt))
        self.Dty = int(round(duty_factor * self.P))
        self.offsets = [int(round(o * self.P)) for o in PHASE_OFFSETS]
        assert abs(self.P * dt - gait_period) < 1e-9 and abs(self.Dty - duty_factor * self.P) < 1e-9 and \
            all(abs(o - p * self.P) < 1e-9 for o, p in zip(self.offsets, PHASE_OFFSETS)), \
            "gait period, duty factor and phase offsets must be whole numbers of samples"
        self.D_fric, self.lg_fric, self.ug_fric = get_friction_rows()
        self._ref_len = 0
        self._extend_reference(400 + N)
        self.reset()

    # ------------------------------------------------------------------
    # reference trajectory (sampled at dt)
    # ------------------------------------------------------------------
    def _extend_reference(self, n):
        """Reference samples 0..n-1: yaw, yaw rate, CoM position and velocity."""
        if n <= self._ref_len:
            return
        n = max(n, 2 * self._ref_len)
        yaw = np.zeros(n)
        yaw_rate = np.zeros(n)
        p = np.zeros((n, 3))
        v = np.zeros((n, 3))
        p[0] = [0.0, 0.0, self.height]
        for j in range(n):
            rho = np.clip((j - self.j_stand) / self.j_ramp, 0.0, 1.0)
            yaw_rate[j] = rho * self.yaw_rate
            v[j] = rot_z(yaw[j]) @ np.array([rho * self.v_fwd, 0.0, 0.0])
            if j + 1 < n:
                yaw[j + 1] = yaw[j] + self.dt * yaw_rate[j]
                p[j + 1] = p[j] + self.dt * v[j]
        self.ref_yaw, self.ref_yaw_rate, self.ref_p, self.ref_v = yaw, yaw_rate, p, v
        self._ref_len = n

    def _ref_at(self, j):
        """(yaw, p) of the reference at a possibly fractional sample j."""
        self._extend_reference(int(np.ceil(j)) + 2)
        idx = np.arange(self._ref_len)
        yaw = np.interp(j, idx, self.ref_yaw)
        p = np.array([np.interp(j, idx, self.ref_p[:, i]) for i in range(3)])
        return yaw, p

    def contact(self, j):
        """Contact flags of the 4 feet at sample j."""
        if j < self.j_stand:
            return [True] * 4
        tau = j - self.j_stand
        return [((tau - o) % self.P) < self.Dty for o in self.offsets]

    def foothold(self, f, j):
        """World position of foot f, which is in contact at sample j."""
        tau = j - self.j_stand
        phase = (tau - self.offsets[f]) % self.P if tau >= 0 else None
        # a stance that started at tau = 0 continues the stand-phase contact
        if tau < 0 or tau - phase <= 0:
            j_mid = 0.0  # still planted from the stand phase
        else:
            j_mid = self.j_stand + (tau - phase) + self.Dty / 2.0
        yaw, p = self._ref_at(j_mid)
        foot = p + rot_z(yaw) @ SHOULDERS[f]
        foot[2] = 0.0
        return foot

    def target(self, j):
        self._extend_reference(j + 2)
        x = np.zeros(NX)
        x[2] = self.ref_yaw[j]
        x[3:6] = self.ref_p[j]
        x[8] = self.ref_yaw_rate[j]
        x[9:12] = self.ref_v[j]
        return x  # x[12] = 0 (and weight 0), as in mpc.cpp

    # ------------------------------------------------------------------
    # Scenario interface
    # ------------------------------------------------------------------
    def reset(self):
        self.x = np.zeros(NX)
        self.x[5] = self.height
        self.x[12] = GRAVITY
        self._stage0 = None

    def qp_data(self, step):
        N, dt = self.N, self.dt
        self._extend_reference(step + N + 2)
        weights = STAND_WEIGHTS if step < self.j_stand else MOVE_WEIGHTS
        Q = np.diag(np.append(weights, 0.0))
        R = ALPHA * np.eye(NU)
        A = get_A(self.x[2], dt)  # current yaw, same A over the horizon
        Bs, lbu, ubu = [], [], []
        for k in range(N):
            j = step + k
            contact = self.contact(j)
            r = [self.foothold(f, j) - self.ref_p[j] if contact[f] else np.zeros(3) for f in range(4)]
            Bs.append(get_B(self.ref_yaw[j], r, contact, dt))
            lb, ub = get_u_bounds(contact)
            lbu.append(lb)
            ubu.append(ub)
        q = [-Q @ self.target(step + k) for k in range(N + 1)]
        C = [np.zeros((16, NX))] * N + [None]
        D = [self.D_fric] * N + [None]
        lg = [self.lg_fric] * N + [None]
        ug = [self.ug_fric] * N + [None]
        self._stage0 = (step, A, Bs[0], lbu[0], ubu[0])
        return OcpQpData(A=[A] * N, B=Bs, Q=[Q] * (N + 1), R=[R] * N, q=q,
                         lbu=lbu, ubu=ubu, C=C, D=D, lg=lg, ug=ug,
                         x0=self.x.copy(), name=f'{self.name}_{step}')

    def structure_data(self):
        """Pattern of every go2 QP: all feet in contact (B[6:9] blocks present,
        input bounds lb < ub) at a generic yaw (A[0:3, 6:9] = dt R(psi) has exact
        zeros at psi = 0), so the structure is fixed over the gait; swing feet
        are inequality rows with lb == ub == 0 at the steps they are in swing."""
        N, dt, psi = self.N, self.dt, 0.3
        r = [rot_z(psi) @ SHOULDERS[f] - np.array([0.0, 0.0, self.height]) for f in range(4)]
        contact = [True] * 4
        lb, ub = get_u_bounds(contact)
        Q = np.diag(np.append(STAND_WEIGHTS, 0.0))
        return OcpQpData(A=[get_A(psi, dt)] * N, B=[get_B(psi, r, contact, dt)] * N,
                         Q=[Q] * (N + 1), R=[ALPHA * np.eye(NU)] * N,
                         lbu=[lb] * N, ubu=[ub] * N,
                         C=[np.zeros((16, NX))] * N + [None], D=[self.D_fric] * N + [None],
                         lg=[self.lg_fric] * N + [None], ug=[self.ug_fric] * N + [None],
                         x0=np.zeros(NX), name=f'{self.name}_structure')

    def advance(self, step, x_traj, u_traj):
        assert self._stage0 is not None and self._stage0[0] == step, "advance() must follow qp_data(step)"
        _, A, B0, lb, ub = self._stage0
        self.x = A @ self.x + B0 @ np.clip(u_traj[0], lb, ub)

    def describe(self):
        return (f"{self.name} (synthetic): nx={NX}, nu={NU}, N={self.N}, stage-varying B, friction rows, "
                f"swing forces fixed to 0, stand {self.j_stand * self.dt:.1f} s then trot "
                f"(v={self.v_fwd} m/s, yaw rate={self.yaw_rate} rad/s), closed loop (linear plant)")
