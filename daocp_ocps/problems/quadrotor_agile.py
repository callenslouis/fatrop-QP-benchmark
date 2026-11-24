"""
Agile quadrotor reference tracking, the DAOCP paper's quadrotor benchmark
(arXiv 2609.33451, Sec. "Quadrotor reference tracking"): port of
github.com/AlbertoZaupa/icra2027_quadbench (commit 8a482b2): tools/generate_model.py,
src/model.cpp, src/trajectory.cpp, src/acados_solver.cpp, src/benchmark.cpp.
Model and trajectories after Sun et al., "A Comparative Study of Nonlinear MPC
and Differential-Flatness-Based Control for Quadrotor Agile Flight", T-RO 2022.

Upstream controller: acados SQP-RTI NMPC (one QP per control step); the QP
solvers of the paper solve its RTI QPs. Those QPs are generated here exactly as
acados builds them (Gauss-Newton, delta form), with the RTI loop around them:
  - state x = [p (3), q = (w, x, y, z) (4, not normalized in the model),
    v world (3), omega body (3)] (nx = 13), u = 4 rotor thrusts (nu = 4)
  - dynamics: rigid body with rotor drag f_b = [-d_x vb_x, -d_y vb_y,
    -d_z vb_z + k_h (vb_x^2 + vb_y^2)], vb = R' v; m = 0.75, J = diag(0.0025,
    0.0021, 0.0043), d = (0.26, 0.28, 0.42), k_h = 0.018, arm 0.14 at
    beta = 56 deg, kappa = 2.37e-8 / 1.51e-6
  - N = 20 shooting intervals of 0.05 s (1 s horizon), ERK 4 stages, 1 step
    (one RK4 step): A_k, B_k = exact Jacobians of the RK4 map at the
    linearization point (x_k, u_k), b_k = RK4(x_k, u_k) - x_{k+1}
  - NONLINEAR_LS cost (scaling 1), y = [p, vec(q (x) conj(q_ref)), v, omega, u]
    with W = diag(200, 200, 500, 5, 5, 200, 1 (x6), 6 (x4)); terminal y_e =
    y without u, W_e = first 12 weights. QP Hessian J' W J (Gauss-Newton, no
    regularization), gradient J' W (y - y_ref); y_ref = flat reference (p, 0,
    v, omega, per-rotor feedforward thrust), q_ref = cost parameter
  - bounds: 0 <= u <= 8.5 (k < N), |omega_x|, |omega_y| <= 10, |omega_z| <= 4
    (k = 1..N), x_0 fixed; all in delta form (lb - x_k, ub - x_k, x0 = x_meas
    - x_0)
  - QP variables are the deltas (dx, du) of the RTI iterate, as in acados;
    advance() applies the full step (x_k += dx_k, u_k += du_k), sends u_0 to
    the plant and shifts the iterate (shiftWarmStart: linear interpolation by
    Tc / Ts = 0.2 of a stage, quaternions nlerp-ed; x_N and u_{N-1} set to the
    reference at t + Tc + N Ts)
  - control at 100 Hz (Tc = 0.01): one QP per 0.01 s, horizon reference
    sampled at t + i 0.05 (i = 0..N)
  - plant: the same nonlinear model, RK4 with steps of 0.002 s and the
    quaternion normalized after every step; ideal state feedback
  - start: x = reference(0) with the body rates clamped to the bounds; first
    iterate = reference horizon (rates clamped to the bounds, thrusts clamped
    to [0, 8.5])
  - reference (Sun et al. Eq. 36), horizontal ellipse p(t) = [r_max sin(kt),
    r_min cos(kt), 5], r_max = V^2 / a, r_min = r_max / n, k = a / V, heading
    towards the center; attitude, body rates and thrust from differential
    flatness with rotor drag (trajectory.cpp)
  - 5 laps (README default): ceil(5 * 2 pi / k / 0.01) QPs

Trajectories (names as in the upstream code):
  quadrotor_challenging  V = 15 m/s, a = 30 m/s^2, n = 2: dynamically
                         feasible but challenging (Table "feasible trajectory")
  quadrotor_daocp_worst  V = 15 m/s, a = 60 m/s^2, n = 1: dynamically
                         infeasible (needs ~46 N of thrust, max 34 N), the case
                         where DAOCP did worst (Table "infeasible trajectory")
The paper text swaps n (feasible: n = 1, infeasible: n = 2); the code is
followed. Both pairs are feasible / infeasible in Sun et al.'s Table IV.

Deviations from upstream:
  - upstream times acados' time_tot (linearization + RTI bookkeeping + QP);
    this benchmark times the QP solve only
  - the applied control is clipped to [0, 8.5] before it enters the plant
    (upstream marks a run as failed if it leaves the bounds by more than 1e-7)
  - upstream aborts a run when the plant leaves the box |x| <= r_max + 5,
    |y| <= r_min + 5, |z - 5| <= 5 (crashCondition); here the plant state is
    then set to NaN, which stops the solver's loop in run_daocp_benchmark.py
  - warm starting is the benchmark's own (shifted QP solution), not acados'
    (qp_warm_start = 1: unshifted previous QP solution / working set)
"""

import numpy as np

from ..ocp_qp_generator import OcpQpData
from .common import Scenario

# --- model.hpp / generate_model.py --------------------------------------------
NX, NU = 13, 4
N_DEFAULT = 20
TS = 0.05          # shooting interval (kHorizonDt)
TC = 0.01          # control period (kControlDt)
TP = 0.002         # plant RK4 step (kPlantDt)
MASS = 0.75
GRAVITY = 9.81
INERTIA = np.array([0.0025, 0.0021, 0.0043])
DRAG = np.array([0.26, 0.28, 0.42])
H_DRAG = 0.018
ARM = 0.14
BETA = 56.0 * np.pi / 180.0
KAPPA = 2.37e-8 / 1.51e-6
THRUST_MIN, THRUST_MAX = 0.0, 8.5
RATE_MAX = np.array([10.0, 10.0, 4.0])
ALTITUDE = 5.0
_LX, _LY = ARM * np.sin(BETA), ARM * np.cos(BETA)
# torque = M_TAU @ u (rotorTorque)
M_TAU = np.array([[_LX, -_LX, -_LX, _LX],
                  [-_LY, -_LY, _LY, _LY],
                  [KAPPA, -KAPPA, KAPPA, -KAPPA]])
# acados_solver.cpp: W of y = [p, q_err, v, omega, u]
W_DIAG = np.array([200.0, 200.0, 500.0, 5.0, 5.0, 200.0,
                   1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 6.0, 6.0, 6.0, 6.0])

TRAJECTORIES = {  # trajectory.cpp: trajectoryConfig
    'challenging': dict(vmax=15.0, amax=30.0, ellipticity=2.0, plane='horizontal'),
    'daocp-worst': dict(vmax=15.0, amax=60.0, ellipticity=1.0, plane='horizontal'),
}


# --- small quaternion / vector helpers (math.hpp) -----------------------------
def skew(a):
    return np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])


def quat_mul(a, b):
    return np.array([a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
                     a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
                     a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
                     a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0]])


def quat_left(a):
    """Matrix of b -> a (x) b."""
    return np.array([[a[0], -a[1], -a[2], -a[3]],
                     [a[1], a[0], -a[3], a[2]],
                     [a[2], a[3], a[0], -a[1]],
                     [a[3], -a[2], a[1], a[0]]])


def quat_right(b):
    """Matrix of a -> a (x) b."""
    return np.array([[b[0], -b[1], -b[2], -b[3]],
                     [b[1], b[0], b[3], -b[2]],
                     [b[2], -b[3], b[0], b[1]],
                     [b[3], b[2], -b[1], b[0]]])


def rotation(q):
    """Body -> world rotation of a (not necessarily unit) quaternion, as the
    controller model (no normalization)."""
    w, x, y, z = q
    return np.array([[w * w + x * x - y * y - z * z, 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), w * w - x * x + y * y - z * z, 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), w * w - x * x - y * y + z * z]])


def quaternion_from_rotation(r):
    """model.cpp: quaternionFromRotation (scalar first, normalized)."""
    trace = r[0, 0] + r[1, 1] + r[2, 2]
    if trace > 0.0:
        s = 2.0 * np.sqrt(max(0.0, trace + 1.0))
        q = [0.25 * s, (r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s]
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = 2.0 * np.sqrt(max(0.0, 1.0 + r[0, 0] - r[1, 1] - r[2, 2]))
        q = [(r[2, 1] - r[1, 2]) / s, 0.25 * s, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s]
    elif r[1, 1] > r[2, 2]:
        s = 2.0 * np.sqrt(max(0.0, 1.0 + r[1, 1] - r[0, 0] - r[2, 2]))
        q = [(r[0, 2] - r[2, 0]) / s, (r[0, 1] + r[1, 0]) / s, 0.25 * s, (r[1, 2] + r[2, 1]) / s]
    else:
        s = 2.0 * np.sqrt(max(0.0, 1.0 + r[2, 2] - r[0, 0] - r[1, 1]))
        q = [(r[1, 0] - r[0, 1]) / s, (r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, 0.25 * s]
    q = np.array(q)
    return q / np.linalg.norm(q)


def _normalized(a):
    n = np.linalg.norm(a)
    assert n > 1e-14, "cannot normalize a near-zero vector"
    return a / n


def _normalized_derivative(a, adot):
    n = np.linalg.norm(a)
    assert n > 1e-14, "singular normalized-vector derivative"
    ahat = a / n
    return (adot - ahat * (ahat @ adot)) / n


# --- dynamics (generate_model.py f_expl == model.cpp dynamics) ----------------
def f(x, u):
    q, v, w = x[3:7], x[7:10], x[10:13]
    R = rotation(q)
    vb = R.T @ v
    f_body = np.array([-DRAG[0] * vb[0], -DRAG[1] * vb[1],
                       -DRAG[2] * vb[2] + H_DRAG * (vb[0] ** 2 + vb[1] ** 2)])
    acc = R @ (f_body + np.array([0.0, 0.0, np.sum(u)])) / MASS - np.array([0.0, 0.0, GRAVITY])
    qdot = 0.5 * quat_mul(q, np.array([0.0, *w]))
    wdot = (M_TAU @ u - np.cross(w, INERTIA * w)) / INERTIA
    return np.concatenate([v, qdot, acc, wdot])


def f_jac(x, u):
    """f(x, u) and its exact Jacobians (13 x 13, 13 x 4)."""
    q, v, w = x[3:7], x[7:10], x[10:13]
    qw, qv = q[0], q[1:4]
    R = rotation(q)
    vb = R.T @ v
    f_body = np.array([-DRAG[0] * vb[0], -DRAG[1] * vb[1],
                       -DRAG[2] * vb[2] + H_DRAG * (vb[0] ** 2 + vb[1] ** 2)])
    F = f_body + np.array([0.0, 0.0, np.sum(u)])
    acc = R @ F / MASS - np.array([0.0, 0.0, GRAVITY])
    w4 = np.array([0.0, *w])
    qdot = 0.5 * quat_mul(q, w4)
    Iw = INERTIA * w
    wdot = (M_TAU @ u - np.cross(w, Iw)) / INERTIA

    # d(R a)/dq and d(R' a)/dq, R a = (qw^2 - |qv|^2) a + 2 (qv.a) qv + 2 qw qv x a
    def dRa(a, sign):
        d = np.empty((3, 4))
        d[:, 0] = 2 * qw * a + sign * 2 * np.cross(qv, a)
        d[:, 1:] = (-2 * np.outer(a, qv) + 2 * (qv @ a) * np.eye(3) + 2 * np.outer(qv, a)
                    - sign * 2 * qw * skew(a))
        return d

    D_fb = np.array([[-DRAG[0], 0.0, 0.0],
                     [0.0, -DRAG[1], 0.0],
                     [2 * H_DRAG * vb[0], 2 * H_DRAG * vb[1], -DRAG[2]]])
    Jx = np.zeros((NX, NX))
    Ju = np.zeros((NX, NU))
    Jx[0:3, 7:10] = np.eye(3)
    Jx[3:7, 3:7] = 0.5 * quat_right(w4)
    Jx[3:7, 10:13] = 0.5 * quat_left(q)[:, 1:]
    Jx[7:10, 3:7] = (dRa(F, 1.0) + R @ D_fb @ dRa(v, -1.0)) / MASS
    Jx[7:10, 7:10] = R @ D_fb @ R.T / MASS
    Jx[10:13, 10:13] = -(skew(w) * INERTIA[None, :] - skew(Iw)) / INERTIA[:, None]
    Ju[7:10, :] = np.outer(R[:, 2], np.ones(NU)) / MASS
    Ju[10:13, :] = M_TAU / INERTIA[:, None]
    return np.concatenate([v, qdot, acc, wdot]), Jx, Ju


def rk4_sens(x, u, h):
    """One RK4 step (acados ERK, 4 stages, 1 step) and its exact Jacobians."""
    k1, A1, B1 = f_jac(x, u)
    k2, A2, B2 = f_jac(x + 0.5 * h * k1, u)
    k3, A3, B3 = f_jac(x + 0.5 * h * k2, u)
    k4, A4, B4 = f_jac(x + h * k3, u)
    I = np.eye(NX)
    dk1x, dk1u = A1, B1
    dk2x, dk2u = A2 @ (I + 0.5 * h * dk1x), A2 @ (0.5 * h * dk1u) + B2
    dk3x, dk3u = A3 @ (I + 0.5 * h * dk2x), A3 @ (0.5 * h * dk2u) + B3
    dk4x, dk4u = A4 @ (I + h * dk3x), A4 @ (h * dk3u) + B4
    x1 = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    A = I + h / 6 * (dk1x + 2 * dk2x + 2 * dk3x + dk4x)
    B = h / 6 * (dk1u + 2 * dk2u + 2 * dk3u + dk4u)
    return x1, A, B


def plant_step(x, u, duration=TC, max_step=TP):
    """model.cpp: integratePlantRk4 (quaternion normalized after every step)."""
    remaining = duration
    while remaining > 1e-15:
        h = min(max_step, remaining)
        k1 = f(x, u)
        k2 = f(x + 0.5 * h * k1, u)
        k3 = f(x + 0.5 * h * k2, u)
        k4 = f(x + h * k3, u)
        x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        x[3:7] /= np.linalg.norm(x[3:7])
        remaining -= h
    return x


# --- reference (trajectory.cpp) ---------------------------------------------------
def trajectory_config(vmax, amax, ellipticity, plane='horizontal'):
    rmax = vmax * vmax / amax
    rate = amax / vmax
    return dict(vmax=vmax, amax=amax, ellipticity=ellipticity, plane=plane, rmax=rmax,
                rmin=rmax / ellipticity, rate=rate, period=2 * np.pi / rate, altitude=ALTITUDE)


def reference_at(c, time):
    """trajectory.cpp: referenceAt -> (state x_ref (13), per-rotor thrust u_ref (4))."""
    rmax, rmin, k, alt = c['rmax'], c['rmin'], c['rate'], c['altitude']
    theta = k * time
    st, ct = np.sin(theta), np.cos(theta)
    horizontal = c['plane'] == 'horizontal'
    if horizontal:
        pos = np.array([rmax * st, rmin * ct, alt])
        vel = np.array([rmax * k * ct, -rmin * k * st, 0.0])
        acc = np.array([-rmax * k * k * st, -rmin * k * k * ct, 0.0])
        jerk = np.array([-rmax * k ** 3 * ct, rmin * k ** 3 * st, 0.0])
        center_dir = np.array([-pos[0], -pos[1], 0.0])
        center_vel = np.array([-vel[0], -vel[1], 0.0])
        x_c = _normalized(center_dir)
        x_c_dot = _normalized_derivative(center_dir, center_vel)
    else:
        pos = np.array([rmax * st, 0.0, alt + rmin * ct])
        vel = np.array([rmax * k * ct, 0.0, -rmin * k * st])
        acc = np.array([-rmax * k * k * st, 0.0, -rmin * k * k * ct])
        jerk = np.array([-rmax * k ** 3 * ct, 0.0, rmin * k ** 3 * st])
        x_c, x_c_dot = np.array([1.0, 0.0, 0.0]), np.zeros(3)
    y_c = np.array([-x_c[1], x_c[0], 0.0])
    y_c_dot = np.array([-x_c_dot[1], x_c_dot[0], 0.0])

    g = np.array([0.0, 0.0, GRAVITY])
    alpha = acc + g + vel * (DRAG[0] / MASS)
    alpha_dot = jerk + acc * (DRAG[0] / MASS)
    beta = acc + g + vel * (DRAG[1] / MASS)
    beta_dot = jerk + acc * (DRAG[1] / MASS)
    x_tmp = np.cross(y_c, alpha)
    x_tmp_dot = np.cross(y_c_dot, alpha) + np.cross(y_c, alpha_dot)
    x_b = _normalized(x_tmp)
    x_b_dot = _normalized_derivative(x_tmp, x_tmp_dot)
    y_tmp = np.cross(beta, x_b)
    y_tmp_dot = np.cross(beta_dot, x_b) + np.cross(beta, x_b_dot)
    y_b = _normalized(y_tmp)
    y_b_dot = _normalized_derivative(y_tmp, y_tmp_dot)
    z_b = np.cross(x_b, y_b)
    z_b_dot = np.cross(x_b_dot, y_b) + np.cross(x_b, y_b_dot)
    rot = np.column_stack([x_b, y_b, z_b])

    q = quaternion_from_rotation(rot)
    if horizontal:
        raw = np.arctan2(-rmin * ct, -rmax * st)
        nominal = -theta - 0.5 * np.pi
        heading = raw + 2 * np.pi * np.round((nominal - raw) / (2 * np.pi))
        anchor = np.array([np.cos(0.5 * heading), 0.0, 0.0, np.sin(0.5 * heading)])
    else:
        raw_pitch = np.arctan2(alpha[0], alpha[2])
        amp = np.hypot(c['amax'], c['vmax'] * (DRAG[0] / MASS)) / c['ellipticity']
        pitch = raw_pitch + 2 * np.pi * np.round((theta + np.pi - raw_pitch) / (2 * np.pi)) \
            if amp > GRAVITY else raw_pitch
        anchor = np.array([np.cos(0.5 * pitch), 0.0, np.sin(0.5 * pitch), 0.0])
    if q @ anchor < 0.0:
        q = -q

    omega = np.array([0.5 * (z_b @ y_b_dot - y_b @ z_b_dot),
                      0.5 * (x_b @ z_b_dot - z_b @ x_b_dot),
                      0.5 * (y_b @ x_b_dot - x_b @ y_b_dot)])
    vb = rot.T @ vel
    collective = MASS * (z_b @ (acc + g)) + DRAG[2] * vb[2] - H_DRAG * (vb[0] ** 2 + vb[1] ** 2)
    return np.concatenate([pos, q, vel, omega]), np.full(NU, collective / 4.0)


def clamp_rates(x):
    x = x.copy()
    x[10:13] = np.clip(x[10:13], -RATE_MAX, RATE_MAX)
    return x


# --- RTI QP (acados SQP_RTI, NONLINEAR_LS, Gauss-Newton) ------------------------
def _cost_terms(x, u, x_ref, u_ref, terminal):
    """Gauss-Newton Hessian blocks and gradient of 0.5 |y(x, u) - y_ref|_W^2."""
    ny = 12 if terminal else 16
    Wd = W_DIAG[:ny]
    q_ref_conj = np.array([x_ref[3], -x_ref[4], -x_ref[5], -x_ref[6]])
    Jq = quat_right(q_ref_conj)[1:, :]  # q_err = vec(q (x) conj(q_ref)) = Jq q
    Jx = np.zeros((ny, NX))
    Jx[0:3, 0:3] = np.eye(3)
    Jx[3:6, 3:7] = Jq
    Jx[6:12, 7:13] = np.eye(6)
    y = np.concatenate([x[0:3], Jq @ x[3:7], x[7:13]])
    y_ref = np.concatenate([x_ref[0:3], np.zeros(3), x_ref[7:13]])
    if not terminal:
        y = np.concatenate([y, u])
        y_ref = np.concatenate([y_ref, u_ref])
    res = Wd * (y - y_ref)
    Q = Jx.T @ (Wd[:, None] * Jx)
    Q = 0.5 * (Q + Q.T)
    q = Jx.T @ res
    if terminal:
        return Q, q, None, None
    return Q, q, np.diag(Wd[12:16]), res[12:16]  # Ju = [0; I]: R = W_u, r = W_u (u - u_ref)


class QuadrotorAgileScenario(Scenario):
    """RTI QPs of the icra2027_quadbench NMPC on one reference trajectory."""
    name = 'quadrotor_agile'
    trajectory = 'challenging'
    laps = 5.0
    closed_loop = True

    def __init__(self, N=N_DEFAULT, trajectory=None, laps=None):
        self.N = N
        self.nx, self.nu = NX, NU
        if trajectory is not None:
            self.trajectory = trajectory
        if laps is not None:
            self.laps = laps
        self.traj = trajectory_config(**TRAJECTORIES[self.trajectory])
        self.default_steps = max(1, int(np.ceil(self.laps * self.traj['period'] / TC - 1e-12)))
        self.lbx = np.concatenate([np.full(10, -np.inf), -RATE_MAX])
        self.ubx = np.concatenate([np.full(10, np.inf), RATE_MAX])
        self.lbu = np.full(NU, THRUST_MIN)
        self.ubu = np.full(NU, THRUST_MAX)
        self.reset()

    def horizon(self, time):
        """makeHorizon: references at time + i Ts, i = 0..N."""
        refs = [reference_at(self.traj, time + i * TS) for i in range(self.N + 1)]
        return np.array([r[0] for r in refs]), np.array([r[1] for r in refs])

    def reset(self):
        """runSimulation start + AcadosController::initialize."""
        xr, ur = self.horizon(0.0)
        self.x = clamp_rates(xr[0])                         # plant state
        self.xs = np.array([clamp_rates(x) for x in xr])    # RTI iterate x_0..x_N
        self.us = np.clip(ur[:self.N], THRUST_MIN, THRUST_MAX)  # u_0..u_{N-1}
        self._step = None

    def _build_qp(self, x_meas, xs, us, xr, ur, name):
        N = self.N
        A, B, b, Q, R, q, r, lbx, ubx, lbu, ubu = ([] for _ in range(11))
        for k in range(N):
            x1, Ak, Bk = rk4_sens(xs[k], us[k], TS)
            A.append(Ak)
            B.append(Bk)
            b.append(x1 - xs[k + 1])
            Qk, qk, Rk, rk = _cost_terms(xs[k], us[k], xr[k], ur[k], terminal=False)
            Q.append(Qk)
            q.append(qk)
            R.append(Rk)
            r.append(rk)
            lbu.append(self.lbu - us[k])
            ubu.append(self.ubu - us[k])
        QN, qN, _, _ = _cost_terms(xs[N], None, xr[N], None, terminal=True)
        Q.append(QN)
        q.append(qN)
        lbx = [None] + [self.lbx - xs[k] for k in range(1, N + 1)]
        ubx = [None] + [self.ubx - xs[k] for k in range(1, N + 1)]
        return OcpQpData(A=A, B=B, b=b, Q=Q, R=R, q=q, r=r, lbx=lbx, ubx=ubx, lbu=lbu, ubu=ubu,
                         x0=x_meas - xs[0], name=name)

    def qp_data(self, step):
        xr, ur = self.horizon(step * TC)
        self._step = step
        return self._build_qp(self.x, self.xs, self.us, xr, ur, f'{self.name}_{step}')

    def structure_data(self):
        """Step 0 plus QPs at random linearization points (generic: every
        structural nonzero of the RK4 Jacobians and of the q_err Hessian block
        is nonzero), so the pattern covers every step. Leaves the scenario reset."""
        rng = np.random.default_rng(0)
        self.reset()
        pats = [self.qp_data(0)]
        for i in range(2):
            t = rng.uniform(0, self.traj['period'])
            xr, ur = self.horizon(t)
            xs = xr + 0.1 * rng.standard_normal(xr.shape)
            xs[:, 3:7] = rng.standard_normal((self.N + 1, 4))
            xs[:, 3:7] /= np.linalg.norm(xs[:, 3:7], axis=1, keepdims=True)
            us = rng.uniform(THRUST_MIN, THRUST_MAX, (self.N, NU))
            pats.append(self._build_qp(xs[0] + 0.1, xs, us, xr, ur, f'{self.name}_structure{i}'))
        self.reset()
        return pats

    def advance(self, step, x_traj, u_traj):
        assert self._step == step, "advance() must follow qp_data(step)"
        # SQP-RTI full step
        xs = self.xs + np.asarray(x_traj, dtype=float)
        us = self.us + np.asarray(u_traj, dtype=float)
        # plant (applied control clipped, see module docstring)
        u0 = np.clip(us[0], THRUST_MIN, THRUST_MAX)
        self.x = plant_step(self.x.copy(), u0)
        if self._crashed(self.x):
            print(f"\n{self.name}: crash condition after step {step} (position {self.x[0:3]})")
            self.x = np.full(NX, np.nan)
        self.xs, self.us = self._shift(xs, us, step)
        self._step = None

    def _shift(self, xs, us, step):
        """shiftWarmStart: the iterate (xs, us) after the full step of `step`, shifted
        by Tc / Ts of a stage for step + 1."""
        N = self.N
        alpha = TC / TS
        new_x = np.empty_like(xs)
        new_u = us.copy()
        for i in range(N):
            left, right = xs[i], xs[i + 1]
            xi = (1 - alpha) * left + alpha * right
            ql, qr = left[3:7], right[3:7].copy()
            if ql @ qr < 0.0:
                qr = -qr
            qi = (1 - alpha) * ql + alpha * qr
            xi[3:7] = qi / np.linalg.norm(qi)
            new_x[i] = xi
            if i < N - 1:
                new_u[i] = (1 - alpha) * us[i] + alpha * us[i + 1]
        x_term, u_term = reference_at(self.traj, step * TC + TC + N * TS)
        new_x[N] = x_term
        new_u[N - 1] = u_term
        return new_x, new_u

    def reconstruct(self, x0, X, U):
        """Absolute values of a recorded MPC loop (run_daocp_benchmark's trajectory
        npz: per step the QP's x0 and solution, i.e. deltas of the RTI iterate):
        (plant states (T, nx), predicted states (T, N+1, nx), inputs (T, N, nu)).
        Replays the iterate updates of advance(), which only depend on the QP
        solutions, so no plant simulation is needed: plant state = x0 + x_0 of the
        iterate. Steps after a missing (NaN) solution stay NaN. Leaves the
        scenario reset."""
        self.reset()
        x0, X, U = (np.asarray(a, dtype=float) for a in (x0, X, U))
        xa, Xa, Ua = np.full_like(x0, np.nan), np.full_like(X, np.nan), np.full_like(U, np.nan)
        xs, us = self.xs, self.us
        for t in range(len(x0)):
            xa[t] = x0[t] + xs[0]
            Xa[t] = xs + X[t]
            Ua[t] = us + U[t]
            if not (np.all(np.isfinite(Xa[t])) and np.all(np.isfinite(Ua[t]))):
                break
            xs, us = self._shift(Xa[t], Ua[t], t)
        self.reset()
        return xa, Xa, Ua

    def _crashed(self, x):
        c = self.traj
        y_r = c['rmin'] if c['plane'] == 'horizontal' else 0.0
        z_r = c['rmin'] if c['plane'] == 'vertical' else 0.0
        return (not np.all(np.isfinite(x)) or abs(x[0]) > c['rmax'] + 5.0 or abs(x[1]) > y_r + 5.0
                or not (c['altitude'] - z_r - 5.0 <= x[2] <= c['altitude'] + z_r + 5.0))

    def describe(self):
        c = self.traj
        return (f"{self.name}: nx={NX}, nu={NU}, N={self.N}, RTI QPs of a nonlinear MPC (LTV, "
                f"Gauss-Newton), {c['plane']} ellipse V={c['vmax']:g} m/s, a={c['amax']:g} m/s^2, "
                f"n={c['ellipticity']:g}, {self.laps:g} laps, thrust and body-rate bounds, "
                f"closed loop (nonlinear RK4 plant)")


class QuadrotorChallengingScenario(QuadrotorAgileScenario):
    name = 'quadrotor_challenging'
    trajectory = 'challenging'


class QuadrotorDaocpWorstScenario(QuadrotorAgileScenario):
    name = 'quadrotor_daocp_worst'
    trajectory = 'daocp-worst'
