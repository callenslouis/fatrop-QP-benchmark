"""
Animated visualizations of the solvers' MPC solutions of a run_daocp_benchmark
run (from the trajectories it saves, logs/trajectories_<stamp>/).

Per scenario, every solver's trajectory is compared with the reference
solver's (default ipopt-accurate): closed loop the plant states and applied
inputs, open loop (quadruped_arm, same QPs for all solvers) the applied inputs
and the predicted trajectories. A solver whose largest deviation, relative to
the reference signal's largest magnitude, stays below --tol (default 1 %) is
indistinguishable in the animation and is not drawn: the reference stands for
it, and the caption lists it. The others are drawn on top of the reference in
their own color (at most --max-shown, the largest deviations first).

Views:
  quadrotor      3D: the figure-8 reference, the quadrotors (true size,
                 attitude from the state), their trails and predicted horizons;
                 side panels: position tracking error and total thrust over time
  quadrotor_challenging,
  quadrotor_daocp_worst
                 3D: the ellipse reference, the quadrotors (enlarged, attitude
                 from the quaternion, a stroke along the thrust axis scaled by
                 the total thrust / m g), their trails (last lap) and predicted
                 horizons; side panels: position tracking error and the largest
                 rotor thrust of u_0 against the thrust limit and the
                 reference's feedforward thrust. The recorded QP solutions are
                 deltas of the RTI iterate: they are first turned into plant
                 states and absolute predictions (Scenario.reconstruct), also
                 for the deviation from the reference
  go2            3D, following the robot: body (roll, pitch, yaw), legs to the
                 scripted footholds (swing feet on an arc), ground reaction
                 forces u_0 (wide translucent strokes, 1 m per 300 N),
                 predicted CoM horizon; side panels: CoM position and yaw
                 tracking errors over time
  atlas,         3D, the robot itself (meshes and kinematics of the URDF models
  quadruped_arm  the QPs were linearized from, robot_models.py; run
                 fetch_robot_models.py once): links colored by joint torque /
                 limit of u_0, support polygon with the CoM ground projection
                 and its predicted path per solver; atlas: the deviating
                 solvers' robots as stick figures; quadruped: contact forces and
                 the predicted gripper paths; side panels: atlas CoM offset /
                 quadruped trunk roll and pitch, and the largest torque
                 utilization over time (--state-space: the former bar view of
                 the plant state and of u_0)

One process per scenario. Output: output/<scenario>_animation_<stamp>.mp4 (gif
if ffmpeg is missing or with --format gif).

Usage (from the repository root, inside the container):
    python3 daocp_ocps/animate_solutions.py                     # latest run
    python3 daocp_ocps/animate_solutions.py daocp_ocps/logs/trajectories_<stamp>
    python3 daocp_ocps/animate_solutions.py run_<stamp>.tar.gz       # a run archive
    python3 daocp_ocps/animate_solutions.py --scenarios go2 --tol 0.05 --stride 2
"""

import argparse
import contextlib
import multiprocessing
import shutil
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use('Agg')
import matplotlib.cm
import matplotlib.colors
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import animation
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, NullFormatter
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from daocp_ocps.problems import PROBLEMS  # noqa: E402
from daocp_ocps.run_archive import find_trajectory_dir, is_archive, latest_archive, open_run, run_tag  # noqa: E402
from daocp_ocps.problems import go2 as go2_model  # noqa: E402
from daocp_ocps.problems import quadrotor as quad_model  # noqa: E402
from daocp_ocps.problems import quadrotor_agile as agile_model  # noqa: E402

LOG_DIR = HERE / 'logs'
OUT_DIR = HERE / 'output'
REFERENCE_SOLVER = 'ipopt-accurate'

# colors: the reference in neutral ink, deviating solvers in categorical order
REF_COLOR = '#3d3c39'
SERIES = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6']
TEXT = '#0b0b0b'
TEXT_SECONDARY = '#52514e'
MUTED = '#a8a7a1'
GRID = '#e4e3df'
FAIL = '#b3261e'


# ----------------------------------------------------------------------
# data
# ----------------------------------------------------------------------
@dataclass
class Run:
    """One solver's MPC loop: per step t the plant state x0[t], the predicted
    trajectory X[t] (N+1, nx) / U[t] (N, nu) and the success flag."""
    solver: str
    x0: np.ndarray
    X: np.ndarray
    U: np.ndarray
    success: np.ndarray

    @property
    def T(self):
        return len(self.x0)

    @property
    def u0(self):
        return self.U[:, 0]


def load_run(path):
    d = np.load(path, allow_pickle=False)
    nx, nu, N = d['nx'], d['nu'], int(d['N'])
    assert np.all(nx == nx[0]) and np.all(nu[:N] == nu[0]), f"{path.name}: stage-varying dimensions"
    nx, nu = int(nx[0]), int(nu[0])
    w = d['w'].astype(float)
    T = len(w)
    # w = [x_0, u_0, x_1, u_1, ..., x_N]
    head = w[:, :N * (nx + nu)].reshape(T, N, nx + nu)
    X = np.concatenate([head[:, :, :nx], w[:, None, N * (nx + nu):]], axis=1)
    U = head[:, :, nx:]
    return str(d['scenario']), int(N), bool(d['closed_loop']), \
        Run(str(d['solver']), d['x0'], X, U, d['success'].astype(bool))


def default_input():
    """The latest trajectories_* directory in LOG_DIR, else the latest run archive."""
    dirs = sorted((p for p in LOG_DIR.glob('trajectories_*') if p.is_dir()), key=lambda p: p.stat().st_mtime)
    if dirs:
        return dirs[-1]
    archive = latest_archive(LOG_DIR, Path.cwd())
    if archive is None:
        sys.exit(f"No trajectories_* directory or run_*.tar.gz in {LOG_DIR} or the current directory: "
                 f"run run_daocp_benchmark.py first (without --no-trajectories).")
    return archive


def relative_deviation(a, b):
    """max_t |a_t - b_t|_inf / max_t |b_t|_inf; a missing (NaN) solution counts as inf."""
    scale = np.nanmax(np.abs(b)) if np.any(np.isfinite(b)) else 1.0
    d = np.abs(a - b).reshape(len(a), -1)
    d = np.where(np.isnan(d), np.inf, d)
    return float(d.max() / (scale if scale > 0 else 1.0))


def deviation(run, ref, closed_loop):
    T = min(run.T, ref.T)
    dev = relative_deviation(run.u0[:T], ref.u0[:T])
    if closed_loop:
        dev = max(dev, relative_deviation(run.x0[:T], ref.x0[:T]))
    else:
        dev = max(dev, relative_deviation(run.X[:T], ref.X[:T]))
    if run.T < ref.T:
        dev = np.inf
    return dev


@dataclass
class Shown:
    run: Run
    color: str
    label: str
    is_ref: bool = False


def classify(runs, ref_name, closed_loop, tol, max_shown):
    """(reference run, [Shown] incl. the reference, matching solver names,
    deviating names not shown, table rows)."""
    ref = runs[ref_name]
    rows, deviating, matching = [], [], []
    for name, run in runs.items():
        if name == ref_name:
            continue
        dev = deviation(run, ref, closed_loop)
        n_fail = int((~run.success).sum())
        stopped = run.T < ref.T
        rows.append((name, dev, n_fail, run.T, stopped))
        (matching if dev < tol else deviating).append((dev, name))
    deviating.sort(key=lambda d: -d[0])
    shown = [Shown(ref, REF_COLOR, f"{ref_name} (reference)", is_ref=True)]
    for i, (dev, name) in enumerate(deviating[:max_shown]):
        run = runs[name]
        extra = []
        extra.append('stopped at step %d' % run.T if run.T < ref.T else
                     ('deviation > 100%' if dev > 1 else f"deviation {dev:.0%}"))
        n_fail = int((~run.success).sum())
        if n_fail:
            extra.append(f"{n_fail} failed QPs")
        shown.append(Shown(run, SERIES[i % len(SERIES)], f"{name} ({', '.join(extra)})"))
    not_shown = [name for _, name in deviating[max_shown:]]
    return ref, shown, sorted(n for _, n in matching), not_shown, sorted(rows, key=lambda r: r[1])


# ----------------------------------------------------------------------
# drawing helpers
# ----------------------------------------------------------------------
def style_2d(ax):
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(TEXT_SECONDARY)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=8)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def style_3d(ax):
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor((1, 1, 1, 0))
        axis.pane.set_edgecolor(GRID)
        axis._axinfo['grid']['color'] = GRID
        axis._axinfo['grid']['linewidth'] = 0.5
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=7)


class TimePanel:
    """Static time series of every shown solver, a moving cursor and the
    steps where a shown solver's QP failed (ticks at the bottom)."""

    def __init__(self, ax, shown, values, ylabel, dt, logy=True):
        self.ax, self.dt = ax, dt
        style_2d(ax)
        t_scale = dt if dt else 1.0
        for s, v in zip(shown, values):
            if v is None:
                continue
            t = np.arange(len(v)) * t_scale
            ax.plot(t, v, color=s.color, linewidth=1.6 if s.is_ref else 1.3, zorder=3 if s.is_ref else 2)
            fail = np.flatnonzero(~s.run.success)
            if len(fail):
                ax.plot(fail * t_scale, np.zeros(len(fail)), linestyle='none', marker='|', markersize=7,
                        color=s.color, transform=ax.get_xaxis_transform(), clip_on=False)
        if logy:
            ax.set_yscale('log')
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel('time [s]' if dt else 'MPC step', color=TEXT_SECONDARY, fontsize=9)
        ax.set_ylabel(ylabel, color=TEXT_SECONDARY, fontsize=9)
        self.cursor = ax.axvline(0, color=TEXT_SECONDARY, linewidth=0.8, linestyle='--')

    def update(self, t):
        x = t * (self.dt if self.dt else 1.0)
        self.cursor.set_xdata([x, x])


def rot_rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    return Rz @ Ry @ Rx


def legend_and_caption(fig, shown, matching, not_shown, tol):
    handles = [Line2D([], [], color=s.color, linewidth=2.5, label=s.label) for s in shown]
    fig.legend(handles=handles, loc='upper right', frameon=False, fontsize=8)
    lines = []
    if matching:
        lines.append(f"Same as the reference (deviation < {tol:.0%}), not drawn: " + ", ".join(matching))
    if not_shown:
        lines.append("Also deviating, not drawn: " + ", ".join(not_shown))
    if lines:
        fig.text(0.01, 0.01, "\n".join(lines), fontsize=8, color=TEXT_SECONDARY, va='bottom', wrap=True)


def step_of(s, t):
    return min(t, s.run.T - 1)


# ----------------------------------------------------------------------
# views
# ----------------------------------------------------------------------
class QuadrotorView:
    dt = quad_model.Ts

    def __init__(self, fig, shown, scenario, N, closed_loop):
        self.shown = shown
        gs = fig.add_gridspec(2, 2, width_ratios=[1.6, 1], left=0.0, right=0.97, top=0.88, bottom=0.12,
                              hspace=0.35, wspace=0.22)
        ax = self.ax = fig.add_subplot(gs[:, 0], projection='3d')
        style_3d(ax)
        T = shown[0].run.T
        k = np.arange(T + N + 1)
        ref_path = np.array([quad_model.reference(j)[[0, 2, 4]] for j in k])
        ax.plot(*ref_path.T, color=MUTED, linestyle='--', linewidth=1)
        self.ref_path = ref_path
        self.target, = ax.plot([], [], [], marker='o', markersize=5, color=MUTED, linestyle='none')
        ax.set_xlim(-2.5, 2.5)
        ax.set_ylim(-1.5, 1.5)
        ax.set_zlim(0, 2)
        ax.set_box_aspect((5, 3, 2), zoom=1.2)
        ax.set_xlabel('x [m]', fontsize=8, color=TEXT_SECONDARY)
        ax.set_ylabel('y [m]', fontsize=8, color=TEXT_SECONDARY)
        ax.set_zlabel('z [m]', fontsize=8, color=TEXT_SECONDARY)
        ax.view_init(elev=28, azim=-60)
        self.artists = []
        for s in shown:
            lw = 2.2 if s.is_ref else 1.6
            trail, = ax.plot([], [], [], color=s.color, linewidth=1.0, alpha=0.7)
            pred, = ax.plot([], [], [], color=s.color, linewidth=1.0, linestyle=':')
            ls = '-' if s.is_ref else (0, (3, 2))  # dashed: the reference shows through
            arms = [ax.plot([], [], [], color=s.color, linewidth=lw, linestyle=ls)[0] for _ in range(2)]
            rotors = [ax.plot([], [], [], color=s.color, linewidth=1.0)[0] for _ in range(4)]
            self.artists.append((trail, pred, arms, rotors))
        # rotor positions in the body frame (from the mixer: rotor 0 at +x, 1 at +y, 2 at -x, 3 at -y)
        l = quad_model.l
        self.rotor_pos = np.array([[l, 0, 0], [0, l, 0], [-l, 0, 0], [0, -l, 0]])
        a = np.linspace(0, 2 * np.pi, 17)
        self.circle = 0.09 * np.stack([np.cos(a), np.sin(a), np.zeros_like(a)], axis=1)

        err = []
        for s in shown:
            p = s.run.x0[:, [0, 2, 4]]
            err.append(np.linalg.norm(p - ref_path[:len(p)], axis=1))
        self.panel = TimePanel(fig.add_subplot(gs[0, 1]), shown, err, 'position error [m]', self.dt)
        thrust = [np.sum(s.run.u0 + quad_model.u_hover, axis=1) / (4 * quad_model.u_hover[0]) for s in shown]
        self.panel2 = TimePanel(fig.add_subplot(gs[1, 1]), shown, thrust, 'total thrust / hover', self.dt,
                                logy=False)

    def update(self, t):
        self.target.set_data_3d(*self.ref_path[t:t + 1].T)
        for s, (trail, pred, arms, rotors) in zip(self.shown, self.artists):
            j = step_of(s, t)
            x = s.run.x0[:j + 1]
            trail.set_data_3d(x[:, 0], x[:, 2], x[:, 4])
            Xp = s.run.X[j]
            pred.set_data_3d(Xp[:, 0], Xp[:, 2], Xp[:, 4])
            xj = s.run.x0[j]
            c = xj[[0, 2, 4]]
            R = rot_rpy(xj[6], xj[8], xj[10])
            rp = c + self.rotor_pos @ R.T
            for arm, (a, b) in zip(arms, ((0, 2), (1, 3))):
                arm.set_data_3d(*np.stack([rp[a], rp[b]]).T)
            for rotor, p in zip(rotors, rp):
                rotor.set_data_3d(*(p + self.circle @ R.T).T)
        self.panel.update(t)
        self.panel2.update(t)


class AgileQuadrotorView:
    """quadrotor_challenging / quadrotor_daocp_worst (problems/quadrotor_agile.py); the
    runs hold absolute values (see animate_scenario: Scenario.reconstruct)."""
    dt = agile_model.TC
    DRONE_SIZE = 0.09  # drawn arm length as a fraction of the ellipse's half-width

    def __init__(self, fig, shown, scenario, N, closed_loop):
        self.shown, self.sc = shown, scenario
        c = scenario.traj
        gs = fig.add_gridspec(2, 2, width_ratios=[1.6, 1], left=0.0, right=0.97, top=0.88, bottom=0.12,
                              hspace=0.35, wspace=0.22)
        ax = self.ax = fig.add_subplot(gs[:, 0], projection='3d')
        style_3d(ax)
        T = max(s.run.T for s in shown)
        refs = [agile_model.reference_at(c, t * self.dt) for t in range(T)]
        self.ref_x = np.array([r[0] for r in refs])
        u_ff = np.array([r[1][0] for r in refs])  # per-rotor feedforward thrust (equal rotors)
        lap = np.linspace(0.0, c['period'], 241)
        ellipse = np.array([agile_model.reference_at(c, t)[0][0:3] for t in lap])
        ax.plot(*ellipse.T, color=MUTED, linestyle='--', linewidth=1)
        self.target, = ax.plot([], [], [], marker='o', markersize=5, color=MUTED, linestyle='none')
        pad = 0.25 * c['rmax']
        hx, hy = c['rmax'] + pad, c['rmin'] + pad
        hz = 0.5 * hy
        ax.set_xlim(-hx, hx)
        ax.set_ylim(-hy, hy)
        ax.set_zlim(c['altitude'] - hz, c['altitude'] + hz)
        ax.set_box_aspect((hx, hy, hz), zoom=1.15)
        ax.set_xlabel('x [m]', fontsize=8, color=TEXT_SECONDARY)
        ax.set_ylabel('y [m]', fontsize=8, color=TEXT_SECONDARY)
        ax.set_zlabel('z [m]', fontsize=8, color=TEXT_SECONDARY)
        ax.view_init(elev=32, azim=-62)
        scale = self.DRONE_SIZE * hx / agile_model.ARM
        ax.text2D(0.02, 0.02, f"quadrotors drawn {scale:.0f}x enlarged; "
                  f"{c['vmax']:g} m/s, {c['amax']:g} m/s$^2$", transform=ax.transAxes,
                  fontsize=8, color=TEXT_SECONDARY)
        # rotor positions in the body frame (rows of M_TAU: tau_x = y_i f_i, tau_y = -x_i f_i)
        lx, ly = agile_model._LX, agile_model._LY
        self.rotor_pos = scale * np.array([[ly, lx, 0], [ly, -lx, 0], [-ly, -lx, 0], [-ly, lx, 0]])
        a = np.linspace(0, 2 * np.pi, 17)
        self.circle = 0.4 * scale * agile_model.ARM * np.stack([np.cos(a), np.sin(a), np.zeros_like(a)], axis=1)
        self.thrust_len = 1.0 * scale * agile_model.ARM / (agile_model.MASS * agile_model.GRAVITY)
        self.n_trail = int(round(c['period'] / self.dt))
        self.artists = []
        for s in shown:
            lw = 2.2 if s.is_ref else 1.6
            trail, = ax.plot([], [], [], color=s.color, linewidth=1.0, alpha=0.7)
            pred, = ax.plot([], [], [], color=s.color, linewidth=1.0, linestyle=':')
            ls = '-' if s.is_ref else (0, (3, 2))  # dashed: the reference shows through
            arms = [ax.plot([], [], [], color=s.color, linewidth=lw, linestyle=ls)[0] for _ in range(2)]
            rotors = [ax.plot([], [], [], color=s.color, linewidth=1.0)[0] for _ in range(4)]
            thrust, = ax.plot([], [], [], color=s.color, linewidth=3.0, alpha=0.35, solid_capstyle='butt')
            self.artists.append((trail, pred, arms, rotors, thrust))

        err = [np.linalg.norm(s.run.x0[:, 0:3] - self.ref_x[:s.run.T, 0:3], axis=1) for s in shown]
        self.panel = TimePanel(fig.add_subplot(gs[0, 1]), shown, err, 'position error [m]', self.dt)
        ax2 = fig.add_subplot(gs[1, 1])
        self.panel2 = TimePanel(ax2, shown, [np.max(s.run.u0, axis=1) for s in shown],
                                'largest rotor thrust [N]', self.dt, logy=False)
        t = np.arange(T) * self.dt
        ax2.plot(t, u_ff, color=MUTED, linestyle='--', linewidth=1.0, zorder=1)
        ax2.axhline(agile_model.THRUST_MAX, color=FAIL, linestyle=':', linewidth=1.0, zorder=1)
        ax2.text(1.0, agile_model.THRUST_MAX, 'limit', transform=ax2.get_yaxis_transform(), ha='right',
                 va='bottom', fontsize=7, color=FAIL)
        ax2.text(0.0, u_ff[0], ' reference feedforward', transform=ax2.get_yaxis_transform(),
                 ha='left', va='bottom', fontsize=7, color=TEXT_SECONDARY)

    def update(self, t):
        self.target.set_data_3d(*self.ref_x[t:t + 1, 0:3].T)
        for s, (trail, pred, arms, rotors, thrust) in zip(self.shown, self.artists):
            j = step_of(s, t)
            x = s.run.x0[max(0, j + 1 - self.n_trail):j + 1]
            trail.set_data_3d(x[:, 0], x[:, 1], x[:, 2])
            Xp = s.run.X[j]
            pred.set_data_3d(Xp[:, 0], Xp[:, 1], Xp[:, 2])
            xj = s.run.x0[j]
            if not np.all(np.isfinite(xj)):
                continue
            c = xj[0:3]
            R = agile_model.rotation(xj[3:7] / np.linalg.norm(xj[3:7]))
            rp = c + self.rotor_pos @ R.T
            for arm, (a, b) in zip(arms, ((0, 2), (1, 3))):
                arm.set_data_3d(*np.stack([rp[a], rp[b]]).T)
            for rotor, p in zip(rotors, rp):
                rotor.set_data_3d(*(p + self.circle @ R.T).T)
            u0 = s.run.u0[j]
            if np.all(np.isfinite(u0)):
                tip = c + R[:, 2] * self.thrust_len * np.sum(np.clip(u0, 0.0, None))
                thrust.set_data_3d(*np.stack([c, tip]).T)
        self.panel.update(t)
        self.panel2.update(t)


class Go2View:
    def __init__(self, fig, shown, scenario, N, closed_loop):
        self.shown, self.sc = shown, scenario
        self.dt = scenario.dt
        gs = fig.add_gridspec(2, 2, width_ratios=[1.6, 1], left=0.0, right=0.97, top=0.88, bottom=0.12,
                              hspace=0.35, wspace=0.22)
        ax = self.ax = fig.add_subplot(gs[:, 0], projection='3d')
        style_3d(ax)
        ax.set_box_aspect((1.6, 1.6, 0.6), zoom=1.15)
        ax.view_init(elev=22, azim=-55)
        ax.set_xlabel('x [m]', fontsize=8, color=TEXT_SECONDARY)
        ax.set_ylabel('y [m]', fontsize=8, color=TEXT_SECONDARY)
        ax.set_zlabel('z [m]', fontsize=8, color=TEXT_SECONDARY)
        T = max(s.run.T for s in shown)
        self.feet = self._foot_positions(T)
        self.contact = np.array([scenario.contact(j) for j in range(T)])
        self.target = np.array([scenario.target(j)[3:6] for j in range(T + N + 1)])
        self.ground = Line3DCollection([], colors=GRID, linewidths=0.6)
        ax.add_collection3d(self.ground, autolim=False)
        self.target_line, = ax.plot([], [], [], color=MUTED, linestyle='--', linewidth=1)
        self.artists = []
        for s in shown:
            body = Poly3DCollection([], facecolors=s.color, edgecolors=s.color, alpha=0.3 if s.is_ref else 0.15,
                                    linewidths=1.2, linestyles='solid' if s.is_ref else (0, (3, 2)))
            ax.add_collection3d(body, autolim=False)
            heading, = ax.plot([], [], [], color=s.color, linewidth=2)
            # deviating solvers dashed, so that the reference shows through where they overlap
            legs = Line3DCollection([], colors=s.color, linewidths=2.2 if s.is_ref else 1.6,
                                    linestyles='solid' if s.is_ref else (0, (3, 2)))
            ax.add_collection3d(legs, autolim=False)
            # ground reaction forces: wide translucent strokes (they point roughly along the legs)
            forces = Line3DCollection([], colors=s.color, linewidths=5, alpha=0.3)
            ax.add_collection3d(forces, autolim=False)
            trail, = ax.plot([], [], [], color=s.color, linewidth=1.0, alpha=0.7)
            pred, = ax.plot([], [], [], color=s.color, linewidth=1.0, linestyle=':')
            self.artists.append((body, heading, legs, forces, trail, pred))
        self.phase_text = ax.text2D(0.02, 0.95, '', transform=ax.transAxes, fontsize=9, color=TEXT_SECONDARY)

        err = [np.linalg.norm(s.run.x0[:, 3:6] - self.target[:s.run.T], axis=1) for s in shown]
        self.panel = TimePanel(fig.add_subplot(gs[0, 1]), shown, err, 'CoM position error [m]', self.dt)
        yaw_err = [np.abs(s.run.x0[:, 2] - scenario.ref_yaw[:s.run.T]) for s in shown]
        self.panel2 = TimePanel(fig.add_subplot(gs[1, 1]), shown, yaw_err, 'yaw error [rad]', self.dt)

    def _foot_positions(self, T):
        """World foot positions (T, 4, 3): footholds in stance, an arc between
        the lift-off and touch-down footholds in swing."""
        sc = self.sc
        pos = np.zeros((T, 4, 3))
        for f in range(4):
            for j in range(T):
                if sc.contact(j)[f]:
                    pos[j, f] = sc.foothold(f, j)
                    continue
                j0 = j
                while not sc.contact(j0)[f]:
                    j0 -= 1
                j1 = j
                while not sc.contact(j1)[f]:
                    j1 += 1
                s = (j - j0) / (j1 - j0)
                p = (1 - s) * sc.foothold(f, j0) + s * sc.foothold(f, j1)
                p[2] += 0.08 * np.sin(np.pi * s)
                pos[j, f] = p
        return pos

    def update(self, t):
        ax = self.ax
        center = self.shown[0].run.x0[min(t, self.shown[0].run.T - 1), 3:6]
        half = 0.65
        ax.set_xlim(center[0] - half, center[0] + half)
        ax.set_ylim(center[1] - half, center[1] + half)
        ax.set_zlim(0, 0.6)
        g = 0.25
        xs = np.arange(np.ceil((center[0] - half) / g), np.floor((center[0] + half) / g) + 1) * g
        ys = np.arange(np.ceil((center[1] - half) / g), np.floor((center[1] + half) / g) + 1) * g
        segs = [[(x, center[1] - half, 0), (x, center[1] + half, 0)] for x in xs] + \
               [[(center[0] - half, y, 0), (center[0] + half, y, 0)] for y in ys]
        self.ground.set_segments(segs)
        tgt = self.target[max(0, t - 30):t + 30]
        self.target_line.set_data_3d(*tgt.T)
        jt = min(t, len(self.contact) - 1)
        stance = ''.join(name[0:2].upper() + ' ' if c else '-- ' for name, c in zip(go2_model.FEET, self.contact[jt]))
        mode = 'stand' if t < self.sc.j_stand else 'trot'
        self.phase_text.set_text(f"{mode}, feet in contact: {stance}")
        for s, (body, heading, legs, forces, trail, pred) in zip(self.shown, self.artists):
            j = step_of(s, t)
            x = s.run.x0[j]
            R = rot_rpy(*x[0:3])
            p = x[3:6]
            sh = p + go2_model.SHOULDERS @ R.T  # fl, fr, bl, br
            body.set_verts([sh[[0, 1, 3, 2]]])
            nose = p + R @ np.array([0.28, 0, 0])
            heading.set_data_3d(*np.stack([p, nose]).T)
            feet = self.feet[j]
            legs.set_segments([[sh[f], feet[f]] for f in range(4)])
            u = s.run.U[j, 0]
            fsegs = []
            for f in range(4):
                F = u[3 * f:3 * f + 3]
                if self.contact[j, f] and np.all(np.isfinite(F)):
                    fsegs.append([feet[f], feet[f] + F / 300.0])
            forces.set_segments(fsegs)
            tr = s.run.x0[max(0, j - 40):j + 1, 3:6]
            trail.set_data_3d(*tr.T)
            pred.set_data_3d(*s.run.X[j][:, 3:6].T)
        self.panel.update(t)
        self.panel2.update(t)


class StateSpaceView:
    """Bars of the plant state and the applied input (relative to its bound)
    plus a time series: for models without kinematics."""
    dt = None

    def __init__(self, fig, shown, scenario, N, closed_loop):
        self.shown, self.closed_loop = shown, closed_loop
        ref = shown[0].run
        gs = fig.add_gridspec(2, 2, height_ratios=[1.3, 1], left=0.07, right=0.98, top=0.86, bottom=0.14,
                              hspace=0.45, wspace=0.18)
        nx, nu = ref.x0.shape[1], ref.u0.shape[1]

        # state bars
        ax = self.ax_x = fig.add_subplot(gs[0, 0])
        style_2d(ax)
        lim = 1.1 * np.nanmax(np.abs(ref.x0))
        self.x_lim = lim
        self.x_bars = ax.bar(np.arange(nx), np.zeros(nx), width=0.8, color=REF_COLOR, alpha=0.8)
        ax.set_ylim(-lim, lim)
        ax.set_xlim(-1, nx)
        ax.set_xlabel('state index', fontsize=9, color=TEXT_SECONDARY)
        ax.set_title('plant state x' + ('' if closed_loop else '  (recorded data, the same for all solvers)'),
                     loc='left', fontsize=10, color=TEXT)
        self.x_marks = []
        if closed_loop:
            for s in shown[1:]:
                m, = ax.plot([], [], linestyle='none', marker='o', markersize=4, color=s.color)
                self.x_marks.append(m)

        # input bars, relative to the bound (or to the largest |u| of the reference if unbounded)
        ax = self.ax_u = fig.add_subplot(gs[0, 1])
        style_2d(ax)
        lbu = np.broadcast_to(np.asarray(scenario.lbu, dtype=float), nu)
        ubu = np.broadcast_to(np.asarray(scenario.ubu, dtype=float), nu)
        umax = np.maximum(np.nanmax(np.abs(ref.u0), axis=0), 1e-12)
        self.bounded = np.isfinite(lbu) & np.isfinite(ubu)
        self.lo = np.where(self.bounded, -lbu, umax)
        self.hi = np.where(self.bounded, ubu, umax)
        colors = [REF_COLOR if b else MUTED for b in self.bounded]
        self.u_bars = ax.bar(np.arange(nu), np.zeros(nu), width=0.8, color=colors, alpha=0.8)
        ax.axhline(1, color=FAIL, linewidth=0.8, linestyle='--')
        ax.axhline(-1, color=FAIL, linewidth=0.8, linestyle='--')
        ax.set_ylim(-1.15, 1.15)
        ax.set_xlim(-1, nu)
        ax.set_xlabel('input index', fontsize=9, color=TEXT_SECONDARY)
        title = 'applied input u_0 / bound'
        if not np.all(self.bounded):
            title += '  (light: unbounded, / max |u| of the reference)'
        ax.set_title(title, loc='left', fontsize=10, color=TEXT)
        self.u_marks = []
        for s in shown[1:]:
            m, = ax.plot([], [], linestyle='none', marker='o', markersize=4, color=s.color)
            self.u_marks.append(m)

        # time series
        ax = fig.add_subplot(gs[1, :])
        if closed_loop:
            values = [np.linalg.norm(s.run.x0, axis=1) for s in shown]
            self.panel = TimePanel(ax, shown, values, '|x| (plant state)', None)
        else:
            scale = np.nanmax(np.abs(ref.u0))
            values = [None] + [np.nanmax(np.abs(s.run.u0 - ref.u0[:s.run.T]), axis=1) / scale
                               for s in shown[1:]]
            self.panel = TimePanel(ax, shown, values, '|u_0 - u_0,ref| / max |u_0,ref|', None)
            if len(shown) == 1:
                ax.text(0.5, 0.5, 'every solver matches the reference', transform=ax.transAxes,
                        ha='center', va='center', color=TEXT_SECONDARY, fontsize=10)
                ax.set_yscale('linear')
                ax.set_yticks([])

    def _scaled(self, u):
        return np.where(u >= 0, u / self.hi, u / self.lo)

    def update(self, t):
        ref = self.shown[0].run
        j = min(t, ref.T - 1)
        for bar, v in zip(self.x_bars, np.clip(ref.x0[j], -self.x_lim, self.x_lim)):
            bar.set_height(v)
        for bar, v in zip(self.u_bars, np.clip(self._scaled(ref.u0[j]), -1.15, 1.15)):
            bar.set_height(v)
        for s, m in zip(self.shown[1:], self.x_marks):
            x = s.run.x0[step_of(s, t)]
            m.set_data(np.arange(len(x)), np.clip(x, -self.x_lim, self.x_lim))
        for s, m in zip(self.shown[1:], self.u_marks):
            u = self._scaled(s.run.u0[step_of(s, t)])
            m.set_data(np.arange(len(u)), np.clip(u, -1.15, 1.15))
        self.panel.update(t)


class RobotView:
    """The robot itself (URDF meshes and kinematics of the models the QPs were
    linearized from, robot_models.py; data/robots from fetch_robot_models.py).

    3D: the robot in the reference solver's plant state, every link colored by
    the torque of its joint in the applied input u_0, relative to the torque
    limit; the support polygon (atlas: the pinned left sole, quadruped: the four
    pinned feet) with the ground projection of the center of mass (CoM) and its
    predicted path over the horizon for every shown solver; atlas (closed loop,
    every solver drives its own robot): the deviating solvers' robots as stick
    figures; quadruped: the contact forces of u_0 at the feet (wide translucent
    strokes) and the gripper's predicted path for every shown solver.
    Side panels: atlas: CoM offset from the sole center and the largest torque
    utilization; quadruped: trunk roll / pitch of the recorded state and the
    largest torque utilization."""
    # ReLUQP.jl: atlas uses h = 0.01 s, the quadruped's recorded states h = 0.005 s
    DT = {'atlas': 0.01, 'quadruped_arm': 0.005}
    VIEW = {'atlas': dict(elev=12, azim=-58), 'quadruped_arm': dict(elev=22, azim=-52)}
    ZOOM = {'atlas': 1.35, 'quadruped_arm': 1.05}
    FORCE_SCALE = 1 / 250.0  # m per N
    CMAP = matplotlib.colors.LinearSegmentedColormap.from_list('utilization', ['#cfcdc6', '#eda100', FAIL])

    def __init__(self, fig, shown, scenario, N, closed_loop):
        from daocp_ocps.robot_models import ROBOT_OF
        self.robot = robot = ROBOT_OF[scenario.name]()
        self.shown, self.closed_loop, self.name = shown, closed_loop, scenario.name
        self.dt = self.DT.get(scenario.name)
        model = robot.model
        self.link_joint = [model.actuating_joint(l) for l in model.order]
        gs = fig.add_gridspec(2, 2, width_ratios=[1.45, 1], left=0.0, right=0.97, top=0.88, bottom=0.12,
                              hspace=0.35, wspace=0.16)
        ax = self.ax = fig.add_subplot(gs[:, 0], projection='3d')
        style_3d(ax)
        # explicit drawing order: matplotlib would sort the ground plane against the robot by
        # their average depths and draw it over the legs; the robot mesh still sorts its own
        # triangles by depth, the overlays (CoM, forces, stick figures) are drawn on top
        ax.computed_zorder = False
        ref = shown[0].run

        # fixed camera around the reference robot's motion
        samples = np.unique(np.linspace(0, ref.T - 1, 8).astype(int))
        P = np.concatenate([model.triangles(robot.pose(ref.x0[j])).reshape(-1, 3) for j in samples])
        lo, hi = P.min(axis=0), P.max(axis=0)
        lo[2] = min(lo[2], robot.ground_z)
        center, half = (lo + hi) / 2, 0.55 * (hi - lo).max()
        ax.set_xlim(center[0] - half, center[0] + half)
        ax.set_ylim(center[1] - half, center[1] + half)
        ax.set_zlim(robot.ground_z, robot.ground_z + 2 * half)
        ax.set_box_aspect((1, 1, 1), zoom=self.ZOOM.get(scenario.name, 1.0))
        ax.view_init(**self.VIEW.get(scenario.name, {}))
        for setter in (ax.set_xlabel, ax.set_ylabel, ax.set_zlabel):
            setter('')
        ax.set_xticklabels([])
        ax.set_yticklabels([])
        ax.set_zticklabels([])
        elev, azim = np.radians(ax.elev), np.radians(ax.azim)
        cam = np.array([np.cos(elev) * np.cos(azim), np.cos(elev) * np.sin(azim), np.sin(elev)])
        self.light = (cam + np.array([0, 0, 0.6])) / np.linalg.norm(cam + np.array([0, 0, 0.6]))

        # ground, grid and support polygon
        g = robot.ground_z
        x0, x1, y0, y1 = center[0] - half, center[0] + half, center[1] - half, center[1] + half
        ground = Poly3DCollection([[(x0, y0, g), (x1, y0, g), (x1, y1, g), (x0, y1, g)]],
                                  facecolors='#f3f2ee', edgecolors='none', zorder=0)
        ax.add_collection3d(ground, autolim=False)
        step = 0.1 if half < 0.6 else 0.25
        segs = [[(x, y0, g), (x, y1, g)] for x in np.arange(np.ceil(x0 / step), np.floor(x1 / step) + 1) * step] + \
               [[(x0, y, g), (x1, y, g)] for y in np.arange(np.ceil(y0 / step), np.floor(y1 / step) + 1) * step]
        ax.add_collection3d(Line3DCollection(segs, colors=GRID, linewidths=0.5, zorder=0.1), autolim=False)
        sp = np.asarray(robot.support)
        ax.add_collection3d(Poly3DCollection([np.c_[sp, np.full(len(sp), g + 1e-4)]], facecolors='#2a78d6',
                                             alpha=0.18, edgecolors='none', zorder=0.2), autolim=False)
        outline = np.vstack([sp, sp[:1]])
        ax.plot(outline[:, 0], outline[:, 1], np.full(len(outline), g), color='#2a78d6', linewidth=1.0,
                linestyle=(0, (4, 2)), zorder=3.5)  # on top: visible through the feet
        self.support_center = sp.mean(axis=0)

        # the robot (reference solver) and the other shown solvers
        self.mesh = Poly3DCollection([], linewidths=0.15, zorder=1)
        ax.add_collection3d(self.mesh, autolim=False)
        self.com_line, = ax.plot([], [], [], color=REF_COLOR, linewidth=0.8, linestyle='--', zorder=2)
        self.artists = []
        for s in shown:
            stick = None
            if closed_loop and not s.is_ref:
                stick = Line3DCollection([], colors=s.color, linewidths=1.8, zorder=2.5)
                ax.add_collection3d(stick, autolim=False)
            com_dot, = ax.plot([], [], [], marker='o', markersize=6 if s.is_ref else 5, color=s.color,
                               linestyle='none', zorder=4)
            com_pred, = ax.plot([], [], [], color=s.color, linewidth=1.4, linestyle=':', zorder=3)
            forces = None
            if robot.contact_forces(robot.pose(ref.x0[0]), ref.u0[0]):
                forces = Line3DCollection([], colors=s.color, linewidths=5 if s.is_ref else 3.5, alpha=0.45,
                                          zorder=3)
                ax.add_collection3d(forces, autolim=False)
            ee_pred = [ax.plot([], [], [], color=s.color, linewidth=1.2, linestyle='--', zorder=3)[0]
                       for _ in robot.END_EFFECTORS] if scenario.name == 'quadruped_arm' else []
            self.artists.append((stick, com_dot, com_pred, forces, ee_pred))

        sm = matplotlib.cm.ScalarMappable(norm=matplotlib.colors.Normalize(0, 1), cmap=self.CMAP)
        cax = fig.add_axes([0.04, 0.16, 0.012, 0.22])
        cb = fig.colorbar(sm, cax=cax)
        cax.set_title('joint torque\n/ limit (u_0)', fontsize=8, color=TEXT_SECONDARY, loc='left', pad=6)
        cb.ax.tick_params(labelsize=7, colors=TEXT_SECONDARY)
        note = ('blue: support polygon (pinned left sole); dots: CoM ground projection,\n'
                'dotted: its predicted path over the horizon; thin lines: deviating solvers\' robots'
                if scenario.name == 'atlas' else
                'blue: support polygon (pinned feet); dots: CoM ground projection, dotted: predicted;\n'
                'dashed: predicted gripper path; strokes at the feet: contact forces of u_0 (1 m per 250 N)')
        ax.text2D(0.02, 0.97, note, transform=ax.transAxes, fontsize=8, color=TEXT_SECONDARY, va='top', wrap=True)

        # side panels
        util = [self.utilization_series(s.run) for s in shown]
        if scenario.name == 'atlas':
            com = [np.array([robot.model.com(robot.pose(x))[:2] for x in s.run.x0]) for s in shown]
            off = [100 * np.linalg.norm(c - self.support_center, axis=1) for c in com]
            self.panel = TimePanel(fig.add_subplot(gs[0, 1]), shown, off, 'CoM offset from sole center [cm]',
                                   self.dt, logy=False)
        else:
            ax1 = fig.add_subplot(gs[0, 1])
            style_2d(ax1)
            rp = np.degrees(np.array([self.roll_pitch(x) for x in ref.x0]))
            t = np.arange(ref.T) * self.dt
            ax1.plot(t, rp[:, 0], color=REF_COLOR, linewidth=1.5, label='roll')
            ax1.plot(t, rp[:, 1], color=REF_COLOR, linewidth=1.2, linestyle='--', label='pitch')
            ax1.legend(frameon=False, fontsize=8)
            ax1.set_xlabel('time [s]', color=TEXT_SECONDARY, fontsize=9)
            ax1.set_ylabel('trunk angle [deg]\n(recorded state)', color=TEXT_SECONDARY, fontsize=9)
            cursor = ax1.axvline(0, color=TEXT_SECONDARY, linewidth=0.8, linestyle='--')
            self.panel = SimpleNamespace(update=lambda j, c=cursor, dt=self.dt: c.set_xdata([j * dt, j * dt]))
        self.panel2 = TimePanel(fig.add_subplot(gs[1, 1]), shown, util, 'largest joint torque / limit (u_0)',
                                self.dt, logy=False)
        self.panel2.ax.axhline(1, color=FAIL, linewidth=0.8, linestyle='--')

    def roll_pitch(self, x):
        T = self.robot.pose(x)
        R = T[self.robot.model.root][:3, :3]
        return np.arctan2(R[2, 1], R[2, 2]), -np.arcsin(np.clip(R[2, 0], -1, 1))

    def utilization(self, u):
        lim = self.robot.joint_limit
        return {j: abs(tau) / lim[j] for j, tau in self.robot.torques(u).items() if j in lim}

    def utilization_series(self, run):
        return np.array([max(self.utilization(u).values()) if np.all(np.isfinite(u)) else np.nan
                         for u in run.u0])

    def update(self, t):
        robot, model = self.robot, self.robot.model
        ref = self.shown[0].run
        j = step_of(self.shown[0], t)
        T = robot.pose(ref.x0[j])
        tri = model.triangles(T)
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-15
        shade = 0.42 + 0.58 * np.abs(n @ self.light)
        u0 = ref.u0[j]
        util = self.utilization(u0) if np.all(np.isfinite(u0)) else {}
        link_util = np.array([util.get(jn, 0.0) if jn else 0.0 for jn in self.link_joint])
        rgb = self.CMAP(np.clip(link_util[model.face_link], 0, 1))[:, :3] * shade[:, None]
        colors = np.c_[rgb, np.ones(len(rgb))]
        self.mesh.set_verts(tri)
        self.mesh.set_facecolor(colors)
        self.mesh.set_edgecolor(colors)
        g = robot.ground_z
        for s, (stick, com_dot, com_pred, forces, ee_pred) in zip(self.shown, self.artists):
            js = step_of(s, t)
            Ts = T if (s.is_ref or not self.closed_loop) else robot.pose(s.run.x0[js])
            if stick is not None:
                stick.set_segments(model.skeleton(Ts))
            c = model.com(Ts)
            com_dot.set_data_3d([c[0]], [c[1]], [g])
            if s.is_ref:
                self.com_line.set_data_3d([c[0], c[0]], [c[1], c[1]], [g, c[2]])
            Xp = s.run.X[js]
            if np.all(np.isfinite(Xp)):
                poses = [robot.pose(x) for x in Xp]
                cp = np.array([model.com(P) for P in poses])
                com_pred.set_data_3d(cp[:, 0], cp[:, 1], np.full(len(cp), g))
                for line, link in zip(ee_pred, robot.END_EFFECTORS):
                    ep = np.array([P[link][:3, 3] for P in poses])
                    line.set_data_3d(*ep.T)
            else:
                com_pred.set_data_3d([], [], [])
                for line in ee_pred:
                    line.set_data_3d([], [], [])
            if forces is not None:
                u = s.run.u0[js]
                segs = [[p, p + f * self.FORCE_SCALE] for p, f in robot.contact_forces(Ts, u)] \
                    if np.all(np.isfinite(u)) else []
                forces.set_segments(segs)
        self.panel.update(t)
        self.panel2.update(t)


VIEWS = {'quadrotor': QuadrotorView, 'go2': Go2View, 'atlas': RobotView, 'quadruped_arm': RobotView,
         'quadrotor_challenging': AgileQuadrotorView, 'quadrotor_daocp_worst': AgileQuadrotorView}


# ----------------------------------------------------------------------
# per scenario
# ----------------------------------------------------------------------
def animate_scenario(scenario_name, files, args, tag):
    t_start = time.time()
    runs, N, closed_loop = {}, None, None
    for f in files:
        sc_name, N, closed_loop, run = load_run(f)
        runs[run.solver] = run
    scenario = PROBLEMS[scenario_name](N=N)
    if hasattr(scenario, 'reconstruct'):
        # recorded QP solutions are deltas of an iterate (quadrotor_agile): absolute values
        for run in runs.values():
            run.x0, run.X, run.U = scenario.reconstruct(run.x0, run.X, run.U)
    ref_name = args.reference if args.reference in runs else sorted(runs)[0]
    if ref_name != args.reference:
        print(f"{scenario_name}: no {args.reference} trajectory, using {ref_name} as the reference")
    ref, shown, matching, not_shown, rows = classify(runs, ref_name, closed_loop, args.tol, args.max_shown)

    lines = [f"\n{scenario_name} ({'closed' if closed_loop else 'open'} loop, {ref.T} steps), "
             f"reference {ref_name}:",
             f"  {'solver':22s} {'max rel. deviation':>18s} {'failed QPs':>10s}  steps"]
    for name, dev, n_fail, T, stopped in rows:
        dev_s = 'inf' if not np.isfinite(dev) else f"{dev:.2e}"
        mark = '' if dev < args.tol else '  <- drawn' if name in [s.run.solver for s in shown] else '  <- deviates'
        lines.append(f"  {name:22s} {dev_s:>18s} {n_fail:10d}  {T}{' (stopped)' if stopped else ''}{mark}")

    fig = plt.figure(figsize=(13, 7.2), dpi=args.dpi)
    fig.patch.set_facecolor('white')
    view_cls = VIEWS.get(scenario_name, StateSpaceView)
    if view_cls is RobotView and (args.state_space or not robot_data_available(scenario_name)):
        if not args.state_space:
            lines.append("  robot models missing (run fetch_robot_models.py): state-space view")
        view_cls = StateSpaceView
    view = view_cls(fig, shown, scenario, N, closed_loop)
    dt = getattr(view, 'dt', None)
    title = fig.text(0.01, 0.97, '', fontsize=13, fontweight='bold', color=TEXT, va='top')
    status = fig.text(0.01, 0.925, '', fontsize=9, color=FAIL, va='top')
    legend_and_caption(fig, shown, matching, not_shown, args.tol)

    frames = list(range(0, ref.T, args.stride))
    if frames[-1] != ref.T - 1:
        frames.append(ref.T - 1)

    def update(t):
        when = f"t = {t * dt:5.2f} s, " if dt else ''
        title.set_text(f"{scenario_name}: MPC solutions, {when}step {t}/{ref.T - 1}")
        failed = [s.run.solver for s in shown if t < s.run.T and not s.run.success[t]]
        stopped = [s.run.solver for s in shown if t >= s.run.T]
        msg = []
        if failed:
            msg.append("QP failed at this step: " + ", ".join(failed))
        if stopped:
            msg.append("loop stopped: " + ", ".join(stopped))
        status.set_text('   '.join(msg))
        view.update(t)
        return []

    fps = args.fps or (min(50, round(1 / dt / args.stride)) if dt else 20)
    out_fmt = args.format
    if out_fmt == 'mp4' and shutil.which('ffmpeg') is None:
        print("ffmpeg not found, writing a gif")
        out_fmt = 'gif'
    out = args.out_dir / f"{scenario_name}_animation_{tag}.{out_fmt}"
    writer = animation.FFMpegWriter(fps=fps, bitrate=2400) if out_fmt == 'mp4' else animation.PillowWriter(fps=fps)
    anim = animation.FuncAnimation(fig, update, frames=frames, blit=False)
    anim.save(out, writer=writer, dpi=args.dpi)
    plt.close(fig)
    lines.append(f"  -> {out} ({len(frames)} frames at {fps} fps, {time.time() - t_start:.0f} s)")
    return '\n'.join(lines)


def robot_data_available(scenario_name):
    robots = HERE / 'data' / 'robots'
    files = {'atlas': ['atlas.urdf', 'atlas_meshes.npz'],
             'quadruped_arm': ['widowGo1.urdf', 'widowGo1_meshes.npz', 'widowGo1_ref.npz']}
    return all((robots / f).exists() for f in files.get(scenario_name, []))


def _worker(job):
    scenario_name, files, args, tag = job
    try:
        return animate_scenario(scenario_name, files, args, tag)
    except Exception:
        return f"\n{scenario_name}: FAILED\n{traceback.format_exc()}"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('directory', nargs='?', type=Path,
                    help="trajectories_<stamp> directory or run archive run_<stamp>.tar.gz of "
                         "run_daocp_benchmark (default: the latest directory, else the latest archive)")
    ap.add_argument('--scenarios', nargs='+', help="only these scenarios (default: all in the directory)")
    ap.add_argument('--reference', default=REFERENCE_SOLVER, help="reference solver (default: %(default)s)")
    ap.add_argument('--tol', type=float, default=1e-2,
                    help="largest relative deviation from the reference that counts as the same "
                         "solution (default: %(default)s)")
    ap.add_argument('--max-shown', type=int, default=len(SERIES),
                    help="most deviating solvers drawn (default: %(default)s)")
    ap.add_argument('--stride', type=int, default=1, help="animate every STRIDE-th MPC step")
    ap.add_argument('--fps', type=int, default=None,
                    help="frames per second (default: real time where the sample time is known, else 20)")
    ap.add_argument('--dpi', type=int, default=100)
    ap.add_argument('--format', choices=('mp4', 'gif'), default='mp4')
    ap.add_argument('--out-dir', type=Path, default=OUT_DIR)
    ap.add_argument('--jobs', type=int, default=None, help="processes (default: one per scenario)")
    ap.add_argument('--state-space', action='store_true',
                    help="atlas / quadruped_arm: the state-space bars instead of the robot view")
    args = ap.parse_args(argv)

    source = args.directory or default_input()
    with contextlib.ExitStack() as stack:
        if is_archive(source):
            root = stack.enter_context(open_run(source, lambda name: 'trajectories_' in name))
            directory = find_trajectory_dir(root)
            if directory is None:
                sys.exit(f"{source}: no trajectories in the archive (run with --no-trajectories?)")
            tag = run_tag(source)
            print(f"Trajectories: {source} ({directory.name})")
        else:
            directory = source
            tag = directory.name.removeprefix('trajectories_')
            print(f"Trajectories: {directory}")
        animate_all(directory, tag, args)


def animate_all(directory, tag, args):
    files = {}
    for f in sorted(directory.glob('*__*.npz')):
        files.setdefault(f.name.split('__')[0], []).append(f)
    scenarios = args.scenarios or list(files)
    missing = [s for s in scenarios if s not in files]
    if missing:
        sys.exit(f"No trajectories for {missing} in {directory}")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    jobs = [(s, files[s], args, tag) for s in scenarios]
    n_proc = max(1, min(args.jobs or len(jobs), len(jobs)))
    if n_proc == 1:
        reports = map(_worker, jobs)
    else:
        pool = multiprocessing.get_context('fork').Pool(n_proc)
        reports = pool.imap(_worker, jobs)
    for report in reports:  # all done before an extracted archive is removed
        print(report, flush=True)


if __name__ == '__main__':
    main()
