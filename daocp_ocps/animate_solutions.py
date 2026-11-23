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
  go2            3D, following the robot: body (roll, pitch, yaw), legs to the
                 scripted footholds (swing feet on an arc), ground reaction
                 forces u_0 (wide translucent strokes, 1 m per 300 N),
                 predicted CoM horizon; side panels: CoM position and yaw
                 tracking errors over time
  atlas,         state-space view (linearized models in deviation coordinates,
  quadruped_arm  no kinematics available): bars of the plant state and of the
                 applied input u_0 (relative to its bound), and a time series
                 (closed loop: |x|, open loop: input deviation from the reference)

One process per scenario. Output: output/<scenario>_animation_<stamp>.mp4 (gif
if ffmpeg is missing or with --format gif).

Usage (from the repository root, inside the container):
    python3 daocp_ocps/animate_solutions.py                     # latest run
    python3 daocp_ocps/animate_solutions.py daocp_ocps/logs/trajectories_<stamp>
    python3 daocp_ocps/animate_solutions.py --scenarios go2 --tol 0.05 --stride 2
"""

import argparse
import multiprocessing
import shutil
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import animation
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, NullFormatter
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from daocp_ocps.problems import PROBLEMS  # noqa: E402
from daocp_ocps.problems import go2 as go2_model  # noqa: E402
from daocp_ocps.problems import quadrotor as quad_model  # noqa: E402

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


def latest_trajectory_dir():
    dirs = sorted((p for p in LOG_DIR.glob('trajectories_*') if p.is_dir()), key=lambda p: p.stat().st_mtime)
    if not dirs:
        sys.exit(f"No trajectories_* directory in {LOG_DIR}: run run_daocp_benchmark.py first "
                 f"(without --no-trajectories).")
    return dirs[-1]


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


VIEWS = {'quadrotor': QuadrotorView, 'go2': Go2View}


# ----------------------------------------------------------------------
# per scenario
# ----------------------------------------------------------------------
def animate_scenario(scenario_name, files, args, tag):
    t_start = time.time()
    runs, N, closed_loop = {}, None, None
    for f in files:
        sc_name, N, closed_loop, run = load_run(f)
        runs[run.solver] = run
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

    scenario = PROBLEMS[scenario_name](N=N)
    fig = plt.figure(figsize=(13, 7.2), dpi=args.dpi)
    fig.patch.set_facecolor('white')
    view = VIEWS.get(scenario_name, StateSpaceView)(fig, shown, scenario, N, closed_loop)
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


def _worker(job):
    scenario_name, files, args, tag = job
    try:
        return animate_scenario(scenario_name, files, args, tag)
    except Exception:
        return f"\n{scenario_name}: FAILED\n{traceback.format_exc()}"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('directory', nargs='?', type=Path,
                    help="trajectories_<stamp> directory of run_daocp_benchmark (default: the latest)")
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
    args = ap.parse_args(argv)

    directory = args.directory or latest_trajectory_dir()
    files = {}
    for f in sorted(directory.glob('*__*.npz')):
        files.setdefault(f.name.split('__')[0], []).append(f)
    scenarios = args.scenarios or list(files)
    missing = [s for s in scenarios if s not in files]
    if missing:
        sys.exit(f"No trajectories for {missing} in {directory}")
    tag = directory.name.removeprefix('trajectories_')
    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Trajectories: {directory}")

    jobs = [(s, files[s], args, tag) for s in scenarios]
    n_proc = max(1, min(args.jobs or len(jobs), len(jobs)))
    if n_proc == 1:
        reports = map(_worker, jobs)
    else:
        pool = multiprocessing.get_context('fork').Pool(n_proc)
        reports = pool.imap(_worker, jobs)
    for report in reports:
        print(report, flush=True)


if __name__ == '__main__':
    main()
