"""
NMPC of a hanging chain of masses connected by springs.

Model:   Wirsching, Bock, Diehl, "Fast NMPC of a chain of masses connected
         by springs", IEEE CACSD 2006.
Example: reproduces the closed-loop NMPC benchmark used in
         Frison et al., "HPIPM: a high-performance quadratic programming
         framework for model predictive control", IFAC 2020.

At every MPC sampling time a single QP approximation of the NMPC problem
is built (RTI-style: dynamics linearized around the shifted previous
solution, quadratic tracking objective evaluated exactly) and solved with
several QP solvers via `benchmark_suite`. Results are logged with the
`Logger` and each solver's timing/accuracy is compared exactly as for the
random-QP benchmarks; in addition, the closed-loop chain trajectory is
plotted (as in the HPIPM paper).
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from tqdm import tqdm

from benchmark_suite import *
from benchmark_suite.problem_generation.hanging_chain_generator import (
    ChainMassModel, HangingChainQPGenerator)

SILENT = True

# ---------------------------------------------------------------------
# problem setup
# ---------------------------------------------------------------------
N_MASS = 5          # number of free masses (last one is velocity controlled)
N_HORIZON = 5       # MPC prediction horizon
TS = 0.1             # sampling time [s]
N_SIM = 60           # number of closed-loop MPC steps

model = ChainMassModel(n_mass=N_MASS, Ts=TS)

wall_norm_vector = model.wall_norm_vector
p_last_rest = wall_norm_vector + np.array([1.0, 0.0, 0.0])
p_last_target = p_last_rest + np.array([1.0, 0.0, 0.0])

x_rest = model.compute_equilibrium(p_last_rest)
x_ref = model.compute_equilibrium(p_last_target, x_guess=x_rest[:-3])
u_ref = np.zeros(model.nu)

qp_gen = HangingChainQPGenerator(model, N=N_HORIZON)

# ---------------------------------------------------------------------
# solver suite
# ---------------------------------------------------------------------
# initial_guesses: 'zero' (cold, no initial guess) and/or 'warm' (perturbed reference solution)
suite = SolverSuite(['ipopt', 'ipopt-accurate', 'fatrop', 'fatrop-qp', 'fatrop-opti', 'proxqp', 'osqp'],#, 'qpoases'],
                    initial_guesses=('zero', 'warm'))
suite.add_hpipm_variants()
suite.silent = SILENT
logger = Logger(reference_solver='ipopt-accurate')

# ---------------------------------------------------------------------
# closed loop MPC simulation
# ---------------------------------------------------------------------
x_sim = [x_rest.copy()]
u_sim = []

x_lin = [x_rest.copy() for _ in range(N_HORIZON + 1)]
u_lin = [u_ref.copy() for _ in range(N_HORIZON)]

def loop_body_mpc(step, x_curr, x_ref, u_ref, x_lin, u_lin, override_control=None):
    qp_gen.generate(x_curr, x_ref, u_ref, x_lin, u_lin)
    qp_gen.generate_acados()
    suite.solve(qp_gen)
    logger.log(suite, problem=qp_gen)

    # closed loop: apply the reference solver's cold (zero initial guess) solution
    ref_solver = suite.get_cold_result('ipopt-accurate')
    if ref_solver.x_sol is None:
        raise RuntimeError(f"Reference solver failed to solve MPC step {step}")
    x_traj, u_traj = qp_gen.extract_trajectory(ref_solver.x_sol)

    u0 = u_traj[0] if override_control is None else override_control
    x_next = np.asarray(model.f_disc(x_curr, u0)).flatten()

    return x_next, u0, x_traj, u_traj

x_curr = x_rest.copy()
if SILENT:
    # for step in range(N_SIM):
    for step in tqdm(range(N_SIM)):
        override_control = None if step > 5 else np.array([-1, 1, 1])
        x_curr, u0, x_traj, u_traj = loop_body_mpc(step, x_curr, x_ref, u_ref, x_lin, u_lin, override_control)
        x_sim.append(x_curr.copy())
        u_sim.append(u0.copy())
else:
    for step in range(N_SIM):
        print(f"Closed-loop MPC step {step}/{N_SIM}")
        override_control = None if step > 5 else np.array([-1, 1, 1])
        x_curr, u0, x_traj, u_traj = loop_body_mpc(step, x_curr, x_ref, u_ref, x_lin, u_lin, override_control)
        x_sim.append(x_curr.copy())
        u_sim.append(u0.copy())

logger.print_summary()
logger.print_all_error_messages()

# ---------------------------------------------------------------------
# post-processing: solver benchmark plots (one "problem" per MPC step)
# ---------------------------------------------------------------------
# one figure per initial-guess mode
plot_per_mode(plot_time_per_iteration, logger, 'time_per_iteration', time_field='t_total', show=False, save=True)
plot_per_mode(plot_rel_error_distribution, logger, 'rel_err_norm_dist', show=False, save=True)

# ---------------------------------------------------------------------
# chain-shape visualization
# ---------------------------------------------------------------------
def chain_positions(x, model):
    p, _ = model.unpack(x)
    pts = [model.wall_pos] + [np.asarray(pi).flatten() for pi in p]
    return np.array(pts)

fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111, projection='3d')

snapshot_idx = np.linspace(0, len(x_sim) - 1, len(x_sim), dtype=int)
colors = plt.cm.viridis(np.linspace(0, 1, len(snapshot_idx)))
for c, idx in zip(colors, snapshot_idx):
    pts = chain_positions(x_sim[idx], model)
    ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], '-o', color=c, label=f"step {idx}")

pts_ref = chain_positions(x_ref, model)
ax.plot(pts_ref[:, 0], pts_ref[:, 1], pts_ref[:, 2], 'k--x', label="reference")

ax.set_xlabel('x [m]')
ax.set_ylabel('y [m]')
ax.set_zlabel('z [m]')
ax.set_title(f'Hanging chain NMPC ({N_MASS} masses)')
# ax.legend(loc='upper left', fontsize=8)
plt.tight_layout()
plt.savefig("benchmark_suite/output/hanging_chain_trajectory.png", dpi=300)

# create real-time animation 
from matplotlib.animation import FuncAnimation, PillowWriter

def update(frame):
    ax.cla()
    curr_time = frame
    ax.set_title(f'Hanging chain NMPC ({N_MASS} masses) at t = {curr_time:.2f} s')
    
    # find index of closest simulation step to current time
    idx = min(range(len(x_sim)), key=lambda i: abs(i * TS - curr_time))
        
    pts = chain_positions(x_sim[idx], model)
    ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], '-o', color='blue', label=f"step {idx}")
    pts_ref = chain_positions(x_ref, model)
    ax.plot(pts_ref[:, 0], pts_ref[:, 1], pts_ref[:, 2], 'k--x', label="reference")
    ax.set_xlabel('x [m]')
    ax.set_ylabel('y [m]')
    ax.set_zlabel('z [m]')
    ax.set_title(f'Hanging chain NMPC ({N_MASS} masses)')
    
    # fix limits
    ax.set_xlim([-0.5, 3.0])
    ax.set_ylim([-1.0, 1.0])
    ax.set_zlim([-1.0, 1.0])
    
    # equal aspect ratio
    ax.set_box_aspect([1, 1, 1])

frame_times = np.linspace(0, N_SIM * TS + 0.5, N_SIM + 1)
ani = FuncAnimation(fig, update, frames=frame_times, interval=500)
ani.save("benchmark_suite/output/hanging_chain_trajectory.mp4", writer='ffmpeg', fps=24, dpi=300)

plt.show()
