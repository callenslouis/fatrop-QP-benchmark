"""
MPC benchmark of the benchmark_suite QP solvers on the DAOCP example OCPs.

Per scenario, every solver runs its own full MPC loop:
  - the solver is built once for the scenario's fixed QP structure
    (ParametricOcpQp: all QP data are parameters) and re-solved with the data of
    every step, nothing is rebuilt inside the loop
  - step 0 is a cold solve (zero initial guess, 'zero' options of
    solver_meta.yaml); every later step is warm-started from the solver's own
    solution of the previous step, shifted by one stage (primal and duals, see
    ParametricOcpQp.shifted_warm_start), with the 'warm' options (and the
    MPC_WARM_START_OPTS overrides below); MPC_SOLVER_OPTS overrides the
    solver_opts of ProxQP and OSQP in both modes
  - closed-loop scenarios (atlas, the quadrotors; go2 if asked for) apply the first control of
    the solver's own solution to the plant, so every solver drives its own
    trajectory; open-loop ones (quadruped_arm) see the same QPs for all solvers
  - a solver's loop stops early if it returns no (finite) solution, or the
    plant state becomes non-finite

Repeated runs (--runs R, as the DAOCP paper, which averages over 50 runs per
simulation step): every (scenario, solver) MPC loop is timed in R independent
runs, each a fresh process with its own solver instances. The runs are
deterministic (same QPs, same solutions), only the timings differ; the
post-processing averages them per MPC step (run_averaging.py). The timed runs
only solve the benchmarked solver, nothing else runs between their steps.

Accuracy: one extra, untimed 'accuracy' pass per (scenario, solver) runs the
same loop and solves every step with the reference solver (--reference) as
well: built once, warm-started from its previous reference solution along the
solver's trajectory, with a cold retry if that fails. Its rel_err_norm,
rel_obj_diff and ref_success are copied into the records of the timed runs
whose solution of that step is the same (same objective; column
same_as_accuracy_run), which is every step of a deterministic run. The pass
also saves the trajectories. Its timings are not used (the reference solves
between the steps change the cache state).

Parallel: every (scenario, solver, run) and every accuracy pass is a task that
runs in its own process (its own problem, solver and reference instances, no
shared native state), at most --jobs at a time, each pinned to its own
physical core (one logical CPU per core, so no two tasks share a hyperthread
pair). The solve times are measured with the other tasks running: all solvers
see the same machine load, but absolute times can differ from a quiet machine
(--jobs 1 for that). A task that crashes loses only its own results; on Ctrl-C
the running tasks stop and everything solved so far is saved.

Records: one per (solver, MPC step, run); initial_guess 'zero' (step 0) /
'warm' (later steps), 'problem' = 'mpc_step' (the same index for all solvers
and runs), extra columns 'scenario', 'mpc_step', 'run', 'warm_start_type'
('none' / 'shifted'), 'same_as_accuracy_run' and 't_setup' (build time of the
solver instance used, s). The printed summaries and the figures below use the
run averages.

Logs:    daocp_ocps/logs/<scenario>_<timestamp>_<pid>.csv (+ _summary.txt), the
         timed runs; <scenario>_<timestamp>_<pid>_accuracy.csv, the accuracy
         pass; combined_<timestamp>_<pid>.csv, the timed runs of all scenarios
Figures: daocp_ocps/output/<scenario>_<plot>_warm_<timestamp>_<pid>.png
Trajectories (unless --no-trajectories, for animate_solutions.py):
         daocp_ocps/logs/trajectories_<timestamp>_<pid>/<scenario>__<solver>.npz
         per MPC step: the plant state x0, the solution vector w (float32, in
         ParametricOcpQp order, NaN if none) and the success flag
Archive (unless --no-archive): daocp_ocps/logs/run_<timestamp>_<pid>.tar.gz,
         one file with everything above of this run (logs, figures,
         trajectories) plus command_<timestamp>_<pid>.txt (the command line); the files
         themselves are kept

Run from fatrop-QP-benchmark (inside the container), e.g.
    python3 daocp_ocps/run_daocp_benchmark.py                        # everything
    python3 daocp_ocps/run_daocp_benchmark.py --runs 20
    python3 daocp_ocps/run_daocp_benchmark.py --problems atlas --steps 20 --runs 2
"""

import argparse
import io
import os
import shlex
import sys
import tarfile
import time
import traceback
from datetime import datetime
from pathlib import Path

# before numpy / matplotlib are imported (see run_parallel_benchmark.py); the
# worker processes inherit them
for _var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_var, '1')
os.environ.setdefault('MPLBACKEND', 'Agg')  # figures are saved, not shown

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # fatrop-QP-benchmark: benchmark_suite, daocp_ocps

import contextlib
import multiprocessing
import queue as queue_module
import signal

import matplotlib.pyplot as plt
import numpy as np
import yaml
from tqdm import tqdm

from benchmark_suite import (Logger, plot_iter_profile, plot_per_mode, plot_rel_error_distribution,
                             plot_time_profile)
from benchmark_suite.problem_solving.solver_suite import suppress_output
from benchmark_suite.problem_solving.warm_start import WarmStart
from daocp_ocps.mpc_solvers import make_mpc_solver
from daocp_ocps.parametric_ocp_qp import ParametricOcpQp
from daocp_ocps.problems import PROBLEMS
from daocp_ocps.run_averaging import average_records

DEFAULT_RUNS = 10
ACCURACY = 'accuracy'  # run id of the accuracy pass (the timed runs are 0..R-1)
# accuracy is copied from the accuracy pass if the objective of a step matches to this
# relative tolerance (deterministic runs give the same bits)
SAME_SOLUTION_RTOL = 1e-9

# the solvers of run_parallel_benchmark.py (plus the hpipm-*-none variants)
DEFAULT_SOLVERS = ['fatrop', 'ipopt', 'ipopt-accurate', 'fatrop-qp', 'fatrop-qp-fast',
                   'proxqp', 'osqp', 'piqp', 'daocp',
                   # the fatrop variants with the vectorized LU kernel (patches/fatrop_fast_lu.md)
                   'fatrop-fastlu', 'fatrop-qp-fastlu', 'fatrop-qp-fast-fastlu']
HPIPM_SOLVERS = ['hpipm-speed-none', 'hpipm-robust-none', 'hpipm-balance-none']
REFERENCE_SOLVER = 'ipopt-accurate'
# scenarios run by default: the DAOCP paper's quadrotor benchmark (quadrotor_agile.py) replaces
# the repo example 'quadrotor'; that one and the synthetic go2 are still available via --problems
DEFAULT_PROBLEMS = ['atlas', 'quadruped_arm', 'quadrotor_challenging', 'quadrotor_daocp_worst']
# MPC overrides of solver_meta.yaml's warm_start_opts. The hpipm floors there
# (lam0_min = t0_min = 1e-6) suit the perturbed-reference warm start of
# SolverSuite, which is close to optimal. The shifted MPC warm start is not
# (duplicated last stage, bounds that change between steps): with 1e-6, HPIPM
# failed (MINSTEP) at 22-29 of 40 go2 steps and then kept failing; 1e-3
# solved every step of all four scenarios (1e-2 too, with more iterations;
# warm_start 1, primal only, needs 13-15 instead of ~4 iterations on atlas)
MPC_WARM_START_OPTS = {name: {'lam0_min': 1.0e-3, 't0_min': 1.0e-3}
                       for name in [f'hpipm-{m}-{c}' for m in ('speed', 'robust', 'balance')
                                    for c in ('none', 'partial', 'full')]}
# MPC overrides of solver_meta.yaml's solver_opts (cold and warm), merged into them. With the
# shared eps_rel = 1e-4 (and OSQP's default eps_abs = 1e-3), the relative stopping tests of
# ProxQP and OSQP scale with the large data norms of these OCPs and accept far-from-optimal
# points as solved: in run 2026_11_24_185245, ProxQP stopped after 1-2 iterations at 30-80 %
# relative error on atlas (also cold), OSQP was 1 % off after 25 iterations and hit
# max_iter = 500 at 157 atlas steps. The randomized QPs of SolverSuite do not show this
# (median errors 3e-5 / 3e-6), so solver_meta.yaml is left unchanged. Here both use the
# absolute tolerance of the other solvers (tol = 1e-4) without a relative term, and OSQP
# its own default iteration limit. The thesis results (run 2026_11_25_100542_17) use these
# overrides: ProxQP median relative errors 0.6 / 0.55 / 4.8 / 0.21 % on the four scenarios,
# OSQP at max_iter = 4000 on 177 of 299 warm atlas steps.
MPC_SOLVER_OPTS = {
    'proxqp': {'eps_abs': 1.0e-4, 'eps_rel': 0.0},
    'osqp': {'eps_abs': 1.0e-4, 'eps_rel': 0.0, 'max_iter': 4000},
}
META_PATH = HERE.parent / 'benchmark_suite' / 'problem_solving' / 'solver_meta.yaml'
LOG_DIR = HERE / 'logs'
OUTPUT_DIR = HERE / 'output'


def physical_cpus():
    """One logical CPU per physical core (package, core) of this process's
    affinity, in CPU order."""
    out, seen = [], set()
    for cpu in sorted(os.sched_getaffinity(0)):
        topo = Path(f'/sys/devices/system/cpu/cpu{cpu}/topology')
        try:
            key = ((topo / 'physical_package_id').read_text().strip(), (topo / 'core_id').read_text().strip())
        except OSError:
            key = ('cpu', cpu)
        if key not in seen:
            seen.add(key)
            out.append(cpu)
    return out


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--problems', nargs='+', choices=list(PROBLEMS), default=DEFAULT_PROBLEMS,
                   help=f'scenarios to run (default: {" ".join(DEFAULT_PROBLEMS)})')
    p.add_argument('--steps', type=int, default=None,
                   help="MPC steps (QPs) per scenario and solver (default: each scenario's upstream value)")
    p.add_argument('--horizon', type=int, default=None,
                   help="override the horizon N of every scenario (default: the upstream N)")
    p.add_argument('--solvers', nargs='+', default=DEFAULT_SOLVERS, help='solvers (solver_meta.yaml names)')
    p.add_argument('--no-hpipm', action='store_true', help=f'do not add {", ".join(HPIPM_SOLVERS)}')
    p.add_argument('--runs', type=int, default=DEFAULT_RUNS,
                   help=f'timed runs of every (scenario, solver) MPC loop, averaged per MPC step '
                        f'in the post-processing (default: {DEFAULT_RUNS})')
    p.add_argument('--reference', default=REFERENCE_SOLVER, help='reference solver for the accuracy columns')
    p.add_argument('--jobs', type=int, default=None,
                   help='tasks (scenario, solver loops) running at the same time '
                        '(default: the number of physical cores available)')
    p.add_argument('--no-pin', action='store_true', help='do not pin the tasks to cores')
    p.add_argument('--inf-bound', type=float, default=None,
                   help='clamp infinite bounds to +-INF_BOUND (default: keep inf)')
    p.add_argument('--no-plots', action='store_true', help='only save the logs')
    p.add_argument('--no-trajectories', action='store_true',
                   help='do not save the per-step solutions (for animate_solutions.py)')
    p.add_argument('--verbose', action='store_true', help='do not silence the solvers')
    p.add_argument('--no-archive', action='store_true',
                   help='do not pack the logs, figures and trajectories of the run into one .tar.gz')
    p.add_argument('--progress', choices=('full', 'scenario'), default='full',
                   help="progress bars: total, per scenario and per solver ('full'), or without the "
                        "per-solver bars ('scenario'); only the total bar without a terminal")
    return p.parse_args()


class MpcLogger(Logger):
    """Logger with one record per (solver, MPC step); same columns as Logger.log."""

    def log_step(self, scenario, step, solver_name, result, ref, problem, warm, t_setup, run=0):
        self.problem_idx = max(self.problem_idx, step)
        x_ref = ref.x_sol if ref is not None else None
        ref_norm = np.linalg.norm(x_ref) if x_ref is not None else None
        obj_ref = ref.obj_val if ref is not None else None
        rel_err_norm = rel_obj_diff = None
        if result.x_sol is not None and x_ref is not None and ref_norm:
            rel_err_norm = np.linalg.norm(result.x_sol - x_ref) / ref_norm
        if result.obj_val is not None and obj_ref is not None and obj_ref:
            rel_obj_diff = abs(result.obj_val - obj_ref) / abs(obj_ref)
        record = {
            'problem': step,
            'solver': solver_name,
            'initial_guess': 'warm' if warm else 'zero',
            **self._problem_dims(problem),
            'return_status': result.return_status,
            'success': result.return_status == 'SOLVER_RET_SUCCESS',
            'ref_success': ref is not None and ref.return_status == 'SOLVER_RET_SUCCESS',
            'nb_iter': result.nb_iter,
            't_total': result.t_total,
            't_solver_func_call': result.t_solver_func_call,
            't_algorithm': result.t_algorithm,
            't_func_eval': result.t_func_eval,
            'obj_val': result.obj_val,
            'rel_err_norm': rel_err_norm,
            'rel_obj_diff': rel_obj_diff,
            **self._constraint_violation(problem, result.x_sol, self._equality_mask(problem)),
            'err_msg': result.err_msg,
            'warm_start_used': result.warm_start_used,
            'warm_start_type': 'shifted' if warm else 'none',
            't_setup': t_setup,
            'scenario': scenario,
            'mpc_step': step,
            'run': run,
        }
        if result.solver_stats is not None:
            for k, v in result.solver_stats.items():
                if k != 'return_flag':
                    record[f'{result.name}_{k}'] = v
        self.records.append(record)

    @staticmethod
    def _warm_start_text(df):
        df_warm = df[df['initial_guess'] == 'warm']
        lines = ["warm start: the solver's own solution of the previous MPC step, shifted by one stage"]
        if 'warm_start_used' in df_warm.columns:
            used = df_warm.groupby('solver')['warm_start_used'].first()
            ignored = sorted(used[used == 'none'].index)
            if ignored:
                lines.append(f"solvers that ignore the warm start: {', '.join(ignored)}")
        return "\n".join(lines)


def quiet(silent):
    return suppress_output() if silent else contextlib.nullcontext()


def solve(solver, problem, warm_start, silent):
    with quiet(silent):
        solver.solve(problem, warm_start)
    return solver.result()


def finite_solution(result):
    return result is not None and result.x_sol is not None and np.all(np.isfinite(result.x_sol))


class Reference:
    """Reference solves along one solver's trajectory: warm-started from the
    previous reference solution (shifted), cold retry on failure. For open-loop
    scenarios the results are cached per step (the QPs do not depend on the
    solver)."""

    def __init__(self, name, meta, problem, silent, cache):
        self.name, self.silent, self.cache = name, silent, cache
        self.cold = make_mpc_solver(name, meta, problem, False)
        self.warm = make_mpc_solver(name, meta, problem, True)
        self.results = {}
        self.prev = None

    def restart(self):
        self.prev = None

    def solve(self, problem, step, x0):
        if self.cache and step in self.results:
            self.prev = self.results[step]
            return self.prev
        ref = None
        if finite_solution(self.prev):
            ws = WarmStart(*problem.shifted_warm_start(self.prev.x_sol, self.prev.lam_g_sol, x0))
            ref = solve(self.warm, problem, ws, self.silent)
        if ref is None or ref.return_status != 'SOLVER_RET_SUCCESS':
            ref = solve(self.cold, problem, None, self.silent)
        self.prev = ref
        if self.cache:
            self.results[step] = ref
        return ref

    def close(self):
        self.cold.close()
        self.warm.close()


class TrajectoryRecorder:
    """Per MPC step: the plant state x0, the solution w and the success flag
    of one solver's loop; save() writes them to an npz."""

    def __init__(self, scenario, solver, problem):
        self.scenario, self.solver, self.problem = scenario, solver, problem
        self.steps, self.x0, self.w, self.success = [], [], [], []

    def __call__(self, step, x0, result):
        w = np.full(self.problem.n_w, np.nan)
        if result is not None and result.x_sol is not None:
            w = np.asarray(result.x_sol, dtype=float).ravel()
        self.steps.append(step)
        self.x0.append(np.asarray(x0, dtype=float).ravel())
        self.w.append(w)
        self.success.append(result is not None and result.return_status == 'SOLVER_RET_SUCCESS')

    def save(self, path):
        if not self.steps:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, scenario=self.scenario.name, solver=self.solver,
                            closed_loop=self.scenario.closed_loop, N=self.problem.N,
                            nx=np.asarray(self.problem.nx), nu=np.asarray(self.problem.nu),
                            steps=np.asarray(self.steps), x0=np.asarray(self.x0),
                            w=np.asarray(self.w, dtype=np.float32), success=np.asarray(self.success))


def run_solver_loop(scenario, n_steps, name, meta, problem, reference, logger, silent, tick=None,
                    stop_requested=lambda: False, record=None, accuracy=True, run=0):
    """One solver's full MPC loop on scenario, logged into logger with run id
    `run`. If accuracy, reference is a Reference, or None if name is the
    reference solver itself (its own results are the reference); without
    accuracy no reference is solved (accuracy columns empty, ref_success
    False, filled in later from the accuracy pass). An exception stops this
    loop only; KeyboardInterrupt propagates. tick() is called after every
    step; the loop ends before the next step once stop_requested() is true.
    record(step, x0, result), if given, is called with every step's solution."""
    cold = warm = None
    try:
        with quiet(silent):
            cold = make_mpc_solver(name, meta, problem, False)
            warm = make_mpc_solver(name, meta, problem, True)
        scenario.reset()
        if reference is not None:
            reference.restart()
        prev = None
        for step in range(n_steps):
            if stop_requested():
                return
            data = scenario.qp_data(step)
            problem.set_data(data)
            if prev is None:
                solver, ws = cold, None
            else:
                solver = warm
                ws = WarmStart(*problem.shifted_warm_start(prev.x_sol, prev.lam_g_sol, data.x0))
            result = solve(solver, problem, ws, silent)
            if not accuracy:
                ref = None
            else:
                ref = result if reference is None else reference.solve(problem, step, data.x0)
            logger.log_step(scenario.name, step, name, result, ref, problem, ws is not None, solver.t_setup, run)
            if record is not None:
                record(step, data.x0, result)
            if tick is not None:
                tick()
            if not finite_solution(result):
                print(f"\n{scenario.name}: {name} returned no finite solution at MPC step {step} "
                      f"({result.return_status}), stopping its loop after {step + 1} QPs")
                return
            prev = result
            if scenario.closed_loop:
                scenario.advance(step, *problem.extract_trajectory(result.x_sol))
                if not np.all(np.isfinite(scenario.x)):
                    print(f"\n{scenario.name}: {name}'s closed loop diverged at MPC step {step}, stopping")
                    return
    except KeyboardInterrupt:
        raise
    except Exception:
        print(f"\n{scenario.name}: {name} failed, stopping its loop:")
        traceback.print_exc()
    finally:
        for s in (cold, warm):
            if s is not None:
                s.close()


def make_scenario(pname, horizon):
    return PROBLEMS[pname]() if horizon is None else PROBLEMS[pname](N=horizon)


def n_steps_of(scenario, steps):
    n_steps = scenario.default_steps if steps is None else steps
    if scenario.max_steps is not None and n_steps > scenario.max_steps:
        n_steps = scenario.max_steps
    return n_steps


# ----------------------------------------------------------------------
# parallel tasks
# ----------------------------------------------------------------------
_stop = False


def _request_stop(signum, frame):
    global _stop
    _stop = True


def task_label(task):
    pname, name, run = task
    return f"{pname} / {name} / " + ('accuracy pass' if run == ACCURACY else f'run {run}')


def run_task(task, cfg, cpu, results):
    """Worker process: one MPC loop of (scenario, solver), the timed run `run`
    or (run == ACCURACY) the accuracy pass with the reference solves and the
    trajectories. Sends ('tick', task) after every step and finally ('done',
    task, records, status, elapsed) on the results queue, also when interrupted.

    SIGINT only sets a flag that the loop checks between steps: CasADi turns
    an interrupt during a solve into an ordinary solver error, which the loop
    would otherwise treat as a failed solve and continue."""
    signal.signal(signal.SIGINT, _request_stop)
    pname, name, run = task
    accuracy = run == ACCURACY
    if cpu is not None:
        os.sched_setaffinity(0, {cpu})
    t0 = time.time()
    logger = MpcLogger(reference_solver=cfg['reference'])
    status, reference, recorder = 'done', None, None
    try:
        scenario = make_scenario(pname, cfg['horizon'])
        problem = ParametricOcpQp(scenario.structure_data(), inf_bound=cfg['inf_bound'], name=pname)
        scenario.reset()
        problem.set_data(scenario.qp_data(0))  # solvers are built on the structure, with data loaded
        if accuracy and name != cfg['reference']:
            with quiet(cfg['silent']):
                reference = Reference(cfg['reference'], cfg['meta'], problem, cfg['silent'],
                                      cache=not scenario.closed_loop)
        if accuracy and cfg['trajectory_dir'] is not None:
            recorder = TrajectoryRecorder(scenario, name, problem)
        if not _stop:
            run_solver_loop(scenario, n_steps_of(scenario, cfg['steps']), name, cfg['meta'], problem,
                            reference, logger, cfg['silent'], tick=lambda: results.put(('tick', task)),
                            stop_requested=lambda: _stop, record=recorder, accuracy=accuracy,
                            run=run)
        if _stop:
            status = 'interrupted'
    except Exception:
        status = 'failed:\n' + traceback.format_exc()
    finally:
        if reference is not None:
            reference.close()
        if recorder is not None:
            try:
                recorder.save(cfg['trajectory_dir'] / f'{pname}__{name}.npz')
            except Exception:
                print(f"\n{pname} / {name}: saving the trajectories failed:\n{traceback.format_exc()}")
    results.put(('done', task, logger.records, status, time.time() - t0))


class Progress:
    """Progress bars over the MPC steps of all tasks: one in total, one per
    scenario and (detail 'full') one per solver; each shows its tasks done /
    running. A task that ends early (loop stopped, crashed) takes its missing
    steps off its bars' totals. Without a terminal (output redirected) only
    the total bar is shown, refreshed every 30 s."""

    def __init__(self, tasks, steps_per_scenario, detail='full'):
        self.expected = {t: steps_per_scenario[t[0]] for t in tasks}
        self.ticked = {t: 0 for t in tasks}
        tty = sys.stderr.isatty()
        groups = [('all', 'all tasks')]
        if tty:
            groups += [('scenario', p) for p in dict.fromkeys(t[0] for t in tasks)]
            if detail == 'full':
                groups += [('solver', s) for s in dict.fromkeys(t[1] for t in tasks)]
        width = max(len(label) for _, label in groups)
        self.bars, self.counts = {}, {}
        for pos, (kind, label) in enumerate(groups):
            members = [t for t in tasks if (kind, label) in self._keys(t)]
            total = sum(self.expected[t] for t in members)
            self.bars[(kind, label)] = tqdm(total=total, desc=label.ljust(width), position=pos, leave=True,
                                            smoothing=0.05, unit='step', dynamic_ncols=True,
                                            mininterval=0.2 if tty else 30)
            self.counts[(kind, label)] = {'tasks': len(members), 'done': 0, 'running': 0}
            self._postfix((kind, label))

    @staticmethod
    def _keys(task):
        return [('all', 'all tasks'), ('scenario', task[0]), ('solver', task[1])]

    def _each(self, task):
        return [(k, self.bars[k]) for k in self._keys(task) if k in self.bars]

    def _postfix(self, key):
        c = self.counts[key]
        self.bars[key].set_postfix_str(f"tasks {c['done']}/{c['tasks']} done, {c['running']} running",
                                       refresh=False)

    def started(self, task):
        for key, _ in self._each(task):
            self.counts[key]['running'] += 1
            self._postfix(key)

    def tick(self, task):
        self.ticked[task] += 1
        for _, bar in self._each(task):
            bar.update(1)

    def finished(self, task):
        missing = max(self.expected[task] - self.ticked[task], 0)
        for key, bar in self._each(task):
            c = self.counts[key]
            c['running'] -= 1
            c['done'] += 1
            if missing:
                bar.total -= missing
            self._postfix(key)
            bar.refresh()

    def close(self):
        for bar in self.bars.values():
            bar.close()


def run_tasks(tasks, cfg, jobs, cpus, steps_per_scenario, progress_detail='full'):
    """Run tasks in worker processes, at most jobs at a time (pinned to cpus
    if given). Returns ({task: records}, interrupted)."""
    ctx = multiprocessing.get_context('fork')
    results = ctx.Queue()
    pending = list(tasks)
    slots = list(cpus[:jobs]) if cpus else [None] * jobs
    running = {}  # task -> (process, slot)
    records = {}
    interrupted = False
    progress = Progress(tasks, steps_per_scenario, progress_detail)

    def start_pending():
        while pending and slots and not interrupted:
            task = pending.pop(0)
            slot = slots.pop(0)
            proc = ctx.Process(target=run_task, args=(task, cfg, slot, results), name=task_label(task))
            proc.start()
            running[task] = (proc, slot)
            progress.started(task)

    def handle(msg):
        if msg[0] == 'tick':
            progress.tick(msg[1])
            return
        _, task, recs, status, elapsed = msg
        records[task] = recs
        proc, slot = running.pop(task)
        proc.join()
        slots.append(slot)
        progress.finished(task)
        cpu = '' if slot is None else f' (cpu {slot})'
        tqdm.write(f"{task_label(task)}: {status}, {len(recs)} steps in {elapsed:.0f} s{cpu}")
        start_pending()

    def drain(timeout):
        try:
            handle(results.get(timeout=timeout))
            while True:
                handle(results.get_nowait())
        except queue_module.Empty:
            pass

    start_pending()
    deadline = None
    while running:
        try:
            drain(1.0)
            # a worker that died without reporting (native crash, killed)
            for task, (proc, slot) in list(running.items()):
                if not proc.is_alive():
                    drain(2.0)  # its last messages may still be on the way
                    if task in running:
                        running.pop(task)
                        slots.append(slot)
                        records[task] = []
                        progress.finished(task)
                        tqdm.write(f"{task_label(task)}: CRASHED (exit code {proc.exitcode}), no results")
                        start_pending()
            if deadline is not None and time.time() > deadline:
                for task, (proc, _) in running.items():
                    tqdm.write(f"{task_label(task)}: did not stop, terminating it (results lost)")
                    proc.terminate()
                    proc.join()
                    records[task] = []
                    progress.finished(task)
                running.clear()
        except KeyboardInterrupt:
            if interrupted:
                continue
            interrupted = True
            pending.clear()
            tqdm.write("\nInterrupted: stopping the running tasks and saving what is solved so far")
            for proc, _ in running.values():
                if proc.is_alive():
                    os.kill(proc.pid, signal.SIGINT)
            deadline = time.time() + 120
    progress.close()
    return records, interrupted


# ----------------------------------------------------------------------
# results
# ----------------------------------------------------------------------
def combine(loggers, reference):
    """One MpcLogger with the records of all loggers; problem indices are made
    unique per scenario (the solvers of one step keep sharing their index)."""
    combined = MpcLogger(reference_solver=reference)
    for logger in loggers:
        local_to_combined = {}
        for record in logger.records:
            if record['problem'] not in local_to_combined:
                combined.problem_idx += 1
                local_to_combined[record['problem']] = combined.problem_idx
            combined.records.append(dict(record, problem=local_to_combined[record['problem']]))
    return combined


ACCURACY_FIELDS = ('rel_err_norm', 'rel_obj_diff', 'ref_success')


def fill_accuracy(timed, accuracy):
    """Copy the accuracy columns of the accuracy pass into the timed-run records
    (in place) where a run's solution of a step is the accuracy pass's one (same
    objective to SAME_SOLUTION_RTOL); set same_as_accuracy_run. Returns
    {solver: number of records that differ}."""
    by_key = {(r['solver'], r['mpc_step']): r for r in accuracy}
    differ = {}
    for r in timed:
        a = by_key.get((r['solver'], r['mpc_step']))
        same = (a is not None and r['obj_val'] is not None and a['obj_val'] is not None
                and bool(np.isclose(r['obj_val'], a['obj_val'], rtol=SAME_SOLUTION_RTOL, atol=0.0)))
        r['same_as_accuracy_run'] = same
        if same:
            for field in ACCURACY_FIELDS:
                r[field] = a[field]
        else:
            differ[r['solver']] = differ.get(r['solver'], 0) + 1
    return differ


def save_logs(raw, averaged, name):
    """CSV of all runs (raw records) and the summary of the run averages."""
    # Logger.save writes the CSV and the summary of the same records: save the
    # averages, then overwrite their CSV with the records of all runs
    csv_path, summary_path = averaged.save(log_dir=LOG_DIR, name=name)
    raw.to_csv(csv_path)
    return csv_path


def mpc_logger(records, reference):
    logger = MpcLogger(reference_solver=reference)
    logger.records = list(records)
    if logger.records:
        logger.problem_idx = max(r['problem'] for r in logger.records)
    return logger


def save_plots(logger, name, timestamp):
    """Figures of the warm records (all steps but the first) in OUTPUT_DIR."""
    df = logger.to_dataframe()
    df = df[df['initial_guess'] == 'warm']
    if df['problem'].nunique() < 2:
        return
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    common = dict(show=False, save=True, output_folder=str(OUTPUT_DIR), file_name_appendix=timestamp)
    plots = [
        # t_algorithm: each solver's own timer (t_total is 0 for osqp, whose CasADi
        # interface does not fill the wall-time stats, see benchmark_suite logs)
        (plot_time_profile, f'{name}_time_profile', dict(time_field='t_algorithm')),
        (plot_iter_profile, f'{name}_iter_profile', {}),
        (plot_rel_error_distribution, f'{name}_rel_err_norm_dist', {}),
        (plot_rel_error_distribution, f'{name}_rel_obj_diff_dist', dict(field='rel_obj_diff')),
    ]
    for plot_fn, plot_name, kwargs in plots:
        try:
            plot_per_mode(plot_fn, df, plot_name, **common, **kwargs)
        except Exception as e:  # a plotting problem must not lose the run
            print(f"WARNING: plot {plot_name} failed: {e}")
        finally:
            plt.close('all')


def archive_run(timestamp, command=None):
    """Pack every file of this run (logs, figures, trajectories: all names
    contain timestamp) into LOG_DIR/run_<timestamp>.tar.gz, paths relative to
    the repository root, plus the command line (default: this process's; pass
    the text when archiving an earlier run). Returns the archive path, or None
    if there is nothing to pack."""
    root = HERE.parent
    path = LOG_DIR / f'run_{timestamp}.tar.gz'
    members = sorted(p for d in (LOG_DIR, OUTPUT_DIR) if d.exists()
                     for p in d.glob(f'*{timestamp}*') if p != path)
    if not members:
        return None
    if command is None:
        command = 'python3 ' + ' '.join(shlex.quote(a) for a in sys.argv)
    command = (command.rstrip('\n') + '\n').encode()
    with tarfile.open(path, 'w:gz') as tar:
        info = tarfile.TarInfo(str((LOG_DIR / f'command_{timestamp}.txt').relative_to(root)))
        info.size, info.mtime = len(command), time.time()
        tar.addfile(info, io.BytesIO(command))
        for p in members:
            tar.add(p, arcname=str(p.relative_to(root)))
    return path


def main():
    args = parse_args()
    # unique per run (pid: runs started in the same second do not overwrite each other)
    timestamp = f"{datetime.now().strftime('%Y_%m_%d_%H%M%S')}_{os.getpid()}"
    problems = list(dict.fromkeys(args.problems))  # drop duplicates (same file names)
    with open(META_PATH) as f:
        meta = yaml.safe_load(f)
    for name, opts in MPC_WARM_START_OPTS.items():
        meta['warm_start_opts'][name] = {**meta['warm_start_opts'].get(name, {}), **opts}
    for name, opts in MPC_SOLVER_OPTS.items():
        meta['solver_opts'][name] = {**meta['solver_opts'].get(name, {}), **opts}
    solvers = list(dict.fromkeys(args.solvers + ([] if args.no_hpipm else HPIPM_SOLVERS)))
    unknown = [s for s in solvers + [args.reference] if s not in meta['solver_opts'] and
               s not in meta['casadi_interface_type']]
    assert not unknown, f"unknown solvers: {unknown}"
    assert args.runs >= 1, "--runs must be at least 1"

    cfg = dict(meta=meta, reference=args.reference, horizon=args.horizon, steps=args.steps,
               inf_bound=args.inf_bound, silent=not args.verbose,
               trajectory_dir=None if args.no_trajectories else LOG_DIR / f'trajectories_{timestamp}')
    # the longest tasks first, so they do not end up last: the accuracy passes (they also
    # solve the reference), then the timed runs, run by run; within those atlas first, then
    # the ipopt solvers
    by_length = [(p, s) for p in problems for s in sorted(solvers, key=lambda s: 'ipopt' not in s)]
    tasks = [(p, s, ACCURACY) for p, s in by_length] + \
        [(p, s, run) for run in range(args.runs) for p, s in by_length]
    steps_per_scenario = {}
    for pname in problems:
        scenario = make_scenario(pname, args.horizon)
        n = n_steps_of(scenario, args.steps)
        if args.steps is not None and n < args.steps:
            print(f"WARNING: {pname} supports at most {n} steps, using {n}")
        print(f"{scenario.describe()}: {n} MPC steps per solver")
        steps_per_scenario[pname] = n
    cpus = None if args.no_pin else physical_cpus()
    jobs = args.jobs or (len(cpus) if cpus else os.cpu_count())
    jobs = max(1, min(jobs, len(tasks)))
    if cpus is not None and jobs > len(cpus):
        print(f"WARNING: {jobs} jobs but {len(cpus)} physical cores: not pinning")
        cpus = None
    print(f"Solvers: {solvers}")
    print(f"Reference: {args.reference}")
    print(f"Timed runs per (scenario, solver): {args.runs}, plus one accuracy pass")
    print(f"{len(tasks)} tasks, {jobs} at a time" + ("" if cpus is None else ", one physical core each"))

    t0 = time.time()
    records, interrupted = run_tasks(tasks, cfg, jobs, cpus, steps_per_scenario, args.progress)
    print(f"All tasks: {time.time() - t0:.0f} s")
    if cfg['trajectory_dir'] is not None:
        print(f"Trajectories: {cfg['trajectory_dir']}")

    raw_loggers, avg_loggers = [], []
    for pname in problems:
        # in --solvers order
        accuracy = [r for s in solvers for r in records.get((pname, s, ACCURACY), [])]
        timed = [r for s in solvers for run in range(args.runs) for r in records.get((pname, s, run), [])]
        if accuracy:
            csv_path, _ = mpc_logger(accuracy, args.reference).save(log_dir=LOG_DIR,
                                                                    name=f'{pname}_{timestamp}_accuracy')
            print(f"\nLogged the {pname} accuracy pass to {csv_path}")
        if not timed:
            print(f"{pname}: no timed runs to save")
            continue
        differ = fill_accuracy(timed, accuracy)
        if differ:
            print(f"WARNING: {pname}: steps whose solution differs from the accuracy pass "
                  f"(no accuracy columns): {differ}")
        raw = mpc_logger(timed, args.reference)
        averaged = mpc_logger(average_records(timed), args.reference)
        raw_loggers.append(raw)
        avg_loggers.append(averaged)
        csv_path = save_logs(raw, averaged, f'{pname}_{timestamp}')
        print(f"Logged {pname} ({args.runs} runs) to {csv_path}")
        print(f"\n=== {pname}: summary (averaged over the runs per MPC step) ===")
        averaged.print_summary()
        raw.print_all_error_messages()
        if not args.no_plots and not interrupted:
            save_plots(averaged, pname, timestamp)

    if len(raw_loggers) > 1:
        combined_avg = combine(avg_loggers, args.reference)
        csv_path = save_logs(combine(raw_loggers, args.reference), combined_avg, f'combined_{timestamp}')
        print(f"\nLogged combined results to {csv_path}")
        print("\n=== Combined summary (averaged over the runs per MPC step) ===")
        combined_avg.print_summary()
        if not args.no_plots and not interrupted:
            save_plots(combined_avg, 'combined', timestamp)

    if not args.no_archive:
        try:
            path = archive_run(timestamp)
            if path is not None:
                print(f"\nArchive of this run: {path} ({path.stat().st_size / 2**20:.0f} MB)")
        except Exception:  # the files themselves are saved already
            print(f"WARNING: archiving the run failed:\n{traceback.format_exc()}")


if __name__ == '__main__':
    main()
