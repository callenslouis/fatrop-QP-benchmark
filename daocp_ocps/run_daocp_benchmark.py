"""
Benchmark the QP solvers of benchmark_suite on the DAOCP example OCPs.

Every MPC step of a scenario is one OCP-QP, solved by all solvers of the
SolverSuite (same solvers, options and initial-guess modes as
run_parallel_benchmark.py) and logged with the Logger. Closed-loop scenarios
(atlas, quadrotor, go2) apply the first control of the reference solver's cold
solution to their plant, like hanging_chain_mpc.py (the reference solver is
added if it is not in --solvers). If the reference solve fails, or a step
raises an exception, that scenario stops early and the next one starts; the
results so far are always saved, also on Ctrl-C.

Logs:    daocp_ocps/logs/<scenario>_<timestamp>_<pid>.csv (+ _summary.txt), and
         combined_<timestamp>_<pid>.csv over all scenarios; the records get the
         extra columns 'scenario' and 'mpc_step'
Figures: daocp_ocps/output/<scenario>_<plot>_<mode>_<timestamp>_<pid>.png

Run from fatrop-QP-benchmark (inside the container), e.g.
    python daocp_ocps/run_daocp_benchmark.py                        # everything
    python daocp_ocps/run_daocp_benchmark.py --problems atlas --steps 2
"""

import argparse
import os
import sys
import traceback
from datetime import datetime
from pathlib import Path

# before numpy / matplotlib are imported (see run_parallel_benchmark.py)
for _var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_var, '1')
os.environ.setdefault('MPLBACKEND', 'Agg')  # figures are saved, not shown

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # fatrop-QP-benchmark: benchmark_suite, daocp_ocps

import matplotlib.pyplot as plt
from tqdm import tqdm

from benchmark_suite import (Logger, SolverSuite, plot_iter_profile, plot_per_mode,
                             plot_rel_error_distribution, plot_time_profile)
from daocp_ocps.ocp_qp_generator import OcpQpGenerator
from daocp_ocps.problems import PROBLEMS

# the solvers of run_parallel_benchmark.py (plus the hpipm-*-none variants)
DEFAULT_SOLVERS = ['fatrop', 'ipopt', 'ipopt-accurate', 'fatrop-qp', 'fatrop-qp-fast',
                   'proxqp', 'osqp', 'piqp', 'daocp']
REFERENCE_SOLVER = 'ipopt-accurate'
LOG_DIR = HERE / 'logs'
OUTPUT_DIR = HERE / 'output'


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--problems', nargs='+', choices=list(PROBLEMS), default=list(PROBLEMS),
                   help='scenarios to run (default: all)')
    p.add_argument('--steps', type=int, default=None,
                   help="MPC steps (QPs) per scenario (default: each scenario's upstream value)")
    p.add_argument('--horizon', type=int, default=None,
                   help="override the horizon N of every scenario (default: the upstream N)")
    p.add_argument('--solvers', nargs='+', default=DEFAULT_SOLVERS, help='solvers (solver_meta.yaml names)')
    p.add_argument('--no-hpipm', action='store_true', help='do not add the hpipm-{speed,robust,balance}-none solvers')
    p.add_argument('--initial-guesses', nargs='+', choices=['zero', 'warm'], default=['zero', 'warm'])
    p.add_argument('--inf-bound', type=float, default=None,
                   help='clamp infinite bounds to +-INF_BOUND (default: keep inf)')
    p.add_argument('--no-plots', action='store_true', help='only save the logs')
    p.add_argument('--verbose', action='store_true', help='do not silence the solvers')
    return p.parse_args()


def run_scenario(scenario, n_steps, suite, inf_bound, logger):
    """Solve n_steps MPC steps of scenario with suite, logging into logger. An
    exception stops this scenario only (the steps solved so far stay in logger);
    KeyboardInterrupt propagates, the caller still saves logger."""
    gen = OcpQpGenerator(inf_bound=inf_bound)
    interface = suite.solver_meta['casadi_interface_type']
    need_acados = any(interface.get(n) == 'acados' for n in suite.solver_names)
    scenario.reset()
    for step in tqdm(range(n_steps), desc=scenario.name):
        try:
            gen.generate(scenario.qp_data(step))
            if need_acados:  # the hpipm-* solvers solve the AcadosOcpQp
                gen.generate_acados()
            suite.solve(gen)
        except Exception:
            print(f"\n{scenario.name}: MPC step {step} failed, stopping this scenario after {step} QPs:")
            traceback.print_exc()
            return
        n_records = len(logger.records)
        logger.log(suite, problem=gen)
        for record in logger.records[n_records:]:
            record['scenario'] = scenario.name
            record['mpc_step'] = step

        if scenario.closed_loop:
            ref = suite.get_cold_result(REFERENCE_SOLVER)
            if ref is None or ref.x_sol is None or ref.return_status != 'SOLVER_RET_SUCCESS':
                status = None if ref is None else ref.return_status
                print(f"\n{scenario.name}: reference solver {REFERENCE_SOLVER} failed at MPC step {step} "
                      f"({status}): stopping this closed-loop scenario after {step + 1} QPs")
                return
            x_traj, u_traj = gen.extract_trajectory(ref.x_sol)
            scenario.advance(step, x_traj, u_traj)


def combine(loggers):
    """One Logger with the records of all loggers; problem indices are made
    unique (the zero and warm records of a problem keep sharing their index)."""
    combined = Logger(reference_solver=REFERENCE_SOLVER)
    for logger in loggers:
        combined.nb_warm_skipped += logger.nb_warm_skipped
        local_to_combined = {}
        for record in logger.records:
            if record['problem'] not in local_to_combined:
                combined.problem_idx += 1
                local_to_combined[record['problem']] = combined.problem_idx
            combined.records.append(dict(record, problem=local_to_combined[record['problem']]))
    return combined


def save_plots(logger, name, timestamp):
    """Per-mode figures in OUTPUT_DIR (never shown, never in benchmark_suite/output)."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    common = dict(show=False, save=True, output_folder=str(OUTPUT_DIR), file_name_appendix=timestamp)
    plots = [
        (plot_time_profile, f'{name}_time_profile', dict(time_field='t_total')),
        (plot_iter_profile, f'{name}_iter_profile', {}),
        (plot_rel_error_distribution, f'{name}_rel_err_norm_dist', {}),
        (plot_rel_error_distribution, f'{name}_rel_obj_diff_dist', dict(field='rel_obj_diff')),
    ]
    for plot_fn, plot_name, kwargs in plots:
        try:
            plot_per_mode(plot_fn, logger, plot_name, **common, **kwargs)
        except Exception as e:  # a plotting problem must not lose the run
            print(f"WARNING: plot {plot_name} failed: {e}")
        finally:
            plt.close('all')


def main():
    args = parse_args()
    # unique per run (pid: runs started in the same second do not overwrite each other)
    timestamp = f"{datetime.now().strftime('%Y_%m_%d_%H%M%S')}_{os.getpid()}"
    problems = list(dict.fromkeys(args.problems))  # drop duplicates (same file names)

    solvers = list(args.solvers)
    if REFERENCE_SOLVER not in solvers and any(PROBLEMS[p].closed_loop for p in problems):
        print(f"Adding reference solver {REFERENCE_SOLVER}: it drives the closed-loop scenarios")
        solvers.append(REFERENCE_SOLVER)
    suite = SolverSuite(solvers, initial_guesses=tuple(args.initial_guesses),
                        reference_solver=REFERENCE_SOLVER)
    if not args.no_hpipm:
        suite.add_hpipm_variants()
    suite.silent = not args.verbose
    print(f"Solvers: {suite.solver_names}")
    print(f"Initial guesses: {suite.initial_guesses}")

    loggers = []
    interrupted = False
    for name in problems:
        scenario = PROBLEMS[name]() if args.horizon is None else PROBLEMS[name](N=args.horizon)
        n_steps = scenario.default_steps if args.steps is None else args.steps
        if scenario.max_steps is not None and n_steps > scenario.max_steps:
            print(f"WARNING: {name} supports at most {scenario.max_steps} steps, using {scenario.max_steps}")
            n_steps = scenario.max_steps
        print(f"\n=== {scenario.describe()}: {n_steps} MPC steps ===")
        logger = Logger(reference_solver=REFERENCE_SOLVER)
        try:
            run_scenario(scenario, n_steps, suite, args.inf_bound, logger)
        except KeyboardInterrupt:
            interrupted = True
            print(f"\nInterrupted: saving the {logger.problem_idx + 1} solved {name} QPs and stopping")
        if not logger.records:
            print(f"{name}: nothing to save")
        else:
            loggers.append(logger)
            # save before anything else can fail
            csv_path, summary_path = logger.save(log_dir=LOG_DIR, name=f'{name}_{timestamp}')
            print(f"Logged {name} to {csv_path}")
            print(f"\n=== {name}: summary ===")
            logger.print_summary()
            logger.print_all_error_messages()
            if not args.no_plots and not interrupted and logger.problem_idx > 0:
                save_plots(logger, name, timestamp)
        if interrupted:
            break

    if len(loggers) > 1:
        combined = combine(loggers)
        csv_path, summary_path = combined.save(log_dir=LOG_DIR, name=f'combined_{timestamp}')
        print(f"\nLogged combined results to {csv_path}")
        print("\n=== Combined summary ===")
        combined.print_summary()
        if not args.no_plots and not interrupted:
            save_plots(combined, 'combined', timestamp)


if __name__ == '__main__':
    main()
