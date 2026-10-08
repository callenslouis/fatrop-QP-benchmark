"""Single worker process for parallel dataset generation.

Run several of these concurrently (see run_parallel.sh) to build one large
dataset faster. Each worker solves its own share of problems and saves its
own CSV/summary to benchmark_suite/logs/ with a unique name (--tag), so
workers never touch the same file. No CasADi-level flags are needed since
each process has its own independent CasADi/solver state; the only shared
resource is the on-disk RNG seed file, which is avoided here by never
saving the seed (SAVE_SEED=0).

Usage: python run_worker.py <nb_problems> <tag> [position]

[position] is an optional 0-indexed terminal row (see tqdm's `position` arg)
so that multiple workers' progress bars stack on separate lines instead of
overwriting each other. run_parallel.sh passes each worker's index.
"""
import sys
from benchmark_suite import *
from tqdm import tqdm

nb_problems = int(sys.argv[1])
tag = sys.argv[2]
position = int(sys.argv[3]) if len(sys.argv) > 3 else None

USE_LAST_SEED = 0
SAVE_SEED = 0  # must stay 0 for parallel workers: avoids racing on the shared .last_seed file
og = OptiGenerator(USE_LAST_SEED, SAVE_SEED)
og.generate()
og.generate_acados()

suite = SolverSuite(['fatrop', 'fatrop-opti', 'ipopt', 'ipopt-accurate', 'fatrop-qp', 'proxqp', 'osqp', 'piqp'],
                    initial_guesses=('zero', 'warm'))
suite.add_hpipm_variants()
suite.silent = True

logger = Logger()

for _ in tqdm(range(nb_problems), desc=f"worker {tag}", position=position, leave=True):
    og.generate()
    og.generate_acados()
    suite.solve(og)
    logger.log(suite, problem=og)

csv_path, summary_path = logger.save(name=f"worker_{tag}")
# print(f"[{tag}] logged {nb_problems} problems to {csv_path}")
