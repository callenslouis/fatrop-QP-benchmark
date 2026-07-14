from benchmark_suite import *
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm
import os

nb_workers = 4
nb_problems_per_worker = 10
SILENT = True if nb_problems_per_worker > 10 else 0

solver_names = ['fatrop', 'fatrop-opti', 'ipopt', 'ipopt-accurate', 'fatrop-qp', 'qpoases', 'proxqp', 'osqp']
add_hpipm_variants = True

# Cap BLAS/OpenMP thread pools per worker process so nb_workers processes
# don't each spawn their own thread pool and oversubscribe the machine.
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')


def run_worker(worker_id, seed, nb_problems, solver_names, add_hpipm_variants, silent):
    """
    Runs entirely inside a worker process: builds its own OptiGenerator and
    SolverSuite (native solver state / RNG / stdout redirection must not be
    shared across processes), solves nb_problems problems, and returns a
    Logger with the results.
    """
    og = OptiGenerator(use_last_seed=False, save_seed=False)
    og.sampler._seed = seed  # deterministic, distinct seed per worker

    suite = SolverSuite(solver_names)
    if add_hpipm_variants:
        suite.add_hpipm_variants()
    suite.silent = silent

    logger = Logger()

    for _ in range(nb_problems):
        og.generate()
        og.generate_acados()
        suite.solve(og)
        logger.log(suite)

    return worker_id, logger


if __name__ == "__main__":
    base_seed = 12345
    futures_meta = {}

    combined_logger = Logger()

    with ProcessPoolExecutor(max_workers=nb_workers) as executor:
        futures = {}
        for worker_id in range(nb_workers):
            seed = base_seed + worker_id
            fut = executor.submit(
                run_worker, worker_id, seed, nb_problems_per_worker,
                solver_names, add_hpipm_variants, SILENT,
            )
            futures[fut] = worker_id

        worker_loggers = [None] * nb_workers
        with tqdm(total=nb_workers * nb_problems_per_worker) as pbar:
            for fut in as_completed(futures):
                worker_id, logger = fut.result()
                worker_loggers[worker_id] = logger
                pbar.update(nb_problems_per_worker)

    # merge per-worker loggers into one combined logger, remapping each
    # worker-local problem index to a unique contiguous index (Logger.log
    # assigns the same 'problem' value to all solver records of one problem,
    # so remap per original problem group, not per record)
    for logger in worker_loggers:
        local_to_combined = {}
        for record in logger.records:
            local_idx = record['problem']
            if local_idx not in local_to_combined:
                combined_logger.problem_idx += 1
                local_to_combined[local_idx] = combined_logger.problem_idx
            record = dict(record)
            record['problem'] = local_to_combined[local_idx]
            combined_logger.records.append(record)

    for i, logger in enumerate(worker_loggers):
        print(f"\n=== Worker {i} summary ===")
        logger.print_summary()
        # logger.print_all_error_messages()

    print("\n=== Combined summary ===")
    combined_logger.print_summary()
    combined_logger.print_all_error_messages()

    total_problems = nb_workers * nb_problems_per_worker
    if total_problems > 1:
        plot_time_profile(combined_logger, time_field='t_total', show=True)
        plot_rel_error_distribution(combined_logger, show=True)
        plot_rel_error_distribution(combined_logger, field='rel_obj_diff', show=True)
