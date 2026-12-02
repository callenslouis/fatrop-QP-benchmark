from benchmark_suite import *
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from tqdm import tqdm
import multiprocessing
import os

nb_problems = 5000
nb_workers = 50
nb_problems_per_worker = int(nb_problems / nb_workers)
SILENT = True if nb_problems_per_worker > 10 else 0
SILENT = True

solver_names = ['fatrop', 'ipopt', 'ipopt-accurate', 'fatrop-qp', 'fatrop-qp-fast', 'proxqp', 'osqp', 'piqp', 'daocp']
# fatrop variants with the vectorized LU kernel (linsol_lu_fact_fast, patches/fatrop_fast_lu.md)
solver_names += ['fatrop-fastlu', 'fatrop-qp-fastlu', 'fatrop-qp-fast-fastlu']
add_hpipm_variants = True
# 'zero' (cold, no initial guess) and/or 'warm' (perturbed reference solution)
initial_guesses = ('zero', 'warm')
# solver_names = ['fatrop']
# add_hpipm_variants = False

# Cap BLAS/OpenMP thread pools per worker process so nb_workers processes
# don't each spawn their own thread pool and oversubscribe the machine.
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')


def run_worker(worker_id, seed, nb_problems, solver_names, add_hpipm_variants, initial_guesses, silent, progress_queue):
    """
    Runs entirely inside a worker process: builds its own OptiGenerator and
    SolverSuite (native solver state / RNG / stdout redirection must not be
    shared across processes), solves nb_problems problems, and returns a
    Logger with the results. Pushes a (worker_id, 1) tick to progress_queue
    after each problem so the main process can update a per-worker bar.
    """
    og = OptiGenerator(use_last_seed=False, save_seed=False)
    # og.sampler._seed = seed  # deterministic, distinct seed per worker

    # distinct warm-start perturbation seed per worker
    suite = SolverSuite(solver_names, initial_guesses=initial_guesses, warm_start_seed=seed)
    if add_hpipm_variants:
        suite.add_hpipm_variants()
    suite.silent = silent

    logger = Logger()

    for _ in range(nb_problems):
        og.generate()
        og.generate_acados()
        suite.solve(og)
        logger.log(suite, problem=og)
        progress_queue.put((worker_id, 1))

    return worker_id, logger


if __name__ == "__main__":
    base_seed = 12345

    combined_logger = Logger()

    manager = multiprocessing.Manager()
    progress_queue = manager.Queue()

    with ProcessPoolExecutor(max_workers=nb_workers) as executor:
        futures = {}
        for worker_id in range(nb_workers):
            seed = base_seed + worker_id
            fut = executor.submit(
                run_worker, worker_id, seed, nb_problems_per_worker,
                solver_names, add_hpipm_variants, initial_guesses, SILENT, progress_queue,
            )
            futures[fut] = worker_id

        # one stacked bar per worker, pinned to its own terminal row
        bars = [
            tqdm(total=nb_problems_per_worker, position=i, desc=f"worker {i}")
            for i in range(nb_workers)
        ]

        worker_loggers = [None] * nb_workers
        pending = set(futures)
        while pending:
            # short poll interval so bars stay live between completions
            done, pending = wait(pending, timeout=0.1, return_when=FIRST_COMPLETED)

            while not progress_queue.empty():
                worker_id, n = progress_queue.get()
                bars[worker_id].update(n)

            for fut in done:
                worker_id, logger = fut.result()
                worker_loggers[worker_id] = logger
                bars[worker_id].n = nb_problems_per_worker
                bars[worker_id].refresh()

        for bar in bars:
            bar.close()

    # merge per-worker loggers into one combined logger, remapping each
    # worker-local problem index to a unique contiguous index (Logger.log
    # assigns the same 'problem' value to all solver records of one problem,
    # in both initial-guess modes, so remap per original problem group, not
    # per record: the zero and warm records of a problem keep sharing an index)
    for logger in worker_loggers:
        combined_logger.nb_warm_skipped += logger.nb_warm_skipped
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
    
    # save combined results to CSV
    csv_path, summary_path = combined_logger.save()
    print(f"\nLogged combined results to {csv_path}")

    total_problems = nb_workers * nb_problems_per_worker
    if total_problems > 1:
        # one figure per initial-guess mode
        plot_per_mode(plot_time_profile, combined_logger, 'time_profile', time_field='t_total', show=True)
        plot_per_mode(plot_rel_error_distribution, combined_logger, 'rel_err_norm_dist', show=True)
        plot_per_mode(plot_rel_error_distribution, combined_logger, 'rel_obj_diff_dist', field='rel_obj_diff', show=True)
