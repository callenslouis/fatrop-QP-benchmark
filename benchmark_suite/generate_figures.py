"""Regenerate benchmark output figures from a saved log CSV.

Usage:
    python -m benchmark_suite.generate_figures [path/to/run.csv]

With no argument, the most recently modified CSV in benchmark_suite/logs/
is used. Figures are written to benchmark_suite/output/ (same behavior as
when plotting live from a test_workflow.py run), one per initial-guess mode
('zero' / 'warm') present in the log, and are not shown interactively by
default; pass --show to also display them.
"""
import argparse
from pathlib import Path

from benchmark_suite.logging.logger import read_log_csv
from benchmark_suite.post_processing import (
    plot_per_mode,
    plot_time_profile,
    plot_iter_profile,
    plot_rel_error_distribution,
    plot_fatrop_sub_timing,
)

LOG_DIR = Path(__file__).resolve().parent / "logs"


class CsvLogger:
    """Minimal stand-in for Logger that serves a DataFrame loaded from CSV,
    so the existing plot_* functions (which only call `.to_dataframe()`)
    can be reused unchanged."""

    def __init__(self, csv_path):
        self.df = read_log_csv(csv_path)

    def to_dataframe(self):
        return self.df


def find_latest_log(log_dir=LOG_DIR):
    csv_files = sorted(Path(log_dir).glob("*.csv"), key=lambda p: p.stat().st_mtime)
    if not csv_files:
        raise FileNotFoundError(f"No log CSV files found in {log_dir}")
    return csv_files[-1]


def generate_figures(csv_path=None, show=False):
    csv_path = Path(csv_path) if csv_path else find_latest_log()
    print(f"Generating figures from {csv_path}")

    logger = CsvLogger(csv_path)

    plot_per_mode(plot_time_profile, logger, 'time_profile', time_field='t_solver_func_call', show=show, save=True)
    plot_per_mode(plot_iter_profile, logger, 'iter_profile', show=show, save=True)
    plot_per_mode(plot_rel_error_distribution, logger, 'rel_err_norm_dist', show=show, save=True)
    plot_per_mode(plot_rel_error_distribution, logger, 'rel_obj_diff_dist', field='rel_obj_diff', show=show, save=True)
    plot_per_mode(plot_fatrop_sub_timing, logger, 'fatrop_sub_timing', show=show, save=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", default=None,
                         help="Path to a log CSV (default: most recent file in benchmark_suite/logs/)")
    parser.add_argument("--show", action="store_true", help="Display figures interactively")
    args = parser.parse_args()

    generate_figures(csv_path=args.csv, show=args.show)
