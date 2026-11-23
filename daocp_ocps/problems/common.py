"""
Shared helpers of the DAOCP example scenarios.

Data files (daocp_ocps/data) come from the DAOCP repository
https://github.com/AlbertoZaupa/daocp (MIT license, Copyright (c) 2026 Alberto
Zaupa), examples/data/*.npz and tests/reference/*.npz. The robot data
originally stems from ReLUQP.jl. If a file is missing it is downloaded from
the repository's master branch.
"""

import urllib.request
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parents[1] / 'data'
_RAW_URL = 'https://raw.githubusercontent.com/AlbertoZaupa/daocp/master/'
DATA_URLS = {
    'atlas.npz': _RAW_URL + 'examples/data/atlas.npz',
    'quadruped.npz': _RAW_URL + 'examples/data/quadruped.npz',
    'reference/atlas.npz': _RAW_URL + 'tests/reference/atlas.npz',
    'reference/quadruped.npz': _RAW_URL + 'tests/reference/quadruped.npz',
}


def load_npz(name):
    """Load daocp_ocps/data/<name> as a dict of arrays (no pickles), downloading
    it from the DAOCP repository first if it is missing."""
    path = DATA_DIR / name
    if not path.exists():
        url = DATA_URLS[name]
        print(f"Downloading {url} -> {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix('.part')
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(path)
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def dare(A, B, Q, R, max_iter=1000, tol=1e-9):
    """Discrete algebraic Riccati equation, square-root iteration. Port of
    DAOCP's examples/python/utils.py:dare (same algorithm and tolerance, so the
    terminal costs match the upstream examples). Needs Q positive definite."""
    nu = B.shape[1]
    Lp = np.linalg.cholesky(Q)
    for _ in range(max_iter):
        ALp = A.T @ Lp
        BLp = B.T @ Lp
        t22 = Q + ALp @ ALp.T
        t12 = BLp @ ALp.T
        t11 = R + BLp @ BLp.T
        L = np.linalg.cholesky(np.block([[t11, t12], [t12.T, t22]]))
        Lp_new = L[nu:, nu:]
        res = np.linalg.norm(Lp_new - Lp)
        Lp = Lp_new
        if res < tol:
            break
    else:
        print("WARNING: DARE reached the maximum number of iterations")
    return Lp @ Lp.T


def rk4(f, x, u, dt):
    """One explicit RK4 step of x' = f(x, u) (as DAOCP's utils.rk4)."""
    k1 = dt * f(x, u)
    k2 = dt * f(x + k1 / 2, u)
    k3 = dt * f(x + k2 / 2, u)
    k4 = dt * f(x + k3, u)
    return x + (k1 + 2 * k2 + 2 * k3 + k4) / 6


class Scenario:
    """A sequence of OCP-QPs (one per MPC step).

    name          short name, used for logs and figures
    default_steps number of MPC steps (QPs) of the upstream example
    max_steps     largest number of steps the scenario supports (None: no limit)
    closed_loop   True if qp_data(step + 1) depends on the solution of step
                  (advance() then applies its first control to the plant)
    """
    name = 'scenario'
    default_steps = 1
    max_steps = None
    closed_loop = False

    def reset(self):
        """Back to the initial state (call before step 0)."""

    def qp_data(self, step):
        """OcpQpData of MPC step `step`."""
        raise NotImplementedError

    def structure_data(self):
        """Pattern QP(s) (OcpQpData or a list of them) that fix the structure of
        a ParametricOcpQp: their union sparsity must cover the matrices of every
        step, and a bound must be finite in a pattern if it is ever finite.
        Default: the QP of step 0 (enough if only vectors / x0 change). Leaves
        the scenario reset."""
        self.reset()
        data = self.qp_data(0)
        self.reset()
        return data

    def advance(self, step, x_traj, u_traj):
        """Apply the solution (x[0..N], u[0..N-1]) of step `step` to the plant.
        No-op for open-loop scenarios."""

    def describe(self):
        return self.name
