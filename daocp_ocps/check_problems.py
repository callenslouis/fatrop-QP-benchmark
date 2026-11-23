"""
Solver-free validation of the DAOCP example QPs (no QP / NLP solver is called).

For every scenario the first QPs are generated and checked:
  - Opti structure: variable count, lbg/ubg equal to Opti's own bounds
    (asserted in OcpQpGenerator.generate), constraint Jacobian in the
    stage-wise [gap_k, eq_k, ineq_k] order with identity on x_{k+1}, Hessian
    block diagonal per stage [x_k; u_k] and positive semidefinite
  - atlas / quadruped_arm: DAOCP's reference solution (data/reference) is
    feasible in our formulation and our objective matches a direct numpy
    evaluation and the value DAOCP's data gives; atlas: DARE vs the stored P
  - quadrotor: the ported model is consistent (hover is an equilibrium of the
    nonlinear model, its Jacobians are the continuous-time A_c, B_c)
  - go2: standing forces m g / 4 per foot give zero vertical acceleration and
    satisfy the bounds and friction rows
  - if acados_template is importable (container): generate_acados() and the
    HPIPM warm-start conversion (WarmStart.hpipm_stages) on a dummy point

Run from fatrop-QP-benchmark:  python daocp_ocps/check_problems.py
"""

import sys
from pathlib import Path

import numpy as np
import casadi as ca

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from daocp_ocps.ocp_qp_generator import OcpQpGenerator  # noqa: E402
from daocp_ocps.problems import PROBLEMS  # noqa: E402
from daocp_ocps.problems.common import load_npz  # noqa: E402
from daocp_ocps.problems import quadrotor as quad  # noqa: E402
from daocp_ocps.problems import go2  # noqa: E402

# objective (incl. the constant 0.5 x0' Q x0) of DAOCP's reference solutions
EXPECTED_REFERENCE_OBJECTIVE = {'atlas': 8713.22, 'quadruped_arm': 19076.69}
REFERENCE_FILE = {'atlas': 'reference/atlas.npz', 'quadruped_arm': 'reference/quadruped.npz'}

FAILURES = []


def check(cond, msg):
    print(f"  [{'ok' if cond else 'FAIL'}] {msg}")
    if not cond:
        FAILURES.append(msg)


def stage_offsets(gen):
    """Start index of x_k (and u_k) in opti.x, and of the stage-k rows in opti.g."""
    s = gen.sampler
    x_off, g_off = [], []
    i = j = 0
    for k in range(gen.N + 1):
        x_off.append(i)
        g_off.append(j)
        i += int(s.nx[k] + s.nu[k])
        j += (int(s.nx[k + 1]) if k < gen.N else 0) + int(s.ng_eq[k] + s.ng_ineq[k])
    return x_off + [i], g_off + [j]


def check_structure(gen):
    s, N = gen.sampler, gen.N
    opti = gen.opti
    x_off, g_off = stage_offsets(gen)
    check(opti.x.numel() == x_off[-1] and opti.g.numel() == g_off[-1] == gen.lbg.size,
          f"sizes: {opti.x.numel()} variables, {opti.g.numel()} constraints "
          f"(eq per stage {s.ng_eq.tolist()}, ineq per stage {s.ng_ineq.tolist()})")

    J = ca.evalf(ca.jacobian(opti.g, opti.x)).full()
    ok_rows = True
    for k in range(N + 1):
        r0 = g_off[k]
        if k < N:
            nx1 = int(s.nx[k + 1])
            gap = J[r0:r0 + nx1]
            # g = x_{k+1} - [A B] w_k - b: identity on x_{k+1}, -[A B] on w_k, nothing else
            ok_rows &= np.array_equal(gap[:, x_off[k + 1]:x_off[k + 1] + nx1], np.eye(nx1))
            ok_rows &= np.allclose(gap[:, x_off[k]:x_off[k + 1]], -s.dynamics_matrix[k])
            outside = np.delete(gap, np.r_[x_off[k]:x_off[k + 1], x_off[k + 1]:x_off[k + 1] + nx1], axis=1)
            ok_rows &= not np.any(outside)
            r0 += nx1
        rows = J[r0:g_off[k + 1]]
        expected = np.vstack([s.eq_constr_matrix[k], s.ineq_constr_matrix[k]])
        ok_rows &= np.allclose(rows[:, x_off[k]:x_off[k + 1]], expected)
        ok_rows &= not np.any(np.delete(rows, np.r_[x_off[k]:x_off[k + 1]], axis=1))
    check(ok_rows, "constraint Jacobian has the stage-wise [gap, eq, ineq] OCP structure")

    H = ca.evalf(ca.hessian(opti.f, opti.x)[0]).full()
    block = np.zeros_like(H, dtype=bool)
    for k in range(N + 1):
        block[x_off[k]:x_off[k + 1], x_off[k]:x_off[k + 1]] = True
    check(not np.any(H[~block]), "Hessian is block diagonal per stage [x_k; u_k]")
    min_eig = min(np.linalg.eigvalsh(H[x_off[k]:x_off[k + 1], x_off[k]:x_off[k + 1]]).min() for k in range(N + 1))
    scale = max(1.0, np.abs(H).max())
    check(min_eig >= -1e-10 * scale, f"Hessian blocks are PSD (min eigenvalue {min_eig:.3e})")
    n_inf = int(np.sum(~np.isfinite(gen.lbg)) + np.sum(~np.isfinite(gen.ubg)))
    print(f"  info: {n_inf} infinite entries in lbg/ubg, "
          f"nnz(H) = {np.count_nonzero(H)}, nnz(J) = {np.count_nonzero(J)}")


def numpy_objective(d, x, u):
    obj = 0.0
    for k in range(d.N):
        obj += 0.5 * x[k] @ d.Q[k] @ x[k] + 0.5 * u[k] @ d.R[k] @ u[k] + u[k] @ d.S[k] @ x[k] \
            + d.q[k] @ x[k] + d.r[k] @ u[k]
    return obj + 0.5 * x[d.N] @ d.Q[d.N] @ x[d.N] + d.q[d.N] @ x[d.N]


def check_reference_solution(name, scenario, gen):
    ref = load_npz(REFERENCE_FILE[name])
    d = gen.data
    check(str(ref['status']) == 'SOLVED' and ref['x'].shape == (d.N, scenario.nx),
          f"reference solution loaded (status {ref['status']}, x {ref['x'].shape}, u {ref['u'].shape})")
    x = [d.x0] + list(ref['x'])
    u = list(ref['u'])
    x_sol = gen.assemble_solution(x, u)
    viol = gen.get_constraint_violation(x_sol)
    check(viol.max() <= 1e-6, f"reference solution feasible (max violation {viol.max():.2e})")
    obj = gen.get_obj_val(x_sol)
    obj_np = numpy_objective(d, x, u)
    check(abs(obj - obj_np) <= 1e-9 * abs(obj_np), f"objective {obj:.6f} equals the numpy evaluation {obj_np:.6f}")
    exp = EXPECTED_REFERENCE_OBJECTIVE[name]
    check(abs(obj - exp) <= 1e-5 * abs(exp), f"objective matches DAOCP's data ({exp})")
    check_round_trip(gen, x_sol)


def check_round_trip(gen, x_sol):
    """extract_trajectory / assemble_solution round trip."""
    xt, ut = gen.extract_trajectory(x_sol)
    check(np.array_equal(gen.assemble_solution(xt, ut), x_sol), "extract_trajectory / assemble_solution round trip")


def check_acados(gen):
    try:
        import acados_template  # noqa: F401
    except ImportError:
        print("  skip: acados_template not available (run inside the container for the HPIPM part)")
        return
    from benchmark_suite.problem_solving.warm_start import WarmStart
    gen.generate_acados()
    qp = gen.ocp_acados
    ws = WarmStart(np.zeros(gen.opti.x.numel()), np.zeros(gen.opti.g.numel()))
    st = ws.hpipm_stages(gen.sampler, qp.lg, qp.ug, qp.C, qp.D)
    s = gen.sampler
    ok = all(st['lam'][k].size == 2 * int(s.ng_eq[k] + s.ng_ineq[k]) for k in range(gen.N + 1))
    ok &= all(np.all(np.isfinite(st['t'][k])) for k in range(gen.N + 1))
    check(ok, "generate_acados() + WarmStart.hpipm_stages consistent (finite t)")


def check_atlas(scn):
    rel = np.linalg.norm(scn.P - scn.P_stored) / np.linalg.norm(scn.P_stored)
    check(rel < 1e-8, f"DARE terminal cost matches atlas.npz's P (rel. diff {rel:.1e})")


def check_quadrotor(scn):
    check(np.allclose(quad.f(np.zeros(quad.nx), quad.u_hover), 0.0, atol=1e-12), "hover is an equilibrium of f")
    eps = 1e-6
    Jx = np.column_stack([(quad.f(eps * e, quad.u_hover) - quad.f(-eps * e, quad.u_hover)) / (2 * eps)
                          for e in np.eye(quad.nx)])
    Ju = np.column_stack([(quad.f(np.zeros(quad.nx), quad.u_hover + eps * e)
                           - quad.f(np.zeros(quad.nx), quad.u_hover - eps * e)) / (2 * eps)
                          for e in np.eye(quad.nu)])
    check(np.allclose(Jx, quad.A_c, atol=1e-6) and np.allclose(Ju, quad.B_c, atol=1e-6),
          "linearization of f at hover equals (A_c, B_c)")


def check_go2(scn, d):
    contact = scn.contact(0)
    u_eq = np.zeros(go2.NU)
    for f in range(4):
        u_eq[3 * f + 2] = go2.MASS * go2.GRAVITY / sum(contact)
    x1 = d.A[0] @ d.x0 + d.B[0] @ u_eq
    check(abs(x1[11] - d.x0[11]) < 1e-12, "standing forces give zero vertical acceleration")
    fric = d.D[0] @ u_eq
    check(np.all(d.lbu[0] <= u_eq) and np.all(u_eq <= d.ubu[0]) and np.all(d.lg[0] <= fric)
          and np.all(fric <= d.ug[0]), "standing forces satisfy the bounds and friction rows")
    # a foot that stays in contact (no swing) must keep its foothold
    j_max = scn.j_stand + 3 * scn.P
    same = all(np.array_equal(scn.foothold(f, j), scn.foothold(f, j + 1))
               for j in range(j_max) for f in range(4) if scn.contact(j)[f] and scn.contact(j + 1)[f])
    check(same, "footholds do not move during a stance (incl. the stand -> trot transition)")
    pattern = [''.join('x' if c else '.' for c in scn.contact(j)) for j in range(scn.j_stand, scn.j_stand + scn.P)]
    print(f"  info: trot contact pattern over one period (fl fr bl br): {' '.join(pattern)}")


def main():
    for name, cls in PROBLEMS.items():
        print(f"\n=== {name} ===")
        scn = cls()
        print(f"  {scn.describe()}")
        gen = OcpQpGenerator()
        scn.reset()
        for step in range(2):
            data = scn.qp_data(step)
            gen.generate(data)
            print(f" step {step}:")
            check_structure(gen)
            if step == 0:
                if name in EXPECTED_REFERENCE_OBJECTIVE:
                    check_reference_solution(name, scn, gen)
                if name == 'atlas':
                    check_atlas(scn)
                if name == 'quadrotor':
                    check_quadrotor(scn)
                if name == 'go2':
                    check_go2(scn, gen.data)
                check_acados(gen)
            if scn.closed_loop:
                # any input works to test advance(); use the clipped zero input
                x_traj, u_traj = gen.extract_trajectory(np.zeros(gen.opti.x.numel()))
                scn.advance(step, x_traj, u_traj)
                check(np.all(np.isfinite(scn.x)), "advance() gives a finite next state")

    print()
    if FAILURES:
        print(f"{len(FAILURES)} check(s) FAILED:")
        for f in FAILURES:
            print(f"  - {f}")
        sys.exit(1)
    print("All checks passed.")


if __name__ == '__main__':
    main()
