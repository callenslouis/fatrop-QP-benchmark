"""Per-iteration time split of one solver from a perf recording of profile_loop.py.

  python3 categorize_perf.py DATA --solver fatrop|hpipm --us-per-it 449.6

Every sample below the solver root (Fatrop: MehrotraQpAlgorithm::optimize, i.e. the
fatrop.time_total scope; HPIPM: acados ocp_qp_xcond_solve, i.e. the time_tot scope)
goes to the first category (in the order listed) whose pattern matches a frame
between the root and the leaf, scanning from the root down. Shares x us-per-it give
microseconds per iteration (perf overhead ~2-3% included).
"""
import argparse, collections, re, subprocess

CATS = {
    'fatrop': ('MehrotraQpAlgorithm<.*>::optimize\\(', [
        ('init', r'IpInitializer<.*>::initialize\(|compute_constant_terms|build_bound_index'),
        ('copy const H/J into buffers', r'IpIterate<.*>::(hessian|jacobian)\('),
        ('Riccati: factorize + predictor solve', r'AugSystemSolver<.*>::solve\('),
        ('Riccati: corrector solve', r'AugSystemSolver<.*>::solve_rhs\('),
        ('KKT reduce/expand (slacks, bound duals)', r'(PdSolverOrig|LinearSolver)<'),
        ('residuals (g, grad, J^T lam)', r'compute_residuals|IpIterate<.*>::(constr_viol|dual_infeasibility_[xs]|obj_gradient)'),
        ('step length', r'max_step_sizes|maximum_step_size'),
        ('mu, mu_aff, dual-bound safeguard', r'recompute_mu|modify_dual_bounds|compute_mu_aff|sum_and_max_compl|complementarity_[lu]'),
        ('iterate update', r'apply_step|accept_trial'),
        ('rest (rhs assembly, Dx/De, conv. test)', r'.'),
    ]),
    'hpipm': ('^ocp_qp_xcond_solve$', [
        ('init', r'^d_ocp_qp_init_var$'),
        ('condensing / expansion (acados)', r'^ocp_qp_(partial_condensing|xcond|.*expansion|.*memory)|^d_part_cond|^d_ocp_qp_reduce|^d_ocp_qp_restore|^d_ocp_qp_copy'),
        ('KKT reduce/expand (slacks, bound duals)', r'^d_compute_(Gamma_gamma|gamma_gamma|lam_t)_qp$'),
        ('Riccati: factorize + predictor solve', r'^d_ocp_qp_fact_solve_kkt_step$'),
        ('Riccati: corrector solve', r'^d_ocp_qp_solve_kkt_step$'),
        ('residuals (g, grad, J^T lam)', r'^d_ocp_qp_res_compute'),
        ('step length', r'^d_compute_alpha_qp$'),
        ('mu, mu_aff, dual-bound safeguard', r'^d_compute_(mu_aff|centering|centering_correction)_qp$'),
        ('iterate update', r'^d_update_var_qp$'),
        ('rest (rhs assembly, Dx/De, conv. test)', r'.'),
    ]),
}

p = argparse.ArgumentParser()
p.add_argument('data')
p.add_argument('--solver', choices=CATS, required=True)
p.add_argument('--us-per-it', type=float, required=True)
a = p.parse_args()
root, cats = CATS[a.solver]
root_re = re.compile(root)
cats = [(n, re.compile(r)) for n, r in cats]

out = subprocess.run(['/tmp/perf_host/p', 'script', '-i', a.data, '-F', 'ip,sym'],
                     capture_output=True, text=True).stdout
frame_re = re.compile(r'^\s*[0-9a-f]+\s+(.*?)\s*$')
cnt, n = collections.Counter(), 0
for block in out.split('\n\n'):
    syms = [m.group(1).replace('@plt', '') for m in map(frame_re.match, block.splitlines()) if m]
    idx = next((i for i, s in enumerate(syms) if root_re.search(s)), None)
    if idx is None:
        continue
    n += 1
    below = list(reversed(syms[:idx])) or ['(self)']  # root's callee first
    cnt[next(name for name, r in cats if any(r.search(s) for s in below))] += 1
print(f'{a.solver}: {n} samples below root, {a.us_per_it:.1f} us/it')
for name, _ in cats:
    print(f'  {name:40s} {100*cnt[name]/n:5.1f}%  {a.us_per_it*cnt[name]/n:8.1f} us/it')
