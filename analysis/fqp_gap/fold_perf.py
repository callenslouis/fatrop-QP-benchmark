"""Attribute perf samples that lie below a root function (e.g. Fatrop's optimize()).

  python3 fold_perf.py DATA --root 'MehrotraQpAlgorithm<.*>::optimize' [--depth 3] [--top 30]
          [--focus 'compute_predictor_corrector_step']

Runs `perf script` (bundled perf at /tmp/perf_host/p), keeps samples whose call chain
contains --root, and prints
  1. call-path shares below the root (callee chains up to --depth),
  2. leaf-function (self) shares, with a coarse group per leaf,
  3. optionally the same two tables restricted to samples below --focus.
Shares are % of the samples below the root (= of the solver's own time).
"""
import argparse, collections, re, subprocess

PERF = '/tmp/perf_host/p'

p = argparse.ArgumentParser()
p.add_argument('data')
p.add_argument('--root', required=True)
p.add_argument('--depth', type=int, default=3)
p.add_argument('--top', type=int, default=30)
p.add_argument('--focus', default=None)
p.add_argument('--width', type=int, default=110)
a = p.parse_args()

out = subprocess.run([PERF, 'script', '-i', a.data, '-F', 'ip,sym,dso'],
                     capture_output=True, text=True).stdout
frame_re = re.compile(r'^\s*[0-9a-f]+\s+(.*?)\s+\((.*)\)\s*$')


def short(sym):
    # LBR call stacks label many samples of X as X@plt (the relink with
    # -Bsymbolic-functions showed the PLT stubs cost ~1.6%), so merge them into X
    sym = sym.replace('@plt', '')
    s = re.sub(r'\(.*\)( const)?$', '', sym)           # drop argument list
    for _ in range(4):
        s = re.sub(r'<[^<>]*>', '', s)                   # drop template args
    return s.replace('fatrop::', '').replace('casadi::', '')


def group(sym, dso):
    if dso.startswith('[kernel'):
        return 'kernel'
    if re.match(r'(inner_kernel_|inner_edge_|inner_scale_|inner_store_|inner_blend_|inner_tran_|kernel_|blasfeo_|d?(gemm|syrk|trsm|potrf|getrf|trmm)_)', sym):
        return 'blasfeo'
    if 'libc.so' in dso or 'libm.so' in dso or 'libstdc++' in dso:
        return 'libc/libstdc++'
    if 'libhpipm' in dso:
        return 'hpipm'
    if 'libblasfeo' in dso:
        return 'blasfeo'
    if 'libacados' in dso:
        return 'acados'
    if 'conic_fatrop' in dso:
        return 'casadi-callback'
    if 'libfatrop' in dso:
        return 'fatrop'
    return dso.split('/')[-1]


root_re = re.compile(a.root)
focus_re = re.compile(a.focus) if a.focus else None
n_total = 0
tabs = {k: (collections.Counter(), collections.Counter(), [0]) for k in ('root', 'focus')}
for block in out.split('\n\n'):
    frames = [m.groups() for m in map(frame_re.match, block.splitlines()) if m]
    if not frames:
        continue
    n_total += 1
    idx = next((i for i, (s, _) in enumerate(frames) if root_re.search(s)), None)
    if idx is None:
        continue
    leaf_sym, leaf_dso = frames[0]
    for key, r_idx in (('root', idx),
                       ('focus', next((i for i, (s, _) in enumerate(frames[:idx]) if focus_re and focus_re.search(s)), None))):
        if r_idx is None:
            continue
        paths, leaves, n = tabs[key]
        n[0] += 1
        below = [short(s) for s, _ in reversed(frames[:r_idx])]  # callee chain, outermost first
        for d in range(1, a.depth + 1):
            paths[(d, ' > '.join(below[:d]) or '(self)')] += 1
        leaves[(short(leaf_sym), group(leaf_sym, leaf_dso))] += 1

print(f'samples: {n_total} total, {tabs["root"][2][0]} below root ({100*tabs["root"][2][0]/max(n_total,1):.1f}%)')
for key in ('root', 'focus'):
    paths, leaves, n = tabs[key]
    if n[0] == 0:
        continue
    N = n[0]
    print(f'\n===== below {a.root if key == "root" else a.focus} ({N} samples) =====')
    print('-- call paths (inclusive %) --')
    for d in range(1, a.depth + 1):
        for (dd, path), c in sorted(paths.items(), key=lambda kv: -kv[1]):
            if dd == d and 100 * c / N >= 1.0:
                print(f'{100*c/N:6.1f}  {"  " * (d-1)}{path.split(" > ")[-1][:a.width]}   [{path[:60]}...]' if d > 1 else f'{100*c/N:6.1f}  {path[:a.width]}')
    print('-- leaf (self %) --')
    g = collections.Counter()
    for (s, gr), c in leaves.items():
        g[gr] += c
    print('   groups: ' + ', '.join(f'{gr} {100*c/N:.1f}%' for gr, c in g.most_common()))
    for (s, gr), c in leaves.most_common(a.top):
        print(f'{100*c/N:6.1f}  [{gr}] {s[:a.width]}')
