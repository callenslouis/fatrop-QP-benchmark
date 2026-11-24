"""Table of the per-iteration gap from out/pcat_* (run_profiles_patched.sh): us/it per category."""
import re, sys
seeds = sys.argv[1:] or ['1', '7', '5']
def load(f):
    d = {}
    for l in open(f):
        m = re.match(r'\s+(.+?)\s+[0-9.]+%\s+([0-9.]+) us/it', l)
        if m: d[m.group(1)] = float(m.group(2))
    return d
cats = None
rows = {}
for s in seeds:
    F, H = load(f'out/pcat_fatrop-qp-fast_s{s}.txt'), load(f'out/pcat_hpipm-speed-none_s{s}.txt')
    cats = cats or list(dict.fromkeys(list(F) + list(H)))
    rows[s] = (F, H)
print('%-42s' % 'us/it: Fatrop / HPIPM (diff, share of gap)' + ''.join(f'| seed {s:<28}' for s in seeds))
for c in cats + ['TOTAL']:
    line = '%-42s' % c
    for s in seeds:
        F, H = rows[s]
        f = sum(F.values()) if c == 'TOTAL' else F.get(c, 0.); h = sum(H.values()) if c == 'TOTAL' else H.get(c, 0.)
        gap = sum(F.values()) - sum(H.values())
        line += f'| {f:6.1f} / {h:6.1f} ({f-h:+6.1f}, {100*(f-h)/gap:4.0f}%) '
    print(line)
