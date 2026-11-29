"""Cross-check of single boxes: bellman_cert6.py (numba, floating point with safety margins) against
bellman_interval.exe (C++, interval arithmetic).  Boxes are drawn at random in each class / zone; for each category the
first few boxes with a non-zero contribution are compared.  The two programs use slightly different inner grids
(end points rounded differently) and different margins, so agreement is expected only up to about 1e-5 relative."""
import sys, math, subprocess, os, numpy as np
here = os.path.dirname(os.path.abspath(__file__))
Wstr = '0.32205'; NIN, NM = 64, 16
sys.argv = ['x', Wstr, '96', '96', str(NIN), str(NM), '1', '2e-7', '64', '96', '1']
import bellman_cert6 as m
W, T = m.W, m.T
lg = lambda a, b, n: np.exp(np.linspace(math.log(a), math.log(b), n + 1))
E56 = lg(T, 0.25, NIN); EM = lg(T, 0.25, NM)
GAM = np.linspace(T, 0.5, 257); GAM2 = np.linspace(T, 0.5, 97)
SUB = np.array([[(k >> i) & 1 for i in range(4)] for k in range(16)], dtype=np.float64)
blocks = [(1.0, (-1.0, -1.0, -1.0, 0.0)), (0.0, (0, 1.0, 0, 0)), (0.0, (0, 0, 1.0, 0)), (0.0, (0, 0, 0, 1.0))]
gblocks = [(1.0, 0.0, 0.0, -1.0), (0, 1.0, 0, 0), (0, 0, 1.0, 0), (0, 0, 0, 1.0)]
RC = np.zeros((16, 4)); ROFF = np.zeros(16); GC = np.zeros((16, 4))
for k in range(16):
    for i in range(4):
        if (k >> i) & 1:
            ROFF[k] += blocks[i][0]; RC[k] += np.array(blocks[i][1]); GC[k] += np.array(gblocks[i])
CV = np.array([[1, 2, 0, 0], [1, 1, 0, 0], [-1, 1, 0, 0], [1, 0, 0, 0], [1, 1, 1, 0], [1, 1, 2, 0], [1, 1, 1, 2], [0, -1, 1, 0],
               [0, 0, -1, 1], [-1, 0, 0, 2], [0, 1, 0, 0], [1, 1, 1, 1]], dtype=np.float64)
S = [np.zeros(16) for _ in range(4)]; P8 = [np.zeros(8), np.zeros(8)]
def py_box(mode, lo, hi):
    o = np.zeros(3)
    m.box_eval(mode, np.array(lo), np.array(hi), SUB, RC, ROFF, GC, CV, GAM, GAM2, E56, len(E56) - 1, EM, S[0], S[1], S[2], S[3], P8[0], P8[1], o)
    return o
def cpp_box(mode, lo, hi):
    args = [os.path.join(here, 'bellman_interval.exe'), Wstr, 'box', str(mode)]
    for q in range(4):
        args += [repr(float(lo[q])), repr(float(hi[q]))]
    args += [str(NIN), str(NM)]
    out = subprocess.run(args, capture_output=True, text=True).stdout.split()
    return np.array([float(x) for x in out[:3]])

def category(mode, c):
    t1, t2, t3, t4 = c
    s3, s4 = t1 + t2 + t3, t1 + t2 + t3 + t4
    if mode == 0:
        isl = 'A_low' if t1 <= W else 'A_high'
        zone = 'deep' if s4 + t4 <= 1 - W else ('middle' if s4 <= 1 - W else 'stop')
        return f'{isl}/{zone}'
    if s3 <= 1 - W:
        zone = 'deep' if s4 + t4 <= 1 - W else ('middle' if s4 <= 1 - W else 'stop')
        return f'K-forward/{zone}'
    return 'K-reversal/' + ('decomposable' if 2 * t4 - t1 <= -W else 'product')

rng = np.random.default_rng(12345)
want = {'A_low/deep': 2, 'A_low/middle': 2, 'A_low/stop': 2, 'A_high/deep': 2, 'A_high/middle': 2, 'A_high/stop': 2,
        'K-forward/deep': 1, 'K-forward/middle': 2, 'K-forward/stop': 1, 'K-reversal/product': 2, 'K-reversal/decomposable': 2}
rows = []
tries = 0
while any(v > 0 for v in want.values()) and tries < 400000:
    tries += 1
    mode = int(rng.integers(0, 2))
    c = np.exp(rng.uniform(math.log(T), math.log(0.5), 4))
    if mode == 0:
        c[1:] = np.sort(c[1:])[::-1]
        if not (c[1] <= c[0] and c[0] + 2 * c[1] <= 1 - W and (c[0] <= W or c[0] >= 1 - 2 * W) and sum(c) + c[3] <= 1):
            continue
    else:
        c[0] = rng.uniform(1 - 2 * W, 0.5)
        if not (c[1] <= c[0] and c[0] + 2 * c[1] >= 1 - W and c[0] + c[1] <= 1 - W and c[2] <= c[1] and c[0] + c[1] + 2 * c[2] <= 1):
            continue
        if c[0] + c[1] + c[2] <= 1 - W and not (c[3] <= c[2] and sum(c) + c[3] <= 1):
            continue
        if c[0] + c[1] + c[2] > 1 - W and not (c[3] <= c[0] / 2):
            continue
    cat = category(mode, c)
    if want.get(cat, 0) <= 0:
        continue
    w = rng.uniform(0.004, 0.012)
    lo = c * (1 - w); hi = c * (1 + w)
    p = py_box(mode, lo, hi)
    if p.sum() <= 0:
        continue
    q = cpp_box(mode, lo, hi)
    want[cat] -= 1
    rows.append((cat, mode, lo, hi, p, q))

lines = [f"varpi = {Wstr}; inner grids NIN={NIN}, NM={NM}.  Columns: python (cert6) | C++ (interval) | relative difference (C++ - python)/python"]
worst = 0.0
for cat, mode, lo, hi, p, q in rows:
    k = int(np.argmax(p))
    rel = (q[k] - p[k]) / p[k]
    worst = max(worst, abs(rel))
    extra = ''
    if mode == 1:
        extra = f"   [K outputs fwd/rev: py {p[1]:.6e}/{p[2]:.6e}  c++ {q[1]:.6e}/{q[2]:.6e}]"
    lines.append(f"{cat:24s} box centre ({', '.join(f'{(a*b)**0.5:.4f}' for a, b in zip(lo, hi))})  {p[k]:.9e} | {q[k]:.9e} | {rel:+.2e}{extra}")
lines.append(f"{len(rows)} boxes compared; largest |relative difference| = {worst:.2e}; categories not found: {[k for k, v in want.items() if v > 0]}")
open(os.path.join(here, 'crosscheck.txt'), 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
print('\n'.join(lines))
