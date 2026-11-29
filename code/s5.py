"""Recompute the 39 integrals of Maynard, Appendix A (Forum Math. Pi 8 (2020) e3), at varpi = 0.3182, eps = 0.
Quasi-Monte Carlo (scrambled Sobol, log-uniform sampling so that d alpha/alpha is the measure)."""
import sys, math, numpy as np
from scipy.stats import qmc

W = float(sys.argv[1]) if len(sys.argv) > 1 else 0.3182
M = int(sys.argv[2]) if len(sys.argv) > 2 else 21          # 2^M points per replicate
REPS = int(sys.argv[3]) if len(sys.argv) > 3 else 4
t = 1 - 3 * W

# ---- Buchstab function: (u w(u))' = w(u-1), w = 1/u on [1,2]
H = 1e-4
UMAX = 40.0
N1 = int(round(1 / H))
us = 1 + H * np.arange(int(round((UMAX - 1) / H)) + 1)
w = np.zeros_like(us)
w[: N1 + 1] = 1 / us[: N1 + 1]
for i in range(N1 + 1, len(us)):          # trapezoid rule on (u w)' = w(u-1)
    w[i] = (us[i - 1] * w[i - 1] + 0.5 * H * (w[i - 1 - N1] + w[i - N1])) / us[i]
def omega(u):
    u = np.asarray(u, float)
    out = np.interp(np.clip(u, 1, UMAX), us, w)
    return np.where(u < 1, 0.0, out)

LO, HI = math.log(t), math.log(0.5)
def sample4(seed):
    s = qmc.Sobol(4, scramble=True, seed=seed).random_base2(M)
    return s

def typeAB(region, kind, const, seed):
    """alpha_1..alpha_4 log-uniform on [t,1/2]; kind 'A': c/(a1 a2 a3 a4^2); kind 'B': c*g(a4)/(a1..a4)."""
    s = sample4(seed)
    a = np.exp(LO + (HI - LO) * s)
    a1, a2, a3, a4 = a.T
    m = region(a1, a2, a3, a4)
    if kind == 'A':
        f = const / a4
    else:
        f = const * ((np.log(a4 / t) - 1) / t + 1 / a4)
    return (HI - LO) ** 4 * np.mean(np.where(m, f, 0.0))

def typeC(region, seed):
    """(A.9): w((b-a3)/a3) w((1-b-a2-a4)/a4) db da2 da3 da4/(a2 a3^2 a4^2); b uniform, a_i log-uniform."""
    s = sample4(seed)
    b = (1 - 2 * W) + (0.5 - (1 - 2 * W)) * s[:, 0]
    a = np.exp(LO + (HI - LO) * s[:, 1:])
    a2, a3, a4 = a.T
    m = region(b, a2, a3, a4)
    f = omega((b - a3) / a3) * omega((1 - b - a2 - a4) / a4) / (a3 * a4)
    return (0.5 - (1 - 2 * W)) * (HI - LO) ** 3 * np.mean(np.where(m, f, 0.0))

AND = np.logical_and.reduce
ordr = lambda a1, a2, a3, a4: AND([t <= a4, a4 <= a3, a3 <= a2, a2 <= a1])

# ---------------- S_1 family (alpha_1 in [1-2W, 1/2]) ----------------
def b1(a1, a2, a3, a4): return AND([1 - 2 * W <= a1, a1 <= 0.5, ordr(a1, a2, a3, a4)])
R = {}
R['1,1,1'] = ('B', 1.0, lambda a1, a2, a3, a4: AND([b1(a1, a2, a3, a4), a1+a2+a3+2*a4 <= 1-W, a1+2*a2 <= 1-W, a1+a2+2*a3 <= 1]))
R['1,1,2'] = ('A', 4/7, lambda a1, a2, a3, a4: AND([b1(a1, a2, a3, a4), a1+a2+a3+2*a4 >= 1-W, a1+2*a2 <= 1-W, a1+a2+a3+a4 <= 2*W, a1+a2+a3+2*a4 <= 1, a1+a2+2*a3 <= 1]))
R['1,2,1'] = ('A', 4/7, lambda a1, a2, a3, a4: AND([b1(a1, a2, a3, a4), a2+a3+a4 <= W, a1+2*a2 <= 1-W, a1+a2+a3+a4 >= 1-W, a1+a2+a3+2*a4 <= 1, a1+a2+2*a3 <= 1, a1+a2+a3 <= 2*W]))
R['1,2,2'] = ('A', 1.0, lambda a1, a2, a3, a4: AND([b1(a1, a2, a3, a4), a2+a3+a4 >= 1-2*W, a1+2*a2 <= 1-W, a1+a2+a3+a4 >= 1-W, a1+a2+a3+2*a4 <= 1, a1+a2+2*a3 <= 1, a1+a2+a3 <= 2*W]))
# ---------------- S_2 family (alpha_1 <= 4W-1, alpha_1+alpha_2 <= W) ----------------
def b2(a1, a2, a3, a4): return AND([ordr(a1, a2, a3, a4), a1 <= 4*W-1, a1+a2 <= W])
R['2,1,1'] = ('B', 4/7, lambda a1, a2, a3, a4: AND([b2(a1, a2, a3, a4), a1+a2+a3+a4 <= W]))
R['2,1,2'] = ('B', 4/7, lambda a1, a2, a3, a4: AND([b2(a1, a2, a3, a4), a1+a2+a3+a4 >= 1-2*W, a1+a2+a3 <= W]))
R['2,2']   = ('B', 4/7, lambda a1, a2, a3, a4: AND([b2(a1, a2, a3, a4), a1+a2+a3 >= 1-2*W, a1+a2+a4 <= W]))
R['2,3']   = ('B', 4/7, lambda a1, a2, a3, a4: AND([b2(a1, a2, a3, a4), a1+a2+a4 >= 1-2*W, a1+a3+a4 <= W]))
R['2,4']   = ('B', 4/7, lambda a1, a2, a3, a4: AND([b2(a1, a2, a3, a4), a1+a3+a4 >= 1-2*W, a2+a3+a4 <= W]))
R['2,5,1'] = ('B', 4/7, lambda a1, a2, a3, a4: AND([b2(a1, a2, a3, a4), a1+a2+a3+2*a4 <= 1-W, a2+a3+a4 >= 1-2*W, a1+a2+a3+19*a4/4 <= 1]))
R['2,5,2'] = ('B', 1.0, lambda a1, a2, a3, a4: AND([b2(a1, a2, a3, a4), a1+a2+a3+2*a4 <= 1-W, a2+a3+a4 >= 1-2*W, a1+a2+a3+19*a4/4 >= 1]))
R['2,5,3'] = ('A', 1.0, lambda a1, a2, a3, a4: AND([b2(a1, a2, a3, a4), a1+a2+a3+2*a4 >= 1-W, a2+a3+a4 >= 1-2*W]))
# ---------------- S_3 family ----------------
def b3(a1, a2, a3, a4): return AND([0.5-W <= a1, a1 <= W, 1-2*W-a1 <= a2, a2 <= (1-W-a1)/2, ordr(a1, a2, a3, a4)])
def c3(a1, a2, a3, a4): return AND([b3(a1, a2, a3, a4), a1+a2+2*a3 <= 1, a1+a2+a3+2*a4 <= 1])
R['3,1,1,1'] = ('B', 4/7, lambda a1, a2, a3, a4: AND([c3(a1, a2, a3, a4), a1+a2+a3+2*a4 <= 1-W, a1+a3 <= W, a2+a3+a4 <= W]))
R['3,1,1,2'] = ('B', 1.0, lambda a1, a2, a3, a4: AND([c3(a1, a2, a3, a4), a1+a2+a3+2*a4 <= 1-W, a1+a3 <= W, a2+a3+a4 >= 1-2*W]))
R['3,1,2']   = ('A', 4/7, lambda a1, a2, a3, a4: AND([c3(a1, a2, a3, a4), a1+a2+a3+2*a4 >= 1-W, a1+a3 <= W]))
R['3,2,1']   = ('B', 1.0, lambda a1, a2, a3, a4: AND([c3(a1, a2, a3, a4), a1+a3 >= 1-2*W, a2+a3 <= W, a1+a4 <= W, a1+a2+a3+2*a4 <= 1-W]))
R['3,2,2']   = ('A', 4/7, lambda a1, a2, a3, a4: AND([c3(a1, a2, a3, a4), a1+a3 >= 1-2*W, a2+a3 <= W, a1+a4 <= W, a1+a2+a3+2*a4 >= 1-W]))
R['3,3,1']   = ('B', 1.0, lambda a1, a2, a3, a4: AND([c3(a1, a2, a3, a4), a1+a2+a3+2*a4 <= 1-W, a1+a4 >= 1-2*W, a2+a3 <= W, a1+a2+a3+a4 <= 2*W]))
R['3,3,2,1'] = ('A', 4/7, lambda a1, a2, a3, a4: AND([c3(a1, a2, a3, a4), a1+a2+a3+2*a4 >= 1-W, a1+a4 >= 1-2*W, a2+a3 <= W, a2+a3+a4 <= W]))
R['3,3,2,2'] = ('A', 4/7, lambda a1, a2, a3, a4: AND([c3(a1, a2, a3, a4), a1+a2+a3+2*a4 >= 1-W, a1+a4 >= 1-2*W, a2+a3 <= W, a1+a2+a3+a4 <= 2*W, a2+a3+a4 >= 1-2*W]))
R['3,3,3,1'] = ('A', 4/7, lambda a1, a2, a3, a4: AND([c3(a1, a2, a3, a4), a1+a4 >= 1-2*W, a2+a3 <= W, a1+a2+a3+a4 >= 1-W, a1+a2+a3+11*a4/4 <= 1]))
R['3,3,3,2'] = ('A', 1.0, lambda a1, a2, a3, a4: AND([c3(a1, a2, a3, a4), a1+a4 >= 1-2*W, a2+a3 <= W, a1+a2+a3+a4 >= 1-W, a1+a2+a3+11*a4/4 >= 1]))
R['3,4,1']   = ('A', 4/7, lambda a1, a2, a3, a4: AND([b3(a1, a2, a3, a4), a1+a2+a3 <= 2*W, a1+a2+a3+2*a4 <= 1, a1+a4 <= W, a2+a3 >= 1-2*W, a1+a2+a3+a4 <= 2*W]))
R['3,4,2']   = ('A', 4/7, lambda a1, a2, a3, a4: AND([b3(a1, a2, a3, a4), a1+a2+a3 <= 2*W, a1+a2+a3+2*a4 <= 1, a1+a4 <= W, a2+a3 >= 1-2*W, a1+a2+a3+a4 >= 1-W]))
R['3,5']     = ('A', 1.0, lambda a1, a2, a3, a4: AND([c3(a1, a2, a3, a4), a1+a4 >= 1-2*W, a2+a3 >= 1-2*W, a2+a4 <= W]))
R['3,6']     = ('A', 1.0, lambda a1, a2, a3, a4: AND([c3(a1, a2, a3, a4), a2+a4 >= 1-2*W, a3+a4 <= W]))
R['3,7']     = ('A', 1.0, lambda a1, a2, a3, a4: AND([c3(a1, a2, a3, a4), a3+a4 >= 1-2*W]))
# ---------------- S_4 family, variables (beta, a2, a3, a4) ----------------
def make4(variant):
    if variant == 'printed':       # as printed on pp.123-126: 1-W-b <= a2 <= (1-b)/2
        base = lambda b, a2, a3, a4: AND([1-2*W <= b, b <= 0.5, t <= a3, a3 <= b/2, t <= a4, a4 <= (1-b-a2)/2, 1-W-b <= a2, a2 <= (1-b)/2])
    else:                          # as derived from (A.5)-(A.6): (1-W-b)/2 <= a2 <= 1-W-b, a4 <= a2, a2 <= b
        base = lambda b, a2, a3, a4: AND([1-2*W <= b, b <= 0.5, t <= a3, a3 <= b/2, t <= a4, a4 <= (1-b-a2)/2, a4 <= a2,
                                          (1-W-b)/2 <= a2, a2 <= 1-W-b, a2 <= (1-b)/2, a2 <= b])
    D = {}
    D['4,1']   = lambda b, a2, a3, a4: AND([base(b, a2, a3, a4), b-a3+a2+a4 <= 2*W, a2+a3+a4 <= W])
    D['4,2']   = lambda b, a2, a3, a4: AND([base(b, a2, a3, a4), b-a3+a2+a4 >= 1-W, a2+a3+a4 <= W])
    D['4,3,1'] = lambda b, a2, a3, a4: AND([base(b, a2, a3, a4), b-a3+a2+a4 <= 2*W, a2+a3 <= W, a2+a3+a4 >= 1-2*W])
    D['4,3,2'] = lambda b, a2, a3, a4: AND([base(b, a2, a3, a4), b-a3+a2+a4 >= 1-W, a2+a3 <= W, a2+a3+a4 >= 1-2*W])
    D['4,3,3'] = lambda b, a2, a3, a4: AND([base(b, a2, a3, a4), b-a3+a2+a4 <= 2*W, a2+a3 >= 1-2*W, a2+a4 <= W])
    D['4,3,4'] = lambda b, a2, a3, a4: AND([base(b, a2, a3, a4), b-a3+a2+a4 >= 1-W, a2+a3 >= 1-2*W, a2+a4 <= W])
    D['4,4,1'] = lambda b, a2, a3, a4: AND([base(b, a2, a3, a4), a2+a4 >= 1-2*W, a2+a3 <= W])
    D['4,4,2'] = lambda b, a2, a3, a4: AND([base(b, a2, a3, a4), a2+a4 >= 1-2*W, a2+a3 >= 1-2*W, b-a3+a4 <= W])
    D['4,4,3'] = lambda b, a2, a3, a4: AND([base(b, a2, a3, a4), a2+a4 >= 1-2*W, a2+a3 >= 1-2*W, b-a3+a4 >= 1-2*W, b-a3+a2+a4 <= 2*W])
    D['4,4,4'] = lambda b, a2, a3, a4: AND([base(b, a2, a3, a4), a2+a4 >= 1-2*W, a2+a3 >= 1-2*W, b-a3+a4 >= 1-2*W, b-a3+a2+a4 >= 1-W])
    return D

TABLE = {'1,1,1': .00393, '1,1,2': .03341, '1,2,1': .05488, '1,2,2': .00098, '2,1,1': .00370, '2,1,2': .00769, '2,2': .00011,
         '2,3': .00147, '2,4': .00623, '2,5,1': .00614, '2,5,2': .00118, '2,5,3': .00289, '3,1,1,1': .00388, '3,1,1,2': .00546,
         '3,1,2': .00437, '3,2,1': .00277, '3,2,2': .00578, '3,3,1': .01363, '3,3,2,1': .01524, '3,3,2,2': .00085,
         '3,3,3,1': .02824, '3,3,3,2': .00045, '3,4,1': .00350, '3,4,2': .01194, '3,5': .00615, '3,6': .00038, '3,7': .00158,
         '4,1': .00001, '4,2': .02744, '4,3,1': .00161, '4,3,2': .09657, '4,3,3': .14092, '4,3,4': .00054, '4,4,1': .05416,
         '4,4,2': .00736, '4,4,3': .00499, '4,4,4': .06736, '5': .14018, '6': .22180}

def two_d():
    from scipy.integrate import dblquad
    I5 = dblquad(lambda a2, a1: 1 / (a1 * a2 * (1 - a1 - a2)), 1 - 2 * W, 0.5, lambda a1: 1 - W - a1, lambda a1: (1 - a1) / 2, epsabs=1e-12)[0]
    I6 = dblquad(lambda a2, a1: float(omega((1 - a1 - a2) / a2)) / (a1 * a2 * a2), (1 - W) / 3, W, lambda a1: (1 - W - a1) / 2, lambda a1: a1, epsabs=1e-10)[0]
    return I5, I6

if __name__ == '__main__':
    print(f"varpi={W}  t=1-3varpi={t:.4f}  Sobol 2^{M} x {REPS} replicates")
    res = {}
    for k, (kind, c, reg) in R.items():
        v = [typeAB(reg, kind, c, 1000 + r) for r in range(REPS)]
        res[k] = (np.mean(v), np.std(v) / math.sqrt(REPS))
    P, D = make4('printed'), make4('derived')
    res4d = {}
    for k in P:
        v = [typeC(P[k], 2000 + r) for r in range(REPS)]
        res[k] = (np.mean(v), np.std(v) / math.sqrt(REPS))
        v = [typeC(D[k], 3000 + r) for r in range(REPS)]
        res4d[k] = (np.mean(v), np.std(v) / math.sqrt(REPS))
    I5, I6 = two_d()
    res['5'], res['6'] = (I5, 0.0), (I6, 0.0)
    print(f"{'integral':10s} {'table':>8s} {'computed':>10s} {'+-':>8s} {'diff':>9s}")
    tot = 0
    for k in TABLE:
        v, e = res[k]; tot += v
        flag = '' if v <= TABLE[k] + 5e-6 + 3 * e else '  <-- exceeds table'
        print(f"I_{k:9s} {TABLE[k]:8.5f} {v:10.6f} {e:8.1e} {v - TABLE[k]:+9.6f}{flag}")
    print(f"TOTAL table {sum(TABLE.values()):.5f}   computed (regions as printed) {tot:.5f}")
    print("\nS_4 family with the region derived from (A.5)-(A.6) instead of the printed one:")
    t4p = sum(res[k][0] for k in P); t4d = sum(res4d[k][0] for k in P)
    for k in P:
        print(f"I_{k:9s} printed {res[k][0]:9.6f}   derived {res4d[k][0]:9.6f} +- {res4d[k][1]:.1e}")
    print(f"I_4 total: printed {t4p:.5f}   derived {t4d:.5f}   => grand total with derived S_4 regions: {tot - t4p + t4d:.5f}")
