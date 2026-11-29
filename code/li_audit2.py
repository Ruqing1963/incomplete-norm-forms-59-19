"""Numerical re-computation of the loss terms of R. Li, arXiv:2504.13195v3, for general W (default 28/87).
True Buchstab function throughout.  Chained log-uniform sampling (scrambled Sobol).  Estimates, not bounds.
Terms follow the paper's names; '8-fold proxies' are upper bounds for the 8-dimensional terms obtained from the
6-fold integrand by min(w(.)/t6, g(t6)) on the part where two more Buchstab steps are available.
J345 is taken as printed (no undecomposability conditions), i.e. as a superset.
Usage: python li_audit2.py [W] [M]"""
import sys, math, itertools, numpy as np
from scipy.stats import qmc
argv = sys.argv
W = eval(argv[1]) if len(argv) > 1 else 28 / 87
M = int(argv[2]) if len(argv) > 2 else 21
sys.argv = sys.argv[:1] + [str(W), '8', '1']
import s5
omega = s5.omega
t = 1 - 3 * W
band = lambda x: ((x >= W) & (x <= 1 - 2 * W)) | ((x >= 2 * W) & (x <= 1 - W))

def anyband(blocks, must=None):
    """some subset sum in a band; if `must` is given only subsets containing block index `must` are tested."""
    bad = np.zeros(blocks[0].shape, bool)
    idx = range(len(blocks))
    for k in range(1, len(blocks) + 1):
        for c in itertools.combinations(idx, k):
            if must is None or must in c:
                bad |= band(sum(blocks[i] for i in c))
    return bad

class S:
    """chained sampler: each new variable is log-uniform on [lo, hi]; keeps the weight and a validity mask."""
    def __init__(s, dim, seed):
        s.u = qmc.Sobol(dim, scramble=True, seed=seed).random_base2(M); s.k = 0
        s.w = np.ones(len(s.u)); s.ok = np.ones(len(s.u), bool)
    def var(s, lo, hi):
        lo = np.broadcast_to(np.asarray(lo, float), s.w.shape); hi = np.broadcast_to(np.asarray(hi, float), s.w.shape)
        good = hi > lo
        r = np.where(good, hi / np.where(good, lo, 1), 1.0)
        x = lo * r ** s.u[:, s.k]; s.k += 1
        s.w = s.w * np.log(r); s.ok = s.ok & good
        return x
    def val(s, mask, f):
        return float(np.mean(np.where(s.ok & mask, f, 0.0) * s.w))

def base2(t1, t2): return ~anyband([t1, t2])
def Jmask(name, t1, t2):
    b = base2(t1, t2)
    if name == 'J1': return b & (((t1 < W) & (t1 + 2 * t2 > 1 - W)) | (t1 + t2 > 1 - W))
    if name == 'J2': return b & (t1 <= 1 - 2 * W) & (t1 + 2 * t2 <= 1 - W)
    if name == 'J3': return b & (t1 > 1 - 2 * W) & (t1 + 2 * t2 <= 1 - W)
    j45 = b & (t1 > 1 - 2 * W) & (t1 + 2 * t2 > 1 - W) & (t1 + t2 <= 1 - W)
    if name == 'J4': return j45 & (t2 <= np.maximum((1 - t1) / 3, t1 / 2))
    if name == 'J5': return j45 & (t2 > np.maximum((1 - t1) / 3, t1 / 2))
g6 = lambda a: (np.log(a / t) - 1) / t + 1 / a

def two(name, seed):
    s = S(2, seed); t1 = s.var(t, 0.5); t2 = s.var(t, np.minimum(t1, (1 - t1) / 2))
    return s.val(Jmask(name, t1, t2), omega((1 - t1 - t2) / t2) / t2)

def forward(name, seed, t3cap=False):
    """forward chain in region `name`: returns dict of the 4-, 5-, 6-fold terms."""
    s = S(6, seed)
    t1 = s.var(t, 0.5); t2 = s.var(t, np.minimum(t1, (1 - t1) / 2))
    t3 = s.var(t, np.minimum(t2, (1 - t1 - t2) / 2)); s3 = t1 + t2 + t3
    t4 = s.var(t, np.minimum(t3, (1 - s3) / 2)); s4 = s3 + t4
    m = Jmask(name, t1, t2) & ~anyband([t1, t2, t3, t4])
    if t3cap: m = m & (s3 <= 1 - W)
    out = {}
    f4 = omega((1 - s4) / t4) / t4
    und = s4 + t4 > 1 - W
    out['4:undecomposable'] = s.val(m & und, f4)
    out['4:sum4>1-W'] = s.val(m & (s4 > 1 - W), f4)
    out['4:middle'] = s.val(m & und & (s4 <= 1 - W), f4)
    w4, ok4 = s.w.copy(), s.ok.copy()
    # reversed-Buchstab saving: cofactor = p5 * (primes > p5), p5 > p4, with a band subsum
    t5 = s.var(t4, (1 - s4) / 2)
    sav = anyband([t1, t2, t3, t4, t5], must=4)
    f5 = omega((1 - s4 - t5) / t5) / t5
    out['5:saving on undecomposable'] = s.val(m & und & sav, f5)
    out['5:saving on sum4>1-W'] = s.val(m & (s4 > 1 - W) & sav, f5)
    # six-fold
    s.w, s.ok, s.k = w4, ok4, 4
    t5 = s.var(t, np.minimum(t4, (1 - s4) / 2)); s5_ = s4 + t5
    t6 = s.var(t, np.minimum(t5, (1 - s5_) / 2)); s6 = s5_ + t6
    m6 = m & ~und & ~anyband([t1, t2, t3, t4, t5, t6])
    f6 = omega((1 - s6) / t6) / t6
    out['6:undecomposable'] = s.val(m6 & (s6 + t6 > 1 - W), f6)
    out['8:proxy'] = s.val(m6 & (s6 + t6 <= 1 - W), np.minimum(f6, g6(t6)))
    return out

def rev35(seed):
    """role-reversal family in J4 (t1+t2+t3 > 1-W): blocks c = 1-t1-t2-t3 (primes > p3), p2, p3, p4, gamma1 = t1-t4."""
    s = S(6, seed)
    t1 = s.var(t, 0.5); t2 = s.var(t, np.minimum(t1, (1 - t1) / 2))
    t3 = s.var(t, np.minimum(t2, (1 - t1 - t2) / 2)); c = 1 - t1 - t2 - t3
    t4 = s.var(t, t1 / 2)
    m = Jmask('J4', t1, t2) & (t1 + t2 + t3 > 1 - W) & ~anyband([c, t2, t3, t4])
    A = (1 - t1) + 2 * t4 > 1 - W            # gamma1-slot cannot be decomposed further
    out = {}
    pre_c = omega(c / t3) / t3; pre_g = omega((t1 - t4) / t4) / t4
    out['L3505'] = s.val(m & A, t1 * pre_c * pre_g)
    w4, ok4 = s.w.copy(), s.ok.copy()
    t5 = s.var(t4, (t1 - t4) / 2)             # gamma1 = p5 * (primes > p5)
    sA = anyband([c, t2, t3, t4, t5], must=4)
    out['L3506'] = s.val(m & A & sA, t1 * pre_c * omega((t1 - t4 - t5) / t5) / t5)
    t6 = s.var(t3, c / 2)                     # cofactor = p6 * (primes > p6)
    sB = anyband([t1 - t4, t2, t3, t4, t6], must=4)
    out['L3508'] = s.val(m & A & sA & sB, t1 * omega((c - t6) / t6) / t6 * omega((t1 - t4 - t5) / t5) / t5)
    s.w, s.ok, s.k = w4.copy(), ok4.copy(), 4
    t6 = s.var(t3, c / 2)
    sB = anyband([t1 - t4, t2, t3, t4, t6], must=4)
    out['L3507'] = s.val(m & A & sB, t1 * omega((c - t6) / t6) / t6 * pre_g)
    s.w, s.ok, s.k = w4.copy(), ok4.copy(), 4
    t5 = s.var(t, np.minimum(t4, (t1 - t4) / 2))
    t6 = s.var(t, np.minimum(t5, (t1 - t4 - t5) / 2))
    m9 = m & ~A & ~anyband([c, t2, t3, t4, t5, t6])
    out['L3509'] = s.val(m9, t1 * pre_c * omega((t1 - t4 - t5 - t6) / t6) / t6)
    return out

def rev34(seed):
    """L345: J3 middle zone, role reversal as in (11) (region as printed)."""
    s = S(6, seed)
    t1 = s.var(t, 0.5); t2 = s.var(t, np.minimum(t1, (1 - t1) / 2))
    t3 = s.var(t, np.minimum(t2, (1 - t1 - t2) / 2)); s3 = t1 + t2 + t3
    t4 = s.var(t, np.minimum(t3, (1 - s3) / 2)); s4 = s3 + t4
    t5 = s.var(t, np.minimum(t4, (1 - s4) / 2)); c = 1 - s4 - t5
    t6 = s.var(t, t1 / 2)
    m = Jmask('J3', t1, t2) & ~anyband([t1, t2, t3, t4]) & (s4 <= 1 - W) & (s4 + t4 > 1 - W) \
        & ~anyband([t1, t2, t3, t4, t5], must=4) & ~anyband([c, t2, t3, t4, t5, t6])
    return {'L345': s.val(m, t1 * omega(c / t5) / t5 * omega((t1 - t6) / t6) / t6)}

def avg(fn, *a):
    r = [fn(*a, seed) for seed in (11, 12, 13)]
    if isinstance(r[0], dict):
        return {k: (np.mean([x[k] for x in r]), np.std([x[k] for x in r]) / math.sqrt(3)) for k in r[0]}
    return np.mean(r), np.std(r) / math.sqrt(3)

if __name__ == '__main__':
    print(f"W = {W:.6f}, t = {t:.6f}, Sobol 2^{M} x 3")
    P = lambda name, v, claim=None: print(f"  {name:34s} {v[0]:9.6f} +- {v[1]:.6f}" + (f"   paper {claim:.6f}" if claim is not None else ""))
    L32 = avg(two, 'J1'); L36 = avg(two, 'J5'); P('L32', L32, 0.397685); P('L36', L36, 0.093181)
    f2 = avg(forward, 'J2'); f3 = avg(forward, 'J3'); f4 = avg(forward, 'J4', ) ; f4c = avg(lambda seed: forward('J4', seed, t3cap=True))
    P('L331', f2['4:undecomposable'], 0.111391); P('L332 (saving)', f2['5:saving on undecomposable'], 0.021501)
    P('L333', f2['6:undecomposable'], 0.001491); P('L334 proxy', f2['8:proxy'], 0.000002)
    P('L341', f3['4:sum4>1-W'], 0.103669); P('L342 (saving)', f3['5:saving on sum4>1-W'], 0.03892)
    P('L343', f3['6:undecomposable'], 0.001712); P('L344 proxy', f3['8:proxy'], 0.000001)
    P('   J3 middle zone if discarded', f3['4:middle'])
    r34 = avg(rev34); P('L345 (as printed)', r34['L345'], 0.007242)
    P('L3501', f4c['4:undecomposable'], 0.079609); P('L3502 (saving)', f4c['5:saving on undecomposable'], 0.02541)
    P('L3503', f4c['6:undecomposable'], 0.000001); P('L3504 proxy', f4c['8:proxy'], 0.0)
    r = avg(rev35)
    P('L3505', r['L3505'], 0.469283); P('L3506 (saving)', r['L3506'], 0.100821); P('L3507 (saving)', r['L3507'], 0.124982)
    P('L3508', r['L3508'], 0.035428); P('L3509', r['L3509'], 0.006114)
    S33 = f2['4:undecomposable'][0] - f2['5:saving on undecomposable'][0] + f2['6:undecomposable'][0] + f2['8:proxy'][0]
    S34 = f3['4:sum4>1-W'][0] - f3['5:saving on sum4>1-W'][0] + f3['6:undecomposable'][0] + f3['8:proxy'][0] + r34['L345'][0]
    S35 = f4c['4:undecomposable'][0] - f4c['5:saving on undecomposable'][0] + f4c['6:undecomposable'][0] + f4c['8:proxy'][0] \
        + r['L3505'][0] - r['L3506'][0] - r['L3507'][0] + r['L3508'][0] + r['L3509'][0]
    print(f"  blocks:  L32 {L32[0]:.4f} (0.3977)   S33 {S33:.4f} (0.0914)   S34 {S34:.4f} (0.0738)   S35 {S35:.4f} (0.3392)   L36 {L36[0]:.4f} (0.0932)")
    print(f"  TOTAL (this computation) = {L32[0] + S33 + S34 + S35 + L36[0]:.4f}      paper: < 0.996")
