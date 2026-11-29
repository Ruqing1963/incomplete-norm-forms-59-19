"""One-sided upper bound (box certificate), version 2, for the operator decomposition at varpi = W.

Changes with respect to bellman_cert.py:
  (a) middle zone  s4 <= 1-W < s4+t4  of the forward four-fold terms: for t1 >= 1-2W, box-wise minimum of "stop with F*"
      and "one forward step to p5, then role reversal of the p1-slot" (product F*(gam,t5;.) F*(g1,t6;.));
  (b) the c-slot in the six-fold branch of the reversal terms uses F* with the context {p2,p3,p4};
  (c) local refinement: boxes cut by a constraint / band / zone boundary and carrying more than TOL are split into 16
      children (up to MAXLEV times);
  (d) the two constants bounding the Buchstab function on [3,oo) are PROVED at start-up by interval Riemann sums
      (enclosures on [3,5] from the closed form on [2,3]; for u >= 5 by induction, since
      u w(u) = (u-1) w(u-1) + int_{u-2}^{u-1} w  exhibits w(u) as a mean of values of w on [u-2,u-1] subset [3,oo)).
Floating point: no directed rounding; every volume fraction is increased by 1e-7 and the total by a factor 1+1e-9.

Decomposition certified (cell-wise / box-wise minima of upper bounds):
  J1 = {t1<=W, t1+2t2>=1-W} u {t1+t2>=1-W}: stop.      A = {t1+2t2<=1-W}: forward four-fold terms.
  K  = {t1>=1-2W, t1+2t2>=1-W, t1+t2<=1-W}: per (t1,t2) cell  min( stop , forward[t1+t2+t3<=1-W] + reversal[t1+t2+t3>=1-W] ).
  forward four-fold term: stop with F*; or six-fold terms where s4+t4<=1-W; or (a) in the middle zone.
  reversal term (blocks c=1-t1-t2-t3, p2, p3, p4, g1=t1-t4): product F*(c)F*(g1); or six-fold inside g1 where 2t4-t1<=-W.

Version 3: class K has its own outer grid [1-2W,1/2] x [(1/2-W)/2, W] (NK1 x NK2 cells); boxes not cut by any boundary use
the exact value of int dt/(t1..t4); the stop bound in K uses F*.
Version 6: no decision rests on an exact floating-point comparison of a volume fraction: frac_le returns exactly 0 or 1
only when certain with margin 1e-11, band membership is tested with the same margin, and the rounding guard in the
Buchstab-constant proof is 1e-9.
Version 5: the six-fold terms (forward and inside the reversed slot) are stopped with F* (64 context sums) and, where
two more Buchstab steps are available on the whole inner cell, the minimum with the crude bound g(t6) is taken.
Version 4: class A is treated on its two islands A_high (t1 in [1-2W, 1-W-2T], t2,t3,t4 <= W/2) and A_low (t1..t4 <= W),
each with its own grids, with MAXLEVA refinement levels.
Usage: python bellman_cert6.py W N12 N34 [NIN NM MAXLEV TOL NK1 NK2 MAXLEVA]"""
import sys, math, time, numpy as np
from numba import njit, prange

argv = sys.argv
W = eval(argv[1]) if len(argv) > 1 else 9 / 28
N12 = int(argv[2]) if len(argv) > 2 else 96
N34 = int(argv[3]) if len(argv) > 3 else 96
NIN = int(argv[4]) if len(argv) > 4 else 96        # inner grid for six-fold terms
NM = int(argv[5]) if len(argv) > 5 else 24         # inner grid for the middle-zone reversal
MAXLEV = int(argv[6]) if len(argv) > 6 else 1
TOL = float(argv[7]) if len(argv) > 7 else 2e-7
NK1 = int(argv[8]) if len(argv) > 8 else 96
NK2 = int(argv[9]) if len(argv) > 9 else 128
MAXLEVA = int(argv[10]) if len(argv) > 10 else 2
T = 1 - 3 * W
UM = 2.7632228
W3UP, W3LO = 0.56445, 0.5607
FEPS, SAFE = 1e-7, 1 + 1e-9
TOLZ, TINY = 1e-11, 1e-12
B1L, B1H, B2L, B2H = W, 1 - 2 * W, 2 * W, 1 - W

def prove_buchstab_constants(delta=2e-5):
    """Enclose w on [3,5] from w(s) = (1+log(s-1))/s on [2,3] and (u w)' = w(u-1)."""
    n = int(round(1 / delta))
    s = 2 + delta * np.arange(n + 1)
    f = (1 + np.log(s - 1)) / s
    lo = np.minimum(f[:-1], f[1:]) - 1e-9
    up = np.maximum(f[:-1], f[1:]) + 1e-9
    k = int((UM - 2) / delta)
    up[max(k - 1, 0):k + 2] = np.maximum(up[max(k - 1, 0):k + 2], 0.567144)      # cell(s) containing the maximum
    w3 = (1 + math.log(2)) / 3
    def extend(lo_prev, up_prev, base, cells_lo, cells_up):
        # cells of [base, base+1]; u in cell m  =>  u-1 in cell m of [base-1, base];  u w(u) = base*w(base) + int_{base-1}^{u-1} w
        P = np.concatenate(([0.0], np.cumsum(lo_prev) * delta))
        Q = np.concatenate(([0.0], np.cumsum(up_prev) * delta))
        ulo = base + delta * np.arange(n); uhi = ulo + delta
        return (cells_lo + P[:-1]) / uhi - 1e-9, (cells_up + Q[1:]) / ulo + 1e-9
    lo34, up34 = extend(lo, up, 3.0, 3 * w3 - 1e-9, 3 * w3 + 1e-9)
    # value at u = 4: 4 w(4) = 3 w(3) + int_2^3 w
    c4lo = 3 * w3 + lo.sum() * delta - 1e-9; c4up = 3 * w3 + up.sum() * delta + 1e-9
    lo45, up45 = extend(lo34, up34, 4.0, c4lo, c4up)
    mn = min(lo34.min(), lo45.min()); mx = max(up34.max(), up45.max())
    return mn, mx

@njit
def sup_w(ulo, uhi):
    if ulo < 1.0:
        return 1.0
    v = 0.0
    if ulo <= 2.0:
        v = 1.0 / ulo
    if ulo <= 3.0 and uhi >= 2.0:
        a = max(ulo, 2.0); b = min(uhi, 3.0)
        c = min(max(UM, a), b)
        v = max(v, (1.0 + math.log(c - 1.0)) / c + 1e-12)
    if uhi >= 3.0:
        v = max(v, W3UP)
    return v

@njit
def inf_w(ulo, uhi):
    if ulo < 1.0:
        return 0.0
    v = 1e9
    if ulo <= 2.0:
        v = min(v, 1.0 / min(uhi, 2.0))
    if ulo <= 3.0 and uhi >= 2.0:
        a = max(ulo, 2.0); b = min(uhi, 3.0)
        v = min(v, (1.0 + math.log(a - 1.0)) / a, (1.0 + math.log(b - 1.0)) / b) - 1e-12
    if uhi >= 3.0:
        v = min(v, W3LO)
    return v

@njit
def frac_le(c, d, lo, hi):
    m = 0.0; k = 0
    om = np.zeros(4)
    for i in range(4):
        if c[i] != 0.0:
            a = c[i] * lo[i]; b = c[i] * hi[i]
            m += min(a, b); om[k] = abs(b - a); k += 1
    z = d - m
    if k == 0:
        if z >= TOLZ:
            return 1.0
        if z <= -TOLZ:
            return 0.0
        return 1.0 - TINY
    tot = 0.0; prod = 1.0
    for i in range(k):
        tot += om[i]; prod *= om[i]
    # exactly 0 / exactly 1 are returned only when certain with margin TOLZ; otherwise the value is kept inside
    # [TINY, 1-TINY], so that callers never skip a box, nor treat it as interior, on the strength of rounding
    if z >= tot + TOLZ:
        return 1.0
    if z <= -TOLZ:
        return 0.0
    if z >= tot:
        return 1.0 - TINY
    if z <= 0.0:
        return TINY
    acc = 0.0
    for mask in range(1 << k):
        s = z; sg = 1.0
        for i in range(k):
            if (mask >> i) & 1:
                s -= om[i]; sg = -sg
        if s > 0.0:
            acc += sg * s ** k
    fact = 1.0
    for i in range(2, k + 1):
        fact *= i
    return min(1.0 - TINY, max(TINY, acc / (fact * prod)))

@njit
def keep_frac(c, off, lo, hi):
    f = 1.0
    f -= max(frac_le(c, B1H - off, lo, hi) - frac_le(c, B1L - off, lo, hi), 0.0)
    f -= max(frac_le(c, B2H - off, lo, hi) - frac_le(c, B2L - off, lo, hi), 0.0)
    return max(f, 0.0)

@njit
def rng(c, off, lo, hi):
    a = off; b = off
    for i in range(4):
        x = c[i] * lo[i]; y = c[i] * hi[i]
        a += min(x, y); b += max(x, y)
    return a, b

@njit
def inband(l, h):
    # certain membership, with margin TOLZ
    return (l >= B1L + TOLZ and h <= B1H - TOLZ) or (l >= B2L + TOLZ and h <= B2H - TOLZ)

@njit
def Fstar_up(Rlo, Rhi, alo, ahi, Slo, Shi, nS, GAM):
    if Rlo <= 0.0:
        return 1.0 / alo
    if Rhi / alo <= 2.0:
        base = 1.0 / Rlo
    else:
        base = sup_w(Rlo / ahi, Rhi / alo) / alo
    acc = 0.0
    for k in range(len(GAM) - 1):
        g0 = GAM[k]; g1 = GAM[k + 1]
        if g0 < ahi:
            continue
        if g1 > 0.5 * Rlo:
            break
        bad = False
        for j in range(nS):
            if inband(Slo[j] + g0, Shi[j] + g1):
                bad = True
                break
        if bad:
            acc += (g1 - g0) * inf_w((Rlo - g1) / g1, (Rhi - g0) / g0) / (g1 * g1)
    return max(base - acc, 0.0)

@njit
def g6v(a):
    # int_T^a int_T^{a5} da6 da5/(a5 a6^2): two further Buchstab steps with w <= 1 and no removal
    return (math.log(a / T) - 1.0) / T + 1.0 / a

@njit
def six_forward(lo, hi, Slo, Shi, E, n5, GAM2):
    C = np.zeros(64); D = np.zeros(64)
    s4lo = lo[0] + lo[1] + lo[2] + lo[3]; s4hi = hi[0] + hi[1] + hi[2] + hi[3]
    tot = 0.0
    for a in range(n5):
        x0 = E[a]; x1 = E[a + 1]
        if x0 > hi[3] or s4lo + 2 * x0 > 1.0 + TOLZ:
            break
        ok5 = True
        for j in range(16):
            if inband(Slo[j] + x0, Shi[j] + x1):
                ok5 = False
                break
        if not ok5:
            continue
        h5 = math.log(x1 / x0)
        for b in range(a + 1):
            y0 = E[b]; y1 = E[b + 1]
            if s4lo + x0 + 2 * y0 > 1.0 + TOLZ:
                break
            ok = True
            for j in range(16):
                if inband(Slo[j] + y0, Shi[j] + y1) or inband(Slo[j] + x0 + y0, Shi[j] + x1 + y1):
                    ok = False
                    break
            if not ok:
                continue
            Rlo = 1.0 - s4hi - x1 - y1; Rhi = 1.0 - s4lo - x0 - y0
            if Rlo > 2.0 * y1:                     # the cofactor can have two prime factors: reversed-Buchstab deduction
                k = 0
                for j in range(16):
                    C[k] = Slo[j]; D[k] = Shi[j]; k += 1
                    C[k] = Slo[j] + x0; D[k] = Shi[j] + x1; k += 1
                    C[k] = Slo[j] + y0; D[k] = Shi[j] + y1; k += 1
                    C[k] = Slo[j] + x0 + y0; D[k] = Shi[j] + x1 + y1; k += 1
                val = Fstar_up(Rlo, Rhi, y0, y1, C, D, 64, GAM2)
            else:
                val = sup_w(Rlo / y1, Rhi / y0) / y0
            if s4hi + x1 + 2.0 * y1 <= 1.0 - W:    # two more Buchstab steps are available on the whole cell
                val = min(val, g6v(y1))
            tot += h5 * math.log(y1 / y0) * val
    return tot

@njit
def six_rev(g1lo, g1hi, t4hi, Slo, Shi, E, n5, GAM2, dhi):
    # dhi = upper bound for the size of (c p2 p3 p4) = 1 - t1 + t4
    C = np.zeros(64); D = np.zeros(64)
    tot = 0.0
    for a in range(n5):
        x0 = E[a]; x1 = E[a + 1]
        if x0 > t4hi or 2 * x0 > g1hi:
            break
        ok5 = True
        for j in range(16):
            if inband(Slo[j] + x0, Shi[j] + x1):
                ok5 = False
                break
        if not ok5:
            continue
        h5 = math.log(x1 / x0)
        for b in range(a + 1):
            y0 = E[b]; y1 = E[b + 1]
            if x0 + 2 * y0 > g1hi:
                break
            ok = True
            for j in range(16):
                if inband(Slo[j] + y0, Shi[j] + y1) or inband(Slo[j] + x0 + y0, Shi[j] + x1 + y1):
                    ok = False
                    break
            if not ok:
                continue
            Rlo = g1lo - x1 - y1; Rhi = g1hi - x0 - y0
            if Rlo > 2.0 * y1:
                k = 0
                for j in range(16):
                    C[k] = Slo[j]; D[k] = Shi[j]; k += 1
                    C[k] = Slo[j] + x0; D[k] = Shi[j] + x1; k += 1
                    C[k] = Slo[j] + y0; D[k] = Shi[j] + y1; k += 1
                    C[k] = Slo[j] + x0 + y0; D[k] = Shi[j] + x1 + y1; k += 1
                val = Fstar_up(Rlo, Rhi, y0, y1, C, D, 64, GAM2)
            else:
                val = sup_w(Rlo / y1, Rhi / y0) / y0
            if dhi + x1 + 2.0 * y1 <= 1.0 - W:
                val = min(val, g6v(y1))
            tot += h5 * math.log(y1 / y0) * val
    return tot

@njit
def mid_rev(lo, hi, EM, GAM2):
    """Middle zone: int int dlog t5 dlog t6  t1 F*(gam,t5;.) F*(g1,t6;.), gam = 1-s4-t5, g1 = t1-t6, t5<=t4, t6<=t1/2,
    dropping cells where (t1..t5) certainly has a band subproduct containing p5, or the blocks (gam,p2,p3,p4,p5,p6) do."""
    s4lo = lo[0] + lo[1] + lo[2] + lo[3]; s4hi = hi[0] + hi[1] + hi[2] + hi[3]
    Plo = np.zeros(8); Phi = np.zeros(8)                 # subsets of (t2,t3,t4)
    for m in range(8):
        a = 0.0; b = 0.0
        for q in range(3):
            if (m >> q) & 1:
                a += lo[q + 1]; b += hi[q + 1]
        Plo[m] = a; Phi[m] = b
    Clo = np.zeros(64); Chi = np.zeros(64); Dlo = np.zeros(64); Dhi = np.zeros(64)
    nm = len(EM) - 1
    tot = 0.0
    for a5 in range(nm):
        x0 = EM[a5]; x1 = EM[a5 + 1]
        if x0 > hi[3] or s4lo + 2 * x0 > 1.0 + TOLZ:
            break
        # (t1..t5): subsets containing t5 (with or without t1)
        dead = False
        for m in range(8):
            if inband(Plo[m] + x0, Phi[m] + x1) or inband(Plo[m] + lo[0] + x0, Phi[m] + hi[0] + x1):
                dead = True
                break
        if dead:
            continue
        gamlo = 1.0 - s4hi - x1; gamhi = 1.0 - s4lo - x0
        if gamhi < x0:
            continue
        h5 = math.log(x1 / x0)
        for a6 in range(nm):
            y0 = EM[a6]; y1 = EM[a6 + 1]
            if 2 * y0 > hi[0]:
                break
            g1lo = lo[0] - y1; g1hi = hi[0] - y0
            # base intervals for the pair (gam, t5): none / gam / t5 / both(=1-s4)
            dead = False
            n1 = 0; n2 = 0
            for bt in range(4):
                if bt == 0:
                    bl = 0.0; bh = 0.0
                elif bt == 1:
                    bl = gamlo; bh = gamhi
                elif bt == 2:
                    bl = x0; bh = x1
                else:
                    bl = 1.0 - s4hi; bh = 1.0 - s4lo
                for u6 in range(2):
                    cl = bl + (y0 if u6 == 1 else 0.0); ch = bh + (y1 if u6 == 1 else 0.0)
                    for m in range(8):
                        l = cl + Plo[m]; h = ch + Phi[m]
                        if (bt > 0 or u6 > 0 or m > 0) and inband(l, h):
                            dead = True
                        Dlo[n2] = l; Dhi[n2] = h; n2 += 1        # subsets of (gam,t5,t6,t2,t3,t4): context of the g1-slot
            if dead:
                continue
            # context of the gam-slot: subsets of (g1, t6, t5, t2, t3, t4), with g1 + t6 = t1 exactly
            for bt in range(4):
                if bt == 0:
                    bl = 0.0; bh = 0.0
                elif bt == 1:
                    bl = g1lo; bh = g1hi
                elif bt == 2:
                    bl = y0; bh = y1
                else:
                    bl = lo[0]; bh = hi[0]
                for u5 in range(2):
                    cl = bl + (x0 if u5 == 1 else 0.0); ch = bh + (x1 if u5 == 1 else 0.0)
                    for m in range(8):
                        Clo[n1] = cl + Plo[m]; Chi[n1] = ch + Phi[m]; n1 += 1
            Fg = Fstar_up(gamlo, gamhi, x0, x1, Clo, Chi, 64, GAM2)
            F1 = Fstar_up(g1lo, g1hi, y0, y1, Dlo, Dhi, 64, GAM2)
            tot += h5 * math.log(y1 / y0) * Fg * F1
    return hi[0] * tot

@njit
def Lval(fr, F4, six, fdeep, mid, fmid_up, mlow):
    """upper bound of (fraction-weighted) loss density on a box, given the region fraction fr"""
    best = fr * F4
    useS = six < F4 and fdeep > 0.0
    useM = mid < F4 and fmid_up > 0.0
    if not (useS or useM):
        return best
    v = 0.0; excl = 0.0
    if useS:
        v += min(fr, fdeep + FEPS) * six; excl += fdeep
    if useM:
        v += min(fr, fmid_up + FEPS) * mid; excl += mlow
    v += min(fr, max(1.0 - excl, 0.0) + 2 * FEPS) * F4
    return min(best, v)

@njit
def box_eval(mode, lo, hi, SUB, RC, ROFF, GC, CV, GAM, GAM2, E56, n5, EM, Slo, Shi, S2lo, S2hi, P8lo, P8hi, out):
    """out[0]=class A forward, out[1]=class K forward, out[2]=class K reversal; returns True if the box is cut by a boundary"""
    out[0] = 0.0; out[1] = 0.0; out[2] = 0.0
    cA = CV[0]; c12 = CV[1]; cord = CV[2]; c1 = CV[3]; c123 = CV[4]; c1223 = CV[5]; c12324 = CV[6]; c32 = CV[7]; c43 = CV[8]; c41 = CV[9]; c1234 = CV[11]
    if lo[1] > hi[0] or lo[2] > hi[1] or lo[0] + 2 * lo[1] > 1.0 + TOLZ or lo[0] + lo[1] + 2 * lo[2] > 1.0 + TOLZ:
        return False
    cut = False
    vol = (hi[0] - lo[0]) * (hi[1] - lo[1]) * (hi[2] - lo[2]) * (hi[3] - lo[3])
    fA = frac_le(cA, 1.0 - W, lo, hi)
    f12 = frac_le(c12, 1.0 - W, lo, hi)
    ft1le = frac_le(c1, 1.0 - 2 * W, lo, hi)
    fKc = min(1.0 - fA, f12, 1.0 - ft1le)
    f3 = frac_le(c123, 1.0 - W, lo, hi)
    fbase = min(frac_le(cord, 0.0, lo, hi), frac_le(cA, 1.0, lo, hi), frac_le(c32, 0.0, lo, hi), frac_le(c1223, 1.0, lo, hi))
    # ---------------- forward
    if fbase > 0.0 and lo[3] <= hi[2] and lo[0] + lo[1] + lo[2] + 2 * lo[3] <= 1.0 + TOLZ and ((mode == 0 and fA > 0.0) or (mode == 1 and fKc > 0.0 and f3 > 0.0)):
        dead = False
        for j in range(16):
            a = 0.0; b = 0.0
            for q in range(4):
                a += SUB[j, q] * lo[q]; b += SUB[j, q] * hi[q]
            Slo[j] = a; Shi[j] = b
            if j > 0 and inband(a, b):
                dead = True
                break
        if not dead:
            fr = min(fbase, frac_le(c43, 0.0, lo, hi), frac_le(c12324, 1.0, lo, hi))
            for j in range(1, 16):
                if fr <= 0.0:
                    break
                fr = min(fr, keep_frac(SUB[j], 0.0, lo, hi))
            if fr > 0.0:
                if fr < 0.999:
                    cut = True
                fr_raw = fr
                fr = min(fr + FEPS, 1.0)
                s4lo = Slo[15]; s4hi = Shi[15]
                F4 = Fstar_up(1.0 - s4hi, 1.0 - s4lo, lo[3], hi[3], Slo, Shi, 16, GAM)
                fdeep = frac_le(c12324, 1.0 - W, lo, hi)
                fs4 = frac_le(c1234, 1.0 - W, lo, hi)
                six = 1e30; mid = 1e30
                if fdeep > 0.0:
                    six = six_forward(lo, hi, Slo, Shi, E56, n5, GAM2)
                    if fdeep < 1.0:
                        cut = True
                fmid_up = min(fs4, 1.0 - fdeep, 1.0 - ft1le)
                mlow = max(0.0, fs4 - fdeep - ft1le)
                if fmid_up > 0.0 and F4 > 0.0:
                    mid = mid_rev(lo, hi, EM, GAM2)
                    if mlow < fmid_up:
                        cut = True
                dens = vol / (lo[0] * lo[1] * lo[2] * lo[3])
                # exact value of int dt/(t1 t2 t3 t4) when the box is not cut by any boundary
                # sup(density) * int_box dt/(t1 t2 t3 t4) bounds the contribution of ANY box (the region is a subset of the box);
                # it is used, as a second bound, whenever the zone structure inside the box is certain
                zonecert = (fdeep == 0.0 or fdeep == 1.0) and (fmid_up == 0.0 or mlow >= 1.0)
                logvol = math.log(hi[0] / lo[0]) * math.log(hi[1] / lo[1]) * math.log(hi[2] / lo[2]) * math.log(hi[3] / lo[3]) * (1.0 + 1e-12)
                if mode == 0 and fA > 0.0:
                    v = Lval(min(fr, fA + FEPS), F4, six, fdeep, mid, fmid_up, mlow) * dens
                    if zonecert:
                        v = min(v, Lval(1.0, F4, six, fdeep, mid, fmid_up, mlow) * logvol)
                    out[0] = v
                    if fA < 1.0:
                        cut = True
                fk = min(fKc, f3)
                if mode == 1 and fk > 0.0:
                    v = Lval(min(fr, fk + FEPS), F4, six, fdeep, mid, fmid_up, mlow) * dens
                    if zonecert:
                        v = min(v, Lval(1.0, F4, six, fdeep, mid, fmid_up, mlow) * logvol)
                    out[1] = v
                    if fk < 1.0:
                        cut = True
    # ---------------- reversal (class K, t1+t2+t3 >= 1-W, t4 = prime split off the p1-slot)
    if mode == 1 and fbase > 0.0 and fKc > 0.0 and f3 < 1.0 and 2 * lo[3] <= hi[0]:
        dead = False
        for j in range(16):
            a, b = rng(RC[j], ROFF[j], lo, hi)
            Slo[j] = a; Shi[j] = b
            if j > 0 and inband(a, b):
                dead = True
                break
        if not dead:
            fr = min(fbase, fKc, 1.0 - f3, frac_le(c41, 0.0, lo, hi))
            for j in range(1, 16):
                if fr <= 0.0:
                    break
                fr = min(fr, keep_frac(RC[j], ROFF[j], lo, hi))
            if fr > 0.0:
                if fr < 0.999:
                    cut = True
                fr_raw = fr
                fr = min(fr + FEPS, 1.0)
                for j in range(16):
                    a, b = rng(GC[j], 0.0, lo, hi)
                    S2lo[j] = a; S2hi[j] = b
                clo = 1.0 - hi[0] - hi[1] - hi[2]; chi = 1.0 - lo[0] - lo[1] - lo[2]
                g1lo = lo[0] - hi[3]; g1hi = hi[0] - lo[3]
                Fc = Fstar_up(clo, chi, lo[2], hi[2], S2lo, S2hi, 16, GAM)
                Fg = Fstar_up(g1lo, g1hi, lo[3], hi[3], Slo, Shi, 16, GAM)
                prodv = Fc * Fg
                L = fr * prodv
                fdec = frac_le(c41, -W, lo, hi)
                sixv = 1e300
                if fdec > 0.0 and prodv > 0.0:
                    for m in range(8):                  # subsets of (t2,t3,t4): context for the c-slot in the six-fold branch
                        a = 0.0; b = 0.0
                        for q in range(3):
                            if (m >> q) & 1:
                                a += lo[q + 1]; b += hi[q + 1]
                        P8lo[m] = a; P8hi[m] = b
                    Fc6 = Fstar_up(clo, chi, lo[2], hi[2], P8lo, P8hi, 8, GAM)
                    sixv = Fc6 * six_rev(g1lo, g1hi, hi[3], Slo, Shi, E56, n5, GAM2, 1.0 - lo[0] + hi[3])
                    if sixv < prodv:
                        L = min(L, min(fr, fdec + FEPS) * sixv + min(fr, 1.0 - fdec + FEPS) * prodv)
                    if fdec < 1.0:
                        cut = True
                o2 = L * vol / (lo[1] * lo[2] * lo[3])
                if fdec == 0.0 or fdec == 1.0:
                    Lfull = prodv
                    if fdec == 1.0 and sixv < prodv:
                        Lfull = sixv
                    o2 = min(o2, Lfull * (hi[0] - lo[0]) * math.log(hi[1] / lo[1]) * math.log(hi[2] / lo[2]) * math.log(hi[3] / lo[3]) * (1.0 + 1e-12))
                out[2] = o2
    return cut

@njit(parallel=True)
def run(mode, E1, E2, E3, E4, E56, EM, GAM, GAM2, SUB, RC, ROFF, GC, CV, MAXLEV, TOL):
    n12 = len(E1) - 1; n2 = len(E2) - 1; n3 = len(E3) - 1; n4 = len(E4) - 1; n5 = len(E56) - 1
    outA = np.zeros(n12); outKmin = np.zeros(n12); outKstop = np.zeros(n12); outKdec = np.zeros(n12); nbox = np.zeros(n12)
    cA = CV[0]; c12 = CV[1]; cord = CV[2]; c1 = CV[3]
    CAP = 16 * (MAXLEV + 2) + 8
    for i1 in prange(n12):
        lo = np.zeros(4); hi = np.zeros(4); o = np.zeros(3)
        Slo = np.zeros(16); Shi = np.zeros(16); S2lo = np.zeros(16); S2hi = np.zeros(16); P8lo = np.zeros(8); P8hi = np.zeros(8)
        slo = np.zeros((CAP, 4)); shi = np.zeros((CAP, 4)); slev = np.zeros(CAP, np.int64)
        l2 = np.zeros(4); h2 = np.zeros(4)
        for i2 in range(n2):
            if E2[i2] > E1[i1 + 1] or E1[i1] + 2 * E2[i2] > 1.0 + TOLZ:
                break
            l2[0] = E1[i1]; h2[0] = E1[i1 + 1]; l2[1] = E2[i2]; h2[1] = E2[i2 + 1]; l2[2] = 0.0; h2[2] = 1.0; l2[3] = 0.0; h2[3] = 1.0
            fb = min(frac_le(cord, 0.0, l2, h2), frac_le(cA, 1.0, l2, h2), keep_frac(c1, 0.0, l2, h2), keep_frac(CV[10], 0.0, l2, h2), keep_frac(c12, 0.0, l2, h2))
            if fb <= 0.0:
                continue
            fb = min(fb + FEPS, 1.0)
            fK = min(fb, 1.0 - frac_le(cA, 1.0 - W, l2, h2) + FEPS, frac_le(c12, 1.0 - W, l2, h2) + FEPS, 1.0 - frac_le(c1, 1.0 - 2 * W, l2, h2) + FEPS)
            if h2[0] < 1.0 - 2 * W:
                fK = 0.0
            if mode == 1 and fK <= 0.0:
                continue
            if mode == 0 and frac_le(cA, 1.0 - W, l2, h2) <= 0.0:
                continue
            rlo = 1.0 - h2[0] - h2[1]; rhi = 1.0 - l2[0] - l2[1]
            Slo[0] = 0.0; Shi[0] = 0.0; Slo[1] = l2[0]; Shi[1] = h2[0]; Slo[2] = l2[1]; Shi[2] = h2[1]; Slo[3] = l2[0] + l2[1]; Shi[3] = h2[0] + h2[1]
            dens2 = Fstar_up(rlo, rhi, l2[1], h2[1], Slo, Shi, 4, GAM) / (l2[0] * l2[1])
            UK_stop = fK * dens2 * (h2[0] - l2[0]) * (h2[1] - l2[1]) if mode == 1 else 0.0
            UA = 0.0; UKf = 0.0; UKr = 0.0
            for i3 in range(n3):
                if E3[i3] > h2[1] or l2[0] + l2[1] + 2 * E3[i3] > 1.0 + TOLZ:
                    break
                for i4 in range(n4):
                    if E4[i4] > max(E3[i3 + 1], 0.5 * h2[0]):
                        break
                    sp = 0
                    slo[0, 0] = l2[0]; shi[0, 0] = h2[0]; slo[0, 1] = l2[1]; shi[0, 1] = h2[1]
                    slo[0, 2] = E3[i3]; shi[0, 2] = E3[i3 + 1]; slo[0, 3] = E4[i4]; shi[0, 3] = E4[i4 + 1]
                    slev[0] = 0; sp = 1
                    while sp > 0:
                        sp -= 1
                        for q in range(4):
                            lo[q] = slo[sp, q]; hi[q] = shi[sp, q]
                        lev = slev[sp]
                        cut = box_eval(mode, lo, hi, SUB, RC, ROFF, GC, CV, GAM, GAM2, E56, n5, EM, Slo, Shi, S2lo, S2hi, P8lo, P8hi, o)
                        nbox[i1] += 1
                        if cut and lev < MAXLEV and (o[0] + o[1] + o[2]) > TOL:
                            for ch in range(16):
                                for q in range(4):
                                    mdl = math.sqrt(lo[q] * hi[q])
                                    if (ch >> q) & 1:
                                        slo[sp, q] = mdl; shi[sp, q] = hi[q]
                                    else:
                                        slo[sp, q] = lo[q]; shi[sp, q] = mdl
                                slev[sp] = lev + 1
                                sp += 1
                        else:
                            UA += o[0]; UKf += o[1]; UKr += o[2]
            outA[i1] += UA
            outKstop[i1] += UK_stop; outKdec[i1] += UKf + UKr
            outKmin[i1] += min(UK_stop, UKf + UKr)
    return outA.sum(), outKmin.sum(), outKstop.sum(), outKdec.sum(), nbox.sum()

@njit(parallel=True)
def runJ1(E, CV):
    n = len(E) - 1
    out = np.zeros(n)
    cA = CV[0]; c12 = CV[1]; cord = CV[2]; c1 = CV[3]
    for i1 in prange(n):
        lo = np.zeros(4); hi = np.zeros(4)
        lo[0] = E[i1]; hi[0] = E[i1 + 1]; hi[2] = 1.0; hi[3] = 1.0
        for i2 in range(n):
            lo[1] = E[i2]; hi[1] = E[i2 + 1]
            if lo[1] > hi[0] or lo[0] + 2 * lo[1] > 1.0 + TOLZ:
                break
            fb = min(frac_le(cord, 0.0, lo, hi), frac_le(cA, 1.0, lo, hi))
            fb = min(fb, keep_frac(c1, 0.0, lo, hi), keep_frac(CV[10], 0.0, lo, hi), keep_frac(c12, 0.0, lo, hi))
            if fb <= 0.0:
                continue
            fb = min(fb + FEPS, 1.0)
            fA = frac_le(cA, 1.0 - W, lo, hi); f12 = frac_le(c12, 1.0 - W, lo, hi); fW = frac_le(c1, W, lo, hi)
            fJ1 = min(fb, min(fW, 1.0 - fA) + (1.0 - f12) + 3 * FEPS)
            rlo = 1.0 - hi[0] - hi[1]; rhi = 1.0 - lo[0] - lo[1]
            dens2 = (sup_w(rlo / hi[1], rhi / lo[1]) if rlo > 0 else 1.0) / (lo[0] * lo[1] * lo[1])
            out[i1] += fJ1 * dens2 * (hi[0] - lo[0]) * (hi[1] - lo[1])
    return out.sum()

if __name__ == '__main__':
    mn, mx = prove_buchstab_constants()
    assert mn >= W3LO and mx <= W3UP, (mn, mx)
    lg = lambda a, b, n: np.exp(np.linspace(math.log(a), math.log(b), n + 1))
    E12 = lg(T, 0.5, N12); E3 = lg(T, 1 / 3, N34); E4 = lg(T, 0.25, N34)
    E56 = lg(T, 0.25, NIN); EM = lg(T, 0.25, NM)
    GAM = np.linspace(T, 0.5, 257); GAM2 = np.linspace(T, 0.5, 97)
    SUB = np.array([[(m >> i) & 1 for i in range(4)] for m in range(16)], dtype=np.float64)
    blocks = [(1.0, (-1.0, -1.0, -1.0, 0.0)), (0.0, (0, 1.0, 0, 0)), (0.0, (0, 0, 1.0, 0)), (0.0, (0, 0, 0, 1.0))]
    gblocks = [(1.0, 0.0, 0.0, -1.0), (0, 1.0, 0, 0), (0, 0, 1.0, 0), (0, 0, 0, 1.0)]
    RC = np.zeros((16, 4)); ROFF = np.zeros(16); GC = np.zeros((16, 4))
    for m in range(16):
        for i in range(4):
            if (m >> i) & 1:
                ROFF[m] += blocks[i][0]; RC[m] += np.array(blocks[i][1]); GC[m] += np.array(gblocks[i])
    CV = np.array([[1, 2, 0, 0], [1, 1, 0, 0], [-1, 1, 0, 0], [1, 0, 0, 0], [1, 1, 1, 0], [1, 1, 2, 0], [1, 1, 1, 2], [0, -1, 1, 0],
                   [0, 0, -1, 1], [-1, 0, 0, 2], [0, 1, 0, 0], [1, 1, 1, 1]], dtype=np.float64)
    print(f"varpi = {W:.6f}  (1/varpi = {1/W:.5f}),  t = {T:.6f};  N12={N12} N34={N34} inner={NIN} mid={NM} maxlev={MAXLEV} tol={TOL:g}")
    print(f"  Buchstab function on [3,5], interval enclosure: {mn:.6f} <= w <= {mx:.6f}   (constants used: {W3LO}, {W3UP})")
    t0 = time.time()
    J1 = runJ1(lg(T, 0.5, 4000), CV)
    # class A = {t1+2t2 <= 1-W} splits into two islands (t1 <= W and t1 >= 1-2W); each gets its own tight grids
    thi = min(0.5, 1 - W - 2 * T)
    EH1 = lg(1 - 2 * W, thi, max(N12 // 4, 8)); EH = lg(T, W / 2, N34)
    AH, _, _, _, nbH = run(0, EH1, EH, EH, EH, E56, EM, GAM, GAM2, SUB, RC, ROFF, GC, CV, MAXLEVA, TOL)
    print(f"  A_high forward     <= {AH * SAFE:.5f}      [{nbH:.3g} boxes, {time.time() - t0:.0f}s]", flush=True)
    EL = lg(T, W, N12)
    EL34 = lg(T, W, N34)
    AL, _, _, _, nbL = run(0, EL, EL, EL34, EL34, E56, EM, GAM, GAM2, SUB, RC, ROFF, GC, CV, MAXLEVA, TOL)
    print(f"  A_low  forward     <= {AL * SAFE:.5f}      [{nbL:.3g} boxes, {time.time() - t0:.0f}s]", flush=True)
    A = AH + AL; nbA = nbH + nbL
    E1K = lg(1 - 2 * W, 0.5, NK1); E2K = lg(0.5 * (0.5 - W), W, NK2); E3K = lg(T, W, N34)
    _, Kmin, Kstop, Kdec, nbK = run(1, E1K, E2K, E3K, E4, E56, EM, GAM, GAM2, SUB, RC, ROFF, GC, CV, MAXLEV, TOL)
    nb = nbA + nbK
    tot = (J1 + A + Kmin) * SAFE
    print(f"  J1 stop            <= {J1 * SAFE:.5f}")
    print(f"  K  cellwise min    <= {Kmin * SAFE:.5f}    (stop everywhere {Kstop:.5f};  forward+reversal everywhere {Kdec:.5f})")
    print(f"  TOTAL              <= {np.nextafter(tot, np.inf):.5f}      [{nb:.3g} boxes, {time.time() - t0:.0f}s]", flush=True)
