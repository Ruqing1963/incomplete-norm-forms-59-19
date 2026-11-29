"""Self-contained re-computation of the auxiliary numbers quoted in Sections 1.3, 1.4 and 7 of the paper.
These are numerical estimates (midpoint rules and Monte Carlo), not certificates; nothing in the proof depends on them.
Run:  python verify_numbers.py            (about two minutes; needs numpy only)"""
import itertools, math, sys
import numpy as np

# ----------------------------------------------------------------- Buchstab function on a grid, (u w(u))' = w(u-1)
H = 1e-4; NU = int(round(1 / H)); UMAX = 40.0
_u = 1.0 + H * np.arange(int(round((UMAX - 1) / H)) + 1)
_w = np.empty_like(_u)
_w[: NU + 1] = 1.0 / _u[: NU + 1]
_w[NU + 1: 2 * NU + 1] = (1.0 + np.log(_u[NU + 1: 2 * NU + 1] - 1.0)) / _u[NU + 1: 2 * NU + 1]
f = _u[2 * NU] * _w[2 * NU]
for i in range(2 * NU + 1, len(_u)):
    f += 0.5 * H * (_w[i - 1 - NU] + _w[i - NU]); _w[i] = f / _u[i]
def omega(u):
    u = np.asarray(u, float)
    out = np.interp(np.clip(u, 1.0, UMAX), _u, _w)
    return np.where(u < 1.0, 0.0, out)

def band(x, W):
    return ((x >= W) & (x <= 1 - 2 * W)) | ((x >= 2 * W) & (x <= 1 - W))

def grid2(a0, a1, b0, b1, n):
    ha, hb = (a1 - a0) / n, (b1 - b0) / n
    A, B = np.meshgrid(a0 + ha * (np.arange(n) + 0.5), b0 + hb * (np.arange(n) + 0.5), indexing="ij")
    return A, B, ha * hb

# ----------------------------------------------------------------- (b) Appendix A of Maynard's paper, varpi = 0.3182
def appendix_A(n=4000):
    W = 0.3182; T = 1 - 3 * W
    A1, A2, dv = grid2(1 - 2 * W, 0.5, T, 0.5, n)
    dens = omega((1 - A1 - A2) / A2) / (A1 * A2 ** 2)
    dom = (A2 <= A1) & (A1 + 2 * A2 <= 1)
    regA5 = dom & (A1 + 2 * A2 > 1 - W) & (A1 + A2 <= 1 - W)          # the region (A.5): p1 p2^2 > z6 >= p1 p2
    regS5 = dom & (A1 + A2 > 1 - W)                                    # p1 p2 > z6: the region of S5 (and of the integrals I_{4,*})
    print("(b) Maynard, Appendix A, varpi = 0.3182")
    print(f"    I5 (region p1p2 > z6), recomputed          : {float((dens * regS5).sum() * dv):.5f}    [table: 0.14018]")
    A1b, A2b, dvb = grid2((1 - W) / 3, W, T, W, n)
    r6 = (A2b <= A1b) & (A1b + 2 * A2b >= 1 - W) & (A1b + 2 * A2b <= 1)
    print(f"    I6, recomputed                              : {float((omega((1 - A1b - A2b) / A2b) / (A1b * A2b ** 2) * r6).sum() * dvb):.5f}    [table: 0.22180]")
    full = float((dens * regA5).sum() * dv)
    noII = float((dens * (regA5 & ~band(A1 + A2, W))).sum() * dv)
    print(f"    terms of (A.5) discarded directly           : {full:.5f}")
    print(f"    same, after removing p1p2 in a Type II band : {noII:.5f}")
    i4 = 0.00001 + 0.02744 + 0.00161 + 0.09657 + 0.14092 + 0.00054 + 0.05416 + 0.00736 + 0.00499 + 0.06736
    print(f"    sum of the ten I_4 entries of the table     : {i4:.5f};  budget 1 - (0.98977 - I_4) = {1 - (0.98977 - i4):.5f}")

# ----------------------------------------------------------------- (a) the integral L331 of arXiv:2504.13195v3, varpi = 28/87
def L331(batches=40, seed=2026):
    """Plain Monte Carlo with log-uniform sampling of (t1,..,t4) in [T, varpi]^4 (all four variables lie there when t1 < varpi).
    (A uniform midpoint grid converges too slowly for this discontinuous integrand: 0.144 with 48^4 points, 0.137 with 96^4.)
    The second method quoted in the paper is the chained Sobol sampling of audit_scripts/li_audit2.py, which gives 0.1495 +- 0.0010."""
    W = 28 / 87; T = 1 - 3 * W; rng = np.random.default_rng(seed)
    tot = tot2 = 0.0; n = 0
    for _ in range(batches):
        X = np.exp(rng.uniform(math.log(T), math.log(W), (2_000_000, 4)))
        t1, t2, t3, t4 = X.T
        m = (t2 < np.minimum(t1, (1 - t1) / 2)) & (t1 + 2 * t2 <= 1 - W) & (t3 < np.minimum(t2, (1 - t1 - t2) / 2)) \
            & (t4 < np.minimum(t3, (1 - t1 - t2 - t3) / 2)) & (t1 + t2 + t3 + 2 * t4 > 1 - W)
        for k in range(1, 5):
            for c in itertools.combinations(range(4), k):
                m &= ~band(sum(X[:, i] for i in c), W)
        val = np.where(m, omega((1 - t1 - t2 - t3 - t4) / t4) / t4, 0.0) * math.log(W / T) ** 4
        tot += float(val.sum()); tot2 += float((val ** 2).sum()); n += len(val)
    mean = tot / n; se = math.sqrt((tot2 / n - mean ** 2) / n)
    print(f"(a) L331 of arXiv:2504.13195v3 at varpi = 28/87, Monte Carlo with {n} points: {mean:.4f} +- {se:.4f}    [preprint: 0.111391]")

# ----------------------------------------------------------------- (c) the ratio explaining the outlier of crosscheck.txt
def ratio():
    lo = [0.25271220660412846, 0.17013733166493816, 0.14307349447185858, 0.06267380207689363]
    hi = [0.25597565713018205, 0.17233443473322435, 0.14492110316901158, 0.06348315297887844]
    r = math.prod((b - a) / (a * math.log(b / a)) for a, b in zip(lo, hi))
    print(f"(c) crosscheck outlier: prod (h_i - l_i)/(l_i log(h_i/l_i)) = {r:.5f};  ratio of the two programs: {1.146926757e-07 / 1.117828879e-07:.5f}")

if __name__ == "__main__":
    appendix_A(); ratio(); L331(int(sys.argv[1]) if len(sys.argv) > 1 else 40)
