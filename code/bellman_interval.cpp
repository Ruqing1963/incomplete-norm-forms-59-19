// Independent interval-arithmetic implementation of the box certificate (same decomposition as bellman_cert6.py,
// see DECOMPOSITION_V5.md).  No empirical safety margins: every arithmetic operation is performed in round-to-nearest
// and then widened outward by one unit in the last place (which encloses the exact result, the rounding error of a
// correctly rounded IEEE-754 operation being at most half an ulp).  log is computed by a series with an explicit
// remainder bound, in interval arithmetic.  The parameter varpi is the double nearest to the decimal given on the
// command line; it is treated as an exact rational number.
//
// Build:  g++ -O2 -std=c++17 -fopenmp -ffp-contract=off bellman_interval.cpp -o bellman_interval.exe
// Run:    bellman_interval W N12 N34 NIN NM MAXLEV TOL NK1 NK2 MAXLEVA
//         bellman_interval W box mode lo0 hi0 lo1 hi1 lo2 hi2 lo3 hi3 NIN NM      (prints the three outputs of one box)
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <string>
#include <omp.h>

static const double INF = INFINITY;
static inline double U(double x) {            // next double above x
    if (x != x || x == INF) return x;
    if (x == 0.0) return 4.9406564584124654e-324;
    uint64_t b; std::memcpy(&b, &x, 8);
    if (x > 0) b++; else b--;
    std::memcpy(&x, &b, 8); return x;
}
static inline double D(double x) { return -U(-x); }

struct I {
    double lo, hi;
    I() : lo(0), hi(0) {}
    I(double a) : lo(a), hi(a) {}
    I(double a, double b) : lo(a), hi(b) {}
};
static inline I operator+(I a, I b) { return I(D(a.lo + b.lo), U(a.hi + b.hi)); }
static inline I operator-(I a, I b) { return I(D(a.lo - b.hi), U(a.hi - b.lo)); }
static inline I operator*(I a, I b) {
    double p1 = a.lo * b.lo, p2 = a.lo * b.hi, p3 = a.hi * b.lo, p4 = a.hi * b.hi;
    return I(D(std::min(std::min(p1, p2), std::min(p3, p4))), U(std::max(std::max(p1, p2), std::max(p3, p4))));
}
static inline I operator/(I a, I b) {         // b > 0 required
    double q1 = a.lo / b.lo, q2 = a.lo / b.hi, q3 = a.hi / b.lo, q4 = a.hi / b.hi;
    return I(D(std::min(std::min(q1, q2), std::min(q3, q4))), U(std::max(std::max(q1, q2), std::max(q3, q4))));
}
static inline double addU(double a, double b) { return U(a + b); }
static inline double addD(double a, double b) { return D(a + b); }
static inline double mulU(double a, double b) { return U(a * b); }   // for a, b >= 0
static inline double mulD(double a, double b) { return std::max(0.0, D(a * b)); }

static const I LN2(0x1.62e42fefa39efp-1, 0x1.62e42fefa39f0p-1);     // ln 2 = 0.693147180559945309417...
static I ilogp(double x) {                    // enclosure of log x, x > 0 a double
    int e; double m = std::frexp(x, &e);
    if (m < 0.7071067811865476) { m *= 2; e--; }
    I M(m);
    I y = (M - I(1.0)) / (M + I(1.0));
    I y2 = y * y; if (y2.lo < 0) y2.lo = 0;
    I term = y, sum = y;
    for (int k = 1; k <= 14; k++) { term = term * y2; sum = sum + term / I(2.0 * k + 1.0); }
    double ay = std::max(std::fabs(y.lo), std::fabs(y.hi));           // <= 0.1716
    double r = 4.0 * std::pow(ay, 31) / 30.0 + 1e-300;                // tail <= ay^31/(31(1-ay^2)); generous factor
    sum = sum + I(-r, r);
    return I(2.0) * sum + I((double)e) * LN2;
}
static inline I ilog(I x) { return I(ilogp(x.lo).lo, ilogp(x.hi).hi); }

// ----------------------------------------------------------------------------------------------- parameters
static double W;                 // varpi (exact double)
static I T, B1H, B2H, OMW;       // T = 1-3W, 1-2W, 1-W (= OMW)
static double B1L, B2L;          // W, 2W (exact)
static double W3UP, W3LO;        // bounds for the Buchstab function on [3, oo)
static double UMLO = 2.7632, UMHI = 2.7633, FMAX;   // bracket of the maximiser of (1+log(u-1))/u on [2,3]

static inline I fI(double u) { return (I(1.0) + ilog(I(u) - I(1.0))) / I(u); }     // (1+log(u-1))/u, u in [2,3]
static const int NTAB = 8192;
static std::vector<double> FLO, FUP;          // rigorous lower / upper bounds of f on the cells [2+i/NTAB, 2+(i+1)/NTAB]
static inline int fcell(double u) { int i = (int)((u - 2.0) * NTAB); return i < 0 ? 0 : (i >= NTAB ? NTAB - 1 : i); }
// lower / upper bound of f at the point u in [2,3]; the neighbouring cells are included to be safe against the rounding of the index
static inline double f_lo(double u) { int i = fcell(u); double v = FLO[i]; if (i > 0) v = std::min(v, FLO[i - 1]); if (i + 1 < NTAB) v = std::min(v, FLO[i + 1]); return v; }
static inline double f_up(double u) { int i = fcell(u); double v = FUP[i]; if (i > 0) v = std::max(v, FUP[i - 1]); if (i + 1 < NTAB) v = std::max(v, FUP[i + 1]); return v; }

static double sup_w(double ulo, double uhi) {
    if (ulo < 1.0) return 1.0;
    double v = 0.0;
    if (ulo <= 2.0) v = U(1.0 / ulo);
    if (ulo <= 3.0 && uhi >= 2.0) {
        double a = std::max(ulo, 2.0), b = std::min(uhi, 3.0), f;
        if (b <= UMLO - 0.001) f = f_up(b); else if (a >= UMHI + 0.001) f = f_up(a); else f = FMAX;
        v = std::max(v, f);
    }
    if (uhi >= 3.0) v = std::max(v, W3UP);
    return v;
}
static double inf_w(double ulo, double uhi) {
    if (ulo < 1.0) return 0.0;
    double v = 1e9;
    if (ulo <= 2.0) v = std::min(v, D(1.0 / std::min(uhi, 2.0)));
    if (ulo <= 3.0 && uhi >= 2.0) {
        double a = std::max(ulo, 2.0), b = std::min(uhi, 3.0);
        v = std::min(v, std::min(f_lo(a), f_lo(b)));
    }
    if (uhi >= 3.0) v = std::min(v, W3LO);
    return std::max(v, 0.0);
}

static bool prove_constants(double &mn, double &mx) {
    // (i) h(u) = u/(u-1) - 1 - log(u-1) is decreasing; h(UMLO) > 0 > h(UMHI) gives the bracket of the maximiser.
    I h1 = I(UMLO) / (I(UMLO) - I(1.0)) - I(1.0) - ilog(I(UMLO) - I(1.0));
    I h2 = I(UMHI) / (I(UMHI) - I(1.0)) - I(1.0) - ilog(I(UMHI) - I(1.0));
    if (!(h1.lo > 0 && h2.hi < 0)) return false;
    FMAX = ((I(1.0) + ilog(I(UMHI) - I(1.0))) / I(UMLO)).hi;          // >= max of f on [UMLO, UMHI], hence on [2,3]
    FLO.resize(NTAB); FUP.resize(NTAB);
    for (int i = 0; i < NTAB; i++) {              // f is increasing on [2,u*] and decreasing on [u*,3]: extrema of a cell at its endpoints or at u*
        double a = 2.0 + (double)i / NTAB, b = 2.0 + (double)(i + 1) / NTAB;   // exact (multiples of 2^-13)
        FLO[i] = std::min(fI(a).lo, fI(b).lo);
        FUP[i] = (b < UMLO || a > UMHI) ? std::max(fI(a).hi, fI(b).hi) : FMAX;
    }
    // (ii) enclosures on [3,4] and [4,5] from (u w)' = w(u-1)
    const int n = 50000;
    std::vector<double> s(n + 1), lo(n), up(n);
    for (int j = 0; j <= n; j++) s[j] = 2.0 + (double)j / n;
    s[0] = 2.0; s[n] = 3.0;
    for (int j = 0; j < n; j++) {
        lo[j] = std::min(fI(s[j]).lo, fI(s[j + 1]).lo);
        up[j] = (s[j + 1] < UMLO || s[j] > UMHI) ? std::max(fI(s[j]).hi, fI(s[j + 1]).hi) : FMAX;
    }
    I w3 = (I(1.0) + LN2) / I(3.0);
    mn = 1e9; mx = 0;
    std::vector<double> lo2(n), up2(n);
    for (int stage = 0; stage < 2; stage++) {
        // u in [base + s_m - 2, base + s_{m+1} - 2];  u w(u) = c + int_{base-1}^{u-1} w,  c = base * w(base)
        double base = 3.0 + stage;
        I c = I(3.0) * w3;
        const std::vector<double> &L = stage == 0 ? lo : lo2, &H = stage == 0 ? up : up2;
        if (stage == 1) { I tot(0.0); for (int j = 0; j < n; j++) tot = tot + I(lo[j], up[j]) * (I(s[j + 1]) - I(s[j])); c = c + tot; }
        std::vector<double> nl(n), nu(n);
        I P(0.0);                                   // enclosure of the integral over the first m cells
        for (int m = 0; m < n; m++) {
            I wj = I(s[m + 1]) - I(s[m]);
            I Pn = P + I(L[m], H[m]) * wj;
            I ulo = I(base - 2.0) + I(s[m]), uhi = I(base - 2.0) + I(s[m + 1]);
            nl[m] = ((c + I(P.lo)) / I(uhi.hi)).lo;
            nu[m] = ((c + I(Pn.hi)) / I(ulo.lo)).hi;
            mn = std::min(mn, nl[m]); mx = std::max(mx, nu[m]);
            P = Pn;
        }
        if (stage == 0) { lo2 = nl; up2 = nu; }
    }
    return true;
}

// ----------------------------------------------------------------------------------------------- geometry
static I frac_le(const double *c, I d, const double *lo, const double *hi) {
    I m(0.0), tot(0.0), om[4]; int k = 0;
    for (int i = 0; i < 4; i++) if (c[i] != 0.0) {
        I a = I(c[i]) * I(lo[i]), b = I(c[i]) * I(hi[i]);
        I mnv = c[i] > 0 ? a : b;
        I w = c[i] > 0 ? (b - a) : (a - b);
        if (w.lo < 0) w.lo = 0;
        m = m + mnv; om[k++] = w; tot = tot + w;
    }
    I z = d - m;
    if (k == 0) { if (z.lo >= 0) return I(1.0); if (z.hi < 0) return I(0.0); return I(0.0, 1.0); }
    if (z.lo >= tot.hi) return I(1.0);
    if (z.hi <= 0.0) return I(0.0);
    I acc(0.0);
    for (int mask = 0; mask < (1 << k); mask++) {
        I sv = z; int sg = 1;
        for (int i = 0; i < k; i++) if ((mask >> i) & 1) { sv = sv - om[i]; sg = -sg; }
        if (sv.hi <= 0) continue;
        I sp(std::max(sv.lo, 0.0), sv.hi), pw = sp;
        for (int j = 1; j < k; j++) { pw = pw * sp; if (pw.lo < 0) pw.lo = 0; }
        acc = sg > 0 ? acc + pw : acc - pw;
    }
    I prod = om[0]; double fact = 1;
    for (int i = 1; i < k; i++) prod = prod * om[i];
    for (int i = 2; i <= k; i++) fact *= i;
    if (prod.lo <= 0) return I(0.0, 1.0);
    I f = acc / (I(fact) * prod);
    double a = std::min(1.0, std::max(0.0, f.lo)), b = std::min(1.0, std::max(0.0, f.hi));
    return I(a, std::max(a, b));
}
// upper bound for the fraction of the box where off + c.x lies in neither band
static double keepU(const double *c, double off, const double *lo, const double *hi) {
    double l1 = frac_le(c, I(B1H.lo) - I(off), lo, hi).lo - frac_le(c, I(B1L) - I(off), lo, hi).hi;
    double l2 = frac_le(c, I(B2H.lo) - I(off), lo, hi).lo - frac_le(c, I(B2L) - I(off), lo, hi).hi;
    l1 = std::max(0.0, D(l1)); l2 = std::max(0.0, D(l2));
    double f = U(U(1.0 - l1) - l2);
    return std::min(1.0, std::max(0.0, f));
}
static inline void rng(const double *c, double off, const double *lo, const double *hi, double &a, double &b) {
    I s(off);
    for (int i = 0; i < 4; i++) if (c[i] != 0.0) {
        I x = I(c[i]) * I(lo[i]), y = I(c[i]) * I(hi[i]);
        s = s + I(std::min(x.lo, y.lo), std::max(x.hi, y.hi));
    }
    a = s.lo; b = s.hi;
}
static inline bool inband(double l, double h) {           // l, h: rigorous lower / upper bounds of the quantity
    return (l >= B1L && h <= B1H.lo) || (l >= B2L && h <= B2H.lo);
}

static double Fstar_up(double Rlo, double Rhi, double alo, double ahi, const double *Slo, const double *Shi, int nS,
                       const std::vector<double> &GAM) {
    double base;
    if (Rlo <= 0.0) return U(1.0 / alo);
    if (U(Rhi / alo) <= 2.0) base = U(1.0 / Rlo);
    else base = U(sup_w(D(Rlo / ahi), U(Rhi / alo)) / alo);
    double acc = 0.0, halfR = D(0.5 * Rlo);
    for (size_t k = 0; k + 1 < GAM.size(); k++) {
        double g0 = GAM[k], g1 = GAM[k + 1];
        if (g0 < ahi) continue;
        if (g1 > halfR) break;
        bool bad = false;
        for (int j = 0; j < nS; j++) if (inband(addD(Slo[j], g0), addU(Shi[j], g1))) { bad = true; break; }
        if (bad) {
            double w = inf_w(D(D(Rlo - g1) / g1), U(U(Rhi - g0) / g0));
            double term = mulD(mulD(D(g1 - g0), w), D(1.0 / U(g1 * g1)));
            acc = std::max(acc, D(acc + term));
        }
    }
    return std::max(U(base - acc), 0.0);
}
static inline double g6v(double a) { return ((ilog(I(a) / T) - I(1.0)) / T + I(1.0) / I(a)).hi; }
static inline double logU(double x1, double x0) { return ilog(I(x1) / I(x0)).hi; }


static double six_forward(const double *hi, const double *Slo, const double *Shi, const std::vector<double> &E,
                          const std::vector<double> &GAM2, const std::vector<double> &hE) {
    double C[64], Dd[64];
    double s4lo = Slo[15], s4hi = Shi[15], tot = 0.0;
    int n5 = (int)E.size() - 1;
    for (int a = 0; a < n5; a++) {
        double x0 = E[a], x1 = E[a + 1];
        if (x0 > hi[3] || D(s4lo + 2 * x0) > 1.0) break;
        bool ok5 = true;
        for (int j = 0; j < 16; j++) if (inband(addD(Slo[j], x0), addU(Shi[j], x1))) { ok5 = false; break; }
        if (!ok5) continue;
        double h5 = hE[a];
        for (int b = 0; b <= a; b++) {
            double y0 = E[b], y1 = E[b + 1];
            if (D(D(s4lo + x0) + 2 * y0) > 1.0) break;
            bool ok = true;
            for (int j = 0; j < 16; j++)
                if (inband(addD(Slo[j], y0), addU(Shi[j], y1)) || inband(addD(addD(Slo[j], x0), y0), addU(addU(Shi[j], x1), y1))) { ok = false; break; }
            if (!ok) continue;
            double Rlo = (I(1.0) - I(s4hi) - I(x1) - I(y1)).lo, Rhi = (I(1.0) - I(s4lo) - I(x0) - I(y0)).hi, val;
            if (Rlo > 2.0 * y1) {
                int k = 0;
                for (int j = 0; j < 16; j++) {
                    C[k] = Slo[j]; Dd[k] = Shi[j]; k++;
                    C[k] = addD(Slo[j], x0); Dd[k] = addU(Shi[j], x1); k++;
                    C[k] = addD(Slo[j], y0); Dd[k] = addU(Shi[j], y1); k++;
                    C[k] = addD(addD(Slo[j], x0), y0); Dd[k] = addU(addU(Shi[j], x1), y1); k++;
                }
                val = Fstar_up(Rlo, Rhi, y0, y1, C, Dd, 64, GAM2);
            } else val = U(sup_w(Rlo > 0 ? D(Rlo / y1) : 0.0, U(Rhi / y0)) / y0);
            if (U(U(s4hi + x1) + 2.0 * y1) <= OMW.lo) val = std::min(val, g6v(y1));
            tot = U(tot + mulU(mulU(h5, hE[b]), val));
        }
    }
    return tot;
}
static double six_rev(double g1lo, double g1hi, double t4hi, const double *Slo, const double *Shi,
                      const std::vector<double> &E, const std::vector<double> &GAM2, double dhi, const std::vector<double> &hE) {
    double C[64], Dd[64], tot = 0.0;
    int n5 = (int)E.size() - 1;
    for (int a = 0; a < n5; a++) {
        double x0 = E[a], x1 = E[a + 1];
        if (x0 > t4hi || 2 * x0 > g1hi) break;
        bool ok5 = true;
        for (int j = 0; j < 16; j++) if (inband(addD(Slo[j], x0), addU(Shi[j], x1))) { ok5 = false; break; }
        if (!ok5) continue;
        double h5 = hE[a];
        for (int b = 0; b <= a; b++) {
            double y0 = E[b], y1 = E[b + 1];
            if (D(x0 + 2 * y0) > g1hi) break;
            bool ok = true;
            for (int j = 0; j < 16; j++)
                if (inband(addD(Slo[j], y0), addU(Shi[j], y1)) || inband(addD(addD(Slo[j], x0), y0), addU(addU(Shi[j], x1), y1))) { ok = false; break; }
            if (!ok) continue;
            double Rlo = (I(g1lo) - I(x1) - I(y1)).lo, Rhi = (I(g1hi) - I(x0) - I(y0)).hi, val;
            if (Rlo > 2.0 * y1) {
                int k = 0;
                for (int j = 0; j < 16; j++) {
                    C[k] = Slo[j]; Dd[k] = Shi[j]; k++;
                    C[k] = addD(Slo[j], x0); Dd[k] = addU(Shi[j], x1); k++;
                    C[k] = addD(Slo[j], y0); Dd[k] = addU(Shi[j], y1); k++;
                    C[k] = addD(addD(Slo[j], x0), y0); Dd[k] = addU(addU(Shi[j], x1), y1); k++;
                }
                val = Fstar_up(Rlo, Rhi, y0, y1, C, Dd, 64, GAM2);
            } else val = U(sup_w(Rlo > 0 ? D(Rlo / y1) : 0.0, U(Rhi / y0)) / y0);
            if (U(U(dhi + x1) + 2.0 * y1) <= OMW.lo) val = std::min(val, g6v(y1));
            tot = U(tot + mulU(mulU(h5, hE[b]), val));
        }
    }
    return tot;
}
static double mid_rev(const double *lo, const double *hi, double s4lo, double s4hi, const std::vector<double> &EM,
                      const std::vector<double> &GAM2, const std::vector<double> &hE) {
    double Plo[8], Phi[8], Clo[64], Chi[64], Dlo[64], Dhi[64];
    for (int m = 0; m < 8; m++) {
        I s(0.0);
        for (int q = 0; q < 3; q++) if ((m >> q) & 1) s = s + I(lo[q + 1], hi[q + 1]);
        Plo[m] = s.lo; Phi[m] = s.hi;
    }
    int nm = (int)EM.size() - 1; double tot = 0.0;
    double oms_lo = (I(1.0) - I(s4hi)).lo, oms_hi = (I(1.0) - I(s4lo)).hi;      // 1 - s4
    for (int a5 = 0; a5 < nm; a5++) {
        double x0 = EM[a5], x1 = EM[a5 + 1];
        if (x0 > hi[3] || D(s4lo + 2 * x0) > 1.0) break;
        bool dead = false;
        for (int m = 0; m < 8; m++)
            if (inband(addD(Plo[m], x0), addU(Phi[m], x1)) || inband(addD(addD(Plo[m], lo[0]), x0), addU(addU(Phi[m], hi[0]), x1))) { dead = true; break; }
        if (dead) continue;
        double gamlo = (I(1.0) - I(s4hi) - I(x1)).lo, gamhi = (I(1.0) - I(s4lo) - I(x0)).hi;
        if (gamhi < x0) continue;
        double h5 = hE[a5];
        for (int a6 = 0; a6 < nm; a6++) {
            double y0 = EM[a6], y1 = EM[a6 + 1];
            if (2 * y0 > hi[0]) break;
            double g1lo = D(lo[0] - y1), g1hi = U(hi[0] - y0);
            dead = false; int n1 = 0, n2 = 0;
            for (int bt = 0; bt < 4; bt++) {
                double bl, bh;
                if (bt == 0) { bl = 0; bh = 0; } else if (bt == 1) { bl = gamlo; bh = gamhi; } else if (bt == 2) { bl = x0; bh = x1; } else { bl = oms_lo; bh = oms_hi; }
                for (int u6 = 0; u6 < 2; u6++) {
                    double cl = u6 ? addD(bl, y0) : bl, ch = u6 ? addU(bh, y1) : bh;
                    for (int m = 0; m < 8; m++) {
                        double l = m ? addD(cl, Plo[m]) : cl, h = m ? addU(ch, Phi[m]) : ch;
                        if ((bt > 0 || u6 > 0 || m > 0) && inband(l, h)) dead = true;
                        Dlo[n2] = l; Dhi[n2] = h; n2++;
                    }
                }
            }
            if (dead) continue;
            for (int bt = 0; bt < 4; bt++) {
                double bl, bh;
                if (bt == 0) { bl = 0; bh = 0; } else if (bt == 1) { bl = g1lo; bh = g1hi; } else if (bt == 2) { bl = y0; bh = y1; } else { bl = lo[0]; bh = hi[0]; }
                for (int u5 = 0; u5 < 2; u5++) {
                    double cl = u5 ? addD(bl, x0) : bl, ch = u5 ? addU(bh, x1) : bh;
                    for (int m = 0; m < 8; m++) { Clo[n1] = m ? addD(cl, Plo[m]) : cl; Chi[n1] = m ? addU(ch, Phi[m]) : ch; n1++; }
                }
            }
            double Fg = Fstar_up(gamlo, gamhi, x0, x1, Clo, Chi, 64, GAM2);
            double F1 = Fstar_up(g1lo, g1hi, y0, y1, Dlo, Dhi, 64, GAM2);
            tot = U(tot + mulU(mulU(mulU(h5, hE[a6]), Fg), F1));
        }
    }
    return mulU(hi[0], tot);
}

static double Lval(double frU, double F4, double six, I fdeep, double mid, double fmidU, double mlowL) {
    double best = mulU(frU, F4);
    bool useS = six < F4 && fdeep.hi > 0.0, useM = mid < F4 && fmidU > 0.0;
    if (!(useS || useM)) return best;
    double v = 0.0, excl = 0.0;
    if (useS) { v = U(v + mulU(std::min(frU, fdeep.hi), six)); excl = fdeep.lo; }
    if (useM) { v = U(v + mulU(std::min(frU, fmidU), mid)); excl = D(excl + mlowL); }
    double rest = std::min(1.0, std::max(0.0, U(1.0 - excl)));
    v = U(v + mulU(std::min(frU, rest), F4));
    return std::min(best, v);
}

struct Grids { std::vector<double> E56, EM, GAM, GAM2, h56, hM; };
static const double CV[12][4] = {{1, 2, 0, 0}, {1, 1, 0, 0}, {-1, 1, 0, 0}, {1, 0, 0, 0}, {1, 1, 1, 0}, {1, 1, 2, 0}, {1, 1, 1, 2},
                                 {0, -1, 1, 0}, {0, 0, -1, 1}, {-1, 0, 0, 2}, {0, 1, 0, 0}, {1, 1, 1, 1}};
static double SUB[16][4], RC[16][4], ROFF[16], GC[16][4];

// out[0] = class A forward, out[1] = class K forward, out[2] = class K reversal; returns "cut by a boundary"
static bool box_eval(int mode, const double *lo, const double *hi, const Grids &G, double *out) {
    out[0] = out[1] = out[2] = 0.0;
    const double *cA = CV[0], *c12 = CV[1], *cord = CV[2], *c1 = CV[3], *c123 = CV[4], *c1223 = CV[5], *c12324 = CV[6],
                 *c32 = CV[7], *c43 = CV[8], *c41 = CV[9], *c1234 = CV[11];
    if (lo[1] > hi[0] || lo[2] > hi[1] || D(lo[0] + 2 * lo[1]) > 1.0 || D(D(lo[0] + lo[1]) + 2 * lo[2]) > 1.0) return false;
    bool cut = false;
    double vol = mulU(mulU(mulU(U(hi[0] - lo[0]), U(hi[1] - lo[1])), U(hi[2] - lo[2])), U(hi[3] - lo[3]));
    I fA = frac_le(cA, OMW, lo, hi), f12 = frac_le(c12, OMW, lo, hi), ft1le = frac_le(c1, B1H, lo, hi), f3 = frac_le(c123, OMW, lo, hi);
    double fKcU = std::min(std::min(U(1.0 - fA.lo), f12.hi), U(1.0 - ft1le.lo));
    fKcU = std::min(1.0, std::max(0.0, fKcU));
    double fbase = std::min(std::min(frac_le(cord, I(0.0), lo, hi).hi, frac_le(cA, I(1.0), lo, hi).hi),
                            std::min(frac_le(c32, I(0.0), lo, hi).hi, frac_le(c1223, I(1.0), lo, hi).hi));
    double Slo[16], Shi[16], S2lo[16], S2hi[16], P8lo[8], P8hi[8];
    // ---------------- forward
    if (fbase > 0.0 && lo[3] <= hi[2] && D(D(D(lo[0] + lo[1]) + lo[2]) + 2 * lo[3]) <= 1.0 &&
        ((mode == 0 && fA.hi > 0.0) || (mode == 1 && fKcU > 0.0 && f3.hi > 0.0))) {
        bool dead = false;
        for (int j = 0; j < 16; j++) {
            rng(SUB[j], 0.0, lo, hi, Slo[j], Shi[j]);
            if (j > 0 && inband(Slo[j], Shi[j])) { dead = true; break; }
        }
        if (!dead) {
            double fr = std::min(std::min(fbase, frac_le(c43, I(0.0), lo, hi).hi), frac_le(c12324, I(1.0), lo, hi).hi);
            for (int j = 1; j < 16 && fr > 0.0; j++) fr = std::min(fr, keepU(SUB[j], 0.0, lo, hi));
            if (fr > 0.0) {
                if (fr < 0.999) cut = true;
                double s4lo = Slo[15], s4hi = Shi[15];
                double F4 = Fstar_up((I(1.0) - I(s4hi)).lo, (I(1.0) - I(s4lo)).hi, lo[3], hi[3], Slo, Shi, 16, G.GAM);
                I fdeep = frac_le(c12324, OMW, lo, hi), fs4 = frac_le(c1234, OMW, lo, hi);
                double six = 1e300, mid = 1e300;
                if (fdeep.hi > 0.0) { six = six_forward(hi, Slo, Shi, G.E56, G.GAM2, G.h56); if (fdeep.lo < 1.0) cut = true; }
                double fmidU = std::min(std::min(fs4.hi, U(1.0 - fdeep.lo)), U(1.0 - ft1le.lo));
                fmidU = std::min(1.0, std::max(0.0, fmidU));
                double mlowL = std::max(0.0, D(D(fs4.lo - fdeep.hi) - ft1le.hi));
                if (fs4.lo == 1.0 && fdeep.hi == 0.0 && ft1le.hi == 0.0) mlowL = 1.0;     // exact case: the whole box is in the middle zone
                if (fmidU > 0.0 && F4 > 0.0) { mid = mid_rev(lo, hi, s4lo, s4hi, G.EM, G.GAM2, G.hM); if (mlowL < fmidU) cut = true; }
                double dens = U(vol / mulD(mulD(mulD(lo[0], lo[1]), lo[2]), lo[3]));
                bool zonecert = (fdeep.hi == 0.0 || fdeep.lo == 1.0) && (fmidU == 0.0 || mlowL >= 1.0);
                double logvol = mulU(mulU(mulU(logU(hi[0], lo[0]), logU(hi[1], lo[1])), logU(hi[2], lo[2])), logU(hi[3], lo[3]));
                if (mode == 0 && fA.hi > 0.0) {
                    double v = mulU(Lval(std::min(fr, fA.hi), F4, six, fdeep, mid, fmidU, mlowL), dens);
                    if (zonecert) v = std::min(v, mulU(Lval(1.0, F4, six, fdeep, mid, fmidU, mlowL), logvol));
                    out[0] = v; if (fA.lo < 1.0) cut = true;
                }
                double fk = std::min(fKcU, f3.hi);
                if (mode == 1 && fk > 0.0) {
                    double v = mulU(Lval(std::min(fr, fk), F4, six, fdeep, mid, fmidU, mlowL), dens);
                    if (zonecert) v = std::min(v, mulU(Lval(1.0, F4, six, fdeep, mid, fmidU, mlowL), logvol));
                    out[1] = v; if (fk < 1.0) cut = true;
                }
            }
        }
    }
    // ---------------- reversal
    double f3c = std::min(1.0, std::max(0.0, U(1.0 - f3.lo)));          // fraction with t1+t2+t3 >= 1-W
    if (mode == 1 && fbase > 0.0 && fKcU > 0.0 && f3c > 0.0 && 2 * lo[3] <= hi[0]) {
        bool dead = false;
        for (int j = 0; j < 16; j++) {
            rng(RC[j], ROFF[j], lo, hi, Slo[j], Shi[j]);
            if (j > 0 && inband(Slo[j], Shi[j])) { dead = true; break; }
        }
        if (!dead) {
            double fr = std::min(std::min(fbase, fKcU), std::min(f3c, frac_le(c41, I(0.0), lo, hi).hi));
            for (int j = 1; j < 16 && fr > 0.0; j++) fr = std::min(fr, keepU(RC[j], ROFF[j], lo, hi));
            if (fr > 0.0) {
                if (fr < 0.999) cut = true;
                for (int j = 0; j < 16; j++) rng(GC[j], 0.0, lo, hi, S2lo[j], S2hi[j]);
                double clo = (I(1.0) - I(hi[0]) - I(hi[1]) - I(hi[2])).lo, chi = (I(1.0) - I(lo[0]) - I(lo[1]) - I(lo[2])).hi;
                double g1lo = D(lo[0] - hi[3]), g1hi = U(hi[0] - lo[3]);
                double Fc = Fstar_up(clo, chi, lo[2], hi[2], S2lo, S2hi, 16, G.GAM);
                double Fg = Fstar_up(g1lo, g1hi, lo[3], hi[3], Slo, Shi, 16, G.GAM);
                double prodv = mulU(Fc, Fg), L = mulU(fr, prodv), sixv = 1e300;
                I fdec = frac_le(c41, I(0.0) - I(W), lo, hi);
                if (fdec.hi > 0.0 && prodv > 0.0) {
                    for (int m = 0; m < 8; m++) {
                        I s(0.0);
                        for (int q = 0; q < 3; q++) if ((m >> q) & 1) s = s + I(lo[q + 1], hi[q + 1]);
                        P8lo[m] = s.lo; P8hi[m] = s.hi;
                    }
                    double Fc6 = Fstar_up(clo, chi, lo[2], hi[2], P8lo, P8hi, 8, G.GAM);
                    sixv = mulU(Fc6, six_rev(g1lo, g1hi, hi[3], Slo, Shi, G.E56, G.GAM2, U(U(1.0 - lo[0]) + hi[3]), G.h56));
                    if (sixv < prodv) {
                        double rest = std::min(1.0, std::max(0.0, U(1.0 - fdec.lo)));
                        L = std::min(L, U(mulU(std::min(fr, fdec.hi), sixv) + mulU(std::min(fr, rest), prodv)));
                    }
                    if (fdec.lo < 1.0) cut = true;
                }
                double o2 = U(mulU(L, vol) / mulD(mulD(lo[1], lo[2]), lo[3]));
                if (fdec.hi == 0.0 || fdec.lo == 1.0) {
                    double Lfull = prodv;
                    if (fdec.lo == 1.0 && sixv < prodv) Lfull = sixv;
                    double lv = mulU(mulU(mulU(U(hi[0] - lo[0]), logU(hi[1], lo[1])), logU(hi[2], lo[2])), logU(hi[3], lo[3]));
                    o2 = std::min(o2, mulU(Lfull, lv));
                }
                out[2] = o2;
            }
        }
    }
    return cut;
}

static std::vector<double> lg(double a, double b, int n) {      // geometric grid with e[0] = a, e[n] = b exactly
    std::vector<double> e(n + 1);
    double la = std::log(a), lb = std::log(b);
    for (int i = 0; i <= n; i++) e[i] = std::exp(la + (lb - la) * i / n);
    e[0] = a; e[n] = b;
    for (int i = 0; i < n; i++) if (!(e[i] < e[i + 1])) { std::fprintf(stderr, "grid not increasing\n"); std::exit(1); }
    return e;
}

struct Res { double A, Kmin, Kstop, Kdec, nbox; };
static Res run(int mode, const std::vector<double> &E1, const std::vector<double> &E2, const std::vector<double> &E3,
               const std::vector<double> &E4, const Grids &G, int MAXLEV, double TOL) {
    int n1 = (int)E1.size() - 1, n2 = (int)E2.size() - 1, n3 = (int)E3.size() - 1, n4 = (int)E4.size() - 1;
    std::vector<double> oA(n1, 0.0), oKmin(n1, 0.0), oKstop(n1, 0.0), oKdec(n1, 0.0), nb(n1, 0.0);
    const double *cA = CV[0], *c12 = CV[1], *cord = CV[2], *c1 = CV[3];
    #pragma omp parallel for schedule(dynamic, 1)
    for (int i1 = 0; i1 < n1; i1++) {
        const int CAP = 16 * (MAXLEV + 2) + 8;
        std::vector<double> slo(CAP * 4), shi(CAP * 4); std::vector<int> slev(CAP);
        double l2[4], h2[4], lo[4], hi[4], o[3], S4lo[4], S4hi[4];
        for (int i2 = 0; i2 < n2; i2++) {
            if (E2[i2] > E1[i1 + 1] || D(E1[i1] + 2 * E2[i2]) > 1.0) break;
            l2[0] = E1[i1]; h2[0] = E1[i1 + 1]; l2[1] = E2[i2]; h2[1] = E2[i2 + 1]; l2[2] = 0; h2[2] = 1; l2[3] = 0; h2[3] = 1;
            double fb = std::min(std::min(frac_le(cord, I(0.0), l2, h2).hi, frac_le(cA, I(1.0), l2, h2).hi),
                                 std::min(std::min(keepU(c1, 0.0, l2, h2), keepU(CV[10], 0.0, l2, h2)), keepU(c12, 0.0, l2, h2)));
            if (fb <= 0.0) continue;
            I fA2 = frac_le(cA, OMW, l2, h2);
            double fK = std::min(std::min(fb, U(1.0 - fA2.lo)), std::min(frac_le(c12, OMW, l2, h2).hi, U(1.0 - frac_le(c1, B1H, l2, h2).lo)));
            fK = std::min(1.0, std::max(0.0, fK));
            if (h2[0] < B1H.lo) fK = 0.0;
            if (mode == 1 && fK <= 0.0) continue;
            if (mode == 0 && fA2.hi <= 0.0) continue;
            double rlo = (I(1.0) - I(h2[0]) - I(h2[1])).lo, rhi = (I(1.0) - I(l2[0]) - I(l2[1])).hi;
            S4lo[0] = 0; S4hi[0] = 0; S4lo[1] = l2[0]; S4hi[1] = h2[0]; S4lo[2] = l2[1]; S4hi[2] = h2[1]; S4lo[3] = D(l2[0] + l2[1]); S4hi[3] = U(h2[0] + h2[1]);
            double dens2 = U(Fstar_up(rlo, rhi, l2[1], h2[1], S4lo, S4hi, 4, G.GAM) / mulD(l2[0], l2[1]));
            double UK_stop = mode == 1 ? mulU(mulU(fK, dens2), mulU(U(h2[0] - l2[0]), U(h2[1] - l2[1]))) : 0.0;
            double UA = 0.0, UKf = 0.0, UKr = 0.0;
            for (int i3 = 0; i3 < n3; i3++) {
                if (E3[i3] > h2[1] || D(D(l2[0] + l2[1]) + 2 * E3[i3]) > 1.0) break;
                for (int i4 = 0; i4 < n4; i4++) {
                    if (E4[i4] > std::max(E3[i3 + 1], 0.5 * h2[0])) break;
                    int sp = 0;
                    slo[0] = l2[0]; shi[0] = h2[0]; slo[1] = l2[1]; shi[1] = h2[1]; slo[2] = E3[i3]; shi[2] = E3[i3 + 1]; slo[3] = E4[i4]; shi[3] = E4[i4 + 1];
                    slev[0] = 0; sp = 1;
                    while (sp > 0) {
                        sp--;
                        for (int q = 0; q < 4; q++) { lo[q] = slo[sp * 4 + q]; hi[q] = shi[sp * 4 + q]; }
                        int lev = slev[sp];
                        bool cut = box_eval(mode, lo, hi, G, o);
                        nb[i1] += 1;
                        if (cut && lev < MAXLEV && (o[0] + o[1] + o[2]) > TOL) {
                            for (int ch = 0; ch < 16; ch++) {
                                for (int q = 0; q < 4; q++) {
                                    double mdl = std::sqrt(lo[q] * hi[q]);
                                    if (!(mdl > lo[q] && mdl < hi[q])) mdl = 0.5 * (lo[q] + hi[q]);
                                    if ((ch >> q) & 1) { slo[sp * 4 + q] = mdl; shi[sp * 4 + q] = hi[q]; }
                                    else { slo[sp * 4 + q] = lo[q]; shi[sp * 4 + q] = mdl; }
                                }
                                slev[sp] = lev + 1; sp++;
                            }
                        } else { UA = U(UA + o[0]); UKf = U(UKf + o[1]); UKr = U(UKr + o[2]); }
                    }
                }
            }
            double dec = U(UKf + UKr);
            oA[i1] = U(oA[i1] + UA); oKstop[i1] = U(oKstop[i1] + UK_stop); oKdec[i1] = U(oKdec[i1] + dec);
            oKmin[i1] = U(oKmin[i1] + std::min(UK_stop, dec));
        }
    }
    Res r = {0, 0, 0, 0, 0};
    for (int i = 0; i < n1; i++) { r.A = U(r.A + oA[i]); r.Kmin = U(r.Kmin + oKmin[i]); r.Kstop = U(r.Kstop + oKstop[i]); r.Kdec = U(r.Kdec + oKdec[i]); r.nbox += nb[i]; }
    return r;
}

static double runJ1(const std::vector<double> &E) {
    int n = (int)E.size() - 1;
    std::vector<double> out(n, 0.0);
    const double *cA = CV[0], *c12 = CV[1], *cord = CV[2], *c1 = CV[3];
    #pragma omp parallel for schedule(dynamic, 8)
    for (int i1 = 0; i1 < n; i1++) {
        double lo[4] = {E[i1], 0, 0, 0}, hi[4] = {E[i1 + 1], 0, 1, 1};
        for (int i2 = 0; i2 < n; i2++) {
            lo[1] = E[i2]; hi[1] = E[i2 + 1];
            if (lo[1] > hi[0] || D(lo[0] + 2 * lo[1]) > 1.0) break;
            double fb = std::min(std::min(frac_le(cord, I(0.0), lo, hi).hi, frac_le(cA, I(1.0), lo, hi).hi),
                                 std::min(std::min(keepU(c1, 0.0, lo, hi), keepU(CV[10], 0.0, lo, hi)), keepU(c12, 0.0, lo, hi)));
            if (fb <= 0.0) continue;
            I fA = frac_le(cA, OMW, lo, hi), f12 = frac_le(c12, OMW, lo, hi), fW = frac_le(c1, I(W), lo, hi);
            double fJ1 = std::min(fb, U(std::min(fW.hi, U(1.0 - fA.lo)) + U(1.0 - f12.lo)));
            fJ1 = std::min(1.0, std::max(0.0, fJ1));
            double rlo = (I(1.0) - I(hi[0]) - I(hi[1])).lo, rhi = (I(1.0) - I(lo[0]) - I(lo[1])).hi;
            double sw = rlo > 0 ? sup_w(D(rlo / hi[1]), U(rhi / lo[1])) : 1.0;
            double dens2 = U(sw / mulD(mulD(lo[0], lo[1]), lo[1]));
            out[i1] = U(out[i1] + mulU(mulU(fJ1, dens2), mulU(U(hi[0] - lo[0]), U(hi[1] - lo[1]))));
        }
    }
    double s = 0; for (int i = 0; i < n; i++) s = U(s + out[i]);
    return s;
}

int main(int argc, char **argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: see header\n"); return 1; }
    W = std::atof(argv[1]);
    T = I(1.0) - I(3.0) * I(W); B1L = W; B2L = 2.0 * W; B1H = I(1.0) - I(2.0 * W); OMW = I(1.0) - I(W); B2H = OMW;
    double mn, mx;
    if (!prove_constants(mn, mx)) { std::fprintf(stderr, "bracket of the maximiser not verified\n"); return 1; }
    W3LO = 0.5607; W3UP = 0.56445;
    if (!(mn >= W3LO && mx <= W3UP)) { std::fprintf(stderr, "Buchstab constants not verified: %.9f %.9f\n", mn, mx); return 1; }
    for (int m = 0; m < 16; m++) {
        static const double blk[4][5] = {{1, -1, -1, -1, 0}, {0, 0, 1, 0, 0}, {0, 0, 0, 1, 0}, {0, 0, 0, 0, 1}};
        static const double gbl[4][4] = {{1, 0, 0, -1}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}};
        ROFF[m] = 0;
        for (int q = 0; q < 4; q++) { SUB[m][q] = (m >> q) & 1; RC[m][q] = 0; GC[m][q] = 0; }
        for (int i = 0; i < 4; i++) if ((m >> i) & 1) { ROFF[m] += blk[i][0]; for (int q = 0; q < 4; q++) { RC[m][q] += blk[i][q + 1]; GC[m][q] += gbl[i][q]; } }
    }
    Grids G;
    if (std::string(argv[2]) == "box") {
        int mode = std::atoi(argv[3]); double lo[4], hi[4], o[3];
        for (int q = 0; q < 4; q++) { lo[q] = std::atof(argv[4 + 2 * q]); hi[q] = std::atof(argv[5 + 2 * q]); }
        int NIN = std::atoi(argv[12]), NM = std::atoi(argv[13]);
        G.E56 = lg(T.lo, 0.25, NIN); G.EM = lg(T.lo, 0.25, NM);
    G.h56.resize(G.E56.size() - 1); G.hM.resize(G.EM.size() - 1);
    for (size_t i = 0; i + 1 < G.E56.size(); i++) G.h56[i] = logU(G.E56[i + 1], G.E56[i]);
    for (size_t i = 0; i + 1 < G.EM.size(); i++) G.hM[i] = logU(G.EM[i + 1], G.EM[i]);
        G.GAM.resize(257); G.GAM2.resize(97);
        for (int i = 0; i <= 256; i++) G.GAM[i] = T.hi + (0.5 - T.hi) * i / 256;
        for (int i = 0; i <= 96; i++) G.GAM2[i] = T.hi + (0.5 - T.hi) * i / 96;
        bool cut = box_eval(mode, lo, hi, G, o);
        std::printf("%.12e %.12e %.12e %d\n", o[0], o[1], o[2], (int)cut);
        return 0;
    }
    int N12 = std::atoi(argv[2]), N34 = std::atoi(argv[3]), NIN = std::atoi(argv[4]), NM = std::atoi(argv[5]), MAXLEV = std::atoi(argv[6]);
    double TOL = std::atof(argv[7]); int NK1 = std::atoi(argv[8]), NK2 = std::atoi(argv[9]), MAXLEVA = std::atoi(argv[10]);
    int NJ = argc > 11 ? std::atoi(argv[11]) : 4000;
    G.E56 = lg(T.lo, 0.25, NIN); G.EM = lg(T.lo, 0.25, NM);
    G.h56.resize(G.E56.size() - 1); G.hM.resize(G.EM.size() - 1);
    for (size_t i = 0; i + 1 < G.E56.size(); i++) G.h56[i] = logU(G.E56[i + 1], G.E56[i]);
    for (size_t i = 0; i + 1 < G.EM.size(); i++) G.hM[i] = logU(G.EM[i + 1], G.EM[i]);
    G.GAM.resize(257); G.GAM2.resize(97);
    for (int i = 0; i <= 256; i++) G.GAM[i] = T.hi + (0.5 - T.hi) * i / 256;
    for (int i = 0; i <= 96; i++) G.GAM2[i] = T.hi + (0.5 - T.hi) * i / 96;
    std::printf("varpi = %.17g (exact double), t in [%.17g, %.17g]\n", W, T.lo, T.hi);
    std::printf("grids: N12=%d N34=%d inner=%d mid=%d maxlev(K)=%d tol=%g NK=%dx%d maxlev(A)=%d NJ=%d threads=%d\n",
                N12, N34, NIN, NM, MAXLEV, TOL, NK1, NK2, MAXLEVA, NJ, omp_get_max_threads());
    std::printf("Buchstab function: maximiser of (1+log(u-1))/u in [%g, %g], max <= %.9f; on [3,5]: %.9f <= w <= %.9f (constants used %.4f, %.5f)\n",
                UMLO, UMHI, FMAX, mn, mx, W3LO, W3UP);
    std::fflush(stdout);
    double t0 = omp_get_wtime();
    double J1 = runJ1(lg(T.lo, 0.5, NJ));
    std::printf("  J1 stop            <= %.6f      [%.0fs]\n", J1, omp_get_wtime() - t0); std::fflush(stdout);
    std::vector<double> EH1 = lg(B1H.lo, 0.5, std::max(N12 / 4, 8)), EH = lg(T.lo, 0.5 * W, N34);
    Res AH = run(0, EH1, EH, EH, EH, G, MAXLEVA, TOL);
    std::printf("  A_high forward     <= %.6f      [%.3g boxes, %.0fs]\n", AH.A, AH.nbox, omp_get_wtime() - t0); std::fflush(stdout);
    std::vector<double> EL = lg(T.lo, W, N12), EL34 = lg(T.lo, W, N34);
    Res AL = run(0, EL, EL, EL34, EL34, G, MAXLEVA, TOL);
    std::printf("  A_low  forward     <= %.6f      [%.3g boxes, %.0fs]\n", AL.A, AL.nbox, omp_get_wtime() - t0); std::fflush(stdout);
    std::vector<double> E1K = lg(B1H.lo, 0.5, NK1), E2K = lg(D(0.5 * D(0.5 - W)), W, NK2), E3K = lg(T.lo, W, N34), E4 = lg(T.lo, 0.25, N34);
    Res K = run(1, E1K, E2K, E3K, E4, G, MAXLEV, TOL);
    std::printf("  K  cellwise min    <= %.6f    (stop everywhere %.6f;  forward+reversal everywhere %.6f)  [%.3g boxes, %.0fs]\n",
                K.Kmin, K.Kstop, K.Kdec, K.nbox, omp_get_wtime() - t0);
    double tot = U(U(U(J1 + AH.A) + AL.A) + K.Kmin);
    std::printf("  TOTAL              <= %.6f      (upper bound, rounded up: %.17g)   [%.0fs]\n", std::ceil(tot * 1e6) / 1e6, tot, omp_get_wtime() - t0);
    return 0;
}
