// Independent test of the arithmetic layer of bellman_interval.cpp (functions U, D, the interval operators, ilogp).
// The certificate source is included unchanged; only its main() is renamed.  Reference values are computed in
// binary128 (__float128, libquadmath), whose relative error 2^-113 is far below the half-ulp margin being tested.
//
// Build:  g++ -O2 -std=gnu++17 -fopenmp -ffp-contract=off test_interval_arith.cpp -o test_interval_arith -lquadmath
// Run:    test_interval_arith            (prints one line per test; exit status 0 iff all tests pass)
#define main bellman_interval_main
#include "bellman_interval.cpp"
#undef main
#include <quadmath.h>
#include <random>
#include <cfloat>

typedef __float128 Q;
static std::mt19937_64 gen(20261129);
static double from_bits(uint64_t b) { double x; std::memcpy(&x, &b, 8); return x; }
static double rnd_any() {                       // a random finite double: uniformly random bit pattern
    for (;;) { double x = from_bits(gen()); if (std::isfinite(x)) return x; }
}
static double rnd_scaled() {                    // random sign, mantissa and an exponent in a moderate or extreme range
    static const int ex[] = {-1074, -1060, -1022, -600, -60, -8, -1, 0, 1, 8, 60, 500};
    double m = std::ldexp((double)(gen() >> 11), -53) + 0.5;
    double x = std::ldexp(m, ex[gen() % 12] + (int)(gen() % 5));
    return (gen() & 1) ? x : -x;
}
static long fails = 0;
static void check(bool ok, const char *what) { if (!ok) { if (fails < 10) std::printf("  FAIL: %s\n", what); fails++; } }

int main() {
    long n;
    // ---- 1. U and D against the definition succ(x) = min{y > x}, pred(x) = max{y < x} (std::nextafter)
    const double edge[] = {0.0, -0.0, 4.9406564584124654e-324, -4.9406564584124654e-324, DBL_MIN, -DBL_MIN, 2.2250738585072009e-308,
                           1.0, -1.0, 0.5, 2.0, DBL_MAX, -DBL_MAX, INF, -INF};
    n = 0;
    for (double x : edge) {
        n++;
        check(U(x) == std::nextafter(x, INF) || (x == INF && U(x) == INF), "U on an edge case");
        check(D(x) == std::nextafter(x, -INF) || (x == -INF && D(x) == -INF), "D on an edge case");
    }
    for (long i = 0; i < 20000000; i++) {
        double x = (i & 1) ? rnd_any() : rnd_scaled(); n++;
        check(U(x) == std::nextafter(x, INF), "U on a random double");
        check(D(x) == std::nextafter(x, -INF), "D on a random double");
    }
    check(U(NAN) != U(NAN), "U(NaN) is NaN");
    std::printf("1. succ/pred (U, D) against nextafter: %ld values, %ld failures so far\n", n, fails);

    // ---- 2. the four interval operations enclose the exact result (degenerate and proper intervals)
    n = 0;
    for (long i = 0; i < 5000000; i++) {
        double a = (i % 3) ? rnd_scaled() : rnd_any(), b = (i % 5) ? rnd_scaled() : rnd_any();
        double a2 = std::nextafter(a, INF), b2 = std::nextafter(b, INF);
        for (int k = 0; k < 3; k++) a2 = std::nextafter(a2, INF), b2 = std::nextafter(b2, INF);
        if (!std::isfinite(a2) || !std::isfinite(b2)) continue;
        I A(a, a2), B(b, b2);
        const double as[2] = {a, a2}, bs[2] = {b, b2};
        I s = A + B, d = A - B, p = A * B;
        for (int u = 0; u < 2; u++) for (int v = 0; v < 2; v++) {
            Q x = as[u], y = bs[v];
            if (std::isfinite(s.lo) && std::isfinite(s.hi)) check((Q)s.lo <= x + y && x + y <= (Q)s.hi, "interval +");
            if (std::isfinite(d.lo) && std::isfinite(d.hi)) check((Q)d.lo <= x - y && x - y <= (Q)d.hi, "interval -");
            if (std::isfinite(p.lo) && std::isfinite(p.hi)) check((Q)p.lo <= x * y && x * y <= (Q)p.hi, "interval *");
        }
        if (b > 0) {
            I q = A / B;
            for (int u = 0; u < 2; u++) for (int v = 0; v < 2; v++) {
                Q x = as[u], y = bs[v];
                if (std::isfinite(q.lo) && std::isfinite(q.hi)) check((Q)q.lo <= x / y && x / y <= (Q)q.hi, "interval /");
            }
        }
        n++;
    }
    std::printf("2. interval + - * / against binary128: %ld operand pairs (incl. subnormals), %ld failures so far\n", n, fails);

    // ---- 3. the logarithm
    n = 0; double worst = 0;
    for (long i = 0; i < 3000000; i++) {
        double x = std::fabs((i & 1) ? rnd_any() : rnd_scaled());
        if (i % 7 == 0) x = 0.03 + 0.5 * std::ldexp((double)(gen() >> 11), -53);       // the range used by the certificate
        if (x == 0.0) continue;
        I l = ilogp(x); Q r = logq((Q)x);
        check((Q)l.lo <= r && r <= (Q)l.hi, "ilogp encloses log");
        double wd = (l.hi - l.lo) / std::max(std::fabs(l.lo), 1e-300);
        if (std::fabs(l.lo) > 1e-3) worst = std::max(worst, wd);
        n++;
    }
    check((Q)LN2.lo < M_LN2q && M_LN2q < (Q)LN2.hi && LN2.hi == std::nextafter(LN2.lo, INF), "the enclosure of log 2");
    std::printf("3. ilogp against logq: %ld arguments, largest relative width %.2e, %ld failures so far\n", n, worst, fails);

    // ---- 4. upward accumulation
    n = 0;
    for (int rep = 0; rep < 20; rep++) {
        double acc = 0.0; Q exact = 0;
        for (int i = 0; i < 1000000; i++) {
            double x = std::ldexp((double)(gen() >> 11), -53 - (int)(gen() % 40));
            acc = U(acc + x); exact += x; n++;
        }
        check((Q)acc >= exact, "upward accumulation");
        if (rep == 0) std::printf("   (one sum of 10^6 terms: upward sum / exact sum - 1 = %.3e)\n", (double)((Q)acc / exact - 1));
    }
    std::printf("4. upward accumulation against binary128: %ld additions, %ld failures so far\n", n, fails);

    // ---- 5. the Buchstab constants, as in the certificate
    T = I(1.0) - I(3.0) * I(0.32205);
    double mn, mx; bool ok = prove_constants(mn, mx);
    check(ok && mn >= 0.5607 && mx <= 0.56445, "Buchstab constants");
    // spot-check of the table for phi on [2,3] against binary128
    for (int i = 0; i < 200000; i++) {
        double u = 2.0 + std::ldexp((double)(gen() >> 11), -53);
        Q f = (1 + logq((Q)u - 1)) / (Q)u;
        check((Q)f_lo(u) <= f && f <= (Q)f_up(u), "table of phi encloses phi");
        check((Q)inf_w(u, u) <= f && f <= (Q)sup_w(u, u), "inf_w / sup_w enclose phi");
    }
    std::printf("5. Buchstab function: bracket verified = %d, [3,5] enclosure [%.9f, %.9f]; table spot-checks done, %ld failures in all\n", (int)ok, mn, mx, fails);
    std::printf(fails ? "RESULT: %ld FAILURES\n" : "RESULT: all tests passed\n", fails);
    return fails ? 1 : 0;
}
