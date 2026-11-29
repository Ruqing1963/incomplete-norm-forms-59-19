# Primes represented by incomplete norm forms: the range n ≥ 59k/19

Paper, interval-arithmetic certificate and auxiliary programs for

> Ruqing Chen, *Primes represented by incomplete norm forms: the range n ≥ (59/19)k*.

The paper extends the lower-bound theorem of J. Maynard (*Forum Math. Pi* 8 (2020), e3) from `n ≥ 22k/7` to
`n ≥ 59k/19`, using Maynard's Type I / Type II estimates unchanged and a new sieve decomposition whose loss is
bounded by a computer-assisted certificate: **total loss ≤ 0.982282 < 1** at ϖ = 0.32205.

## Contents

| Path | What it is |
|---|---|
| `paper/incomplete_norm_forms_59_19.pdf` | the paper (34 pages) |
| `paper/incomplete_norm_forms_59_19.tex`, `refs.bib`, `fig*.pdf` | LaTeX source and figures |
| `paper/make_figures.py` | regenerates the four figures (uses `code/`) |
| `paper/verify_numbers.py` | recomputes the auxiliary numbers quoted in §1 and §7 (numpy only) |
| `code/bellman_interval.cpp` | **the certificate**: interval-arithmetic program proving Theorem 1.3 |
| `code/cert_interval_0.32205.txt` | **its output** (the file whose digest is quoted in the paper; UTF-16) |
| `code/cert_interval_0.32205.utf8.txt` | the same text in UTF-8, for reading in a browser |
| `code/test_interval_arith.cpp`, `.txt` | tests of the arithmetic layer against binary128 |
| `code/bellman_cert6.py`, `cert6_0.32205.txt` | floating-point program (same decomposition) and its output |
| `code/cert5_0.3219.txt`, `cert5_0.32225.txt`, `cert4_0.32205.txt` | floating-point estimates quoted for comparison |
| `code/crosscheck.py`, `crosscheck.txt` | box-by-box comparison of the two programs |
| `code/li_audit2.py`, `s5.py` | quasi-Monte Carlo recomputation of integrals from the literature |

Only `bellman_interval.cpp` and `cert_interval_0.32205.txt` constitute the proof. Everything labelled
"floating point" is an estimate quoted for comparison and is not rigorous.

## Reproducing the certificate

```
cd code
g++ -O2 -std=c++17 -fopenmp -ffp-contract=off bellman_interval.cpp -o bellman_interval
./bellman_interval 0.32205 256 256 128 56 1 1e-7 192 256 2
```

The run examines about 2.2·10⁹ boxes (roughly 4 hours on 16 threads). The bounds do not depend on the number of
threads; the output should agree with `cert_interval_0.32205.txt` except for the timings and the thread count.

Tests of the arithmetic layer:

```
g++ -O2 -std=gnu++17 -fopenmp -ffp-contract=off test_interval_arith.cpp -o test_interval_arith -lquadmath
./test_interval_arith
```

Other scripts: `python bellman_cert6.py 0.32205 256 256 128 56 1 1e-7 192 256 2` (needs numpy, numba),
`python crosscheck.py` (needs the compiled `bellman_interval.exe` in the same directory),
`python li_audit2.py` (needs scipy), `python ../paper/verify_numbers.py`.

## File integrity

The paper (Appendix A.3) lists these SHA-256 digests:

```
c56dcf7e80fdf754041fb38affedeaaf588650933bfb9059a4e31a7c4f477107  code/bellman_interval.cpp
3d2d7b2156d5d238185ed2019250843b47fe7d7d7b9be96d3d943768352fea33  code/cert_interval_0.32205.txt
2fc2abe35c88d4003917424feeee969f6abad00666e2c9c39d550c04ca51b614  code/bellman_cert6.py
3a85c721a866686406a71d4c9064d82efbd187f29f3496f234fcd21744be8bac  code/crosscheck.py
883466f946cdf36e7ded88386f4201093498636ca8476dc7bb6a963d253bd609  code/test_interval_arith.cpp
```

The repository stores all files byte-for-byte (`.gitattributes` disables line-ending conversion), so the
digests can be checked with `sha256sum` after cloning.

## License

Source code (`*.cpp`, `*.py`) is released under the MIT License. The paper, its figures and the output and
certificate files are released under CC BY 4.0. See `LICENSE` and `LICENSE-CC-BY-4.0`.

## Status

The computation has not yet been repeated with a second, independently written interval program, and the
paper has not been peer reviewed. An independent recomputation of the bound for the region *K* (see §7.5 of
the paper) would be the most valuable check.
