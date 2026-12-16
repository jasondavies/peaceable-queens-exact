# Exact Peaceable Queens Numbers via Tiled SDP (`20 ≤ n ≤ 29`)

Pure-CPU zero-trust verifier, GPU certificate generator, lower-bound witnesses, and verified receipts establishing the exact values of the peaceable queens sequence $a(n)$ ([OEIS A250000](https://oeis.org/A250000)) for all $20 \le n \le 29$:

$$a(20\dots 29) = 58,\ 64,\ 70,\ 77,\ 84,\ 91,\ 98,\ 106,\ 114,\ 122 = \left\lfloor \frac{7n^2}{48} \right\rfloor.$$

This extends the known exact values of OEIS A250000 from $n = 21$ through $n = 29$ (eight new exact terms, plus independent SDP proofs of $a(20)$ and $a(21)$). It is the companion repository to [`peaceable-queens-sdp`](https://github.com/jasondavies/peaceable-queens-sdp) (which proves the first shortfall $a(49) = 349 < \lfloor 7\cdot 49^2/48\rfloor = 350$).

The `.npz` certificate archives (`134.93 GiB` total across the 10 boards) are hosted on Hugging Face at [`jasondavies/peaceable-queens-sdp`](https://huggingface.co/datasets/jasondavies/peaceable-queens-sdp).

## Summary of verified proofs

| $n$ | Exact $a(n)$ | Excluded $T$ | Archive | Size | Root Partition | Orbits | Certificates (+ Dinic) | Pure-CPU Verify | Receipt |
|---:|---:|---:|---|---:|---|---:|---:|---:|---|
| 20 | **58** | 59 | `pq_n20_T59.npz` | 2.07 GiB | `(4, 4, 4, 4, 4)` | 410,322 | 147,272 (`0` Dinic) | 179.7 s (16t) | [`pq_n20_T59.receipt.json`](validation/pq_n20_T59.receipt.json) |
| 21 | **64** | 65 | `pq_n21_T65.npz` | 3.42 GiB | `(4, 4, 5, 4, 4)` | 581,540 | 221,284 (`0` Dinic) | 314.3 s (16t) | [`pq_n21_T65.receipt.json`](validation/pq_n21_T65.receipt.json) |
| 22 | **70** | 71 | `pq_n22_T71.npz` | 2.80 GiB | `(5, 6, 6, 5)` | 117,410 | 164,403 (`10` Dinic) | 649.2 s (16t) | [`pq_n22_T71.receipt.json`](validation/pq_n22_T71.receipt.json) |
| 23 | **77** | 78 | `pq_n23_T78.npz` | 3.11 GiB | `(8, 7, 8)` | 15,918 | 167,382 (`0` Dinic) | 1,273.7 s (8t) | [`pq_n23_T78.receipt.json`](validation/pq_n23_T78.receipt.json) |
| 24 | **84** | 85 | `pq_n24_T85.npz` | 3.77 GiB | `(6, 6, 6, 6)` | 214,184 | 186,776 (`0` Dinic) | 249.8 s (16t) | [`pq_n24_T85.receipt.json`](validation/pq_n24_T85.receipt.json) |
| 25 | **91** | 92 | `pq_n25_T92.npz` | 9.41 GiB | `(5, 5, 5, 5, 5)` | 2,474,385 | 430,729 (`0` Dinic) | 1,164.4 s (16t) | [`pq_n25_T92.receipt.json`](validation/pq_n25_T92.receipt.json) |
| 26 | **98** | 99 | `pq_n26_T99.npz` | 14.75 GiB | `(6, 7, 7, 6)` | 378,573 | 623,836 (`0` Dinic) | 1,590.8 s (16t) | [`pq_n26_T99.receipt.json`](validation/pq_n26_T99.receipt.json) |
| 27 | **106** | 107 | `pq_n27_T107.npz` | 20.47 GiB | `(5, 6, 5, 6, 5)` | 4,774,668 | 804,073 (`0` Dinic) | 8,814.8 s (16t) | [`pq_n27_T107.receipt.json`](validation/pq_n27_T107.receipt.json) |
| 28 | **114** | 115 | `pq_n28_T115.npz` | 26.52 GiB | `(6, 5, 6, 5, 6)` | 6,472,564 | 969,577 (`0` Dinic) | 11,190.9 s (16t) | [`pq_n28_T115.receipt.json`](validation/pq_n28_T115.receipt.json) |
| 29 | **122** | 123 | `pq_n29_T123.npz` | 48.60 GiB | `(6, 6, 5, 6, 6)` | 8,743,234 | 1,657,552 (`2` Dinic) | 38,894.8 s (16t) | [`pq_n29_T123.receipt.json`](validation/pq_n29_T123.receipt.json) |

## Quick start: build & replay on pure CPU

Verification requires only Python 3, NumPy, and a C++17 compiler (no PyTorch, CUDA, or GPU).

```sh
# 1. Build the native C++ verifiers and run self-tests + negative regression tests:
./verifier/build_and_selftest.sh

# 2. Download a certificate archive from Hugging Face (e.g. n = 20, 2.07 GiB):
hf download --repo-type dataset jasondavies/peaceable-queens-sdp \
    pq_n20_T59.npz --local-dir .

# 3. Replay the zero-trust pure-CPU audit (verifies SHA-256 against validation/SHA256SUMS,
#    re-enumerates all orbits, audits every SDP & Dinic certificate, and verifies the
#    matching n x n lower-bound construction in data/lower_bounds_12_30.txt):
OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=1 python3 -u verifier/verify_pq.py \
    pq_n20_T59.npz \
    --sha256sums validation/SHA256SUMS \
    --threads 16 \
    --receipt-out pq_n20_T59.receipt.json
```

To download all ten archives (`134.93 GiB`):

```sh
hf download --repo-type dataset jasondavies/peaceable-queens-sdp \
    --include "pq_n*.npz" --local-dir .
```

## Repository layout

- `verifier/` — **Trusted computing base** (pure CPU, zero GPU/PyTorch):
  - [`pq_verify.cpp`](verifier/pq_verify.cpp): C++17 tiled majorant evaluator, Helmert/Schur Cholesky + residual auditor with rigorous error cushion, and multi-threaded exact FP64 orbit sweeper.
  - [`exact_flow.cpp`](verifier/exact_flow.cpp): exact 64-bit integer Dinic / Picard–Queyranne flow verifier (used for the `10` exact leaves on $n=22$ and `2` exact leaves on $n=29$).
  - [`verify_pq.py`](verifier/verify_pq.py): standalone zero-trust audit driver with archive-member validation, exact array shape/dtype/finiteness checks before every native call, optional SHA-256 pinning, and lower-bound positive control.
  - [`build_and_selftest.sh`](verifier/build_and_selftest.sh): compiles both shared libraries and runs C++ self-tests, lower-bound witness checks, and negative tamper/boundary tests under `python3 -O`.
- `prover/` — **Untrusted GPU certificate generator** (not part of the verification TCB):
  - [`pq_prover.py`](prover/pq_prover.py): PyTorch GPU L-BFGS tiled-SDP prover (supports arbitrary $n$, palindromic $H$-partitions, pure `2×2` and `{2×2, 1×2, 2×1, 1×1}` zero-autograd analytic kernels, diagonal-pin sweeps, recursive block-split trees, and Dinic fallback).
- `data/`:
  - [`lower_bounds_12_30.txt`](data/lower_bounds_12_30.txt): explicit peaceable-queens placements for $12 \le n \le 30$ (compiled by Dmitry Kamenetsky, Oct 2019; mostly Stephen Ainley 1977), checked square-by-square by `verify_pq.py` for zero opposing-colour attacks.
- `validation/`:
  - `pq_n20_T59.receipt.json` … `pq_n29_T123.receipt.json`: recorded pure-CPU `VERIFIED_ZERO_TRUST` audit receipts.
  - [`SHA256SUMS`](validation/SHA256SUMS): SHA-256 digests of all ten `.npz` archives on Hugging Face.
  - [`verifier_sha256.txt`](validation/verifier_sha256.txt): SHA-256 digests of the pure-CPU verifier and witness files in this repository.

## License

Apache License 2.0 (see [`LICENSE`](LICENSE)).
