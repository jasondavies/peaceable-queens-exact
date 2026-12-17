#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VER_DIR="$ROOT_DIR/verifier"

echo "=== [1/4] Building pure-CPU native verifiers ==="
g++ -O3 -std=c++17 -Wall -Wextra -Werror -fPIC -shared -pthread \
    "$VER_DIR/pq_verify.cpp" -o "$VER_DIR/libpq_verify.so"
g++ -O3 -std=c++17 -fPIC -shared -pthread \
    "$VER_DIR/exact_flow.cpp" -o "$VER_DIR/libexact_flow.so"
echo "  Built libpq_verify.so and libexact_flow.so"

echo "=== [2/4] Running C++ self-tests ==="
python3 -O - "$VER_DIR" << 'EOF'
import ctypes, os, sys
import numpy as np
ver_dir = sys.argv[1]
vlib = ctypes.CDLL(os.path.join(ver_dir, "libpq_verify.so"))
rc1 = vlib.pq_self_test()
if rc1 != 0:
    raise SystemExit(f"pq_self_test failed with rc={rc1}")
# Cross-check pq_audit_batch_f32_mt & pq_audit_batch_i16_mt vs pq_audit_batch_mt:
vlib.pq_audit_batch_mt.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int),
    ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.POINTER(ctypes.c_int),
    ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double), ctypes.c_int,
]
vlib.pq_audit_batch_mt.restype = ctypes.c_int
vlib.pq_audit_batch_f32_mt.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int),
    ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.POINTER(ctypes.c_int),
    ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double), ctypes.c_int,
]
vlib.pq_audit_batch_f32_mt.restype = ctypes.c_int
vlib.pq_audit_batch_i16_mt.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int),
    ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.POINTER(ctypes.c_int),
    ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int16), ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int,
]
vlib.pq_audit_batch_i16_mt.restype = ctypes.c_int

rng = np.random.default_rng(123)
n = 10; H = (5, 5); tw = (2, 2, 2, 2, 2); K = 4; M = 4; ndt = 6 * n - 2
Hr_c = (ctypes.c_int * 2)(*H); tw_c = (ctypes.c_int * 5)(*tw)
F_f32 = np.ascontiguousarray((0.02 * rng.standard_normal((M, n * n, 10))).astype(np.float32))
F_f64 = np.ascontiguousarray(F_f32.astype(np.float64))
dt = np.ascontiguousarray(np.full((M, ndt), 1.5, dtype=np.float64))
pv = np.ascontiguousarray(np.full((M,), 0.5, dtype=np.float64))
bc0 = np.empty(M); lv0 = np.empty((M, K)); qm0 = np.empty((M, K, K))
bc1 = np.empty(M); lv1 = np.empty((M, K)); qm1 = np.empty((M, K, K))
if vlib.pq_audit_batch_mt(M, n, 2, Hr_c, 2, Hr_c, 5, tw_c, 0, 0,
                          F_f64.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                          dt.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                          pv.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                          bc0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                          lv0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                          qm0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), 2) != 0:
    raise SystemExit("pq_audit_batch_mt failed in self-test")
if vlib.pq_audit_batch_f32_mt(M, n, 2, Hr_c, 2, Hr_c, 5, tw_c, 0, 0,
                              F_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                              dt.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                              pv.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                              bc1.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                              lv1.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                              qm1.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), 2) != 0:
    raise SystemExit("pq_audit_batch_f32_mt failed in self-test")
if max(np.max(np.abs(bc0 - bc1)), np.max(np.abs(lv0 - lv1)), np.max(np.abs(qm0 - qm1))) > 1e-13:
    raise SystemExit("pq_audit_batch_f32_mt disagrees with pq_audit_batch_mt!")
# Exact i16 round-trip consistency check:
sc = np.ascontiguousarray(np.max(np.abs(F_f64), axis=1) / 32767.0, dtype=np.float64)
Fq = np.ascontiguousarray(np.rint(F_f64 / sc[:, None, :]).clip(-32767, 32767).astype(np.int16))
F_deq = np.ascontiguousarray(Fq.astype(np.float64) * sc[:, None, :])
bc2 = np.empty(M); lv2 = np.empty((M, K)); qm2 = np.empty((M, K, K))
bc3 = np.empty(M); lv3 = np.empty((M, K)); qm3 = np.empty((M, K, K))
if vlib.pq_audit_batch_mt(M, n, 2, Hr_c, 2, Hr_c, 5, tw_c, 1, -1,
                          F_deq.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                          dt.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                          pv.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                          bc2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                          lv2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                          qm2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), 2) != 0:
    raise SystemExit("pq_audit_batch_mt(deq) failed")
if vlib.pq_audit_batch_i16_mt(M, n, 2, Hr_c, 2, Hr_c, 5, tw_c, 1, -1,
                              Fq.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                              sc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                              dt.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                              pv.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                              bc3.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                              lv3.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                              qm3.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), 2) != 0:
    raise SystemExit("pq_audit_batch_i16_mt failed")
if max(np.max(np.abs(bc2 - bc3)), np.max(np.abs(lv2 - lv3)), np.max(np.abs(qm2 - qm3))) > 1e-13:
    raise SystemExit("pq_audit_batch_i16_mt disagrees with dequantized FP64 audit!")

dlib = ctypes.CDLL(os.path.join(ver_dir, "libexact_flow.so"))
rc2 = dlib.exact_self_test()
if rc2 != 0:
    raise SystemExit(f"exact_self_test failed with rc={rc2}")
print("  C++ pq_self_test() == 0, f32/i16 batch exactness OK, and exact_self_test() == 0")
EOF

echo "=== [3/4] Checking all n=20..29 lower-bound witnesses & receipt consistency ==="
python3 -O - "$ROOT_DIR" << 'EOF'
import glob, json, os, sys
root = sys.argv[1]
sys.path.insert(0, os.path.join(root, "verifier"))
import verify_pq

lb_path = os.path.join(root, "data", "lower_bounds_12_30.txt")
sums_path = os.path.join(root, "validation", "SHA256SUMS")
expected = {
    20: 58, 21: 64, 22: 70, 23: 77, 24: 84,
    25: 91, 26: 98, 27: 106, 28: 114, 29: 122,
}
for n, m in expected.items():
    res = verify_pq.verify_lower_bound_board(lb_path, n, m)
    if res["conflicts"] != 0 or res["white_queens"] < m or res["black_queens"] < m:
        raise SystemExit(f"Lower bound check failed for n={n}: {res}")
    rec_path = os.path.join(root, "validation", f"pq_n{n}_T{m+1}.receipt.json")
    rec = json.load(open(rec_path, encoding="utf-8"))
    sha = verify_pq.lookup_expected_sha256(sums_path, rec["archive"])
    if rec["status"] != "VERIFIED_ZERO_TRUST" or rec["orbits_alive"] != 0 or rec["exact_value"] != m:
        raise SystemExit(f"Receipt check failed for n={n}: {rec}")
    if rec["archive_sha256"] != sha:
        raise SystemExit(f"SHA256SUMS mismatch for n={n}: {rec['archive_sha256']} vs {sha}")
print(f"  Verified all {len(expected)} lower-bound witnesses (n=20..29) and receipts against SHA256SUMS")
EOF

echo "=== [4/4] Running boundary & tamper negative tests (under python3 -O) ==="
python3 -O - "$ROOT_DIR" << 'EOF'
import json, os, sys, tempfile, zipfile
import numpy as np

root = sys.argv[1]
ver_dir = os.path.join(root, "verifier")
sys.path.insert(0, ver_dir)
import verify_pq

vso = os.path.join(ver_dir, "libpq_verify.so")
dso = os.path.join(ver_dir, "libexact_flow.so")


def make_base_arrays(n=10, target=15, H5=(5, 5), tiles=(2, 2, 2, 2, 2), complete=True, h5_n=0):
    ndt = 6 * n - 2
    meta = dict(
        format_version=2, complete=complete, n=n, target=target,
        H5=list(H5), tiles=list(tiles), n_orbits=0,
        n_h5_certs=h5_n, n_s_certs=0, n_sd_same_certs=0, n_sd_opp_certs=0,
        n_tree_certs=0, n_splits=0, n_dinic=0, prove_sec=0.0,
    )
    arrs = {
        "meta_json.npy": np.array(json.dumps(meta)),
        "h5_f32.npy": np.zeros((h5_n, n * n, 10), dtype=np.float32),
        "h5_dt.npy": np.ones((h5_n, ndt), dtype=np.float64),
        "h5_p.npy": np.full((h5_n,), 0.5, dtype=np.float64),
        "s_f32.npy": np.zeros((0, n * n, 10), dtype=np.float32),
        "s_dt.npy": np.zeros((0, ndt), dtype=np.float64),
        "s_p.npy": np.zeros((0,), dtype=np.float64),
        "sds_f32.npy": np.zeros((0, n * n, 10), dtype=np.float32),
        "sds_dt.npy": np.zeros((0, ndt), dtype=np.float64),
        "sds_p.npy": np.zeros((0,), dtype=np.float64),
        "sdo_f32.npy": np.zeros((0, n * n, 10), dtype=np.float32),
        "sdo_dt.npy": np.zeros((0, ndt), dtype=np.float64),
        "sdo_p.npy": np.zeros((0,), dtype=np.float64),
        "sb_shapes_json.npy": np.array("[]"),
        "sb_splits_json.npy": np.array("[]"),
        "dinic_nodes_json.npy": np.array("[]"),
        "dinic_offs.npy": np.array([0], dtype=np.int64),
        "dinic_streams.npy": np.zeros((0,), dtype=np.int32),
    }
    return arrs


def write_npz(path, arrs, extra_raw=None):
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as zf:
        for name, arr in arrs.items():
            with zf.open(name, "w") as fh:
                np.lib.format.write_array(fh, arr, allow_pickle=False)
        if extra_raw:
            for name, data in extra_raw:
                zf.writestr(name, data)


def expect_reject(label, fn):
    try:
        fn()
    except Exception as exc:
        print(f"  [OK rejected] {label}: {type(exc).__name__}: {exc}")
        return
    raise SystemExit(f"FAILURE: negative test {label!r} was NOT rejected!")


with tempfile.TemporaryDirectory() as td:
    # 1. Path-traversal ZIP member name
    p = os.path.join(td, "trav.npz")
    write_npz(p, make_base_arrays(), extra_raw=[("../escape.npy", b"x")])
    expect_reject("zip path traversal", lambda: verify_pq.verify_archive(p, vso, dso, threads=2))

    # 2. Duplicate ZIP member
    p = os.path.join(td, "dup.npz")
    write_npz(p, make_base_arrays(), extra_raw=[("meta_json.npy", b"dup")])
    expect_reject("duplicate zip member", lambda: verify_pq.verify_archive(p, vso, dso, threads=2))

    # 3. SHA-256 mismatch
    p = os.path.join(td, "sha.npz")
    write_npz(p, make_base_arrays())
    expect_reject("expect-sha256 mismatch", lambda: verify_pq.verify_archive(p, vso, dso, threads=2, expect_sha256="0" * 64))

    # 4. Undersized coefficient array (must fail before native C++ call)
    p = os.path.join(td, "short_f32.npz")
    a = make_base_arrays(h5_n=1)
    a["h5_f32.npy"] = np.zeros((1, 1, 10), dtype=np.float32)
    write_npz(p, a)
    expect_reject("undersized h5_f32", lambda: verify_pq.verify_archive(p, vso, dso, threads=2))

    # 5. Undersized diagonal array
    p = os.path.join(td, "short_dt.npz")
    a = make_base_arrays(h5_n=1)
    a["h5_dt.npy"] = np.ones((1, 5), dtype=np.float64)
    write_npz(p, a)
    expect_reject("undersized h5_dt", lambda: verify_pq.verify_archive(p, vso, dso, threads=2))

    # 6. NaN in F_f32
    p = os.path.join(td, "nan_f32.npz")
    a = make_base_arrays(h5_n=1)
    a["h5_f32.npy"][0, 0, 0] = np.nan
    write_npz(p, a)
    expect_reject("NaN in h5_f32", lambda: verify_pq.verify_archive(p, vso, dso, threads=2))

    # 7. Out-of-range p > 1
    p = os.path.join(td, "bad_p.npz")
    a = make_base_arrays(h5_n=1)
    a["h5_p.npy"][0] = 1.5
    write_npz(p, a)
    expect_reject("out-of-range p", lambda: verify_pq.verify_archive(p, vso, dso, threads=2))

    # 8. Incomplete archive metadata
    p = os.path.join(td, "incomp.npz")
    write_npz(p, make_base_arrays(complete=False))
    expect_reject("complete=false", lambda: verify_pq.verify_archive(p, vso, dso, threads=2))

    # 9. Uncovered orbits (0 certs for n=10, T=15)
    p = os.path.join(td, "uncov.npz")
    write_npz(p, make_base_arrays(n=10, target=15, H5=(5, 5), tiles=(2, 2, 2, 2, 2), h5_n=0))
    expect_reject("uncovered orbits", lambda: verify_pq.verify_archive(p, vso, dso, threads=2))

    # --- Format version 3 (quantized int16 + fp32 fallback) negative tests ---
    def make_v3_arrays(n=10, target=15, H5=(5, 5), tiles=(2, 2, 2, 2, 2), h5_qn=1, fmt=3):
        a = make_base_arrays(n=n, target=target, H5=H5, tiles=tiles, complete=True, h5_n=0)
        ndt = 6 * n - 2
        meta = json.loads(str(a["meta_json.npy"]))
        meta["format_version"] = fmt
        meta["n_h5_certs"] = h5_qn
        a["meta_json.npy"] = np.array(json.dumps(meta))
        for pref, m in (("h5", h5_qn), ("s", 0), ("sds", 0), ("sdo", 0)):
            a[f"{pref}_q16.npy"] = np.zeros((m, n * n, 10), dtype=np.int16)
            a[f"{pref}_qscale.npy"] = np.full((m, 10), 1e-4, dtype=np.float64)
            a[f"{pref}_qdt.npy"] = np.ones((m, ndt), dtype=np.float64)
            a[f"{pref}_qp.npy"] = np.full((m,), 0.5, dtype=np.float64)
        return a

    # 10. Unsupported format_version=99
    p = os.path.join(td, "v99.npz")
    write_npz(p, make_v3_arrays(fmt=99))
    expect_reject("unsupported format_version=99", lambda: verify_pq.verify_archive(p, vso, dso, threads=2))

    # 11. v3 missing required q16 member
    p = os.path.join(td, "v3_miss.npz")
    a = make_v3_arrays()
    del a["h5_q16.npy"]
    write_npz(p, a)
    expect_reject("v3 missing h5_q16.npy", lambda: verify_pq.verify_archive(p, vso, dso, threads=2))

    # 12. v3 wrong q16 dtype (int32 instead of int16)
    p = os.path.join(td, "v3_dtype.npz")
    a = make_v3_arrays()
    a["h5_q16.npy"] = a["h5_q16.npy"].astype(np.int32)
    write_npz(p, a)
    expect_reject("v3 wrong q16 dtype", lambda: verify_pq.verify_archive(p, vso, dso, threads=2))

    # 13. v3 undersized q16 shape
    p = os.path.join(td, "v3_short_q16.npz")
    a = make_v3_arrays()
    a["h5_q16.npy"] = np.zeros((1, 1, 10), dtype=np.int16)
    write_npz(p, a)
    expect_reject("v3 undersized q16", lambda: verify_pq.verify_archive(p, vso, dso, threads=2))

    # 14. v3 NaN in qscale
    p = os.path.join(td, "v3_nan_scale.npz")
    a = make_v3_arrays()
    a["h5_qscale.npy"][0, 0] = np.nan
    write_npz(p, a)
    expect_reject("v3 NaN in qscale", lambda: verify_pq.verify_archive(p, vso, dso, threads=2))

    # 15. v3 negative qscale
    p = os.path.join(td, "v3_neg_scale.npz")
    a = make_v3_arrays()
    a["h5_qscale.npy"][0, 2] = -1e-4
    write_npz(p, a)
    expect_reject("v3 negative qscale", lambda: verify_pq.verify_archive(p, vso, dso, threads=2))

    # 16. v3 out-of-range qp
    p = os.path.join(td, "v3_bad_qp.npz")
    a = make_v3_arrays()
    a["h5_qp.npy"][0] = -0.1
    write_npz(p, a)
    expect_reject("v3 out-of-range qp", lambda: verify_pq.verify_archive(p, vso, dso, threads=2))

    # 17. v3 tampered q16 breaking PSD (single-cell off-diagonal S*D coupling -> rejected by C++ Cholesky rc=-10!)
    p = os.path.join(td, "v3_nonpsd.npz")
    a = make_v3_arrays()
    a["h5_q16.npy"][0, 0, 9] = 32767
    a["h5_qscale.npy"][0, 9] = 1.0
    a["h5_qdt.npy"][:] = 0.01
    write_npz(p, a)
    try:
        verify_pq.verify_archive(p, vso, dso, threads=2)
    except ValueError as exc:
        if "pq_audit_batch_i16_mt failed rc=-10" not in str(exc):
            raise SystemExit(f"Expected Cholesky rc=-10 rejection, got: {exc}")
        print(f"  [OK rejected] v3 non-PSD tampered q16: ValueError: {exc}")
    else:
        raise SystemExit("FAILURE: v3 non-PSD tampered q16 was NOT rejected!")

print("ALL SELF-TESTS AND NEGATIVE REGRESSION TESTS PASSED!")
EOF
