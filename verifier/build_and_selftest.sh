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
ver_dir = sys.argv[1]
vlib = ctypes.CDLL(os.path.join(ver_dir, "libpq_verify.so"))
rc1 = vlib.pq_self_test()
if rc1 != 0:
    raise SystemExit(f"pq_self_test failed with rc={rc1}")
dlib = ctypes.CDLL(os.path.join(ver_dir, "libexact_flow.so"))
rc2 = dlib.exact_self_test()
if rc2 != 0:
    raise SystemExit(f"exact_self_test failed with rc={rc2}")
print("  C++ pq_self_test() == 0 and exact_self_test() == 0")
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

print("ALL SELF-TESTS AND NEGATIVE REGRESSION TESTS PASSED!")
EOF
