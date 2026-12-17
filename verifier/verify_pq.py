#!/usr/bin/env python3
"""Minimal-TCB Pure-CPU Zero-Trust Verifier for Generalized Peaceable Queens Proofs (pq_n{N}_T{T}.npz).

Zero PyTorch / zero CUDA dependency: uses only standard Python + NumPy + C++ libpq_verify.so (+ libexact_flow.so).
All validation uses explicit exceptions (never bare `assert`), so `python3 -O` enforces identical checks.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes
import hashlib
from itertools import product
import json
import os
import re
import time
import zipfile
import numpy as np

SAFE_MEMBER_RE = re.compile(r"^[A-Za-z0-9_]+\.npy$")
REQUIRED_BASE_MEMBERS_V2 = (
    "meta_json.npy",
    "h5_f32.npy", "h5_dt.npy", "h5_p.npy",
    "s_f32.npy", "s_dt.npy", "s_p.npy",
    "sds_f32.npy", "sds_dt.npy", "sds_p.npy",
    "sdo_f32.npy", "sdo_dt.npy", "sdo_p.npy",
    "sb_shapes_json.npy", "sb_splits_json.npy",
    "dinic_nodes_json.npy", "dinic_offs.npy", "dinic_streams.npy",
)
REQUIRED_BASE_MEMBERS_V3 = REQUIRED_BASE_MEMBERS_V2 + (
    "h5_q16.npy", "h5_qscale.npy", "h5_qdt.npy", "h5_qp.npy",
    "s_q16.npy", "s_qscale.npy", "s_qdt.npy", "s_qp.npy",
    "sds_q16.npy", "sds_qscale.npy", "sds_qdt.npy", "sds_qp.npy",
    "sdo_q16.npy", "sdo_qscale.npy", "sdo_qdt.npy", "sdo_qp.npy",
)
REQUIRED_BASE_MEMBERS = REQUIRED_BASE_MEMBERS_V2
MAX_N = 64


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def shape_sym_perms(Hr: tuple[int, ...], Hc: tuple[int, ...]) -> list[tuple[int, ...]]:
    kr, kc = len(Hr), len(Hc)
    r_id = list(range(kr))
    r_rev = list(range(kr - 1, -1, -1))
    c_id = [kr + j for j in range(kc)]
    c_rev = [kr + j for j in range(kc - 1, -1, -1)]
    r_opts = [r_id, r_rev] if Hr == Hr[::-1] and kr > 1 else [r_id]
    c_opts = [c_id, c_rev] if Hc == Hc[::-1] and kc > 1 else [c_id]
    perms = set()
    for ro in r_opts:
        for co in c_opts:
            perms.add(tuple(ro + co))
            if Hr == Hc:
                perms.add(tuple(co + ro))
    return sorted(perms)


def canon_node(Hr: tuple[int, ...], Hc: tuple[int, ...], pr: tuple[int, ...], pc: tuple[int, ...]):
    cands = []
    for tr in (False, True):
        H0, H1, p0, p1 = (Hc, Hr, pc, pr) if tr else (Hr, Hc, pr, pc)
        for fr in (False, True):
            Hr_t = H0[::-1] if fr else H0
            pr_t = p0[::-1] if fr else p0
            for fc in (False, True):
                Hc_t = H1[::-1] if fc else H1
                pc_t = p1[::-1] if fc else p1
                cands.append((Hr_t, Hc_t, pr_t, pc_t))
                cands.append((
                    Hr_t,
                    Hc_t,
                    tuple(w - u for w, u in zip(Hr_t, pr_t)),
                    tuple(w - u for w, u in zip(Hc_t, pc_t)),
                ))
    return min(cands)


def pops_to_spin(Hr: tuple[int, ...], Hc: tuple[int, ...], pr: tuple[int, ...], pc: tuple[int, ...]) -> np.ndarray:
    return np.array([w - 2 * u for w, u in zip(Hr + Hc, pr + pc)], dtype=np.float64)


def make_palindromic_d4(k: int):
    r_id = list(range(k))
    r_rev = list(range(k - 1, -1, -1))
    c_id = [k + j for j in range(k)]
    c_rev = [k + j for j in range(k - 1, -1, -1)]
    g_s = [tuple(r_id + c_id), tuple(r_rev + c_rev), tuple(c_id + r_id), tuple(c_rev + r_rev)]
    g_swap = [tuple(r_rev + c_id), tuple(r_id + c_rev), tuple(c_id + r_rev), tuple(c_rev + r_id)]
    return g_s + g_swap, g_s, g_swap


def enum_h5_orbits(n: int, target: int, H_root: tuple[int, ...]):
    k = len(H_root)
    K = 2 * k
    _require(k >= 2 and all(w > 0 for w in H_root) and sum(H_root) == n and H_root == H_root[::-1],
             f"Invalid palindromic H_root={H_root} for n={n}")
    g_all, _, _ = make_palindromic_d4(k)
    classes = [
        (r, c) for r in range(n + 1) for c in range(r, n + 1)
        if r + c <= n and r * c >= target and (n - r) * (n - c) >= target
    ]
    by_sum: dict[int, list[tuple[int, ...]]] = {s: [] for s in range(n + 1)}
    for u in product(*(range(w + 1) for w in H_root)):
        by_sum[sum(u)].append(u)
    by_sum_np = {s: np.array(v, dtype=np.int16) for s, v in by_sum.items() if v}
    base = int(max(H_root) + 1)
    _require(base ** K < (1 << 62), f"Orbit encoding overflow for H_root={H_root}")
    pw = np.array([base ** (K - 1 - j) for j in range(K)], dtype=np.int64)
    H_2k = np.array(H_root + H_root, dtype=np.int16)
    uniq_sets = []
    for r, c in classes:
        ur = by_sum_np[r]
        uc = by_sum_np[c]
        nr, nc = len(ur), len(uc)
        pair = np.empty((nr * nc, K), dtype=np.int16)
        pair[:, :k] = np.repeat(ur, nc, axis=0)
        pair[:, k:] = np.tile(uc, (nr, 1))
        best_code = np.full(len(pair), np.iinfo(np.int64).max, dtype=np.int64)
        for p in g_all:
            tp = pair[:, list(p)]
            best_code = np.minimum(best_code, np.minimum(tp @ pw, (H_2k - tp) @ pw))
        uniq_sets.append(np.unique(best_code))
    if not uniq_sets:
        return classes, np.zeros((0, K), dtype=np.float64), np.zeros((0, K), dtype=np.int16)
    uniq_codes = np.unique(np.concatenate(uniq_sets, axis=0))
    pops = np.empty((len(uniq_codes), K), dtype=np.int16)
    rem = uniq_codes.copy()
    for j in range(K - 1, -1, -1):
        pops[:, j] = rem % base
        rem //= base
    S_root = (H_2k[None, :] - 2 * pops).astype(np.float64)
    return classes, S_root, pops


def verify_lower_bound_board(txt_path: str, n: int, expected_m: int) -> dict:
    """Independently verify an explicit peaceable-queens construction of size >= expected_m on an n x n board."""
    with open(txt_path, encoding="utf-8") as f:
        lines = [ln.rstrip("\r\n") for ln in f]
    header = f"a({n})"
    board = None
    for i, ln in enumerate(lines):
        if ln.startswith(header):
            cand = [lines[i + 1 + r].strip() for r in range(n) if i + 1 + r < len(lines)]
            if len(cand) == n and all(len(row) == n and set(row) <= {".", "W", "B"} for row in cand):
                board = cand
                break
    _require(board is not None, f"No {n}x{n} board found for {header} in {txt_path}")
    w_cells = [(r, c) for r in range(n) for c in range(n) if board[r][c] == "W"]
    b_cells = [(r, c) for r in range(n) for c in range(n) if board[r][c] == "B"]
    _require(
        len(w_cells) >= expected_m and len(b_cells) >= expected_m,
        f"Expected >={expected_m}W/>={expected_m}B, got {len(w_cells)}W/{len(b_cells)}B",
    )
    wr = {r for r, _ in w_cells}
    wc = {c for _, c in w_cells}
    ws = {r + c for r, c in w_cells}
    wd = {r - c for r, c in w_cells}
    for r, c in b_cells:
        _require(
            r not in wr and c not in wc and (r + c) not in ws and (r - c) not in wd,
            f"Attack detected at B=({r},{c})!",
        )
    return dict(n=n, white_queens=len(w_cells), black_queens=len(b_cells), conflicts=0, status="LOWER_BOUND_VERIFIED")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def lookup_expected_sha256(sums_path: str, archive_basename: str) -> str:
    with open(sums_path, encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) >= 2 and os.path.basename(parts[1]) == archive_basename:
                return parts[0].lower()
    raise ValueError(f"Archive {archive_basename!r} not found in {sums_path}")


def validate_zip_members(npz_path: str) -> set[str]:
    """Validate that archive is a flat, duplicate-free ZIP containing only safe *.npy member names."""
    with zipfile.ZipFile(npz_path, "r") as zf:
        infos = zf.infolist()
        seen: set[str] = set()
        for info in infos:
            name = info.filename
            _require(
                not name.startswith("/") and "/" not in name and "\\" not in name and ".." not in name,
                f"Unsafe archive member path: {name!r}",
            )
            _require(SAFE_MEMBER_RE.match(name) is not None, f"Unexpected archive member name: {name!r}")
            _require(name not in seen, f"Duplicate archive member: {name!r}")
            seen.add(name)
    _require("meta_json.npy" in seen, "Missing required archive member: meta_json.npy")
    return seen


def _validate_partition(H_raw, n: int, label: str) -> tuple[int, ...]:
    _require(isinstance(H_raw, list) and len(H_raw) >= 1, f"Invalid {label}: {H_raw!r}")
    H = tuple(int(x) for x in H_raw)
    _require(all(w > 0 for w in H) and sum(H) == n, f"Partition {label}={H} does not sum to n={n}")
    return H


def _validate_cert_triple(F_f32: np.ndarray, dt_f64: np.ndarray, p_f64: np.ndarray, n: int, label: str) -> int:
    ndt = 6 * n - 2
    _require(isinstance(F_f32, np.ndarray) and F_f32.ndim == 3, f"{label}_f32 must be 3D, got {getattr(F_f32, 'shape', None)}")
    _require(isinstance(dt_f64, np.ndarray) and dt_f64.ndim == 2, f"{label}_dt must be 2D, got {getattr(dt_f64, 'shape', None)}")
    _require(isinstance(p_f64, np.ndarray) and p_f64.ndim == 1, f"{label}_p must be 1D, got {getattr(p_f64, 'shape', None)}")
    _require(F_f32.dtype == np.float32, f"{label}_f32 must be float32, got {F_f32.dtype}")
    _require(dt_f64.dtype == np.float64, f"{label}_dt must be float64, got {dt_f64.dtype}")
    _require(p_f64.dtype == np.float64, f"{label}_p must be float64, got {p_f64.dtype}")
    M = int(p_f64.shape[0])
    _require(
        F_f32.shape == (M, n * n, 10),
        f"{label}_f32 shape mismatch: got {F_f32.shape}, expected {(M, n * n, 10)}",
    )
    _require(
        dt_f64.shape == (M, ndt),
        f"{label}_dt shape mismatch: got {dt_f64.shape}, expected {(M, ndt)}",
    )
    if M > 0:
        _require(bool(np.all(np.isfinite(p_f64))), f"Non-finite values in {label}_p")
        _require(bool(np.all((p_f64 >= 0.0) & (p_f64 <= 1.0))), f"Out-of-range p in {label}_p")
        _require(bool(np.all(np.isfinite(dt_f64))), f"Non-finite values in {label}_dt")
    return M


def _validate_cert_q16(
    F_q16: np.ndarray, F_scale: np.ndarray, dt_f64: np.ndarray, p_f64: np.ndarray, n: int, label: str
) -> int:
    ndt = 6 * n - 2
    _require(isinstance(F_q16, np.ndarray) and F_q16.ndim == 3, f"{label}_q16 must be 3D, got {getattr(F_q16, 'shape', None)}")
    _require(isinstance(F_scale, np.ndarray) and F_scale.ndim == 2, f"{label}_qscale must be 2D, got {getattr(F_scale, 'shape', None)}")
    _require(isinstance(dt_f64, np.ndarray) and dt_f64.ndim == 2, f"{label}_qdt must be 2D, got {getattr(dt_f64, 'shape', None)}")
    _require(isinstance(p_f64, np.ndarray) and p_f64.ndim == 1, f"{label}_qp must be 1D, got {getattr(p_f64, 'shape', None)}")
    _require(F_q16.dtype == np.int16, f"{label}_q16 must be int16, got {F_q16.dtype}")
    _require(F_scale.dtype == np.float64, f"{label}_qscale must be float64, got {F_scale.dtype}")
    _require(dt_f64.dtype == np.float64, f"{label}_qdt must be float64, got {dt_f64.dtype}")
    _require(p_f64.dtype == np.float64, f"{label}_qp must be float64, got {p_f64.dtype}")
    M = int(p_f64.shape[0])
    _require(
        F_q16.shape == (M, n * n, 10),
        f"{label}_q16 shape mismatch: got {F_q16.shape}, expected {(M, n * n, 10)}",
    )
    _require(
        F_scale.shape == (M, 10),
        f"{label}_qscale shape mismatch: got {F_scale.shape}, expected {(M, 10)}",
    )
    _require(
        dt_f64.shape == (M, ndt),
        f"{label}_qdt shape mismatch: got {dt_f64.shape}, expected {(M, ndt)}",
    )
    if M > 0:
        _require(bool(np.all(np.isfinite(F_scale))), f"Non-finite values in {label}_qscale")
        _require(bool(np.all(F_scale >= 0.0)), f"Negative scale in {label}_qscale")
        _require(bool(np.all(np.isfinite(p_f64))), f"Non-finite values in {label}_qp")
        _require(bool(np.all((p_f64 >= 0.0) & (p_f64 <= 1.0))), f"Out-of-range p in {label}_qp")
        _require(bool(np.all(np.isfinite(dt_f64))), f"Non-finite values in {label}_qdt")
    return M


def verify_archive(
    npz_path: str,
    verify_so: str,
    dinic_so: str | None,
    threads: int = 8,
    receipt_out: str | None = None,
    lower_bounds_txt: str | None = None,
    expect_sha256: str | None = None,
    sha256sums_path: str | None = None,
):
    _require(threads >= 1, f"threads must be >= 1, got {threads}")
    _require(os.path.isfile(npz_path), f"Archive not found: {npz_path}")
    _require(os.path.isfile(verify_so), f"Native verifier library not found: {verify_so} (run ./verifier/build_and_selftest.sh)")

    t0 = time.perf_counter()
    digest = sha256_file(npz_path)

    expected = expect_sha256.strip().lower() if expect_sha256 else None
    if sha256sums_path:
        from_sums = lookup_expected_sha256(sha256sums_path, os.path.basename(npz_path))
        if expected is not None:
            _require(expected == from_sums, f"--expect-sha256 ({expected}) disagrees with {sha256sums_path} ({from_sums})")
        expected = from_sums
    if expected is not None:
        _require(digest == expected, f"Archive SHA-256 mismatch: got {digest}, expected {expected}")

    members = validate_zip_members(npz_path)

    with np.load(npz_path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta_json"]))
        fmt_ver = meta.get("format_version") if isinstance(meta, dict) else None
        _require(
            isinstance(meta, dict) and fmt_ver in (2, 3) and meta.get("complete") is True,
            f"Incomplete or unsupported archive metadata: {meta}",
        )
        req_members = REQUIRED_BASE_MEMBERS_V2 if fmt_ver == 2 else REQUIRED_BASE_MEMBERS_V3
        for req in req_members:
            _require(req in members, f"Missing required archive member for format_version={fmt_ver}: {req}")

        n = int(meta["n"])
        target = int(meta["target"])
        _require(4 <= n <= MAX_N, f"Unsupported board size n={n} (must be in [4, {MAX_N}])")
        _require(target >= 1, f"Invalid target={target}")
        H5 = _validate_partition(meta["H5"], n, "H5")
        k_root = len(H5)
        K_root = 2 * k_root
        _require(k_root >= 2 and H5 == H5[::-1], f"Root partition H5={H5} must be palindromic with k >= 2")
        G_ALL_R, G_S_R, G_SWAP_R = make_palindromic_d4(k_root)
        tiles = _validate_partition(meta["tiles"], n, "tiles")
        _require(tiles == tiles[::-1] and all(1 <= w <= 3 for w in tiles), f"Invalid tiles={tiles} for n={n}")
        thr_audit = float(target) - 1e-6

        print(f"=== Pure-CPU Zero-Trust Verifier (v{fmt_ver}): {os.path.basename(npz_path)} ===", flush=True)
        print(f"  Claim   : Peaceable Queens a({n}) <= {target - 1} (excluding T={target})", flush=True)
        print(f"  SHA-256 : {digest}" + (" (MATCHED EXPECTED)" if expected is not None else ""), flush=True)
        print(f"  Layout  : H5={H5}, tiles={tiles}, threads={threads}", flush=True)

        vlib = ctypes.CDLL(verify_so)
        _require(vlib.pq_self_test() == 0, "libpq_verify.so self-test failed!")
        vlib.pq_audit_batch_mt.argtypes = [
            ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.POINTER(ctypes.c_int),
            ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
            ctypes.c_int,
        ]
        vlib.pq_audit_batch_mt.restype = ctypes.c_int
        vlib.pq_audit_batch_f32_mt.argtypes = [
            ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.POINTER(ctypes.c_int),
            ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
            ctypes.c_int,
        ]
        vlib.pq_audit_batch_f32_mt.restype = ctypes.c_int
        vlib.pq_audit_batch_i16_mt.argtypes = [
            ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.POINTER(ctypes.c_int),
            ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int16), ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
            ctypes.c_int,
        ]
        vlib.pq_audit_batch_i16_mt.restype = ctypes.c_int
        vlib.pq_sweep_orbits_mt.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
            ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_double, ctypes.c_int,
        ]
        vlib.pq_sweep_orbits_mt.restype = ctypes.c_int64
        vlib.pq_sweep_signed_mt.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
            ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.c_double, ctypes.c_int,
        ]
        vlib.pq_sweep_signed_mt.restype = ctypes.c_int64

        tw_c = (ctypes.c_int * len(tiles))(*tiles)

        def cpp_audit_f32_arrays(Hr, Hc, F_f32, dt_f64, p_f64, pin_s=0, pin_d=0, label="cert"):
            M = _validate_cert_triple(F_f32, dt_f64, p_f64, n, label)
            K = len(Hr) + len(Hc)
            if M == 0:
                return np.zeros((0,), np.float64), np.zeros((0, K), np.float64), np.zeros((0, K, K), np.float64)
            bc_a = np.empty(M, dtype=np.float64)
            lv_a = np.empty((M, K), dtype=np.float64)
            qm_a = np.empty((M, K, K), dtype=np.float64)
            Hr_c = (ctypes.c_int * len(Hr))(*Hr)
            Hc_c = (ctypes.c_int * len(Hc))(*Hc)
            CHUNK = 8192
            for s0 in range(0, M, CHUNK):
                s1 = min(M, s0 + CHUNK)
                mc = s1 - s0
                F_chunk = F_f32[s0:s1]
                _require(bool(np.all(np.isfinite(F_chunk))), f"Non-finite values in {label}_f32[{s0}:{s1}]")
                F_all = np.ascontiguousarray(F_chunk.reshape(mc, n * n * 10), dtype=np.float32)
                dt_all = np.ascontiguousarray(dt_f64[s0:s1], dtype=np.float64)
                p_all = np.ascontiguousarray(p_f64[s0:s1], dtype=np.float64)
                bc_c = np.empty(mc, dtype=np.float64)
                lv_c = np.empty((mc, K), dtype=np.float64)
                qm_c = np.empty((mc, K, K), dtype=np.float64)
                rc = vlib.pq_audit_batch_f32_mt(
                    mc, n, len(Hr), Hr_c, len(Hc), Hc_c, len(tiles), tw_c, pin_s, pin_d,
                    F_all.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    dt_all.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    p_all.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    bc_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    lv_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    qm_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    threads,
                )
                _require(rc == 0, f"C++ pq_audit_batch_f32_mt failed rc={rc} on {label} ({Hr}x{Hc}, pin=({pin_s},{pin_d}))")
                bc_a[s0:s1] = bc_c
                lv_a[s0:s1] = lv_c
                qm_a[s0:s1] = qm_c
            return bc_a, lv_a, qm_a

        def cpp_audit_q16_arrays(Hr, Hc, F_q16, F_scale, dt_f64, p_f64, pin_s=0, pin_d=0, label="cert"):
            M = _validate_cert_q16(F_q16, F_scale, dt_f64, p_f64, n, label)
            K = len(Hr) + len(Hc)
            if M == 0:
                return np.zeros((0,), np.float64), np.zeros((0, K), np.float64), np.zeros((0, K, K), np.float64)
            bc_a = np.empty(M, dtype=np.float64)
            lv_a = np.empty((M, K), dtype=np.float64)
            qm_a = np.empty((M, K, K), dtype=np.float64)
            Hr_c = (ctypes.c_int * len(Hr))(*Hr)
            Hc_c = (ctypes.c_int * len(Hc))(*Hc)
            CHUNK = 8192
            for s0 in range(0, M, CHUNK):
                s1 = min(M, s0 + CHUNK)
                mc = s1 - s0
                Fq_all = np.ascontiguousarray(F_q16[s0:s1].reshape(mc, n * n * 10), dtype=np.int16)
                Fs_all = np.ascontiguousarray(F_scale[s0:s1], dtype=np.float64)
                dt_all = np.ascontiguousarray(dt_f64[s0:s1], dtype=np.float64)
                p_all = np.ascontiguousarray(p_f64[s0:s1], dtype=np.float64)
                bc_c = np.empty(mc, dtype=np.float64)
                lv_c = np.empty((mc, K), dtype=np.float64)
                qm_c = np.empty((mc, K, K), dtype=np.float64)
                rc = vlib.pq_audit_batch_i16_mt(
                    mc, n, len(Hr), Hr_c, len(Hc), Hc_c, len(tiles), tw_c, pin_s, pin_d,
                    Fq_all.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                    Fs_all.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    dt_all.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    p_all.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    bc_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    lv_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    qm_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    threads,
                )
                _require(rc == 0, f"C++ pq_audit_batch_i16_mt failed rc={rc} on {label} ({Hr}x{Hc}, pin=({pin_s},{pin_d}))")
                bc_a[s0:s1] = bc_c
                lv_a[s0:s1] = lv_c
                qm_a[s0:s1] = qm_c
            return bc_a, lv_a, qm_a

        def cpp_audit_pool(prefix: str, Hr, Hc, pin_s=0, pin_d=0, audit_if_nonempty: bool = True):
            """Validate (and optionally C++-audit) a cert pool in v2 (f32) or v3 (q16 + f32 fallback)."""
            K = len(Hr) + len(Hc)
            f32, dt64, p64 = z[f"{prefix}_f32"], z[f"{prefix}_dt"], z[f"{prefix}_p"]
            nf = _validate_cert_triple(f32, dt64, p64, n, prefix)
            nq = 0
            q16 = qsc = qdt = qp = None
            if fmt_ver == 3:
                q16, qsc, qdt, qp = z[f"{prefix}_q16"], z[f"{prefix}_qscale"], z[f"{prefix}_qdt"], z[f"{prefix}_qp"]
                nq = _validate_cert_q16(q16, qsc, qdt, qp, n, prefix)
            total_m = nf + nq
            if total_m == 0 or not audit_if_nonempty:
                return total_m, np.zeros((0,), np.float64), np.zeros((0, K), np.float64), np.zeros((0, K, K), np.float64)
            parts_bc, parts_lv, parts_qm = [], [], []
            if nq > 0:
                b, l, q = cpp_audit_q16_arrays(Hr, Hc, q16, qsc, qdt, qp, pin_s, pin_d, label=prefix)
                parts_bc.append(b); parts_lv.append(l); parts_qm.append(q)
            if nf > 0:
                b, l, q = cpp_audit_f32_arrays(Hr, Hc, f32, dt64, p64, pin_s, pin_d, label=prefix)
                parts_bc.append(b); parts_lv.append(l); parts_qm.append(q)
            if len(parts_bc) == 1:
                return total_m, parts_bc[0], parts_lv[0], parts_qm[0]
            return (
                total_m,
                np.ascontiguousarray(np.concatenate(parts_bc, axis=0)),
                np.ascontiguousarray(np.concatenate(parts_lv, axis=0)),
                np.ascontiguousarray(np.concatenate(parts_qm, axis=0)),
            )

        # 1. Independently enumerate ALL non-trivial H_root orbits and sweep base certs:
        t1 = time.perf_counter()
        classes, S5, pops5 = enum_h5_orbits(n, target, H5)
        al = np.ones(len(S5), dtype=np.uint8)
        n_h5, bc_h5, lv_h5, qm_h5 = cpp_audit_pool("h5", H5, H5, 0, 0, audit_if_nonempty=True)
        killed_h5 = 0
        if n_h5 > 0:
            perms_c = np.ascontiguousarray(np.array(G_ALL_R, dtype=np.int32))
            S5_c = np.ascontiguousarray(S5, dtype=np.float64)
            killed_h5 = int(vlib.pq_sweep_orbits_mt(
                len(S5), K_root, S5_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                al.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                n_h5,
                bc_h5.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                lv_h5.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                qm_h5.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                len(G_ALL_R), perms_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                thr_audit, threads,
            ))
            del bc_h5, lv_h5, qm_h5
        print(
            f"  [1/3] Enumerated {len(classes)} classes ({len(S5):,d} orbits), audited {n_h5:,d} H5 certs "
            f"-> swept {killed_h5:,d}, {int(al.sum()):,d} remaining ({time.perf_counter()-t1:.2f}s)",
            flush=True,
        )

        # 2. Audit pinned central-diagonal cert pools:
        t2 = time.perf_counter()

        def cpu_check_signed_pool(S_rem, bc_a, lv_a, qm_a, perm_sgn_list):
            M = len(S_rem)
            if M == 0 or len(bc_a) == 0 or len(perm_sgn_list) == 0:
                return np.zeros(M, dtype=bool)
            K_dim = S_rem.shape[1]
            S_c = np.ascontiguousarray(S_rem, dtype=np.float64)
            al_c = np.ones(M, dtype=np.uint8)
            bc_c = np.ascontiguousarray(bc_a, dtype=np.float64)
            lv_c = np.ascontiguousarray(lv_a, dtype=np.float64)
            qm_c = np.ascontiguousarray(qm_a, dtype=np.float64)
            perms_c = np.ascontiguousarray(np.array([p for p, _ in perm_sgn_list], dtype=np.int32))
            signs_c = np.ascontiguousarray(np.array([1 if sgn > 0 else -1 for _, sgn in perm_sgn_list], dtype=np.int32))
            rc_k = int(vlib.pq_sweep_signed_mt(
                M, K_dim,
                S_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                al_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                len(bc_c),
                bc_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                lv_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                qm_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                len(perm_sgn_list),
                perms_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                signs_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                thr_audit, threads,
            ))
            _require(rc_k >= 0, f"C++ pq_sweep_signed_mt failed rc={rc_k}")
            return al_c == 0

        rem_b = np.flatnonzero(al)
        n_s, bc_s, lv_s, qm_s = cpp_audit_pool("s", H5, H5, +1, 0, audit_if_nonempty=(len(rem_b) > 0))
        if len(rem_b) > 0 and n_s > 0:
            S_rem = S5[rem_b]
            ok_sp = cpu_check_signed_pool(S_rem, bc_s, lv_s, qm_s, [(p, +1.0) for p in G_S_R])
            ok_sm = cpu_check_signed_pool(S_rem, bc_s, lv_s, qm_s, [(p, -1.0) for p in G_S_R])
            ok_dp = cpu_check_signed_pool(S_rem, bc_s, lv_s, qm_s, [(p, +1.0) for p in G_SWAP_R])
            ok_dm = cpu_check_signed_pool(S_rem, bc_s, lv_s, qm_s, [(p, -1.0) for p in G_SWAP_R])
            al[rem_b[(ok_sp & ok_sm) | (ok_dp & ok_dm)]] = 0
        del bc_s, lv_s, qm_s

        rem_b2 = np.flatnonzero(al)
        n_sds, bc_ss, lv_ss, qm_ss = cpp_audit_pool("sds", H5, H5, +1, +1, audit_if_nonempty=(len(rem_b2) > 0))
        n_sdo, bc_so, lv_so, qm_so = cpp_audit_pool("sdo", H5, H5, +1, -1, audit_if_nonempty=(len(rem_b2) > 0 and n_sds > 0))
        if len(rem_b2) > 0 and n_sds > 0 and n_sdo > 0:
            S_rem2 = S5[rem_b2]
            ok_pp = cpu_check_signed_pool(S_rem2, bc_ss, lv_ss, qm_ss, [(p, +1.0) for p in G_ALL_R])
            ok_mm = cpu_check_signed_pool(S_rem2, bc_ss, lv_ss, qm_ss, [(p, -1.0) for p in G_ALL_R])
            ok_pm = cpu_check_signed_pool(S_rem2, bc_so, lv_so, qm_so, [(p, +1.0) for p in G_S_R] + [(p, -1.0) for p in G_SWAP_R])
            ok_mp = cpu_check_signed_pool(S_rem2, bc_so, lv_so, qm_so, [(p, -1.0) for p in G_S_R] + [(p, +1.0) for p in G_SWAP_R])
            al[rem_b2[ok_pp & ok_mm & ok_pm & ok_mp]] = 0
        del bc_ss, lv_ss, qm_ss, bc_so, lv_so, qm_so
        print(f"  [2/3] Audited {n_s + n_sds + n_sdo:,d} pinned diagonal certs -> {int(al.sum()):,d} remaining ({time.perf_counter()-t2:.2f}s)", flush=True)

        # 3. Audit Stage-B1 tree certs + Dinic exact-flow trees + exact partition DAG:
        t3 = time.perf_counter()
        rem_tr = np.flatnonzero(al).tolist()
        n_tree_c = 0
        n_din = 0
        if rem_tr:
            sb_shapes_ser = json.loads(str(z["sb_shapes_json"]))
            _require(isinstance(sb_shapes_ser, list), "sb_shapes_json must be a list")
            sb_arr = {}
            seen_si: set[int] = set()
            for entry in sb_shapes_ser:
                _require(isinstance(entry, list) and len(entry) == 3, f"Invalid sb_shapes entry: {entry!r}")
                hr_l, hc_l, si = entry
                si_int = int(si)
                _require(si_int >= 0 and si_int not in seen_si, f"Invalid or duplicate sb shape index: {si_int}")
                seen_si.add(si_int)
                Hr_s = _validate_partition(hr_l, n, f"sb_{si_int}.Hr")
                Hc_s = _validate_partition(hc_l, n, f"sb_{si_int}.Hc")
                _require((Hr_s, Hc_s) not in sb_arr, f"Duplicate shape {(Hr_s, Hc_s)} in sb_shapes_json")
                req_sufs = ("f32", "dt", "p") if fmt_ver == 2 else ("f32", "dt", "p", "q16", "qscale", "qdt", "qp")
                for suf in req_sufs:
                    _require(f"sb_{si_int}_{suf}.npy" in members, f"Missing sb_{si_int}_{suf}.npy")
                m_sh, bca, lva, qma = cpp_audit_pool(f"sb_{si_int}", Hr_s, Hc_s, 0, 0, audit_if_nonempty=True)
                sb_arr[(Hr_s, Hc_s)] = (bca, lva, qma, shape_sym_perms(Hr_s, Hc_s))
                n_tree_c += m_sh

            splits_ser = json.loads(str(z["sb_splits_json"]))
            _require(isinstance(splits_ser, list), "sb_splits_json must be a list")
            sb_splits = {}
            for item in splits_ser:
                _require(isinstance(item, list) and len(item) == 5, f"Invalid split entry: {item!r}")
                a, b, c, d, rule = item
                _require(isinstance(rule, list) and len(rule) == 4, f"Invalid split rule: {rule!r}")
                key = (tuple(int(x) for x in a), tuple(int(x) for x in b), tuple(int(x) for x in c), tuple(int(x) for x in d))
                sb_splits[key] = tuple(int(x) for x in rule)

            dinic_nodes_ser = json.loads(str(z["dinic_nodes_json"]))
            _require(isinstance(dinic_nodes_ser, list), "dinic_nodes_json must be a list")
            sb_dinic_ok: set[tuple] = set()
            if dinic_nodes_ser:
                _require(bool(dinic_so) and os.path.isfile(dinic_so), "Dinic proofs present but --dinic-so missing!")
                dlib = ctypes.CDLL(dinic_so)
                _require(dlib.exact_self_test() == 0, "libexact_flow.so self-test failed!")
                dlib.exact_verify_tree.argtypes = [
                    ctypes.c_int, ctypes.c_int,
                    ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
                    ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
                    ctypes.POINTER(ctypes.c_int32), ctypes.c_int, ctypes.POINTER(ctypes.c_int),
                ]
                dlib.exact_verify_tree.restype = ctypes.c_int
                offs = z["dinic_offs"]
                streams = z["dinic_streams"]
                _require(offs.ndim == 1 and len(offs) == len(dinic_nodes_ser) + 1, "dinic_offs length mismatch")
                _require(streams.ndim == 1 and streams.dtype == np.int32, "dinic_streams must be 1D int32")
                _require(int(offs[0]) == 0 and bool(np.all(offs[1:] >= offs[:-1])) and int(offs[-1]) <= len(streams),
                         "dinic_offs out of range or non-monotonic")
                dinic_items = []
                for di, entry in enumerate(dinic_nodes_ser):
                    _require(isinstance(entry, list) and len(entry) == 4, f"Invalid dinic node entry: {entry!r}")
                    hr_l, hc_l, pr_l, pc_l = entry
                    Hr_d = _validate_partition(hr_l, n, f"dinic[{di}].Hr")
                    Hc_d = _validate_partition(hc_l, n, f"dinic[{di}].Hc")
                    pr_d = tuple(int(x) for x in pr_l)
                    pc_d = tuple(int(x) for x in pc_l)
                    _require(len(pr_d) == len(Hr_d) and len(pc_d) == len(Hc_d), f"dinic[{di}] pop/block len mismatch")
                    nd = (Hr_d, Hc_d, pr_d, pc_d)
                    st_c = np.ascontiguousarray(streams[int(offs[di]):int(offs[di + 1])], dtype=np.int32)
                    dinic_items.append((nd, st_c))

                def _ver_one_dinic(item):
                    nd, st_c = item
                    Hr_d, Hc_d, pr_d, pc_d = nd
                    Hr_c = (ctypes.c_int * len(Hr_d))(*Hr_d)
                    pr_c = (ctypes.c_int * len(pr_d))(*pr_d)
                    Hc_c = (ctypes.c_int * len(Hc_d))(*Hc_d)
                    pc_c = (ctypes.c_int * len(pc_d))(*pc_d)
                    vstats = (ctypes.c_int * 2)()
                    vrc = dlib.exact_verify_tree(
                        n, target, len(Hr_d), Hr_c, pr_c, len(Hc_d), Hc_c, pc_c,
                        st_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(st_c), vstats,
                    )
                    return nd, int(vrc)

                if threads > 1 and len(dinic_items) > 1:
                    with ThreadPoolExecutor(max_workers=min(threads, len(dinic_items))) as pool:
                        dinic_res = list(pool.map(_ver_one_dinic, dinic_items))
                else:
                    dinic_res = [_ver_one_dinic(it) for it in dinic_items]
                for nd, vrc in dinic_res:
                    _require(vrc == 0, f"Dinic verify failed rc={vrc} on {nd}")
                    sb_dinic_ok.add(nd)
                    n_din += 1

            # Pre-sweep all reachable tree nodes per shape in C++ (exact FP64-confirmed SIMD sweeper):
            cand_by_sh: dict[tuple, list[tuple]] = {}
            seen_pre: set[tuple] = set()
            stk_pre: list[tuple] = []
            for oi in rem_tr:
                pop_k = tuple(int(x) for x in pops5[oi])
                cn0 = canon_node(H5, H5, pop_k[:k_root], pop_k[k_root:])
                if cn0 not in seen_pre:
                    seen_pre.add(cn0)
                    stk_pre.append(cn0)
            while stk_pre:
                cn = stk_pre.pop()
                if cn in sb_dinic_ok:
                    continue
                Hr_s, Hc_s, pr, pc = cn
                if (Hr_s, Hc_s) in sb_arr and len(sb_arr[(Hr_s, Hc_s)][0]) > 0:
                    cand_by_sh.setdefault((Hr_s, Hc_s), []).append(cn)
                if cn in sb_splits:
                    axis, idx, w1, w2 = sb_splits[cn]
                    if axis == 0 and 0 <= idx < len(Hr_s) and w1 > 0 and w2 > 0 and w1 + w2 == Hr_s[idx]:
                        u = pr[idx]
                        Hr_n = Hr_s[:idx] + (w1, w2) + Hr_s[idx + 1:]
                        for u1 in range(max(0, u - w2), min(w1, u) + 1):
                            cch = canon_node(Hr_n, Hc_s, pr[:idx] + (u1, u - u1) + pr[idx + 1:], pc)
                            if cch not in seen_pre:
                                seen_pre.add(cch)
                                stk_pre.append(cch)
                    elif axis == 1 and 0 <= idx < len(Hc_s) and w1 > 0 and w2 > 0 and w1 + w2 == Hc_s[idx]:
                        u = pc[idx]
                        Hc_n = Hc_s[:idx] + (w1, w2) + Hc_s[idx + 1:]
                        for u1 in range(max(0, u - w2), min(w1, u) + 1):
                            cch = canon_node(Hr_s, Hc_n, pr, pc[:idx] + (u1, u - u1) + pc[idx + 1:])
                            if cch not in seen_pre:
                                seen_pre.add(cch)
                                stk_pre.append(cch)

            sb_cert_ok: set[tuple] = set()
            for (Hr_s, Hc_s), nodes_sh in cand_by_sh.items():
                bcs, lvs, qms, syms = sb_arr[(Hr_s, Hc_s)]
                K_sh = len(Hr_s) + len(Hc_s)
                S_sh = np.ascontiguousarray(
                    np.stack([pops_to_spin(Hr_s, Hc_s, pr, pc) for _, _, pr, pc in nodes_sh], axis=0),
                    dtype=np.float64,
                )
                al_sh = np.ones(len(nodes_sh), dtype=np.uint8)
                perms_c = np.ascontiguousarray(np.array(syms, dtype=np.int32))
                rc_k = int(vlib.pq_sweep_orbits_mt(
                    len(nodes_sh), K_sh,
                    S_sh.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    al_sh.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    len(bcs),
                    bcs.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    lvs.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    qms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    len(syms), perms_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    thr_audit, threads,
                ))
                _require(rc_k >= 0, f"C++ pq_sweep_orbits_mt failed rc={rc_k} on Stage-B1 shape {(Hr_s, Hc_s)}")
                for ni, nd_sh in enumerate(nodes_sh):
                    if al_sh[ni] == 0:
                        sb_cert_ok.add(nd_sh)

            ver_memo: set[tuple] = set()
            in_stk: set[tuple] = set()

            def verify_rec(raw_nd):
                cn = canon_node(*raw_nd)
                if cn in ver_memo:
                    return
                _require(cn not in in_stk, f"Cycle detected in partition DAG at {cn}")
                if cn in sb_dinic_ok or cn in sb_cert_ok:
                    ver_memo.add(cn)
                    return
                Hr_s, Hc_s, pr, pc = cn
                _require(cn in sb_splits, f"Uncovered node in Stage-B1 partition DAG: {cn}")
                in_stk.add(cn)
                axis, idx, w1, w2 = sb_splits[cn]
                _require(axis in (0, 1), f"Invalid split axis {axis} at {cn}")
                if axis == 0:
                    _require(0 <= idx < len(Hr_s) and w1 > 0 and w2 > 0 and w1 + w2 == Hr_s[idx], f"Invalid row split at {cn}")
                    u = pr[idx]
                    Hr_n = Hr_s[:idx] + (w1, w2) + Hr_s[idx + 1:]
                    req = [(Hr_n, Hc_s, pr[:idx] + (u1, u - u1) + pr[idx + 1:], pc) for u1 in range(max(0, u - w2), min(w1, u) + 1)]
                else:
                    _require(0 <= idx < len(Hc_s) and w1 > 0 and w2 > 0 and w1 + w2 == Hc_s[idx], f"Invalid col split at {cn}")
                    u = pc[idx]
                    Hc_n = Hc_s[:idx] + (w1, w2) + Hc_s[idx + 1:]
                    req = [(Hr_s, Hc_n, pr, pc[:idx] + (u1, u - u1) + pc[idx + 1:]) for u1 in range(max(0, u - w2), min(w1, u) + 1)]
                for ch in req:
                    verify_rec(ch)
                in_stk.remove(cn)
                ver_memo.add(cn)

            for oi in rem_tr:
                pop_k = tuple(int(x) for x in pops5[oi])
                verify_rec((H5, H5, pop_k[:k_root], pop_k[k_root:]))
                al[oi] = 0
            print(f"  [3/3] Audited {n_tree_c:,d} tree certs + {n_din:,d} Dinic streams -> {int(al.sum())} alive ({time.perf_counter()-t3:.2f}s)", flush=True)

    _require(int(al.sum()) == 0, f"FAILED: {int(al.sum())} orbits still alive!")
    dt_all = time.perf_counter() - t0
    pos_ctrl = None
    if lower_bounds_txt:
        _require(os.path.isfile(lower_bounds_txt), f"Lower-bound witness file not found: {lower_bounds_txt}")
        pos_ctrl = verify_lower_bound_board(lower_bounds_txt, n, target - 1)
        print(
            f"  [POS-CTRL] Verified {n}x{n} construction with {pos_ctrl['white_queens']}W + "
            f"{pos_ctrl['black_queens']}B queens, 0 attacks -> a({n}) == {target - 1} EXACT!",
            flush=True,
        )

    receipt = dict(
        status="VERIFIED_ZERO_TRUST",
        n=n,
        excluded_target=target,
        proven_upper_bound=target - 1,
        exact_value=(target - 1 if pos_ctrl is not None else None),
        positive_control=pos_ctrl,
        archive=os.path.basename(npz_path),
        archive_sha256=digest,
        archive_bytes=os.path.getsize(npz_path),
        H5=list(H5),
        tiles=list(tiles),
        classes_total=len(classes),
        orbits_total=len(S5),
        orbits_alive=0,
        certs_h5=n_h5,
        certs_s_pin=n_s,
        certs_sd_pin=n_sds + n_sdo,
        certs_tree=n_tree_c,
        dinic_trees=n_din,
        verify_sec=round(dt_all, 3),
        threads=threads,
    )
    if receipt_out:
        with open(receipt_out, "w", encoding="utf-8") as f:
            json.dump(receipt, f, indent=2)
    print(f"\n[VERIFIED_ZERO_TRUST] a({n}) <= {target - 1} (T={target}) | 0/{len(S5):,d} alive | verify={dt_all:.2f}s", flush=True)
    return receipt


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.dirname(here)
    default_lb = os.path.join(repo_root, "data", "lower_bounds_12_30.txt")

    ap = argparse.ArgumentParser(description="Pure-CPU zero-trust verifier for generalized peaceable-queens SDP archives.")
    ap.add_argument("npz_path", type=str, help="Path to pq_n{N}_T{T}.npz archive")
    ap.add_argument("--verify-so", type=str, default=os.path.join(here, "libpq_verify.so"))
    ap.add_argument("--dinic-so", type=str, default=os.path.join(here, "libexact_flow.so"))
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--receipt-out", type=str, default=None)
    ap.add_argument("--lower-bounds", "--kamenetsky-txt", dest="lower_bounds_txt", type=str,
                    default=(default_lb if os.path.isfile(default_lb) else None),
                    help="Lower-bound witness file for positive-control exactness check")
    ap.add_argument("--no-lower-bounds", action="store_true", help="Skip lower-bound positive control")
    ap.add_argument("--expect-sha256", type=str, default=None, help="Fail fast if archive SHA-256 does not match")
    ap.add_argument("--sha256sums", type=str, default=None, help="Path to SHA256SUMS file to verify archive digest against")
    args = ap.parse_args()

    lb = None if args.no_lower_bounds else args.lower_bounds_txt
    verify_archive(
        args.npz_path,
        args.verify_so,
        args.dinic_so,
        threads=args.threads,
        receipt_out=args.receipt_out,
        lower_bounds_txt=lb,
        expect_sha256=args.expect_sha256,
        sha256sums_path=args.sha256sums,
    )


if __name__ == "__main__":
    main()
