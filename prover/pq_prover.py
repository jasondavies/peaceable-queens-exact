#!/usr/bin/env python3
"""Generalized Fast Zero-Trust GPU ker(E) SDP + Tiled + Dinic Prover for Arbitrary n (16 <= n <= 40).

Key speedups over the initial 20x20 H4 prototype:
  1. Palindromic H5 (5 blocks/axis, w/n = 20%) matching our a(49) architecture -> eliminates >99% at Depth 0!
  2. Zero-autograd analytic gradient for T2x2 (all even n) + fast parity-factored {2,3}-tile support (all odd n).
  3. Parent -> child warm-start propagation in Stage B (cuts cold-start 300 iters -> ~100 iters!).
  4. Per-instance early-stop (converged below T-0.12) & early-abandon (stalled well above T) inside batched L-BFGS!
  5. Exact S_{n-1} and (S_{n-1}, D_{n-1}) central diagonal splitting (Stage B0) + canonicalized, sibling-swept
     Stage B1 block-split tree + multi-threaded C++ Dinic exact-flow fallback (liba49_exact_flow.so) at deep nodes!
  6. Compact proof archive (.npz) + independent pure-CPU C++ zero-trust verification via libpq_verify.so!
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import ctypes
import gc
import hashlib
from itertools import product
import json
import math
import os
import pathlib
import time
import zipfile
import numpy as np
import torch

STATES16 = list(product([-1.0, 1.0], repeat=4))
M10_NP = np.array(
    [[R, C, R * C, S, R * S, C * S, D, R * D, C * D, S * D] for R, C, S, D in STATES16],
    dtype=np.float64,
)
W16_NP = np.array([1.0 if st == (1.0, 1.0, 1.0, 1.0) else 0.0 for st in STATES16], dtype=np.float64)
B16_NP = np.array([1.0 if st == (-1.0, -1.0, -1.0, -1.0) else 0.0 for st in STATES16], dtype=np.float64)

S_POS_MASK = np.array([0.0 if (st & 2) else -1e4 for st in range(16)], dtype=np.float64)
S_NEG_MASK = np.array([0.0 if not (st & 2) else -1e4 for st in range(16)], dtype=np.float64)
D_POS_MASK = np.array([0.0 if (st & 1) else -1e4 for st in range(16)], dtype=np.float64)
D_NEG_MASK = np.array([0.0 if not (st & 1) else -1e4 for st in range(16)], dtype=np.float64)

G16_H5 = [
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9), (4, 3, 2, 1, 0, 5, 6, 7, 8, 9),
    (0, 1, 2, 3, 4, 9, 8, 7, 6, 5), (4, 3, 2, 1, 0, 9, 8, 7, 6, 5),
    (5, 6, 7, 8, 9, 0, 1, 2, 3, 4), (5, 6, 7, 8, 9, 4, 3, 2, 1, 0),
    (9, 8, 7, 6, 5, 0, 1, 2, 3, 4), (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
]
# Subgroups of G16_H5 for central diagonals S_{n-1} (r+c=n-1) and D_{n-1} (r-c=0):
# G_S fixes S_{n-1} and D_{n-1} individually; G_SWAP swaps S_{n-1} <-> D_{n-1}.
G_S_H5 = [
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9), (4, 3, 2, 1, 0, 9, 8, 7, 6, 5),
    (5, 6, 7, 8, 9, 0, 1, 2, 3, 4), (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
]
G_SWAP_H5 = [
    (4, 3, 2, 1, 0, 5, 6, 7, 8, 9), (0, 1, 2, 3, 4, 9, 8, 7, 6, 5),
    (5, 6, 7, 8, 9, 4, 3, 2, 1, 0), (9, 8, 7, 6, 5, 0, 1, 2, 3, 4),
]


def inv_perm(p: tuple[int, ...]) -> tuple[int, ...]:
    inv = [0] * len(p)
    for i, v in enumerate(p):
        inv[v] = i
    return tuple(inv)


def make_palindromic_d4(k: int):
    """Return (G_ALL, G_S, G_SWAP) for any symmetric palindromic k-block partition H x H (k >= 2).
    G_S (4 perms) fixes S_{n-1} and D_{n-1} individually; G_SWAP (4 perms) swaps S_{n-1} <-> D_{n-1}.
    """
    r_id = list(range(k)); r_rev = list(range(k - 1, -1, -1))
    c_id = [k + j for j in range(k)]; c_rev = [k + j for j in range(k - 1, -1, -1)]
    g_s = [tuple(r_id + c_id), tuple(r_rev + c_rev), tuple(c_id + r_id), tuple(c_rev + r_rev)]
    g_swap = [tuple(r_rev + c_id), tuple(r_id + c_rev), tuple(c_id + r_rev), tuple(c_rev + r_id)]
    return g_s + g_swap, g_s, g_swap


def default_h4(n: int) -> tuple[int, ...]:
    assert n % 2 == 0
    q, r = divmod(n, 4)
    pat = (0, 0, 0, 0) if r == 0 else (0, 1, 1, 0)
    H = tuple(q + x for x in pat)
    assert sum(H) == n and H == H[::-1]
    return H


def default_h5(n: int) -> tuple[int, ...]:
    q, r = divmod(n, 5)
    pat = {0: (0, 0, 0, 0, 0), 1: (0, 0, 1, 0, 0), 2: (0, 1, 0, 1, 0), 3: (1, 0, 1, 0, 1), 4: (1, 1, 0, 1, 1)}[r]
    H = tuple(q + x for x in pat)
    assert sum(H) == n and H == H[::-1]
    return H


def default_tiles(n: int) -> tuple[int, ...]:
    """Palindromic {2, 3} tile partition of n (100% D4-symmetric)."""
    if n % 2 == 0:
        tw = (2,) * (n // 2)
    elif (n - 3) % 4 == 0:
        k = (n - 3) // 4
        tw = (2,) * k + (3,) + (2,) * k
    else:
        assert n >= 9 and (n - 9) % 4 == 0
        k = (n - 9) // 4
        tw = (2,) * k + (3, 3, 3) + (2,) * k
    assert sum(tw) == n and tw == tw[::-1]
    return tw


def shape_sym_perms(Hr: tuple[int, ...], Hc: tuple[int, ...]) -> list[tuple[int, ...]]:
    kr, kc = len(Hr), len(Hc)
    r_id = list(range(kr)); r_rev = list(range(kr - 1, -1, -1))
    c_id = [kr + j for j in range(kc)]; c_rev = [kr + j for j in range(kc - 1, -1, -1)]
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
                cands.append((Hr_t, Hc_t, tuple(w - u for w, u in zip(Hr_t, pr_t)), tuple(w - u for w, u in zip(Hc_t, pc_t))))
    return min(cands)


def pops_to_spin(Hr, Hc, pr, pc) -> np.ndarray:
    return np.array([w - 2 * u for w, u in zip(Hr + Hc, pr + pc)], dtype=np.float64)


def enum_h5_orbits(n: int, target: int, H_root: tuple[int, ...]):
    """Fast vectorized canonical orbit enumeration for any palindromic H_root x H_root (e.g. H4 or H5)."""
    k = len(H_root); K = 2 * k
    assert k >= 2 and sum(H_root) == n and H_root == H_root[::-1]
    g_all, _, _ = make_palindromic_d4(k)
    classes = [
        (r, c) for r in range(n + 1) for c in range(r, n + 1)
        if r + c <= n and r * c >= target and (n - r) * (n - c) >= target
    ]
    by_sum = {s: [] for s in range(n + 1)}
    for u in product(*(range(w + 1) for w in H_root)):
        by_sum[sum(u)].append(u)
    by_sum_np = {s: np.array(v, dtype=np.int16) for s, v in by_sum.items() if v}

    base = int(max(H_root) + 1)
    pw = np.array([base ** (K - 1 - j) for j in range(K)], dtype=np.int64)
    H_2k = np.array(H_root + H_root, dtype=np.int16)
    uniq_sets = []
    for r, c in classes:
        ur = by_sum_np[r]; uc = by_sum_np[c]; nr, nc = len(ur), len(uc)
        pair = np.empty((nr * nc, K), dtype=np.int16)
        pair[:, :k] = np.repeat(ur, nc, axis=0)
        pair[:, k:] = np.tile(uc, (nr, 1))
        best_code = np.full(len(pair), np.iinfo(np.int64).max, dtype=np.int64)
        for p in g_all:
            tp = pair[:, list(p)]
            best_code = np.minimum(best_code, np.minimum(tp @ pw, (H_2k - tp) @ pw))
        uniq_sets.append(np.unique(best_code))
    uniq_codes = np.unique(np.concatenate(uniq_sets, axis=0))
    pops = np.empty((len(uniq_codes), K), dtype=np.int16)
    rem = uniq_codes.copy()
    for j in range(K - 1, -1, -1):
        pops[:, j] = rem % base
        rem //= base
    S_root = (H_2k[None, :] - 2 * pops).astype(np.float64)
    return classes, S_root, pops


def build_hybrid_tile_specs(n: int, tile_widths: tuple[int, ...], device):
    """Split tiles into:
      1) cell_idx_2x2 [nt2, 4] for zero-autograd analytic 2x2 evaluator (covers ~85% of tiles on odd n!),
      2) rest_cells_global [n_rest] + rest_tile_specs (remapped to 0..n_rest-1) for {2x3, 3x2, 3x3} tiles.
    """
    starts = []
    pos = 0
    for w in tile_widths:
        starts.append(pos); pos += w
    assert pos == n
    coords_2x2 = []
    groups_rest: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for y0, h in zip(starts, tile_widths):
        for x0, w in zip(starts, tile_widths):
            if h == 2 and w == 2:
                coords_2x2.append((y0, x0))
            else:
                groups_rest.setdefault((h, w), []).append((y0, x0))

    c2_list = [[(y0 + i) * n + (x0 + j) for i in range(2) for j in range(2)] for y0, x0 in coords_2x2]
    cell_idx_2x2 = torch.tensor(c2_list, device=device, dtype=torch.long) if c2_list else torch.zeros((0, 4), device=device, dtype=torch.long)

    rest_cells = []
    global_to_loc = {}
    for (h, w), coords in sorted(groups_rest.items()):
        for y0, x0 in coords:
            for i in range(h):
                for j in range(w):
                    g = (y0 + i) * n + (x0 + j)
                    if g not in global_to_loc:
                        global_to_loc[g] = len(rest_cells)
                        rest_cells.append(g)
    rest_cells_global = torch.tensor(rest_cells, device=device, dtype=torch.long)
    # Sanity check: exact disjoint partition of all n*n cells!
    all_seen = [c for row in c2_list for c in row] + rest_cells
    assert len(all_seen) == n * n and len(set(all_seen)) == n * n

    rest_specs = []
    for (h, w), coords in sorted(groups_rest.items()):
        cell_idx = [[global_to_loc[(y0 + i) * n + (x0 + j)] for i in range(h) for j in range(w)] for y0, x0 in coords]
        cell_idx_t = torch.tensor(cell_idx, device=device, dtype=torch.long)
        n_rc = 1 << (h + w); ns = h + w - 1; nd = h + w - 1
        par_data = []
        for par in (0, 1):
            s_list = [s for s in range(par, ns, 2)]
            d_list = [d for d in range(nd) if ((d - (w - 1)) & 1) == par]
            if not s_list or not d_list:
                continue
            n_sm = 1 << len(s_list)
            dl_tables = []
            for d in d_list:
                cells_on_d = []
                for i in range(h):
                    j = i - (d - (w - 1))
                    if 0 <= j < w:
                        sk = ((i + j) - par) >> 1
                        loc_c = i * w + j
                        rc_arr = np.arange(n_rc, dtype=np.int64)[:, None, None]
                        sm_arr = np.arange(n_sm, dtype=np.int64)[None, :, None]
                        db_arr = np.arange(2, dtype=np.int64)[None, None, :]
                        st = ((rc_arr >> i) & 1) * 8 + ((rc_arr >> (h + j)) & 1) * 4 + ((sm_arr >> sk) & 1) * 2 + db_arr
                        cells_on_d.append((loc_c, torch.tensor(st, device=device, dtype=torch.long)))
                if cells_on_d:
                    dl_tables.append(cells_on_d)
            par_data.append((n_rc, n_sm, dl_tables))
        rest_specs.append((h, w, cell_idx_t, par_data))
    return cell_idx_2x2, rest_cells_global, rest_specs


def eval_t2x2_list_analytic(Z_cells: torch.Tensor, cell_idx_2x2: torch.Tensor, tau: float | None, need_prob: bool):
    """ZERO-AUTOGRAD exact parity-factored 2x2 tile LSE/max + marginals for an arbitrary list of 2x2 tiles [nt, 4]."""
    B = Z_cells.shape[0]
    nt = cell_idx_2x2.shape[0]
    if nt == 0:
        return Z_cells.new_zeros((B,)), (Z_cells.new_zeros((B, 0, 4, 16)) if need_prob else None)
    Zt = Z_cells[:, cell_idx_2x2, :].view(B, nt, 4, 2, 2, 2, 2)
    z00 = Zt[:, :, 0]; z01 = Zt[:, :, 1]; z10 = Zt[:, :, 2]; z11 = Zt[:, :, 3]

    if tau is None:
        e00 = z00.max(dim=4).values; e11 = z11.max(dim=4).values
        even = (e00[:, :, :, None, :, None, :] + e11[:, :, None, :, None, :, :]).max(dim=6).values
        o01 = z01.max(dim=5).values; o10 = z10.max(dim=5).values
        odd = (o01[:, :, :, None, None, :, :] + o10[:, :, None, :, :, None, :]).max(dim=6).values
        return (even + odd).reshape(B, nt, 16).max(dim=2).values.sum(dim=1), None

    inv_tau = 1.0 / float(tau)
    m00 = z00.max(dim=4, keepdim=True).values; x00 = torch.exp((z00 - m00) * inv_tau); s00 = x00.sum(dim=4, keepdim=True)
    e00 = m00.squeeze(4) + tau * torch.log(s00.squeeze(4))
    m11 = z11.max(dim=4, keepdim=True).values; x11 = torch.exp((z11 - m11) * inv_tau); s11 = x11.sum(dim=4, keepdim=True)
    e11 = m11.squeeze(4) + tau * torch.log(s11.squeeze(4))
    e_sum = e00[:, :, :, None, :, None, :] + e11[:, :, None, :, None, :, :]
    mde = e_sum.max(dim=6, keepdim=True).values; xde = torch.exp((e_sum - mde) * inv_tau); sde = xde.sum(dim=6, keepdim=True)
    even = mde.squeeze(6) + tau * torch.log(sde.squeeze(6))

    m01 = z01.max(dim=5, keepdim=True).values; x01 = torch.exp((z01 - m01) * inv_tau); s01 = x01.sum(dim=5, keepdim=True)
    o01 = m01.squeeze(5) + tau * torch.log(s01.squeeze(5))
    m10 = z10.max(dim=5, keepdim=True).values; x10 = torch.exp((z10 - m10) * inv_tau); s10 = x10.sum(dim=5, keepdim=True)
    o10 = m10.squeeze(5) + tau * torch.log(s10.squeeze(5))
    o_sum = o01[:, :, :, None, None, :, :] + o10[:, :, None, :, :, None, :]
    mso = o_sum.max(dim=6, keepdim=True).values; xso = torch.exp((o_sum - mso) * inv_tau); sso = xso.sum(dim=6, keepdim=True)
    odd = mso.squeeze(6) + tau * torch.log(sso.squeeze(6))

    rc_sum = (even + odd).reshape(B, nt, 16)
    mrc = rc_sum.max(dim=2, keepdim=True).values; xrc = torch.exp((rc_sum - mrc) * inv_tau); src = xrc.sum(dim=2, keepdim=True)
    u0 = (mrc.squeeze(2) + tau * torch.log(src.squeeze(2))).sum(dim=1)
    if not need_prob:
        return u0, None

    p_rc = (xrc / src).view(B, nt, 2, 2, 2, 2)
    w_de = p_rc.unsqueeze(6) * (xde / sde)
    w_so = p_rc.unsqueeze(6) * (xso / sso)
    prob00 = w_de.sum(dim=(3, 5)).unsqueeze(4) * (x00 / s00)
    prob11 = w_de.sum(dim=(2, 4)).unsqueeze(4) * (x11 / s11)
    prob01 = w_so.sum(dim=(3, 4)).unsqueeze(5) * (x01 / s01)
    prob10 = w_so.sum(dim=(2, 5)).unsqueeze(5) * (x10 / s10)
    prob4 = torch.stack([
        prob00.reshape(B, nt, 16), prob01.reshape(B, nt, 16),
        prob10.reshape(B, nt, 16), prob11.reshape(B, nt, 16),
    ], dim=2)
    return u0, prob4


def eval_tiles_general_torch(Z_cells: torch.Tensor, tile_specs, tau: float | None) -> torch.Tensor:
    B = Z_cells.shape[0]
    total = Z_cells.new_zeros((B,))
    for h, w, cell_idx_t, par_data in tile_specs:
        Z_g = Z_cells[:, cell_idx_t, :]
        T_cnt = cell_idx_t.shape[0]
        rc_acc = None
        for n_rc, n_sm, dl_tables in par_data:
            sm_acc = Z_cells.new_zeros((B, T_cnt, n_rc, n_sm))
            for cells_on_d in dl_tables:
                d_val = None
                for loc_c, st_tab in cells_on_d:
                    v = Z_g[:, :, loc_c, :][:, :, st_tab]
                    d_val = v if d_val is None else (d_val + v)
                if tau is None:
                    d_red = d_val.max(dim=-1).values
                else:
                    mx = d_val.max(dim=-1, keepdim=True).values
                    d_red = mx.squeeze(-1) + tau * torch.log(torch.exp((d_val - mx) / tau).sum(dim=-1))
                sm_acc = sm_acc + d_red
            if tau is None:
                par_red = sm_acc.max(dim=-1).values
            else:
                mx = sm_acc.max(dim=-1, keepdim=True).values
                par_red = mx.squeeze(-1) + tau * torch.log(torch.exp((sm_acc - mx) / tau).sum(dim=-1))
            rc_acc = par_red if rc_acc is None else (rc_acc + par_red)
        if tau is None:
            tile_red = rc_acc.max(dim=-1).values
        else:
            mx = rc_acc.max(dim=-1, keepdim=True).values
            tile_red = mx.squeeze(-1) + tau * torch.log(torch.exp((rc_acc - mx) / tau).sum(dim=-1))
        total = total + tile_red.sum(dim=1)
    return total


def eval_t2x2_analytic(Z_cells: torch.Tensor, n: int, tau: float | None, need_prob: bool):
    """ZERO-AUTOGRAD exact parity-factored 2x2 tile LSE/max + exact marginal cell probabilities [B, n*n, 16]!
    Works for ANY even n (100% vectorized, ~2.5x faster than PyTorch autograd!).
    """
    B = Z_cells.shape[0]
    nh = n // 2
    nt = nh * nh
    # [B, nh, 2, nh, 2, 2(R), 2(C), 2(S), 2(D)] -> [B, nt, 2(dy), 2(dx), 2(R), 2(C), 2(S), 2(D)]
    Zt = Z_cells.view(B, nh, 2, nh, 2, 2, 2, 2, 2).permute(0, 1, 3, 2, 4, 5, 6, 7, 8).reshape(B, nt, 2, 2, 2, 2, 2, 2)
    z00 = Zt[:, :, 0, 0]; z11 = Zt[:, :, 1, 1]
    z01 = Zt[:, :, 0, 1]; z10 = Zt[:, :, 1, 0]

    if tau is None:
        e00 = z00.max(dim=4).values
        e11 = z11.max(dim=4).values
        even = (e00[:, :, :, None, :, None, :] + e11[:, :, None, :, None, :, :]).max(dim=6).values
        o01 = z01.max(dim=5).values
        o10 = z10.max(dim=5).values
        odd = (o01[:, :, :, None, None, :, :] + o10[:, :, None, :, :, None, :]).max(dim=6).values
        return (even + odd).reshape(B, nt, 16).max(dim=2).values.sum(dim=1), None

    inv_tau = 1.0 / float(tau)
    # Even parity: (0,0) and (1,1) share D, independent S:
    m00 = z00.max(dim=4, keepdim=True).values; x00 = torch.exp((z00 - m00) * inv_tau); s00 = x00.sum(dim=4, keepdim=True)
    e00 = m00.squeeze(4) + tau * torch.log(s00.squeeze(4))
    m11 = z11.max(dim=4, keepdim=True).values; x11 = torch.exp((z11 - m11) * inv_tau); s11 = x11.sum(dim=4, keepdim=True)
    e11 = m11.squeeze(4) + tau * torch.log(s11.squeeze(4))
    e_sum = e00[:, :, :, None, :, None, :] + e11[:, :, None, :, None, :, :]  # [B, nt, R0, R1, C0, C1, D]
    mde = e_sum.max(dim=6, keepdim=True).values; xde = torch.exp((e_sum - mde) * inv_tau); sde = xde.sum(dim=6, keepdim=True)
    even = mde.squeeze(6) + tau * torch.log(sde.squeeze(6))                 # [B, nt, R0, R1, C0, C1]

    # Odd parity: (0,1) and (1,0) share S, independent D:
    m01 = z01.max(dim=5, keepdim=True).values; x01 = torch.exp((z01 - m01) * inv_tau); s01 = x01.sum(dim=5, keepdim=True)
    o01 = m01.squeeze(5) + tau * torch.log(s01.squeeze(5))
    m10 = z10.max(dim=5, keepdim=True).values; x10 = torch.exp((z10 - m10) * inv_tau); s10 = x10.sum(dim=5, keepdim=True)
    o10 = m10.squeeze(5) + tau * torch.log(s10.squeeze(5))
    o_sum = o01[:, :, :, None, None, :, :] + o10[:, :, None, :, :, None, :]  # [B, nt, R0, R1, C0, C1, S]
    mso = o_sum.max(dim=6, keepdim=True).values; xso = torch.exp((o_sum - mso) * inv_tau); sso = xso.sum(dim=6, keepdim=True)
    odd = mso.squeeze(6) + tau * torch.log(sso.squeeze(6))                  # [B, nt, R0, R1, C0, C1]

    rc_sum = (even + odd).reshape(B, nt, 16)
    mrc = rc_sum.max(dim=2, keepdim=True).values; xrc = torch.exp((rc_sum - mrc) * inv_tau); src = xrc.sum(dim=2, keepdim=True)
    u0 = (mrc.squeeze(2) + tau * torch.log(src.squeeze(2))).sum(dim=1)
    if not need_prob:
        return u0, None

    p_rc = (xrc / src).view(B, nt, 2, 2, 2, 2)  # [B, nt, R0, R1, C0, C1]
    w_de = p_rc.unsqueeze(6) * (xde / sde)      # [B, nt, R0, R1, C0, C1, D]
    w_so = p_rc.unsqueeze(6) * (xso / sso)      # [B, nt, R0, R1, C0, C1, S]

    prob00 = w_de.sum(dim=(3, 5)).unsqueeze(4) * (x00 / s00)  # [B, nt, R0, C0, S0, D]
    prob11 = w_de.sum(dim=(2, 4)).unsqueeze(4) * (x11 / s11)  # [B, nt, R1, C1, S2, D]
    prob01 = w_so.sum(dim=(3, 4)).unsqueeze(5) * (x01 / s01)  # [B, nt, R0, C1, S1, D]
    prob10 = w_so.sum(dim=(2, 5)).unsqueeze(5) * (x10 / s10)  # [B, nt, R1, C0, S1, D]

    # Reassemble [B, nt, 2(dy), 2(dx), 16] -> [B, n*n, 16]:
    row0 = torch.stack([prob00.reshape(B, nt, 16), prob01.reshape(B, nt, 16)], dim=2)
    row1 = torch.stack([prob10.reshape(B, nt, 16), prob11.reshape(B, nt, 16)], dim=2)
    pt = torch.stack([row0, row1], dim=2).view(B, nh, nh, 2, 2, 16)
    prob = pt.permute(0, 1, 3, 2, 4, 5).reshape(B, n * n, 16)
    return u0, prob


def build_12_analytic_tile_specs(n: int, tile_widths: tuple[int, ...], device):
    """Exact disjoint cell index lists for {2x2, 1x2, 2x1, 1x1} tiles (100% zero-autograd analytic!)."""
    starts = []
    pos = 0
    for w in tile_widths:
        starts.append(pos); pos += w
    assert pos == n and all(w in (1, 2) for w in tile_widths)
    c22, c12, c21, c11 = [], [], [], []
    for y0, h in zip(starts, tile_widths):
        for x0, w in zip(starts, tile_widths):
            if h == 2 and w == 2:
                c22.append([(y0 + i) * n + (x0 + j) for i in range(2) for j in range(2)])
            elif h == 1 and w == 2:
                c12.append([y0 * n + x0, y0 * n + (x0 + 1)])
            elif h == 2 and w == 1:
                c21.append([y0 * n + x0, (y0 + 1) * n + x0])
            else:
                assert h == 1 and w == 1
                c11.append(y0 * n + x0)
    all_seen = [c for r in c22 for c in r] + [c for r in c12 for c in r] + [c for r in c21 for c in r] + c11
    assert len(all_seen) == n * n and len(set(all_seen)) == n * n
    idx22 = torch.tensor(c22, device=device, dtype=torch.long) if c22 else torch.zeros((0, 4), device=device, dtype=torch.long)
    idx12 = torch.tensor(c12, device=device, dtype=torch.long) if c12 else torch.zeros((0, 2), device=device, dtype=torch.long)
    idx21 = torch.tensor(c21, device=device, dtype=torch.long) if c21 else torch.zeros((0, 2), device=device, dtype=torch.long)
    idx11 = torch.tensor(c11, device=device, dtype=torch.long) if c11 else torch.zeros((0,), device=device, dtype=torch.long)
    return idx22, idx12, idx21, idx11


def eval_t12_21_11_analytic(Z_cells: torch.Tensor, idx12: torch.Tensor, idx21: torch.Tensor, idx11: torch.Tensor,
                            tau: float | None, need_prob: bool):
    """ZERO-AUTOGRAD exact LSE/max + marginals for {1x2, 2x1, 1x1} tiles."""
    B = Z_cells.shape[0]
    u0 = Z_cells.new_zeros((B,))
    p12 = None; p21 = None; p11 = None

    if idx12.shape[0] > 0:
        nt = idx12.shape[0]
        # Shared R (dim 3), independent (C, S, D) (dim 4):
        Z12 = Z_cells[:, idx12, :].view(B, nt, 2, 2, 8)
        if tau is None:
            e = Z12.max(dim=-1).values
            u0 = u0 + (e[:, :, 0, :] + e[:, :, 1, :]).max(dim=-1).values.sum(dim=1)
        else:
            inv_tau = 1.0 / float(tau)
            m = Z12.max(dim=-1, keepdim=True).values
            x = torch.exp((Z12 - m) * inv_tau); s = x.sum(dim=-1, keepdim=True)
            e = m.squeeze(-1) + tau * torch.log(s.squeeze(-1))
            r_sum = e[:, :, 0, :] + e[:, :, 1, :]
            mr = r_sum.max(dim=-1, keepdim=True).values
            xr = torch.exp((r_sum - mr) * inv_tau); sr = xr.sum(dim=-1, keepdim=True)
            u0 = u0 + (mr.squeeze(-1) + tau * torch.log(sr.squeeze(-1))).sum(dim=1)
            if need_prob:
                p_r = xr / sr  # [B, nt, 2]
                p12 = (p_r.unsqueeze(2).unsqueeze(-1) * (x / s)).reshape(B, nt * 2, 16)

    if idx21.shape[0] > 0:
        nt = idx21.shape[0]
        # Shared C (moved to dim 3), independent (R, S, D) (dim 4):
        Z21 = Z_cells[:, idx21, :].view(B, nt, 2, 2, 2, 4).transpose(3, 4).reshape(B, nt, 2, 2, 8)
        if tau is None:
            e = Z21.max(dim=-1).values
            u0 = u0 + (e[:, :, 0, :] + e[:, :, 1, :]).max(dim=-1).values.sum(dim=1)
        else:
            inv_tau = 1.0 / float(tau)
            m = Z21.max(dim=-1, keepdim=True).values
            x = torch.exp((Z21 - m) * inv_tau); s = x.sum(dim=-1, keepdim=True)
            e = m.squeeze(-1) + tau * torch.log(s.squeeze(-1))
            c_sum = e[:, :, 0, :] + e[:, :, 1, :]
            mc = c_sum.max(dim=-1, keepdim=True).values
            xc = torch.exp((c_sum - mc) * inv_tau); sc = xc.sum(dim=-1, keepdim=True)
            u0 = u0 + (mc.squeeze(-1) + tau * torch.log(sc.squeeze(-1))).sum(dim=1)
            if need_prob:
                p_c = xc / sc  # [B, nt, 2]
                p21 = (p_c.unsqueeze(2).unsqueeze(-1) * (x / s)).view(B, nt, 2, 2, 2, 4).transpose(3, 4).reshape(B, nt * 2, 16)

    if idx11.shape[0] > 0:
        Z11 = Z_cells[:, idx11, :]  # [B, nt11, 16]
        if tau is None:
            u0 = u0 + Z11.max(dim=-1).values.sum(dim=1)
        else:
            inv_tau = 1.0 / float(tau)
            m = Z11.max(dim=-1, keepdim=True).values
            x = torch.exp((Z11 - m) * inv_tau); s = x.sum(dim=-1, keepdim=True)
            u0 = u0 + (m.squeeze(-1) + tau * torch.log(s.squeeze(-1))).sum(dim=1)
            if need_prob:
                p11 = x / s

    return u0, p12, p21, p11


class GeneralProverGPU:
    def __init__(self, n: int, tile_widths: tuple[int, ...], device="cuda"):
        self.n = n
        self.nd = 2 * n - 1
        self.ncell = n * n
        self.ndt = 2 * n + 2 * self.nd
        self.tile_widths = tile_widths
        self.is_uniform_2x2 = all(w == 2 for w in tile_widths)
        self.is_analytic_12 = (not self.is_uniform_2x2) and all(w in (1, 2) for w in tile_widths)
        self.device = torch.device(device)
        torch.backends.cuda.matmul.allow_tf32 = True

        self.rr_np = np.repeat(np.arange(n, dtype=np.int64), n)
        self.cc_np = np.tile(np.arange(n, dtype=np.int64), n)
        self.ss_np = self.rr_np + self.cc_np
        self.dd_np = self.rr_np - self.cc_np + (n - 1)
        self.ir_np = self.rr_np
        self.ic_np = n + self.cc_np
        self.is_np = 2 * n + self.ss_np
        self.id_np = 2 * n + self.nd + self.dd_np

        self.var_scale_np = np.empty(self.ncell * 10 + self.ndt + 1, dtype=np.float64)
        self.var_scale_np[:self.ncell * 10] = 0.02
        self.var_scale_np[self.ncell * 10:self.ncell * 10 + self.ndt] = 0.25
        self.var_scale_np[-1] = 0.04

        self.cell_idx_1x2 = None; self.flat_idx_1x2 = None
        self.cell_idx_2x1 = None; self.flat_idx_2x1 = None
        self.cell_idx_1x1 = None
        if self.is_uniform_2x2:
            self.cell_idx_2x2 = None
            self.flat_idx_2x2 = None
            self.rest_cells_global = None
            self.rest_tile_specs = None
        elif self.is_analytic_12:
            self.cell_idx_2x2, self.cell_idx_1x2, self.cell_idx_2x1, self.cell_idx_1x1 = build_12_analytic_tile_specs(n, tile_widths, self.device)
            self.flat_idx_2x2 = self.cell_idx_2x2.reshape(-1)
            self.flat_idx_1x2 = self.cell_idx_1x2.reshape(-1)
            self.flat_idx_2x1 = self.cell_idx_2x1.reshape(-1)
            self.rest_cells_global = None
            self.rest_tile_specs = None
        else:
            self.cell_idx_2x2, self.rest_cells_global, self.rest_tile_specs = build_hybrid_tile_specs(n, tile_widths, self.device)
            self.flat_idx_2x2 = self.cell_idx_2x2.reshape(-1)
        self._env_cache = {}

    def make_pin_bias_np(self, pin_s: int, pin_d: int) -> np.ndarray:
        b = np.zeros((self.ncell, 16), dtype=np.float64)
        if pin_s != 0:
            b[self.ss_np == self.n - 1] += (S_POS_MASK if pin_s > 0 else S_NEG_MASK)
        if pin_d != 0:
            b[self.dd_np == self.n - 1] += (D_POS_MASK if pin_d > 0 else D_NEG_MASK)
        return b

    def build_geom_np(self, Hr: tuple[int, ...], Hc: tuple[int, ...]):
        n = self.n; ndt = self.ndt
        kr, kc = len(Hr), len(Hc); K = kr + kc
        Ep = np.zeros((ndt, K), dtype=np.float64)
        pos = 0; r_blocks = []
        for bi, w in enumerate(Hr):
            Ep[pos:pos + w, bi] = 1.0 / float(w); r_blocks.append((pos, pos + w)); pos += w
        pos = 0; c_blocks = []
        for bj, w in enumerate(Hc):
            Ep[n + pos:n + pos + w, kr + bj] = 1.0 / float(w); c_blocks.append((n + pos, n + pos + w)); pos += w
        m_rc = 2 * n - K
        N_rc = np.zeros((2 * n, m_rc), dtype=np.float64)
        col = 0
        for st, en in r_blocks + c_blocks:
            w = en - st
            for t in range(1, w):
                sc = 1.0 / math.sqrt(t * (t + 1.0))
                N_rc[st:st + t, col] = sc; N_rc[st + t, col] = -t * sc; col += 1
        return Ep, N_rc

    def _build_aniso_d_full(self, kr: int, kc: int):
        K = kr + kc; cols, scales = [], []
        for n_b, off in ((kr, 0), (kc, kr)):
            for t in range(1, n_b):
                v = np.zeros(K, dtype=np.float64)
                sc = 1.0 / math.sqrt(t * (t + 1.0))
                v[off:off + t] = sc; v[off + t] = -t * sc
                cols.append(v); scales.append(1.0)
        u_minus = np.zeros(K, dtype=np.float64)
        u_minus[:kr] = math.sqrt(float(kc) / float(kr * K))
        u_minus[kr:] = -math.sqrt(float(kr) / float(kc * K))
        cols.append(u_minus); scales.append(0.55)
        return np.column_stack(cols), np.array(scales, dtype=np.float64)

    def _get_env(self, Hr, Hc, pin_s: int, pin_d: int, dtype_name: str):
        key = (Hr, Hc, pin_s, pin_d, dtype_name)
        if key in self._env_cache:
            return self._env_cache[key]
        dev = self.device; n = self.n; nd = self.nd; ndt = self.ndt; ncell = self.ncell
        dtype = torch.float64 if dtype_name == "fp64" else torch.float32
        Ep_np, N_rc_np = self.build_geom_np(Hr, Hc)
        kr, kc = len(Hr), len(Hc); K = kr + kc; m_rc = 2 * n - K
        s_keep = [i for i in range(nd) if not (pin_s != 0 and i == n - 1)]
        d_keep = [i for i in range(nd) if not (pin_d != 0 and i == n - 1)]
        m1_dim = m_rc + len(s_keep); m_tot = m1_dim + len(d_keep)
        s_keep_t = torch.tensor([2 * n + i for i in s_keep], device=dev, dtype=torch.long)
        d_keep_t = torch.tensor([2 * n + nd + i for i in d_keep], device=dev, dtype=torch.long)
        v_pin_np = np.zeros(ndt, dtype=np.float64)
        if pin_s != 0: v_pin_np[2 * n + (n - 1)] = float(pin_s)
        if pin_d != 0: v_pin_np[2 * n + nd + (n - 1)] = float(pin_d)

        D_full, D_scales = self._build_aniso_d_full(kr, kc)
        n_dir = D_full.shape[1]
        if n_dir > 0:
            C_reg_np = (D_full * (D_scales * D_scales * (0.60 / float(n_dir)))[None, :]) @ D_full.T
        else:
            C_reg_np = np.zeros((K, K), dtype=np.float64)
        S_mat = np.zeros((nd, ncell), dtype=np.float64); D_mat = np.zeros((nd, ncell), dtype=np.float64)
        S_mat[self.ss_np, np.arange(ncell)] = 0.5; D_mat[self.dd_np, np.arange(ncell)] = 0.5
        iR = torch.tensor(self.ir_np, device=dev, dtype=torch.long)
        iC = torch.tensor(self.ic_np, device=dev, dtype=torch.long)
        iS = torch.tensor(self.is_np, device=dev, dtype=torch.long)
        iD = torch.tensor(self.id_np, device=dev, dtype=torch.long)
        lin_RC = iR * ndt + iC; lin_CR = iC * ndt + iR
        lin_RS = iR * ndt + iS; lin_SR = iS * ndt + iR
        lin_CS = iC * ndt + iS; lin_SC = iS * ndt + iC
        lin_RD = iR * ndt + iD; lin_DR = iD * ndt + iR
        lin_CD = iC * ndt + iD; lin_DC = iD * ndt + iC
        lin_SD = iS * ndt + iD; lin_DS = iD * ndt + iS
        diag_lin = torch.arange(ndt, device=dev, dtype=torch.long) * (ndt + 1)
        M10_t = torch.tensor(M10_NP, device=dev, dtype=dtype)
        W16_t = torch.tensor(W16_NP, device=dev, dtype=dtype)
        B16_t = torch.tensor(B16_NP, device=dev, dtype=dtype)
        N_rc_t = torch.tensor(N_rc_np, device=dev, dtype=dtype)
        N_E_t = torch.zeros((ndt, m_tot), device=dev, dtype=dtype)
        N_E_t[:2 * n, :m_rc] = N_rc_t
        N_E_t[s_keep_t, torch.arange(m_rc, m1_dim, device=dev)] = 1.0
        N_E_t[d_keep_t, torch.arange(m1_dim, m_tot, device=dev)] = 1.0
        pin_bias = torch.tensor(self.make_pin_bias_np(pin_s, pin_d), device=dev, dtype=dtype).unsqueeze(0)

        env = dict(
            Hr=Hr, Hc=Hc, pin_s=pin_s, pin_d=pin_d, has_pin=(pin_s != 0 or pin_d != 0),
            kr=kr, kc=kc, K=K, m_rc=m_rc, m1_dim=m1_dim, m_tot=m_tot,
            s_keep_t=s_keep_t, d_keep_t=d_keep_t, v_pin_np=v_pin_np, pin_bias=pin_bias,
            Ep_np=Ep_np, Ep=torch.tensor(Ep_np, device=dev, dtype=dtype),
            v_pin=torch.tensor(v_pin_np, device=dev, dtype=dtype),
            D_full=D_full, D_scales=D_scales,
            C_reg=torch.tensor(C_reg_np, device=dev, dtype=dtype),
            N_rc=N_rc_t, N_rc_T=N_rc_t.T.contiguous(), N_E=N_E_t, N_E_T=N_E_t.T.contiguous(),
            M10=M10_t, M10_T=M10_t.T.contiguous(), W16=W16_t, B16=B16_t,
            WB_diff=(W16_t - B16_t).contiguous(),
            S_mat_T=torch.tensor(S_mat.T, device=dev, dtype=dtype).contiguous(),
            D_mat_T=torch.tensor(D_mat.T, device=dev, dtype=dtype).contiguous(),
            S_sc=torch.tensor(self.var_scale_np, device=dev, dtype=dtype),
            ch_off6=torch.tensor([2, 4, 5, 7, 8, 9], device=dev, dtype=torch.long),
            lin_mtt_all=torch.cat([lin_RC, lin_CR, lin_RS, lin_SR, lin_CS, lin_SC,
                                   lin_RD, lin_DR, lin_CD, lin_DC, lin_SD, lin_DS, diag_lin]),
            lin_a0_4=torch.stack([iR, iC, iS, iD], dim=0),
            lin_gather_6=torch.stack([lin_RC, lin_RS, lin_CS, lin_RD, lin_CD, lin_SD], dim=0),
            ch_perm_10=torch.tensor([0, 1, 4, 2, 5, 6, 3, 7, 8, 9], device=dev, dtype=torch.long),
            eye_m1=torch.eye(m1_dim, device=dev, dtype=dtype).unsqueeze(0),
            dtype=dtype,
        )
        self._env_cache[key] = env
        return env

    def _build_a0_M(self, env: dict, z):
        B = z.shape[0]; n = self.n; nF = self.ncell * 10; ndt = self.ndt
        xv = z * env["S_sc"]
        F = xv[:, :nF].view(B, self.ncell, 10)
        dt = xv[:, nF:nF + ndt]
        p = xv[:, -1].clamp(0.0, 1.0)
        a0 = torch.cat([
            0.5 * F[:, :, 0].view(B, n, n).sum(dim=2),
            0.5 * F[:, :, 1].view(B, n, n).sum(dim=1),
            torch.matmul(F[:, :, 3], env["S_mat_T"]),
            torch.matmul(F[:, :, 6], env["D_mat_T"]),
        ], dim=1)
        half_mF = (-0.5) * F.index_select(2, env["ch_off6"]).transpose(1, 2)
        vals_mtt = torch.cat([
            half_mF[:, 0], half_mF[:, 0], half_mF[:, 1], half_mF[:, 1], half_mF[:, 2], half_mF[:, 2],
            half_mF[:, 3], half_mF[:, 3], half_mF[:, 4], half_mF[:, 4], half_mF[:, 5], half_mF[:, 5],
            dt,
        ], dim=1)
        Mtt_flat = z.new_zeros((B, ndt * ndt))
        Mtt_flat.scatter_(1, env["lin_mtt_all"].unsqueeze(0).expand(B, -1), vals_mtt)
        return F, dt, p, a0, Mtt_flat.view(B, ndt, ndt)

    def _u0_and_grad(self, env, F, p, tau: float, use_tiled: bool, need_grad: bool):
        bias = env["pin_bias"] if env["has_pin"] else None
        if not use_tiled:
            tgt16 = p.unsqueeze(1) * env["W16"].unsqueeze(0) + (1.0 - p).unsqueeze(1) * env["B16"].unsqueeze(0)
            Z = tgt16.unsqueeze(1) - torch.matmul(F, env["M10_T"])
            if bias is not None: Z = Z + bias
            zm = Z.max(dim=2, keepdim=True).values
            ex = torch.exp((Z - zm) / tau); se = ex.sum(dim=2, keepdim=True)
            u0 = (zm.squeeze(2) + tau * torch.log(se.squeeze(2))).sum(dim=1)
            if not need_grad: return u0, None, None
            prob = ex / se
            return u0, -torch.matmul(prob, env["M10"]), (prob * env["WB_diff"].view(1, 1, 16)).sum(dim=(1, 2))

        if self.is_uniform_2x2:
            tgt16 = p.unsqueeze(1) * env["W16"].unsqueeze(0) + (1.0 - p).unsqueeze(1) * env["B16"].unsqueeze(0)
            Z = tgt16.unsqueeze(1) - torch.matmul(F, env["M10_T"])
            if bias is not None: Z = Z + bias
            u0, prob = eval_t2x2_analytic(Z, self.n, tau, need_grad)
            if not need_grad: return u0, None, None
            return u0, -torch.matmul(prob, env["M10"]), (prob * env["WB_diff"].view(1, 1, 16)).sum(dim=(1, 2))

        if self.is_analytic_12:
            B = F.shape[0]
            tgt16 = p.unsqueeze(1) * env["W16"].unsqueeze(0) + (1.0 - p).unsqueeze(1) * env["B16"].unsqueeze(0)
            Z = tgt16.unsqueeze(1) - torch.matmul(F, env["M10_T"])
            if bias is not None: Z = Z + bias
            u0_2, prob_2 = eval_t2x2_list_analytic(Z, self.cell_idx_2x2, tau, need_grad)
            u0_1, p12, p21, p11 = eval_t12_21_11_analytic(Z, self.cell_idx_1x2, self.cell_idx_2x1, self.cell_idx_1x1, tau, need_grad)
            u0 = u0_2 + u0_1
            if not need_grad: return u0, None, None
            prob = Z.new_empty(Z.shape)
            if self.flat_idx_2x2.numel() > 0:
                prob.index_copy_(1, self.flat_idx_2x2, prob_2.reshape(B, -1, 16))
            if p12 is not None:
                prob.index_copy_(1, self.flat_idx_1x2, p12)
            if p21 is not None:
                prob.index_copy_(1, self.flat_idx_2x1, p21)
            if p11 is not None:
                prob.index_copy_(1, self.cell_idx_1x1, p11)
            return u0, -torch.matmul(prob, env["M10"]), (prob * env["WB_diff"].view(1, 1, 16)).sum(dim=(1, 2))

        # Hybrid {2, 3} tiles (odd n): ZERO-AUTOGRAD analytic on all 2x2 tiles (~85% of board),
        # minimal autograd ONLY on the few {2x3, 3x2, 3x3} tiles touching width-3 bands!
        B = F.shape[0]
        tgt16 = p.unsqueeze(1) * env["W16"].unsqueeze(0) + (1.0 - p).unsqueeze(1) * env["B16"].unsqueeze(0)
        Z = tgt16.unsqueeze(1) - torch.matmul(F, env["M10_T"])
        if bias is not None:
            Z = Z + bias
        u0_2, prob_2 = eval_t2x2_list_analytic(Z, self.cell_idx_2x2, tau, need_grad)
        if not need_grad:
            with torch.no_grad():
                u0_r = eval_tiles_general_torch(Z.index_select(1, self.rest_cells_global), self.rest_tile_specs, tau)
            return u0_2 + u0_r, None, None
        with torch.enable_grad():
            Z_r = Z.index_select(1, self.rest_cells_global).detach().requires_grad_(True)
            u0_r = eval_tiles_general_torch(Z_r, self.rest_tile_specs, tau)
            (prob_r,) = torch.autograd.grad(u0_r.sum(), (Z_r,))
        u0 = u0_2 + u0_r.detach()
        prob = Z.new_empty(Z.shape)
        if self.flat_idx_2x2.numel() > 0:
            prob.index_copy_(1, self.flat_idx_2x2, prob_2.reshape(B, -1, 16))
        prob.index_copy_(1, self.rest_cells_global, prob_r.detach())
        return u0, -torch.matmul(prob, env["M10"]), (prob * env["WB_diff"].view(1, 1, 16)).sum(dim=(1, 2))

    def _fg(self, env, z, P_cols, col_weights, a0_col_mask, tau: float, mu: float, use_tiled: bool, need_grad: bool):
        B = z.shape[0]; n = self.n; nd = self.nd; ndt = self.ndt; nF = self.ncell * 10
        F, dt, p, a0, Mtt = self._build_a0_M(env, z)
        s_kt = env["s_keep_t"]; d_kt = env["d_keep_t"]
        d_D = dt[:, 2 * n + nd:] if not env["has_pin"] else dt.index_select(1, d_kt)
        d_ok = d_D.min(dim=1).values > 1e-10
        inv_d = 1.0 / d_D.clamp(min=1e-12)
        N_rc = env["N_rc"]; N_rc_T = env["N_rc_T"]
        q_rr = torch.matmul(torch.matmul(N_rc_T, Mtt[:, :2 * n, :2 * n]), N_rc)
        if not env["has_pin"]:
            q_rs = torch.matmul(N_rc_T, Mtt[:, :2 * n, 2 * n:2 * n + nd])
            q_rd = torch.matmul(N_rc_T, Mtt[:, :2 * n, 2 * n + nd:])
            q_sd = Mtt[:, 2 * n:2 * n + nd, 2 * n + nd:]
            d_S = dt[:, 2 * n:2 * n + nd]
        else:
            q_rs = torch.matmul(N_rc_T, Mtt[:, :2 * n, :].index_select(2, s_kt))
            q_rd = torch.matmul(N_rc_T, Mtt[:, :2 * n, :].index_select(2, d_kt))
            q_sd = Mtt.index_select(1, s_kt).index_select(2, d_kt)
            d_S = dt.index_select(1, s_kt)
        A_blk = torch.cat([torch.cat([q_rr, q_rs], dim=2), torch.cat([q_rs.transpose(-1, -2), torch.diag_embed(d_S)], dim=2)], dim=1)
        B_blk = torch.cat([q_rd, q_sd], dim=1)
        W = inv_d.unsqueeze(2) * B_blk.transpose(-1, -2)
        L_s, info = torch.linalg.cholesky_ex(A_blk - torch.bmm(B_blk, W))
        valid = d_ok & (info == 0)
        L_safe = torch.where(valid.view(B, 1, 1), L_s, env["eye_m1"])

        u0_sm, g_F_u0, g_p = self._u0_and_grad(env, F, p, tau, use_tiled, need_grad)

        MP = torch.bmm(Mtt, P_cols)
        B_raw = a0.unsqueeze(2) * a0_col_mask - MP
        if not env["has_pin"]:
            B_1 = torch.cat([torch.matmul(N_rc_T, B_raw[:, :2 * n, :]), B_raw[:, 2 * n:2 * n + nd, :]], dim=1)
            B_2 = B_raw[:, 2 * n + nd:, :]
        else:
            B_1 = torch.cat([torch.matmul(N_rc_T, B_raw[:, :2 * n, :]), B_raw.index_select(1, s_kt)], dim=1)
            B_2 = B_raw.index_select(1, d_kt)
        inv_d_B2 = inv_d.unsqueeze(2) * B_2
        Y_1 = torch.cholesky_solve(B_1 - torch.bmm(B_blk, inv_d_B2), L_safe)
        Y_2 = inv_d_B2 - torch.bmm(W, Y_1)
        quad_cols = -(P_cols * MP).sum(dim=1) + (B_1 * Y_1).sum(dim=1) + (B_2 * Y_2).sum(dim=1)

        S_inv = torch.cholesky_inverse(L_safe)
        W_T = W.transpose(-1, -2); X = torch.bmm(S_inv, W_T)
        tr_inv = torch.diagonal(S_inv, dim1=-2, dim2=-1).sum(dim=1) + inv_d.sum(dim=1) + (W_T * X).sum(dim=(1, 2))
        val = u0_sm + dt.sum(dim=1) + 2.0 * (a0 * P_cols[:, :, 0]).sum(dim=1) + (quad_cols * col_weights.unsqueeze(0)).sum(dim=1) + mu * tr_inv
        valid = valid & torch.isfinite(val) & (tr_inv < 1e9)
        val = torch.where(valid, val, torch.full_like(val, 1e25))
        if not need_grad:
            return val, None, valid

        m_rc = env["m_rc"]
        if not env["has_pin"]:
            Y_full = torch.cat([torch.matmul(N_rc, Y_1[:, :m_rc, :]), Y_1[:, m_rc:, :], Y_2], dim=1)
        else:
            Y_full = z.new_zeros((B, ndt, P_cols.shape[2]))
            Y_full[:, :2 * n, :] = torch.matmul(N_rc, Y_1[:, :m_rc, :])
            Y_full.index_copy_(1, s_kt, Y_1[:, m_rc:, :])
            Y_full.index_copy_(1, d_kt, Y_2)
        Z_full = P_cols + Y_full
        g_a0 = 2.0 * Z_full[:, :, 0]
        G_M_quad = -torch.bmm(Z_full * col_weights.view(1, 1, -1), Z_full.transpose(-1, -2))
        K_inv = torch.cat([
            torch.cat([S_inv, -X], dim=2),
            torch.cat([-X.transpose(-1, -2), torch.diag_embed(inv_d) + torch.bmm(W, X)], dim=2),
        ], dim=1)
        K_sq = torch.bmm(K_inv, K_inv)
        if not env["has_pin"]:
            T_left = torch.cat([torch.matmul(N_rc, K_sq[:, :m_rc, :]), K_sq[:, m_rc:, :]], dim=1)
            G_M_tr = torch.cat([torch.matmul(T_left[:, :, :m_rc], N_rc_T), T_left[:, :, m_rc:]], dim=2)
        else:
            G_M_tr = torch.matmul(torch.matmul(env["N_E"], K_sq), env["N_E_T"])
        G_M = G_M_quad - mu * G_M_tr
        g_dt = 1.0 + torch.diagonal(G_M, dim1=-2, dim2=-1)
        g_F_a0_4 = 0.5 * g_a0[:, env["lin_a0_4"]].transpose(1, 2)
        g_F_M_6 = -G_M.view(B, ndt * ndt)[:, env["lin_gather_6"]].transpose(1, 2)
        g_F = g_F_u0 + torch.cat([g_F_a0_4, g_F_M_6], dim=2).index_select(2, env["ch_perm_10"])
        g_z = torch.cat([g_F.reshape(B, nF), g_dt, g_p.unsqueeze(1)], dim=1) * env["S_sc"]
        g_z = torch.where(valid.unsqueeze(1), g_z, torch.zeros_like(g_z))
        return val, g_z, valid

    def solve_batch(
        self, Hr, Hc, S_centers_np: np.ndarray, R_w: float, stage_plan,
        precision="fp32", z_init_np=None, pin_s: int = 0, pin_d: int = 0,
        early_stop_val: float | None = None,
        early_abandon_stages: dict[int, float] | None = None,
    ):
        """Batched sync-free L-BFGS with per-instance early-stop and stage-end early-abandon!"""
        env = self._get_env(Hr, Hc, pin_s, pin_d, precision)
        dev = self.device; dtype = env["dtype"]
        B = len(S_centers_np); ndt = self.ndt; nF = self.ncell * 10; nvars = nF + ndt + 1
        D_full = env["D_full"]; D_scales = env["D_scales"]
        P0_np = S_centers_np @ env["Ep_np"].T + env["v_pin_np"][None, :]
        if R_w > 0.0 and D_full.shape[1] > 0:
            n_dir = D_full.shape[1]; n_cols = 1 + n_dir
            P_cols_np = np.zeros((B, ndt, n_cols), dtype=np.float64)
            P_cols_np[:, :, 0] = P0_np
            P_cols_np[:, :, 1:] = (env["Ep_np"] @ (D_full * (R_w * D_scales)[None, :]))[None, :, :]
            w_np = np.full(n_cols, 0.60 / float(n_dir), dtype=np.float64); w_np[0] = 1.0
            a0_m = np.zeros((1, 1, n_cols), dtype=np.float64); a0_m[0, 0, 0] = 1.0
        else:
            P_cols_np = P0_np[:, :, None]
            w_np = np.array([1.0], dtype=np.float64)
            a0_m = np.ones((1, 1, 1), dtype=np.float64)

        P_cols = torch.tensor(P_cols_np, device=dev, dtype=dtype)
        col_w = torch.tensor(w_np, device=dev, dtype=dtype)
        a0_mask = torch.tensor(a0_m, device=dev, dtype=dtype)

        if z_init_np is not None:
            z = torch.tensor(z_init_np, device=dev, dtype=dtype)
        else:
            z = torch.zeros((B, nvars), device=dev, dtype=dtype)
            z[:, nF:nF + ndt] = 2.4; z[:, -1] = 12.5

        hist_m = 10 if precision == "fp32" else 12
        p_hi = 25.0
        slope_floor = 4e-4 if precision == "fp32" else 1e-8
        curv_floor = 1e-11 if precision == "fp32" else 1e-14

        # Active-row compaction between stages: when early_stop_val retires winners (85-95% of batch!),
        # subsequent stages run ONLY on remaining active rows (cutting late-stage GPU time by 3x-8x!).
        z_out_all = z.clone()
        act_idx = torch.arange(B, device=dev, dtype=torch.long)
        P_act = P_cols
        z_act = z

        for st_idx, (use_t, tau, mu, n_it) in enumerate(stage_plan):
            B_act = int(act_idx.numel())
            if B_act == 0:
                break
            f, g, valid = self._fg(env, z_act, P_act, col_w, a0_mask, float(tau), float(mu), bool(use_t), True)
            for bump in (0.04, 0.15, 0.5, 1.2):
                need_b = ~valid
                if not bool(need_b.any()): break
                z_act[need_b, nF:nF + ndt] += float(bump * 3.0)
                f, g, valid = self._fg(env, z_act, P_act, col_w, a0_mask, float(tau), float(mu), bool(use_t), True)

            S_h = torch.zeros((hist_m, B_act, nvars), device=dev, dtype=dtype)
            Y_h = torch.zeros((hist_m, B_act, nvars), device=dev, dtype=dtype)
            R_h = torch.zeros((hist_m, B_act), device=dev, dtype=dtype)
            h_cnt = 0; h_pos = 0
            gamma = torch.ones(B_act, device=dev, dtype=dtype)
            won_act = torch.zeros(B_act, device=dev, dtype=torch.bool)
            if early_stop_val is not None and R_w == 0.0:
                won_act = valid & (f < float(early_stop_val))
            done = won_act.clone()

            for it in range(n_it):
                if bool(done.all()):
                    break
                q = g.clone(); alphas = [None] * h_cnt
                for i in range(h_cnt - 1, -1, -1):
                    idx = (h_pos - 1 - (h_cnt - 1 - i)) % hist_m
                    al = R_h[idx] * (S_h[idx] * q).sum(dim=1)
                    alphas[i] = al; q = q - al.unsqueeze(1) * Y_h[idx]
                r_vec = gamma.unsqueeze(1) * q
                for i in range(h_cnt):
                    idx = (h_pos - 1 - (h_cnt - 1 - i)) % hist_m
                    be = R_h[idx] * (Y_h[idx] * r_vec).sum(dim=1)
                    r_vec = r_vec + (alphas[i] - be).unsqueeze(1) * S_h[idx]
                d = -r_vec
                at_lo = (z_act[:, -1] <= 0.0) & (d[:, -1] < 0.0)
                at_hi = (z_act[:, -1] >= p_hi) & (d[:, -1] > 0.0)
                d[:, -1] = torch.where(at_lo | at_hi, torch.zeros_like(d[:, -1]), d[:, -1])
                slope = (g * d).sum(dim=1)
                bad_d = slope >= -1e-16
                d = torch.where(bad_d.unsqueeze(1), -g, d)
                slope = torch.where(bad_d, (g * d).sum(dim=1), slope)
                d = torch.where(done.unsqueeze(1), torch.zeros_like(d), d)

                step = torch.ones(B_act, device=dev, dtype=dtype)
                acc = done.clone(); z_new = z_act.clone()
                for _ls in range(8):
                    z_try = z_act + step.unsqueeze(1) * d
                    z_try[:, -1] = z_try[:, -1].clamp(0.0, p_hi)
                    f_try, _, v_try = self._fg(env, z_try, P_act, col_w, a0_mask, float(tau), float(mu), bool(use_t), False)
                    ok = (~acc) & v_try & (f_try <= f + 1e-4 * step * slope)
                    z_new = torch.where(ok.unsqueeze(1), z_try, z_new)
                    acc = acc | ok
                    step = torch.where(acc, step, step * 0.45)
                    if _ls >= 2 and bool(acc.all()):
                        break

                moved = acc & (~done)
                f_chk, g_new, v_chk = self._fg(env, z_new, P_act, col_w, a0_mask, float(tau), float(mu), bool(use_t), True)
                ok_g = moved & v_chk
                s_vec = torch.where(ok_g.unsqueeze(1), z_new - z_act, torch.zeros_like(z_act))
                y_vec = torch.where(ok_g.unsqueeze(1), g_new - g, torch.zeros_like(g))
                sy = (s_vec * y_vec).sum(dim=1); yy = (y_vec * y_vec).sum(dim=1)
                upd = ok_g & (sy > curv_floor * torch.sqrt((s_vec * s_vec).sum(dim=1) * yy + 1e-30))
                S_h[h_pos] = torch.where(upd.unsqueeze(1), s_vec, torch.zeros_like(s_vec))
                Y_h[h_pos] = torch.where(upd.unsqueeze(1), y_vec, torch.zeros_like(y_vec))
                R_h[h_pos] = torch.where(upd, 1.0 / sy.clamp(min=1e-30), torch.zeros_like(sy))
                gamma = torch.where(upd, (sy / yy.clamp(min=1e-30)).clamp(1e-6, 1e6), gamma)
                h_pos = (h_pos + 1) % hist_m; h_cnt = min(hist_m, h_cnt + 1)
                z_act = torch.where(ok_g.unsqueeze(1), z_new, z_act)
                f = torch.where(ok_g, f_chk, f)
                g = torch.where(ok_g.unsqueeze(1), g_new, g)
                if early_stop_val is not None and R_w == 0.0:
                    won_act = won_act | (ok_g & (f < float(early_stop_val)))
                done = done | won_act | (~ok_g) | ((-slope) < slope_floor)
                if (it & 7) == 7 and bool(done.all()):
                    break

            if early_abandon_stages is not None and st_idx in early_abandon_stages and R_w == 0.0:
                won_act = won_act | (f > float(early_abandon_stages[st_idx]))

            z_out_all.index_copy_(0, act_idx, z_act)
            if bool(won_act.any()):
                keep_m = ~won_act
                act_idx = act_idx[keep_m]
                z_act = z_act[keep_m].contiguous()
                P_act = P_act[keep_m].contiguous()

        return z_out_all.cpu().numpy()

    def _fg_cluster(
        self, env, z, S_ref: torch.Tensor, dS_cl: torch.Tensor, M_cl: torch.Tensor,
        beta: float, tau: float, mu: float, use_tiled: bool, need_grad: bool, R_reg: float = 0.0,
    ):
        """Exact centroid-shifted convex smooth-max objective & zero-autograd analytic gradient over clusters!
        Shifting the quadratic expansion to cluster centroid S_ref [B, K] (with dS_cl = S_cl - S_ref [B, C_cl, K])
        eliminates FP32 catastrophic cancellation (at C_cl=1 it reduces identically to _fg with zero cancellation!).
        Solves ONLY (1 + K) RHS columns regardless of C_cl.
        """
        B = z.shape[0]; n = self.n; nd = self.nd; ndt = self.ndt; nF = self.ncell * 10
        K = env["K"]; m_rc = env["m_rc"]
        F, dt, p, a0, Mtt = self._build_a0_M(env, z)
        s_kt = env["s_keep_t"]; d_kt = env["d_keep_t"]
        d_D = dt[:, 2 * n + nd:] if not env["has_pin"] else dt.index_select(1, d_kt)
        d_ok = d_D.min(dim=1).values > 1e-10
        inv_d = 1.0 / d_D.clamp(min=1e-12)
        N_rc = env["N_rc"]; N_rc_T = env["N_rc_T"]; Ep = env["Ep"]
        q_rr = torch.matmul(torch.matmul(N_rc_T, Mtt[:, :2 * n, :2 * n]), N_rc)
        if not env["has_pin"]:
            q_rs = torch.matmul(N_rc_T, Mtt[:, :2 * n, 2 * n:2 * n + nd])
            q_rd = torch.matmul(N_rc_T, Mtt[:, :2 * n, 2 * n + nd:])
            q_sd = Mtt[:, 2 * n:2 * n + nd, 2 * n + nd:]
            d_S = dt[:, 2 * n:2 * n + nd]
        else:
            q_rs = torch.matmul(N_rc_T, Mtt[:, :2 * n, :].index_select(2, s_kt))
            q_rd = torch.matmul(N_rc_T, Mtt[:, :2 * n, :].index_select(2, d_kt))
            q_sd = Mtt.index_select(1, s_kt).index_select(2, d_kt)
            d_S = dt.index_select(1, s_kt)
        A_blk = torch.cat([torch.cat([q_rr, q_rs], dim=2), torch.cat([q_rs.transpose(-1, -2), torch.diag_embed(d_S)], dim=2)], dim=1)
        B_blk = torch.cat([q_rd, q_sd], dim=1)
        W = inv_d.unsqueeze(2) * B_blk.transpose(-1, -2)
        L_s, info = torch.linalg.cholesky_ex(A_blk - torch.bmm(B_blk, W))
        valid = d_ok & (info == 0)
        L_safe = torch.where(valid.view(B, 1, 1), L_s, env["eye_m1"])

        u0_sm, g_F_u0, g_p = self._u0_and_grad(env, F, p, tau, use_tiled, need_grad)

        # Shift origin to P_ref = Ep @ S_ref + v_pin so a_ref = a0 - M @ P_ref is O(1) (zero FP32 cancellation!):
        P_ref = torch.matmul(S_ref, Ep.T)
        if env["has_pin"]:
            P_ref = P_ref + env["v_pin"].unsqueeze(0)
        MP_ref = torch.bmm(Mtt, P_ref.unsqueeze(2)).squeeze(2)  # [B, ndt]
        a_ref = a0 - MP_ref
        c_ref = 2.0 * (a0 * P_ref).sum(dim=1) - (P_ref * MP_ref).sum(dim=1)

        MEp = torch.matmul(Mtt, Ep)  # [B, ndt, K]
        R_rhs = torch.cat([a_ref.unsqueeze(2), MEp], dim=2)  # [B, ndt, 1 + K]
        if not env["has_pin"]:
            B1 = torch.cat([torch.matmul(N_rc_T, R_rhs[:, :2 * n, :]), R_rhs[:, 2 * n:2 * n + nd, :]], dim=1)
            B2 = R_rhs[:, 2 * n + nd:, :]
        else:
            B1 = torch.cat([torch.matmul(N_rc_T, R_rhs[:, :2 * n, :]), R_rhs.index_select(1, s_kt)], dim=1)
            B2 = R_rhs.index_select(1, d_kt)
        inv_d_B2 = inv_d.unsqueeze(2) * B2
        Y1 = torch.cholesky_solve(B1 - torch.bmm(B_blk, inv_d_B2), L_safe)
        Y2 = inv_d_B2 - torch.bmm(W, Y1)

        quad_a = (B1[:, :, 0] * Y1[:, :, 0]).sum(dim=1) + (B2[:, :, 0] * Y2[:, :, 0]).sum(dim=1)
        cross = (B1[:, :, 1:] * Y1[:, :, 0:1]).sum(dim=1) + (B2[:, :, 1:] * Y2[:, :, 0:1]).sum(dim=1)
        q_term = torch.bmm(B1[:, :, 1:].transpose(-1, -2), Y1[:, :, 1:]) + torch.bmm(B2[:, :, 1:].transpose(-1, -2), Y2[:, :, 1:])
        bc_ref = u0_sm + dt.sum(dim=1) + c_ref + quad_a
        lv_ref = 2.0 * torch.matmul(a_ref, Ep) - 2.0 * cross
        qm = q_term - torch.matmul(Ep.T, MEp)
        qm = 0.5 * (qm + qm.transpose(-1, -2))

        # Evaluate exact upper bound U_cl[b, j] = bc_ref[b] + lv_ref[b]^T dS + dS^T qm[b] dS:
        QS = torch.bmm(dS_cl, qm)
        U_cl = bc_ref.unsqueeze(1) + (QS * dS_cl).sum(dim=2) + (dS_cl * lv_ref.unsqueeze(1)).sum(dim=2)

        # Convex smooth-max over active cluster members:
        U_masked = torch.where(M_cl > 0.5, U_cl, torch.full_like(U_cl, -1e20))
        U_max = U_masked.max(dim=1, keepdim=True).values
        ex = torch.exp((U_masked - U_max) * float(beta)) * M_cl
        se = ex.sum(dim=1, keepdim=True).clamp(min=1e-30)
        n_act = M_cl.sum(dim=1).clamp(min=1.0)
        lse = U_max.squeeze(1) + (1.0 / float(beta)) * (torch.log(se.squeeze(1)) - torch.log(n_act))

        S_inv = torch.cholesky_inverse(L_safe)
        W_T = W.transpose(-1, -2); X = torch.bmm(S_inv, W_T)
        tr_inv = torch.diagonal(S_inv, dim1=-2, dim2=-1).sum(dim=1) + inv_d.sum(dim=1) + (W_T * X).sum(dim=(1, 2))
        reg_val = (R_reg * R_reg) * (qm * env["C_reg"].unsqueeze(0)).sum(dim=(1, 2)) if R_reg > 0.0 else z.new_zeros((B,))
        val = lse + reg_val + mu * tr_inv
        valid = valid & torch.isfinite(val) & (tr_inv < 1e9)
        val = torch.where(valid, val, torch.full_like(val, 1e25))
        if not need_grad:
            return val, None, valid, U_cl

        # Exact analytic gradient centered at S_ref (zero cancellation!):
        w = ex / se  # [B, C_cl]
        ds_bar = torch.bmm(w.unsqueeze(1), dS_cl).squeeze(1)  # [B, K]
        dSigma = torch.bmm((dS_cl * w.unsqueeze(2)).transpose(1, 2), dS_cl)  # [B, K, K]
        if R_reg > 0.0:
            dSigma = dSigma + (R_reg * R_reg) * env["C_reg"].unsqueeze(0)

        if not env["has_pin"]:
            Y_full = torch.cat([torch.matmul(N_rc, Y1[:, :m_rc, :]), Y1[:, m_rc:, :], Y2], dim=1)
        else:
            Y_full = z.new_zeros((B, ndt, 1 + K))
            Y_full[:, :2 * n, :] = torch.matmul(N_rc, Y1[:, :m_rc, :])
            Y_full.index_copy_(1, s_kt, Y1[:, m_rc:, :])
            Y_full.index_copy_(1, d_kt, Y2)
        z_ref = P_ref + Y_full[:, :, 0]        # [B, ndt]
        Z_E = Ep.unsqueeze(0) - Y_full[:, :, 1:]  # [B, ndt, K]
        Z_basis = torch.cat([z_ref.unsqueeze(2), Z_E], dim=2)  # [B, ndt, 1 + K]

        H_mom = z.new_zeros((B, 1 + K, 1 + K))
        H_mom[:, 0, 0] = 1.0
        H_mom[:, 0, 1:] = ds_bar
        H_mom[:, 1:, 0] = ds_bar
        H_mom[:, 1:, 1:] = dSigma

        g_a0 = 2.0 * (z_ref + torch.bmm(Z_E, ds_bar.unsqueeze(2)).squeeze(2))
        G_M_quad = -torch.bmm(torch.bmm(Z_basis, H_mom), Z_basis.transpose(1, 2))
        K_inv = torch.cat([
            torch.cat([S_inv, -X], dim=2),
            torch.cat([-X.transpose(-1, -2), torch.diag_embed(inv_d) + torch.bmm(W, X)], dim=2),
        ], dim=1)
        K_sq = torch.bmm(K_inv, K_inv)
        if not env["has_pin"]:
            T_left = torch.cat([torch.matmul(N_rc, K_sq[:, :m_rc, :]), K_sq[:, m_rc:, :]], dim=1)
            G_M_tr = torch.cat([torch.matmul(T_left[:, :, :m_rc], N_rc_T), T_left[:, :, m_rc:]], dim=2)
        else:
            G_M_tr = torch.matmul(torch.matmul(env["N_E"], K_sq), env["N_E_T"])
        G_M = G_M_quad - mu * G_M_tr
        g_dt = 1.0 + torch.diagonal(G_M, dim1=-2, dim2=-1)
        g_F_a0_4 = 0.5 * g_a0[:, env["lin_a0_4"]].transpose(1, 2)
        g_F_M_6 = -G_M.view(B, ndt * ndt)[:, env["lin_gather_6"]].transpose(1, 2)
        g_F = g_F_u0 + torch.cat([g_F_a0_4, g_F_M_6], dim=2).index_select(2, env["ch_perm_10"])
        g_z = torch.cat([g_F.reshape(B, nF), g_dt, g_p.unsqueeze(1)], dim=1) * env["S_sc"]
        g_z = torch.where(valid.unsqueeze(1), g_z, torch.zeros_like(g_z))
        return val, g_z, valid, U_cl

    def solve_cluster_batch(
        self, Hr, Hc, S_cl_np: np.ndarray, M_cl_np: np.ndarray, stage_plan,
        R_reg: float = 0.0, precision="fp32", z_init_np=None, pin_s: int = 0, pin_d: int = 0,
        early_stop_val: float | None = None, trim_target: float | None = None,
    ):
        """Batched sync-free L-BFGS optimizing centroid-shifted smooth-max over multi-orbit clusters!
        stage_plan: sequence of (use_tiled, tau, mu, beta, n_it).
        """
        env = self._get_env(Hr, Hc, pin_s, pin_d, precision)
        dev = self.device; dtype = env["dtype"]
        B = len(S_cl_np); ndt = self.ndt; nF = self.ncell * 10; nvars = nF + ndt + 1

        S_act = torch.tensor(S_cl_np, device=dev, dtype=dtype)
        M_act = torch.tensor(M_cl_np, device=dev, dtype=dtype)
        if z_init_np is not None:
            z = torch.tensor(z_init_np, device=dev, dtype=dtype)
        else:
            z = torch.zeros((B, nvars), device=dev, dtype=dtype)
            z[:, nF:nF + ndt] = 2.4; z[:, -1] = 12.5

        hist_m = 10 if precision == "fp32" else 12
        p_hi = 25.0
        slope_floor = 4e-4 if precision == "fp32" else 1e-8
        curv_floor = 1e-11 if precision == "fp32" else 1e-14

        z_out_all = z.clone()
        act_idx = torch.arange(B, device=dev, dtype=torch.long)
        z_act = z

        for st_idx, (use_t, tau, mu, beta, n_it) in enumerate(stage_plan):
            B_act = int(act_idx.numel())
            if B_act == 0:
                break
            # Compute exact centroid of active cluster members for numerical stability:
            denom = M_act.sum(dim=1, keepdim=True).clamp(min=1.0)
            S_ref = (S_act * M_act.unsqueeze(2)).sum(dim=1) / denom
            dS_act = (S_act - S_ref.unsqueeze(1)) * M_act.unsqueeze(2)

            f, g, valid, U_cl = self._fg_cluster(env, z_act, S_ref, dS_act, M_act, float(beta), float(tau), float(mu), bool(use_t), True, R_reg=R_reg)
            for bump in (0.04, 0.15, 0.5, 1.2):
                need_b = ~valid
                if not bool(need_b.any()): break
                z_act[need_b, nF:nF + ndt] += float(bump * 3.0)
                f, g, valid, U_cl = self._fg_cluster(env, z_act, S_ref, dS_act, M_act, float(beta), float(tau), float(mu), bool(use_t), True, R_reg=R_reg)

            S_h = torch.zeros((hist_m, B_act, nvars), device=dev, dtype=dtype)
            Y_h = torch.zeros((hist_m, B_act, nvars), device=dev, dtype=dtype)
            R_h = torch.zeros((hist_m, B_act), device=dev, dtype=dtype)
            h_cnt = 0; h_pos = 0
            gamma = torch.ones(B_act, device=dev, dtype=dtype)
            won_act = torch.zeros(B_act, device=dev, dtype=torch.bool)
            if early_stop_val is not None:
                u_max = torch.where(M_act > 0.5, U_cl, torch.full_like(U_cl, -1e20)).max(dim=1).values
                won_act = valid & (u_max < float(early_stop_val))
            done = won_act.clone()

            for it in range(n_it):
                if bool(done.all()):
                    break
                q = g.clone(); alphas = [None] * h_cnt
                for i in range(h_cnt - 1, -1, -1):
                    idx = (h_pos - 1 - (h_cnt - 1 - i)) % hist_m
                    al = R_h[idx] * (S_h[idx] * q).sum(dim=1)
                    alphas[i] = al; q = q - al.unsqueeze(1) * Y_h[idx]
                r_vec = gamma.unsqueeze(1) * q
                for i in range(h_cnt):
                    idx = (h_pos - 1 - (h_cnt - 1 - i)) % hist_m
                    be = R_h[idx] * (Y_h[idx] * r_vec).sum(dim=1)
                    r_vec = r_vec + (alphas[i] - be).unsqueeze(1) * S_h[idx]
                d = -r_vec
                at_lo = (z_act[:, -1] <= 0.0) & (d[:, -1] < 0.0)
                at_hi = (z_act[:, -1] >= p_hi) & (d[:, -1] > 0.0)
                d[:, -1] = torch.where(at_lo | at_hi, torch.zeros_like(d[:, -1]), d[:, -1])
                slope = (g * d).sum(dim=1)
                bad_d = slope >= -1e-16
                d = torch.where(bad_d.unsqueeze(1), -g, d)
                slope = torch.where(bad_d, (g * d).sum(dim=1), slope)
                d = torch.where(done.unsqueeze(1), torch.zeros_like(d), d)

                step = torch.ones(B_act, device=dev, dtype=dtype)
                acc = done.clone(); z_new = z_act.clone()
                for _ls in range(8):
                    z_try = z_act + step.unsqueeze(1) * d
                    z_try[:, -1] = z_try[:, -1].clamp(0.0, p_hi)
                    f_try, _, v_try, _ = self._fg_cluster(env, z_try, S_ref, dS_act, M_act, float(beta), float(tau), float(mu), bool(use_t), False, R_reg=R_reg)
                    ok = (~acc) & v_try & (f_try <= f + 1e-4 * step * slope)
                    z_new = torch.where(ok.unsqueeze(1), z_try, z_new)
                    acc = acc | ok
                    step = torch.where(acc, step, step * 0.45)
                    if _ls >= 2 and bool(acc.all()):
                        break

                moved = acc & (~done)
                f_chk, g_new, v_chk, U_new = self._fg_cluster(env, z_new, S_ref, dS_act, M_act, float(beta), float(tau), float(mu), bool(use_t), True, R_reg=R_reg)
                ok_g = moved & v_chk
                s_vec = torch.where(ok_g.unsqueeze(1), z_new - z_act, torch.zeros_like(z_act))
                y_vec = torch.where(ok_g.unsqueeze(1), g_new - g, torch.zeros_like(g))
                sy = (s_vec * y_vec).sum(dim=1); yy = (y_vec * y_vec).sum(dim=1)
                upd = ok_g & (sy > curv_floor * torch.sqrt((s_vec * s_vec).sum(dim=1) * yy + 1e-30))
                S_h[h_pos] = torch.where(upd.unsqueeze(1), s_vec, torch.zeros_like(s_vec))
                Y_h[h_pos] = torch.where(upd.unsqueeze(1), y_vec, torch.zeros_like(y_vec))
                R_h[h_pos] = torch.where(upd, 1.0 / sy.clamp(min=1e-30), torch.zeros_like(sy))
                gamma = torch.where(upd, (sy / yy.clamp(min=1e-30)).clamp(1e-6, 1e6), gamma)
                h_pos = (h_pos + 1) % hist_m; h_cnt = min(hist_m, h_cnt + 1)
                z_act = torch.where(ok_g.unsqueeze(1), z_new, z_act)
                f = torch.where(ok_g, f_chk, f)
                g = torch.where(ok_g.unsqueeze(1), g_new, g)
                U_cl = torch.where(ok_g.unsqueeze(1), U_new, U_cl)
                if early_stop_val is not None:
                    u_max = torch.where(M_act > 0.5, U_cl, torch.full_like(U_cl, -1e20)).max(dim=1).values
                    won_act = won_act | (ok_g & (u_max < float(early_stop_val)))
                done = done | won_act | (~ok_g) | ((-slope) < slope_floor)
                if (it & 7) == 7 and bool(done.all()):
                    break

            # Adaptive outlier trimming between tiled stages:
            if trim_target is not None and bool(use_t) and st_idx < len(stage_plan) - 1 and S_act.shape[1] >= 4:
                u_masked = torch.where(M_act > 0.5, U_cl, torch.full_like(U_cl, -1e20))
                u_max = u_masked.max(dim=1).values
                u_min = torch.where(M_act > 0.5, U_cl, torch.full_like(U_cl, 1e20)).min(dim=1).values
                n_act_c = (M_act > 0.5).sum(dim=1)
                n_good_c = ((M_act > 0.5) & (U_cl < float(trim_target) + 0.5)).sum(dim=1)
                need_trim = (~won_act) & (u_max > float(trim_target) + 0.05) & (n_act_c >= 4) & (n_good_c >= 2)
                if bool(need_trim.any()):
                    u_sort = torch.where(M_act > 0.5, U_cl, torch.full_like(U_cl, 1e20))
                    order = torch.argsort(u_sort, dim=1)
                    ranks = torch.empty_like(order)
                    ranks.scatter_(1, order, torch.arange(S_act.shape[1], device=dev).unsqueeze(0).expand(B_act, -1))
                    keep_k = torch.clamp((n_act_c * 65) // 100, min=2).unsqueeze(1)
                    trimmed_m = torch.where((ranks < keep_k) & (M_act > 0.5), M_act, torch.zeros_like(M_act))
                    M_act = torch.where(need_trim.unsqueeze(1), trimmed_m, M_act)
                if st_idx >= len(stage_plan) - 2:
                    won_act = won_act | (u_min > float(trim_target) + 2.5)

            z_out_all.index_copy_(0, act_idx, z_act)
            if bool(won_act.any()):
                keep_m = ~won_act
                act_idx = act_idx[keep_m]
                z_act = z_act[keep_m].contiguous()
                S_act = S_act[keep_m].contiguous()
                M_act = M_act[keep_m].contiguous()

        return z_out_all.cpu().numpy()

    def audit_batch_gpu_fp64(
        self, Hr, Hc, z_np: np.ndarray, dt_bump: float = 0.0004,
        pin_s: int = 0, pin_d: int = 0, skip_f32_round: bool = False, lmin_min: float = 1e-4,
    ):
        env = self._get_env(Hr, Hc, pin_s, pin_d, "fp64")
        dev = self.device; n = self.n; nd = self.nd; ndt = self.ndt; nF = self.ncell * 10
        B_tot = len(z_np)
        z_in = np.array(z_np, dtype=np.float64, copy=True)
        if dt_bump != 0.0:
            z_in[:, nF:nF + ndt] += dt_bump / 0.25
        if not skip_f32_round:
            # Quantize F to exact float32 BEFORE auditing so stored F_f32 matches audited certificate bit-for-bit!
            F_f32 = (z_in[:, :nF] * 0.02).astype(np.float32)
            z_in[:, :nF] = F_f32.astype(np.float64) / 0.02
        z_t = torch.tensor(z_in, device=dev, dtype=torch.float64)
        F, dt, pv, a0, Mtt = self._build_a0_M(env, z_t)
        s_kt = env["s_keep_t"]; d_kt = env["d_keep_t"]
        d_D = dt[:, 2 * n + nd:] if not env["has_pin"] else dt.index_select(1, d_kt)
        d_ok = d_D.min(dim=1).values > 1e-8
        inv_d = 1.0 / d_D.clamp(min=1e-12)
        N_rc = env["N_rc"]; N_rc_T = env["N_rc_T"]; Ep = env["Ep"]
        q_rr = torch.matmul(torch.matmul(N_rc_T, Mtt[:, :2 * n, :2 * n]), N_rc)
        if not env["has_pin"]:
            q_rs = torch.matmul(N_rc_T, Mtt[:, :2 * n, 2 * n:2 * n + nd])
            q_rd = torch.matmul(N_rc_T, Mtt[:, :2 * n, 2 * n + nd:])
            q_sd = Mtt[:, 2 * n:2 * n + nd, 2 * n + nd:]
            d_S = dt[:, 2 * n:2 * n + nd]
        else:
            q_rs = torch.matmul(N_rc_T, Mtt[:, :2 * n, :].index_select(2, s_kt))
            q_rd = torch.matmul(N_rc_T, Mtt[:, :2 * n, :].index_select(2, d_kt))
            q_sd = Mtt.index_select(1, s_kt).index_select(2, d_kt)
            d_S = dt.index_select(1, s_kt)
        A_blk = torch.cat([torch.cat([q_rr, q_rs], dim=2), torch.cat([q_rs.transpose(-1, -2), torch.diag_embed(d_S)], dim=2)], dim=1)
        B_blk = torch.cat([q_rd, q_sd], dim=1)
        W = inv_d.unsqueeze(2) * B_blk.transpose(-1, -2)
        L_s, info = torch.linalg.cholesky_ex(A_blk - torch.bmm(B_blk, W))
        lmin_ok = torch.diagonal(L_s, dim1=-2, dim2=-1).min(dim=1).values > float(lmin_min)
        valid = d_ok & (info == 0) & lmin_ok
        L_safe = torch.where(valid.view(B_tot, 1, 1), L_s, env["eye_m1"])

        tgt16 = pv.unsqueeze(1) * env["W16"].unsqueeze(0) + (1.0 - pv).unsqueeze(1) * env["B16"].unsqueeze(0)
        Z = tgt16.unsqueeze(1) - torch.matmul(F, env["M10_T"])
        if env["has_pin"]: Z = Z + env["pin_bias"]
        if self.is_uniform_2x2:
            u0, _ = eval_t2x2_analytic(Z, n, None, False)
        elif self.is_analytic_12:
            u0_2, _ = eval_t2x2_list_analytic(Z, self.cell_idx_2x2, None, False)
            u0_1, _, _, _ = eval_t12_21_11_analytic(Z, self.cell_idx_1x2, self.cell_idx_2x1, self.cell_idx_1x1, None, False)
            u0 = u0_2 + u0_1
        else:
            u0_2, _ = eval_t2x2_list_analytic(Z, self.cell_idx_2x2, None, False)
            u0_r = eval_tiles_general_torch(Z.index_select(1, self.rest_cells_global), self.rest_tile_specs, None)
            u0 = u0_2 + u0_r

        MEp = torch.matmul(Mtt, Ep)
        if env["has_pin"]:
            vp = env["v_pin"]; Mv = torch.matmul(Mtt, vp)
            a_eff = a0 - Mv
            c_pin = 2.0 * (a0 * vp).sum(dim=1) - (vp * Mv).sum(dim=1)
        else:
            a_eff = a0
            c_pin = torch.zeros(B_tot, device=dev, dtype=torch.float64)

        R_rhs = torch.cat([a_eff.unsqueeze(2), MEp], dim=2)
        if not env["has_pin"]:
            B1 = torch.cat([torch.matmul(N_rc_T, R_rhs[:, :2 * n, :]), R_rhs[:, 2 * n:2 * n + nd, :]], dim=1)
            B2 = R_rhs[:, 2 * n + nd:, :]
        else:
            B1 = torch.cat([torch.matmul(N_rc_T, R_rhs[:, :2 * n, :]), R_rhs.index_select(1, s_kt)], dim=1)
            B2 = R_rhs.index_select(1, d_kt)
        inv_d_B2 = inv_d.unsqueeze(2) * B2
        Y1 = torch.cholesky_solve(B1 - torch.bmm(B_blk, inv_d_B2), L_safe)
        Y2 = inv_d_B2 - torch.bmm(W, Y1)

        quad_a = (B1[:, :, 0] * Y1[:, :, 0]).sum(dim=1) + (B2[:, :, 0] * Y2[:, :, 0]).sum(dim=1)
        bc = u0 + dt.sum(dim=1) + c_pin + quad_a + 1e-5
        cross = (B1[:, :, 1:] * Y1[:, :, 0:1]).sum(dim=1) + (B2[:, :, 1:] * Y2[:, :, 0:1]).sum(dim=1)
        lv = 2.0 * torch.matmul(a_eff, Ep) - 2.0 * cross
        q_term = torch.bmm(B1[:, :, 1:].transpose(-1, -2), Y1[:, :, 1:]) + torch.bmm(B2[:, :, 1:].transpose(-1, -2), Y2[:, :, 1:])
        qm = -torch.matmul(Ep.T, MEp) + q_term
        qm = 0.5 * (qm + qm.transpose(-1, -2))
        return z_in, bc, lv, qm, valid


def load_dinic_lib(so_path: str | None):
    if not so_path or not os.path.exists(so_path):
        return None
    lib = ctypes.CDLL(so_path)
    assert lib.exact_self_test() == 0, "Dinic exact_self_test failed!"
    lib.exact_solve_profile.argtypes = [
        ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ctypes.c_int, ctypes.POINTER(ctypes.c_int32), ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
    ]
    lib.exact_solve_profile.restype = ctypes.c_int
    return lib


def solve_dinic_batch(dinic_lib, n: int, target: int, nodes: list[tuple], max_nodes: int = 2500, n_threads: int = 8):
    """Parallel C++ Dinic exact-flow fallback on Stage-B nodes. Returns dict[node] -> int32 stream array."""
    if dinic_lib is None or not nodes:
        return {}

    def _one(nd):
        Hr, Hc, pr, pc = nd
        Hr_c = (ctypes.c_int * len(Hr))(*Hr); pr_c = (ctypes.c_int * len(pr))(*pr)
        Hc_c = (ctypes.c_int * len(Hc))(*Hc); pc_c = (ctypes.c_int * len(pc))(*pc)
        buf = (ctypes.c_int32 * 200000)()
        out_n = ctypes.c_int(); stats = (ctypes.c_int * 3)()
        rc = dinic_lib.exact_solve_profile(n, target, len(Hr), Hr_c, pr_c, len(Hc), Hc_c, pc_c,
                                           max_nodes, buf, 200000, ctypes.byref(out_n), stats)
        if rc > 0:
            return nd, np.ctypeslib.as_array(buf)[:rc].copy()
        return nd, None

    out = {}
    with ThreadPoolExecutor(max_workers=n_threads) as pool:
        for nd, stream in pool.map(_one, nodes):
            if stream is not None:
                out[nd] = stream
    return out


def pack_one_z_f32(z_vec: np.ndarray, var_scale: np.ndarray, ncell: int, ndt: int):
    """Compact single-cert lossless storage (~2x smaller RAM than float64 z): (F_f32 [ncell,10], dt_f64 [ndt], p_f64)."""
    nF = ncell * 10
    zv = z_vec * var_scale
    return (
        zv[:nF].reshape(ncell, 10).astype(np.float32),
        zv[nF:nF + ndt].copy(),
        float(np.clip(zv[-1], 0.0, 1.0)),
    )


def pack_z_list_f32(zl: list, var_scale: np.ndarray, ncell: int, ndt: int):
    """Exact lossless-for-audited-FP32 storage: F as float32 [M, ncell, 10], dt as float64 [M, ndt], p as float64 [M]."""
    M = len(zl)
    if M == 0:
        return (
            np.zeros((0, ncell, 10), np.float32),
            np.zeros((0, ndt), np.float64),
            np.zeros((0,), np.float64),
        )
    F_f32 = np.empty((M, ncell, 10), dtype=np.float32)
    dt_f64 = np.empty((M, ndt), dtype=np.float64)
    p_f64 = np.empty((M,), dtype=np.float64)
    nF = ncell * 10
    if all(isinstance(x, tuple) for x in zl):
        for i, (fi, dti, pi) in enumerate(zl):
            F_f32[i] = fi
            dt_f64[i] = dti
            p_f64[i] = pi
        return F_f32, dt_f64, p_f64
    if any(isinstance(x, tuple) for x in zl):
        for i, item in enumerate(zl):
            if isinstance(item, tuple):
                F_f32[i], dt_f64[i], p_f64[i] = item
            else:
                zv = item * var_scale
                F_f32[i] = zv[:nF].reshape(ncell, 10).astype(np.float32)
                dt_f64[i] = zv[nF:nF + ndt]
                p_f64[i] = float(np.clip(zv[-1], 0.0, 1.0))
        return F_f32, dt_f64, p_f64
    CHUNK = 4096
    for s0 in range(0, M, CHUNK):
        s1 = min(M, s0 + CHUNK)
        Z_c = np.stack(zl[s0:s1], axis=0)
        Z_c *= var_scale[None, :]
        F_f32[s0:s1] = Z_c[:, :nF].reshape(-1, ncell, 10).astype(np.float32)
        dt_f64[s0:s1] = Z_c[:, nF:nF + ndt]
        p_f64[s0:s1] = np.clip(Z_c[:, -1], 0.0, 1.0)
    return F_f32, dt_f64, p_f64


def unpack_z_list_f32(F_f32: np.ndarray, dt_f64: np.ndarray, p_f64: np.ndarray, var_scale: np.ndarray) -> list[np.ndarray]:
    M = len(p_f64)
    if M == 0:
        return []
    nF = F_f32.shape[1] * 10
    ndt = dt_f64.shape[1]
    inv_scale = 1.0 / var_scale
    out: list[np.ndarray] = []
    CHUNK = 4096
    for s0 in range(0, M, CHUNK):
        s1 = min(M, s0 + CHUNK)
        mc = s1 - s0
        xv = np.empty((mc, nF + ndt + 1), dtype=np.float64)
        xv[:, :nF] = F_f32[s0:s1].reshape(mc, nF).astype(np.float64)
        xv[:, nF:nF + ndt] = dt_f64[s0:s1]
        xv[:, -1] = p_f64[s0:s1]
        xv *= inv_scale[None, :]
        for i in range(mc):
            out.append(xv[i].copy())
    return out


def flip_color_z(z_arr: np.ndarray, ncell: int) -> np.ndarray:
    """Exact color-flip warm-start transform for z: negates odd-degree F channels (R,C,S,D) and sends p -> 1-p."""
    z_out = z_arr.copy()
    nF = ncell * 10
    F_view = z_out[:, :nF].reshape(-1, ncell, 10)
    F_view[:, :, [0, 1, 3, 6]] *= -1.0
    z_out[:, -1] = 25.0 - z_out[:, -1]  # since p = 0.04 * z[-1], 1 - p <-> 25 - z[-1]
    return z_out


def run_analytic_grad_selftest(prover: GeneralProverGPU):
    """Verify tiled gradient (analytic T2x2 or hybrid analytic 2x2 + {2,3}) matches finite differences to < 1e-7."""
    H = default_h5(prover.n)
    env = prover._get_env(H, H, 0, 0, "fp64")
    nF = prover.ncell * 10; nvars = nF + prover.ndt + 1
    torch.manual_seed(0)
    z = torch.zeros((1, nvars), device=prover.device, dtype=torch.float64)
    z[:, nF:nF + prover.ndt] = 2.4; z[:, -1] = 12.5
    z[:, :nF] = 0.05 * torch.randn(1, nF, device=prover.device, dtype=torch.float64)
    P = torch.zeros((1, prover.ndt, 1), device=prover.device, dtype=torch.float64)
    cw = torch.ones((1,), device=prover.device, dtype=torch.float64)
    am = torch.ones((1, 1, 1), device=prover.device, dtype=torch.float64)
    _, g0, ok = prover._fg(env, z, P, cw, am, 0.05, 0.004, True, True)
    assert bool(ok[0])
    eps = 1e-6; max_err = 0.0
    # Test cells across both 2x2 and central width-3 bands, plus dt and p:
    mid_cell = (prover.n // 2) * prover.n + (prover.n // 2)
    test_idx = [0, 3, 17, mid_cell * 10 + 1, mid_cell * 10 + 4, nF - 1, nF, nF + 10, nvars - 1]
    for idx in test_idx:
        zp = z.clone(); zp[0, idx] += eps
        zm = z.clone(); zm[0, idx] -= eps
        vp, _, _ = prover._fg(env, zp, P, cw, am, 0.05, 0.004, True, False)
        vm, _, _ = prover._fg(env, zm, P, cw, am, 0.05, 0.004, True, False)
        fd = float((vp - vm) / (2.0 * eps))
        max_err = max(max_err, abs(float(g0[0, idx]) - fd))
    assert max_err < 1e-7, f"Tiled grad mismatch: {max_err:.2e}"

    # Verify multi-orbit cluster smooth-max analytic gradient (unpinned + R_reg > 0, and pinned with mask!):
    max_cl_err = 0.0
    for ps, pd, r_reg in ((0, 0, 0.25), (1, -1, 0.0)):
        env_c = prover._get_env(H, H, ps, pd, "fp64")
        K = env_c["K"]
        S_cl = torch.randn(1, 5, K, device=prover.device, dtype=torch.float64) * 1.5
        M_cl = torch.tensor([[1.0, 1.0, 1.0, 1.0, 0.0]], device=prover.device, dtype=torch.float64)
        S_ref = (S_cl * M_cl.unsqueeze(2)).sum(dim=1) / M_cl.sum(dim=1, keepdim=True)
        dS_cl = (S_cl - S_ref.unsqueeze(1)) * M_cl.unsqueeze(2)
        _, gc0, okc, _ = prover._fg_cluster(env_c, z, S_ref, dS_cl, M_cl, 6.0, 0.05, 0.004, True, True, R_reg=r_reg)
        assert bool(okc[0])
        for idx in test_idx:
            zp = z.clone(); zp[0, idx] += eps
            zm = z.clone(); zm[0, idx] -= eps
            vp, _, _, _ = prover._fg_cluster(env_c, zp, S_ref, dS_cl, M_cl, 6.0, 0.05, 0.004, True, False, R_reg=r_reg)
            vm, _, _, _ = prover._fg_cluster(env_c, zm, S_ref, dS_cl, M_cl, 6.0, 0.05, 0.004, True, False, R_reg=r_reg)
            fd = float((vp - vm) / (2.0 * eps))
            max_cl_err = max(max_cl_err, abs(float(gc0[0, idx]) - fd))
    assert max_cl_err < 1e-7, f"Cluster tiled grad mismatch: {max_cl_err:.2e}"

    if prover.is_uniform_2x2:
        mode = "analytic T2x2"
    elif prover.is_analytic_12:
        mode = f"zero-autograd analytic {len(prover.cell_idx_2x2)}x(2x2) + {len(prover.cell_idx_1x2)}x(1x2) + {len(prover.cell_idx_2x1)}x(2x1) + {len(prover.cell_idx_1x1)}x(1x1)"
    else:
        mode = f"hybrid analytic {len(prover.cell_idx_2x2)}x(2x2) + {len(prover.rest_cells_global)} rest cells"
    print(f"  [SELF-TEST] {mode} gradient verified (point fd={max_err:.2e}, cluster fd={max_cl_err:.2e})", flush=True)


def build_spatial_clusters(
    S_pts: np.ndarray,
    best_sc_pts: np.ndarray | None,
    target: float,
    cluster_size: int,
    rng: np.random.Generator,
    strat_rc: bool = True,
):
    """Fast O(M log M) stratified recursive variance-axis bisection into spatial clusters of size <= cluster_size.
    Returns (S_cl [N_cl, C_max, K], M_cl [N_cl, C_max], boxes: list[np.ndarray of local indices]).
    """
    M, K = S_pts.shape
    if M == 0:
        return np.zeros((0, 1, K), np.float64), np.zeros((0, 1), np.float64), []
    csz = max(2, int(cluster_size))

    # Stratify by (row_sum, col_sum, difficulty_tier) so orbits inside each cluster share optimal tilt p & difficulty:
    strata: dict[tuple, list[int]] = defaultdict(list)
    k_half = K // 2
    if strat_rc and (K % 2 == 0):
        r_sum = np.rint(S_pts[:, :k_half].sum(axis=1)).astype(np.int64)
        c_sum = np.rint(S_pts[:, k_half:].sum(axis=1)).astype(np.int64)
    else:
        r_sum = np.zeros(M, dtype=np.int64)
        c_sum = np.zeros(M, dtype=np.int64)
    if best_sc_pts is not None:
        tiers = np.where(best_sc_pts < target + 0.5, 0, np.where(best_sc_pts < target + 1.5, 1, 2))
    else:
        tiers = np.zeros(M, dtype=np.int64)
    for i in range(M):
        strata[(int(r_sum[i]), int(c_sum[i]), int(tiers[i]))].append(i)

    boxes: list[np.ndarray] = []
    for idx_list in strata.values():
        stack = [np.array(idx_list, dtype=np.int64)]
        while stack:
            cur = stack.pop()
            if len(cur) <= csz:
                boxes.append(cur)
                continue
            pts = S_pts[cur]
            spread = np.ptp(pts, axis=0)
            ax = int(np.argmax(spread))
            if spread[ax] <= 0.0:
                for s0 in range(0, len(cur), csz):
                    boxes.append(cur[s0:s0 + csz])
                continue
            ord_i = np.argsort(pts[:, ax], kind="mergesort")
            mid = len(cur) // 2
            stack.append(cur[ord_i[:mid]])
            stack.append(cur[ord_i[mid:]])

    # Shuffle boxes so parallel GPU batches sample geographically separated clusters:
    perm = rng.permutation(len(boxes))
    boxes = [boxes[int(i)] for i in perm]
    N_cl = len(boxes)
    C_max = max(len(b) for b in boxes)
    S_cl = np.zeros((N_cl, C_max, K), dtype=np.float64)
    M_cl = np.zeros((N_cl, C_max), dtype=np.float64)
    for bi, b in enumerate(boxes):
        lb = len(b)
        S_cl[bi, :lb, :] = S_pts[b]
        M_cl[bi, :lb] = 1.0
    return S_cl, M_cl, boxes


def empty_v3_pool(ncell: int, ndt: int) -> dict[str, np.ndarray]:
    return dict(
        q16=np.zeros((0, ncell, 10), dtype=np.int16),
        qscale=np.zeros((0, 10), dtype=np.float64),
        qdt=np.zeros((0, ndt), dtype=np.float64),
        qp=np.zeros((0,), dtype=np.float64),
        f32=np.zeros((0, ncell, 10), dtype=np.float32),
        dt=np.zeros((0, ndt), dtype=np.float64),
        p=np.zeros((0,), dtype=np.float64),
    )


def prune_and_quantize_pool_v3(
    prover: GeneralProverGPU,
    Hr: tuple[int, ...],
    Hc: tuple[int, ...],
    certs_list: list,
    S_targets_np: np.ndarray,
    target_branch_ids: np.ndarray,
    branch_specs: list[tuple],
    pin_s: int,
    pin_d: int,
    thr_prover: float,
    use_abs_lin: bool = True,
    quantize_i16: bool = True,
):
    """Global greedy set-cover pruning + exact GPU-FP64-verified int16 quantization with seamless FP32 fallback!
    branch_specs:
      - If use_abs_lin=True: [(perm_inv_list_t, perm_list_t, None)] (single branch taking -|lv @ spg|).
      - If use_abs_lin=False: [(perm_inv_list_t, perm_list_t, sign_list), ...] indexed by target_branch_ids.
    Returns (v3_pool_dict, (orig_count, pruned_count, n_q16, n_f32)).
    """
    ncell = prover.ncell; ndt = prover.ndt; nF = ncell * 10
    K = len(Hr) + len(Hc); K2 = K * K
    orig_n = len(certs_list)
    M_t = len(S_targets_np)
    if orig_n == 0 or M_t == 0:
        return empty_v3_pool(ncell, ndt), (orig_n, 0, 0, 0)

    F_all_f32, dt_all_f64, p_all_f64 = pack_z_list_f32(certs_list, prover.var_scale_np, ncell, ndt)
    inv_scale = 1.0 / prover.var_scale_np

    def _to_z_chunk(F_chunk_f64: np.ndarray, dt_chunk: np.ndarray, p_chunk: np.ndarray) -> np.ndarray:
        mc = len(p_chunk)
        xv = np.empty((mc, nF + ndt + 1), dtype=np.float64)
        xv[:, :nF] = F_chunk_f64.reshape(mc, nF)
        xv[:, nF:nF + ndt] = dt_chunk
        xv[:, -1] = p_chunk
        xv *= inv_scale[None, :]
        return xv

    S_t = torch.tensor(S_targets_np, device=prover.device, dtype=torch.float64)
    S_32 = S_t.to(torch.float32).contiguous()
    max_s = float(torch.max(S_32.abs()).item()) if len(S_32) > 0 else 1.0
    max_s2 = max_s * max_s
    # Accept hits up to thr_prover + 5e-6 (still 5x stricter than C++ verifier's target - 1e-6) so 1-ULP pack/unpack
    # or cuSOLVER batch-size differences can never flip a borderline verified hit!
    thr_check = float(thr_prover) + 5e-6
    br_targets_idx = [np.flatnonzero(target_branch_ids == bi) for bi in range(len(branch_specs))]
    br_targets_t = [torch.tensor(arr, device=prover.device, dtype=torch.long) for arr in br_targets_idx]

    # Step 1: Global exact FP64 hit collection across all candidate certs:
    hits_r_all: list[np.ndarray] = []
    hits_c_all: list[np.ndarray] = []
    CERT_CHUNK = 512
    M_CHUNK = 65536
    for c0 in range(0, orig_n, CERT_CHUNK):
        c1 = min(orig_n, c0 + CERT_CHUNK)
        z_c = _to_z_chunk(F_all_f32[c0:c1].astype(np.float64), dt_all_f64[c0:c1], p_all_f64[c0:c1])
        _, bcs, lvs, qms, val = prover.audit_batch_gpu_fp64(Hr, Hc, z_c, dt_bump=0.0, pin_s=pin_s, pin_d=pin_d, skip_f32_round=True, lmin_min=2e-5)
        ok_i = torch.nonzero(val, as_tuple=False).squeeze(1)
        if len(ok_i) == 0:
            continue
        ok_np = ok_i.cpu().numpy()
        bcs_o = bcs.index_select(0, ok_i); lvs_o = lvs.index_select(0, ok_i); qms_o = qms.index_select(0, ok_i)
        C = len(ok_i)
        bc32 = bcs_o.to(torch.float32)[:, None]
        # Rigorous per-cert L1 FP32 screen error bound (handles large |lv|/|qm| cancellation even when |bc| is small!):
        lv_l1 = lvs_o.abs().sum(dim=1, keepdim=True).to(torch.float32)
        qm_l1 = qms_o.abs().sum(dim=(1, 2)).unsqueeze(1).to(torch.float32)
        scr_thr = float(thr_check) + 2e-4 * (bc32.abs() + lv_l1 * max_s + qm_l1 * max_s2) + 1.5

        for bi, (pinv_list, pt_list, sgn_list) in enumerate(branch_specs):
            t_loc_np = br_targets_idx[bi]
            if len(t_loc_np) == 0:
                continue
            t_loc_t = br_targets_t[bi]
            lv32_p = [lvs_o.index_select(1, ip).to(torch.float32).contiguous() for ip in pinv_list]
            qm32_p = [qms_o.index_select(1, ip).index_select(2, ip).reshape(C, K2).to(torch.float32).contiguous() for ip in pinv_list]
            Nt = len(t_loc_np)
            for m0 in range(0, Nt, M_CHUNK):
                m1 = min(Nt, m0 + M_CHUNK)
                sub_t = t_loc_t[m0:m1]
                sp_sub = S_32.index_select(0, sub_t)
                out_sub = (sp_sub[:, :, None] * sp_sub[:, None, :]).reshape(m1 - m0, K2)
                sp_T = sp_sub.T; out_T = out_sub.T
                b32 = torch.full((C, m1 - m0), 1e9, device=prover.device, dtype=torch.float32)
                for gi in range(len(pt_list)):
                    if use_abs_lin:
                        b32 = torch.minimum(b32, bc32 + torch.matmul(qm32_p[gi], out_T) - torch.matmul(lv32_p[gi], sp_T).abs())
                    else:
                        b32 = torch.minimum(b32, bc32 + torch.matmul(qm32_p[gi], out_T) + float(sgn_list[gi]) * torch.matmul(lv32_p[gi], sp_T))
                cci, cmi = torch.nonzero(b32 < scr_thr, as_tuple=True)
                if len(cci) > 0:
                    for p0 in range(0, len(cci), 262144):
                        cs = cci[p0:p0 + 262144]; ms = cmi[p0:p0 + 262144]
                        spc = S_t.index_select(0, sub_t.index_select(0, ms))
                        bcc = bcs_o.index_select(0, cs); lvc = lvs_o.index_select(0, cs); qmc = qms_o.index_select(0, cs)
                        b64 = torch.full((len(cs),), 1e9, device=prover.device, dtype=torch.float64)
                        if use_abs_lin:
                            for pt in pt_list:
                                spg = spc.index_select(1, pt)
                                b64 = torch.minimum(b64, bcc + torch.einsum("pi,pij,pj->p", spg, qmc, spg) - (lvc * spg).sum(dim=1).abs())
                        else:
                            for pt, sgn in zip(pt_list, sgn_list):
                                spg = spc.index_select(1, pt)
                                b64 = torch.minimum(b64, bcc + torch.einsum("pi,pij,pj->p", spg, qmc, spg) + float(sgn) * (lvc * spg).sum(dim=1))
                        cf = b64 < thr_check
                        if bool(cf.any()):
                            hits_r_all.append(c0 + ok_np[cs[cf].cpu().numpy()])
                            hits_c_all.append(t_loc_np[ms[cf].cpu().numpy() + m0])

    # Pure-FP64 rescue sweep (zero FP32 pre-screen!) if any rare extreme-magnitude target was missed above:
    covered_mask = np.zeros(M_t, dtype=bool)
    if hits_c_all:
        for hc_arr in hits_c_all:
            covered_mask[hc_arr] = True
    miss_ids = np.flatnonzero(~covered_mask)
    if len(miss_ids) > 0:
        for c0 in range(0, orig_n, CERT_CHUNK):
            c1 = min(orig_n, c0 + CERT_CHUNK)
            z_c = _to_z_chunk(F_all_f32[c0:c1].astype(np.float64), dt_all_f64[c0:c1], p_all_f64[c0:c1])
            _, bcs, lvs, qms, val = prover.audit_batch_gpu_fp64(Hr, Hc, z_c, dt_bump=0.0, pin_s=pin_s, pin_d=pin_d, skip_f32_round=True, lmin_min=5e-6)
            ok_i = torch.nonzero(val, as_tuple=False).squeeze(1)
            if len(ok_i) == 0:
                continue
            ok_np = ok_i.cpu().numpy()
            bcs_o = bcs.index_select(0, ok_i); lvs_o = lvs.index_select(0, ok_i); qms_o = qms.index_select(0, ok_i)
            for bi, (_, pt_list, sgn_list) in enumerate(branch_specs):
                sub_m = miss_ids[target_branch_ids[miss_ids] == bi]
                if len(sub_m) == 0:
                    continue
                spc = S_t.index_select(0, torch.tensor(sub_m, device=prover.device, dtype=torch.long))
                b64 = torch.full((len(ok_i), len(sub_m)), 1e9, device=prover.device, dtype=torch.float64)
                if use_abs_lin:
                    for pt in pt_list:
                        spg = spc.index_select(1, pt)
                        qv = torch.einsum("mi,cij,mj->cm", spg, qms_o, spg)
                        lv = torch.matmul(lvs_o, spg.T).abs()
                        b64 = torch.minimum(b64, bcs_o[:, None] + qv - lv)
                else:
                    for pt, sgn in zip(pt_list, sgn_list):
                        spg = spc.index_select(1, pt)
                        qv = torch.einsum("mi,cij,mj->cm", spg, qms_o, spg)
                        lv = float(sgn) * torch.matmul(lvs_o, spg.T)
                        b64 = torch.minimum(b64, bcs_o[:, None] + qv + lv)
                ci_m, mi_m = torch.nonzero(b64 < thr_check, as_tuple=True)
                if len(ci_m) > 0:
                    hits_r_all.append(c0 + ok_np[ci_m.cpu().numpy()])
                    hits_c_all.append(sub_m[mi_m.cpu().numpy()])

    assert hits_r_all, f"Global greedy set-cover found zero hits for {Hr}x{Hc}!"
    hr = np.concatenate(hits_r_all); hc = np.concatenate(hits_c_all)
    order_r = np.argsort(hr, kind="mergesort"); hr_s = hr[order_r]; hc_s = hc[order_r]
    c_ptr = np.searchsorted(hr_s, np.arange(orig_n + 1))
    order_col = np.argsort(hc, kind="mergesort"); col_r = hr[order_col]; col_c = hc[order_col]
    col_ptr = np.searchsorted(col_c, np.arange(M_t + 1))

    gains = (c_ptr[1:] - c_ptr[:-1]).astype(np.int64)
    col_alive = np.ones(M_t, dtype=bool)
    kept_ids: list[int] = []
    assigned_targets: list[np.ndarray] = []
    while True:
        bi = int(np.argmax(gains))
        if int(gains[bi]) <= 0:
            break
        cols_hit = hc_s[c_ptr[bi]:c_ptr[bi + 1]]
        new_dead = cols_hit[col_alive[cols_hit]]
        if len(new_dead) == 0:
            gains[bi] = 0
            continue
        col_alive[new_dead] = False
        for col_i in new_dead.tolist():
            owners = col_r[col_ptr[col_i]:col_ptr[col_i + 1]]
            gains[owners] -= 1
        kept_ids.append(bi)
        assigned_targets.append(new_dead.copy())

    uncov = int(col_alive.sum())
    assert uncov == 0, f"Global greedy set-cover left {uncov}/{M_t} targets uncovered on {Hr}x{Hc} pin=({pin_s},{pin_d})!"
    M_k = len(kept_ids)
    kept_idx_np = np.array(kept_ids, dtype=np.int64)
    F_k = F_all_f32[kept_idx_np]
    dt_k = dt_all_f64[kept_idx_np]
    p_k = p_all_f64[kept_idx_np]

    if not quantize_i16:
        pool = empty_v3_pool(ncell, ndt)
        pool["f32"] = np.ascontiguousarray(F_k, dtype=np.float32)
        pool["dt"] = np.ascontiguousarray(dt_k, dtype=np.float64)
        pool["p"] = np.ascontiguousarray(p_k, dtype=np.float64)
        return pool, (orig_n, M_k, 0, M_k)

    # Step 2: Per-channel INT16 quantization + exact round-trip FP64 audit verification + seamless FP32 fallback!
    F_k64 = F_k.astype(np.float64)
    abs_max = np.max(np.abs(F_k64), axis=1)  # [M_k, 10]
    scale_k = np.where(abs_max > 0.0, abs_max / 32767.0, 0.0)
    safe_sc = np.where(scale_k > 0.0, scale_k, 1.0)
    F_q16 = np.where(
        scale_k[:, None, :] > 0.0,
        np.clip(np.rint(F_k64 / safe_sc[:, None, :]), -32767.0, 32767.0),
        0.0,
    ).astype(np.int16)
    F_deq = F_q16.astype(np.float64) * scale_k[:, None, :]
    dt_q_out = dt_k.copy()
    q_ok = np.zeros(M_k, dtype=bool)

    def _verify_deq_subset(sub_ids: np.ndarray, dt_bump: float):
        """Audit exact dequantized FP64 certs on GPU and verify EVERY assigned target still < thr_prover."""
        if len(sub_ids) == 0:
            return
        for s0 in range(0, len(sub_ids), CERT_CHUNK):
            sub_c = sub_ids[s0:s0 + CERT_CHUNK]
            dt_try = dt_k[sub_c] + dt_bump
            z_c = _to_z_chunk(F_deq[sub_c], dt_try, p_k[sub_c])
            _, bcs, lvs, qms, val = prover.audit_batch_gpu_fp64(
                Hr, Hc, z_c, dt_bump=0.0, pin_s=pin_s, pin_d=pin_d, skip_f32_round=True
            )
            val_np = val.cpu().numpy()
            # Collect all (local_cert_idx, target_idx) pairs for valid certs in this chunk:
            pair_c = []
            pair_t = []
            pair_b = []
            for li, ci in enumerate(sub_c.tolist()):
                if not val_np[li]:
                    continue
                tgts = assigned_targets[ci]
                pair_c.append(np.full(len(tgts), li, dtype=np.int64))
                pair_t.append(tgts)
                pair_b.append(target_branch_ids[tgts])
            if not pair_c:
                continue
            pc_all = np.concatenate(pair_c); pt_all = np.concatenate(pair_t); pb_all = np.concatenate(pair_b)
            # Check each branch in exact FP64 on GPU:
            cert_fail = np.zeros(len(sub_c), dtype=bool)
            cert_fail[~val_np] = True
            for bi, (_, pt_list, sgn_list) in enumerate(branch_specs):
                bm = np.flatnonzero(pb_all == bi)
                if len(bm) == 0:
                    continue
                for p0 in range(0, len(bm), 262144):
                    sl = bm[p0:p0 + 262144]
                    cs_t = torch.tensor(pc_all[sl], device=prover.device, dtype=torch.long)
                    ts_t = torch.tensor(pt_all[sl], device=prover.device, dtype=torch.long)
                    spc = S_t.index_select(0, ts_t)
                    bcc = bcs.index_select(0, cs_t); lvc = lvs.index_select(0, cs_t); qmc = qms.index_select(0, cs_t)
                    b64 = torch.full((len(sl),), 1e9, device=prover.device, dtype=torch.float64)
                    if use_abs_lin:
                        for pt in pt_list:
                            spg = spc.index_select(1, pt)
                            b64 = torch.minimum(b64, bcc + torch.einsum("pi,pij,pj->p", spg, qmc, spg) - (lvc * spg).sum(dim=1).abs())
                    else:
                        for pt, sgn in zip(pt_list, sgn_list):
                            spg = spc.index_select(1, pt)
                            b64 = torch.minimum(b64, bcc + torch.einsum("pi,pij,pj->p", spg, qmc, spg) + float(sgn) * (lvc * spg).sum(dim=1))
                    bad_p = (b64 >= thr_check).cpu().numpy()
                    if np.any(bad_p):
                        cert_fail[pc_all[sl[bad_p]]] = True
            passed_loc = np.flatnonzero(~cert_fail)
            if len(passed_loc) > 0:
                passed_ci = sub_c[passed_loc]
                q_ok[passed_ci] = True
                if dt_bump != 0.0:
                    dt_q_out[passed_ci] = dt_k[passed_ci] + dt_bump

    # Try exact dt_bump=0.0 first, then gentle bumps for certs whose lmin nudged slightly:
    for bump in (0.0, 0.0005, 0.0015):
        rem = np.flatnonzero(~q_ok)
        if len(rem) == 0:
            break
        _verify_deq_subset(rem, bump)

    qi_ids = np.flatnonzero(q_ok)
    fi_ids = np.flatnonzero(~q_ok)
    pool = dict(
        q16=np.ascontiguousarray(F_q16[qi_ids], dtype=np.int16),
        qscale=np.ascontiguousarray(scale_k[qi_ids], dtype=np.float64),
        qdt=np.ascontiguousarray(dt_q_out[qi_ids], dtype=np.float64),
        qp=np.ascontiguousarray(p_k[qi_ids], dtype=np.float64),
        f32=np.ascontiguousarray(F_k[fi_ids], dtype=np.float32),
        dt=np.ascontiguousarray(dt_k[fi_ids], dtype=np.float64),
        p=np.ascontiguousarray(p_k[fi_ids], dtype=np.float64),
    )
    return pool, (orig_n, M_k, len(qi_ids), len(fi_ids))


def save_proof_archive(
    out_path: str,
    prover: GeneralProverGPU,
    n: int,
    target: int,
    H5: tuple[int, ...],
    tiles: tuple[int, ...],
    n_orbits: int,
    kept_h5_z: list | dict,
    kept_s_z: list | dict,
    kept_sd_same_z: list | dict,
    kept_sd_opp_z: list | dict,
    sb_certs: dict[tuple, list | dict],
    sb_splits: dict[tuple, tuple],
    sb_dinic: dict[tuple, np.ndarray],
    prove_sec: float,
    complete: bool = True,
    release_after_pack: bool = False,
    format_version: int = 2,
):
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    tmp_path = out_path + ".tmp.npz"
    comp_mode = zipfile.ZIP_DEFLATED if complete else zipfile.ZIP_STORED
    fmt_ver = int(format_version) if complete else 2
    assert fmt_ver in (2, 3), f"Unsupported format_version={fmt_ver}"

    def _pool_len(pool) -> int:
        if isinstance(pool, dict):
            return int(len(pool["qp"]) + len(pool["p"]))
        return len(pool)

    n_h5 = _pool_len(kept_h5_z)
    n_s = _pool_len(kept_s_z)
    n_sds = _pool_len(kept_sd_same_z)
    n_sdo = _pool_len(kept_sd_opp_z)
    sb_shapes = sorted(sb_certs.keys())

    def _write_arr(zf: zipfile.ZipFile, name: str, arr: np.ndarray):
        with zf.open(name + ".npy", "w", force_zip64=True) as fh:
            np.lib.format.write_array(fh, arr, allow_pickle=False)

    def _pack_and_write(zf: zipfile.ZipFile, prefix: str, pool):
        if fmt_ver == 3:
            if isinstance(pool, dict):
                d = pool
            else:
                f32, dt64, p64 = pack_z_list_f32(pool, prover.var_scale_np, prover.ncell, prover.ndt)
                if release_after_pack:
                    pool.clear(); gc.collect()
                d = empty_v3_pool(prover.ncell, prover.ndt)
                d["f32"] = f32; d["dt"] = dt64; d["p"] = p64
            _write_arr(zf, f"{prefix}_q16", d["q16"])
            _write_arr(zf, f"{prefix}_qscale", d["qscale"])
            _write_arr(zf, f"{prefix}_qdt", d["qdt"])
            _write_arr(zf, f"{prefix}_qp", d["qp"])
            _write_arr(zf, f"{prefix}_f32", d["f32"])
            _write_arr(zf, f"{prefix}_dt", d["dt"])
            _write_arr(zf, f"{prefix}_p", d["p"])
            if release_after_pack and isinstance(pool, dict):
                pool.clear(); gc.collect()
        else:
            f32, dt64, p64 = pack_z_list_f32(pool, prover.var_scale_np, prover.ncell, prover.ndt)
            if release_after_pack:
                pool.clear(); gc.collect()
            _write_arr(zf, f"{prefix}_f32", f32); del f32
            _write_arr(zf, f"{prefix}_dt", dt64); del dt64
            _write_arr(zf, f"{prefix}_p", p64); del p64
            if release_after_pack:
                gc.collect()

    sb_shapes_ser = []
    n_tree_c = 0
    with zipfile.ZipFile(tmp_path, "w", compression=comp_mode, allowZip64=True) as zf:
        _pack_and_write(zf, "h5", kept_h5_z)
        _pack_and_write(zf, "s", kept_s_z)
        _pack_and_write(zf, "sds", kept_sd_same_z)
        _pack_and_write(zf, "sdo", kept_sd_opp_z)

        for si, sh in enumerate(sb_shapes):
            zl = sb_certs[sh]
            m_sh = _pool_len(zl)
            if m_sh == 0:
                continue
            sb_shapes_ser.append([list(sh[0]), list(sh[1]), si])
            n_tree_c += m_sh
            _pack_and_write(zf, f"sb_{si}", zl)

        splits_ser = [
            [list(cn[0]), list(cn[1]), list(cn[2]), list(cn[3]), list(rule)]
            for cn, (rule, _) in sb_splits.items()
        ]
        dinic_nodes_ser = []
        dinic_chunks = []
        dinic_offs = [0]
        for nd, stream in sb_dinic.items():
            dinic_nodes_ser.append([list(nd[0]), list(nd[1]), list(nd[2]), list(nd[3])])
            st32 = np.ascontiguousarray(stream, dtype=np.int32)
            dinic_chunks.append(st32)
            dinic_offs.append(dinic_offs[-1] + len(st32))
        _write_arr(zf, "dinic_offs", np.array(dinic_offs, dtype=np.int64))
        _write_arr(zf, "dinic_streams", np.concatenate(dinic_chunks) if dinic_chunks else np.zeros((0,), dtype=np.int32))

        meta = dict(
            format_version=fmt_ver,
            complete=bool(complete),
            n=int(n), target=int(target), H5=list(H5), tiles=list(tiles),
            n_orbits=int(n_orbits),
            n_h5_certs=int(n_h5),
            n_s_certs=int(n_s),
            n_sd_same_certs=int(n_sds),
            n_sd_opp_certs=int(n_sdo),
            n_tree_certs=int(n_tree_c),
            n_splits=len(splits_ser),
            n_dinic=len(dinic_nodes_ser),
            prove_sec=round(float(prove_sec), 2),
        )
        _write_arr(zf, "meta_json", np.array(json.dumps(meta)))
        _write_arr(zf, "sb_shapes_json", np.array(json.dumps(sb_shapes_ser)))
        _write_arr(zf, "sb_splits_json", np.array(json.dumps(splits_ser)))
        _write_arr(zf, "dinic_nodes_json", np.array(json.dumps(dinic_nodes_ser)))

    os.replace(tmp_path, out_path)
    print(f"  [SAVED {'COMPLETE v' + str(fmt_ver) if complete else 'CKPT'}] {out_path} ({os.path.getsize(out_path)/1e6:.2f} MB)", flush=True)


def prove_board(
    n: int,
    target: int,
    out_npz: str | None = None,
    verify_so: str | None = None,
    dinic_so: str | None = None,
    cpu_threads: int = 8,
    ckpt_path: str | None = None,
    resume_ckpt: str | None = None,
    H_root: tuple[int, ...] | None = None,
    resume_stage: str = "stageB",
    tiles_override: tuple[int, ...] | None = None,
    B_t1_override: int | None = None,
    B_t2_override: int | None = None,
    format_version: int = 3,
    use_cluster: bool = True,
    quantize_i16: bool = True,
):
    t_start = time.perf_counter()
    H5 = tuple(H_root) if H_root is not None else default_h5(n)
    k_root = len(H5); K_root = 2 * k_root; K2_root = K_root * K_root
    G_ALL_R, G_S_R, G_SWAP_R = make_palindromic_d4(k_root)
    tiles = tuple(tiles_override) if tiles_override is not None else default_tiles(n)
    assert sum(tiles) == n and tiles == tiles[::-1], f"Invalid tiles {tiles} for n={n}"
    thr_prover = float(target) - 1e-5
    thr_audit = float(target) - 1e-6

    classes, S5, pops5 = enum_h5_orbits(n, target, H5)
    t_enum = time.perf_counter() - t_start
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    gpu_name = torch.cuda.get_device_name(0)
    is_a100_class = vram_gb >= 60.0 or ("A100" in gpu_name) or ("H100" in gpu_name)
    print(f"=== Generalized Fast Zero-Trust Prover: n={n}, T={target} (a({n}) <= {target-1}) ===", flush=True)
    print(f"  GPU: {gpu_name} ({vram_gb:.1f} GB) | H_root={H5} (K={K_root}) | tiles={tiles}", flush=True)
    print(f"  Enumerated ALL {len(classes)} non-trivial (r,c) classes -> {len(S5):,d} canonical H{k_root} orbits in {t_enum:.2f}s", flush=True)

    prover = GeneralProverGPU(n, tiles, "cuda")
    run_analytic_grad_selftest(prover)
    dinic_lib = load_dinic_lib(dinic_so)
    if dinic_lib is not None:
        print(f"  Dinic exact-flow fallback loaded from {dinic_so}", flush=True)

    # VRAM-lean orbit storage: keep ONLY S5_t (FP64) and S5_32 (FP32) on GPU (<600 MB even at 5M orbits!).
    S5_t = torch.tensor(S5, device="cuda", dtype=torch.float64)
    S5_32 = S5_t.to(torch.float32).contiguous()
    G16_t = [torch.tensor(p, device="cuda", dtype=torch.long) for p in G_ALL_R]
    G16_inv_t = [torch.tensor(inv_perm(p), device="cuda", dtype=torch.long) for p in G_ALL_R]
    GS_t = [torch.tensor(p, device="cuda", dtype=torch.long) for p in G_S_R]
    GS_inv_t = [torch.tensor(inv_perm(p), device="cuda", dtype=torch.long) for p in G_S_R]
    GSWAP_t = [torch.tensor(p, device="cuda", dtype=torch.long) for p in G_SWAP_R]
    GSWAP_inv_t = [torch.tensor(inv_perm(p), device="cuda", dtype=torch.long) for p in G_SWAP_R]

    t_solve0 = time.perf_counter()
    alive = np.ones(len(S5), dtype=bool)
    best_sc = np.full(len(S5), 1e9, dtype=np.float64)
    kept_h5_z: list = []
    kept_s_z: list = []
    kept_sd_same_z: list = []
    kept_sd_opp_z: list = []
    sb_splits: dict[tuple, tuple] = {}
    sb_certs: dict[tuple, list] = defaultdict(list)
    sb_closed_nodes: dict[tuple, list] = defaultdict(list)
    sb_dinic: dict[tuple, np.ndarray] = {}
    h5_closed_orbits: np.ndarray = np.zeros(0, dtype=np.int64)
    s_closed_targets: tuple[np.ndarray, np.ndarray] = (np.zeros((0, K_root), dtype=np.float64), np.zeros((0,), dtype=np.int64))
    sd_same_targets: tuple[np.ndarray, np.ndarray] = (np.zeros((0, K_root), dtype=np.float64), np.zeros((0,), dtype=np.int64))
    sd_opp_targets: tuple[np.ndarray, np.ndarray] = (np.zeros((0, K_root), dtype=np.float64), np.zeros((0,), dtype=np.int64))
    rng = np.random.default_rng(7)
    def _pack1(zv: np.ndarray):
        return pack_one_z_f32(zv, prover.var_scale_np, prover.ncell, prover.ndt)

    # Auto-scale batch sizes to GPU VRAM (A100-80GB runs huge batches + fast FP64!):
    if vram_gb >= 60.0:
        B_t1 = 2048 if n <= 24 else (1024 if n <= 32 else 512)
        B_t2 = 1024 if n <= 28 else (512 if n <= 34 else 256)
        B_64 = 512 if n <= 24 else (256 if n <= 30 else 128)
    else:
        B_t1 = 1024 if n <= 24 else (512 if n <= 32 else 256)
        B_t2 = (1024 if (prover.is_uniform_2x2 or prover.is_analytic_12) else 512) if n <= 22 else (512 if (n <= 28 or prover.is_analytic_12) else 256)
        B_64 = 128 if n <= 24 else 64
    if B_t1_override is not None:
        B_t1 = int(B_t1_override)
    if B_t2_override is not None:
        B_t2 = int(B_t2_override)
    print(f"  Batch sizes: B_t1={B_t1}, B_t2={B_t2}, B_64={B_64}", flush=True)

    # Scale L-BFGS iterations linearly with n so n=20..30 all reach ~98% convergence (n=20 -> 1.00x, n=27 -> 1.525x):
    it_scale = max(1.0, 1.0 + 0.075 * float(n - 20))
    def _sc(k: int) -> int:
        return max(25, int(round(k * it_scale)))

    WIDE_T1 = ((False, 0.02, 0.005, _sc(50)), (False, 0.004, 0.001, _sc(65)), (False, 0.0008, 0.0002, _sc(80)))
    WIDE_T2 = ((False, 0.02, 0.005, _sc(35)), (False, 0.004, 0.001, _sc(35)),
               (True, 0.05, 0.003, _sc(42)), (True, 0.010, 0.0006, _sc(50)), (True, 0.002, 0.00015, _sc(58)))
    CLUSTER_T2_COARSE = ((False, 0.02, 0.005, 3.0, _sc(35)), (False, 0.004, 0.001, 5.0, _sc(35)),
                         (True, 0.05, 0.003, 6.0, _sc(42)), (True, 0.010, 0.0006, 10.0, _sc(50)),
                         (True, 0.0018, 0.00012, 16.0, _sc(55)))
    CLUSTER_T2 = ((False, 0.02, 0.005, 3.0, _sc(40)), (False, 0.004, 0.001, 5.0, _sc(40)),
                  (True, 0.05, 0.003, 6.0, _sc(42)), (True, 0.010, 0.0006, 10.0, _sc(54)),
                  (True, 0.0015, 0.0001, 16.0, _sc(62)), (True, 0.0003, 0.00002, 22.0, _sc(60)))
    CLUSTER_T2_WARM = ((True, 0.03, 0.002, 6.0, _sc(40)), (True, 0.006, 0.0004, 12.0, _sc(50)),
                       (True, 0.001, 0.00006, 18.0, _sc(55)), (True, 0.0002, 0.000015, 24.0, _sc(50)))
    SHARP_T2 = ((False, 0.02, 0.005, _sc(40)), (False, 0.004, 0.001, _sc(42)),
                (True, 0.05, 0.003, _sc(42)), (True, 0.010, 0.0006, _sc(54)), (True, 0.0015, 0.0001, _sc(62)), (True, 0.0003, 0.00002, _sc(60)))
    T2_WARM_CHILD = ((True, 0.03, 0.002, _sc(40)), (True, 0.006, 0.0004, _sc(50)),
                     (True, 0.001, 0.00006, _sc(55)), (True, 0.0002, 0.000015, _sc(50)))
    T2_COLD = SHARP_T2
    FP64_T2 = ((True, 0.0006, 0.00002, _sc(55)), (True, 0.0001, 0.000003, _sc(70)))
    print(f"  Iteration scale: {it_scale:.3f}x (WIDE_T1={sum(x[3] for x in WIDE_T1)}, WIDE_T2={sum(x[3] for x in WIDE_T2)}, SHARP_T2={sum(x[3] for x in SHARP_T2)})", flush=True)

    def _sweep_h5(z_cand: np.ndarray, idx_al: np.ndarray, dt_bump: float = 0.0004, keep_certs: bool = True):
        z_adj, bcs, lvs, qms, val = prover.audit_batch_gpu_fp64(H5, H5, z_cand, dt_bump=dt_bump)
        ok_i = torch.nonzero(val, as_tuple=False).squeeze(1)
        if len(ok_i) == 0:
            return 0, 0
        bcs_o = bcs.index_select(0, ok_i); lvs_o = lvs.index_select(0, ok_i); qms_o = qms.index_select(0, ok_i)
        al_t = torch.tensor(idx_al, device="cuda", dtype=torch.long)
        C = len(ok_i); M = len(idx_al)
        bc32 = bcs_o.to(torch.float32)[:, None]
        lv32_p = [lvs_o.index_select(1, ip).to(torch.float32).contiguous() for ip in G16_inv_t]
        qm32_p = [qms_o.index_select(1, ip).index_select(2, ip).reshape(C, K2_root).to(torch.float32).contiguous() for ip in G16_inv_t]

        # Chunk over M computing outer product ONCE per chunk (8x less memory traffic, <600 MB VRAM!):
        M_CHUNK = 65536
        hits_rows = []
        hits_cols = []
        for m0 in range(0, M, M_CHUNK):
            m1 = min(M, m0 + M_CHUNK)
            al_sub = al_t[m0:m1]
            sp_sub = S5_32.index_select(0, al_sub)
            out_sub = (sp_sub[:, :, None] * sp_sub[:, None, :]).reshape(m1 - m0, K2_root)
            sp_sub_T = sp_sub.T; out_sub_T = out_sub.T
            b32 = torch.full((C, m1 - m0), 1e9, device="cuda", dtype=torch.float32)
            for gi in range(8):
                b32 = torch.minimum(b32, bc32 + torch.matmul(qm32_p[gi], out_sub_T) - torch.matmul(lv32_p[gi], sp_sub_T).abs())
            best_sc[idx_al[m0:m1]] = np.minimum(best_sc[idx_al[m0:m1]], b32.min(dim=0).values.cpu().numpy().astype(np.float64))
            scr_thr = float(thr_prover) + torch.clamp(bc32.abs() * 2e-4, min=0.15)
            cci, cmi = torch.nonzero(b32 < scr_thr, as_tuple=True)
            if len(cci) > 0:
                for p0 in range(0, len(cci), 262144):
                    cs = cci[p0:p0 + 262144]; ms = cmi[p0:p0 + 262144]
                    spc = S5_t.index_select(0, al_sub.index_select(0, ms))
                    bcc = bcs_o.index_select(0, cs); lvc = lvs_o.index_select(0, cs); qmc = qms_o.index_select(0, cs)
                    b64 = torch.full((len(cs),), 1e9, device="cuda", dtype=torch.float64)
                    for pt in G16_t:
                        spg = spc.index_select(1, pt)
                        b64 = torch.minimum(b64, bcc + torch.einsum("pi,pij,pj->p", spg, qmc, spg) - (lvc * spg).sum(dim=1).abs())
                    cf = b64 < thr_prover
                    if bool(cf.any()):
                        hits_rows.append(cs[cf].cpu().numpy())
                        hits_cols.append((ms[cf].cpu().numpy() + m0))
        if not hits_rows:
            return 0, 0
        hr = np.concatenate(hits_rows); hc = np.concatenate(hits_cols)
        uniq_c, inv_c = np.unique(hc, return_inverse=True)
        Mc = len(uniq_c)
        if not keep_certs:
            alive[idx_al[uniq_c]] = False
            return 0, Mc
        order_r = np.argsort(hr, kind="mergesort")
        hr_s = hr[order_r]; hc_s = inv_c[order_r]
        c_ptr = np.searchsorted(hr_s, np.arange(C + 1))
        order_col = np.argsort(inv_c, kind="mergesort")
        col_r = hr[order_col]; col_c = inv_c[order_col]
        col_ptr = np.searchsorted(col_c, np.arange(Mc + 1))

        gains = (c_ptr[1:] - c_ptr[:-1]).astype(np.int64)
        col_alive = np.ones(Mc, dtype=bool)
        ok_np = ok_i.cpu().numpy()
        kept_r = 0; killed_r = 0
        while True:
            bi = int(np.argmax(gains))
            if int(gains[bi]) <= 0:
                break
            cols_hit = hc_s[c_ptr[bi]:c_ptr[bi + 1]]
            new_dead = cols_hit[col_alive[cols_hit]]
            if len(new_dead) == 0:
                gains[bi] = 0; continue
            col_alive[new_dead] = False
            for col_i in new_dead.tolist():
                owners = col_r[col_ptr[col_i]:col_ptr[col_i + 1]]
                gains[owners] -= 1
            kept_h5_z.append(_pack1(z_adj[int(ok_np[bi])]))
            kept_r += 1; killed_r += len(new_dead)
        alive[idx_al[uniq_c[~col_alive]]] = False
        return kept_r, killed_r

    # Optional resume from Stage-A/B0 checkpoint:
    resumed_stage = None
    inv_scale_np = 1.0 / prover.var_scale_np

    def _unpack_chunk_z(F_f32, dt_f64, p_f64, s0: int, s1: int) -> np.ndarray:
        mc = s1 - s0
        nF = F_f32.shape[1] * 10
        ndt = dt_f64.shape[1]
        xv = np.empty((mc, nF + ndt + 1), dtype=np.float64)
        xv[:, :nF] = F_f32[s0:s1].reshape(mc, nF).astype(np.float64)
        xv[:, nF:nF + ndt] = dt_f64[s0:s1]
        xv[:, -1] = p_f64[s0:s1]
        xv *= inv_scale_np[None, :]
        return xv

    if resume_ckpt and os.path.exists(resume_ckpt):
        ck = np.load(resume_ckpt, allow_pickle=False)
        ck_meta = json.loads(str(ck["meta_json"]))
        assert ck_meta["n"] == n and ck_meta["target"] == target and tuple(ck_meta["H5"]) == H5
        if resume_stage == "stageB1":
            # Streaming low-RAM resume: sweep H5 (and S/SD below) in GPU chunks without holding float64 lists in RAM!
            t_rs = time.perf_counter()
            print(f"  [RESUME stageB1] Loading H5 arrays from {resume_ckpt}...", flush=True)
            h5_f = ck["h5_f32"]; h5_dt = ck["h5_dt"]; h5_p = ck["h5_p"]
            n_h5_ck = len(h5_p)
            print(f"  [RESUME stageB1] Loaded {n_h5_ck:,d} H5 certs in {time.perf_counter()-t_rs:.1f}s; sweeping on GPU...", flush=True)
            for s0 in range(0, n_h5_ck, 1024):
                idx_al = np.flatnonzero(alive)
                if len(idx_al) == 0: break
                zc = _unpack_chunk_z(h5_f, h5_dt, h5_p, s0, min(n_h5_ck, s0 + 1024))
                _sweep_h5(zc, idx_al, dt_bump=0.0, keep_certs=False)
                if s0 > 0 and (s0 % 102400) == 0:
                    print(f"    [RESUME H5] {s0:,d}/{n_h5_ck:,d} -> alive={int(alive.sum()):,d} ({time.perf_counter()-t_rs:.1f}s)", flush=True)
            del h5_f, h5_dt, h5_p
            ck.close(); del ck; gc.collect()
            resumed_stage = "stageB1"
            print(f"  [RESUME stageB1] Re-swept {n_h5_ck:,d} H5 certs -> alive={int(alive.sum()):,d}/{len(S5):,d} ({time.perf_counter()-t_rs:.1f}s)", flush=True)
        else:
            kept_h5_z = unpack_z_list_f32(ck["h5_f32"], ck["h5_dt"], ck["h5_p"], prover.var_scale_np)
            kept_s_z = unpack_z_list_f32(ck["s_f32"], ck["s_dt"], ck["s_p"], prover.var_scale_np)
            kept_sd_same_z = unpack_z_list_f32(ck["sds_f32"], ck["sds_dt"], ck["sds_p"], prover.var_scale_np)
            kept_sd_opp_z = unpack_z_list_f32(ck["sdo_f32"], ck["sdo_dt"], ck["sdo_p"], prover.var_scale_np)
            ck.close()
            del ck
            print(f"  [RESUME] Loaded checkpoint {resume_ckpt}: H5={len(kept_h5_z):,d}, S={len(kept_s_z):,d}, SD={len(kept_sd_same_z)+len(kept_sd_opp_z):,d}", flush=True)
            for s0 in range(0, len(kept_h5_z), 1024):
                idx_al = np.flatnonzero(alive)
                if len(idx_al) == 0: break
                _sweep_h5(np.stack(kept_h5_z[s0:s0 + 1024], axis=0), idx_al, dt_bump=0.0, keep_certs=False)
            resumed_stage = resume_stage
            print(f"  [RESUME] Re-swept {len(kept_h5_z):,d} H5 certs -> alive={int(alive.sum()):,d}/{len(S5):,d} (continuing from {resumed_stage})", flush=True)

    z_saved: dict[int, np.ndarray] = {}

    if resumed_stage is None:
        # Stage A1a: Fast T1x1 Wide R_w Bulk Sweep (stop while kpc is still high so Sharp-Wide T2 takes over!):
        R_sched_t1 = ([6.5, 5.0] if use_cluster else ([6.0, 4.5, 3.2, 2.2] if n >= 24 else [6.0, 4.5, 3.2]))
        a1a_min_mult = 15.0 if use_cluster else 3.0
        for R_w in R_sched_t1:
            for rnd in range(1, 60):
                idx_al = np.flatnonzero(alive)
                if len(idx_al) <= B_t1: break
                B = min(B_t1, len(idx_al))
                pick = idx_al[rng.choice(len(idx_al), size=B, replace=False)]
                t_r = time.perf_counter()
                z_out = prover.solve_batch(H5, H5, S5[pick], R_w, WIDE_T1, precision="fp32")
                kept_r, killed_r = _sweep_h5(z_out, idx_al, dt_bump=0.0005)
                dt_r = time.perf_counter() - t_r
                print(f"  [A1a T1-Wide] R_w={R_w:.1f} B={B:4d} kept={kept_r:3d} killed={killed_r:9,d} (kpc={killed_r/max(1,kept_r):6.1f}) "
                      f"-> alive={int(alive.sum()):9,d}/{len(S5):,d} ({dt_r:5.2f}s, {killed_r/dt_r:9.1f} orb/s)", flush=True)
                if killed_r < int(a1a_min_mult * B):
                    break

        # Stage A1b: Sharp Tiled Multi-Orbit Ellipsoidal Sweep (SHARP_T2 tau->0.0003 with wide anisotropic curvature R_w!):
        # Optimizing U(s_0) + R_w^2 Tr(C_reg Q_m) is exact antipodal multi-orbit optimization over 2(K-1)+1 neighborhood points
        # spanning the intra-(r,c) subspace; running down to tau=0.0003 eliminates the +0.35 smoothing floor that strangled WIDE_T2!
        R_sched_t2 = [6.5, 5.2, 4.0, 3.0, 2.0, 1.2] if use_cluster else [6.0, 4.5, 3.2, 2.2, 1.5, 1.0, 0.6]
        t2_plan = SHARP_T2 if use_cluster else WIDE_T2
        t2_bump = 0.00035 if use_cluster else 0.00045
        r_idx = 0
        for rnd in range(1, 2000):
            idx_al = np.flatnonzero(alive)
            if len(idx_al) <= (max(256, B_t2 // 2) if use_cluster else B_t2) or r_idx >= len(R_sched_t2):
                break
            R_w = R_sched_t2[r_idx]
            B = min(B_t2, max(256, len(idx_al) // 4)) if (use_cluster and R_w >= 1.5) else min(B_t2, len(idx_al))
            pick = idx_al[rng.choice(len(idx_al), size=B, replace=False)]
            t_r = time.perf_counter()
            z_out = prover.solve_batch(H5, H5, S5[pick], R_w, t2_plan, precision="fp32")
            kept_r, killed_r = _sweep_h5(z_out, idx_al, dt_bump=t2_bump)
            dt_r = time.perf_counter() - t_r
            kpc = killed_r / max(1, kept_r)
            tag = "A1b T2-SharpWide" if use_cluster else "A1b T2-Wide"
            print(f"  [{tag} Rnd {rnd:3d}] R_w={R_w:.1f} B={B:4d} kept={kept_r:4d} killed={killed_r:9,d} (kpc={kpc:6.1f}) "
                  f"-> alive={int(alive.sum()):9,d}/{len(S5):,d} ({dt_r:5.2f}s, {killed_r/dt_r:9.1f} orb/s)", flush=True)
            if ckpt_path and (rnd % 40 == 0):
                save_proof_archive(ckpt_path, prover, n, target, H5, tiles, len(S5), kept_h5_z, kept_s_z, kept_sd_same_z, kept_sd_opp_z, sb_certs, sb_splits, sb_dinic, time.perf_counter() - t_solve0, complete=False)
            if use_cluster:
                min_kpc = max(1.8, 0.45 * R_w) if R_w >= 4.0 else (1.5 if R_w >= 2.5 else 1.3)
                if kept_r < int(0.55 * B) or kpc < min_kpc or (R_w >= 4.0 and killed_r < int(1.5 * B)):
                    r_idx += 1
            else:
                min_k = 2.5 if R_w >= 4.0 else (1.5 if R_w >= 2.0 else 1.05)
                if killed_r < int(min_k * B):
                    r_idx += 1

    if resumed_stage in (None, "a2"):
        # Stage A2: Sharp Tiled FP32 Sweep on remaining hard tail (with deeper interior margin for neighbor coverage & int16!):
        if int(alive.sum()) > 0:
            t_a2 = time.perf_counter(); n_in = int(alive.sum())
            tried_t2 = np.zeros(len(S5), dtype=bool); rnd = 0
            a2_stop = float(target) - (0.16 if use_cluster else 0.12)
            while True:
                idx_al = np.flatnonzero(alive); elig = np.flatnonzero(alive & (~tried_t2))
                if len(elig) == 0: break
                rnd += 1; B = min(B_t2, len(elig))
                pick = elig[rng.choice(len(elig), size=B, replace=False)] if len(elig) > B else elig
                tried_t2[pick] = True
                t_r = time.perf_counter()
                z_out = prover.solve_batch(
                    H5, H5, S5[pick], 0.0, SHARP_T2,
                    precision="fp32", early_stop_val=a2_stop,
                )
                kept_r, killed_r = _sweep_h5(z_out, idx_al, dt_bump=0.0003)
                for k_i, oi in enumerate(pick):
                    if alive[oi] and best_sc[oi] < float(target) + 0.6:
                        z_saved[int(oi)] = z_out[k_i]
                dt_r = time.perf_counter() - t_r
                print(f"  [A2 T2-Sharp Rnd {rnd:3d}] B={B:4d} kept={kept_r:3d} ({100*kept_r/B:4.1f}%) killed={killed_r:6,d} "
                      f"-> alive={int(alive.sum()):6,d} ({dt_r:5.2f}s, {killed_r/dt_r:7.1f} orb/s)", flush=True)
                if ckpt_path and (rnd % 40 == 0):
                    save_proof_archive(ckpt_path, prover, n, target, H5, tiles, len(S5), kept_h5_z, kept_s_z, kept_sd_same_z, kept_sd_opp_z, sb_certs, sb_splits, sb_dinic, time.perf_counter() - t_solve0, complete=False)
            print(f"  [A2 DONE] {n_in:,d} -> alive={int(alive.sum()):,d} ({time.perf_counter()-t_a2:.1f}s)", flush=True)

        # Stage A4: Selective FP64 polish on borderline H5 survivors (wider threshold on A100-class GPUs!):
        if int(alive.sum()) > 0:
            a4_margin = 0.55 if is_a100_class else 0.35
            bord = np.flatnonzero(alive & (best_sc < float(target) + a4_margin))
            if len(bord) > 0:
                t_a4 = time.perf_counter()
                for s0 in range(0, len(bord), B_64):
                    idx_al = np.flatnonzero(alive)
                    pick = bord[s0:s0 + B_64]; pick = pick[alive[pick]]
                    if len(pick) == 0: continue
                    z_in = np.stack([z_saved[int(oi)] for oi in pick], axis=0) if all(int(oi) in z_saved for oi in pick) else None
                    z_out = prover.solve_batch(H5, H5, S5[pick], 0.0, FP64_T2, precision="fp64", z_init_np=z_in, early_stop_val=float(target) - 0.02)
                    _sweep_h5(z_out, idx_al, dt_bump=0.00008)
                print(f"  [A4 FP64 Polish] tested {len(bord):,d} borderline (<T+{a4_margin:.2f}) -> alive={int(alive.sum()):,d} ({time.perf_counter()-t_a4:.1f}s)", flush=True)

        h5_closed_orbits = np.flatnonzero(~alive)
        print(f"\n[STAGE A DONE] {time.perf_counter()-t_solve0:.2f}s | H5 certs={len(kept_h5_z):,d} | remaining for Stage B={int(alive.sum()):,d}/{len(S5):,d}", flush=True)
        if ckpt_path:
            save_proof_archive(ckpt_path, prover, n, target, H5, tiles, len(S5), kept_h5_z, kept_s_z, kept_sd_same_z, kept_sd_opp_z, sb_certs, sb_splits, sb_dinic, time.perf_counter() - t_solve0, complete=False)

    # =========================================================================
    # Stage B0: Symmetry-Swept Central Diagonal Splits S_{n-1}/D_{n-1} and (S_{n-1}, D_{n-1})!
    # =========================================================================
    def _sweep_pinned_pool(z_cand: np.ndarray, rem_idx: np.ndarray, open_local: np.ndarray,
                           pin_s: int, pin_d: int, dt_bump: float, branch_specs: list[tuple]):
        """Audit pin=(pin_s, pin_d) certs and sweep signed symmetry branches across open_local orbits.
        branch_specs: list of (perm_list_inv_t, perm_list_t, sign_float) where sign_float is +1.0 or -1.0.
        Returns (z_adj_ok_np, list of (hit_c_np, hit_loc_np) per branch).
        """
        z_adj, bcs, lvs, qms, val = prover.audit_batch_gpu_fp64(H5, H5, z_cand, dt_bump=dt_bump, pin_s=pin_s, pin_d=pin_d)
        ok_i = torch.nonzero(val, as_tuple=False).squeeze(1)
        if len(ok_i) == 0 or len(open_local) == 0:
            return np.zeros((0, z_cand.shape[1]), dtype=np.float64), [(np.zeros(0, np.int64), np.zeros(0, np.int64)) for _ in branch_specs]
        bcs_o = bcs.index_select(0, ok_i); lvs_o = lvs.index_select(0, ok_i); qms_o = qms.index_select(0, ok_i)
        ok_np = ok_i.cpu().numpy()
        z_ok = z_adj[ok_np]
        C = len(ok_i)
        bc32 = bcs_o.to(torch.float32)[:, None]
        al_global = torch.tensor(rem_idx[open_local], device="cuda", dtype=torch.long)
        M = len(open_local)
        M_CHUNK = 65536
        # Pre-permute lv32 and qm32 for each unique perm list:
        out_hits = [([], []) for _ in branch_specs]
        br_pre = []
        for pinv_list, pt_list, sgn_list in branch_specs:
            # Each entry is a list of (inv_p_t, p_t, sgn) pairs belonging to this branch!
            lv_p = [lvs_o.index_select(1, ip).to(torch.float32).contiguous() for ip in pinv_list]
            qm_p = [qms_o.index_select(1, ip).index_select(2, ip).reshape(C, K2_root).to(torch.float32).contiguous() for ip in pinv_list]
            br_pre.append((lv_p, qm_p, pt_list, sgn_list))

        max_s_p = float(torch.max(S5_32.abs()).item()) if len(S5_32) > 0 else 1.0
        lv_l1_p = lvs_o.abs().sum(dim=1, keepdim=True).to(torch.float32)
        qm_l1_p = qms_o.abs().sum(dim=(1, 2)).unsqueeze(1).to(torch.float32)
        scr_thr_p = float(thr_prover) + 2e-4 * (bc32.abs() + lv_l1_p * max_s_p + qm_l1_p * (max_s_p * max_s_p)) + 1.5

        for m0 in range(0, M, M_CHUNK):
            m1 = min(M, m0 + M_CHUNK)
            al_sub = al_global[m0:m1]
            sp_sub = S5_32.index_select(0, al_sub)
            out_sub = (sp_sub[:, :, None] * sp_sub[:, None, :]).reshape(m1 - m0, K2_root)
            sp_sub_T = sp_sub.T; out_sub_T = out_sub.T
            for bi, (lv_p, qm_p, pt_list, sgn_list) in enumerate(br_pre):
                b32 = torch.full((C, m1 - m0), 1e9, device="cuda", dtype=torch.float32)
                for gi in range(len(pt_list)):
                    b32 = torch.minimum(b32, bc32 + torch.matmul(qm_p[gi], out_sub_T) + float(sgn_list[gi]) * torch.matmul(lv_p[gi], sp_sub_T))
                cci, cmi = torch.nonzero(b32 < scr_thr_p, as_tuple=True)
                if len(cci) > 0:
                    for p0 in range(0, len(cci), 262144):
                        cs = cci[p0:p0 + 262144]; ms = cmi[p0:p0 + 262144]
                        spc = S5_t.index_select(0, al_sub.index_select(0, ms))
                        bcc = bcs_o.index_select(0, cs); lvc = lvs_o.index_select(0, cs); qmc = qms_o.index_select(0, cs)
                        b64 = torch.full((len(cs),), 1e9, device="cuda", dtype=torch.float64)
                        for pt, sgn in zip(pt_list, sgn_list):
                            spg = spc.index_select(1, pt)
                            b64 = torch.minimum(b64, bcc + torch.einsum("pi,pij,pj->p", spg, qmc, spg) + float(sgn) * (lvc * spg).sum(dim=1))
                        cf = b64 < thr_prover
                        if bool(cf.any()):
                            out_hits[bi][0].append(cs[cf].cpu().numpy())
                            out_hits[bi][1].append(open_local[ms[cf].cpu().numpy() + m0])
        res = []
        for rs, cs in out_hits:
            if rs:
                res.append((np.concatenate(rs), np.concatenate(cs)))
            else:
                res.append((np.zeros(0, np.int64), np.zeros(0, np.int64)))
        return z_ok, res

    if int(alive.sum()) > 0 and resumed_stage == "stageB1":
        # Streaming low-RAM re-sweep of S and SD pinned certs from resume_ckpt, then jump straight into Stage B1!
        ck = np.load(resume_ckpt, allow_pickle=False)
        rem_b0 = np.flatnonzero(alive); M0 = len(rem_b0)
        s_specs = [
            (GS_inv_t, GS_t, [+1.0] * 4),
            (GS_inv_t, GS_t, [-1.0] * 4),
            (GSWAP_inv_t, GSWAP_t, [+1.0] * 4),
            (GSWAP_inv_t, GSWAP_t, [-1.0] * 4),
        ]
        s_f = ck["s_f32"]; s_dt = ck["s_dt"]; s_p = ck["s_p"]; n_s_ck = len(s_p)
        ok_4 = [np.zeros(M0, dtype=bool) for _ in range(4)]
        for s0 in range(0, n_s_ck, 1024):
            open_loc = np.flatnonzero(~((ok_4[0] & ok_4[1]) | (ok_4[2] & ok_4[3])))
            if len(open_loc) == 0: break
            zc = _unpack_chunk_z(s_f, s_dt, s_p, s0, min(n_s_ck, s0 + 1024))
            _, hits_4 = _sweep_pinned_pool(zc, rem_b0, open_loc, +1, 0, 0.0, s_specs)
            for bi in range(4):
                if len(hits_4[bi][1]) > 0: ok_4[bi][hits_4[bi][1]] = True
        alive[rem_b0[(ok_4[0] & ok_4[1]) | (ok_4[2] & ok_4[3])]] = False
        del s_f, s_dt, s_p; gc.collect()
        print(f"  [RESUME stageB1] Re-swept {n_s_ck:,d} S certs -> alive={int(alive.sum()):,d}", flush=True)

        rem_b0b = np.flatnonzero(alive); M0b = len(rem_b0b)
        if M0b > 0:
            same_specs = [(G16_inv_t, G16_t, [+1.0] * 8), (G16_inv_t, G16_t, [-1.0] * 8)]
            opp_specs = [
                (GS_inv_t + GSWAP_inv_t, GS_t + GSWAP_t, [+1.0] * 4 + [-1.0] * 4),
                (GS_inv_t + GSWAP_inv_t, GS_t + GSWAP_t, [-1.0] * 4 + [+1.0] * 4),
            ]
            ok_pp = np.zeros(M0b, dtype=bool); ok_mm = np.zeros(M0b, dtype=bool)
            ok_pm = np.zeros(M0b, dtype=bool); ok_mp = np.zeros(M0b, dtype=bool)
            sds_f = ck["sds_f32"]; sds_dt = ck["sds_dt"]; sds_p = ck["sds_p"]; n_sds_ck = len(sds_p)
            for s0 in range(0, n_sds_ck, 1024):
                open_loc = np.flatnonzero((~ok_pp) | (~ok_mm))
                if len(open_loc) == 0: break
                zc = _unpack_chunk_z(sds_f, sds_dt, sds_p, s0, min(n_sds_ck, s0 + 1024))
                _, h2 = _sweep_pinned_pool(zc, rem_b0b, open_loc, +1, +1, 0.0, same_specs)
                if len(h2[0][1]) > 0: ok_pp[h2[0][1]] = True
                if len(h2[1][1]) > 0: ok_mm[h2[1][1]] = True
            del sds_f, sds_dt, sds_p
            sdo_f = ck["sdo_f32"]; sdo_dt = ck["sdo_dt"]; sdo_p = ck["sdo_p"]; n_sdo_ck = len(sdo_p)
            for s0 in range(0, n_sdo_ck, 1024):
                open_loc = np.flatnonzero(ok_pp & ok_mm & ((~ok_pm) | (~ok_mp)))
                if len(open_loc) == 0: break
                zc = _unpack_chunk_z(sdo_f, sdo_dt, sdo_p, s0, min(n_sdo_ck, s0 + 1024))
                _, h2 = _sweep_pinned_pool(zc, rem_b0b, open_loc, +1, -1, 0.0, opp_specs)
                if len(h2[0][1]) > 0: ok_pm[h2[0][1]] = True
                if len(h2[1][1]) > 0: ok_mp[h2[1][1]] = True
            del sdo_f, sdo_dt, sdo_p
            alive[rem_b0b[ok_pp & ok_mm & ok_pm & ok_mp]] = False
            print(f"  [RESUME stageB1] Re-swept {n_sds_ck+n_sdo_ck:,d} SD certs -> alive={int(alive.sum()):,d} (entering Stage B1 directly!)", flush=True)
        ck.close(); del ck; gc.collect()

    elif int(alive.sum()) > 0:
        t_b0 = time.perf_counter()
        rem_b0 = np.flatnonzero(alive); M0 = len(rem_b0)
        own_sp = np.full(M0, -1, dtype=np.int32); own_sm = np.full(M0, -1, dtype=np.int32)
        own_dp = np.full(M0, -1, dtype=np.int32); own_dm = np.full(M0, -1, dtype=np.int32)
        cand_s_z: list[np.ndarray] = []
        s_specs = [
            (GS_inv_t, GS_t, [+1.0] * 4),       # S_{n-1} = +1
            (GS_inv_t, GS_t, [-1.0] * 4),       # S_{n-1} = -1
            (GSWAP_inv_t, GSWAP_t, [+1.0] * 4), # D_{n-1} = +1
            (GSWAP_inv_t, GSWAP_t, [-1.0] * 4), # D_{n-1} = -1
        ]
        owners_4 = [own_sp, own_sm, own_dp, own_dm]

        def _ingest_b0_s(z_cand, dt_b: float = 0.0003):
            open_loc = np.flatnonzero(~(((own_sp >= 0) & (own_sm >= 0)) | ((own_dp >= 0) & (own_dm >= 0))))
            if len(open_loc) == 0: return 0, 0
            z_ok, hits_4 = _sweep_pinned_pool(z_cand, rem_b0, open_loc, +1, 0, dt_b, s_specs)
            if len(z_ok) == 0: return 0, 0
            # Batch-greedy cert selection over uncovered (branch, orbit) pairs:
            c_rows = []; b_cols = []
            for bi in range(4):
                hc, hl = hits_4[bi]; ow = owners_4[bi]
                if len(hc) == 0: continue
                m_unc = ow[hl] < 0
                if np.any(m_unc):
                    c_rows.append(hc[m_unc])
                    b_cols.append(bi * M0 + hl[m_unc])
            if not c_rows: return 0, 0
            hr = np.concatenate(c_rows); hcol = np.concatenate(b_cols)
            uniq_c, inv_c = np.unique(hcol, return_inverse=True)
            C = len(z_ok); Mc = len(uniq_c)
            ord_r = np.argsort(hr, kind="mergesort"); hr_s = hr[ord_r]; hc_s = inv_c[ord_r]
            c_ptr = np.searchsorted(hr_s, np.arange(C + 1))
            ord_c = np.argsort(inv_c, kind="mergesort"); col_r = hr[ord_c]; col_c = inv_c[ord_c]
            col_ptr = np.searchsorted(col_c, np.arange(Mc + 1))
            gains = (c_ptr[1:] - c_ptr[:-1]).astype(np.int64)
            col_alive = np.ones(Mc, dtype=bool); kept_r = 0; hits_r = 0
            while True:
                bi_c = int(np.argmax(gains))
                if int(gains[bi_c]) <= 0: break
                cols_hit = hc_s[c_ptr[bi_c]:c_ptr[bi_c + 1]]
                new_dead = cols_hit[col_alive[cols_hit]]
                if len(new_dead) == 0: gains[bi_c] = 0; continue
                col_alive[new_dead] = False
                for col_i in new_dead.tolist():
                    gains[col_r[col_ptr[col_i]:col_ptr[col_i + 1]]] -= 1
                cid = len(cand_s_z); cand_s_z.append(_pack1(z_ok[bi_c]))
                for enc in uniq_c[new_dead].tolist():
                    owners_4[enc // M0][enc % M0] = cid
                kept_r += 1; hits_r += len(new_dead)
            return kept_r, hits_r

        # If resuming with existing kept_s_z, sweep them first:
        if kept_s_z:
            for s0 in range(0, len(kept_s_z), 512):
                _ingest_b0_s(np.stack(kept_s_z[s0:s0 + 512], axis=0), dt_b=0.0)
            kept_s_z = []

        # Pass 0: Wide-curvature SHARP_T2 ellipsoidal sweep on large open pinned S pools before single-orbit cleanup:
        if use_cluster and M0 >= 128:
            for sign_s, cond_fn in [(+1.0, lambda: own_sp < 0), (-1.0, lambda: (own_sp >= 0) & (own_sm < 0))]:
                for R_w in (2.8, 1.4):
                    for _ in range(20):
                        open_m = ~(((own_sp >= 0) & (own_sm >= 0)) | ((own_dp >= 0) & (own_dm >= 0)))
                        elig = np.flatnonzero(open_m & cond_fn())
                        if len(elig) < 128: break
                        B = min(B_t2, max(128, len(elig) // 4))
                        pick_loc = elig[rng.choice(len(elig), size=B, replace=False)] if len(elig) > B else elig
                        sub_i = rem_b0[pick_loc]
                        z_c = prover.solve_batch(H5, H5, float(sign_s) * S5[sub_i], R_w, SHARP_T2, precision="fp32", pin_s=+1)
                        kr, hr_n = _ingest_b0_s(z_c)
                        if kr < int(0.45 * B) or hr_n < int(2.2 * max(1, kr)):
                            break

        # Pass 1: solve pin_s=+1 on +S5 for orbits still needing S=+1 (NO premature high-tau early-abandon!):
        b0_stop = float(target) - (0.16 if use_cluster else 0.14)
        tried_p = np.zeros(M0, dtype=bool)
        while True:
            open_m = ~(((own_sp >= 0) & (own_sm >= 0)) | ((own_dp >= 0) & (own_dm >= 0)))
            elig = np.flatnonzero(open_m & (own_sp < 0) & (~tried_p))
            if len(elig) == 0: break
            B = min(B_t2, len(elig))
            pick_loc = elig[rng.choice(len(elig), size=B, replace=False)] if len(elig) > B else elig
            tried_p[pick_loc] = True
            sub_i = rem_b0[pick_loc]
            z_in = np.stack([z_saved[int(oi)] for oi in sub_i], axis=0) if all(int(oi) in z_saved for oi in sub_i) else None
            z_c = prover.solve_batch(H5, H5, S5[sub_i], 0.0, T2_WARM_CHILD if z_in is not None else T2_COLD,
                                     precision="fp32", z_init_np=z_in, pin_s=+1,
                                     early_stop_val=b0_stop)
            _ingest_b0_s(z_c)

        # Pass 2: solve pin_s=+1 on -S5 ONLY for orbits that already closed S=+1 and still need S=-1!
        tried_m = np.zeros(M0, dtype=bool)
        while True:
            open_m = ~(((own_sp >= 0) & (own_sm >= 0)) | ((own_dp >= 0) & (own_dm >= 0)))
            elig = np.flatnonzero(open_m & (own_sp >= 0) & (own_sm < 0) & (~tried_m))
            if len(elig) == 0: break
            B = min(B_t2, len(elig))
            pick_loc = elig[rng.choice(len(elig), size=B, replace=False)] if len(elig) > B else elig
            tried_m[pick_loc] = True
            sub_i = rem_b0[pick_loc]
            z_in = flip_color_z(np.stack([z_saved[int(oi)] for oi in sub_i], axis=0), prover.ncell) if all(int(oi) in z_saved for oi in sub_i) else None
            z_c = prover.solve_batch(H5, H5, -S5[sub_i], 0.0, T2_WARM_CHILD if z_in is not None else T2_COLD,
                                     precision="fp32", z_init_np=z_in, pin_s=+1,
                                     early_stop_val=b0_stop)
            _ingest_b0_s(z_c)

        closed_s_loc = np.flatnonzero(((own_sp >= 0) & (own_sm >= 0)) | ((own_dp >= 0) & (own_dm >= 0)))
        used_s_ids = set()
        s_tgt_rows = []
        s_tgt_br = []
        for li in closed_s_loc.tolist():
            oi = int(rem_b0[li])
            if own_sp[li] >= 0 and own_sm[li] >= 0:
                used_s_ids.add(int(own_sp[li])); used_s_ids.add(int(own_sm[li]))
                s_tgt_rows.append(S5[oi]); s_tgt_br.append(0)
                s_tgt_rows.append(S5[oi]); s_tgt_br.append(1)
            else:
                used_s_ids.add(int(own_dp[li])); used_s_ids.add(int(own_dm[li]))
                s_tgt_rows.append(S5[oi]); s_tgt_br.append(2)
                s_tgt_rows.append(S5[oi]); s_tgt_br.append(3)
        if s_tgt_rows:
            s_closed_targets = (np.stack(s_tgt_rows, axis=0), np.array(s_tgt_br, dtype=np.int64))
        kept_s_z = [cand_s_z[ci] for ci in sorted(used_s_ids)]
        del cand_s_z; gc.collect()
        alive[rem_b0[closed_s_loc]] = False
        print(f"  [Stage B0a: S_{n-1}/D_{n-1} split] closed {len(closed_s_loc):,d}/{M0:,d} ({100*len(closed_s_loc)/max(1,M0):.1f}%) "
              f"using {len(kept_s_z):,d} certs -> alive={int(alive.sum()):,d} ({time.perf_counter()-t_b0:.1f}s)", flush=True)

        # Stage B0b: (S_{n-1}, D_{n-1}) 4-branch split using symmetry pools (+1,+1) and (+1,-1):
        rem_b0b = np.flatnonzero(alive); M0b = len(rem_b0b)
        if M0b > 0:
            t_b0b = time.perf_counter()
            own_pp = np.full(M0b, -1, dtype=np.int32); own_mm = np.full(M0b, -1, dtype=np.int32)
            own_pm = np.full(M0b, -1, dtype=np.int32); own_mp = np.full(M0b, -1, dtype=np.int32)
            cand_same_z: list[np.ndarray] = []
            cand_opp_z: list[np.ndarray] = []
            same_specs = [
                (G16_inv_t, G16_t, [+1.0] * 8),  # (+1, +1)
                (G16_inv_t, G16_t, [-1.0] * 8),  # (-1, -1)
            ]
            opp_specs = [
                (GS_inv_t + GSWAP_inv_t, GS_t + GSWAP_t, [+1.0] * 4 + [-1.0] * 4),  # (+1, -1)
                (GS_inv_t + GSWAP_inv_t, GS_t + GSWAP_t, [-1.0] * 4 + [+1.0] * 4),  # (-1, +1)
            ]

            def _ingest_sd(z_cand, is_same: bool, dt_b: float = 0.0003):
                if is_same:
                    open_loc = np.flatnonzero((own_pp < 0) | (own_mm < 0))
                    z_ok, hits_2 = _sweep_pinned_pool(z_cand, rem_b0b, open_loc, +1, +1, dt_b, same_specs)
                    owners_2 = [own_pp, own_mm]; pool = cand_same_z
                else:
                    open_loc = np.flatnonzero((own_pp >= 0) & (own_mm >= 0) & ((own_pm < 0) | (own_mp < 0)))
                    z_ok, hits_2 = _sweep_pinned_pool(z_cand, rem_b0b, open_loc, +1, -1, dt_b, opp_specs)
                    owners_2 = [own_pm, own_mp]; pool = cand_opp_z
                if len(z_ok) == 0: return 0, 0
                c_rows = []; b_cols = []
                for bi in range(2):
                    hc, hl = hits_2[bi]; ow = owners_2[bi]
                    if len(hc) == 0: continue
                    m_unc = ow[hl] < 0
                    if np.any(m_unc):
                        c_rows.append(hc[m_unc])
                        b_cols.append(bi * M0b + hl[m_unc])
                if not c_rows: return 0, 0
                hr = np.concatenate(c_rows); hcol = np.concatenate(b_cols)
                uniq_c, inv_c = np.unique(hcol, return_inverse=True)
                C = len(z_ok); Mc = len(uniq_c)
                ord_r = np.argsort(hr, kind="mergesort"); hr_s = hr[ord_r]; hc_s = inv_c[ord_r]
                c_ptr = np.searchsorted(hr_s, np.arange(C + 1))
                ord_c = np.argsort(inv_c, kind="mergesort"); col_r = hr[ord_c]; col_c = inv_c[ord_c]
                col_ptr = np.searchsorted(col_c, np.arange(Mc + 1))
                gains = (c_ptr[1:] - c_ptr[:-1]).astype(np.int64)
                col_alive = np.ones(Mc, dtype=bool); kept_r = 0; hits_r = 0
                while True:
                    bi_c = int(np.argmax(gains))
                    if int(gains[bi_c]) <= 0: break
                    cols_hit = hc_s[c_ptr[bi_c]:c_ptr[bi_c + 1]]
                    new_dead = cols_hit[col_alive[cols_hit]]
                    if len(new_dead) == 0: gains[bi_c] = 0; continue
                    col_alive[new_dead] = False
                    for col_i in new_dead.tolist():
                        gains[col_r[col_ptr[col_i]:col_ptr[col_i + 1]]] -= 1
                    cid = len(pool); pool.append(_pack1(z_ok[bi_c]))
                    for enc in uniq_c[new_dead].tolist():
                        owners_2[enc // M0b][enc % M0b] = cid
                    kept_r += 1; hits_r += len(new_dead)
                return kept_r, hits_r

            if kept_sd_same_z:
                for s0 in range(0, len(kept_sd_same_z), 512): _ingest_sd(np.stack(kept_sd_same_z[s0:s0 + 512], axis=0), True, dt_b=0.0)
                kept_sd_same_z = []
            if kept_sd_opp_z:
                for s0 in range(0, len(kept_sd_opp_z), 512): _ingest_sd(np.stack(kept_sd_opp_z[s0:s0 + 512], axis=0), False, dt_b=0.0)
                kept_sd_opp_z = []

            # Solve (+1,+1) on +S5, then on -S5 for those needing (-1,-1):
            for sign_s, req_fn in [(+1, lambda: own_pp < 0), (-1, lambda: (own_pp >= 0) & (own_mm < 0))]:
                if use_cluster and M0b >= 128:
                    for R_w in (2.8, 1.4):
                        for _ in range(20):
                            elig = np.flatnonzero(req_fn())
                            if len(elig) < 128: break
                            B = min(B_t2, max(128, len(elig) // 4))
                            pick_loc = elig[rng.choice(len(elig), size=B, replace=False)] if len(elig) > B else elig
                            sub_i = rem_b0b[pick_loc]
                            z_c = prover.solve_batch(H5, H5, float(sign_s) * S5[sub_i], R_w, SHARP_T2, precision="fp32", pin_s=+1, pin_d=+1)
                            kr, hr_n = _ingest_sd(z_c, True)
                            if kr < int(0.45 * B) or hr_n < int(2.2 * max(1, kr)):
                                break
                tr_m = np.zeros(M0b, dtype=bool)
                while True:
                    elig = np.flatnonzero(req_fn() & (~tr_m))
                    if len(elig) == 0: break
                    B = min(B_t2, len(elig))
                    pick_loc = elig[rng.choice(len(elig), size=B, replace=False)] if len(elig) > B else elig
                    tr_m[pick_loc] = True; sub_i = rem_b0b[pick_loc]
                    z_in = None
                    if all(int(oi) in z_saved for oi in sub_i):
                        z_raw = np.stack([z_saved[int(oi)] for oi in sub_i], axis=0)
                        z_in = z_raw if sign_s > 0 else flip_color_z(z_raw, prover.ncell)
                    z_c = prover.solve_batch(H5, H5, float(sign_s) * S5[sub_i], 0.0, T2_WARM_CHILD if z_in is not None else T2_COLD,
                                             precision="fp32", z_init_np=z_in, pin_s=+1, pin_d=+1,
                                             early_stop_val=b0_stop)
                    _ingest_sd(z_c, True)

            # Solve (+1,-1) ONLY on orbits where both (+1,+1) and (-1,-1) closed:
            for sign_s, req_fn in [(+1, lambda: (own_pp >= 0) & (own_mm >= 0) & (own_pm < 0)),
                                   (-1, lambda: (own_pp >= 0) & (own_mm >= 0) & (own_pm >= 0) & (own_mp < 0))]:
                if use_cluster and M0b >= 128:
                    for R_w in (2.8, 1.4):
                        for _ in range(20):
                            elig = np.flatnonzero(req_fn())
                            if len(elig) < 128: break
                            B = min(B_t2, max(128, len(elig) // 4))
                            pick_loc = elig[rng.choice(len(elig), size=B, replace=False)] if len(elig) > B else elig
                            sub_i = rem_b0b[pick_loc]
                            z_c = prover.solve_batch(H5, H5, float(sign_s) * S5[sub_i], R_w, SHARP_T2, precision="fp32", pin_s=+1, pin_d=-1)
                            kr, hr_n = _ingest_sd(z_c, False)
                            if kr < int(0.45 * B) or hr_n < int(2.2 * max(1, kr)):
                                break
                tr_m = np.zeros(M0b, dtype=bool)
                while True:
                    elig = np.flatnonzero(req_fn() & (~tr_m))
                    if len(elig) == 0: break
                    B = min(B_t2, len(elig))
                    pick_loc = elig[rng.choice(len(elig), size=B, replace=False)] if len(elig) > B else elig
                    tr_m[pick_loc] = True; sub_i = rem_b0b[pick_loc]
                    z_in = None
                    if all(int(oi) in z_saved for oi in sub_i):
                        z_raw = np.stack([z_saved[int(oi)] for oi in sub_i], axis=0)
                        z_in = z_raw if sign_s > 0 else flip_color_z(z_raw, prover.ncell)
                    z_c = prover.solve_batch(H5, H5, float(sign_s) * S5[sub_i], 0.0, T2_WARM_CHILD if z_in is not None else T2_COLD,
                                             precision="fp32", z_init_np=z_in, pin_s=+1, pin_d=-1,
                                             early_stop_val=b0_stop)
                    _ingest_sd(z_c, False)

            closed_sd_loc = np.flatnonzero((own_pp >= 0) & (own_mm >= 0) & (own_pm >= 0) & (own_mp >= 0))
            if len(closed_sd_loc) > 0:
                S_cl_sd = S5[rem_b0b[closed_sd_loc]]
                sd_t_rows = np.concatenate([S_cl_sd, S_cl_sd], axis=0)
                sd_t_br = np.concatenate([np.zeros(len(closed_sd_loc), dtype=np.int64), np.ones(len(closed_sd_loc), dtype=np.int64)])
                sd_same_targets = (sd_t_rows, sd_t_br)
                sd_opp_targets = (sd_t_rows.copy(), sd_t_br.copy())
            u_same = sorted({int(own_pp[li]) for li in closed_sd_loc.tolist()} | {int(own_mm[li]) for li in closed_sd_loc.tolist()})
            u_opp = sorted({int(own_pm[li]) for li in closed_sd_loc.tolist()} | {int(own_mp[li]) for li in closed_sd_loc.tolist()})
            kept_sd_same_z = [cand_same_z[ci] for ci in u_same]
            kept_sd_opp_z = [cand_opp_z[ci] for ci in u_opp]
            del cand_same_z, cand_opp_z; gc.collect()
            alive[rem_b0b[closed_sd_loc]] = False
            print(f"  [Stage B0b: (S_{n-1},D_{n-1}) split] closed {len(closed_sd_loc):,d}/{M0b:,d} ({100*len(closed_sd_loc)/max(1,M0b):.1f}%) "
                  f"using {len(kept_sd_same_z)+len(kept_sd_opp_z):,d} certs -> alive={int(alive.sum()):,d} ({time.perf_counter()-t_b0b:.1f}s)", flush=True)

        if ckpt_path:
            save_proof_archive(ckpt_path, prover, n, target, H5, tiles, len(S5), kept_h5_z, kept_s_z, kept_sd_same_z, kept_sd_opp_z, sb_certs, sb_splits, sb_dinic, time.perf_counter() - t_solve0, complete=False)

    # =========================================================================
    # Stage B1: Parent-Warm-Started, Early-Abandoned, Sibling-Swept Block-Split Tree + Dinic Fallback!
    # =========================================================================
    if int(alive.sum()) > 0:
        t_sb = time.perf_counter()
        rem_idx = np.flatnonzero(alive)
        print(f"\n  [Stage B1: Warm-Start Tree + Dinic Fallback] {len(rem_idx):,d} remaining H5 orbits...", flush=True)
        node_z_parent: dict[tuple, np.ndarray] = {}
        frontier = []
        for oi in rem_idx:
            pop_k = tuple(int(x) for x in pops5[oi])
            cn = canon_node(H5, H5, pop_k[:k_root], pop_k[k_root:])
            frontier.append(cn)
            if int(oi) in z_saved:
                node_z_parent[cn] = z_saved[int(oi)]
        z_saved.clear(); gc.collect()
        sb_proved: set[tuple] = set()

        for depth in range(1, 45):
            if not frontier: break
            t_d = time.perf_counter()
            next_by_sh = defaultdict(list)
            seen_ch = set()
            child_init_z: dict[tuple, np.ndarray] = {}
            mono_dinic = []

            for nd in frontier:
                cn = canon_node(*nd)
                if cn in sb_proved or cn in sb_splits: continue
                Hr, Hc, pr, pc = cn
                best_k = None; best_c = None
                for axis, H, pop in ((0, Hr, pr), (1, Hc, pc)):
                    for i, (w, u) in enumerate(zip(H, pop)):
                        if w <= 1 or u == 0 or u == w: continue
                        w1 = w // 2; w2 = w - w1
                        k = (w, u * (w - u), -axis, -abs(2 * i - (len(H) - 1)))
                        if best_k is None or k > best_k:
                            best_k = k; best_c = (axis, i, w1, w2)
                if best_c is None:
                    mono_dinic.append(cn)
                    continue
                axis, idx, w1, w2 = best_c
                children = []
                if axis == 0:
                    u = pr[idx]; Hr_n = Hr[:idx] + (w1, w2) + Hr[idx + 1:]
                    for u1 in range(max(0, u - w2), min(w1, u) + 1):
                        children.append((Hr_n, Hc, pr[:idx] + (u1, u - u1) + pr[idx + 1:], pc))
                else:
                    u = pc[idx]; Hc_n = Hc[:idx] + (w1, w2) + Hc[idx + 1:]
                    for u1 in range(max(0, u - w2), min(w1, u) + 1):
                        children.append((Hr, Hc_n, pr, pc[:idx] + (u1, u - u1) + pc[idx + 1:]))
                sb_splits[cn] = (best_c, children)
                pz = node_z_parent.get(cn)
                for ch in children:
                    cch = canon_node(*ch)
                    if cch not in sb_proved and cch not in seen_ch:
                        seen_ch.add(cch); next_by_sh[(cch[0], cch[1])].append(cch)
                        if pz is not None and ch == cch:
                            child_init_z[cch] = pz

            # Tier 1: Try accelerated C++ exact-flow FIRST on monochromatic nodes and low-uncertainty Stage-B1 nodes!
            dinic_closed = 0
            if dinic_lib is not None and mono_dinic:
                d_mono = solve_dinic_batch(dinic_lib, n, target, mono_dinic, max_nodes=50000, n_threads=cpu_threads)
                for nd, stream in d_mono.items():
                    sb_dinic[nd] = stream; sb_proved.add(nd); dinic_closed += 1
                mono_left = [nd for nd in mono_dinic if nd not in sb_proved]
                assert not mono_left, f"Monochromatic node(s) NOT excluded by exact flow (possible witness!): {mono_left[:3]}"
            if dinic_lib is not None and depth >= 2:
                dinic_cands = []
                for grp in next_by_sh.values():
                    for nd in grp:
                        q_ws = [w for w, u in zip(nd[0] + nd[1], nd[2] + nd[3]) if 0 < u < w]
                        n_q = sum(q_ws)
                        if (n_q <= 12) or (depth >= 3 and n_q <= 16) or (depth >= 4 and n_q <= 20) or (depth >= 5 and len(grp) <= 64):
                            dinic_cands.append(nd)
                if dinic_cands:
                    mn = 300 if depth <= 2 else (800 if depth == 3 else (2000 if depth <= 5 else (8000 if depth <= 8 else 30000)))
                    d_res = solve_dinic_batch(dinic_lib, n, target, dinic_cands, max_nodes=mn, n_threads=cpu_threads)
                    for nd, stream in d_res.items():
                        sb_dinic[nd] = stream; sb_proved.add(nd); dinic_closed += 1
                    if dinic_closed > 0:
                        for sh in list(next_by_sh.keys()):
                            next_by_sh[sh] = [nd for nd in next_by_sh[sh] if nd not in sb_proved]
                            if not next_by_sh[sh]: del next_by_sh[sh]

            next_frontier = []
            next_node_z_parent: dict[tuple, np.ndarray] = {}
            tot_ch = sum(len(v) for v in next_by_sh.values()) + dinic_closed
            cl_d = dinic_closed; c_d = 0

            for (Hr_s, Hc_s), grp in sorted(next_by_sh.items(), key=lambda kv: -len(kv[1])):
                M = len(grp); K_dim = len(Hr_s) + len(Hc_s)
                C_sp = np.stack([pops_to_spin(Hr_s, Hc_s, pr, pc) for _, _, pr, pc in grp], axis=0)
                C_t = torch.tensor(C_sp, device="cuda", dtype=torch.float64)
                C_32 = C_t.to(torch.float32).contiguous()
                syms = shape_sym_perms(Hr_s, Hc_s)
                sym_pt = [torch.tensor(p, device="cuda", dtype=torch.long) for p in syms]
                sym_inv_pt = [torch.tensor(inv_perm(p), device="cuda", dtype=torch.long) for p in syms]
                al_g = np.ones(M, dtype=bool); tried_g = np.zeros(M, dtype=bool)
                best_g = np.full(M, 1e9, dtype=np.float64)
                z_g_saved: dict[int, np.ndarray] = {}

                def _sweep_grp(z_cand, idx_al, dt_b):
                    nonlocal c_d
                    z_adj, bcs, lvs, qms, val = prover.audit_batch_gpu_fp64(Hr_s, Hc_s, z_cand, dt_bump=dt_b)
                    ok_i = torch.nonzero(val, as_tuple=False).squeeze(1)
                    if len(ok_i) == 0: return 0, 0
                    bcs_o = bcs.index_select(0, ok_i); lvs_o = lvs.index_select(0, ok_i); qms_o = qms.index_select(0, ok_i)
                    al_t = torch.tensor(idx_al, device="cuda", dtype=torch.long)
                    C = len(ok_i); Nal = len(idx_al)
                    bc32 = bcs_o.to(torch.float32)[:, None]
                    lv32_p = [lvs_o.index_select(1, ip).to(torch.float32).contiguous() for ip in sym_inv_pt]
                    qm32_p = [qms_o.index_select(1, ip).index_select(2, ip).reshape(C, K_dim * K_dim).to(torch.float32).contiguous() for ip in sym_inv_pt]
                    M_CHUNK = 32768
                    hits_r, hits_c = [], []
                    for m0 in range(0, Nal, M_CHUNK):
                        m1 = min(Nal, m0 + M_CHUNK)
                        al_sub = al_t[m0:m1]
                        sp_sub = C_32.index_select(0, al_sub)
                        out_sub = (sp_sub[:, :, None] * sp_sub[:, None, :]).reshape(m1 - m0, K_dim * K_dim)
                        sp_sub_T = sp_sub.T; out_sub_T = out_sub.T
                        b32 = torch.full((C, m1 - m0), 1e9, device="cuda", dtype=torch.float32)
                        for gi in range(len(syms)):
                            b32 = torch.minimum(b32, bc32 + torch.matmul(qm32_p[gi], out_sub_T) - torch.matmul(lv32_p[gi], sp_sub_T).abs())
                        best_g[idx_al[m0:m1]] = np.minimum(best_g[idx_al[m0:m1]], b32.min(dim=0).values.cpu().numpy().astype(np.float64))
                        scr_thr = float(thr_prover) + torch.clamp(bc32.abs() * 2e-4, min=0.15)
                        cci, cmi = torch.nonzero(b32 < scr_thr, as_tuple=True)
                        if len(cci) > 0:
                            for p0 in range(0, len(cci), 262144):
                                cs = cci[p0:p0 + 262144]; ms = cmi[p0:p0 + 262144]
                                spc = C_t.index_select(0, al_sub.index_select(0, ms))
                                bcc = bcs_o.index_select(0, cs); lvc = lvs_o.index_select(0, cs); qmc = qms_o.index_select(0, cs)
                                b64 = torch.full((len(cs),), 1e9, device="cuda", dtype=torch.float64)
                                for pt in sym_pt:
                                    spg = spc.index_select(1, pt)
                                    b64 = torch.minimum(b64, bcc + torch.einsum("pi,pij,pj->p", spg, qmc, spg) - (lvc * spg).sum(dim=1).abs())
                                cf = b64 < thr_prover
                                if bool(cf.any()):
                                    hits_r.append(cs[cf].cpu().numpy())
                                    hits_c.append(ms[cf].cpu().numpy() + m0)
                    if not hits_r: return 0, 0
                    hr = np.concatenate(hits_r); hc = np.concatenate(hits_c)
                    uniq_c, inv_c = np.unique(hc, return_inverse=True)
                    Mc = len(uniq_c)
                    order_r = np.argsort(hr, kind="mergesort"); hr_s = hr[order_r]; hc_s = inv_c[order_r]
                    c_ptr = np.searchsorted(hr_s, np.arange(C + 1))
                    order_col = np.argsort(inv_c, kind="mergesort"); col_r = hr[order_col]; col_c = inv_c[order_col]
                    col_ptr = np.searchsorted(col_c, np.arange(Mc + 1))
                    gains = (c_ptr[1:] - c_ptr[:-1]).astype(np.int64)
                    col_alive = np.ones(Mc, dtype=bool)
                    ok_np = ok_i.cpu().numpy()
                    kept_r = 0; killed_r = 0
                    while True:
                        bi = int(np.argmax(gains))
                        if int(gains[bi]) <= 0: break
                        cols_hit = hc_s[c_ptr[bi]:c_ptr[bi + 1]]
                        new_dead = cols_hit[col_alive[cols_hit]]
                        if len(new_dead) == 0: gains[bi] = 0; continue
                        col_alive[new_dead] = False
                        for col_i in new_dead.tolist():
                            gains[col_r[col_ptr[col_i]:col_ptr[col_i + 1]]] -= 1
                        sb_certs[(Hr_s, Hc_s)].append(_pack1(z_adj[int(ok_np[bi])])); c_d += 1
                        kept_r += 1; killed_r += len(new_dead)
                    al_g[idx_al[uniq_c[~col_alive]]] = False
                    return kept_r, killed_r

                # Wide-curvature SHARP_T2 ellipsoidal sweep ONLY on large Stage-B1 shapes (M >= 512) with width-appropriate R_w:
                if use_cluster and M >= 512:
                    for R_w in (1.6,):
                        for _ in range(15):
                            idx_al = np.flatnonzero(al_g)
                            if len(idx_al) < 512: break
                            B = min(B_t2, max(128, len(idx_al) // 4))
                            pick = idx_al[rng.choice(len(idx_al), size=B, replace=False)] if len(idx_al) > B else idx_al
                            z_c = prover.solve_batch(Hr_s, Hc_s, C_sp[pick], R_w, SHARP_T2, precision="fp32")
                            kr, kl = _sweep_grp(z_c, idx_al, 0.0003)
                            if kr < int(0.45 * B) or kl < int(2.2 * max(1, kr)):
                                break

                b1_stop = float(target) - (0.15 if use_cluster else 0.14)
                warm_mask = np.array([nd in child_init_z for nd in grp], dtype=bool)
                for is_warm in (True, False):
                    while True:
                        idx_al = np.flatnonzero(al_g)
                        elig = np.flatnonzero(al_g & (~tried_g) & (warm_mask if is_warm else (~warm_mask)))
                        if len(elig) == 0: break
                        B = min(B_t2, len(elig))
                        pick = elig[rng.choice(len(elig), size=B, replace=False)] if len(elig) > B else elig
                        tried_g[pick] = True
                        z_in = np.stack([child_init_z[grp[i]] for i in pick], axis=0) if is_warm else None
                        z_c = prover.solve_batch(
                            Hr_s, Hc_s, C_sp[pick], 0.0,
                            T2_WARM_CHILD if is_warm else T2_COLD,
                            precision="fp32", z_init_np=z_in,
                            early_stop_val=b1_stop,
                        )
                        _sweep_grp(z_c, idx_al, 0.0003)
                        for k_i, gi_idx in enumerate(pick):
                            if al_g[gi_idx]: z_g_saved[int(gi_idx)] = z_c[k_i]

                if depth >= 3:
                    bord_m = 0.50 if is_a100_class else 0.35
                    bord = np.flatnonzero(al_g & (best_g < float(target) + bord_m))
                    if len(bord) > 0:
                        for s0 in range(0, len(bord), B_64):
                            idx_al = np.flatnonzero(al_g)
                            pick = bord[s0:s0 + B_64]; pick = pick[al_g[pick]]
                            if len(pick) == 0: continue
                            z_in = np.stack([z_g_saved[int(i)] for i in pick], axis=0) if all(int(i) in z_g_saved for i in pick) else None
                            z64 = prover.solve_batch(Hr_s, Hc_s, C_sp[pick], 0.0, FP64_T2, precision="fp64", z_init_np=z_in, early_stop_val=float(target) - 0.02)
                            _sweep_grp(z64, idx_al, 0.00008)

                for gi_idx, ch_nd in enumerate(grp):
                    if not al_g[gi_idx]:
                        sb_proved.add(ch_nd); cl_d += 1
                        sb_closed_nodes[(Hr_s, Hc_s)].append(ch_nd)
                    else:
                        next_frontier.append(ch_nd)
                        if gi_idx in z_g_saved:
                            next_node_z_parent[ch_nd] = z_g_saved[gi_idx]

            print(f"    [Stage B1 depth {depth:2d}] uniq_ch={tot_ch:6,d} -> closed={cl_d:6,d} ({100*cl_d/max(1,tot_ch):5.1f}%, dinic={dinic_closed}) "
                  f"| certs={c_d:5,d} | surv={len(next_frontier):5,d} | {time.perf_counter()-t_d:5.1f}s", flush=True)
            frontier = next_frontier
            node_z_parent = next_node_z_parent
            del child_init_z

        node_z_parent.clear(); gc.collect()
        if len(frontier) > 0 and out_npz:
            save_proof_archive(out_npz + ".incomplete.npz", prover, n, target, H5, tiles, len(S5), kept_h5_z, kept_s_z, kept_sd_same_z, kept_sd_opp_z, sb_certs, sb_splits, sb_dinic, time.perf_counter() - t_solve0, complete=False, release_after_pack=True)
        assert len(frontier) == 0, f"Stage B1 incomplete: {len(frontier)} remaining!"
        alive[rem_idx] = False
        print(f"  [Stage B1 DONE] Closed all {len(rem_idx):,d} tree roots in {time.perf_counter()-t_sb:.1f}s!", flush=True)

    # Global greedy set-cover pruning + exact GPU-FP64-verified INT16 quantization (when format_version == 3):
    v3_h5 = kept_h5_z
    v3_s = kept_s_z
    v3_sds = kept_sd_same_z
    v3_sdo = kept_sd_opp_z
    v3_sb: dict = sb_certs
    if format_version == 3 and resumed_stage is None:
        t_pq = time.perf_counter()
        do_q16 = bool(quantize_i16)
        tot_orig = 0; tot_pruned = 0; tot_q16 = 0; tot_f32 = 0

        # 1) H5 root pool:
        if len(kept_h5_z) > 0 and len(h5_closed_orbits) > 0:
            v3_h5, st_h5 = prune_and_quantize_pool_v3(
                prover, H5, H5, kept_h5_z, S5[h5_closed_orbits],
                np.zeros(len(h5_closed_orbits), dtype=np.int64),
                [(G16_inv_t, G16_t, None)], 0, 0, thr_prover, use_abs_lin=True, quantize_i16=do_q16,
            )
            tot_orig += st_h5[0]; tot_pruned += st_h5[1]; tot_q16 += st_h5[2]; tot_f32 += st_h5[3]
            print(f"  [PRUNE+Q16 H5] {st_h5[0]:,d} -> {st_h5[1]:,d} certs (q16={st_h5[2]:,d}, f32_fb={st_h5[3]:,d})", flush=True)
        else:
            v3_h5 = empty_v3_pool(prover.ncell, prover.ndt)

        # 2) S_{n-1}/D_{n-1} pinned pool:
        s_specs_pq = [
            (GS_inv_t, GS_t, [+1.0] * 4),
            (GS_inv_t, GS_t, [-1.0] * 4),
            (GSWAP_inv_t, GSWAP_t, [+1.0] * 4),
            (GSWAP_inv_t, GSWAP_t, [-1.0] * 4),
        ]
        if len(kept_s_z) > 0 and len(s_closed_targets[0]) > 0:
            v3_s, st_s = prune_and_quantize_pool_v3(
                prover, H5, H5, kept_s_z, s_closed_targets[0], s_closed_targets[1],
                s_specs_pq, +1, 0, thr_prover, use_abs_lin=False, quantize_i16=do_q16,
            )
            tot_orig += st_s[0]; tot_pruned += st_s[1]; tot_q16 += st_s[2]; tot_f32 += st_s[3]
            print(f"  [PRUNE+Q16 S ] {st_s[0]:,d} -> {st_s[1]:,d} certs (q16={st_s[2]:,d}, f32_fb={st_s[3]:,d})", flush=True)
        else:
            v3_s = empty_v3_pool(prover.ncell, prover.ndt)

        # 3) (S_{n-1}, D_{n-1}) pinned pools:
        same_specs_pq = [(G16_inv_t, G16_t, [+1.0] * 8), (G16_inv_t, G16_t, [-1.0] * 8)]
        opp_specs_pq = [
            (GS_inv_t + GSWAP_inv_t, GS_t + GSWAP_t, [+1.0] * 4 + [-1.0] * 4),
            (GS_inv_t + GSWAP_inv_t, GS_t + GSWAP_t, [-1.0] * 4 + [+1.0] * 4),
        ]
        if len(kept_sd_same_z) > 0 and len(sd_same_targets[0]) > 0:
            v3_sds, st_ss = prune_and_quantize_pool_v3(
                prover, H5, H5, kept_sd_same_z, sd_same_targets[0], sd_same_targets[1],
                same_specs_pq, +1, +1, thr_prover, use_abs_lin=False, quantize_i16=do_q16,
            )
            tot_orig += st_ss[0]; tot_pruned += st_ss[1]; tot_q16 += st_ss[2]; tot_f32 += st_ss[3]
            print(f"  [PRUNE+Q16 SD=] {st_ss[0]:,d} -> {st_ss[1]:,d} certs (q16={st_ss[2]:,d}, f32_fb={st_ss[3]:,d})", flush=True)
        else:
            v3_sds = empty_v3_pool(prover.ncell, prover.ndt)
        if len(kept_sd_opp_z) > 0 and len(sd_opp_targets[0]) > 0:
            v3_sdo, st_so = prune_and_quantize_pool_v3(
                prover, H5, H5, kept_sd_opp_z, sd_opp_targets[0], sd_opp_targets[1],
                opp_specs_pq, +1, -1, thr_prover, use_abs_lin=False, quantize_i16=do_q16,
            )
            tot_orig += st_so[0]; tot_pruned += st_so[1]; tot_q16 += st_so[2]; tot_f32 += st_so[3]
            print(f"  [PRUNE+Q16 SD!] {st_so[0]:,d} -> {st_so[1]:,d} certs (q16={st_so[2]:,d}, f32_fb={st_so[3]:,d})", flush=True)
        else:
            v3_sdo = empty_v3_pool(prover.ncell, prover.ndt)

        # 4) Stage-B1 tree shapes:
        v3_sb = {}
        sb_orig = 0; sb_pruned = 0; sb_q16 = 0; sb_f32 = 0
        for sh in sorted(sb_certs.keys()):
            zl = sb_certs[sh]
            nodes_sh = sb_closed_nodes.get(sh, [])
            if not zl or not nodes_sh:
                continue
            Hr_s, Hc_s = sh
            S_sh = np.stack([pops_to_spin(Hr_s, Hc_s, pr, pc) for _, _, pr, pc in nodes_sh], axis=0)
            syms = shape_sym_perms(Hr_s, Hc_s)
            sym_pt = [torch.tensor(p, device="cuda", dtype=torch.long) for p in syms]
            sym_inv_pt = [torch.tensor(inv_perm(p), device="cuda", dtype=torch.long) for p in syms]
            d_sh, st_sh = prune_and_quantize_pool_v3(
                prover, Hr_s, Hc_s, zl, S_sh, np.zeros(len(S_sh), dtype=np.int64),
                [(sym_inv_pt, sym_pt, None)], 0, 0, thr_prover, use_abs_lin=True, quantize_i16=do_q16,
            )
            v3_sb[sh] = d_sh
            sb_orig += st_sh[0]; sb_pruned += st_sh[1]; sb_q16 += st_sh[2]; sb_f32 += st_sh[3]
        tot_orig += sb_orig; tot_pruned += sb_pruned; tot_q16 += sb_q16; tot_f32 += sb_f32
        if sb_orig > 0:
            print(f"  [PRUNE+Q16 SB] {sb_orig:,d} -> {sb_pruned:,d} tree certs across {len(v3_sb)} shapes (q16={sb_q16:,d}, f32_fb={sb_f32:,d})", flush=True)
        print(f"  [PRUNE+Q16 TOTAL] {tot_orig:,d} -> {tot_pruned:,d} certs ({100.0*tot_q16/max(1,tot_pruned):.1f}% int16, {tot_f32:,d} fp32 fallback) in {time.perf_counter()-t_pq:.2f}s", flush=True)

    t_solve = time.perf_counter() - t_solve0
    def _cnt(x): return (len(x["qp"]) + len(x["p"])) if isinstance(x, dict) else len(x)
    n_h5_c = _cnt(v3_h5); n_s_c = _cnt(v3_s); n_sd_c = _cnt(v3_sds) + _cnt(v3_sdo)
    n_sb_c = sum(_cnt(v) for v in v3_sb.values()); n_din = len(sb_dinic)
    tot_certs = n_h5_c + n_s_c + n_sd_c + n_sb_c
    print(f"\n[GPU PROVE DONE] {t_solve:.2f}s ({t_solve/60.0:.2f} min) | alive={int(alive.sum())}/{len(S5):,d} | "
          f"certs={tot_certs:,d} (H5={n_h5_c:,d}, S={n_s_c:,d}, SD={n_sd_c:,d}, Tree={n_sb_c:,d}) + {n_din:,d} Dinic!", flush=True)
    assert int(alive.sum()) == 0

    # Save complete archive BEFORE C++ verify so nothing is ever lost!
    if out_npz:
        do_release = True
        save_proof_archive(
            out_npz, prover, n, target, H5, tiles, len(S5),
            v3_h5, v3_s, v3_sds, v3_sdo, v3_sb, sb_splits, sb_dinic,
            t_solve, complete=True, release_after_pack=do_release, format_version=format_version,
        )

    # =========================================================================
    # INDEPENDENT PURE-CPU C++ ZERO-TRUST VERIFICATION (via verifier/verify_pq.py on saved archive)!
    # =========================================================================
    if verify_so and os.path.exists(verify_so) and out_npz and os.path.exists(out_npz):
        import sys as _sys
        _ver_dir = os.path.dirname(os.path.abspath(verify_so))
        if _ver_dir not in _sys.path:
            _sys.path.insert(0, _ver_dir)
        import verify_pq as _vpq
        rec = _vpq.verify_archive(out_npz, verify_so, dinic_so, threads=cpu_threads, lower_bounds_txt=None)
        assert rec["status"] == "VERIFIED_ZERO_TRUST" and rec["orbits_alive"] == 0
        return rec

    if verify_so and os.path.exists(verify_so):
        t_v = time.perf_counter()
        vlib = ctypes.CDLL(verify_so)
        assert vlib.pq_self_test() == 0, "pq_self_test failed!"
        vlib.pq_audit_batch_mt.argtypes = [
            ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.POINTER(ctypes.c_int),
            ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
            ctypes.c_int,
        ]
        vlib.pq_audit_batch_mt.restype = ctypes.c_int
        vlib.pq_sweep_orbits_mt.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
            ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_double, ctypes.c_int,
        ]
        vlib.pq_sweep_orbits_mt.restype = ctypes.c_int64

        def cpp_audit_z_list(Hr, Hc, z_list, pin_s=0, pin_d=0):
            M = len(z_list); K = len(Hr) + len(Hc)
            bc_a = np.empty(M, dtype=np.float64); lv_a = np.empty((M, K), dtype=np.float64); qm_a = np.empty((M, K, K), dtype=np.float64)
            Hr_c = (ctypes.c_int * len(Hr))(*Hr); Hc_c = (ctypes.c_int * len(Hc))(*Hc)
            tw_c = (ctypes.c_int * len(tiles))(*tiles)
            CHUNK = 8192
            for s0 in range(0, M, CHUNK):
                s1 = min(M, s0 + CHUNK)
                mc = s1 - s0
                F_f32, dt_all, p_all = pack_z_list_f32(z_list[s0:s1], prover.var_scale_np, prover.ncell, prover.ndt)
                F_all = np.ascontiguousarray(F_f32.reshape(mc, -1), dtype=np.float64)
                bc_c = np.empty(mc, dtype=np.float64); lv_c = np.empty((mc, K), dtype=np.float64); qm_c = np.empty((mc, K, K), dtype=np.float64)
                rc = vlib.pq_audit_batch_mt(
                    mc, n, len(Hr), Hr_c, len(Hc), Hc_c, len(tiles), tw_c, pin_s, pin_d,
                    F_all.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    dt_all.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    p_all.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    bc_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    lv_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    qm_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    cpu_threads,
                )
                assert rc == 0, f"C++ pq_audit_batch_mt failed rc={rc} on {Hr}x{Hc} pin=({pin_s},{pin_d})"
                bc_a[s0:s1] = bc_c; lv_a[s0:s1] = lv_c; qm_a[s0:s1] = qm_c
            return bc_a, lv_a, qm_a

        # 1. Independently re-enumerate ALL H5 orbits & sweep C++-audited H5 certs!
        _, S5_ver, pops5_ver = enum_h5_orbits(n, target, H5)
        al_ver = np.ones(len(S5_ver), dtype=np.uint8)
        killed_v = 0
        if kept_h5_z:
            bc_h5, lv_h5, qm_h5 = cpp_audit_z_list(H5, H5, kept_h5_z, 0, 0)
            perms_c = np.ascontiguousarray(np.array(G_ALL_R, dtype=np.int32))
            S5_c = np.ascontiguousarray(S5_ver, dtype=np.float64)
            killed_v = vlib.pq_sweep_orbits_mt(
                len(S5_ver), K_root, S5_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                al_ver.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                len(kept_h5_z),
                bc_h5.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                lv_h5.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                qm_h5.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                len(G_ALL_R), perms_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                thr_audit, cpu_threads,
            )
        print(f"  [C++ Zero-Trust 1/3] Audited {len(kept_h5_z):,d} H5 certs -> swept {killed_v:,d}, {int(al_ver.sum()):,d} remaining", flush=True)

        # 2. Independently C++-audit all symmetry-swept pinned diagonal pools!
        def cpu_check_signed_pool(S_rem, bc_a, lv_a, qm_a, perm_sgn_list):
            """Returns bool mask [len(S_rem)] where min over certs & (perm, sign) < thr_audit."""
            M = len(S_rem)
            if M == 0 or len(bc_a) == 0:
                return np.zeros(M, dtype=bool)
            out_ok = np.zeros(M, dtype=bool)
            # Chunk certs to keep memory tiny:
            for c0 in range(0, len(bc_a), 256):
                c1 = min(len(bc_a), c0 + 256)
                bc_c = bc_a[c0:c1, None]; lv_c = lv_a[c0:c1]; qm_c = qm_a[c0:c1]
                rem_u = np.flatnonzero(~out_ok)
                if len(rem_u) == 0: break
                S_u = S_rem[rem_u]
                best = np.full(len(rem_u), 1e9, dtype=np.float64)
                for p, sgn in perm_sgn_list:
                    sp = S_u[:, list(p)]
                    q_val = np.einsum("mi,cij,mj->cm", sp, qm_c, sp)
                    l_val = float(sgn) * (lv_c @ sp.T)
                    best = np.minimum(best, np.min(bc_c + q_val + l_val, axis=0))
                out_ok[rem_u[best < thr_audit]] = True
            return out_ok

        rem_b = np.flatnonzero(al_ver)
        if len(rem_b) > 0 and kept_s_z:
            bc_s, lv_s, qm_s = cpp_audit_z_list(H5, H5, kept_s_z, +1, 0)
            S_rem = S5_ver[rem_b]
            ok_sp = cpu_check_signed_pool(S_rem, bc_s, lv_s, qm_s, [(p, +1.0) for p in G_S_R])
            ok_sm = cpu_check_signed_pool(S_rem, bc_s, lv_s, qm_s, [(p, -1.0) for p in G_S_R])
            ok_dp = cpu_check_signed_pool(S_rem, bc_s, lv_s, qm_s, [(p, +1.0) for p in G_SWAP_R])
            ok_dm = cpu_check_signed_pool(S_rem, bc_s, lv_s, qm_s, [(p, -1.0) for p in G_SWAP_R])
            al_ver[rem_b[(ok_sp & ok_sm) | (ok_dp & ok_dm)]] = 0

        rem_b2 = np.flatnonzero(al_ver)
        if len(rem_b2) > 0 and kept_sd_same_z and kept_sd_opp_z:
            bc_ss, lv_ss, qm_ss = cpp_audit_z_list(H5, H5, kept_sd_same_z, +1, +1)
            bc_so, lv_so, qm_so = cpp_audit_z_list(H5, H5, kept_sd_opp_z, +1, -1)
            S_rem2 = S5_ver[rem_b2]
            ok_pp = cpu_check_signed_pool(S_rem2, bc_ss, lv_ss, qm_ss, [(p, +1.0) for p in G_ALL_R])
            ok_mm = cpu_check_signed_pool(S_rem2, bc_ss, lv_ss, qm_ss, [(p, -1.0) for p in G_ALL_R])
            ok_pm = cpu_check_signed_pool(S_rem2, bc_so, lv_so, qm_so, [(p, +1.0) for p in G_S_R] + [(p, -1.0) for p in G_SWAP_R])
            ok_mp = cpu_check_signed_pool(S_rem2, bc_so, lv_so, qm_so, [(p, -1.0) for p in G_S_R] + [(p, +1.0) for p in G_SWAP_R])
            al_ver[rem_b2[ok_pp & ok_mm & ok_pm & ok_mp]] = 0
        print(f"  [C++ Zero-Trust 2/3] Audited {n_s_c + n_sd_c:,d} pinned diagonal certs -> {int(al_ver.sum()):,d} remaining", flush=True)

        # 3. Independently C++-audit all Stage-B1 tree certs & Dinic streams & recursively verify exact partition DAG!
        rem_tr = np.flatnonzero(al_ver).tolist()
        if rem_tr:
            sb_arr = {}
            for (Hr_s, Hc_s), zl in sb_certs.items():
                if not zl: continue
                bca, lva, qma = cpp_audit_z_list(Hr_s, Hc_s, zl, 0, 0)
                sb_arr[(Hr_s, Hc_s)] = (bca, lva, qma, shape_sym_perms(Hr_s, Hc_s))
            if sb_dinic:
                assert dinic_lib is not None
                dinic_lib.exact_verify_tree.argtypes = [
                    ctypes.c_int, ctypes.c_int,
                    ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
                    ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
                    ctypes.POINTER(ctypes.c_int32), ctypes.c_int, ctypes.POINTER(ctypes.c_int),
                ]
                dinic_lib.exact_verify_tree.restype = ctypes.c_int
                for nd, stream in sb_dinic.items():
                    Hr_s, Hc_s, pr, pc = nd
                    Hr_c = (ctypes.c_int * len(Hr_s))(*Hr_s); pr_c = (ctypes.c_int * len(pr))(*pr)
                    Hc_c = (ctypes.c_int * len(Hc_s))(*Hc_s); pc_c = (ctypes.c_int * len(pc))(*pc)
                    st_c = np.ascontiguousarray(stream, dtype=np.int32)
                    vstats = (ctypes.c_int * 2)()
                    vrc = dinic_lib.exact_verify_tree(n, target, len(Hr_s), Hr_c, pr_c, len(Hc_s), Hc_c, pc_c,
                                                      st_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(st_c), vstats)
                    assert vrc == 0, f"Dinic verify failed rc={vrc} on {nd}"

            ver_memo: set[tuple] = set(); in_stk: set[tuple] = set()
            def verify_rec(raw_nd):
                cn = canon_node(*raw_nd)
                if cn in ver_memo: return
                assert cn not in in_stk, f"Cycle at {cn}"
                if cn in sb_dinic:
                    ver_memo.add(cn); return
                Hr_s, Hc_s, pr, pc = cn
                if (Hr_s, Hc_s) in sb_arr:
                    bcs, lvs, qms, syms = sb_arr[(Hr_s, Hc_s)]
                    sp = pops_to_spin(Hr_s, Hc_s, pr, pc)
                    for p in syms:
                        spg = sp[list(p)]
                        if float(np.min(bcs + np.einsum("i,cij,j->c", spg, qms, spg) - np.abs(lvs @ spg))) < thr_audit:
                            ver_memo.add(cn); return
                assert cn in sb_splits, f"Uncovered node {cn}"
                in_stk.add(cn)
                (axis, idx, w1, w2), _ = sb_splits[cn]
                if axis == 0:
                    assert 0 <= idx < len(Hr_s) and w1 > 0 and w2 > 0 and w1 + w2 == Hr_s[idx]
                    u = pr[idx]; Hr_n = Hr_s[:idx] + (w1, w2) + Hr_s[idx + 1:]
                    req = [(Hr_n, Hc_s, pr[:idx] + (u1, u - u1) + pr[idx + 1:], pc) for u1 in range(max(0, u - w2), min(w1, u) + 1)]
                else:
                    assert 0 <= idx < len(Hc_s) and w1 > 0 and w2 > 0 and w1 + w2 == Hc_s[idx]
                    u = pc[idx]; Hc_n = Hc_s[:idx] + (w1, w2) + Hc_s[idx + 1:]
                    req = [(Hr_s, Hc_n, pr, pc[:idx] + (u1, u - u1) + pc[idx + 1:]) for u1 in range(max(0, u - w2), min(w1, u) + 1)]
                for ch in req: verify_rec(ch)
                in_stk.remove(cn); ver_memo.add(cn)

            for oi in rem_tr:
                pop_k = tuple(int(x) for x in pops5_ver[oi])
                verify_rec((H5, H5, pop_k[:k_root], pop_k[k_root:]))
                al_ver[oi] = 0
            print(f"  [C++ Zero-Trust 3/3] Audited {n_sb_c:,d} tree certs + {n_din:,d} Dinic streams -> {int(al_ver.sum())} alive!", flush=True)

        assert int(al_ver.sum()) == 0
        dt_ver = time.perf_counter() - t_v
        dt_all = time.perf_counter() - t_start
        print(
            f"\n[VERIFIED_ZERO_TRUST!] n={n} Peaceable Queens (a({n}) <= {target-1}, T={target}) PROVED & C++ CPU-VERIFIED!\n"
            f"  Total wall time : {dt_all:.2f}s ({dt_all/60.0:.2f} min) [enum={t_enum:.2f}s, GPU prove={t_solve:.2f}s, C++ CPU verify={dt_ver:.2f}s]\n"
            f"  Orbits proved   : ALL {len(S5_ver):,d} canonical H5={H5} orbits across all {len(classes)} (r,c) classes (0 alive!)\n"
            f"  Proof summary   : {tot_certs:,d} tiled SDP certs (H5={len(kept_h5_z):,d}, S={n_s_c:,d}, SD={n_sd_c:,d}, Tree={n_sb_c:,d}) + {n_din:,d} Dinic streams",
            flush=True,
        )


def main():
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--target", type=int, required=True)
    ap.add_argument("--out-npz", type=str, default=None)
    ap.add_argument("--ckpt-path", type=str, default=None)
    ap.add_argument("--resume-ckpt", type=str, default=None)
    ap.add_argument("--verify-so", type=str, default=os.path.join(repo_root, "verifier", "libpq_verify.so"))
    ap.add_argument("--dinic-so", type=str, default=os.path.join(repo_root, "verifier", "libexact_flow.so"))
    ap.add_argument("--cpu-threads", type=int, default=8)
    ap.add_argument("--H-root", type=str, default=None, help="Comma-separated palindromic root partition, e.g. 6,6,6,6")
    ap.add_argument("--format-version", type=int, choices=(2, 3), default=3, help="Archive format version (3=int16+fp32-fallback, 2=legacy fp32)")
    ap.add_argument("--no-cluster", action="store_true", help="Disable multi-orbit cluster L-BFGS (for A/B benchmarking)")
    ap.add_argument("--no-quantize", action="store_true", help="Disable int16 quantization in v3 archives")
    args = ap.parse_args()
    h_root = tuple(int(x) for x in args.H_root.split(",")) if args.H_root else None
    prove_board(
        args.n, args.target, args.out_npz, args.verify_so, args.dinic_so,
        args.cpu_threads, args.ckpt_path, args.resume_ckpt, h_root,
        format_version=args.format_version,
        use_cluster=not args.no_cluster,
        quantize_i16=not args.no_quantize,
    )


if __name__ == "__main__":
    main()
