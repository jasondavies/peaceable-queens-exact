/*
 * Minimal-TCB Zero-Trust Pure-CPU C++ Auditor & Sweeper for Arbitrary-n Peaceable Queens
 * (supports any 4 <= n <= 64, any block partition (Hr, Hc), any palindromic tile widths w_t in {1,2,3},
 *  and optional central diagonal pinning S_{n-1} = pin_s, D_{n-1} = pin_d in {-1, 0, +1}).
 *
 * Optimizations (100% exact FP64 zero-trust):
 *   - Block-sparse O(n) Helmert assembly of QE = N_E^T M N_E and M_Ep (zero dense ndt^3 matmuls).
 *   - Exact Schur-complement Cholesky eliminating the purely-diagonal D-block + parity-sparse S-S update.
 *   - Single forward triangular solve L_S Y_1 = RHS_1 (computing B^T Q_E^{-1} B = Y_1^T Y_1 + B_2^T D^{-1} B_2).
 *   - Per-thread reusable AuditWork buffer (zero heap allocations per cert).
 *   - Factored Walsh-Hadamard cell evaluation + branchless 2x2 / 1x2 / 2x1 / 1x1 tile fast paths.
 *   - Direct FP32 and quantized INT16 (per-channel FP64 scale) streaming batch auditors (upcast to exact FP64).
 *   - Multi-orbit register-blocked FP32-screened -> exact-FP64-confirmed orbit sweeper with dynamic work stealing.
 *
 * Compile:
 *   g++ -O3 -std=c++17 -Wall -Wextra -Werror -fPIC -shared -pthread \
 *       pq_verify.cpp -o libpq_verify.so
 */

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

namespace {

constexpr int MAX_N = 64;
constexpr int MAX_ND = 2 * MAX_N - 1;
constexpr int MAX_NDT = 6 * MAX_N;
constexpr int MAX_M1 = 4 * MAX_N;

#if defined(__GNUC__) || defined(__clang__)
using f4_t = float __attribute__((vector_size(16)));
using i4_t = int32_t __attribute__((vector_size(16)));
static inline f4_t f4_splat(float x) { return f4_t{x, x, x, x}; }
#endif

// Factored exact evaluation of all 16 cell scores Z[16] for one cell (0 multiplications, ~38 add/subs).
// State index st = (rb<<3) | (cb<<2) | (sb<<1) | db, bit 0 => -1, bit 1 => +1.
static inline void compute_cell_z16(const double* __restrict__ fc, double p_val, double* __restrict__ zc) {
    const double f0 = fc[0], f1 = fc[1], f2 = fc[2];
    const double f3 = fc[3], f4 = fc[4], f5 = fc[5];
    const double f6 = fc[6], f7 = fc[7], f8 = fc[8], f9 = fc[9];

    // (R, C) in {(-1,-1), (-1,+1), (+1,-1), (+1,+1)}:
    const double a0 = -f0 - f1 + f2;
    const double a1 = -f0 + f1 - f2;
    const double a2 =  f0 - f1 - f2;
    const double a3 =  f0 + f1 + f2;

    const double s0 = f3 - f4 - f5;
    const double s1 = f3 - f4 + f5;
    const double s2 = f3 + f4 - f5;
    const double s3 = f3 + f4 + f5;

    const double d0 = f6 - f7 - f8;
    const double d1 = f6 - f7 + f8;
    const double d2 = f6 + f7 - f8;
    const double d3 = f6 + f7 + f8;

    // For each rc in 0..3:
    //   sb=0, db=0: -a + s + (d - f9)
    //   sb=0, db=1: -a + s - (d - f9)
    //   sb=1, db=0: -a - s + (d + f9)
    //   sb=1, db=1: -a - s - (d + f9)
    {
        const double bm = -a0 + s0, bp = -a0 - s0;
        const double dm =  d0 - f9, dp =  d0 + f9;
        zc[0] = (1.0 - p_val) + bm + dm;
        zc[1] = bm - dm;
        zc[2] = bp + dp;
        zc[3] = bp - dp;
    }
    {
        const double bm = -a1 + s1, bp = -a1 - s1;
        const double dm =  d1 - f9, dp =  d1 + f9;
        zc[4] = bm + dm;
        zc[5] = bm - dm;
        zc[6] = bp + dp;
        zc[7] = bp - dp;
    }
    {
        const double bm = -a2 + s2, bp = -a2 - s2;
        const double dm =  d2 - f9, dp =  d2 + f9;
        zc[8]  = bm + dm;
        zc[9]  = bm - dm;
        zc[10] = bp + dp;
        zc[11] = bp - dp;
    }
    {
        const double bm = -a3 + s3, bp = -a3 - s3;
        const double dm =  d3 - f9, dp =  d3 + f9;
        zc[12] = bm + dm;
        zc[13] = bm - dm;
        zc[14] = bp + dp;
        zc[15] = p_val + bp - dp;
    }
}

// Fast branchless exact 2x2 tile max for an unpinned 2x2 tile at (y0, x0).
static inline double eval_tile_2x2_unpinned(int n, int y0, int x0, const double* __restrict__ F, double p_val) {
    double z00[16], z01[16], z10[16], z11[16];
    compute_cell_z16(F + (size_t)(y0 * n + x0) * 10, p_val, z00);
    compute_cell_z16(F + (size_t)(y0 * n + x0 + 1) * 10, p_val, z01);
    compute_cell_z16(F + (size_t)((y0 + 1) * n + x0) * 10, p_val, z10);
    compute_cell_z16(F + (size_t)((y0 + 1) * n + x0 + 1) * 10, p_val, z11);

    // Even parity: (0,0) and (1,1) share D, independent S (bit 1):
    // e00[rc][d] = max_{s in 0,1} z00[rc*4 + s*2 + d]
    double e00[4][2], e11[4][2];
    for (int rc = 0; rc < 4; ++rc) {
        const int b = rc << 2;
        e00[rc][0] = (z00[b + 0] > z00[b + 2]) ? z00[b + 0] : z00[b + 2];
        e00[rc][1] = (z00[b + 1] > z00[b + 3]) ? z00[b + 1] : z00[b + 3];
        e11[rc][0] = (z11[b + 0] > z11[b + 2]) ? z11[b + 0] : z11[b + 2];
        e11[rc][1] = (z11[b + 1] > z11[b + 3]) ? z11[b + 1] : z11[b + 3];
    }

    // Odd parity: (0,1) and (1,0) share S, independent D (bit 0):
    // o01[rc][s] = max_{d in 0,1} z01[rc*4 + s*2 + d]
    double o01[4][2], o10[4][2];
    for (int rc = 0; rc < 4; ++rc) {
        const int b = rc << 2;
        o01[rc][0] = (z01[b + 0] > z01[b + 1]) ? z01[b + 0] : z01[b + 1];
        o01[rc][1] = (z01[b + 2] > z01[b + 3]) ? z01[b + 2] : z01[b + 3];
        o10[rc][0] = (z10[b + 0] > z10[b + 1]) ? z10[b + 0] : z10[b + 1];
        o10[rc][1] = (z10[b + 2] > z10[b + 3]) ? z10[b + 2] : z10[b + 3];
    }

    double best = -1e300;
    for (int r0 = 0; r0 < 2; ++r0) {
        for (int r1 = 0; r1 < 2; ++r1) {
            for (int c0 = 0; c0 < 2; ++c0) {
                const int rc00 = (r0 << 1) | c0;
                const int rc10 = (r1 << 1) | c0;
                const double e00_0 = e00[rc00][0], e00_1 = e00[rc00][1];
                const double o10_0 = o10[rc10][0], o10_1 = o10[rc10][1];
                for (int c1 = 0; c1 < 2; ++c1) {
                    const int rc11 = (r1 << 1) | c1;
                    const int rc01 = (r0 << 1) | c1;
                    const double ev0 = e00_0 + e11[rc11][0];
                    const double ev1 = e00_1 + e11[rc11][1];
                    const double od0 = o01[rc01][0] + o10_0;
                    const double od1 = o01[rc01][1] + o10_1;
                    const double v = ((ev0 > ev1) ? ev0 : ev1) + ((od0 > od1) ? od0 : od1);
                    if (v > best) best = v;
                }
            }
        }
    }
    return best;
}

// Fast exact 1x2 tile max (unpinned): cells (y0, x0) and (y0, x0+1) share R, independent (C, S, D).
static inline double eval_tile_1x2_unpinned(int n, int y0, int x0, const double* __restrict__ F, double p_val) {
    double z0[16], z1[16];
    compute_cell_z16(F + (size_t)(y0 * n + x0) * 10, p_val, z0);
    compute_cell_z16(F + (size_t)(y0 * n + x0 + 1) * 10, p_val, z1);
    double m0_r0 = z0[0], m0_r1 = z0[8];
    double m1_r0 = z1[0], m1_r1 = z1[8];
    for (int k = 1; k < 8; ++k) {
        if (z0[k] > m0_r0) m0_r0 = z0[k];
        if (z0[8 + k] > m0_r1) m0_r1 = z0[8 + k];
        if (z1[k] > m1_r0) m1_r0 = z1[k];
        if (z1[8 + k] > m1_r1) m1_r1 = z1[8 + k];
    }
    const double v0 = m0_r0 + m1_r0;
    const double v1 = m0_r1 + m1_r1;
    return (v0 > v1) ? v0 : v1;
}

// Fast exact 2x1 tile max (unpinned): cells (y0, x0) and (y0+1, x0) share C (bit 2), independent (R, S, D).
static inline double eval_tile_2x1_unpinned(int n, int y0, int x0, const double* __restrict__ F, double p_val) {
    double z0[16], z1[16];
    compute_cell_z16(F + (size_t)(y0 * n + x0) * 10, p_val, z0);
    compute_cell_z16(F + (size_t)((y0 + 1) * n + x0) * 10, p_val, z1);
    double m0_c0 = z0[0], m0_c1 = z0[4];
    double m1_c0 = z1[0], m1_c1 = z1[4];
    for (int r = 0; r < 2; ++r) {
        const int b0 = (r << 3);
        const int b1 = b0 | 4;
        for (int sd = 0; sd < 4; ++sd) {
            if (z0[b0 + sd] > m0_c0) m0_c0 = z0[b0 + sd];
            if (z0[b1 + sd] > m0_c1) m0_c1 = z0[b1 + sd];
            if (z1[b0 + sd] > m1_c0) m1_c0 = z1[b0 + sd];
            if (z1[b1 + sd] > m1_c1) m1_c1 = z1[b1 + sd];
        }
    }
    const double v0 = m0_c0 + m1_c0;
    const double v1 = m0_c1 + m1_c1;
    return (v0 > v1) ? v0 : v1;
}

// Fast exact 1x1 tile max (unpinned).
static inline double eval_tile_1x1_unpinned(int n, int y0, int x0, const double* __restrict__ F, double p_val) {
    double z0[16];
    compute_cell_z16(F + (size_t)(y0 * n + x0) * 10, p_val, z0);
    double best = z0[0];
    for (int k = 1; k < 16; ++k) if (z0[k] > best) best = z0[k];
    return best;
}

// General exact parity-factored single-tile max over {1,2,3} x {1,2,3} tiles (supports arbitrary pin_s, pin_d).
static double eval_tile_general(
    int n, int y0, int x0, int h, int w, int pin_s, int pin_d,
    const double* __restrict__ F, double p_val
) {
    double Zloc[9][16];
    for (int i = 0; i < h; ++i) {
        for (int j = 0; j < w; ++j) {
            compute_cell_z16(F + (size_t)((y0 + i) * n + (x0 + j)) * 10, p_val, Zloc[i * w + j]);
        }
    }
    const int ns = h + w - 1;
    const int nd = h + w - 1;
    const int n_rc = 1 << (h + w);

    int s_lists[2][4] = {};
    int n_sls[2] = {0, 0};
    int d_lists[2][4] = {};
    int n_dls[2] = {0, 0};
    for (int par = 0; par < 2; ++par) {
        for (int s = par; s < ns; s += 2) s_lists[par][n_sls[par]++] = s;
        for (int d = 0; d < nd; ++d) {
            if (((d - (w - 1)) & 1) == par) d_lists[par][n_dls[par]++] = d;
        }
    }

    double best_rc = -1e300;
    for (int rc = 0; rc < n_rc; ++rc) {
        double rc_val = 0.0;
        bool rc_ok = true;
        for (int par = 0; par < 2; ++par) {
            const int n_sl = n_sls[par];
            const int n_dl = n_dls[par];
            if (n_sl == 0 || n_dl == 0) continue;
            const int n_sm = 1 << n_sl;
            double best_sm = -1e300;
            for (int sm = 0; sm < n_sm; ++sm) {
                bool ok_pin_s = true;
                if (pin_s != 0) {
                    const int want = (pin_s > 0) ? 1 : 0;
                    for (int k = 0; k < n_sl; ++k) {
                        if ((y0 + x0) + s_lists[par][k] == n - 1) {
                            if (((sm >> k) & 1) != want) { ok_pin_s = false; break; }
                        }
                    }
                }
                if (!ok_pin_s) continue;

                double acc_d = 0.0;
                for (int dl_i = 0; dl_i < n_dl; ++dl_i) {
                    const int d = d_lists[par][dl_i];
                    const int phys_d = (y0 - x0) + d - (w - 1) + (n - 1);
                    double e0 = 0.0, e1 = 0.0;
                    bool has_c = false;
                    for (int i = 0; i < h; ++i) {
                        const int j = i - (d - (w - 1));
                        if (j >= 0 && j < w) {
                            has_c = true;
                            const int rb = (rc >> i) & 1;
                            const int cb = (rc >> (h + j)) & 1;
                            const int sk = ((i + j) - par) >> 1;
                            const int sb = (sm >> sk) & 1;
                            const double* zc = Zloc[i * w + j];
                            const int base_st = (rb << 3) | (cb << 2) | (sb << 1);
                            e0 += zc[base_st];
                            e1 += zc[base_st | 1];
                        }
                    }
                    if (!has_c) continue;
                    if (pin_d != 0 && phys_d == n - 1) {
                        acc_d += (pin_d > 0) ? e1 : e0;
                    } else {
                        acc_d += (e1 > e0) ? e1 : e0;
                    }
                }
                if (acc_d > best_sm) best_sm = acc_d;
            }
            if (best_sm <= -1e200) { rc_ok = false; break; }
            rc_val += best_sm;
        }
        if (rc_ok && rc_val > best_rc) best_rc = rc_val;
    }
    return best_rc;
}

// Exact parity-factored tiled max over {1,2,3} x {1,2,3} tiles.
static double eval_tile_max_exact(
    int n,
    int nt,
    const int* tile_w,
    int pin_s,
    int pin_d,
    const double* __restrict__ F,
    double p_val
) {
    int starts[MAX_N];
    int pos = 0;
    for (int t = 0; t < nt; ++t) {
        starts[t] = pos;
        pos += tile_w[t];
    }
    if (pos != n) return 1e300;

    double total_max = 0.0;
    for (int ty = 0; ty < nt; ++ty) {
        const int y0 = starts[ty];
        const int h = tile_w[ty];
        for (int tx = 0; tx < nt; ++tx) {
            const int x0 = starts[tx];
            const int w = tile_w[tx];
            // Check whether this tile touches a pinned central diagonal:
            const bool touches_pin_s = (pin_s != 0) && (y0 + x0 <= n - 1) && (n - 1 <= y0 + x0 + h + w - 2);
            const bool touches_pin_d = (pin_d != 0) && (y0 - x0 - (w - 1) <= 0) && (0 <= y0 - x0 + (h - 1));
            double best_t;
            if (!touches_pin_s && !touches_pin_d) {
                if (h == 2 && w == 2) {
                    best_t = eval_tile_2x2_unpinned(n, y0, x0, F, p_val);
                } else if (h == 1 && w == 2) {
                    best_t = eval_tile_1x2_unpinned(n, y0, x0, F, p_val);
                } else if (h == 2 && w == 1) {
                    best_t = eval_tile_2x1_unpinned(n, y0, x0, F, p_val);
                } else if (h == 1 && w == 1) {
                    best_t = eval_tile_1x1_unpinned(n, y0, x0, F, p_val);
                } else {
                    best_t = eval_tile_general(n, y0, x0, h, w, 0, 0, F, p_val);
                }
            } else {
                best_t = eval_tile_general(n, y0, x0, h, w, pin_s, pin_d, F, p_val);
            }
            if (best_t <= -1e200) return 1e300;
            total_max += best_t;
        }
    }
    return total_max;
}

// Fast in-place lower-triangular Cholesky A = L L^T (row-major [m, ld]).
// Only reads and writes the lower triangle (j <= i). Returns min(diag(L)) or <= 0 on failure.
static double cholesky_inplace_ld(int m, int ld, double* __restrict__ A, double* __restrict__ inv_diag) {
    double lmin = 1e300;
    for (int i = 0; i < m; ++i) {
        double* __restrict__ row_i = A + (size_t)i * ld;
        for (int j = 0; j < i; ++j) {
            const double* __restrict__ row_j = A + (size_t)j * ld;
            double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
            int k = 0;
            for (; k + 3 < j; k += 4) {
                s0 += row_i[k]     * row_j[k];
                s1 += row_i[k + 1] * row_j[k + 1];
                s2 += row_i[k + 2] * row_j[k + 2];
                s3 += row_i[k + 3] * row_j[k + 3];
            }
            double s = (s0 + s1) + (s2 + s3);
            for (; k < j; ++k) s += row_i[k] * row_j[k];
            row_i[j] = (row_i[j] - s) * inv_diag[j];
        }
        double d0 = 0.0, d1 = 0.0, d2 = 0.0, d3 = 0.0;
        int k = 0;
        for (; k + 3 < i; k += 4) {
            d0 += row_i[k]     * row_i[k];
            d1 += row_i[k + 1] * row_i[k + 1];
            d2 += row_i[k + 2] * row_i[k + 2];
            d3 += row_i[k + 3] * row_i[k + 3];
        }
        double diag = row_i[i] - ((d0 + d1) + (d2 + d3));
        for (; k < i; ++k) diag -= row_i[k] * row_i[k];
        if (!(diag > 0.0) || !std::isfinite(diag)) return -1.0;
        double d = std::sqrt(diag);
        row_i[i] = d;
        inv_diag[i] = 1.0 / d;
        if (d < lmin) lmin = d;
    }
    return lmin;
}

// Forward triangular solve L Y = B in-place on Y (shape [m, nrhs] row-major), L is [m, ld] lower-triangular.
static void cholesky_forward_solve_multi(
    int m, int ld, int nrhs,
    const double* __restrict__ L,
    const double* __restrict__ inv_diag,
    double* __restrict__ Y
) {
    for (int i = 0; i < m; ++i) {
        const double* __restrict__ row_i = L + (size_t)i * ld;
        double* __restrict__ yi = Y + (size_t)i * nrhs;
        for (int k = 0; k < i; ++k) {
            const double lik = row_i[k];
            const double* __restrict__ yk = Y + (size_t)k * nrhs;
            for (int r = 0; r < nrhs; ++r) yi[r] -= lik * yk[r];
        }
        const double inv_d = inv_diag[i];
        for (int r = 0; r < nrhs; ++r) yi[r] *= inv_d;
    }
}

// Reusable per-thread workspace for pq_audit_cert_work (zero heap allocs per certificate!).
struct AuditWork {
    std::vector<double> F_buf;
    std::vector<double> a0;
    std::vector<double> mv;
    std::vector<double> M_Ep;
    std::vector<double> M_RC;
    std::vector<double> T_RC;
    std::vector<double> M_RS;
    std::vector<double> M_CS;
    std::vector<double> M_RD;
    std::vector<double> M_CD;
    std::vector<double> B_12;
    std::vector<double> W_T;
    std::vector<double> S_schur;
    std::vector<double> Y_1;
    std::vector<double> B_2;
    std::vector<double> inv_d_B2;

    void ensure(int n, int K, int m1, int nd_k, int ld_m1, int ld_dk) {
        const int ndt = 6 * n - 2;
        const int nrhs = 1 + K;
        if ((int)F_buf.size() < n * n * 10) F_buf.resize((size_t)n * n * 10);
        if ((int)a0.size() < ndt) a0.resize(ndt);
        if ((int)mv.size() < ndt) mv.resize(ndt);
        if ((int)M_Ep.size() < ndt * K) M_Ep.resize((size_t)ndt * K);
        if ((int)M_RC.size() < n * n) M_RC.resize((size_t)n * n);
        if ((int)T_RC.size() < n * n) T_RC.resize((size_t)n * n);
        const int ns_max = 2 * n;
        if ((int)M_RS.size() < ns_max * n) M_RS.resize((size_t)ns_max * n);
        if ((int)M_CS.size() < ns_max * n) M_CS.resize((size_t)ns_max * n);
        if ((int)M_RD.size() < ns_max * n) M_RD.resize((size_t)ns_max * n);
        if ((int)M_CD.size() < ns_max * n) M_CD.resize((size_t)ns_max * n);
        if ((int)B_12.size() < m1 * ld_dk) B_12.resize((size_t)m1 * ld_dk);
        if ((int)W_T.size() < m1 * ld_dk) W_T.resize((size_t)m1 * ld_dk);
        if ((int)S_schur.size() < m1 * ld_m1) S_schur.resize((size_t)m1 * ld_m1);
        if ((int)Y_1.size() < m1 * nrhs) Y_1.resize((size_t)m1 * nrhs);
        if ((int)B_2.size() < nd_k * nrhs) B_2.resize((size_t)nd_k * nrhs);
        if ((int)inv_d_B2.size() < nd_k * nrhs) inv_d_B2.resize((size_t)nd_k * nrhs);
    }
};

// Apply O(n) block-diagonal Helmert transform N_blk^T to input vector v[n] -> out[n - kb].
static inline void helmert_T_vec(
    int kb, const int* __restrict__ H, const double* __restrict__ h_sc,
    const double* __restrict__ v, double* __restrict__ out
) {
    int pos = 0, col = 0;
    for (int b = 0; b < kb; ++b) {
        const int w = H[b];
        if (w > 1) {
            double psum = v[pos];
            for (int t = 1; t < w; ++t) {
                const double vt = v[pos + t];
                out[col++] = h_sc[t] * (psum - (double)t * vt);
                psum += vt;
            }
        }
        pos += w;
    }
}

static int pq_audit_cert_work(
    int n,
    int kr, const int* Hr,
    int kc, const int* Hc,
    int nt, const int* tile_w,
    int pin_s,
    int pin_d,
    const double* __restrict__ F,
    const double* __restrict__ dt,
    double p_val,
    double* bc_out,
    double* lv_out,
    double* qm_out,
    double* lmin_out,
    AuditWork& wk
) {
    if (n < 4 || n > MAX_N || kr <= 0 || kc <= 0 || nt <= 0) return -1;
    if (!(p_val >= 0.0 && p_val <= 1.0) || !std::isfinite(p_val)) return -2;
    if (pin_s < -1 || pin_s > 1 || pin_d < -1 || pin_d > 1) return -3;

    int sum_r = 0, sum_c = 0, sum_t = 0;
    for (int i = 0; i < kr; ++i) { if (Hr[i] <= 0) return -4; sum_r += Hr[i]; }
    for (int j = 0; j < kc; ++j) { if (Hc[j] <= 0) return -5; sum_c += Hc[j]; }
    for (int t = 0; t < nt; ++t) { if (tile_w[t] <= 0 || tile_w[t] > 3) return -6; sum_t += tile_w[t]; }
    if (sum_r != n || sum_c != n || sum_t != n) return -7;

    const int nd = 2 * n - 1;
    const int ndt = 2 * n + 2 * nd;
    const int K = kr + kc;
    const int m_r = n - kr;
    const int m_c = n - kc;
    const int m_rc = m_r + m_c;
    const int nrhs = 1 + K;

    double dt_sum = 0.0;
    for (int i = 0; i < ndt; ++i) {
        if (!std::isfinite(dt[i])) return -8;
        dt_sum += dt[i];
    }

    int s_idx[MAX_ND], d_idx[MAX_ND];
    int s_phys_of[MAX_ND], d_phys_of[MAX_ND];
    int ns_k = 0, nd_k = 0;
    for (int i = 0; i < nd; ++i) {
        if (pin_s != 0 && i == n - 1) {
            s_idx[i] = -1;
        } else {
            s_idx[i] = ns_k;
            s_phys_of[ns_k++] = i;
        }
        if (pin_d != 0 && i == n - 1) {
            d_idx[i] = -1;
        } else {
            d_idx[i] = nd_k;
            d_phys_of[nd_k++] = i;
        }
    }

    // Check D-diagonal positivity early (necessary for SPD of QE):
    double inv_d[MAX_ND];
    double lmin_d = 1e300;
    for (int di = 0; di < nd_k; ++di) {
        const double dv = dt[2 * n + nd + d_phys_of[di]];
        if (!(dv > 0.0) || !std::isfinite(dv)) {
            if (lmin_out) *lmin_out = -1.0;
            return -10;
        }
        const double sd = std::sqrt(dv);
        if (sd < lmin_d) lmin_d = sd;
        inv_d[di] = 1.0 / dv;
    }
    if (!(lmin_d > 1e-6)) {
        if (lmin_out) *lmin_out = lmin_d;
        return -10;
    }

    const int m1 = m_rc + ns_k;
    const int ld_m1 = (m1 + 3) & ~3;
    const int ld_dk = (nd_k + 3) & ~3;
    wk.ensure(n, K, m1, nd_k, ld_m1, ld_dk);

    int r_blk[MAX_N], c_blk[MAX_N];
    double r_invw[MAX_N], c_invw[MAX_N];
    {
        int pos = 0;
        for (int bi = 0; bi < kr; ++bi) {
            const double iw = 1.0 / (double)Hr[bi];
            for (int u = 0; u < Hr[bi]; ++u) { r_blk[pos] = bi; r_invw[pos] = iw; ++pos; }
        }
        pos = 0;
        for (int bj = 0; bj < kc; ++bj) {
            const double iw = 1.0 / (double)Hc[bj];
            for (int u = 0; u < Hc[bj]; ++u) { c_blk[pos] = kr + bj; c_invw[pos] = iw; ++pos; }
        }
    }
    double h_sc[MAX_N];
    h_sc[0] = 0.0;
    for (int t = 1; t < n; ++t) h_sc[t] = 1.0 / std::sqrt((double)t * (t + 1.0));

    double* __restrict__ a0 = wk.a0.data();
    double* __restrict__ M_Ep = wk.M_Ep.data();
    double* __restrict__ M_RC = wk.M_RC.data();
    double* __restrict__ M_RS = wk.M_RS.data();
    double* __restrict__ M_CS = wk.M_CS.data();
    double* __restrict__ M_RD = wk.M_RD.data();
    double* __restrict__ M_CD = wk.M_CD.data();
    double* __restrict__ B_12 = wk.B_12.data();

    std::memset(a0, 0, (size_t)ndt * sizeof(double));
    std::memset(M_Ep, 0, (size_t)ndt * K * sizeof(double));
    std::memset(M_RS, 0, (size_t)ns_k * n * sizeof(double));
    std::memset(M_CS, 0, (size_t)ns_k * n * sizeof(double));
    std::memset(M_RD, 0, (size_t)nd_k * n * sizeof(double));
    std::memset(M_CD, 0, (size_t)nd_k * n * sizeof(double));
    // Zero Q_SD rows of B_12 (rows m_rc..m1-1):
    std::memset(B_12 + (size_t)m_rc * ld_dk, 0, (size_t)ns_k * ld_dk * sizeof(double));

    for (int r = 0; r < n; ++r) M_Ep[(size_t)r * K + r_blk[r]] = dt[r] * r_invw[r];
    for (int c = 0; c < n; ++c) M_Ep[(size_t)(n + c) * K + c_blk[c]] = dt[n + c] * c_invw[c];

    const bool has_pin = (pin_s != 0 || pin_d != 0);
    double* __restrict__ mv = wk.mv.data();
    if (has_pin) {
        std::memset(mv, 0, (size_t)ndt * sizeof(double));
        if (pin_s != 0) mv[2 * n + (n - 1)] += dt[2 * n + (n - 1)] * (double)pin_s;
        if (pin_d != 0) mv[2 * n + nd + (n - 1)] += dt[2 * n + nd + (n - 1)] * (double)pin_d;
    }

    // Single cell pass: validate F finiteness and populate a0, M_Ep, M_RC, M_RS, M_CS, M_RD, M_CD, Q_SD, mv.
    for (int r = 0; r < n; ++r) {
        const int br = r_blk[r];
        const double iwr = r_invw[r];
        double* __restrict__ mrc_r = M_RC + (size_t)r * n;
        double* __restrict__ mep_r = M_Ep + (size_t)r * K;
        double a0_r = 0.0;
        for (int c = 0; c < n; ++c) {
            const double* __restrict__ fc = F + (size_t)(r * n + c) * 10;
            for (int k = 0; k < 10; ++k) {
                if (!std::isfinite(fc[k])) return -9;
            }
            const int bc_col = c_blk[c];
            const double iwc = c_invw[c];
            const int s = r + c;
            const int d = r - c + (n - 1);
            const int is = 2 * n + s;
            const int id = 2 * n + nd + d;

            a0_r += 0.5 * fc[0];
            a0[n + c] += 0.5 * fc[1];
            a0[is] += 0.5 * fc[3];
            a0[id] += 0.5 * fc[6];

            const double m_rc_v = -0.5 * fc[2];
            const double m_rs_v = -0.5 * fc[4];
            const double m_cs_v = -0.5 * fc[5];
            const double m_rd_v = -0.5 * fc[7];
            const double m_cd_v = -0.5 * fc[8];
            const double m_sd_v = -0.5 * fc[9];

            mrc_r[c] = m_rc_v;
            mep_r[bc_col] += m_rc_v * iwc;
            M_Ep[(size_t)(n + c) * K + br] += m_rc_v * iwr;
            M_Ep[(size_t)is * K + br] += m_rs_v * iwr;
            M_Ep[(size_t)is * K + bc_col] += m_cs_v * iwc;
            M_Ep[(size_t)id * K + br] += m_rd_v * iwr;
            M_Ep[(size_t)id * K + bc_col] += m_cd_v * iwc;

            const int si = s_idx[s];
            const int di = d_idx[d];
            if (si >= 0) {
                M_RS[(size_t)si * n + r] = m_rs_v;
                M_CS[(size_t)si * n + c] = m_cs_v;
                if (di >= 0) {
                    B_12[(size_t)(m_rc + si) * ld_dk + di] = m_sd_v;
                }
            }
            if (di >= 0) {
                M_RD[(size_t)di * n + r] = m_rd_v;
                M_CD[(size_t)di * n + c] = m_cd_v;
            }
            if (has_pin) {
                if (pin_s != 0 && s == n - 1) {
                    const double ps = (double)pin_s;
                    mv[r] += m_rs_v * ps;
                    mv[n + c] += m_cs_v * ps;
                    mv[id] += m_sd_v * ps;
                }
                if (pin_d != 0 && d == n - 1) {
                    const double pd = (double)pin_d;
                    mv[r] += m_rd_v * pd;
                    mv[n + c] += m_cd_v * pd;
                    mv[is] += m_sd_v * pd;
                }
            }
        }
        a0[r] = a0_r;
    }

    // Apply pinned shift to a0 -> a_eff (in-place on a0) and compute c_pin:
    double c_pin = 0.0;
    if (has_pin) {
        if (pin_s != 0) {
            const int idx_s = 2 * n + (n - 1);
            const double ps = (double)pin_s;
            c_pin += 2.0 * a0[idx_s] * ps - ps * mv[idx_s];
        }
        if (pin_d != 0) {
            const int idx_d = 2 * n + nd + (n - 1);
            const double pd = (double)pin_d;
            c_pin += 2.0 * a0[idx_d] * pd - pd * mv[idx_d];
        }
        for (int i = 0; i < ndt; ++i) a0[i] -= mv[i];
    }

    // Assemble A_11 (lower triangle in S_schur [m1, ld_m1]):
    double* __restrict__ S_schur = wk.S_schur.data();
    for (int i = 0; i < m1; ++i) {
        std::memset(S_schur + (size_t)i * ld_m1, 0, (size_t)(i + 1) * sizeof(double));
    }

    // 1) Q_RR = N_r^T diag(dt_R) N_r (block-diagonal) and Q_CC = N_c^T diag(dt_C) N_c (block-diagonal):
    auto fill_diag_helmert = [&](int kb, const int* H, const double* dt_blk, int row_off) {
        int pos = 0, col = 0;
        for (int b = 0; b < kb; ++b) {
            const int w = H[b];
            if (w > 1) {
                double psum = dt_blk[pos];
                for (int t = 1; t < w; ++t) {
                    const double vt = dt_blk[pos + t];
                    const double sct = h_sc[t];
                    const int gi = row_off + col + (t - 1);
                    // Diagonal (t, t): sc_t^2 * (sum_{u<t} dt[u] + t^2 * dt[t])
                    S_schur[(size_t)gi * ld_m1 + gi] = (sct * sct) * (psum + (double)t * (double)t * vt);
                    // Off-diagonal (t2 > t, t): sc_{t2} * sc_t * (sum_{u<t} dt[u] - t * dt[t])
                    const double off_base = sct * (psum - (double)t * vt);
                    for (int t2 = t + 1; t2 < w; ++t2) {
                        const int gj = row_off + col + (t2 - 1);
                        S_schur[(size_t)gj * ld_m1 + gi] = h_sc[t2] * off_base;
                    }
                    psum += vt;
                }
                col += (w - 1);
            }
            pos += w;
        }
    };
    fill_diag_helmert(kr, Hr, dt, 0);
    fill_diag_helmert(kc, Hc, dt + n, m_r);

    // 2) Q_CR = (N_r^T M_RC N_c)^T [m_c, m_r] into S_schur[m_r..m_rc-1, 0..m_r-1]:
    if (m_r > 0 && m_c > 0) {
        double* __restrict__ T_RC = wk.T_RC.data();
        // T_RC[r, j] = (M_RC[r, :] * N_c)[j] stored transposed as T_RC[j * n + r] for contiguous col access:
        double tmp_c[MAX_N];
        for (int r = 0; r < n; ++r) {
            helmert_T_vec(kc, Hc, h_sc, M_RC + (size_t)r * n, tmp_c);
            for (int j = 0; j < m_c; ++j) T_RC[(size_t)j * n + r] = tmp_c[j];
        }
        for (int j = 0; j < m_c; ++j) {
            helmert_T_vec(kr, Hr, h_sc, T_RC + (size_t)j * n, S_schur + (size_t)(m_r + j) * ld_m1);
        }
    }

    // 3) Q_SR [ns_k, m_r], Q_SC [ns_k, m_c], and diagonal Q_SS:
    for (int si = 0; si < ns_k; ++si) {
        double* __restrict__ row_s = S_schur + (size_t)(m_rc + si) * ld_m1;
        if (m_r > 0) helmert_T_vec(kr, Hr, h_sc, M_RS + (size_t)si * n, row_s);
        if (m_c > 0) helmert_T_vec(kc, Hc, h_sc, M_CS + (size_t)si * n, row_s + m_r);
        row_s[m_rc + si] = dt[2 * n + s_phys_of[si]];
    }

    // 4) Q_RD [m_r, nd_k] and Q_CD [m_c, nd_k] into B_12[0..m_rc-1, 0..nd_k-1]:
    {
        double tmp_r[MAX_N], tmp_c[MAX_N];
        for (int di = 0; di < nd_k; ++di) {
            if (m_r > 0) {
                helmert_T_vec(kr, Hr, h_sc, M_RD + (size_t)di * n, tmp_r);
                for (int i = 0; i < m_r; ++i) B_12[(size_t)i * ld_dk + di] = tmp_r[i];
            }
            if (m_c > 0) {
                helmert_T_vec(kc, Hc, h_sc, M_CD + (size_t)di * n, tmp_c);
                for (int j = 0; j < m_c; ++j) B_12[(size_t)(m_r + j) * ld_dk + di] = tmp_c[j];
            }
        }
    }

    // Compute exact [nz_lo, nz_hi) column support of each row of B_12, and build W_T = B_12 * diag(inv_d):
    int nz_lo[MAX_M1], nz_hi[MAX_M1];
    double* __restrict__ W_T = wk.W_T.data();
    {
        // Row-Helmert rows:
        int pos = 0, col = 0;
        for (int bi = 0; bi < kr; ++bi) {
            const int w = Hr[bi];
            for (int t = 1; t < w; ++t) {
                // r in [pos, pos+t], c in [0, n-1] => d_phys in [pos, pos + t + n - 1]
                int d0 = pos, d1 = pos + t + n - 1;
                int lo = 0, hi = nd_k;
                while (lo < nd_k && d_phys_of[lo] < d0) ++lo;
                while (hi > lo && d_phys_of[hi - 1] > d1) --hi;
                nz_lo[col] = lo; nz_hi[col] = hi;
                ++col;
            }
            pos += w;
        }
        // Col-Helmert rows:
        pos = 0;
        for (int bj = 0; bj < kc; ++bj) {
            const int w = Hc[bj];
            for (int t = 1; t < w; ++t) {
                // c in [pos, pos+t], r in [0, n-1] => d_phys in [n-1-(pos+t), 2n-2-pos]
                int d0 = (n - 1) - (pos + t), d1 = (2 * n - 2) - pos;
                int lo = 0, hi = nd_k;
                while (lo < nd_k && d_phys_of[lo] < d0) ++lo;
                while (hi > lo && d_phys_of[hi - 1] > d1) --hi;
                nz_lo[col] = lo; nz_hi[col] = hi;
                ++col;
            }
            pos += w;
        }
        // S-diagonal rows:
        for (int si = 0; si < ns_k; ++si) {
            const int sp = s_phys_of[si];
            const int delta = std::abs(sp - (n - 1));
            const int d0 = delta, d1 = 2 * (n - 1) - delta;
            int lo = 0, hi = nd_k;
            while (lo < nd_k && d_phys_of[lo] < d0) ++lo;
            while (hi > lo && d_phys_of[hi - 1] > d1) --hi;
            nz_lo[m_rc + si] = lo; nz_hi[m_rc + si] = hi;
        }
    }

    for (int i = 0; i < m1; ++i) {
        const double* __restrict__ bi = B_12 + (size_t)i * ld_dk;
        double* __restrict__ wi = W_T + (size_t)i * ld_dk;
        const int lo = nz_lo[i], hi = nz_hi[i];
        for (int j = lo; j < hi; ++j) wi[j] = bi[j] * inv_d[j];
    }

    // Form Schur complement S_schur = A_11 - B_12 * W_T^T (lower triangle):
    for (int i = 0; i < m1; ++i) {
        const double* __restrict__ bi = B_12 + (size_t)i * ld_dk;
        double* __restrict__ si_row = S_schur + (size_t)i * ld_m1;
        const int lo_i = nz_lo[i], hi_i = nz_hi[i];
        const bool i_is_s = (i >= m_rc);
        const int i_par = i_is_s ? (s_phys_of[i - m_rc] & 1) : 0;

        for (int k = 0; k <= i; ++k) {
            // Exact parity sparsity on S x S subblock: opposite-parity sum diagonals share ZERO diff diagonals!
            if (i_is_s && k >= m_rc && ((s_phys_of[k - m_rc] & 1) != i_par)) continue;
            const int lo = (lo_i > nz_lo[k]) ? lo_i : nz_lo[k];
            const int hi = (hi_i < nz_hi[k]) ? hi_i : nz_hi[k];
            if (lo >= hi) continue;
            const double* __restrict__ wk_row = W_T + (size_t)k * ld_dk;
            double d0 = 0.0, d1 = 0.0, d2 = 0.0, d3 = 0.0;
            int j = lo;
            for (; j + 3 < hi; j += 4) {
                d0 += bi[j]     * wk_row[j];
                d1 += bi[j + 1] * wk_row[j + 1];
                d2 += bi[j + 2] * wk_row[j + 2];
                d3 += bi[j + 3] * wk_row[j + 3];
            }
            double sum = (d0 + d1) + (d2 + d3);
            for (; j < hi; ++j) sum += bi[j] * wk_row[j];
            si_row[k] -= sum;
        }
    }

    double inv_diag[MAX_M1];
    const double lmin_s = cholesky_inplace_ld(m1, ld_m1, S_schur, inv_diag);
    const double lmin = (lmin_s <= 0.0) ? lmin_s : std::min(lmin_d, lmin_s);
    if (lmin_out) *lmin_out = lmin;
    if (!(lmin > 1e-6)) return -10;

    // Build RHS B_1 [m1, nrhs] (into Y_1) and B_2 [nd_k, nrhs]:
    double* __restrict__ Y_1 = wk.Y_1.data();
    double* __restrict__ B_2 = wk.B_2.data();
    double* __restrict__ inv_d_B2 = wk.inv_d_B2.data();

    // Column 0 of RHS is N_E^T a_eff; columns 1..K are N_E^T M_Ep:
    {
        double tmp_r[MAX_N], tmp_c[MAX_N];
        // col 0 (a_eff):
        if (m_r > 0) {
            helmert_T_vec(kr, Hr, h_sc, a0, tmp_r);
            for (int i = 0; i < m_r; ++i) Y_1[(size_t)i * nrhs + 0] = tmp_r[i];
        }
        if (m_c > 0) {
            helmert_T_vec(kc, Hc, h_sc, a0 + n, tmp_c);
            for (int j = 0; j < m_c; ++j) Y_1[(size_t)(m_r + j) * nrhs + 0] = tmp_c[j];
        }
        // cols 1..K (M_Ep):
        double col_r[MAX_N], col_c[MAX_N];
        for (int k = 0; k < K; ++k) {
            if (m_r > 0) {
                for (int r = 0; r < n; ++r) col_r[r] = M_Ep[(size_t)r * K + k];
                helmert_T_vec(kr, Hr, h_sc, col_r, tmp_r);
                for (int i = 0; i < m_r; ++i) Y_1[(size_t)i * nrhs + (1 + k)] = tmp_r[i];
            }
            if (m_c > 0) {
                for (int c = 0; c < n; ++c) col_c[c] = M_Ep[(size_t)(n + c) * K + k];
                helmert_T_vec(kc, Hc, h_sc, col_c, tmp_c);
                for (int j = 0; j < m_c; ++j) Y_1[(size_t)(m_r + j) * nrhs + (1 + k)] = tmp_c[j];
            }
        }
        // S rows of B_1 (direct copy):
        for (int si = 0; si < ns_k; ++si) {
            const int idx = 2 * n + s_phys_of[si];
            double* __restrict__ yrow = Y_1 + (size_t)(m_rc + si) * nrhs;
            const double* __restrict__ mep_row = M_Ep + (size_t)idx * K;
            yrow[0] = a0[idx];
            for (int k = 0; k < K; ++k) yrow[1 + k] = mep_row[k];
        }
        // D rows of B_2 and inv_d_B2 (direct copy + scale):
        for (int di = 0; di < nd_k; ++di) {
            const int idx = 2 * n + nd + d_phys_of[di];
            const double idv = inv_d[di];
            double* __restrict__ b2r = B_2 + (size_t)di * nrhs;
            double* __restrict__ ib2r = inv_d_B2 + (size_t)di * nrhs;
            const double* __restrict__ mep_row = M_Ep + (size_t)idx * K;
            b2r[0] = a0[idx];
            ib2r[0] = a0[idx] * idv;
            for (int k = 0; k < K; ++k) {
                const double v = mep_row[k];
                b2r[1 + k] = v;
                ib2r[1 + k] = v * idv;
            }
        }
    }

    // RHS_1 = B_1 - B_12 * inv_d_B2 (in-place in Y_1):
    for (int i = 0; i < m1; ++i) {
        const double* __restrict__ bi = B_12 + (size_t)i * ld_dk;
        double* __restrict__ yi = Y_1 + (size_t)i * nrhs;
        const int lo = nz_lo[i], hi = nz_hi[i];
        for (int j = lo; j < hi; ++j) {
            const double bij = bi[j];
            if (bij == 0.0) continue;
            const double* __restrict__ ib2j = inv_d_B2 + (size_t)j * nrhs;
            for (int r = 0; r < nrhs; ++r) yi[r] -= bij * ib2j[r];
        }
    }

    // Single forward solve L_S * Y_1 = RHS_1 (no backward solve needed!):
    cholesky_forward_solve_multi(m1, ld_m1, nrhs, S_schur, inv_diag, Y_1);

    // Exact Gram matrix G[r1, r2] = (Y_1^T Y_1 + B_2^T inv_d_B2)[r1, r2] = B_rhs^T Q_E^{-1} B_rhs:
    // Compute quad_a = G[0, 0], cross[k] = G[1+k, 0], q_term[k1, k2] = G[1+k1, 1+k2]:
    double quad_a = 0.0;
    for (int i = 0; i < m1; ++i) {
        const double y0 = Y_1[(size_t)i * nrhs + 0];
        quad_a += y0 * y0;
    }
    for (int j = 0; j < nd_k; ++j) {
        quad_a += B_2[(size_t)j * nrhs + 0] * inv_d_B2[(size_t)j * nrhs + 0];
    }

    const double u0 = eval_tile_max_exact(n, nt, tile_w, pin_s, pin_d, F, p_val);
    if (!std::isfinite(u0) || u0 > 1e100) return -11;

    // Conservative outward-rounding safety cushion:
    const double mag = std::abs(u0) + std::abs(dt_sum) + std::abs(quad_a) + 1.0;
    const double cushion = std::max(1e-5, 1e-11 * mag / std::max(1e-12, lmin * lmin));
    if (!std::isfinite(cushion) || cushion > 1e-1) return -12;

    *bc_out = u0 + dt_sum + c_pin + quad_a + cushion;

    // Ep^T a_eff in O(n):
    double ep_a[2 * MAX_N];
    for (int k = 0; k < K; ++k) ep_a[k] = 0.0;
    for (int r = 0; r < n; ++r) ep_a[r_blk[r]] += a0[r] * r_invw[r];
    for (int c = 0; c < n; ++c) ep_a[c_blk[c]] += a0[n + c] * c_invw[c];

    for (int k = 0; k < K; ++k) {
        double cross = 0.0;
        for (int i = 0; i < m1; ++i) {
            cross += Y_1[(size_t)i * nrhs + (1 + k)] * Y_1[(size_t)i * nrhs + 0];
        }
        for (int j = 0; j < nd_k; ++j) {
            cross += B_2[(size_t)j * nrhs + (1 + k)] * inv_d_B2[(size_t)j * nrhs + 0];
        }
        lv_out[k] = 2.0 * (ep_a[k] - cross);
    }

    // Ep^T M_Ep in O(n * K):
    double ep_m_ep[2 * MAX_N];
    for (int k1 = 0; k1 < K; ++k1) {
        for (int k2 = 0; k2 <= k1; ++k2) ep_m_ep[k2] = 0.0;
        if (k1 < kr) {
            // Row block k1:
            int pos = 0;
            for (int bi = 0; bi < k1; ++bi) pos += Hr[bi];
            const int w = Hr[k1];
            const double iw = 1.0 / (double)w;
            for (int u = 0; u < w; ++u) {
                const double* mep = M_Ep + (size_t)(pos + u) * K;
                for (int k2 = 0; k2 <= k1; ++k2) ep_m_ep[k2] += mep[k2] * iw;
            }
        } else {
            // Col block k1 - kr:
            int pos = n;
            for (int bj = 0; bj < k1 - kr; ++bj) pos += Hc[bj];
            const int w = Hc[k1 - kr];
            const double iw = 1.0 / (double)w;
            for (int u = 0; u < w; ++u) {
                const double* mep = M_Ep + (size_t)(pos + u) * K;
                for (int k2 = 0; k2 <= k1; ++k2) ep_m_ep[k2] += mep[k2] * iw;
            }
        }
        for (int k2 = 0; k2 <= k1; ++k2) {
            double q_term = 0.0;
            for (int i = 0; i < m1; ++i) {
                q_term += Y_1[(size_t)i * nrhs + (1 + k1)] * Y_1[(size_t)i * nrhs + (1 + k2)];
            }
            for (int j = 0; j < nd_k; ++j) {
                q_term += B_2[(size_t)j * nrhs + (1 + k1)] * inv_d_B2[(size_t)j * nrhs + (1 + k2)];
            }
            const double val = q_term - ep_m_ep[k2];
            qm_out[(size_t)k1 * K + k2] = val;
            qm_out[(size_t)k2 * K + k1] = val;
        }
    }
    return 0;
}

// Reference dense auditor ONLY for built-in pq_self_test() cross-verification!
static int pq_audit_cert_dense_ref(
    int n,
    int kr, const int* Hr,
    int kc, const int* Hc,
    int nt, const int* tile_w,
    int pin_s,
    int pin_d,
    const double* F,
    const double* dt,
    double p_val,
    double* bc_out,
    double* lv_out,
    double* qm_out
) {
    const int nd = 2 * n - 1;
    const int ndt = 2 * n + 2 * nd;
    const int K = kr + kc;
    const int m_rc = 2 * n - K;
    std::vector<int> s_keep, d_keep;
    for (int i = 0; i < nd; ++i) {
        if (!(pin_s != 0 && i == n - 1)) s_keep.push_back(2 * n + i);
        if (!(pin_d != 0 && i == n - 1)) d_keep.push_back(2 * n + nd + i);
    }
    const int m_dim = m_rc + (int)s_keep.size() + (int)d_keep.size();
    std::vector<double> Ep((size_t)ndt * K, 0.0);
    std::vector<double> N_E((size_t)ndt * m_dim, 0.0);
    int pos = 0, col = 0;
    for (int bi = 0; bi < kr; ++bi) {
        int w = Hr[bi];
        for (int u = 0; u < w; ++u) Ep[(size_t)(pos + u) * K + bi] = 1.0 / (double)w;
        for (int t = 1; t < w; ++t) {
            double sc = 1.0 / std::sqrt((double)t * (t + 1.0));
            for (int u = 0; u < t; ++u) N_E[(size_t)(pos + u) * m_dim + col] = sc;
            N_E[(size_t)(pos + t) * m_dim + col] = -t * sc;
            ++col;
        }
        pos += w;
    }
    pos = n;
    for (int bj = 0; bj < kc; ++bj) {
        int w = Hc[bj];
        for (int u = 0; u < w; ++u) Ep[(size_t)(pos + u) * K + (kr + bj)] = 1.0 / (double)w;
        for (int t = 1; t < w; ++t) {
            double sc = 1.0 / std::sqrt((double)t * (t + 1.0));
            for (int u = 0; u < t; ++u) N_E[(size_t)(pos + u) * m_dim + col] = sc;
            N_E[(size_t)(pos + t) * m_dim + col] = -t * sc;
            ++col;
        }
        pos += w;
    }
    for (int idx : s_keep) { N_E[(size_t)idx * m_dim + col] = 1.0; ++col; }
    for (int idx : d_keep) { N_E[(size_t)idx * m_dim + col] = 1.0; ++col; }

    std::vector<double> a0(ndt, 0.0), M((size_t)ndt * ndt, 0.0);
    double dt_sum = 0.0;
    for (int i = 0; i < ndt; ++i) { M[(size_t)i * ndt + i] = dt[i]; dt_sum += dt[i]; }
    for (int r = 0; r < n; ++r) {
        for (int c = 0; c < n; ++c) {
            const double* fc = F + (size_t)(r * n + c) * 10;
            int ir = r, ic = n + c, is = 2 * n + (r + c), id = 2 * n + nd + (r - c + (n - 1));
            a0[ir] += 0.5 * fc[0]; a0[ic] += 0.5 * fc[1]; a0[is] += 0.5 * fc[3]; a0[id] += 0.5 * fc[6];
            auto ss = [&](int a, int b, double v) { M[(size_t)a * ndt + b] = v; M[(size_t)b * ndt + a] = v; };
            ss(ir, ic, -0.5 * fc[2]); ss(ir, is, -0.5 * fc[4]); ss(ic, is, -0.5 * fc[5]);
            ss(ir, id, -0.5 * fc[7]); ss(ic, id, -0.5 * fc[8]); ss(is, id, -0.5 * fc[9]);
        }
    }
    std::vector<double> M_NE((size_t)ndt * m_dim, 0.0), QE((size_t)m_dim * m_dim, 0.0);
    for (int i = 0; i < ndt; ++i)
        for (int j = 0; j < ndt; ++j)
            for (int l = 0; l < m_dim; ++l)
                M_NE[(size_t)i * m_dim + l] += M[(size_t)i * ndt + j] * N_E[(size_t)j * m_dim + l];
    for (int i = 0; i < ndt; ++i)
        for (int a = 0; a < m_dim; ++a)
            for (int b = 0; b <= a; ++b)
                QE[(size_t)a * m_dim + b] += N_E[(size_t)i * m_dim + a] * M_NE[(size_t)i * m_dim + b];
    std::vector<double> inv_d(m_dim);
    double lmin = cholesky_inplace_ld(m_dim, m_dim, QE.data(), inv_d.data());
    if (!(lmin > 1e-6)) return -10;

    std::vector<double> a_eff = a0;
    double c_pin = 0.0;
    if (pin_s != 0 || pin_d != 0) {
        std::vector<double> vp(ndt, 0.0);
        if (pin_s != 0) vp[2 * n + (n - 1)] = (double)pin_s;
        if (pin_d != 0) vp[2 * n + nd + (n - 1)] = (double)pin_d;
        for (int i = 0; i < ndt; ++i) {
            double mv = 0.0;
            if (pin_s != 0) mv += M[(size_t)i * ndt + (2 * n + (n - 1))] * (double)pin_s;
            if (pin_d != 0) mv += M[(size_t)i * ndt + (2 * n + nd + (n - 1))] * (double)pin_d;
            a_eff[i] -= mv;
            c_pin += 2.0 * a0[i] * vp[i] - vp[i] * mv;
        }
    }
    std::vector<double> M_Ep((size_t)ndt * K, 0.0);
    for (int i = 0; i < ndt; ++i)
        for (int j = 0; j < 2 * n; ++j)
            for (int k = 0; k < K; ++k)
                M_Ep[(size_t)i * K + k] += M[(size_t)i * ndt + j] * Ep[(size_t)j * K + k];
    const int nrhs = 1 + K;
    std::vector<double> Y((size_t)m_dim * nrhs, 0.0);
    for (int i = 0; i < ndt; ++i) {
        for (int a = 0; a < m_dim; ++a) {
            double nia = N_E[(size_t)i * m_dim + a];
            if (nia == 0.0) continue;
            Y[(size_t)a * nrhs + 0] += nia * a_eff[i];
            for (int k = 0; k < K; ++k) Y[(size_t)a * nrhs + (1 + k)] += nia * M_Ep[(size_t)i * K + k];
        }
    }
    cholesky_forward_solve_multi(m_dim, m_dim, nrhs, QE.data(), inv_d.data(), Y.data());
    double quad_a = 0.0;
    for (int a = 0; a < m_dim; ++a) quad_a += Y[(size_t)a * nrhs] * Y[(size_t)a * nrhs];
    double u0 = eval_tile_max_exact(n, nt, tile_w, pin_s, pin_d, F, p_val);
    double mag = std::abs(u0) + std::abs(dt_sum) + std::abs(quad_a) + 1.0;
    double cushion = std::max(1e-5, 1e-11 * mag / std::max(1e-12, lmin * lmin));
    *bc_out = u0 + dt_sum + c_pin + quad_a + cushion;
    for (int k = 0; k < K; ++k) {
        double ep_a = 0.0;
        for (int i = 0; i < 2 * n; ++i) ep_a += Ep[(size_t)i * K + k] * a_eff[i];
        double cross = 0.0;
        for (int a = 0; a < m_dim; ++a) cross += Y[(size_t)a * nrhs + (1 + k)] * Y[(size_t)a * nrhs];
        lv_out[k] = 2.0 * (ep_a - cross);
    }
    for (int k1 = 0; k1 < K; ++k1) {
        for (int k2 = 0; k2 <= k1; ++k2) {
            double ep_m_ep = 0.0;
            for (int i = 0; i < 2 * n; ++i) ep_m_ep += Ep[(size_t)i * K + k1] * M_Ep[(size_t)i * K + k2];
            double q_term = 0.0;
            for (int a = 0; a < m_dim; ++a) q_term += Y[(size_t)a * nrhs + (1 + k1)] * Y[(size_t)a * nrhs + (1 + k2)];
            qm_out[(size_t)k1 * K + k2] = q_term - ep_m_ep;
            qm_out[(size_t)k2 * K + k1] = q_term - ep_m_ep;
        }
    }
    return 0;
}

} // namespace

extern "C" {

// Audit a single certificate (F, dt, p) for arbitrary n, partition (Hr, Hc), tile_widths, and optional central pins.
int pq_audit_cert(
    int n,
    int kr, const int* Hr,
    int kc, const int* Hc,
    int nt, const int* tile_w,
    int pin_s,
    int pin_d,
    const double* F,
    const double* dt,
    double p_val,
    double* bc_out,
    double* lv_out,
    double* qm_out,
    double* lmin_out
) {
    AuditWork wk;
    return pq_audit_cert_work(n, kr, Hr, kc, Hc, nt, tile_w, pin_s, pin_d, F, dt, p_val, bc_out, lv_out, qm_out, lmin_out, wk);
}

// Parallel multi-cert audit (FP64 input).
int pq_audit_batch_mt(
    int n_certs,
    int n,
    int kr, const int* Hr,
    int kc, const int* Hc,
    int nt, const int* tile_w,
    int pin_s,
    int pin_d,
    const double* F_all,
    const double* dt_all,
    const double* p_all,
    double* bc_all,
    double* lv_all,
    double* qm_all,
    int n_threads
) {
    if (n_certs <= 0) return 0;
    const int K = kr + kc;
    const int ndt = 6 * n - 2;
    const int nF = n * n * 10;
    int nt_use = std::max(1, std::min(n_threads, n_certs));
    std::vector<int> errs(nt_use, 0);
    std::vector<std::thread> pool;
    pool.reserve(nt_use);
    for (int tid = 0; tid < nt_use; ++tid) {
        pool.emplace_back([&, tid]() {
            AuditWork wk;
            int i0 = (int)((int64_t)tid * n_certs / nt_use);
            int i1 = (int)((int64_t)(tid + 1) * n_certs / nt_use);
            for (int i = i0; i < i1; ++i) {
                double lmin = 0.0;
                int rc = pq_audit_cert_work(
                    n, kr, Hr, kc, Hc, nt, tile_w, pin_s, pin_d,
                    F_all + (size_t)i * nF, dt_all + (size_t)i * ndt, p_all[i],
                    bc_all + i, lv_all + (size_t)i * K, qm_all + (size_t)i * K * K, &lmin, wk
                );
                if (rc != 0) { errs[tid] = rc; return; }
            }
        });
    }
    for (auto& th : pool) th.join();
    for (int e : errs) if (e != 0) return e;
    return 0;
}

// Parallel multi-cert audit (FP32 F input, upcast per-cert in L1/L2 to exact FP64).
int pq_audit_batch_f32_mt(
    int n_certs,
    int n,
    int kr, const int* Hr,
    int kc, const int* Hc,
    int nt, const int* tile_w,
    int pin_s,
    int pin_d,
    const float* F_all_f32,
    const double* dt_all,
    const double* p_all,
    double* bc_all,
    double* lv_all,
    double* qm_all,
    int n_threads
) {
    if (n_certs <= 0) return 0;
    if (n < 4 || n > MAX_N) return -1;
    const int K = kr + kc;
    const int ndt = 6 * n - 2;
    const int nF = n * n * 10;
    int nt_use = std::max(1, std::min(n_threads, n_certs));
    std::vector<int> errs(nt_use, 0);
    std::vector<std::thread> pool;
    pool.reserve(nt_use);
    for (int tid = 0; tid < nt_use; ++tid) {
        pool.emplace_back([&, tid]() {
            AuditWork wk;
            wk.F_buf.resize((size_t)nF);
            int i0 = (int)((int64_t)tid * n_certs / nt_use);
            int i1 = (int)((int64_t)(tid + 1) * n_certs / nt_use);
            for (int i = i0; i < i1; ++i) {
                const float* src = F_all_f32 + (size_t)i * nF;
                double* dst = wk.F_buf.data();
                for (int j = 0; j < nF; ++j) {
                    const double v = (double)src[j];
                    if (!std::isfinite(v)) { errs[tid] = -9; return; }
                    dst[j] = v;
                }
                double lmin = 0.0;
                int rc = pq_audit_cert_work(
                    n, kr, Hr, kc, Hc, nt, tile_w, pin_s, pin_d,
                    dst, dt_all + (size_t)i * ndt, p_all[i],
                    bc_all + i, lv_all + (size_t)i * K, qm_all + (size_t)i * K * K, &lmin, wk
                );
                if (rc != 0) { errs[tid] = rc; return; }
            }
        });
    }
    for (auto& th : pool) th.join();
    for (int e : errs) if (e != 0) return e;
    return 0;
}

// Parallel multi-cert audit (quantized INT16 F with per-cert per-channel FP64 scale [n_certs, 10]).
// Dequantizes F_f64[c, k] = (double)F_i16[c, k] * F_scale[i, k] in exact FP64 before auditing.
int pq_audit_batch_i16_mt(
    int n_certs,
    int n,
    int kr, const int* Hr,
    int kc, const int* Hc,
    int nt, const int* tile_w,
    int pin_s,
    int pin_d,
    const int16_t* F_all_i16,
    const double* F_scale_all,  // [n_certs, 10]
    const double* dt_all,
    const double* p_all,
    double* bc_all,
    double* lv_all,
    double* qm_all,
    int n_threads
) {
    if (n_certs <= 0) return 0;
    if (n < 4 || n > MAX_N) return -1;
    const int K = kr + kc;
    const int ndt = 6 * n - 2;
    const int ncell = n * n;
    const int nF = ncell * 10;
    int nt_use = std::max(1, std::min(n_threads, n_certs));
    std::vector<int> errs(nt_use, 0);
    std::vector<std::thread> pool;
    pool.reserve(nt_use);
    for (int tid = 0; tid < nt_use; ++tid) {
        pool.emplace_back([&, tid]() {
            AuditWork wk;
            wk.F_buf.resize((size_t)nF);
            int i0 = (int)((int64_t)tid * n_certs / nt_use);
            int i1 = (int)((int64_t)(tid + 1) * n_certs / nt_use);
            for (int i = i0; i < i1; ++i) {
                const double* sc = F_scale_all + (size_t)i * 10;
                for (int k = 0; k < 10; ++k) {
                    if (!std::isfinite(sc[k]) || sc[k] < 0.0) { errs[tid] = -9; return; }
                }
                const int16_t* src = F_all_i16 + (size_t)i * nF;
                double* dst = wk.F_buf.data();
                for (int c = 0; c < ncell; ++c) {
                    const int16_t* sr = src + (size_t)c * 10;
                    double* dr = dst + (size_t)c * 10;
                    for (int k = 0; k < 10; ++k) dr[k] = (double)sr[k] * sc[k];
                }
                double lmin = 0.0;
                int rc = pq_audit_cert_work(
                    n, kr, Hr, kc, Hc, nt, tile_w, pin_s, pin_d,
                    dst, dt_all + (size_t)i * ndt, p_all[i],
                    bc_all + i, lv_all + (size_t)i * K, qm_all + (size_t)i * K * K, &lmin, wk
                );
                if (rc != 0) { errs[tid] = rc; return; }
            }
        });
    }
    for (auto& th : pool) th.join();
    for (int e : errs) if (e != 0) return e;
    return 0;
}

} // extern "C"

// Fast multi-threaded exact FP64 orbit sweeper for any K-dim spin table & symmetry group.
// Uses conservative 16-orbit transposed SIMD FP32 screening followed by 100% exact FP64 confirmation!
// Soundness: an orbit is killed ONLY if exact FP64 holds:
//   - SignedMode == false: bc + quad - |lin| < threshold
//   - SignedMode == true : bc + quad + sgn[pi] * lin < threshold (with sgn[pi] in {-1, +1})
// Completeness: FP32 screen margin conservatively exceeds worst-case FP32 error and NaN falls through to FP64.
template <bool SignedMode>
static int64_t pq_sweep_core_mt(
    int n_orbits,
    int K,
    const double* S_orbits,
    uint8_t* alive,
    int n_certs,
    const double* bc_all,
    const double* lv_all,
    const double* qm_all,
    int n_perms,
    const int* perms,
    const int* perm_signs,
    double threshold,
    int n_threads
) {
    if (n_orbits <= 0 || n_certs <= 0 || n_perms <= 0 || K <= 0) return 0;
    if (SignedMode) {
        if (!perm_signs) return -2;
        for (int pi = 0; pi < n_perms; ++pi) {
            if (perm_signs[pi] != 1 && perm_signs[pi] != -1) return -2;
        }
    }
    std::vector<int> live_idx;
    live_idx.reserve(n_orbits);
    double max_abs_s = 1.0;
    for (int i = 0; i < n_orbits; ++i) {
        if (alive[i]) {
            live_idx.push_back(i);
            const double* s = S_orbits + (size_t)i * K;
            for (int a = 0; a < K; ++a) {
                double av = std::abs(s[a]);
                if (av > max_abs_s) max_abs_s = av;
            }
        }
    }
    if (live_idx.empty()) return 0;
    const double max_s2 = max_abs_s * max_abs_s;

    std::vector<int> inv_perms((size_t)n_perms * K, 0);
    for (int pi = 0; pi < n_perms; ++pi) {
        const int* pm = perms + (size_t)pi * K;
        int* ip = inv_perms.data() + (size_t)pi * K;
        std::vector<uint8_t> seen(K, 0);
        for (int i = 0; i < K; ++i) {
            if (pm[i] < 0 || pm[i] >= K || seen[pm[i]]) return -3;
            seen[pm[i]] = 1;
            ip[pm[i]] = i;
        }
    }

    const int P = K * (K + 1) / 2;
    const int CERT_CHUNK = 256;
    const int max_pc = CERT_CHUNK * n_perms;

    // Exact FP64 arrays for confirmation:
    std::vector<double> p_bc((size_t)max_pc);
    std::vector<double> p_lv((size_t)max_pc * K);
    std::vector<double> p_qu((size_t)max_pc * P);
    // Compact contiguous FP32 arrays for 8-orbit transposed SIMD screening:
    // Each permuted cert packs [lv (K floats), qu (P floats)] contiguously!
    const int KP = K + P;
    std::vector<float> f_bc((size_t)max_pc);
    std::vector<float> f_thr((size_t)max_pc);
    std::vector<float> f_coef((size_t)max_pc * KP);

    int64_t total_killed = 0;
    std::vector<int> next_live;
    next_live.reserve(live_idx.size());

    auto exact_check_fp64 = [&](const double* s, const double* sut, int qi) -> bool {
        const double* dlv = p_lv.data() + (size_t)qi * K;
        const double* dqu = p_qu.data() + (size_t)qi * P;
        double lin = 0.0;
        for (int a = 0; a < K; ++a) lin += dlv[a] * s[a];
        double q0 = 0.0, q1 = 0.0, q2 = 0.0, q3 = 0.0;
        int k = 0;
        for (; k + 3 < P; k += 4) {
            q0 += dqu[k]     * sut[k];
            q1 += dqu[k + 1] * sut[k + 1];
            q2 += dqu[k + 2] * sut[k + 2];
            q3 += dqu[k + 3] * sut[k + 3];
        }
        for (; k < P; ++k) q0 += dqu[k] * sut[k];
        if (SignedMode) {
            return (p_bc[qi] + ((q0 + q1) + (q2 + q3)) + lin) < threshold;
        } else {
            return (p_bc[qi] + ((q0 + q1) + (q2 + q3)) - std::abs(lin)) < threshold;
        }
    };

    for (int c0 = 0; c0 < n_certs && !live_idx.empty(); c0 += CERT_CHUNK) {
        const int c1 = std::min(n_certs, c0 + CERT_CHUNK);
        const int n_pcerts = (c1 - c0) * n_perms;
        int pc = 0;
        for (int ci = c0; ci < c1; ++ci) {
            const double bc = bc_all[ci];
            const double* lv = lv_all + (size_t)ci * K;
            const double* qm = qm_all + (size_t)ci * K * K;
            double l1_lv = 0.0, l1_qu = 0.0;
            for (int a = 0; a < K; ++a) l1_lv += std::abs(lv[a]);
            for (int a = 0; a < K; ++a) {
                l1_qu += std::abs(qm[(size_t)a * K + a]);
                for (int b = a + 1; b < K; ++b) {
                    l1_qu += std::abs(qm[(size_t)a * K + b] + qm[(size_t)b * K + a]);
                }
            }
            // Conservative upper bound on FP32 rounding error for this cert across all live orbits:
            const double err_bound = 2e-5 * (std::abs(bc) + l1_lv * max_abs_s + l1_qu * max_s2) + 1e-2;
            const float thr_f = (float)(threshold + err_bound);

            for (int pi = 0; pi < n_perms; ++pi) {
                const int* ip = inv_perms.data() + (size_t)pi * K;
                p_bc[pc] = bc;
                f_bc[pc] = (float)bc;
                f_thr[pc] = thr_f;
                double* dlv = p_lv.data() + (size_t)pc * K;
                float* flv = f_coef.data() + (size_t)pc * KP;
                const double sgn_d = SignedMode ? (double)perm_signs[pi] : 1.0;
                for (int a = 0; a < K; ++a) {
                    const double v = sgn_d * lv[ip[a]];
                    dlv[a] = v;
                    flv[a] = (float)v;
                }
                double* dqu = p_qu.data() + (size_t)pc * P;
                float* fqu = flv + K;
                int u = 0;
                for (int a = 0; a < K; ++a) {
                    const int ia = ip[a];
                    const double vd = qm[(size_t)ia * K + ia];
                    dqu[u] = vd;
                    fqu[u] = (float)vd;
                    ++u;
                    for (int b = a + 1; b < K; ++b) {
                        const int ib = ip[b];
                        const double vo = qm[(size_t)ia * K + ib] + qm[(size_t)ib * K + ia];
                        dqu[u] = vo;
                        fqu[u] = (float)vo;
                        ++u;
                    }
                }
                ++pc;
            }
        }

        const int M = (int)live_idx.size();
        const int nt_use = std::max(1, std::min(n_threads, (M + 63) / 64));
        std::vector<int64_t> thr_killed(nt_use, 0);
        std::atomic<int> next_chunk{0};
        const int ORB_BLOCK = 256;
        std::vector<std::thread> pool;
        pool.reserve(nt_use);

        for (int tid = 0; tid < nt_use; ++tid) {
            pool.emplace_back([&, tid]() {
                std::vector<double> s_ut_buf((size_t)16 * P);
#if defined(__GNUC__) || defined(__clang__)
                // 16 orbits packed as 4 x f4_t per feature k (4 vectors x 4 lanes = 16 orbits).
                // Zero horizontal shuffles, 100% portable SSE2/AVX2/NEON vectorization!
                std::vector<f4_t> fl_v((size_t)K * 4);
                std::vector<f4_t> fq_v((size_t)P * 4);
#else
                std::vector<float> f_soa((size_t)KP * 16);
#endif
                std::vector<float> f_tail((size_t)KP);
                int64_t local_k = 0;

                while (true) {
                    const int j0 = next_chunk.fetch_add(ORB_BLOCK, std::memory_order_relaxed);
                    if (j0 >= M) break;
                    const int j1 = std::min(M, j0 + ORB_BLOCK);

                    int jj = j0;
#if defined(__GNUC__) || defined(__clang__)
                    for (; jj + 15 < j1; jj += 16) {
                        int oi[16];
                        const double* s_ptr[16];
                        alignas(16) float tmp_l[16];
                        for (int m = 0; m < 16; ++m) {
                            oi[m] = live_idx[jj + m];
                            const double* s = S_orbits + (size_t)oi[m] * K;
                            s_ptr[m] = s;
                            double* sut = s_ut_buf.data() + (size_t)m * P;
                            int u = 0;
                            for (int a = 0; a < K; ++a) {
                                const double sa = s[a];
                                sut[u++] = sa * sa;
                                for (int b = a + 1; b < K; ++b) sut[u++] = sa * s[b];
                            }
                        }
                        for (int a = 0; a < K; ++a) {
                            for (int m = 0; m < 16; ++m) tmp_l[m] = (float)s_ptr[m][a];
                            for (int g = 0; g < 4; ++g) {
                                std::memcpy(&fl_v[(size_t)a * 4 + g], tmp_l + g * 4, 16);
                            }
                        }
                        for (int k = 0; k < P; ++k) {
                            for (int m = 0; m < 16; ++m) tmp_l[m] = (float)s_ut_buf[(size_t)m * P + k];
                            for (int g = 0; g < 4; ++g) {
                                std::memcpy(&fq_v[(size_t)k * 4 + g], tmp_l + g * 4, 16);
                            }
                        }

                        const f4_t* __restrict__ flp = fl_v.data();
                        const f4_t* __restrict__ fqp = fq_v.data();
                        unsigned alive_mask = 0xFFFFu;

                        for (int qi = 0; qi < n_pcerts; ++qi) {
                            const f4_t bcq = f4_splat(f_bc[qi]);
                            const f4_t thq = f4_splat(f_thr[qi]);
                            const float* __restrict__ flv = f_coef.data() + (size_t)qi * KP;
                            const float* __restrict__ fqu = flv + K;

                            f4_t l0 = f4_splat(0.0f), l1 = f4_splat(0.0f), l2 = f4_splat(0.0f), l3 = f4_splat(0.0f);
                            for (int a = 0; a < K; ++a) {
                                const f4_t c = f4_splat(flv[a]);
                                const f4_t* __restrict__ r = flp + (size_t)a * 4;
                                l0 += c * r[0]; l1 += c * r[1]; l2 += c * r[2]; l3 += c * r[3];
                            }
                            f4_t q0 = bcq, q1 = bcq, q2 = bcq, q3 = bcq;
                            for (int k = 0; k < P; ++k) {
                                const f4_t c = f4_splat(fqu[k]);
                                const f4_t* __restrict__ r = fqp + (size_t)k * 4;
                                q0 += c * r[0]; q1 += c * r[1]; q2 += c * r[2]; q3 += c * r[3];
                            }
                            // Pure-SIMD hit check (NaN fails >=, producing ~0 = -1 -> enters exact FP64 check):
                            const i4_t h0 = SignedMode ? ~((q0 + l0) >= thq) : ~(((q0 + l0) >= thq) & ((q0 - l0) >= thq));
                            const i4_t h1 = SignedMode ? ~((q1 + l1) >= thq) : ~(((q1 + l1) >= thq) & ((q1 - l1) >= thq));
                            const i4_t h2 = SignedMode ? ~((q2 + l2) >= thq) : ~(((q2 + l2) >= thq) & ((q2 - l2) >= thq));
                            const i4_t h3 = SignedMode ? ~((q3 + l3) >= thq) : ~(((q3 + l3) >= thq) & ((q3 - l3) >= thq));
                            const i4_t any_h = (h0 | h1) | (h2 | h3);
                            if (__builtin_expect((any_h[0] | any_h[1] | any_h[2] | any_h[3]) != 0, 0)) {
                                int32_t hm[16];
                                std::memcpy(hm +  0, &h0, 16); std::memcpy(hm +  4, &h1, 16);
                                std::memcpy(hm +  8, &h2, 16); std::memcpy(hm + 12, &h3, 16);
                                for (int m = 0; m < 16; ++m) {
                                    if (hm[m] != 0 && (alive_mask & (1u << m))) {
                                        if (exact_check_fp64(s_ptr[m], s_ut_buf.data() + (size_t)m * P, qi)) {
                                            alive[oi[m]] = 0;
                                            ++local_k;
                                            alive_mask &= ~(1u << m);
                                        }
                                    }
                                }
                                if (alive_mask == 0u) break;
                            }
                        }
                    }
#endif

                    // Tail orbits (< 16):
                    for (; jj < j1; ++jj) {
                        const int oi = live_idx[jj];
                        const double* s = S_orbits + (size_t)oi * K;
                        double* sut = s_ut_buf.data();
                        float* fs = f_tail.data();
                        float* fut = fs + K;
                        for (int a = 0; a < K; ++a) fs[a] = (float)s[a];
                        int u = 0;
                        for (int a = 0; a < K; ++a) {
                            const double sa = s[a];
                            const double sq = sa * sa;
                            sut[u] = sq; fut[u] = (float)sq; ++u;
                            for (int b = a + 1; b < K; ++b) {
                                const double pr = sa * s[b];
                                sut[u] = pr; fut[u] = (float)pr; ++u;
                            }
                        }
                        for (int qi = 0; qi < n_pcerts; ++qi) {
                            const float* flv = f_coef.data() + (size_t)qi * KP;
                            const float* fqu = flv + K;
                            float lm = 0.0f, qm_v = 0.0f;
                            for (int a = 0; a < K; ++a) lm += flv[a] * fs[a];
                            for (int k = 0; k < P; ++k) qm_v += fqu[k] * fut[k];
                            const float val_f = SignedMode ? (f_bc[qi] + qm_v + lm) : (f_bc[qi] + qm_v - std::abs(lm));
                            if (!(val_f >= f_thr[qi])) {
                                if (exact_check_fp64(s, sut, qi)) {
                                    alive[oi] = 0;
                                    ++local_k;
                                    break;
                                }
                            }
                        }
                    }
                }
                thr_killed[tid] = local_k;
            });
        }
        for (auto& th : pool) th.join();
        int64_t chunk_k = 0;
        for (int64_t k : thr_killed) chunk_k += k;
        total_killed += chunk_k;
        if (chunk_k > 0) {
            next_live.clear();
            for (int oi : live_idx) if (alive[oi]) next_live.push_back(oi);
            live_idx.swap(next_live);
        }
    }
    return total_killed;
}

extern "C" {

int64_t pq_sweep_orbits_mt(
    int n_orbits,
    int K,
    const double* S_orbits,
    uint8_t* alive,
    int n_certs,
    const double* bc_all,
    const double* lv_all,
    const double* qm_all,
    int n_perms,
    const int* perms,
    double threshold,
    int n_threads
) {
    return pq_sweep_core_mt<false>(
        n_orbits, K, S_orbits, alive, n_certs, bc_all, lv_all, qm_all,
        n_perms, perms, nullptr, threshold, n_threads
    );
}

int64_t pq_sweep_signed_mt(
    int n_orbits,
    int K,
    const double* S_orbits,
    uint8_t* alive,
    int n_certs,
    const double* bc_all,
    const double* lv_all,
    const double* qm_all,
    int n_perms,
    const int* perms,
    const int* perm_signs,
    double threshold,
    int n_threads
) {
    return pq_sweep_core_mt<true>(
        n_orbits, K, S_orbits, alive, n_certs, bc_all, lv_all, qm_all,
        n_perms, perms, perm_signs, threshold, n_threads
    );
}

// Built-in self-test:
//   1. Verifies eval_tile_max_exact vs brute-force enumeration on {1,2,3} tiles (unpinned + pinned).
//   2. Verifies fast block-sparse Schur-complement pq_audit_cert vs dense reference on unpinned + pinned boards.
int pq_self_test() {
    auto test_tile_case = [](int n, const std::vector<int>& tw, int pin_s, int pin_d) -> bool {
        std::vector<double> F((size_t)n * n * 10);
        uint64_t st = 0x123456789abcdefULL ^ (uint64_t)(n * 31 + pin_s * 7 + pin_d * 13);
        for (double& v : F) {
            st = st * 6364136223846793005ULL + 1442695040888963407ULL;
            v = ((double)((st >> 33) & 0x7fffffff) / (double)0x7fffffff) - 0.5;
        }
        double p_val = 0.53;
        double fast_u0 = eval_tile_max_exact(n, (int)tw.size(), tw.data(), pin_s, pin_d, F.data(), p_val);

        double M10[16][10], tgt16[16];
        for (int s = 0; s < 16; ++s) {
            double R = (s & 8) ? 1.0 : -1.0, C = (s & 4) ? 1.0 : -1.0;
            double S = (s & 2) ? 1.0 : -1.0, D = (s & 1) ? 1.0 : -1.0;
            M10[s][0]=R; M10[s][1]=C; M10[s][2]=R*C; M10[s][3]=S; M10[s][4]=R*S;
            M10[s][5]=C*S; M10[s][6]=D; M10[s][7]=R*D; M10[s][8]=C*D; M10[s][9]=S*D;
            tgt16[s] = (s == 15) ? p_val : ((s == 0) ? (1.0 - p_val) : 0.0);
        }
        double bf_u0 = 0.0;
        int y0 = 0;
        for (int h : tw) {
            int x0 = 0;
            for (int w : tw) {
                int ns = h + w - 1, nd = h + w - 1;
                int nbits = h + w + ns + nd;
                double best_t = -1e300;
                for (int mask = 0; mask < (1 << nbits); ++mask) {
                    bool ok = true;
                    if (pin_s != 0) {
                        int want = (pin_s > 0) ? 1 : 0;
                        for (int s = 0; s < ns; ++s) {
                            if (y0 + x0 + s == n - 1 && (((mask >> (h + w + s)) & 1) != want)) { ok = false; break; }
                        }
                    }
                    if (!ok) continue;
                    if (pin_d != 0) {
                        int want = (pin_d > 0) ? 1 : 0;
                        for (int d = 0; d < nd; ++d) {
                            int phys_d = (y0 - x0) + d - (w - 1) + (n - 1);
                            if (phys_d == n - 1 && (((mask >> (h + w + ns + d)) & 1) != want)) { ok = false; break; }
                        }
                    }
                    if (!ok) continue;
                    double sum_c = 0.0;
                    for (int i = 0; i < h; ++i) {
                        for (int j = 0; j < w; ++j) {
                            int rb = (mask >> i) & 1;
                            int cb = (mask >> (h + j)) & 1;
                            int sb = (mask >> (h + w + (i + j))) & 1;
                            int db = (mask >> (h + w + ns + (i - j + (w - 1)))) & 1;
                            int st16 = (rb << 3) | (cb << 2) | (sb << 1) | db;
                            const double* fc = F.data() + (size_t)((y0 + i) * n + (x0 + j)) * 10;
                            double dot = 0.0;
                            for (int k = 0; k < 10; ++k) dot += fc[k] * M10[st16][k];
                            sum_c += tgt16[st16] - dot;
                        }
                    }
                    if (sum_c > best_t) best_t = sum_c;
                }
                bf_u0 += best_t;
                x0 += w;
            }
            y0 += h;
        }
        return std::abs(fast_u0 - bf_u0) < 1e-12;
    };

    for (int ps : {-1, 0, 1}) {
        for (int pd : {-1, 0, 1}) {
            if (!test_tile_case(5, {2, 3}, ps, pd)) return -1;
            if (!test_tile_case(6, {2, 2, 2}, ps, pd)) return -2;
            if (!test_tile_case(4, {1, 2, 1}, ps, pd)) return -3;
            if (!test_tile_case(5, {2, 1, 2}, ps, pd)) return -4;
        }
    }

    // Cross-verify fast Schur-complement pq_audit_cert vs dense reference:
    auto test_audit_case = [](int n, const std::vector<int>& Hr, const std::vector<int>& Hc,
                              const std::vector<int>& tw, int pin_s, int pin_d) -> bool {
        const int ndt = 6 * n - 2;
        const int K = (int)(Hr.size() + Hc.size());
        std::vector<double> F((size_t)n * n * 10), dt(ndt);
        uint64_t st = 0xfeedfacecafebeefULL ^ (uint64_t)(n * 97 + pin_s * 11 + pin_d * 23);
        for (double& v : F) {
            st = st * 6364136223846793005ULL + 1442695040888963407ULL;
            v = 0.04 * (((double)((st >> 33) & 0x7fffffff) / (double)0x7fffffff) - 0.5);
        }
        for (double& v : dt) {
            st = st * 6364136223846793005ULL + 1442695040888963407ULL;
            v = 1.6 + 0.2 * ((double)((st >> 33) & 0x7fffffff) / (double)0x7fffffff);
        }
        double p_val = 0.48;
        double bc1 = 0.0, bc2 = 0.0, lmin = 0.0;
        std::vector<double> lv1(K), lv2(K), qm1((size_t)K * K), qm2((size_t)K * K);
        int rc1 = pq_audit_cert(n, (int)Hr.size(), Hr.data(), (int)Hc.size(), Hc.data(),
                                (int)tw.size(), tw.data(), pin_s, pin_d, F.data(), dt.data(), p_val,
                                &bc1, lv1.data(), qm1.data(), &lmin);
        int rc2 = pq_audit_cert_dense_ref(n, (int)Hr.size(), Hr.data(), (int)Hc.size(), Hc.data(),
                                          (int)tw.size(), tw.data(), pin_s, pin_d, F.data(), dt.data(), p_val,
                                          &bc2, lv2.data(), qm2.data());
        if (rc1 != 0 || rc2 != 0) return false;
        if (std::abs(bc1 - bc2) > 1e-11) return false;
        for (int k = 0; k < K; ++k) if (std::abs(lv1[k] - lv2[k]) > 1e-11) return false;
        for (int k = 0; k < K * K; ++k) if (std::abs(qm1[k] - qm2[k]) > 1e-11) return false;
        return true;
    };

    for (int ps : {-1, 0, 1}) {
        for (int pd : {-1, 0, 1}) {
            if (!test_audit_case(5, {2, 3}, {1, 2, 2}, {2, 1, 2}, ps, pd)) return -5;
            if (!test_audit_case(6, {3, 3}, {2, 2, 2}, {2, 2, 2}, ps, pd)) return -6;
            if (!test_audit_case(7, {2, 3, 2}, {3, 1, 3}, {2, 3, 2}, ps, pd)) return -7;
        }
    }

    // Cross-verify SIMD pq_sweep_orbits_mt & pq_sweep_signed_mt (16-lane + scalar tail) vs exact FP64 scalar reference:
    {
        const int M_orb = 37, K_s = 6, C_s = 12, NP_s = 4;
        std::vector<double> S((size_t)M_orb * K_s), bc(C_s), lv((size_t)C_s * K_s), qm((size_t)C_s * K_s * K_s);
        uint64_t st = 0x9e3779b97f4a7c15ULL;
        auto rnd = [&]() -> double {
            st = st * 6364136223846793005ULL + 1442695040888963407ULL;
            return ((double)((st >> 33) & 0x7fffffff) / (double)0x7fffffff) * 2.0 - 1.0;
        };
        for (double& v : S) v = 3.0 * rnd();
        for (int c = 0; c < C_s; ++c) {
            bc[c] = 10.0 + 2.0 * rnd();
            for (int a = 0; a < K_s; ++a) lv[(size_t)c * K_s + a] = 0.7 * rnd();
            for (int a = 0; a < K_s; ++a) {
                for (int b = a; b < K_s; ++b) {
                    double v = (a == b) ? (0.35 + 0.1 * rnd()) : (0.04 * rnd());
                    qm[(size_t)c * K_s * K_s + (size_t)a * K_s + b] = v;
                    qm[(size_t)c * K_s * K_s + (size_t)b * K_s + a] = v;
                }
            }
        }
        const int perms[NP_s * K_s] = {
            0, 1, 2, 3, 4, 5,
            2, 1, 0, 5, 4, 3,
            3, 4, 5, 0, 1, 2,
            5, 4, 3, 2, 1, 0
        };
        const int signs[NP_s] = {+1, -1, +1, -1};
        const double thr = 12.2;

        std::vector<uint8_t> al_abs(M_orb, 1), al_sgn(M_orb, 1);
        int64_t k_abs = pq_sweep_orbits_mt(M_orb, K_s, S.data(), al_abs.data(), C_s, bc.data(), lv.data(), qm.data(), NP_s, perms, thr, 2);
        int64_t k_sgn = pq_sweep_signed_mt(M_orb, K_s, S.data(), al_sgn.data(), C_s, bc.data(), lv.data(), qm.data(), NP_s, perms, signs, thr, 2);
        if (k_abs < 0 || k_sgn < 0) return -8;
        int64_t ref_abs = 0, ref_sgn = 0;
        for (int m = 0; m < M_orb; ++m) {
            bool dead_abs = false, dead_sgn = false;
            for (int c = 0; c < C_s; ++c) {
                for (int pi = 0; pi < NP_s; ++pi) {
                    double sp[6];
                    for (int a = 0; a < K_s; ++a) sp[a] = S[(size_t)m * K_s + perms[pi * K_s + a]];
                    double qv = 0.0, lv_v = 0.0;
                    for (int a = 0; a < K_s; ++a) {
                        lv_v += lv[(size_t)c * K_s + a] * sp[a];
                        for (int b = 0; b < K_s; ++b) qv += qm[(size_t)c * K_s * K_s + (size_t)a * K_s + b] * sp[a] * sp[b];
                    }
                    if (bc[c] + qv - std::abs(lv_v) < thr) dead_abs = true;
                    if (bc[c] + qv + (double)signs[pi] * lv_v < thr) dead_sgn = true;
                }
            }
            if (dead_abs) ++ref_abs;
            if (dead_sgn) ++ref_sgn;
            if ((al_abs[m] == 0) != dead_abs) return -9;
            if ((al_sgn[m] == 0) != dead_sgn) return -10;
        }
        if (k_abs != ref_abs || k_sgn != ref_sgn) return -11;
    }
    return 0;
}

} // extern "C"
