/*
 * Minimal-TCB Zero-Trust Pure-CPU C++ Auditor & Sweeper for Arbitrary-n Peaceable Queens
 * (supports any 4 <= n <= 64, any block partition (Hr, Hc), any palindromic tile widths w_t in {1,2,3},
 *  and optional central diagonal pinning S_{n-1} = pin_s, D_{n-1} = pin_d in {-1, 0, +1}).
 *
 * Compile:
 *   g++ -O3 -std=c++17 -Wall -Wextra -Werror -fPIC -shared -pthread \
 *       pq_verify.cpp -o libpq_verify.so
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

namespace {

constexpr int MAX_N = 64;
constexpr int MAX_NDT = 6 * MAX_N;

// Exact parity-factored tiled max over {1,2,3} x {1,2,3} tiles.
// STATES16 index: st = rb*8 + cb*4 + sb*2 + db, where bit 0 => -1.0, bit 1 => +1.0.
// Matches M10 = [R, C, R*C, S, R*S, C*S, D, R*D, C*D, S*D].
static double eval_tile_max_exact(
    int n,
    int nt,
    const int* tile_w,
    int pin_s, // pins phys_s = r + c == n - 1
    int pin_d, // pins phys_d = r - c + (n - 1) == n - 1  (i.e. r == c)
    const double* F, // [n*n, 10]
    double p_val
) {
    // Precompute M10[16][10]:
    double M10[16][10];
    double tgt16[16];
    for (int st = 0; st < 16; ++st) {
        double R = (st & 8) ? 1.0 : -1.0;
        double C = (st & 4) ? 1.0 : -1.0;
        double S = (st & 2) ? 1.0 : -1.0;
        double D = (st & 1) ? 1.0 : -1.0;
        M10[st][0] = R;     M10[st][1] = C;     M10[st][2] = R * C;
        M10[st][3] = S;     M10[st][4] = R * S; M10[st][5] = C * S;
        M10[st][6] = D;     M10[st][7] = R * D; M10[st][8] = C * D;
        M10[st][9] = S * D;
        tgt16[st] = (st == 15) ? p_val : ((st == 0) ? (1.0 - p_val) : 0.0);
    }

    // Precompute cell scores Z[n*n][16]:
    std::vector<double> Z((size_t)n * n * 16);
    for (int c = 0; c < n * n; ++c) {
        const double* fc = F + (size_t)c * 10;
        double* zc = Z.data() + (size_t)c * 16;
        for (int st = 0; st < 16; ++st) {
            double dot = 0.0;
            for (int k = 0; k < 10; ++k) dot += fc[k] * M10[st][k];
            zc[st] = tgt16[st] - dot;
        }
    }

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
            const int ns = h + w - 1;
            const int nd = h + w - 1;
            const int n_rc = 1 << (h + w);

            int s_lists[2][4] = {};
            int n_sls[2] = {0, 0};
            int d_lists[2][4] = {};
            int n_dls[2] = {0, 0};
            for (int par = 0; par < 2; ++par) {
                for (int s = par; s < ns; s += 2) s_lists[par][n_sls[par]++] = s;
                // Local d = (i - j) + (w - 1) in 0..h+w-2 so phys_d = (y0+i) - (x0+j) + (n-1) = (y0-x0) + d - (w-1) + (n-1)
                for (int d = 0; d < nd; ++d) {
                    if (((d - (w - 1)) & 1) == par) d_lists[par][n_dls[par]++] = d;
                }
            }

            double best_rc = -1e300;
            for (int rc = 0; rc < n_rc; ++rc) {
                double rc_val = 0.0;
                bool rc_ok = true;
                for (int par = 0; par < 2; ++par) {
                    int n_sl = n_sls[par];
                    int n_dl = n_dls[par];
                    if (n_sl == 0 || n_dl == 0) continue;
                    int n_sm = 1 << n_sl;
                    double best_sm = -1e300;
                    for (int sm = 0; sm < n_sm; ++sm) {
                        bool ok_pin_s = true;
                        if (pin_s != 0) {
                            for (int k = 0; k < n_sl; ++k) {
                                int phys_s = (y0 + x0) + s_lists[par][k];
                                if (phys_s == n - 1) {
                                    int want = (pin_s > 0) ? 1 : 0;
                                    if (((sm >> k) & 1) != want) { ok_pin_s = false; break; }
                                }
                            }
                        }
                        if (!ok_pin_s) continue;

                        double acc_d = 0.0;
                        for (int dl_i = 0; dl_i < n_dl; ++dl_i) {
                            int d = d_lists[par][dl_i];
                            int phys_d = (y0 - x0) + d - (w - 1) + (n - 1);
                            double e0 = 0.0, e1 = 0.0;
                            bool has_c = false;
                            for (int i = 0; i < h; ++i) {
                                int j = i - (d - (w - 1));
                                if (j >= 0 && j < w) {
                                    has_c = true;
                                    int rb = (rc >> i) & 1;
                                    int cb = (rc >> (h + j)) & 1;
                                    int sk = ((i + j) - par) >> 1;
                                    int sb = (sm >> sk) & 1;
                                    int cell = (y0 + i) * n + (x0 + j);
                                    const double* zc = Z.data() + (size_t)cell * 16;
                                    int base_st = (rb << 3) | (cb << 2) | (sb << 1);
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
            if (best_rc <= -1e200) return 1e300;
            total_max += best_rc;
        }
    }
    return total_max;
}

// Strict in-place lower-triangular Cholesky A = L L^T (row-major [m, m]). Returns min diag or <= 0 on failure.
static double cholesky_inplace(int m, double* A) {
    double lmin = 1e300;
    for (int i = 0; i < m; ++i) {
        double* row_i = A + (size_t)i * m;
        for (int j = 0; j <= i; ++j) {
            const double* row_j = A + (size_t)j * m;
            double s = row_i[j];
            for (int k = 0; k < j; ++k) s -= row_i[k] * row_j[k];
            if (i == j) {
                if (!(s > 0.0) || !std::isfinite(s)) return -1.0;
                double d = std::sqrt(s);
                row_i[j] = d;
                if (d < lmin) lmin = d;
            } else {
                row_i[j] = s / row_j[j];
            }
        }
        for (int j = i + 1; j < m; ++j) row_i[j] = 0.0;
    }
    return lmin;
}

// Solve L L^T X = B in-place on X (copied from B), where L is [m, m] lower-triangular and B is [m, nrhs] row-major.
static void cholesky_solve_multi(int m, int nrhs, const double* L, double* X) {
    // Forward solve L Y = B:
    for (int i = 0; i < m; ++i) {
        const double* row_i = L + (size_t)i * m;
        double* xi = X + (size_t)i * nrhs;
        for (int k = 0; k < i; ++k) {
            double lik = row_i[k];
            const double* xk = X + (size_t)k * nrhs;
            for (int r = 0; r < nrhs; ++r) xi[r] -= lik * xk[r];
        }
        double inv_d = 1.0 / row_i[i];
        for (int r = 0; r < nrhs; ++r) xi[r] *= inv_d;
    }
    // Backward solve L^T X = Y:
    for (int i = m - 1; i >= 0; --i) {
        double* xi = X + (size_t)i * nrhs;
        for (int k = i + 1; k < m; ++k) {
            double lki = L[(size_t)k * m + i];
            const double* xk = X + (size_t)k * nrhs;
            for (int r = 0; r < nrhs; ++r) xi[r] -= lki * xk[r];
        }
        double inv_d = 1.0 / L[(size_t)i * m + i];
        for (int r = 0; r < nrhs; ++r) xi[r] *= inv_d;
    }
}

} // namespace

extern "C" {

// Audit a single certificate (F, dt, p) for arbitrary n, partition (Hr, Hc), tile_widths, and optional central pins.
// Writes bc_out[1], lv_out[kr+kc], qm_out[(kr+kc)*(kr+kc)], lmin_out[1].
// Returns 0 on success, negative error code on invalid/non-PSD certificate.
int pq_audit_cert(
    int n,
    int kr, const int* Hr,
    int kc, const int* Hc,
    int nt, const int* tile_w,
    int pin_s,
    int pin_d,
    const double* F,    // [n*n*10]
    const double* dt,   // [6*n - 2]
    double p_val,
    double* bc_out,
    double* lv_out,
    double* qm_out,
    double* lmin_out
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
    const int m_rc = 2 * n - K;

    std::vector<int> s_keep, d_keep;
    s_keep.reserve(nd); d_keep.reserve(nd);
    for (int i = 0; i < nd; ++i) {
        if (!(pin_s != 0 && i == n - 1)) s_keep.push_back(2 * n + i);
        if (!(pin_d != 0 && i == n - 1)) d_keep.push_back(2 * n + nd + i);
    }
    const int m_dim = m_rc + (int)s_keep.size() + (int)d_keep.size();

    // Build Ep[ndt, K] and N_rc[2n, m_rc]:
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

    // Build a0[ndt] and symmetric M[ndt, ndt]:
    std::vector<double> a0(ndt, 0.0);
    std::vector<double> M((size_t)ndt * ndt, 0.0);
    double dt_sum = 0.0;
    for (int i = 0; i < ndt; ++i) {
        if (!std::isfinite(dt[i])) return -8;
        M[(size_t)i * ndt + i] = dt[i];
        dt_sum += dt[i];
    }
    for (int r = 0; r < n; ++r) {
        for (int c = 0; c < n; ++c) {
            const double* fc = F + (size_t)(r * n + c) * 10;
            for (int k = 0; k < 10; ++k) if (!std::isfinite(fc[k])) return -9;
            int ir = r;
            int ic = n + c;
            int is = 2 * n + (r + c);
            int id = 2 * n + nd + (r - c + (n - 1));
            a0[ir] += 0.5 * fc[0];
            a0[ic] += 0.5 * fc[1];
            a0[is] += 0.5 * fc[3];
            a0[id] += 0.5 * fc[6];
            auto set_sym = [&](int a, int b, double v) {
                M[(size_t)a * ndt + b] = v;
                M[(size_t)b * ndt + a] = v;
            };
            set_sym(ir, ic, -0.5 * fc[2]);
            set_sym(ir, is, -0.5 * fc[4]);
            set_sym(ic, is, -0.5 * fc[5]);
            set_sym(ir, id, -0.5 * fc[7]);
            set_sym(ic, id, -0.5 * fc[8]);
            set_sym(is, id, -0.5 * fc[9]);
        }
    }

    // Build QE = N_E^T M N_E via tmp = M N_E [ndt, m_dim]:
    std::vector<double> M_NE((size_t)ndt * m_dim, 0.0);
    for (int i = 0; i < ndt; ++i) {
        const double* Mi = M.data() + (size_t)i * ndt;
        double* out_i = M_NE.data() + (size_t)i * m_dim;
        for (int j = 0; j < ndt; ++j) {
            double mij = Mi[j];
            if (mij == 0.0) continue;
            const double* Nj = N_E.data() + (size_t)j * m_dim;
            for (int l = 0; l < m_dim; ++l) out_i[l] += mij * Nj[l];
        }
    }
    std::vector<double> QE((size_t)m_dim * m_dim, 0.0);
    for (int i = 0; i < ndt; ++i) {
        const double* Ni = N_E.data() + (size_t)i * m_dim;
        const double* Mi = M_NE.data() + (size_t)i * m_dim;
        for (int a = 0; a < m_dim; ++a) {
            double nia = Ni[a];
            if (nia == 0.0) continue;
            double* qa = QE.data() + (size_t)a * m_dim;
            for (int b = 0; b <= a; ++b) qa[b] += nia * Mi[b];
        }
    }
    for (int a = 0; a < m_dim; ++a) {
        for (int b = 0; b < a; ++b) QE[(size_t)b * m_dim + a] = QE[(size_t)a * m_dim + b];
    }

    double lmin = cholesky_inplace(m_dim, QE.data());
    if (lmin_out) *lmin_out = lmin;
    if (!(lmin > 1e-6)) return -10;

    // Pinned shift v_pin:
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

    // M_Ep [ndt, K]:
    std::vector<double> M_Ep((size_t)ndt * K, 0.0);
    for (int i = 0; i < ndt; ++i) {
        const double* Mi = M.data() + (size_t)i * ndt;
        double* out_i = M_Ep.data() + (size_t)i * K;
        for (int j = 0; j < 2 * n; ++j) {
            double mij = Mi[j];
            if (mij == 0.0) continue;
            const double* ej = Ep.data() + (size_t)j * K;
            for (int k = 0; k < K; ++k) out_i[k] += mij * ej[k];
        }
    }

    // RHS = N_E^T [a_eff, M_Ep] of shape [m_dim, 1 + K]:
    const int nrhs = 1 + K;
    std::vector<double> B_rhs((size_t)m_dim * nrhs, 0.0);
    for (int i = 0; i < ndt; ++i) {
        const double* Ni = N_E.data() + (size_t)i * m_dim;
        double ai = a_eff[i];
        const double* mei = M_Ep.data() + (size_t)i * K;
        for (int a = 0; a < m_dim; ++a) {
            double nia = Ni[a];
            if (nia == 0.0) continue;
            double* br = B_rhs.data() + (size_t)a * nrhs;
            br[0] += nia * ai;
            for (int k = 0; k < K; ++k) br[1 + k] += nia * mei[k];
        }
    }
    std::vector<double> X_sol = B_rhs;
    cholesky_solve_multi(m_dim, nrhs, QE.data(), X_sol.data());

    double quad_a = 0.0;
    for (int a = 0; a < m_dim; ++a) quad_a += B_rhs[(size_t)a * nrhs + 0] * X_sol[(size_t)a * nrhs + 0];

    double u0 = eval_tile_max_exact(n, nt, tile_w, pin_s, pin_d, F, p_val);
    if (!std::isfinite(u0) || u0 > 1e100) return -11;

    // Conservative outward-rounding safety cushion: max(1e-5, 1e-10 * (|u0| + |dt_sum| + |quad_a|) / (lmin*lmin)):
    double mag = std::abs(u0) + std::abs(dt_sum) + std::abs(quad_a) + 1.0;
    double cushion = std::max(1e-5, 1e-11 * mag / std::max(1e-12, lmin * lmin));
    if (!std::isfinite(cushion) || cushion > 1e-1) return -12;

    *bc_out = u0 + dt_sum + c_pin + quad_a + cushion;

    for (int k = 0; k < K; ++k) {
        double ep_a = 0.0;
        for (int i = 0; i < 2 * n; ++i) ep_a += Ep[(size_t)i * K + k] * a_eff[i];
        double cross = 0.0;
        for (int a = 0; a < m_dim; ++a) cross += B_rhs[(size_t)a * nrhs + (1 + k)] * X_sol[(size_t)a * nrhs + 0];
        lv_out[k] = 2.0 * (ep_a - cross);
    }

    for (int k1 = 0; k1 < K; ++k1) {
        for (int k2 = 0; k2 <= k1; ++k2) {
            double ep_m_ep = 0.0;
            for (int i = 0; i < 2 * n; ++i) ep_m_ep += Ep[(size_t)i * K + k1] * M_Ep[(size_t)i * K + k2];
            double q_term = 0.0;
            for (int a = 0; a < m_dim; ++a) q_term += B_rhs[(size_t)a * nrhs + (1 + k1)] * X_sol[(size_t)a * nrhs + (1 + k2)];
            double val = q_term - ep_m_ep;
            qm_out[(size_t)k1 * K + k2] = val;
            qm_out[(size_t)k2 * K + k1] = val;
        }
    }
    return 0;
}

// Parallel multi-cert audit for a uniform shape (Hr, Hc, pin_s, pin_d). Returns 0 if all succeed, else first error.
int pq_audit_batch_mt(
    int n_certs,
    int n,
    int kr, const int* Hr,
    int kc, const int* Hc,
    int nt, const int* tile_w,
    int pin_s,
    int pin_d,
    const double* F_all,   // [n_certs, n*n*10]
    const double* dt_all,  // [n_certs, 6*n - 2]
    const double* p_all,   // [n_certs]
    double* bc_all,        // [n_certs]
    double* lv_all,        // [n_certs, K]
    double* qm_all,        // [n_certs, K*K]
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
            int i0 = (int)((int64_t)tid * n_certs / nt_use);
            int i1 = (int)((int64_t)(tid + 1) * n_certs / nt_use);
            for (int i = i0; i < i1; ++i) {
                double lmin = 0.0;
                int rc = pq_audit_cert(
                    n, kr, Hr, kc, Hc, nt, tile_w, pin_s, pin_d,
                    F_all + (size_t)i * nF, dt_all + (size_t)i * ndt, p_all[i],
                    bc_all + i, lv_all + (size_t)i * K, qm_all + (size_t)i * K * K, &lmin
                );
                if (rc != 0) { errs[tid] = rc; return; }
            }
        });
    }
    for (auto& th : pool) th.join();
    for (int e : errs) if (e != 0) return e;
    return 0;
}

// Fast multi-threaded L2-cache-tiled exact FP64 orbit sweeper for any K-dim spin table & symmetry group.
// Updates alive[n_orbits] (1 -> 0 when killed by any cert under any perm + color-flip).
// Returns total orbits killed in this call.
int64_t pq_sweep_orbits_mt(
    int n_orbits,
    int K,
    const double* S_orbits,  // [n_orbits, K]
    uint8_t* alive,          // [n_orbits]
    int n_certs,
    const double* bc_all,    // [n_certs]
    const double* lv_all,    // [n_certs, K]
    const double* qm_all,    // [n_certs, K*K]
    int n_perms,
    const int* perms,        // [n_perms, K]
    double threshold,
    int n_threads
) {
    if (n_orbits <= 0 || n_certs <= 0 || n_perms <= 0 || K <= 0) return 0;
    std::vector<int> live_idx;
    live_idx.reserve(n_orbits);
    for (int i = 0; i < n_orbits; ++i) if (alive[i]) live_idx.push_back(i);
    if (live_idx.empty()) return 0;

    // Precompute inverse permutations ip[pi * K + a] so lv_p[a] = lv[ip[a]], qm_p[a,b] = qm[ip[a], ip[b]]:
    std::vector<int> inv_perms((size_t)n_perms * K, 0);
    for (int pi = 0; pi < n_perms; ++pi) {
        const int* pm = perms + (size_t)pi * K;
        int* ip = inv_perms.data() + (size_t)pi * K;
        for (int i = 0; i < K; ++i) ip[pm[i]] = i;
    }

    const int P = K * (K + 1) / 2;  // packed upper-triangular dimension (36 for H4, 55 for H5)
    const int CERT_CHUNK = 256;     // 256 * 8 = 2048 permuted certs -> ~1 MB L2/L3 cache resident!
    std::vector<double> p_bc((size_t)CERT_CHUNK * n_perms);
    std::vector<double> p_lv((size_t)CERT_CHUNK * n_perms * K);
    std::vector<double> p_qu((size_t)CERT_CHUNK * n_perms * P);

    int64_t total_killed = 0;
    std::vector<int> next_live;
    next_live.reserve(live_idx.size());

    for (int c0 = 0; c0 < n_certs && !live_idx.empty(); c0 += CERT_CHUNK) {
        const int c1 = std::min(n_certs, c0 + CERT_CHUNK);
        const int n_pcerts = (c1 - c0) * n_perms;
        int pc = 0;
        for (int ci = c0; ci < c1; ++ci) {
            const double bc = bc_all[ci];
            const double* lv = lv_all + (size_t)ci * K;
            const double* qm = qm_all + (size_t)ci * K * K;
            for (int pi = 0; pi < n_perms; ++pi) {
                const int* ip = inv_perms.data() + (size_t)pi * K;
                p_bc[pc] = bc;
                double* dlv = p_lv.data() + (size_t)pc * K;
                for (int a = 0; a < K; ++a) dlv[a] = lv[ip[a]];
                double* dqu = p_qu.data() + (size_t)pc * P;
                int u = 0;
                for (int a = 0; a < K; ++a) {
                    int ia = ip[a];
                    dqu[u++] = qm[(size_t)ia * K + ia];
                    for (int b = a + 1; b < K; ++b) {
                        int ib = ip[b];
                        dqu[u++] = qm[(size_t)ia * K + ib] + qm[(size_t)ib * K + ia];
                    }
                }
                ++pc;
            }
        }

        const int M = (int)live_idx.size();
        const int nt_use = std::max(1, std::min(n_threads, (M + 63) / 64));
        std::vector<int64_t> thr_killed(nt_use, 0);
        std::vector<std::thread> pool;
        pool.reserve(nt_use);

        for (int tid = 0; tid < nt_use; ++tid) {
            pool.emplace_back([&, tid]() {
                int j0 = (int)((int64_t)tid * M / nt_use);
                int j1 = (int)((int64_t)(tid + 1) * M / nt_use);
                std::vector<double> s_ut(P);
                int64_t local_k = 0;
                for (int jj = j0; jj < j1; ++jj) {
                    const int oi = live_idx[jj];
                    const double* s = S_orbits + (size_t)oi * K;
                    int u = 0;
                    for (int a = 0; a < K; ++a) {
                        double sa = s[a];
                        s_ut[u++] = sa * sa;
                        for (int b = a + 1; b < K; ++b) s_ut[u++] = sa * s[b];
                    }
                    const double* sut_p = s_ut.data();
                    bool dead = false;
                    for (int qi = 0; qi < n_pcerts; ++qi) {
                        const double* dlv = p_lv.data() + (size_t)qi * K;
                        const double* dqu = p_qu.data() + (size_t)qi * P;
                        double l0 = 0.0, l1 = 0.0;
                        int a = 0;
                        for (; a + 1 < K; a += 2) {
                            l0 += dlv[a] * s[a];
                            l1 += dlv[a + 1] * s[a + 1];
                        }
                        if (a < K) l0 += dlv[a] * s[a];
                        double lin = l0 + l1;
                        double q0 = 0.0, q1 = 0.0, q2 = 0.0, q3 = 0.0;
                        int k = 0;
                        for (; k + 3 < P; k += 4) {
                            q0 += dqu[k]     * sut_p[k];
                            q1 += dqu[k + 1] * sut_p[k + 1];
                            q2 += dqu[k + 2] * sut_p[k + 2];
                            q3 += dqu[k + 3] * sut_p[k + 3];
                        }
                        for (; k < P; ++k) q0 += dqu[k] * sut_p[k];
                        double quad = (q0 + q1) + (q2 + q3);
                        if (p_bc[qi] + quad - std::abs(lin) < threshold) {
                            dead = true;
                            break;
                        }
                    }
                    if (dead) {
                        alive[oi] = 0;
                        ++local_k;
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

// Built-in self-test: verifies eval_tile_max_exact vs brute-force enumeration on 2x2, 2x3, 3x3 tiles (unpinned + pinned).
int pq_self_test() {
    // Test n=5 with tile_w=(2, 3) (contains 2x2, 2x3, 3x2, 3x3 tiles!) and n=6 with (2,2,2):
    auto test_case = [](int n, const std::vector<int>& tw, int pin_s, int pin_d) -> bool {
        std::vector<double> F((size_t)n * n * 10);
        uint64_t st = 0x123456789abcdefULL ^ (uint64_t)(n * 31 + pin_s * 7 + pin_d * 13);
        for (double& v : F) {
            st = st * 6364136223846793005ULL + 1442695040888963407ULL;
            v = ((double)((st >> 33) & 0x7fffffff) / (double)0x7fffffff) - 0.5;
        }
        double p_val = 0.53;
        double fast_u0 = eval_tile_max_exact(n, (int)tw.size(), tw.data(), pin_s, pin_d, F.data(), p_val);

        // Independent brute-force per tile:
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
        return std::abs(fast_u0 - bf_u0) < 1e-10;
    };

    for (int ps : {-1, 0, 1}) {
        for (int pd : {-1, 0, 1}) {
            if (!test_case(5, {2, 3}, ps, pd)) return -1;
            if (!test_case(6, {2, 2, 2}, ps, pd)) return -2;
            if (!test_case(4, {1, 2, 1}, ps, pd)) return -3;
        }
    }
    return 0;
}

} // extern "C"
