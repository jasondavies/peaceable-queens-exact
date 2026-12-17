/*
 * Zero-Trust Exact Integer Weighted-Flow + Picard-Queyranne Residual-Group
 * Verifier & Branch-and-Bound Solver for Peaceable Queens (a(49) = 349, T = 350).
 *
 * SECURITY & SOUNDNESS GUARANTEES:
 *   1. Pure 64-bit exact integer arithmetic (int64_t). ZERO floating point in verifier.
 *   2. Independent flow-feasibility verification after Dinic's max-flow:
 *      checks 0 <= f(e) <= cap(e) on every original arc, exact zero divergence
 *      at every internal vertex, div[S] == flow_val, div[T] == -flow_val.
 *      By weak duality, ANY feasible flow certifies:
 *          p*|W| + q*|B| <= total - flow_val =: score
 *      for EVERY non-attacking placement (W, B) compatible with (rows, cols).
 *   3. Exact Picard-Queyranne residual-group theorem when slack = score - T*(p+q) >= 0:
 *      Any legal (W0, B0) with |W0| >= T and |B0| >= T trims to a legal (W, B)
 *      with |W| = |B| = T, whose closure S satisfies:
 *          sum_{u in S, v not in S} r_f(u, v) = score - T*(p+q) = slack.
 *      Hence NO residual edge with r_f(u, v) > slack can cross (S, V \ S).
 *      Therefore source_shore <= S, sink_shore <= V \ S, and every SCC C of
 *      H = {(u, v) : r_f(u, v) > slack} lies wholly in S or wholly in V \ S.
 *      We verify exhaustively (with bitmask attack detection and exact count
 *      bounds) that NO choice of SCC orientations yields a non-attacking (T, T)
 *      placement. If the search hits any resource cap, it conservatively
 *      returns 0 (NOT excluded).
 *   4. Independent tree verifier `exact_verify_tree()` replays every split and
 *      leaf from scratch on the exact block-count partition (Hr, Hc, u_r, u_c).
 *   5. Built-in `exact_self_test()` validates known legal boards (n=25 T=91 and
 *      n=49 T=349 MUST NOT be excluded), known barrier boards (n=49 T=350 MUST
 *      be excluded by residual groups), and rejects invalid inputs.
 *
 * Compile:
 *   g++ -O3 -std=c++17 -Wall -Wextra -Werror -fPIC -shared \
 *       kerE_exact_flow.cpp -o libkerE_exact_flow.so
 */

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <vector>

namespace {

constexpr int MAX_N = 64;
constexpr int64_t INF_CAP_LIMIT = (1LL << 58);

// Flat forward-star Dinic network (zero per-vertex heap allocations!).
// Edge pairs are stored consecutively: edge 2*k (forward, orig_cap > 0) and 2*k+1 (reverse, orig_cap = 0).
struct Edge {
    int to;
    int next;
    int64_t cap;
    int64_t orig_cap;
};

struct FlowNet {
    int n_nodes = 0;
    int src = 0;
    int snk = 0;
    std::vector<int> head;
    std::vector<int> cur;
    std::vector<int> level;
    std::vector<int> q;
    std::vector<int64_t> div_buf;
    std::vector<Edge> edges;

    void init(int n, int s, int t, int est_edges) {
        n_nodes = n;
        src = s;
        snk = t;
        head.assign(n, -1);
        cur.resize(n);
        level.resize(n);
        q.resize(n);
        edges.clear();
        edges.reserve(est_edges * 2);
    }

    inline void add_edge(int u, int v, int64_t cap) {
        int ef = (int)edges.size();
        edges.push_back({v, head[u], cap, cap});
        head[u] = ef;
        int er = (int)edges.size();
        edges.push_back({u, head[v], 0, 0});
        head[v] = er;
    }

    bool bfs() {
        std::fill(level.begin(), level.end(), -1);
        int qh = 0, qt = 0;
        level[src] = 0;
        q[qt++] = src;
        while (qh < qt) {
            int u = q[qh++];
            if (level[snk] >= 0 && level[u] >= level[snk]) break;
            int lv_next = level[u] + 1;
            for (int ei = head[u]; ei != -1; ei = edges[ei].next) {
                const Edge& e = edges[ei];
                if (e.cap > 0 && level[e.to] < 0) {
                    level[e.to] = lv_next;
                    q[qt++] = e.to;
                }
            }
        }
        return level[snk] >= 0;
    }

    int64_t dfs(int u, int64_t rem) {
        if (u == snk || rem == 0) return rem;
        int64_t pushed_total = 0;
        const int lv_want = level[u] + 1;
        for (int& ei = cur[u]; ei != -1; ei = edges[ei].next) {
            Edge& e = edges[ei];
            if (e.cap > 0 && level[e.to] == lv_want) {
                int64_t tr = dfs(e.to, std::min(rem, e.cap));
                if (tr > 0) {
                    e.cap -= tr;
                    edges[ei ^ 1].cap += tr;
                    pushed_total += tr;
                    rem -= tr;
                    if (rem == 0) return pushed_total;
                }
            }
        }
        if (pushed_total == 0) level[u] = -1;
        return pushed_total;
    }

    int64_t max_flow() {
        int64_t flow = 0;
        while (bfs()) {
            std::memcpy(cur.data(), head.data(), (size_t)n_nodes * sizeof(int));
            while (int64_t pushed = dfs(src, INF_CAP_LIMIT)) {
                flow += pushed;
            }
        }
        return flow;
    }

    // Independent zero-trust flow feasibility verification (does NOT trust Dinic):
    bool verify_feasible_flow(int64_t claimed_flow) {
        if (claimed_flow < 0) return false;
        div_buf.assign(n_nodes, 0);
        int64_t* div = div_buf.data();
        const int ne = (int)edges.size();
        if ((ne & 1) != 0) return false;
        for (int ei = 0; ei < ne; ei += 2) {
            const Edge& ef = edges[ei];
            const Edge& er = edges[ei + 1];
            int u = er.to;
            int v = ef.to;
            if (ef.orig_cap <= 0 || er.orig_cap != 0) return false;
            if (ef.cap < 0 || ef.cap > ef.orig_cap) return false;
            int64_t f = ef.orig_cap - ef.cap;
            if (er.cap != f) return false;
            div[u] += f;
            div[v] -= f;
        }
        if (div[src] != claimed_flow || div[snk] != -claimed_flow) return false;
        for (int u = 0; u < n_nodes; ++u) {
            if (u != src && u != snk && div[u] != 0) return false;
        }
        return true;
    }
};

struct Mask4 {
    uint64_t row = 0;
    uint64_t col = 0;
    uint64_t sum_lo = 0, sum_hi = 0;
    uint64_t dif_lo = 0, dif_hi = 0;

    inline void add_cell(int x, int y, int n) {
        row |= (1ULL << y);
        col |= (1ULL << x);
        int s = x + y;
        if (s < 64) sum_lo |= (1ULL << s);
        else sum_hi |= (1ULL << (s - 64));
        int d = x - y + (n - 1);
        if (d < 64) dif_lo |= (1ULL << d);
        else dif_hi |= (1ULL << (d - 64));
    }

    inline void merge(const Mask4& o) {
        row |= o.row;
        col |= o.col;
        sum_lo |= o.sum_lo;
        sum_hi |= o.sum_hi;
        dif_lo |= o.dif_lo;
        dif_hi |= o.dif_hi;
    }

    inline bool attacks(const Mask4& o) const {
        return ((row & o.row) | (col & o.col) |
                (sum_lo & o.sum_lo) | (sum_hi & o.sum_hi) |
                (dif_lo & o.dif_lo) | (dif_hi & o.dif_hi)) != 0;
    }
};

struct LeafResult {
    int status = 0;       // <0 invalid input, 0 not excluded, 1 cut-excluded, 2 resgrp-excluded
    int64_t score = 0;
    int64_t slack = 0;
    int nw = 0;
    int nb = 0;
    int w_in_cut = 0;     // # white vertices in S-shore of min-cut (a real legal W army!)
    int b_in_cut = 0;     // # black vertices in T-shore of min-cut (a real legal B army!)
    uint64_t w_rows_used = 0; // bitmask of rows occupied by W_cut
    uint64_t b_rows_used = 0; // bitmask of rows occupied by B_cut
    uint64_t w_cols_used = 0; // bitmask of cols occupied by W_cut
    uint64_t b_cols_used = 0; // bitmask of cols occupied by B_cut
    int n_groups = 0;
};

// Reusable workspace so repeated eval_leaf_exact calls do zero heap reallocations!
struct EvalWork {
    FlowNet net;
    std::vector<std::pair<int, int>> W_cells, B_cells;
    std::vector<std::pair<int, int>> W_qcells, B_qcells;
    std::vector<int64_t> field;
    std::vector<uint8_t> vis, in_src, in_snk, on_st;
    std::vector<int> dfn, low, comp, st;
    struct Frame { int u; int ei; };
    std::vector<Frame> call_st;
};

// Fast exact zero-trust directed-cut solver (pure 64-bit integer with independent flow verification!):
//   - When NO '?' lines exist: splits into two independent parity bipartite networks of <= 2n vertices each
//     (zero cell vertices!).
//   - When '?' lines exist: eliminates cell vertices for all cells whose row & col are both fixed,
//     creating cell vertices ONLY for cells touching a '?' row or '?' col.
// Sets res.score, res.slack, res.nw, res.nb, optional cut diagnostics, and returns true if finalized
// (error, slack < 0, or !allow_resgrp). Returns false only when slack >= 0 && allow_resgrp (need resgrp).
bool eval_leaf_fast_cut(
    int n,
    const uint8_t* rows,
    const uint8_t* cols,
    int64_t p,
    int64_t q,
    int target,
    bool allow_resgrp,
    bool want_cut_diagnostics,
    EvalWork& wk,
    LeafResult& res
) {
    int rw_cnt = 0, rb_cnt = 0, cw_cnt = 0, cb_cnt = 0;
    int n_qr = 0, n_qc = 0;
    int qr_id[MAX_N], qc_id[MAX_N];
    for (int i = 0; i < n; ++i) {
        if (rows[i] != 0) ++rw_cnt;
        if (rows[i] != 1) ++rb_cnt;
        if (cols[i] != 0) ++cw_cnt;
        if (cols[i] != 1) ++cb_cnt;
        qr_id[i] = (rows[i] == 2) ? n_qr++ : -1;
        qc_id[i] = (cols[i] == 2) ? n_qc++ : -1;
    }
    const int nw = rw_cnt * cw_cnt;
    const int nb = rb_cnt * cb_cnt;
    res.nw = nw;
    res.nb = nb;

    if (p > INF_CAP_LIMIT / (std::max(nw, target) + 2) ||
        q > INF_CAP_LIMIT / (std::max(nb, target) + 2)) {
        res.status = -3;
        return true;
    }
    const int64_t total = p * (int64_t)nw + q * (int64_t)nb;
    const int64_t target_w = (int64_t)target * (p + q);
    if (total + 1 >= INF_CAP_LIMIT) {
        res.status = -3;
        return true;
    }
    if (total < target_w) {
        res.score = total;
        res.slack = total - target_w;
        res.status = 1;
        return true;
    }

    FlowNet& net = wk.net;

    if (n_qr == 0 && n_qc == 0) {
        // Pure fixed board: two completely independent parity-split bipartite networks (<= 2n vertices each, ZERO cell vertices!).
        uint64_t w_col_par[2] = {0ULL, 0ULL};
        uint64_t b_col_par[2] = {0ULL, 0ULL};
        for (int x = 0; x < n; ++x) {
            if (cols[x] == 1) w_col_par[x & 1] |= (1ULL << x);
            else b_col_par[x & 1] |= (1ULL << x);
        }

        int64_t score_tot = 0;
        int wc = 0, bc = 0;
        uint64_t wr = 0, br = 0, wcol = 0, bcol = 0;

        for (int par = 0; par < 2; ++par) {
            const int n_diag_nodes = 2 * n;
            const int src = n_diag_nodes;
            const int snk = src + 1;
            wk.field.assign(n_diag_nodes, 0);
            int64_t* fld = wk.field.data();
            int64_t base_p = 0;
            const int est_e = (nw + nb) / 2 + n_diag_nodes + 8;
            net.init(snk + 1, src, snk, est_e);

            for (int y = 0; y < n; ++y) {
                const int xp = (y ^ par) & 1;
                if (rows[y] == 1) {
                    uint64_t m = w_col_par[xp];
                    while (m) {
                        const int x = __builtin_ctzll(m);
                        m &= (m - 1ULL);
                        const int su = (x + y) >> 1;
                        const int dv = n + ((x - y + n - 1) >> 1);
                        fld[su] += p;
                        net.add_edge(su, dv, p);
                    }
                } else {
                    uint64_t m = b_col_par[xp];
                    while (m) {
                        const int x = __builtin_ctzll(m);
                        m &= (m - 1ULL);
                        const int su = (x + y) >> 1;
                        const int dv = n + ((x - y + n - 1) >> 1);
                        base_p += q;
                        fld[dv] -= q;
                        net.add_edge(su, dv, q);
                    }
                }
            }
            for (int t = 0; t < n_diag_nodes; ++t) {
                if (fld[t] > 0) {
                    base_p += fld[t];
                    net.add_edge(src, t, fld[t]);
                } else if (fld[t] < 0) {
                    net.add_edge(t, snk, -fld[t]);
                }
            }

            const int64_t flow_p = net.max_flow();
            if (!net.verify_feasible_flow(flow_p)) {
                res.status = -4;
                return true;
            }
            score_tot += (base_p - flow_p);

            if (want_cut_diagnostics) {
                const int* lv = net.level.data();
                for (int y = 0; y < n; ++y) {
                    const int xp = (y ^ par) & 1;
                    if (rows[y] == 1) {
                        uint64_t m = w_col_par[xp];
                        while (m) {
                            const int x = __builtin_ctzll(m);
                            m &= (m - 1ULL);
                            const int su = (x + y) >> 1;
                            const int dv = n + ((x - y + n - 1) >> 1);
                            if (lv[su] >= 0 && lv[dv] >= 0) {
                                ++wc;
                                wcol |= (1ULL << x);
                                wr   |= (1ULL << y);
                            }
                        }
                    } else {
                        uint64_t m = b_col_par[xp];
                        while (m) {
                            const int x = __builtin_ctzll(m);
                            m &= (m - 1ULL);
                            const int su = (x + y) >> 1;
                            const int dv = n + ((x - y + n - 1) >> 1);
                            if (lv[su] < 0 && lv[dv] < 0) {
                                ++bc;
                                bcol |= (1ULL << x);
                                br   |= (1ULL << y);
                            }
                        }
                    }
                }
            }
        }

        res.score = score_tot;
        res.slack = score_tot - target_w;
        if (res.slack < 0) {
            res.status = 1;
            return true;
        }
        if (want_cut_diagnostics) {
            res.w_in_cut = wc;
            res.b_in_cut = bc;
            res.w_rows_used = wr;
            res.b_rows_used = br;
            res.w_cols_used = wcol;
            res.b_cols_used = bcol;
        }
        if (!allow_resgrp) {
            res.status = 0;
            return true;
        }
        return false;
    }

    // Hybrid network with '?' lines:
    // Fixed cells (rows[y]!=2 && cols[x]!=2) become direct s->d edges (ZERO cell vertices!).
    // Only cells touching a '?' row or '?' col create cell vertices.
    wk.W_qcells.clear();
    wk.B_qcells.clear();
    for (int y = 0; y < n; ++y) {
        const uint8_t ry = rows[y];
        for (int x = 0; x < n; ++x) {
            const uint8_t cx = cols[x];
            if (ry == 2 || cx == 2) {
                if (ry != 0 && cx != 0) wk.W_qcells.emplace_back(x, y);
                if (ry != 1 && cx != 1) wk.B_qcells.emplace_back(x, y);
            }
        }
    }
    const int nwq = (int)wk.W_qcells.size();
    const int nbq = (int)wk.B_qcells.size();
    const int nd = 2 * n - 1;
    const int s_off = nwq + nbq;
    const int d_off = s_off + nd;
    const int qr_off = d_off + nd;
    const int qc_off = qr_off + n_qr;
    const int src = qc_off + n_qc;
    const int snk = src + 1;
    const int n_nodes = snk + 1;
    const int64_t bigM = total + 1;

    wk.field.assign(2 * nd, 0);
    int64_t base = p * (int64_t)nwq + q * (int64_t)nbq;
    const int est_edges = (nwq + nbq) * 5 + (nw + nb - nwq - nbq) + 2 * nd + 16;
    net.init(n_nodes, src, snk, est_edges);

    for (int i = 0; i < nwq; ++i) {
        net.add_edge(src, i, p);
        const int x = wk.W_qcells[i].first;
        const int y = wk.W_qcells[i].second;
        net.add_edge(i, s_off + (x + y), bigM);
        net.add_edge(i, d_off + (x - y + n - 1), bigM);
        if (qr_id[y] >= 0) net.add_edge(i, qr_off + qr_id[y], bigM);
        if (qc_id[x] >= 0) net.add_edge(i, qc_off + qc_id[x], bigM);
    }
    for (int j = 0; j < nbq; ++j) {
        const int u = nwq + j;
        net.add_edge(u, snk, q);
        const int x = wk.B_qcells[j].first;
        const int y = wk.B_qcells[j].second;
        net.add_edge(s_off + (x + y), u, bigM);
        net.add_edge(d_off + (x - y + n - 1), u, bigM);
        if (qr_id[y] >= 0) net.add_edge(qr_off + qr_id[y], u, bigM);
        if (qc_id[x] >= 0) net.add_edge(qc_off + qc_id[x], u, bigM);
    }

    // Fixed cells -> direct s->d edges + diagonal terminal field:
    for (int y = 0; y < n; ++y) {
        const uint8_t ry = rows[y];
        if (ry == 2) continue;
        for (int x = 0; x < n; ++x) {
            const uint8_t cx = cols[x];
            if (cx == 2) continue;
            const int s = x + y;
            const int d = x - y + n - 1;
            if (ry == 1 && cx == 1) {
                wk.field[s] += p;
                net.add_edge(s_off + s, d_off + d, p);
            } else if (ry == 0 && cx == 0) {
                base += q;
                wk.field[nd + d] -= q;
                net.add_edge(s_off + s, d_off + d, q);
            }
        }
    }
    for (int t = 0; t < 2 * nd; ++t) {
        if (wk.field[t] > 0) {
            base += wk.field[t];
            net.add_edge(src, s_off + t, wk.field[t]);
        } else if (wk.field[t] < 0) {
            net.add_edge(s_off + t, snk, -wk.field[t]);
        }
    }

    const int64_t flow_val = net.max_flow();
    if (!net.verify_feasible_flow(flow_val)) {
        res.status = -4;
        return true;
    }

    res.score = base - flow_val;
    res.slack = res.score - target_w;
    if (res.slack < 0) {
        res.status = 1;
        return true;
    }

    if (want_cut_diagnostics) {
        int wc = 0, bc = 0;
        uint64_t wr = 0, br = 0, wcol = 0, bcol = 0;
        for (int i = 0; i < nwq; ++i) {
            if (net.level[i] >= 0) {
                ++wc;
                wcol |= (1ULL << wk.W_qcells[i].first);
                wr   |= (1ULL << wk.W_qcells[i].second);
            }
        }
        for (int j = 0; j < nbq; ++j) {
            if (net.level[nwq + j] < 0) {
                ++bc;
                bcol |= (1ULL << wk.B_qcells[j].first);
                br   |= (1ULL << wk.B_qcells[j].second);
            }
        }
        for (int y = 0; y < n; ++y) {
            const uint8_t ry = rows[y];
            if (ry == 2) continue;
            for (int x = 0; x < n; ++x) {
                const uint8_t cx = cols[x];
                if (cx == 2) continue;
                const int sn = s_off + (x + y);
                const int dn = d_off + (x - y + n - 1);
                if (ry == 1 && cx == 1) {
                    if (net.level[sn] >= 0 && net.level[dn] >= 0) {
                        ++wc;
                        wcol |= (1ULL << x);
                        wr   |= (1ULL << y);
                    }
                } else if (ry == 0 && cx == 0) {
                    if (net.level[sn] < 0 && net.level[dn] < 0) {
                        ++bc;
                        bcol |= (1ULL << x);
                        br   |= (1ULL << y);
                    }
                }
            }
        }
        res.w_in_cut = wc;
        res.b_in_cut = bc;
        res.w_rows_used = wr;
        res.b_rows_used = br;
        res.w_cols_used = wcol;
        res.b_cols_used = bcol;
    }

    if (!allow_resgrp) {
        res.status = 0;
        return true;
    }
    return false;
}

// Reference full cell-vertex weighted-cut + Picard-Queyranne residual-group verifier.
LeafResult eval_leaf_full_ref(
    int n,
    const uint8_t* rows,
    const uint8_t* cols,
    int64_t p,
    int64_t q,
    int target,
    bool allow_resgrp,
    int max_bt_nodes,
    bool want_cut_diagnostics,
    EvalWork& wk
) {
    LeafResult res;
    if (n <= 0 || n > MAX_N || p < 1 || q < 1 || target < 1) {
        res.status = -1;
        return res;
    }
    for (int i = 0; i < n; ++i) {
        if (rows[i] > 2 || cols[i] > 2) {
            res.status = -2;
            return res;
        }
    }

    wk.W_cells.clear();
    wk.B_cells.clear();
    for (int y = 0; y < n; ++y) {
        bool rw = (rows[y] == 1 || rows[y] == 2);
        bool rb = (rows[y] == 0 || rows[y] == 2);
        for (int x = 0; x < n; ++x) {
            if (rw && (cols[x] == 1 || cols[x] == 2)) wk.W_cells.emplace_back(x, y);
            if (rb && (cols[x] == 0 || cols[x] == 2)) wk.B_cells.emplace_back(x, y);
        }
    }
    const int nw = (int)wk.W_cells.size();
    const int nb = (int)wk.B_cells.size();
    res.nw = nw;
    res.nb = nb;

    if (p > INF_CAP_LIMIT / (std::max(nw, target) + 2) ||
        q > INF_CAP_LIMIT / (std::max(nb, target) + 2)) {
        res.status = -3;
        return res;
    }
    const int64_t total = p * (int64_t)nw + q * (int64_t)nb;
    const int64_t target_w = (int64_t)target * (p + q);
    if (total + 1 >= INF_CAP_LIMIT) {
        res.status = -3;
        return res;
    }
    if (total < target_w) {
        res.score = total;
        res.slack = total - target_w;
        res.status = 1;
        return res;
    }

    const int first_line = nw + nb;
    const int n_lines = 6 * n - 2;
    const int src = first_line + n_lines;
    const int snk = src + 1;
    const int n_nodes = snk + 1;
    const int64_t bigM = total + 1;

    FlowNet& net = wk.net;
    net.init(n_nodes, src, snk, (nw + nb) * 5 + 16);

    for (int i = 0; i < nw; ++i) {
        net.add_edge(src, i, p);
        int x = wk.W_cells[i].first;
        int y = wk.W_cells[i].second;
        net.add_edge(i, first_line + 2 * n + (x + y), bigM);
        net.add_edge(i, first_line + 4 * n - 1 + (x - y + n - 1), bigM);
        if (rows[y] == 2) net.add_edge(i, first_line + y, bigM);
        if (cols[x] == 2) net.add_edge(i, first_line + n + x, bigM);
    }
    for (int j = 0; j < nb; ++j) {
        int u = nw + j;
        net.add_edge(u, snk, q);
        int x = wk.B_cells[j].first;
        int y = wk.B_cells[j].second;
        net.add_edge(first_line + 2 * n + (x + y), u, bigM);
        net.add_edge(first_line + 4 * n - 1 + (x - y + n - 1), u, bigM);
        if (rows[y] == 2) net.add_edge(first_line + y, u, bigM);
        if (cols[x] == 2) net.add_edge(first_line + n + x, u, bigM);
    }

    int64_t flow_val = net.max_flow();
    if (!net.verify_feasible_flow(flow_val)) {
        res.status = -4;
        return res;
    }

    int64_t score = total - flow_val;
    int64_t slack = score - target_w;
    res.score = score;
    res.slack = slack;

    if (slack < 0) {
        res.status = 1;
        return res;
    }

    if (want_cut_diagnostics) {
        wk.vis.assign(n_nodes, 0);
        int qh = 0, qt = 0;
        wk.vis[src] = 1;
        net.q[qt++] = src;
        while (qh < qt) {
            int u = net.q[qh++];
            for (int ei = net.head[u]; ei != -1; ei = net.edges[ei].next) {
                const Edge& e = net.edges[ei];
                if (e.cap > 0 && !wk.vis[e.to]) {
                    wk.vis[e.to] = 1;
                    net.q[qt++] = e.to;
                }
            }
        }
        int wc = 0, bc = 0;
        uint64_t wr = 0, br = 0, wcol = 0, bcol = 0;
        for (int i = 0; i < nw; ++i) {
            if (wk.vis[i]) {
                ++wc;
                wcol |= (1ULL << wk.W_cells[i].first);
                wr   |= (1ULL << wk.W_cells[i].second);
            }
        }
        for (int j = 0; j < nb; ++j) {
            if (!wk.vis[nw + j]) {
                ++bc;
                bcol |= (1ULL << wk.B_cells[j].first);
                br   |= (1ULL << wk.B_cells[j].second);
            }
        }
        res.w_in_cut = wc;
        res.b_in_cut = bc;
        res.w_rows_used = wr;
        res.b_rows_used = br;
        res.w_cols_used = wcol;
        res.b_cols_used = bcol;
    }

    if (!allow_resgrp) {
        res.status = 0;
        return res;
    }

    // =========================================================================
    // Exact Picard-Queyranne Residual-Group Verification on H = {r_f(u,v) > slack}
    // =========================================================================
    wk.in_src.assign(n_nodes, 0);
    {
        int qh = 0, qt = 0;
        wk.in_src[src] = 1;
        net.q[qt++] = src;
        while (qh < qt) {
            int u = net.q[qh++];
            for (int ei = net.head[u]; ei != -1; ei = net.edges[ei].next) {
                const Edge& e = net.edges[ei];
                if (e.cap > slack && !wk.in_src[e.to]) {
                    wk.in_src[e.to] = 1;
                    net.q[qt++] = e.to;
                }
            }
        }
    }
    if (wk.in_src[snk]) {
        res.status = 2;
        return res;
    }

    // Reverse BFS from snk in H: edge u->v (idx ei) has reverse edge v->u (idx ei^1).
    wk.in_snk.assign(n_nodes, 0);
    {
        int qh = 0, qt = 0;
        wk.in_snk[snk] = 1;
        net.q[qt++] = snk;
        while (qh < qt) {
            int v = net.q[qh++];
            for (int ei = net.head[v]; ei != -1; ei = net.edges[ei].next) {
                int u = net.edges[ei].to;
                if (!wk.in_snk[u] && net.edges[ei ^ 1].cap > slack) {
                    wk.in_snk[u] = 1;
                    net.q[qt++] = u;
                }
            }
        }
    }
    for (int u = 0; u < n_nodes; ++u) {
        if (wk.in_src[u] && wk.in_snk[u]) {
            res.status = 2;
            return res;
        }
    }

    int forced_w = 0, forced_b = 0;
    Mask4 forced_w_mask, forced_b_mask;
    for (int i = 0; i < nw; ++i) {
        if (wk.in_src[i]) {
            ++forced_w;
            forced_w_mask.add_cell(wk.W_cells[i].first, wk.W_cells[i].second, n);
        }
    }
    for (int j = 0; j < nb; ++j) {
        if (wk.in_snk[nw + j]) {
            ++forced_b;
            forced_b_mask.add_cell(wk.B_cells[j].first, wk.B_cells[j].second, n);
        }
    }
    if (forced_w > target || forced_b > target || forced_w_mask.attacks(forced_b_mask)) {
        res.status = 2;
        return res;
    }

    // Iterative Tarjan SCC on vertices outside (in_src | in_snk) in H:
    wk.dfn.assign(n_nodes, -1);
    wk.low.assign(n_nodes, 0);
    wk.comp.assign(n_nodes, -1);
    wk.on_st.assign(n_nodes, 0);
    wk.st.clear();
    wk.call_st.clear();
    int timer = 0, n_comp = 0;

    for (int start = 0; start < n_nodes; ++start) {
        if (wk.in_src[start] || wk.in_snk[start] || wk.dfn[start] != -1) continue;
        wk.dfn[start] = wk.low[start] = timer++;
        wk.st.push_back(start);
        wk.on_st[start] = 1;
        wk.call_st.push_back({start, net.head[start]});
        while (!wk.call_st.empty()) {
            auto& fr = wk.call_st.back();
            int u = fr.u;
            if (fr.ei != -1) {
                int ei = fr.ei;
                fr.ei = net.edges[ei].next;
                const Edge& e = net.edges[ei];
                if (e.cap <= slack) continue;
                int v = e.to;
                if (wk.in_src[v] || wk.in_snk[v]) continue;
                if (wk.dfn[v] == -1) {
                    wk.dfn[v] = wk.low[v] = timer++;
                    wk.st.push_back(v);
                    wk.on_st[v] = 1;
                    wk.call_st.push_back({v, net.head[v]});
                } else if (wk.on_st[v]) {
                    if (wk.dfn[v] < wk.low[u]) wk.low[u] = wk.dfn[v];
                }
            } else {
                if (wk.low[u] == wk.dfn[u]) {
                    while (true) {
                        int x = wk.st.back();
                        wk.st.pop_back();
                        wk.on_st[x] = 0;
                        wk.comp[x] = n_comp;
                        if (x == u) break;
                    }
                    ++n_comp;
                }
                int finished_low = wk.low[u];
                wk.call_st.pop_back();
                if (!wk.call_st.empty()) {
                    int parent = wk.call_st.back().u;
                    if (finished_low < wk.low[parent]) wk.low[parent] = finished_low;
                }
            }
        }
    }

    struct Group {
        int w_cnt = 0;
        int b_cnt = 0;
        Mask4 w_mask;
        Mask4 b_mask;
    };
    std::vector<Group> all_g(n_comp);
    for (int i = 0; i < nw; ++i) {
        if (!wk.in_src[i] && !wk.in_snk[i]) {
            int c = wk.comp[i];
            ++all_g[c].w_cnt;
            all_g[c].w_mask.add_cell(wk.W_cells[i].first, wk.W_cells[i].second, n);
        }
    }
    for (int j = 0; j < nb; ++j) {
        int u = nw + j;
        if (!wk.in_src[u] && !wk.in_snk[u]) {
            int c = wk.comp[u];
            ++all_g[c].b_cnt;
            all_g[c].b_mask.add_cell(wk.B_cells[j].first, wk.B_cells[j].second, n);
        }
    }

    std::vector<Group> groups;
    groups.reserve(n_comp);
    int rem_w_tot = 0, rem_b_tot = 0;
    for (int c = 0; c < n_comp; ++c) {
        if (all_g[c].w_cnt == 0 && all_g[c].b_cnt == 0) continue;
        bool can_w = !all_g[c].w_mask.attacks(forced_b_mask);
        bool can_b = !all_g[c].b_mask.attacks(forced_w_mask);
        if (!can_w && !can_b) {
            res.status = 2;
            return res;
        }
        if (can_w && !can_b) {
            forced_w += all_g[c].w_cnt;
            forced_w_mask.merge(all_g[c].w_mask);
            continue;
        }
        if (!can_w && can_b) {
            forced_b += all_g[c].b_cnt;
            forced_b_mask.merge(all_g[c].b_mask);
            continue;
        }
        groups.push_back(all_g[c]);
        rem_w_tot += all_g[c].w_cnt;
        rem_b_tot += all_g[c].b_cnt;
    }

    if (forced_w > target || forced_b > target ||
        forced_w + rem_w_tot < target || forced_b + rem_b_tot < target ||
        forced_w_mask.attacks(forced_b_mask)) {
        res.status = 2;
        return res;
    }

    std::sort(groups.begin(), groups.end(), [](const Group& a, const Group& b) {
        return (a.w_cnt + a.b_cnt) > (b.w_cnt + b.b_cnt);
    });

    const int ng = (int)groups.size();
    res.n_groups = ng;
    std::vector<int> suf_w(ng + 1, 0), suf_b(ng + 1, 0);
    for (int i = ng - 1; i >= 0; --i) {
        suf_w[i] = suf_w[i + 1] + groups[i].w_cnt;
        suf_b[i] = suf_b[i + 1] + groups[i].b_cnt;
    }

    int bt_nodes = 0;
    bool found_or_capped = false;

    auto bt = [&](auto&& self, int idx, int cw, int cb, const Mask4& wm, const Mask4& bm) -> void {
        if (found_or_capped) return;
        if (++bt_nodes > max_bt_nodes) {
            found_or_capped = true;
            return;
        }
        if (cw > target || cb > target || cw + suf_w[idx] < target || cb + suf_b[idx] < target) {
            return;
        }
        if (idx == ng) {
            if (cw == target && cb == target) {
                found_or_capped = true;
            }
            return;
        }
        const Group& gr = groups[idx];
        if (cw + gr.w_cnt <= target && !gr.w_mask.attacks(bm)) {
            Mask4 nwm = wm;
            nwm.merge(gr.w_mask);
            self(self, idx + 1, cw + gr.w_cnt, cb, nwm, bm);
            if (found_or_capped) return;
        }
        if (cb + gr.b_cnt <= target && !gr.b_mask.attacks(wm)) {
            Mask4 nbm = bm;
            nbm.merge(gr.b_mask);
            self(self, idx + 1, cw, cb + gr.b_cnt, wm, nbm);
        }
    };

    bt(bt, 0, forced_w, forced_b, forced_w_mask, forced_b_mask);
    res.status = found_or_capped ? 0 : 2;
    return res;
}

// Fast dispatch wrapper: validates inputs, runs zero-cell-vertex parity/hybrid exact cut first,
// and invokes full cell-vertex Picard-Queyranne residual-group verifier ONLY when slack >= 0 && allow_resgrp.
LeafResult eval_leaf_exact(
    int n,
    const uint8_t* rows,
    const uint8_t* cols,
    int64_t p,
    int64_t q,
    int target,
    bool allow_resgrp,
    int max_bt_nodes = 200000,
    bool want_cut_diagnostics = false,
    EvalWork* work_ptr = nullptr
) {
    EvalWork local_work;
    EvalWork& wk = work_ptr ? *work_ptr : local_work;

    LeafResult res;
    if (n <= 0 || n > MAX_N || p < 1 || q < 1 || target < 1) {
        res.status = -1;
        return res;
    }
    for (int i = 0; i < n; ++i) {
        if (rows[i] > 2 || cols[i] > 2) {
            res.status = -2;
            return res;
        }
    }
    if (eval_leaf_fast_cut(n, rows, cols, p, q, target, allow_resgrp, want_cut_diagnostics, wk, res)) {
        return res;
    }
    return eval_leaf_full_ref(n, rows, cols, p, q, target, true, max_bt_nodes, want_cut_diagnostics, wk);
}

struct AxisState {
    int n = 0;
    int k = 0;
    std::array<int, MAX_N> blk_of{};
    std::array<int, MAX_N> blk_start{};
    std::array<int, MAX_N> blk_len{};
    std::array<int, MAX_N> b_rem{};
    std::array<int, MAX_N> w_rem{};
    std::array<uint8_t, MAX_N> word{};

    bool init(int n_in, int k_in, const int* H, const int* u) {
        if (n_in <= 0 || n_in > MAX_N || k_in <= 0 || k_in > n_in) return false;
        n = n_in;
        k = k_in;
        int pos = 0;
        for (int b = 0; b < k; ++b) {
            int h = H[b];
            int ub = u[b];
            if (h <= 0 || ub < 0 || ub > h || pos + h > n) return false;
            blk_start[b] = pos;
            blk_len[b] = h;
            b_rem[b] = ub;
            w_rem[b] = h - ub;
            uint8_t fill = (ub == 0) ? 1 : ((ub == h) ? 0 : 2);
            for (int j = 0; j < h; ++j) {
                blk_of[pos + j] = b;
                word[pos + j] = fill;
            }
            if (fill != 2) {
                b_rem[b] = 0;
                w_rem[b] = 0;
            }
            pos += h;
        }
        return pos == n;
    }

    bool assign_and_propagate(int idx, uint8_t val) {
        if (idx < 0 || idx >= n || word[idx] != 2 || val > 1) return false;
        int b = blk_of[idx];
        word[idx] = val;
        if (val == 0) {
            if (b_rem[b] <= 0) return false;
            --b_rem[b];
        } else {
            if (w_rem[b] <= 0) return false;
            --w_rem[b];
        }
        if (b_rem[b] == 0 && w_rem[b] > 0) {
            int st = blk_start[b], en = st + blk_len[b];
            for (int j = st; j < en; ++j) {
                if (word[j] == 2) word[j] = 1;
            }
            w_rem[b] = 0;
        } else if (w_rem[b] == 0 && b_rem[b] > 0) {
            int st = blk_start[b], en = st + blk_len[b];
            for (int j = st; j < en; ++j) {
                if (word[j] == 2) word[j] = 0;
            }
            b_rem[b] = 0;
        }
        return true;
    }
};

// Zero-trust verifier walks stream once and checks stream ends cleanly!
int verify_tree_rec(
    int n, int target,
    const AxisState& r_st, const AxisState& c_st,
    const int32_t* stream, int stream_len, int& pos,
    int& cut_leaves, int& resgrp_leaves,
    EvalWork& wk
) {
    if (pos >= stream_len) return -10;
    int32_t tag = stream[pos++];
    if (tag == 1 || tag == 2) {
        if (pos + 2 > stream_len) return -11;
        int64_t p = stream[pos++];
        int64_t q = stream[pos++];
        LeafResult lr = eval_leaf_exact(n, r_st.word.data(), c_st.word.data(), p, q, target, tag == 2, 200000, false, &wk);
        if (tag == 1) {
            if (lr.status != 1) return -12;
            ++cut_leaves;
            return 0;
        } else {
            if (lr.status != 1 && lr.status != 2) return -13;
            if (lr.status == 1) ++cut_leaves;
            else ++resgrp_leaves;
            return 0;
        }
    } else if (tag == 3) {
        if (pos + 2 > stream_len) return -14;
        int axis = stream[pos++];
        int idx = stream[pos++];
        if (axis != 0 && axis != 1) return -15;
        if (idx < 0 || idx >= n) return -16;
        if (axis == 0) {
            if (r_st.word[idx] != 2) return -17;
            AxisState r0 = r_st;
            if (!r0.assign_and_propagate(idx, 0)) return -18;
            int rc0 = verify_tree_rec(n, target, r0, c_st, stream, stream_len, pos, cut_leaves, resgrp_leaves, wk);
            if (rc0 != 0) return rc0;
            AxisState r1 = r_st;
            if (!r1.assign_and_propagate(idx, 1)) return -19;
            return verify_tree_rec(n, target, r1, c_st, stream, stream_len, pos, cut_leaves, resgrp_leaves, wk);
        } else {
            if (c_st.word[idx] != 2) return -20;
            AxisState c0 = c_st;
            if (!c0.assign_and_propagate(idx, 0)) return -21;
            int rc0 = verify_tree_rec(n, target, r_st, c0, stream, stream_len, pos, cut_leaves, resgrp_leaves, wk);
            if (rc0 != 0) return rc0;
            AxisState c1 = c_st;
            if (!c1.assign_and_propagate(idx, 1)) return -22;
            return verify_tree_rec(n, target, r_st, c1, stream, stream_len, pos, cut_leaves, resgrp_leaves, wk);
        }
    }
    return -23;
}

// Fast Branch-and-Bound Solver using:
//   1. Exact 2-point convex-hull cutting-plane weight discovery (finds exact optimal (p, q) in 2-3 flows!).
//   2. Immediate bailout when a single legal cut witness already achieves (W_cut >= T && B_cut >= T).
//   3. Quota-violation-guided branching: splits '?' lines in blocks where the relaxation witness violates
//      block White/Black quotas!
struct SolverCtx {
    int n = 49;
    int target = 350;
    int max_nodes = 20000;
    int nodes_used = 0;
    int cut_leaves = 0;
    int resgrp_leaves = 0;
    bool aborted = false;
    std::vector<int32_t> out;
    EvalWork wk;

    bool try_close_node(const AxisState& r_st, const AxisState& c_st, LeafResult& diag_out, int& hint_p, int& hint_q) {
        int rw_cnt = 0, rb_cnt = 0, cw_cnt = 0, cb_cnt = 0;
        for (int i = 0; i < n; ++i) {
            if (r_st.word[i] != 0) ++rw_cnt;
            if (r_st.word[i] != 1) ++rb_cnt;
            if (c_st.word[i] != 0) ++cw_cnt;
            if (c_st.word[i] != 1) ++cb_cnt;
        }
        const int64_t nw_est = (int64_t)rw_cnt * (int64_t)cw_cnt;
        const int64_t nb_est = (int64_t)rb_cnt * (int64_t)cb_cnt;
        if (nw_est < target) {
            int p_big = std::max(1, (int)nb_est + 2);
            out.push_back(1); out.push_back(p_big); out.push_back(1);
            ++cut_leaves;
            return true;
        }
        if (nb_est < target) {
            int q_big = std::max(1, (int)nw_est + 2);
            out.push_back(1); out.push_back(1); out.push_back(q_big);
            ++cut_leaves;
            return true;
        }
        // Monochromatic obstruction theorem: (V_W, empty) and (empty, V_B) are always valid legal cuts,
        // so min_{p,q>0} max(p*nw, q*nb)/(p+q) = nw*nb/(nw+nb). If nw*nb >= target*(nw+nb), NO weighted
        // cut (p, q) can possibly prune this node — skip Dinic completely and split a '?' immediately!
        if (nw_est * nb_est >= (int64_t)target * (nw_est + nb_est)) {
            return false;
        }

        // Reuse parent/sibling slope hint (hint_p, hint_q) if it lies strictly inside the feasible
        // monochromatic window p*nw_est < T*(p+q) && q*nb_est < T*(p+q); otherwise use exact balance ratio!
        int p0 = 1, q0 = 1;
        const bool hint_valid = (hint_p > 0 && hint_q > 0 &&
            (int64_t)hint_p * nw_est < (int64_t)target * (hint_p + hint_q) &&
            (int64_t)hint_q * nb_est < (int64_t)target * (hint_p + hint_q));
        if (hint_valid) {
            p0 = hint_p;
            q0 = hint_q;
        } else {
            int64_t mx = std::max(nw_est, nb_est);
            if (mx > 0) {
                int a = std::max(1, (int)((nb_est * 15 + mx / 2) / mx));
                int b = std::max(1, (int)((nw_est * 15 + mx / 2) / mx));
                int g = std::gcd(a, b);
                p0 = a / g;
                q0 = b / g;
            }
        }
        LeafResult r1 = eval_leaf_exact(n, r_st.word.data(), c_st.word.data(), p0, q0, target, false, 200000, true, &wk);
        diag_out = r1;
        if (r1.status == 1) {
            hint_p = p0; hint_q = q0;
            out.push_back(1); out.push_back(p0); out.push_back(q0);
            ++cut_leaves;
            return true;
        }

        int best_p = p0, best_q = q0;
        double best_rel = (double)r1.slack / (double)(p0 + q0);

        // If the cut witness ALREADY has W >= target and B >= target, NO (p, q) can ever beat target*(p+q)!
        // (Only try resgrp if slack == 0, otherwise split immediately!)
        if (r1.w_in_cut >= target && r1.b_in_cut >= target) {
            //Wait: a REAL legal (target, target) placement exists for this partial word!
            //So neither weighted-cut NOR resgrp can close it without splitting a '?'!
            return false;
        }

        // Exact 1D Kelley / binary-slope cutting plane over (p, q):
        // Maintain two extreme legal witnesses (W_hi, B_hi) with W_hi > T > B_hi and (W_lo, B_lo) with W_lo < T < B_lo!
        int W_hi = -1, B_hi = -1;
        int W_lo = -1, B_lo = -1;
        auto record_witness = [&](const LeafResult& lr) {
            if (lr.w_in_cut >= target && lr.b_in_cut < target) {
                W_hi = lr.w_in_cut; B_hi = lr.b_in_cut;
            } else if (lr.b_in_cut >= target && lr.w_in_cut < target) {
                W_lo = lr.w_in_cut; B_lo = lr.b_in_cut;
            }
        };
        record_witness(r1);

        for (int iter = 0; iter < 5; ++iter) {
            int p = 1, q = 1;
            if (W_hi >= 0 && W_lo >= 0) {
                // Exact intersection weight equating p*W_hi + q*B_hi == p*W_lo + q*B_lo:
                int dp = B_lo - B_hi;
                int dq = W_hi - W_lo;
                if (dp <= 0 || dq <= 0) break;
                int g = std::gcd(dp, dq);
                p = dp / g;
                q = dq / g;
                // Check if convex combination ALREADY >= target (so NO (p,q) can prune!):
                int64_t val_hull = (int64_t)p * W_hi + (int64_t)q * B_hi;
                int64_t tgt_w = (int64_t)target * (p + q);
                if (val_hull >= tgt_w) {
                    // Wait: we STILL probe this exact (p, q) once so we can test resgrp if tight!
                    if (p == best_p && q == best_q) break;
                    LeafResult lr = eval_leaf_exact(n, r_st.word.data(), c_st.word.data(), p, q, target, false, 200000, true, &wk);
                    if (lr.status == 1) {
                        hint_p = p; hint_q = q;
                        out.push_back(1); out.push_back(p); out.push_back(q);
                        ++cut_leaves;
                        return true;
                    }
                    double rel = (double)lr.slack / (double)(p + q);
                    if (rel < best_rel) { best_rel = rel; best_p = p; best_q = q; diag_out = lr; }
                    break; // convex hull proves no other (p, q) can prune!
                }
            } else if (W_hi >= 0) {
                // Only seen White-heavy (W_hi >= T > B_hi): need p/q < (T - B_hi)/(W_hi - T)
                int num = std::max(1, target - B_hi);
                int den = std::max(1, W_hi - target + 1);
                // Push slightly past the threshold to jump to the other side:
                int64_t p_raw = num;
                int64_t q_raw = den + std::max(1, (den + 3) / 4);
                int64_t g = std::gcd(p_raw, q_raw);
                p = (int)(p_raw / g);
                q = (int)(q_raw / g);
                if (p > 100 || q > 100) {
                    // Clamp to small denominator <= 25:
                    int sc = std::max(p, q);
                    p = std::max(1, (p * 20) / sc);
                    q = std::max(1, (q * 20 + sc - 1) / sc);
                }
            } else if (W_lo >= 0) {
                int num = std::max(1, B_lo - target + 1);
                int den = std::max(1, target - W_lo);
                int64_t p_raw = num + std::max(1, (num + 3) / 4);
                int64_t q_raw = den;
                int64_t g = std::gcd(p_raw, q_raw);
                p = (int)(p_raw / g);
                q = (int)(q_raw / g);
                if (p > 100 || q > 100) {
                    int sc = std::max(p, q);
                    p = std::max(1, (p * 20 + sc - 1) / sc);
                    q = std::max(1, (q * 20) / sc);
                }
            } else {
                break;
            }

            if (p == best_p && q == best_q) break;
            LeafResult lr = eval_leaf_exact(n, r_st.word.data(), c_st.word.data(), p, q, target, false, 200000, true, &wk);
            if (lr.status == 1) {
                hint_p = p; hint_q = q;
                out.push_back(1); out.push_back(p); out.push_back(q);
                ++cut_leaves;
                return true;
            }
            if (lr.w_in_cut >= target && lr.b_in_cut >= target) {
                diag_out = lr;
                return false;
            }
            double rel = (double)lr.slack / (double)(p + q);
            if (rel < best_rel) {
                best_rel = rel;
                best_p = p;
                best_q = q;
                diag_out = lr;
            }
            int prev_Whi = W_hi, prev_Bhi = B_hi, prev_Wlo = W_lo, prev_Blo = B_lo;
            record_witness(lr);
            if (W_hi == prev_Whi && B_hi == prev_Bhi && W_lo == prev_Wlo && B_lo == prev_Blo) break;
        }

        // If tight (best_rel <= 2.5), try Picard-Queyranne residual groups at exact best (p, q)!
        hint_p = best_p; hint_q = best_q;
        if (best_rel <= 2.5) {
            LeafResult rpq = eval_leaf_exact(n, r_st.word.data(), c_st.word.data(), best_p, best_q, target, true, 50000, false, &wk);
            if (rpq.status == 2 || rpq.status == 1) {
                out.push_back(rpq.status == 1 ? 1 : 2);
                out.push_back(best_p);
                out.push_back(best_q);
                if (rpq.status == 1) ++cut_leaves;
                else ++resgrp_leaves;
                return true;
            }
        }
        return false;
    }

    // Quota-violation-guided split heuristic:
    // If the relaxation cut witness (W_cut, B_cut) uses more '?' lines in block b as White than w_rem[b]
    // (or more as Black than b_rem[b]), split a '?' line inside that violating block!
    // Otherwise fall back to smallest remaining '?' block.
    bool pick_split(const AxisState& r_st, const AxisState& c_st, const LeafResult& diag, int& out_axis, int& out_idx) const {
        int best_score = std::numeric_limits<int>::max();
        out_axis = -1;
        out_idx = -1;

        // When monochromatic obstruction skipped Dinic (w_used==b_used==0), collapse the smaller army's
        // rectangle (nb_est if nb_est <= nw_est, else nw_est) fastest!
        // Note: rb_cnt = r + sum(w_rem), so blocks with small b_rem & large w_rem collapse rb_cnt fastest!
        int rw_tot = 0, rb_tot = 0, cw_tot = 0, cb_tot = 0;
        for (int i = 0; i < n; ++i) {
            if (r_st.word[i] != 0) ++rw_tot;
            if (r_st.word[i] != 1) ++rb_tot;
            if (c_st.word[i] != 0) ++cw_tot;
            if (c_st.word[i] != 1) ++cb_tot;
        }
        const bool black_bottleneck = ((int64_t)rb_tot * cb_tot <= (int64_t)rw_tot * cw_tot);
        const bool no_diag = (diag.w_rows_used == 0 && diag.b_rows_used == 0);

        auto scan = [&](const AxisState& st, int axis, uint64_t w_used, uint64_t b_used) {
            // Area-gain multiplier for reducing this axis's bottleneck count by 1:
            int other_b = (axis == 0) ? cb_tot : rb_tot;
            int other_w = (axis == 0) ? cw_tot : rw_tot;
            for (int b = 0; b < st.k; ++b) {
                int rem = st.b_rem[b] + st.w_rem[b];
                if (rem <= 0) continue;
                int st_pos = st.blk_start[b];
                int en_pos = st_pos + st.blk_len[b];
                int q_w_used = 0, q_b_used = 0;
                int first_q = -1, viol_w_q = -1, viol_b_q = -1;
                for (int j = st_pos; j < en_pos; ++j) {
                    if (st.word[j] == 2) {
                        if (first_q == -1) first_q = j;
                        if ((w_used >> j) & 1ULL) { ++q_w_used; if (viol_w_q == -1) viol_w_q = j; }
                        if ((b_used >> j) & 1ULL) { ++q_b_used; if (viol_b_q == -1) viol_b_q = j; }
                    }
                }
                if (first_q == -1) continue;
                int excess_w = std::max(0, q_w_used - st.w_rem[b]);
                int excess_b = std::max(0, q_b_used - st.b_rem[b]);
                int excess = excess_w + excess_b;
                int pick_j = (excess_w >= excess_b && viol_w_q != -1) ? viol_w_q
                           : (viol_b_q != -1 ? viol_b_q : first_q);
                int sc;
                if (no_diag) {
                    // Prioritize blocks that drop the bottleneck rectangle (nb_est or nw_est) fastest:
                    // For black bottleneck, (b_rem == 1) drops rb_cnt by w_rem on 0-branch and by 1 on 1-branch!
                    int want_small = black_bottleneck ? st.b_rem[b] : st.w_rem[b];
                    int want_big   = black_bottleneck ? st.w_rem[b] : st.b_rem[b];
                    int mult_area  = black_bottleneck ? other_b : other_w;
                    sc = want_small * 10000 - want_big * mult_area * 10 + rem * 100 + std::abs(2 * pick_j - (n - 1));
                } else {
                    int mn = std::min(st.b_rem[b], st.w_rem[b]);
                    sc = (excess > 0 ? -100000 * excess : 0) + rem * 1000 + mn * 100 + std::abs(2 * pick_j - (n - 1));
                }
                if (sc < best_score) {
                    best_score = sc;
                    out_axis = axis;
                    out_idx = pick_j;
                }
            }
        };
        scan(r_st, 0, diag.w_rows_used, diag.b_rows_used);
        scan(c_st, 1, diag.w_cols_used, diag.b_cols_used);
        return out_axis != -1;
    }

    bool solve_rec(const AxisState& r_st, const AxisState& c_st, int hint_p = 0, int hint_q = 0) {
        if (aborted) return false;
        if (++nodes_used > max_nodes) {
            aborted = true;
            return false;
        }
        LeafResult diag;
        if (try_close_node(r_st, c_st, diag, hint_p, hint_q)) {
            return true;
        }
        int axis = -1, idx = -1;
        if (!pick_split(r_st, c_st, diag, axis, idx)) {
            // Complete exact (rows, cols) word was NOT closed -> retry broad weights + resgrp!
            static constexpr int EXTRA_W[12][2] = {
                {1, 1}, {12, 13}, {13, 12}, {11, 12}, {12, 11}, {10, 11},
                {11, 10}, {7, 8}, {8, 7}, {4, 5}, {5, 4}, {2, 3}
            };
            for (int i = 0; i < 12; ++i) {
                LeafResult lr = eval_leaf_exact(
                    n, r_st.word.data(), c_st.word.data(),
                    EXTRA_W[i][0], EXTRA_W[i][1], target, true, 200000, false, &wk
                );
                if (lr.status == 1 || lr.status == 2) {
                    out.push_back(lr.status == 1 ? 1 : 2);
                    out.push_back(EXTRA_W[i][0]);
                    out.push_back(EXTRA_W[i][1]);
                    if (lr.status == 1) ++cut_leaves;
                    else ++resgrp_leaves;
                    return true;
                }
            }
            aborted = true;
            return false;
        }

        size_t save_pos = out.size();
        out.push_back(3);
        out.push_back(axis);
        out.push_back(idx);

        if (axis == 0) {
            AxisState r0 = r_st;
            if (!r0.assign_and_propagate(idx, 0) || !solve_rec(r0, c_st, hint_p, hint_q)) {
                out.resize(save_pos);
                return false;
            }
            AxisState r1 = r_st;
            if (!r1.assign_and_propagate(idx, 1) || !solve_rec(r1, c_st, hint_p, hint_q)) {
                out.resize(save_pos);
                return false;
            }
        } else {
            AxisState c0 = c_st;
            if (!c0.assign_and_propagate(idx, 0) || !solve_rec(r_st, c0, hint_p, hint_q)) {
                out.resize(save_pos);
                return false;
            }
            AxisState c1 = c_st;
            if (!c1.assign_and_propagate(idx, 1) || !solve_rec(r_st, c1, hint_p, hint_q)) {
                out.resize(save_pos);
                return false;
            }
        }
        return true;
    }
};

} // namespace

extern "C" {

int exact_check_leaf(
    int n,
    const uint8_t* rows,
    const uint8_t* cols,
    int64_t p,
    int64_t q,
    int target,
    int allow_resgrp,
    int64_t* out_score,
    int64_t* out_slack
) {
    thread_local EvalWork tl_wk;
    LeafResult lr = eval_leaf_exact(n, rows, cols, p, q, target, allow_resgrp != 0, 200000, false, &tl_wk);
    if (out_score) *out_score = lr.score;
    if (out_slack) *out_slack = lr.slack;
    return lr.status;
}

int exact_verify_tree(
    int n,
    int target,
    int kr, const int* Hr, const int* u_r,
    int kc, const int* Hc, const int* u_c,
    const int32_t* stream, int stream_len,
    int* stats
) {
    if (stream == nullptr || stream_len <= 0) return -1;
    AxisState r_st, c_st;
    if (!r_st.init(n, kr, Hr, u_r)) return -2;
    if (!c_st.init(n, kc, Hc, u_c)) return -3;
    EvalWork wk;
    int pos = 0, cut_leaves = 0, resgrp_leaves = 0;
    int rc = verify_tree_rec(n, target, r_st, c_st, stream, stream_len, pos, cut_leaves, resgrp_leaves, wk);
    if (rc != 0) return rc;
    if (pos != stream_len) return -24;
    if (cut_leaves + resgrp_leaves <= 0) return -25;
    if (stats) {
        stats[0] = cut_leaves;
        stats[1] = resgrp_leaves;
    }
    return 0;
}

int exact_solve_profile(
    int n,
    int target,
    int kr, const int* Hr, const int* u_r,
    int kc, const int* Hc, const int* u_c,
    int max_nodes,
    int32_t* out_buf, int out_cap,
    int* out_needed,
    int* stats
) {
    AxisState r_st, c_st;
    if (!r_st.init(n, kr, Hr, u_r)) return -2;
    if (!c_st.init(n, kc, Hc, u_c)) return -3;

    SolverCtx ctx;
    ctx.n = n;
    ctx.target = target;
    ctx.max_nodes = max_nodes;
    ctx.out.reserve(4096);

    bool ok = ctx.solve_rec(r_st, c_st);
    if (stats) {
        stats[0] = ctx.nodes_used;
        stats[1] = ctx.cut_leaves;
        stats[2] = ctx.resgrp_leaves;
    }
    if (!ok) return 0;

    int len = (int)ctx.out.size();
    if (out_needed) *out_needed = len;
    if (out_buf == nullptr || len > out_cap) return -1;
    std::memcpy(out_buf, ctx.out.data(), (size_t)len * sizeof(int32_t));

    int vstats[2] = {0, 0};
    int vrc = exact_verify_tree(n, target, kr, Hr, u_r, kc, Hc, u_c, out_buf, len, vstats);
    if (vrc != 0) return -100 + vrc;
    return len;
}

int exact_self_test() {
    // 1. Positive control: n=25, T=91 legal board exists -> MUST return 0!
    {
        uint8_t r25[25], c25[25];
        for (int y = 0; y < 25; ++y) r25[y] = (y < 13) ? 1 : 0;
        for (int x = 0; x < 25; ++x) c25[x] = (x < 6 || (x >= 12 && x < 19)) ? 1 : 0;
        int64_t sc = 0, sl = 0;
        if (exact_check_leaf(25, r25, c25, 6, 7, 91, 1, &sc, &sl) != 0) return -1;
    }
    // 2. Positive control & exact barrier on n=49, (24, 24):
    {
        uint8_t r49[49], c49[49];
        for (int y = 0; y < 49; ++y) r49[y] = (y < 24) ? 1 : 0;
        for (int x = 0; x < 49; ++x) c49[x] = (x < 12 || (x >= 25 && x < 37)) ? 1 : 0;
        int64_t sc = 0, sl = 0;
        if (exact_check_leaf(49, r49, c49, 1, 1, 349, 1, &sc, &sl) != 0) return -2;
        if (exact_check_leaf(49, r49, c49, 13, 12, 349, 1, &sc, &sl) != 0) return -3;
        if (exact_check_leaf(49, r49, c49, 13, 12, 350, 0, &sc, &sl) != 0) return -4;
        if (sc != 8752 || sl != 2) return -5;
        if (exact_check_leaf(49, r49, c49, 13, 12, 350, 1, &sc, &sl) != 2) return -6;
    }
    // 3. Exact barrier on n=49, (24, 25):
    {
        uint8_t r49[49], c49[49];
        for (int y = 0; y < 49; ++y) r49[y] = (y < 24) ? 1 : 0;
        for (int x = 0; x < 49; ++x) c49[x] = (x < 12 || (x >= 24 && x < 37)) ? 1 : 0;
        int64_t sc = 0, sl = 0;
        if (exact_check_leaf(49, r49, c49, 1, 1, 350, 0, &sc, &sl) != 0) return -7;
        if (sc != 700 || sl != 0) return -8;
        if (exact_check_leaf(49, r49, c49, 1, 1, 350, 1, &sc, &sl) != 2) return -9;
    }
    // 4. Reject invalid weights, symbols, fake proofs, and trailing garbage:
    {
        uint8_t r5[5] = {1, 1, 0, 0, 0};
        uint8_t c5[5] = {1, 1, 0, 0, 0};
        if (exact_check_leaf(5, r5, c5, 0, 1, 2, 1, nullptr, nullptr) >= 0) return -10;
        if (exact_check_leaf(5, r5, c5, 1, -1, 2, 1, nullptr, nullptr) >= 0) return -11;
        uint8_t bad[5] = {1, 3, 0, 0, 0};
        if (exact_check_leaf(5, bad, c5, 1, 1, 2, 1, nullptr, nullptr) >= 0) return -12;
        int H1[1] = {5};
        int u1[1] = {3};
        int32_t fake_cut[3] = {1, 1, 1};
        if (exact_verify_tree(5, 2, 1, H1, u1, 1, H1, u1, fake_cut, 3, nullptr) == 0) return -13;
        int32_t trailing[4] = {1, 1, 1, 99};
        if (exact_verify_tree(5, 5, 1, H1, u1, 1, H1, u1, trailing, 4, nullptr) == 0) return -14;
    }
    // 5. Cross-verify accelerated parity/hybrid exact cut bit-for-bit against full cell-vertex reference:
    {
        EvalWork wk1, wk2;
        uint64_t rng = 0x9e3779b97f4a7c15ULL;
        auto next_u = [&]() -> uint64_t {
            rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
            return rng * 2685821657736338717ULL;
        };
        const int test_ns[4] = {8, 13, 20, 29};
        for (int ni = 0; ni < 4; ++ni) {
            const int tn = test_ns[ni];
            const int tgt = (7 * tn * tn) / 48 + 1;
            uint8_t rw[MAX_N], cl[MAX_N];
            for (int trial = 0; trial < 16; ++trial) {
                const bool allow_q = (trial >= 8);
                for (int i = 0; i < tn; ++i) {
                    uint64_t v1 = next_u() % 10, v2 = next_u() % 10;
                    rw[i] = allow_q ? (v1 < 4 ? 0 : (v1 < 8 ? 1 : 2)) : (uint8_t)(v1 & 1);
                    cl[i] = allow_q ? (v2 < 4 ? 0 : (v2 < 8 ? 1 : 2)) : (uint8_t)(v2 & 1);
                }
                const int64_t pw = (int64_t)(1 + (next_u() % 13));
                const int64_t qw = (int64_t)(1 + (next_u() % 13));
                LeafResult r_fast = eval_leaf_exact(tn, rw, cl, pw, qw, tgt, false, 200000, true, &wk1);
                LeafResult r_ref  = eval_leaf_full_ref(tn, rw, cl, pw, qw, tgt, false, 200000, true, wk2);
                if (r_fast.status != r_ref.status || r_fast.score != r_ref.score || r_fast.slack != r_ref.slack) {
                    return -15;
                }
                if (r_fast.status == 0) {
                    // Check legal cut witness value matches score exactly:
                    int64_t cut_obj = pw * (int64_t)r_fast.w_in_cut + qw * (int64_t)r_fast.b_in_cut;
                    if (cut_obj != r_fast.score) return -16;
                }
            }
        }
    }
    return 0;
}

} // extern "C"
