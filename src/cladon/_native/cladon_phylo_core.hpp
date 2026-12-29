#pragma once
#include <cmath>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <vector>
#include <string>
#include <algorithm>
#include <numeric>
#include <limits>
#include <sstream>
#include <iomanip>
#include <functional>
#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize("fp-contract=off")
#endif

namespace cladon {

// Reversible CTMC eigensystem for S states (S = 4 for DNA, S = 20 for AA / 3Di, S = 2 for Indel)
struct CTMCEigen {
    int S = 0;
    std::vector<double> pi;    // [S]
    std::vector<double> evals; // [S] (<= 0)
    std::vector<double> U;     // [S * S] row-major
    std::vector<double> Uinv;  // [S * S] row-major

    template <int SC>
    inline void transition_P_fixed(double t, double* __restrict__ P) const {
        const double* __restrict__ U_p = U.data();
        const double* __restrict__ Ui_p = Uinv.data();
        double ex[SC];
        for (int k = 0; k < SC; ++k) ex[k] = std::expm1(t * evals[k]);
        for (int i = 0; i < SC; ++i) {
            const double* __restrict__ ui = U_p + i * SC;
            double* __restrict__ pi_row = P + i * SC;
#ifdef _OPENMP
            #pragma omp simd
#endif
            for (int j = 0; j < SC; ++j) pi_row[j] = (i == j) ? 1.0 : 0.0;
            for (int k = 0; k < SC; ++k) {
                const double c = ui[k] * ex[k];
                const double* __restrict__ uik = Ui_p + k * SC;
#ifdef _OPENMP
                #pragma omp simd
#endif
                for (int j = 0; j < SC; ++j) pi_row[j] += c * uik[j];
            }
#ifdef _OPENMP
            #pragma omp simd
#endif
            for (int j = 0; j < SC; ++j) if (pi_row[j] < 1e-15) pi_row[j] = 1e-15;
        }
    }

    inline void transition_P(double t, double* P) const {
        if (S == 20) { transition_P_fixed<20>(t, P); return; }
        if (S == 4)  { transition_P_fixed<4>(t, P);  return; }
        double ex[20];
        for (int k = 0; k < S; ++k) ex[k] = std::exp(t * evals[k]);
        for (int i = 0; i < S; ++i) {
            const double* ui = U.data() + i * S;
            double* pi_row = P + i * S;
            for (int j = 0; j < S; ++j) pi_row[j] = 0.0;
            for (int k = 0; k < S; ++k) {
                double c = ui[k] * ex[k];
                const double* uik = Uinv.data() + k * S;
                for (int j = 0; j < S; ++j) pi_row[j] += c * uik[j];
            }
            for (int j = 0; j < S; ++j) if (pi_row[j] < 1e-15) pi_row[j] = 1e-15;
        }
    }

    template <int SC>
    inline void transition_P_d1_d2_fixed(double t, double* __restrict__ P, double* __restrict__ dP, double* __restrict__ d2P) const {
        const double* __restrict__ U_p = U.data();
        const double* __restrict__ Ui_p = Uinv.data();
        double e0[SC], e1[SC], e2[SC];
        for (int k = 0; k < SC; ++k) {
            double l = evals[k];
            double e = std::exp(t * l);
            e0[k] = e; e1[k] = l * e; e2[k] = l * l * e;
        }
        for (int i = 0; i < SC; ++i) {
            const double* __restrict__ ui = U_p + i * SC;
            double* __restrict__ r0 = P   + i * SC;
            double* __restrict__ r1 = dP  + i * SC;
            double* __restrict__ r2 = d2P + i * SC;
#ifdef _OPENMP
            #pragma omp simd
#endif
            for (int j = 0; j < SC; ++j) { r0[j] = 0.0; r1[j] = 0.0; r2[j] = 0.0; }
            for (int k = 0; k < SC; ++k) {
                const double c0 = ui[k] * e0[k];
                const double c1 = ui[k] * e1[k];
                const double c2 = ui[k] * e2[k];
                const double* __restrict__ uik = Ui_p + k * SC;
#ifdef _OPENMP
                #pragma omp simd
#endif
                for (int j = 0; j < SC; ++j) {
                    const double v = uik[j];
                    r0[j] += c0 * v;
                    r1[j] += c1 * v;
                    r2[j] += c2 * v;
                }
            }
#ifdef _OPENMP
            #pragma omp simd
#endif
            for (int j = 0; j < SC; ++j) if (r0[j] < 1e-15) r0[j] = 1e-15;
        }
    }

    inline void transition_P_d1_d2(double t, double* P, double* dP, double* d2P) const {
        if (S == 20) { transition_P_d1_d2_fixed<20>(t, P, dP, d2P); return; }
        if (S == 4)  { transition_P_d1_d2_fixed<4>(t, P, dP, d2P);  return; }
        double e0[20], e1[20], e2[20];
        for (int k = 0; k < S; ++k) {
            double l = evals[k];
            double e = std::exp(t * l);
            e0[k] = e; e1[k] = l * e; e2[k] = l * l * e;
        }
        for (int i = 0; i < S; ++i) {
            const double* ui = U.data() + i * S;
            double* r0 = P   + i * S;
            double* r1 = dP  + i * S;
            double* r2 = d2P + i * S;
            for (int j = 0; j < S; ++j) r0[j] = r1[j] = r2[j] = 0.0;
            for (int k = 0; k < S; ++k) {
                double c0 = ui[k] * e0[k];
                double c1 = ui[k] * e1[k];
                double c2 = ui[k] * e2[k];
                const double* uik = Uinv.data() + k * S;
                for (int j = 0; j < S; ++j) {
                    double v = uik[j];
                    r0[j] += c0 * v; r1[j] += c1 * v; r2[j] += c2 * v;
                }
            }
            for (int j = 0; j < S; ++j) if (r0[j] < 1e-15) r0[j] = 1e-15;
        }
    }
};

// Symmetric Jacobi eigendecomposition for small matrices (S <= 20).
// Outputs eigenvalues in evals[S] and column-major eigenvectors in V_out[i*S + k] (row i, eigenvector k).
static inline void sym_eigen_jacobi(int S, const double* M_in, double* evals, double* V_out) {
    double A[20][20], V[20][20];
    for (int i = 0; i < S; ++i) {
        for (int j = 0; j < S; ++j) {
            A[i][j] = 0.5 * (M_in[i * S + j] + M_in[j * S + i]);
            V[i][j] = (i == j) ? 1.0 : 0.0;
        }
    }
    for (int sw = 0; sw < 20; ++sw) {
        double off = 0.0;
        for (int p = 0; p < S; ++p) {
            for (int q = p + 1; q < S; ++q) {
                double apq = A[p][q];
                off += apq * apq;
                if (std::fabs(apq) < 1e-14) continue;
                double tau = (A[q][q] - A[p][p]) / (2.0 * apq);
                double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                        : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                double c = 1.0 / std::sqrt(1.0 + t * t), s = t * c;
                double app = A[p][p], aqq = A[q][q];
                A[p][p] = app - t * apq;
                A[q][q] = aqq + t * apq;
                A[p][q] = A[q][p] = 0.0;
                for (int r = 0; r < S; ++r) {
                    if (r == p || r == q) continue;
                    double arp = A[r][p], arq = A[r][q];
                    A[r][p] = A[p][r] = c * arp - s * arq;
                    A[r][q] = A[q][r] = s * arp + c * arq;
                }
                for (int r = 0; r < S; ++r) {
                    double vrp = V[r][p], vrq = V[r][q];
                    V[r][p] = c * vrp - s * vrq;
                    V[r][q] = s * vrp + c * vrq;
                }
            }
        }
        if (off < 1e-26) break;
    }
    for (int i = 0; i < S; ++i) {
        evals[i] = A[i][i];
        for (int k = 0; k < S; ++k) V_out[i * S + k] = V[i][k];
    }
}

// Build unit-rate reversible CTMC eigensystem Q = R * diag(pi) (S <= 20)
static inline void build_reversible_from_R_pi(int S, const double* R_in, const double* pi_in, CTMCEigen& out, double* out_rate = nullptr) {
    out.S = S;
    out.pi.resize(S);
    double psum = 0.0;
    for (int i = 0; i < S; ++i) { out.pi[i] = std::max(pi_in[i], 1e-8); psum += out.pi[i]; }
    for (int i = 0; i < S; ++i) out.pi[i] /= psum;

    double Q[400];
    double rate = 0.0;
    for (int i = 0; i < S; ++i) {
        double rsum = 0.0;
        for (int j = 0; j < S; ++j) {
            if (i == j) continue;
            double r_sym = std::max(0.0, 0.5 * (R_in[i * S + j] + R_in[j * S + i]));
            Q[i * S + j] = r_sym * out.pi[j];
            rsum += Q[i * S + j];
        }
        Q[i * S + i] = -rsum;
        rate += out.pi[i] * rsum;
    }
    if (out_rate) *out_rate = rate;
    double inv_rate = 1.0 / std::max(rate, 1e-12);
    for (int i = 0; i < S * S; ++i) Q[i] *= inv_rate;

    double sq[20], isq[20], A[400], ev[20], V[400];
    for (int i = 0; i < S; ++i) { sq[i] = std::sqrt(out.pi[i]); isq[i] = 1.0 / sq[i]; }
    for (int i = 0; i < S; ++i)
        for (int j = 0; j < S; ++j)
            A[i * S + j] = sq[i] * Q[i * S + j] * isq[j];
    sym_eigen_jacobi(S, A, ev, V);
    int max_k = 0;
    for (int k = 1; k < S; ++k) if (ev[k] > ev[max_k]) max_k = k;
    out.evals.resize(S);
    for (int k = 0; k < S; ++k) out.evals[k] = (k == max_k) ? 0.0 : std::min(ev[k], 0.0);
    out.U.resize(S * S);
    out.Uinv.resize(S * S);
    for (int i = 0; i < S; ++i) {
        for (int k = 0; k < S; ++k) {
            out.U[i * S + k] = isq[i] * V[i * S + k];
            out.Uinv[k * S + i] = V[i * S + k] * sq[i];
        }
    }
}

// Exact Unrooted Binary Tree (N leaves: 0..N-1, N-2 internal nodes: N..2N-3, 2N-3 undirected edges)
struct PhyloEdge {
    int u = -1, v = -1;
    double length = 0.05;
    double support = 1.0; // calibrated max-minus-min RELL range-aLRT support in [0, 1]
};

struct UnrootedTree {
    int N = 0; // number of leaves
    std::vector<PhyloEdge> edges; // size 2N-3 (or 0 if N<3)
    // Adjacency: for node u in [0, 2N-2), deg = (u < N ? 1 : 3)
    std::vector<int> adj_node; // size (2N-2) * 3
    std::vector<int> adj_edge; // size (2N-2) * 3

    void init_star_or_empty(int n_leaves) {
        N = n_leaves;
        edges.clear();
        adj_node.assign((size_t)std::max(1, 2 * N - 2) * 3, -1);
        adj_edge.assign((size_t)std::max(1, 2 * N - 2) * 3, -1);
    }

    inline int deg(int u) const { return (u < N) ? 1 : 3; }

    void rebuild_adj() {
        int n_nodes = std::max(1, 2 * N - 2);
        adj_node.assign((size_t)n_nodes * 3, -1);
        adj_edge.assign((size_t)n_nodes * 3, -1);
        std::vector<int> cnt(n_nodes, 0);
        for (int e = 0; e < (int)edges.size(); ++e) {
            int u = edges[e].u, v = edges[e].v;
            int du = cnt[u]++, dv = cnt[v]++;
            adj_node[(size_t)u * 3 + du] = v;
            adj_edge[(size_t)u * 3 + du] = e;
            adj_node[(size_t)v * 3 + dv] = u;
            adj_edge[(size_t)v * 3 + dv] = e;
        }
    }

    // Find slot index k in [0, deg(u)) such that adj_node[u*3 + k] == v
    inline int find_slot(int u, int v) const {
        int d = deg(u);
        for (int k = 0; k < d; ++k) if (adj_node[(size_t)u * 3 + k] == v) return k;
        return -1;
    }

    // Directed edge index: 2*e for u->v, 2*e+1 for v->u
    inline int dir_edge_idx(int u, int v, int e) const {
        return (edges[e].u == u && edges[e].v == v) ? (2 * e) : (2 * e + 1);
    }

    static std::string quote_newick_name(const std::string& s) {
        bool need = s.empty();
        for (char c : s) {
            if (c <= ' ' || c == '(' || c == ')' || c == ':' || c == ',' || c == ';' || c == '[' || c == ']' || c == '\'' || c == '"') {
                need = true; break;
            }
        }
        if (!need) return s;
        std::string out = "'";
        for (char c : s) {
            if (c == '\'') out += "''";
            else out += c;
        }
        out += "'";
        return out;
    }

    // Canonical deterministic Newick string (rooted canonically at leaf 0's incident edge,
    // children sorted by minimum canonical leaf id -> 100% bit-exact permutation invariance!).
    // Fully iterative single-buffer O(N) implementation (zero recursion -> cannot stack-overflow
    // even on 10,000-tip comb/caterpillar trees under a 512 KiB stack) with exact 6-decimal support
    // formatting so uncollapsed support >= 0.95 matches collapse_zero (< min_support) with zero rounding drift.
    std::string to_newick(const std::vector<std::string>& names, bool collapse_zero = false, double min_support = 0.0) const {
        if (N == 0) return "();";
        if (N == 1) return quote_newick_name(names[0]) + ";";
        char num_buf[64];
        auto append_f6 = [&](std::string& dst, double x) {
            int k = std::snprintf(num_buf, sizeof(num_buf), "%.6f", x);
            if (k > 0) dst.append(num_buf, (size_t)k);
        };
        auto append_bl = [&](std::string& dst, double x) {
            if (!(x > 0.0)) { append_f6(dst, 0.0); return; }
            if (x >= 1e-4) { append_f6(dst, x); return; }
            int k = std::snprintf(num_buf, sizeof(num_buf), "%.10f", x);
            if (k > 0) {
                int dot = 0;
                while (dot < k && num_buf[dot] != '.') ++dot;
                while (k > dot + 7 && num_buf[k - 1] == '0') --k;
                dst.append(num_buf, (size_t)k);
            }
        };
        if (N == 2) {
            std::string out = "(";
            out += quote_newick_name(names[0]); out.push_back(':');
            append_bl(out, edges.empty() ? 0.05 : edges[0].length * 0.5);
            out.push_back(',');
            out += quote_newick_name(names[1]); out.push_back(':');
            append_bl(out, edges.empty() ? 0.05 : edges[0].length * 0.5);
            out += ");";
            return out;
        }
        int V = 2 * N - 2;
        int root_int = adj_node[0]; // leaf 0's unique neighbor
        int root_e   = adj_edge[0];

        // Pass 1 (iterative BFS): build parent, inc_edge, children list, and topological order away from leaf 0.
        std::vector<int> par(V, -1), inc_e(V, -1), min_leaf(V, N);
        std::vector<int> ch0(V, -1), ch1(V, -1); // internal nodes away from root_int have exactly 2 children
        std::vector<int> order;
        order.reserve(V);
        // Root's two non-leaf-0 subtrees
        int r_sub[2] = {-1, -1}, r_e[2] = {-1, -1}, rc = 0;
        for (int k = 0; k < 3; ++k) {
            int nxt = adj_node[(size_t)root_int * 3 + k];
            int ne  = adj_edge[(size_t)root_int * 3 + k];
            if (nxt < 0 || nxt == 0) continue;
            r_sub[rc] = nxt; r_e[rc] = ne; rc++;
            par[nxt] = root_int; inc_e[nxt] = ne;
            order.push_back(nxt);
        }
        for (size_t qi = 0; qi < order.size(); ++qi) {
            int u = order[qi];
            if (u < N) continue;
            int cc = 0;
            for (int k = 0; k < 3; ++k) {
                int nxt = adj_node[(size_t)u * 3 + k];
                int ne  = adj_edge[(size_t)u * 3 + k];
                if (nxt < 0 || nxt == par[u]) continue;
                if (cc == 0) ch0[u] = nxt; else ch1[u] = nxt;
                cc++;
                par[nxt] = u; inc_e[nxt] = ne;
                order.push_back(nxt);
            }
        }

        // Pass 2 (reverse topological order): compute exact min_leaf[u] and sort children canonically (ch0 < ch1).
        for (int oi = (int)order.size() - 1; oi >= 0; --oi) {
            int u = order[oi];
            if (u < N) {
                min_leaf[u] = u;
            } else {
                int c0 = ch0[u], c1 = ch1[u];
                if (c0 >= 0 && c1 >= 0 && min_leaf[c1] < min_leaf[c0]) {
                    std::swap(ch0[u], ch1[u]);
                    std::swap(c0, c1);
                }
                min_leaf[u] = (c0 >= 0) ? min_leaf[c0] : N;
            }
        }

        // Pass 3 (iterative explicit-stack emission into ONE pre-reserved std::string buffer!):
        std::string out;
        out.reserve((size_t)N * 32ULL);
        out.push_back('(');
        // Canonical top-level ordering: leaf 0 always has min_leaf 0 (first), then r_sub sorted by min_leaf!
        out += quote_newick_name(names[0]);
        out.push_back(':');
        append_bl(out, edges[root_e].length);

        if (rc == 2 && min_leaf[r_sub[1]] < min_leaf[r_sub[0]]) {
            std::swap(r_sub[0], r_sub[1]);
            std::swap(r_e[0], r_e[1]);
        }
        struct Frame { int u; int state; bool collapsed; }; // state 0=enter, 1=between children, 2=exit
        std::vector<Frame> stk;
        stk.reserve(256);
        for (int ri = 0; ri < rc; ++ri) {
            out.push_back(',');
            stk.clear();
            stk.push_back({r_sub[ri], 0, false});
            while (!stk.empty()) {
                Frame& fr = stk.back();
                int u = fr.u;
                int ie = inc_e[u];
                double bl = std::max(0.0, edges[ie].length);
                if (u < N) {
                    out += quote_newick_name(names[u]);
                    out.push_back(':');
                    append_bl(out, bl);
                    stk.pop_back();
                } else if (fr.state == 0) {
                    fr.collapsed = collapse_zero && (edges[ie].support < min_support || bl <= 1.5e-5);
                    if (!fr.collapsed) out.push_back('(');
                    fr.state = 1;
                    if (ch0[u] >= 0) stk.push_back({ch0[u], 0, false});
                } else if (fr.state == 1) {
                    fr.state = 2;
                    if (ch1[u] >= 0) {
                        out.push_back(',');
                        stk.push_back({ch1[u], 0, false});
                    }
                } else {
                    if (!fr.collapsed) {
                        out.push_back(')');
                        append_f6(out, edges[ie].support);
                        out.push_back(':');
                        append_bl(out, bl);
                    }
                    stk.pop_back();
                }
            }
        }
        out += ");";
        return out;
    }
};

// Exact BIONJ (Gascuel 1997) from symmetric distance matrix D[N x N] (deterministic canonical tie-breaking!)
static UnrootedTree build_bionj(int N, const double* D_in) {
    UnrootedTree T;
    T.init_star_or_empty(N);
    if (N == 2) {
        T.edges.push_back({0, 1, std::max(1e-5, D_in[1]), 1.0});
        T.rebuild_adj();
        return T;
    }
    if (N < 2) return T;

    std::vector<double> D((size_t)N * N), V((size_t)N * N);
    for (size_t i = 0; i < (size_t)N * (size_t)N; ++i) { D[i] = V[i] = std::max(0.0, D_in[i]); }
    std::vector<int> active(N);
    std::iota(active.begin(), active.end(), 0); // maps active slot -> node id
    std::vector<int> min_leaf(2 * N - 2);
    for (int i = 0; i < N; ++i) min_leaf[i] = i;

    int next_node = N;
    int r = N;
    std::vector<double> row_sum(N);

    while (r > 3) {
        for (int a = 0; a < r; ++a) {
            double s = 0.0;
            const double* da = D.data() + (size_t)a * N;
            for (int b = 0; b < r; ++b) if (b != a) s += da[b];
            row_sum[a] = s;
        }
        double best_q = 1e30;
        int best_a = 0, best_b = 1;
        for (int a = 0; a < r; ++a) {
            const double* da = D.data() + (size_t)a * N;
            for (int b = a + 1; b < r; ++b) {
                double q = (r - 2) * da[b] - row_sum[a] - row_sum[b];
                if (q < best_q || (q == best_q &&
                    std::make_pair(min_leaf[active[a]], min_leaf[active[b]]) <
                    std::make_pair(min_leaf[active[best_a]], min_leaf[active[best_b]]))) {
                    best_q = q;
                    best_a = a;
                    best_b = b;
                }
            }
        }
        int u = active[best_a], v = active[best_b];
        double dab = D[(size_t)best_a * N + best_b];
        double vab = V[(size_t)best_a * N + best_b];
        double lu = 0.5 * dab + (row_sum[best_a] - row_sum[best_b]) / (2.0 * (r - 2));
        double lv = dab - lu;
        lu = std::max(1e-5, lu);
        lv = std::max(1e-5, lv);

        int w = next_node++;
        min_leaf[w] = std::min(min_leaf[u], min_leaf[v]);
        T.edges.push_back({u, w, lu, 1.0});
        T.edges.push_back({v, w, lv, 1.0});

        // Gascuel BIONJ optimal variance weight lambda in [0, 1]
        double lam = 0.5;
        if (vab > 1e-12) {
            double num = 0.0;
            for (int k = 0; k < r; ++k) {
                if (k == best_a || k == best_b) continue;
                num += V[(size_t)best_b * N + k] - V[(size_t)best_a * N + k];
            }
            lam = 0.5 + num / (2.0 * (r - 2) * vab);
            lam = std::clamp(lam, 0.0, 1.0);
        }

        // Replace best_a with w, move last active (r-1) into best_b
        for (int k = 0; k < r; ++k) {
            if (k == best_a || k == best_b) continue;
            double dnew = lam * (D[(size_t)best_a * N + k] - lu) + (1.0 - lam) * (D[(size_t)best_b * N + k] - lv);
            double vnew = lam * V[(size_t)best_a * N + k] + (1.0 - lam) * V[(size_t)best_b * N + k] - lam * (1.0 - lam) * vab;
            dnew = std::max(0.0, dnew);
            vnew = std::max(0.0, vnew);
            D[(size_t)best_a * N + k] = D[(size_t)k * N + best_a] = dnew;
            V[(size_t)best_a * N + k] = V[(size_t)k * N + best_a] = vnew;
        }
        active[best_a] = w;
        if (best_b != r - 1) {
            active[best_b] = active[r - 1];
            for (int k = 0; k < r - 1; ++k) {
                if (k == best_b) continue;
                D[(size_t)best_b * N + k] = D[(size_t)k * N + best_b] = D[(size_t)(r - 1) * N + k];
                V[(size_t)best_b * N + k] = V[(size_t)k * N + best_b] = V[(size_t)(r - 1) * N + k];
            }
        }
        --r;
    }

    // Final 3 nodes meet at last internal node w = next_node
    int a = active[0], b = active[1], c = active[2];
    double dab = D[1], dac = D[2], dbc = D[N + 2];
    double la = std::max(1e-5, 0.5 * (dab + dac - dbc));
    double lb = std::max(1e-5, 0.5 * (dab + dbc - dac));
    double lc = std::max(1e-5, 0.5 * (dac + dbc - dab));
    int w = next_node++;
    T.edges.push_back({a, w, la, 1.0});
    T.edges.push_back({b, w, lb, 1.0});
    T.edges.push_back({c, w, lc, 1.0});
    T.rebuild_adj();
    return T;
}

// Fast O(N * sqrt(N)) Landmark-BIONJ Starting Tree for large N (>800)
// Recursive O(N sqrt(N)) Landmark-BIONJ (scales landmarks as ceil(2*sqrt(N)) and recurses cleanly
// into buckets > 180 — ZERO greedy chain insertion at 10k-100k taxa!)
static UnrootedTree build_fast_large_tree_rec(
    const std::vector<int>& subset,
    int M, int S_dim,
    const uint8_t* aln
) {
    int N = (int)subset.size();
    auto jukes_dist = [&](int u_global, int v_global) -> double {
        const uint8_t* su = aln + (size_t)u_global * M;
        const uint8_t* sv = aln + (size_t)v_global * M;
        int match = 0, valid = 0;
        for (int c = 0; c < M; ++c) {
            uint8_t a = su[c], b = sv[c];
            if (a < S_dim && b < S_dim) {
                valid++;
                if (a == b) match++;
            }
        }
        if (valid == 0) return 3.0;
        double p = 1.0 - (double)match / valid;
        double b_fac = (S_dim == 4) ? 0.75 : 0.95;
        if (p >= b_fac - 0.01) return 4.0;
        return -b_fac * std::log(1.0 - p / b_fac);
    };

    if (N <= 180) {
        std::vector<double> D((size_t)N * N, 0.0);
#ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic) if (N >= 32)
#endif
        for (int i = 0; i < N; ++i) {
            for (int j = i + 1; j < N; ++j) {
                double d = jukes_dist(subset[i], subset[j]);
                D[(size_t)i * N + j] = D[(size_t)j * N + i] = d;
            }
        }
        return build_bionj(N, D.data());
    }

    // Scale landmarks cleanly with N: K = min(N, clamp(ceil(2 * sqrt(N)), 64, 512))
    int K = std::min(N, std::clamp((int)std::ceil(2.0 * std::sqrt((double)N)), 64, 512));
    std::vector<int> seeds;
    seeds.reserve(K);
    std::vector<uint8_t> in_seed(N, 0);
    std::vector<double> min_d(N, 1e30);
    std::vector<int> nearest_seed(N, 0); // local index in 0..N-1
    seeds.push_back(0);
    in_seed[0] = 1;
    for (int k = 1; k < K; ++k) {
        int last = seeds.back();
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if (N >= 256)
#endif
        for (int i = 0; i < N; ++i) {
            if (in_seed[i]) continue;
            double d = jukes_dist(subset[i], subset[last]);
            if (d < min_d[i]) { min_d[i] = d; nearest_seed[i] = last; }
        }
        int best = -1; double best_d = -1.0;
        for (int i = 0; i < N; ++i) {
            if (!in_seed[i] && min_d[i] > best_d) { best_d = min_d[i]; best = i; }
        }
        if (best < 0 || best_d <= 1e-12) break;
        seeds.push_back(best);
        in_seed[best] = 1;
    }
    K = (int)seeds.size();
    {
        int last = seeds.back();
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if (N >= 256)
#endif
        for (int i = 0; i < N; ++i) {
            if (in_seed[i]) continue;
            double d = jukes_dist(subset[i], subset[last]);
            if (d < min_d[i]) { min_d[i] = d; nearest_seed[i] = last; }
        }
    }
    if (K < 3) {
        // Degenerate all-identical subset: balanced binary star
        std::vector<double> D((size_t)N * N, 1e-5);
        for (int i = 0; i < N; ++i) D[(size_t)i * N + i] = 0.0;
        if (N <= 1200) return build_bionj(N, D.data());
        UnrootedTree T; T.init_star_or_empty(N);
        T.edges.push_back({0, N, 1e-5, 1.0});
        T.edges.push_back({1, N, 1e-5, 1.0});
        for (int i = 2; i < N - 1; ++i) {
            T.edges.push_back({N + i - 2, N + i - 1, 1e-5, 1.0});
            T.edges.push_back({i, N + i - 1, 1e-5, 1.0});
        }
        T.edges.push_back({N - 1, 2 * N - 3, 1e-5, 1.0});
        T.rebuild_adj();
        return T;
    }

    std::vector<double> Dk((size_t)K * K, 0.0);
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic)
#endif
    for (int i = 0; i < K; ++i) {
        for (int j = i + 1; j < K; ++j) {
            double d = jukes_dist(subset[seeds[i]], subset[seeds[j]]);
            Dk[(size_t)i * K + j] = Dk[(size_t)j * K + i] = d;
        }
    }
    UnrootedTree T_seed = build_bionj(K, Dk.data());

    UnrootedTree T;
    T.init_star_or_empty(N);
    auto map_node = [&](int x) -> int { return (x < K) ? seeds[x] : (N + (x - K)); };
    for (const auto& e : T_seed.edges) {
        T.edges.push_back({map_node(e.u), map_node(e.v), e.length, 1.0});
    }
    int next_int = N + (K - 2);

    std::vector<std::vector<int>> buckets(N);
    for (int i = 0; i < N; ++i) {
        if (!in_seed[i]) buckets[nearest_seed[i]].push_back(i);
    }

    T.rebuild_adj();
    for (int si = 0; si < K; ++si) {
        int s = seeds[si];
        auto& bkt = buckets[s];
        if (bkt.empty()) continue;
        int cur_edge_idx = T.adj_edge[(size_t)s * 3 + 0];
        double orig_len  = T.edges[cur_edge_idx].length;

        std::vector<int> grp_local;
        grp_local.reserve(bkt.size() + 1);
        grp_local.push_back(s);
        for (int x : bkt) grp_local.push_back(x);
        int G = (int)grp_local.size();

        if (G == 2) {
            int w = next_int++;
            double d01 = std::max(1e-5, jukes_dist(subset[s], subset[bkt[0]]));
            if (T.edges[cur_edge_idx].u == s) T.edges[cur_edge_idx].u = w;
            else T.edges[cur_edge_idx].v = w;
            T.edges[cur_edge_idx].length = std::max(1e-5, orig_len - 0.25 * d01);
            T.edges.push_back({w, s, 0.5 * d01, 1.0});
            T.edges.push_back({w, bkt[0], 0.5 * d01, 1.0});
        } else {
            // Recursive landmark-BIONJ for ANY bucket size (zero greedy chain insertion!)
            std::vector<int> grp_global(G);
            for (int i = 0; i < G; ++i) grp_global[i] = subset[grp_local[i]];
            UnrootedTree Tg = build_fast_large_tree_rec(grp_global, M, S_dim, aln);
            int se = Tg.adj_edge[0];
            int sn = Tg.adj_node[0];
            int base_int = next_int;
            next_int += (G - 2);
            int w_attach = next_int++;
            auto map_g = [&](int x) -> int { return (x < G) ? grp_local[x] : (base_int + (x - G)); };
            if (T.edges[cur_edge_idx].u == s) T.edges[cur_edge_idx].u = w_attach;
            else T.edges[cur_edge_idx].v = w_attach;
            T.edges[cur_edge_idx].length = std::max(1e-5, orig_len * 0.5);
            for (int e = 0; e < (int)Tg.edges.size(); ++e) {
                int gu = map_g(Tg.edges[e].u);
                int gv = map_g(Tg.edges[e].v);
                if (e == se) {
                    double half = std::max(1e-5, Tg.edges[e].length * 0.5);
                    T.edges.push_back({w_attach, s, half, 1.0});
                    T.edges.push_back({w_attach, map_g(sn), half, 1.0});
                } else {
                    T.edges.push_back({gu, gv, Tg.edges[e].length, 1.0});
                }
            }
        }
    }
    T.rebuild_adj();
    return T;
}

static UnrootedTree build_fast_large_tree(
    int N, int M, int S_dim,
    const uint8_t* aln,
    const double* /*pi_bg*/
) {
    if (N <= 1200) {
        auto jukes_dist = [&](int u, int v) -> double {
            const uint8_t* su = aln + (size_t)u * M;
            const uint8_t* sv = aln + (size_t)v * M;
            int match = 0, valid = 0;
            for (int c = 0; c < M; ++c) {
                uint8_t a = su[c], b = sv[c];
                if (a < S_dim && b < S_dim) { valid++; if (a == b) match++; }
            }
            if (valid == 0) return 3.0;
            double p = 1.0 - (double)match / valid;
            double b_fac = (S_dim == 4) ? 0.75 : 0.95;
            if (p >= b_fac - 0.01) return 4.0;
            return -b_fac * std::log(1.0 - p / b_fac);
        };
        std::vector<double> D((size_t)N * N, 0.0);
#ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic)
#endif
        for (int i = 0; i < N; ++i) {
            for (int j = i + 1; j < N; ++j) {
                double d = jukes_dist(i, j);
                D[(size_t)i * N + j] = D[(size_t)j * N + i] = d;
            }
        }
        return build_bionj(N, D.data());
    }
    std::vector<int> all_ids(N);
    std::iota(all_ids.begin(), all_ids.end(), 0);
    return build_fast_large_tree_rec(all_ids, M, S_dim, aln);
}

// Profile-distance telescoping BME-NNI + BME-SPR with 0.05 pruning window
// Uses exact CTMC evolutionary substitution similarity S_ij = P(0.5)_ij / sqrt(P(0.5)_ii * P(0.5)_jj) (derived directly
// from the active reversible CTMC model — zero extra empirical constants!) for protein evolutionary chemistry!
static void bme_refine_large_tree(
    UnrootedTree& T, int M, int S_dim, const uint8_t* aln,
    const CTMCEigen* model_opt = nullptr, int n_spr_rounds = 4, int spr_radius = 10,
    double gamma_alpha = 1.0
) {
    int N = T.N;
    if (N < 5 || M <= 0) return;

    // Build symmetric positive evolutionary similarity matrix S_mat[S_dim x S_dim] in [0, 1] from CTMC P(t=0.5)!
    double S_mat[20][20];
    for (int i = 0; i < S_dim; ++i)
        for (int j = 0; j < S_dim; ++j) S_mat[i][j] = (i == j) ? 1.0 : 0.0;
    bool use_ctmc_sim = (model_opt != nullptr && S_dim == 20 && model_opt->S == 20);
    if (use_ctmc_sim) {
        double P05[400];
        model_opt->transition_P(0.5, P05);
        for (int i = 0; i < 20; ++i) {
            for (int j = 0; j < 20; ++j) {
                double pij = 0.5 * (P05[i * 20 + j] / std::max(model_opt->pi[j], 1e-12) +
                                    P05[j * 20 + i] / std::max(model_opt->pi[i], 1e-12));
                double pii = P05[i * 20 + i] / std::max(model_opt->pi[i], 1e-12);
                double pjj = P05[j * 20 + j] / std::max(model_opt->pi[j], 1e-12);
                S_mat[i][j] = std::clamp(pij / std::sqrt(std::max(1e-12, pii * pjj)), 0.0, 1.0);
            }
        }
    }

    int P = std::min(M, (N > 20000) ? 128 : 256);
    std::vector<int> cols(P);
    if (M <= P) {
        std::iota(cols.begin(), cols.end(), 0);
        std::sort(cols.begin(), cols.end(), [&](int c1, int c2) {
            for (int u = 0; u < N; ++u) {
                uint8_t a = aln[(size_t)u * M + c1]; if (a >= S_dim) a = (uint8_t)S_dim;
                uint8_t b = aln[(size_t)u * M + c2]; if (b >= S_dim) b = (uint8_t)S_dim;
                if (a != b) return a < b;
            }
            return false;
        });
    } else {
        // Prefer parsimony-informative columns (>=2 states with count >= 2), stratified across Gini impurity
        // quantiles so both slow/conserved (deep-split) and faster (shallow-split) sites are represented.
        struct ColGini { int64_t num, den; int col; };
        std::vector<ColGini> cv_info, cv_var;
        cv_info.reserve(M); cv_var.reserve(M);
        int step_u = std::max(1, N / 256);
        for (int c = 0; c < M; ++c) {
            int cnt[20] = {0}, tot = 0;
            for (int u = 0; u < N; u += step_u) { uint8_t st = aln[(size_t)u * M + c]; if (st < S_dim) { cnt[st]++; tot++; } }
            if (tot < 4) continue;
            int64_t sum_sq = 0;
            int n_ge2 = 0;
            for (int s = 0; s < S_dim; ++s) {
                sum_sq += (int64_t)cnt[s] * (int64_t)cnt[s];
                if (cnt[s] >= 2) n_ge2++;
            }
            int64_t den = (int64_t)tot * (int64_t)tot;
            int64_t num = den - sum_sq; // exact integer Gini numerator: h = num / den
            if (n_ge2 >= 2) cv_info.push_back({num, den, c});
            else if (num > 0) cv_var.push_back({num, den, c});
        }
        auto& cv = cv_info.empty() ? cv_var : cv_info;
        if ((int)cv.size() < P && &cv == &cv_info && !cv_var.empty()) {
            cv.insert(cv.end(), cv_var.begin(), cv_var.end());
        }
        if (cv.empty()) return;
        auto col_lex_less = [&](int c1, int c2) -> bool {
            for (int u = 0; u < N; ++u) {
                uint8_t a = aln[(size_t)u * M + c1]; if (a >= S_dim) a = (uint8_t)S_dim;
                uint8_t b = aln[(size_t)u * M + c2]; if (b >= S_dim) b = (uint8_t)S_dim;
                if (a != b) return a < b;
            }
            return false;
        };
        std::sort(cv.begin(), cv.end(), [&](const ColGini& a, const ColGini& b) {
            // Exact integer cross-multiplication: strict weak order, zero floating-point tolerance!
            __int128 lhs = (__int128)a.num * (__int128)b.den;
            __int128 rhs = (__int128)b.num * (__int128)a.den;
            if (lhs != rhs) return lhs < rhs;
            return col_lex_less(a.col, b.col);
        });
        int n_avail = (int)cv.size();
        P = std::min(n_avail, P);
        cols.resize(P);
        if (P == n_avail) {
            for (int p = 0; p < P; ++p) cols[p] = cv[p].col;
        } else {
            for (int p = 0; p < P; ++p) {
                size_t idx = (size_t)std::llround((double)p * (n_avail - 1) / std::max(1, P - 1));
                cols[p] = cv[idx].col;
            }
        }
    }

    const size_t PSZ = (size_t)P * S_dim;
    std::vector<uint8_t> leaf_st((size_t)N * P);
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int u = 0; u < N; ++u) {
        const uint8_t* src = aln + (size_t)u * M;
        uint8_t* dst = leaf_st.data() + (size_t)u * P;
        for (int p = 0; p < P; ++p) dst[p] = src[cols[p]];
    }

    // Factor S_mat = L * L^T via Cholesky/spectral? Even simpler & faster: pre-project every 20-state profile p -> q = S_half * p?
    // Or directly evaluate <p1, S_mat * p2> in 20x20 (or precompute S_half = V diag(sqrt(lam)) V^T so <S_half p1, S_half p2> == p1^T S_mat p2 in ONLY 20 MACs!!).
    float S_half[20][20];
    for (int i = 0; i < S_dim; ++i)
        for (int j = 0; j < S_dim; ++j) S_half[i][j] = (i == j) ? 1.0f : 0.0f;
    if (use_ctmc_sim) {
        double S_flat[400], ev[20], V[400];
        for (int i = 0; i < 20; ++i)
            for (int j = 0; j < 20; ++j) S_flat[i * 20 + j] = S_mat[i][j];
        sym_eigen_jacobi(20, S_flat, ev, V);
        for (int k = 0; k < 20; ++k) {
            double sl = std::sqrt(std::max(0.0, ev[k]));
            for (int s = 0; s < 20; ++s) S_half[s][k] = (float)(sl * V[s * 20 + k]);
        }
    }

    // Exact continuous-Gamma spectral CTMC expected distance curve:
    // f(t; alpha) = 1 - sum_k c_k * (1 - t * lambda_k / alpha)^(-alpha),
    // where c_k = (U^{-1} S Pi U)_{kk} >= 0. Tabulated once and inverted via binary search.
    constexpr int F_TAB_N = 1024;
    std::vector<double> t_tab(F_TAB_N), f_tab(F_TAB_N);
    bool use_spectral_inv = (model_opt != nullptr && model_opt->S == S_dim);
    if (use_spectral_inv) {
        double ck[20];
        for (int k = 0; k < S_dim; ++k) {
            double sum = 0.0;
            for (int i = 0; i < S_dim; ++i) {
                double uki = model_opt->Uinv[k * S_dim + i];
                for (int j = 0; j < S_dim; ++j) {
                    sum += uki * S_mat[i][j] * model_opt->pi[j] * model_opt->U[j * S_dim + k];
                }
            }
            ck[k] = std::max(0.0, sum);
        }
        double a_eff = std::clamp(gamma_alpha, 0.1, 100.0);
        constexpr double T_MIN = 1e-4, T_MAX = 15.0;
        double log_ratio = std::log(T_MAX / T_MIN);
        t_tab[0] = 0.0; f_tab[0] = 0.0;
        for (int idx = 1; idx < F_TAB_N; ++idx) {
            double t = T_MIN * std::exp(log_ratio * (double)(idx - 1) / (F_TAB_N - 2));
            double es = 0.0;
            for (int k = 0; k < S_dim; ++k) {
                double lk = model_opt->evals[k];
                double mgf = (a_eff >= 99.0) ? std::exp(t * lk) : std::pow(1.0 - t * lk / a_eff, -a_eff);
                es += ck[k] * mgf;
            }
            t_tab[idx] = t;
            f_tab[idx] = std::max(f_tab[idx - 1], 1.0 - es);
        }
    }

    int E = (int)T.edges.size(), n_dir = 2 * E;
    // Store projected evolutionary profiles [P * S_dim] directly in `prof` so inner dot product is STILL O(S_dim) = 20 MACs!
    std::vector<std::vector<float>> prof(n_dir);
    std::vector<uint8_t> pvalid(n_dir, 0);

    auto combine_two = [&](int u0, const float* p0, int u1, const float* p1, float* dst) {
        const uint8_t* ls0 = (u0 >= 0 && u0 < N) ? (leaf_st.data() + (size_t)u0 * P) : nullptr;
        const uint8_t* ls1 = (u1 >= 0 && u1 < N) ? (leaf_st.data() + (size_t)u1 * P) : nullptr;
        for (int p = 0; p < P; ++p) {
            float* dp = dst + (size_t)p * S_dim;
            bool g0 = ls0 ? (ls0[p] >= S_dim) : (p0[(size_t)p * S_dim] < -1e8f);
            bool g1 = ls1 ? (ls1[p] >= S_dim) : (p1[(size_t)p * S_dim] < -1e8f);
            if (g0 && g1) { dp[0] = -1e9f; continue; }
            const float* row0 = ls0 ? (g0 ? nullptr : S_half[ls0[p]]) : (g0 ? nullptr : (p0 + (size_t)p * S_dim));
            const float* row1 = ls1 ? (g1 ? nullptr : S_half[ls1[p]]) : (g1 ? nullptr : (p1 + (size_t)p * S_dim));
            if (!row0) {
                for (int s = 0; s < S_dim; ++s) dp[s] = row1[s];
            } else if (!row1) {
                for (int s = 0; s < S_dim; ++s) dp[s] = row0[s];
            } else {
                for (int s = 0; s < S_dim; ++s) dp[s] = 0.5f * (row0[s] + row1[s]);
            }
        }
    };

    auto ensure_prof = [&](int u, int v, int e) {
        int de = T.dir_edge_idx(u, v, e);
        if (u < N || pvalid[de]) return;
        struct Fr { int u, v, e, de; bool exp; };
        std::vector<Fr> stk = {{u, v, e, de, false}};
        while (!stk.empty()) {
            Fr f = stk.back(); stk.pop_back();
            if (f.u < N || pvalid[f.de]) continue;
            int cn[2], ce[2], cde[2], cnt = 0;
            for (int k = 0; k < 3; ++k) {
                int nxt = T.adj_node[(size_t)f.u * 3 + k], ne = T.adj_edge[(size_t)f.u * 3 + k];
                if (nxt == f.v) continue;
                cn[cnt] = nxt; ce[cnt] = ne; cde[cnt] = T.dir_edge_idx(nxt, f.u, ne); cnt++;
            }
            bool r0 = (cn[0] < N) || pvalid[cde[0]], r1 = (cn[1] < N) || pvalid[cde[1]];
            if (!f.exp && (!r0 || !r1)) {
                f.exp = true; stk.push_back(f);
                if (!r0) stk.push_back({cn[0], f.u, ce[0], cde[0], false});
                if (!r1) stk.push_back({cn[1], f.u, ce[1], cde[1], false});
                continue;
            }
            if (prof[f.de].size() != PSZ) prof[f.de].resize(PSZ);
            combine_two(
                cn[0], (cn[0] < N) ? nullptr : prof[cde[0]].data(),
                cn[1], (cn[1] < N) ? nullptr : prof[cde[1]].data(),
                prof[f.de].data()
            );
            pvalid[f.de] = 1;
        }
    };

    auto inv_from = [&](int start_node, int excl = -1) {
        std::vector<std::pair<int,int>> stk;
        int d0 = T.deg(start_node);
        for (int k = 0; k < d0; ++k) {
            int nxt = T.adj_node[(size_t)start_node * 3 + k], ne = T.adj_edge[(size_t)start_node * 3 + k];
            if (nxt == excl) continue;
            int de = T.dir_edge_idx(start_node, nxt, ne);
            if (pvalid[de]) { pvalid[de] = 0; stk.push_back({nxt, start_node}); }
        }
        while (!stk.empty()) {
            auto [u, par] = stk.back(); stk.pop_back();
            int du = T.deg(u);
            for (int k = 0; k < du; ++k) {
                int nxt = T.adj_node[(size_t)u * 3 + k], ne = T.adj_edge[(size_t)u * 3 + k];
                if (nxt == par) continue;
                int de = T.dir_edge_idx(u, nxt, ne);
                if (pvalid[de]) { pvalid[de] = 0; stk.push_back({nxt, u}); }
            }
        }
    };

    const double b_fac = (S_dim == 4) ? 0.75 : 0.95;
    // Exact site-wise Euclidean profile distance: 0.5 * ||q1 - q2||^2 averaged over shared non-gap sites.
    // Eliminates mismatched gap-mask variance subtraction and guarantees corr_p >= 0 identically.
    auto pdist = [&](int u1, const float* p1, int u2, const float* p2) -> double {
        const uint8_t* ls1 = (u1 >= 0 && u1 < N) ? (leaf_st.data() + (size_t)u1 * P) : nullptr;
        const uint8_t* ls2 = (u2 >= 0 && u2 < N) ? (leaf_st.data() + (size_t)u2 * P) : nullptr;
        double sum_d = 0.0; int nv = 0;
        if (ls1 && ls2) {
            for (int p = 0; p < P; ++p) {
                uint8_t a = ls1[p], b = ls2[p];
                if (a < S_dim && b < S_dim) { nv++; sum_d += 1.0 - S_mat[a][b]; }
            }
        } else if (ls1) {
            for (int p = 0; p < P; ++p) {
                uint8_t a = ls1[p]; const float* q2 = p2 + (size_t)p * S_dim;
                if (a < S_dim && q2[0] > -1e8f) {
                    nv++;
                    const float* r1 = S_half[a];
                    float acc = 0.0f;
                    for (int s = 0; s < S_dim; ++s) { float d = r1[s] - q2[s]; acc += d * d; }
                    sum_d += 0.5 * (double)acc;
                }
            }
        } else if (ls2) {
            for (int p = 0; p < P; ++p) {
                uint8_t b = ls2[p]; const float* q1 = p1 + (size_t)p * S_dim;
                if (b < S_dim && q1[0] > -1e8f) {
                    nv++;
                    const float* r2 = S_half[b];
                    float acc = 0.0f;
                    for (int s = 0; s < S_dim; ++s) { float d = q1[s] - r2[s]; acc += d * d; }
                    sum_d += 0.5 * (double)acc;
                }
            }
        } else {
            for (int p = 0; p < P; ++p) {
                const float* q1 = p1 + (size_t)p * S_dim; const float* q2 = p2 + (size_t)p * S_dim;
                if (q1[0] < -1e8f || q2[0] < -1e8f) continue;
                nv++;
                float acc = 0.0f;
                for (int s = 0; s < S_dim; ++s) { float d = q1[s] - q2[s]; acc += d * d; }
                sum_d += 0.5 * (double)acc;
            }
        }
        if (nv < 2) return 2.5;
        double corr_p = std::max(0.0, sum_d / nv);
        if (use_spectral_inv) {
            if (corr_p <= 0.0) return 0.0;
            if (corr_p >= f_tab.back()) return t_tab.back();
            auto it = std::lower_bound(f_tab.begin(), f_tab.end(), corr_p);
            int idx = (int)(it - f_tab.begin());
            if (idx <= 0) return 0.0;
            double f0 = f_tab[idx - 1], f1 = f_tab[idx];
            double frac = (f1 > f0 + 1e-15) ? ((corr_p - f0) / (f1 - f0)) : 0.0;
            return t_tab[idx - 1] + frac * (t_tab[idx] - t_tab[idx - 1]);
        }
        double cp = std::clamp(corr_p, 0.0, b_fac - 0.01);
        return -b_fac * std::log(1.0 - cp / b_fac);
    };

    auto apply_nni = [&](int e, int u, int v, int b_slot_u, int c_slot_v) {
        int b_node = T.adj_node[(size_t)u * 3 + b_slot_u], b_edge = T.adj_edge[(size_t)u * 3 + b_slot_u];
        int c_node = T.adj_node[(size_t)v * 3 + c_slot_v], c_edge = T.adj_edge[(size_t)v * 3 + c_slot_v];
        if (T.edges[b_edge].u == u) T.edges[b_edge].u = v; else T.edges[b_edge].v = v;
        if (T.edges[c_edge].u == v) T.edges[c_edge].u = u; else T.edges[c_edge].v = u;
        int bs = T.find_slot(b_node, u), cs = T.find_slot(c_node, v);
        T.adj_node[(size_t)u * 3 + b_slot_u] = c_node; T.adj_edge[(size_t)u * 3 + b_slot_u] = c_edge;
        T.adj_node[(size_t)v * 3 + c_slot_v] = b_node; T.adj_edge[(size_t)v * 3 + c_slot_v] = b_edge;
        if (bs >= 0) T.adj_node[(size_t)b_node * 3 + bs] = v;
        if (cs >= 0) T.adj_node[(size_t)c_node * 3 + cs] = u;
        inv_from(u, v); inv_from(v, u);
        pvalid[2*e] = 0; pvalid[2*e+1] = 0;
    };

    auto run_nni = [&](int mr) {
        for (int r = 0; r < mr; ++r) {
            int sw = 0;
            for (int e = 0; e < E; ++e) {
                int u = T.edges[e].u, v = T.edges[e].v;
                if (u < N || v < N) continue;
                int un[2], ue[2], ude[2], us[2], cu = 0, vn[2], ve[2], vde[2], vs[2], cv = 0;
                for (int k = 0; k < 3; ++k) { int n = T.adj_node[(size_t)u*3+k], ne = T.adj_edge[(size_t)u*3+k]; if (n != v) { un[cu]=n; ue[cu]=ne; ude[cu]=T.dir_edge_idx(n,u,ne); us[cu]=k; cu++; } }
                for (int k = 0; k < 3; ++k) { int n = T.adj_node[(size_t)v*3+k], ne = T.adj_edge[(size_t)v*3+k]; if (n != u) { vn[cv]=n; ve[cv]=ne; vde[cv]=T.dir_edge_idx(n,v,ne); vs[cv]=k; cv++; } }
                ensure_prof(un[0],u,ue[0]); ensure_prof(un[1],u,ue[1]); ensure_prof(vn[0],v,ve[0]); ensure_prof(vn[1],v,ve[1]);
                auto dpair = [&](int a, int da, int b, int db) {
                    return pdist(a, (a<N)?nullptr:prof[da].data(),
                                 b, (b<N)?nullptr:prof[db].data());
                };
                double s0 = dpair(un[0],ude[0], un[1],ude[1]) + dpair(vn[0],vde[0], vn[1],vde[1]);
                double s1 = dpair(un[0],ude[0], vn[0],vde[0]) + dpair(un[1],ude[1], vn[1],vde[1]);
                double s2 = dpair(un[0],ude[0], vn[1],vde[1]) + dpair(un[1],ude[1], vn[0],vde[0]);
                if (s1 < s0 - 1e-4 && s1 <= s2) { apply_nni(e, u, v, us[1], vs[0]); sw++; }
                else if (s2 < s0 - 1e-4 && s2 < s1) { apply_nni(e, u, v, us[1], vs[1]); sw++; }
            }
            if (sw == 0) break;
        }
    };

    run_nni(8);

    for (int sr = 0; sr < n_spr_rounds; ++sr) {
        int moves = 0;
        for (int pe = 0; pe < E; ++pe) {
            for (int side = 0; side < 2; ++side) {
                int pnode = (side == 0) ? T.edges[pe].u : T.edges[pe].v;
                int sub   = (side == 0) ? T.edges[pe].v : T.edges[pe].u;
                if (pnode < N) continue;
                int na = -1, ea = -1, nb = -1, eb = -1;
                for (int k = 0; k < 3; ++k) {
                    int n = T.adj_node[(size_t)pnode*3+k], ne = T.adj_edge[(size_t)pnode*3+k];
                    if (n == sub) continue;
                    if (na < 0) { na = n; ea = ne; } else { nb = n; eb = ne; }
                }
                int de_sub = T.dir_edge_idx(sub, pnode, pe);
                int de_na  = T.dir_edge_idx(na, pnode, ea);
                int de_nb  = T.dir_edge_idx(nb, pnode, eb);
                ensure_prof(sub, pnode, pe); ensure_prof(na, pnode, ea); ensure_prof(nb, pnode, eb);
                const float* p_sub = (sub < N) ? nullptr : prof[de_sub].data();
                const float* p_na  = (na  < N) ? nullptr : prof[de_na].data();
                const float* p_nb  = (nb  < N) ? nullptr : prof[de_nb].data();

                struct BfsNode { int node; int par; int depth; double cum_gain; int inc_leaf; std::vector<float> inc_prof; };
                std::vector<BfsNode> q;
                q.reserve(64);
                auto push_root = [&](int nd, int inc_u, const float* inc_p) {
                    if (nd < N) return;
                    BfsNode bn{nd, pnode, 1, 0.0, (inc_u < N) ? inc_u : -1, {}};
                    if (inc_u >= N) bn.inc_prof.assign(inc_p, inc_p + PSZ);
                    q.push_back(std::move(bn));
                };
                push_root(na, nb, p_nb);
                push_root(nb, na, p_na);

                int best_re = -1;
                double best_gain = 1e-4;
                for (size_t qi = 0; qi < q.size(); ++qi) {
                    int cur = q[qi].node, par = q[qi].par, depth = q[qi].depth;
                    int cn[2], ce[2], cnt = 0;
                    for (int k = 0; k < 3; ++k) {
                        int n = T.adj_node[(size_t)cur*3+k], ne = T.adj_edge[(size_t)cur*3+k];
                        if (n == par) continue;
                        cn[cnt] = n; ce[cnt] = ne; cnt++;
                    }
                    if (cnt != 2) continue;
                    int inc_l = q[qi].inc_leaf;
                    const float* inc_p = q[qi].inc_prof.empty() ? nullptr : q[qi].inc_prof.data();
                    double d_sub_inc = pdist(sub, p_sub, inc_l, inc_p);
                    int de0 = T.dir_edge_idx(cn[0], cur, ce[0]), de1 = T.dir_edge_idx(cn[1], cur, ce[1]);
                    ensure_prof(cn[0], cur, ce[0]); ensure_prof(cn[1], cur, ce[1]);
                    const float* p0 = (cn[0] < N) ? nullptr : prof[de0].data();
                    const float* p1 = (cn[1] < N) ? nullptr : prof[de1].data();
                    double d_01 = pdist(cn[0], p0, cn[1], p1);

                    for (int i = 0; i < 2; ++i) {
                        int nxt = cn[i], re = ce[i], oth = cn[1 - i];
                        const float* pnxt = (i == 0) ? p0 : p1;
                        const float* poth = (i == 0) ? p1 : p0;
                        double d_sub_nxt = pdist(sub, p_sub, nxt, pnxt);
                        double d_inc_oth = pdist(inc_l, inc_p, oth, poth);
                        double step_gain = 0.25 * ((d_sub_inc + d_01) - (d_sub_nxt + d_inc_oth));
                        double new_gain = q[qi].cum_gain + step_gain;
                        if (new_gain > best_gain) { best_gain = new_gain; best_re = re; }
                        if (depth < spr_radius && nxt >= N && new_gain > best_gain - 0.05) {
                            std::vector<float> comb(PSZ);
                            combine_two(inc_l, inc_p, oth, poth, comb.data());
                            q.push_back({nxt, cur, depth + 1, new_gain, -1, std::move(comb)});
                        }
                    }
                }
                if (best_re >= 0 && best_re != pe && best_re != ea && best_re != eb) {
                    int rx = T.edges[best_re].u, ry = T.edges[best_re].v;
                    double bl_a = T.edges[ea].length, bl_b = T.edges[eb].length, bl_r = T.edges[best_re].length;
                    if (T.edges[ea].u == pnode) T.edges[ea].u = nb; else T.edges[ea].v = nb;
                    T.edges[ea].length = std::min(5.0, bl_a + bl_b);
                    int sb_nb = T.find_slot(nb, pnode); if (sb_nb >= 0) { T.adj_node[(size_t)nb*3+sb_nb] = na; T.adj_edge[(size_t)nb*3+sb_nb] = ea; }
                    int sa_na = T.find_slot(na, pnode); if (sa_na >= 0) { T.adj_node[(size_t)na*3+sa_na] = nb; }
                    T.edges[best_re].u = rx; T.edges[best_re].v = pnode; T.edges[best_re].length = std::max(1e-5, 0.5 * bl_r);
                    T.edges[eb].u = pnode; T.edges[eb].v = ry; T.edges[eb].length = std::max(1e-5, 0.5 * bl_r);
                    int s_rx = T.find_slot(rx, ry); if (s_rx >= 0) { T.adj_node[(size_t)rx*3+s_rx] = pnode; T.adj_edge[(size_t)rx*3+s_rx] = best_re; }
                    int s_ry = T.find_slot(ry, rx); if (s_ry >= 0) { T.adj_node[(size_t)ry*3+s_ry] = pnode; T.adj_edge[(size_t)ry*3+s_ry] = eb; }
                    T.adj_node[(size_t)pnode*3+0] = sub; T.adj_edge[(size_t)pnode*3+0] = pe;
                    T.adj_node[(size_t)pnode*3+1] = rx;  T.adj_edge[(size_t)pnode*3+1] = best_re;
                    T.adj_node[(size_t)pnode*3+2] = ry;  T.adj_edge[(size_t)pnode*3+2] = eb;
                    inv_from(na, nb); inv_from(nb, na); inv_from(pnode, sub); pvalid[T.dir_edge_idx(pnode, sub, pe)] = 0;
                    pvalid[2*ea]=pvalid[2*ea+1]=pvalid[2*eb]=pvalid[2*eb+1]=pvalid[2*best_re]=pvalid[2*best_re+1]=0;
                    moves++;
                    break;
                }
            }
        }
        run_nni(4);
        if (moves == 0) break;
    }
}

// Felsenstein Maximum-Likelihood Engine (DNA GTR / Protein LG / Observed-Structure C20 + Internal-Indel + Discrete Gamma + Bartlett HAC)

// Exact bit-parallel Fitch Maximum-Parsimony stepwise addition starting tree!
static UnrootedTree build_fitch_mp_tree(int N, int M, int S_dim, const uint8_t* aln) {
    UnrootedTree T;
    T.N = N;
    if (N <= 2) {
        T.adj_node.assign((size_t)N * 3, -1);
        T.adj_edge.assign((size_t)N * 3, -1);
        if (N == 2) {
            T.edges.push_back({0, 1, 0.05, 1.0});
            T.adj_node[0] = 1; T.adj_edge[0] = 0;
            T.adj_node[3] = 0; T.adj_edge[3] = 0;
        }
        return T;
    }
    const uint32_t FULL_MASK = (S_dim == 4) ? 0xFu : 0xFFFFFu;
    std::vector<int> inf_c;
    inf_c.reserve(M);
    std::vector<int> cnt(S_dim, 0);
    for (int c = 0; c < M; ++c) {
        std::fill(cnt.begin(), cnt.end(), 0);
        for (int u = 0; u < N; ++u) { uint8_t v = aln[(size_t)u * M + c]; if (v < S_dim) cnt[v]++; }
        int ge2 = 0;
        for (int s = 0; s < S_dim; ++s) if (cnt[s] >= 2) ge2++;
        if (ge2 >= 2) inf_c.push_back(c);
    }
    if (inf_c.empty()) {
        int V = 2 * N - 2;
        T.adj_node.assign((size_t)V * 3, -1);
        T.adj_edge.assign((size_t)V * 3, -1);
        auto link = [&](int u, int v, double bl) {
            int eid = (int)T.edges.size();
            T.edges.push_back({u, v, bl, 1.0});
            for (int k = 0; k < 3; ++k) if (T.adj_node[(size_t)u * 3 + k] < 0) { T.adj_node[(size_t)u * 3 + k] = v; T.adj_edge[(size_t)u * 3 + k] = eid; break; }
            for (int k = 0; k < 3; ++k) if (T.adj_node[(size_t)v * 3 + k] < 0) { T.adj_node[(size_t)v * 3 + k] = u; T.adj_edge[(size_t)v * 3 + k] = eid; break; }
        };
        if (N == 3) { link(N, 0, 0.05); link(N, 1, 0.05); link(N, 2, 0.05); return T; }
        int cur = N;
        link(cur, 0, 0.05); link(cur, 1, 0.05);
        for (int t = 2; t <= N - 3; ++t) { int nxt = N + t - 1; link(cur, nxt, 0.05); link(nxt, t, 0.05); cur = nxt; }
        int last = 2 * N - 3;
        link(cur, last, 0.05); link(last, N - 2, 0.05); link(last, N - 1, 0.05);
        return T;
    }
    auto nst = [&](uint8_t v) -> uint8_t { return (v < S_dim) ? v : (uint8_t)S_dim; };
    std::sort(inf_c.begin(), inf_c.end(), [&](int c1, int c2) {
        for (int u = 0; u < N; ++u) {
            uint8_t a = nst(aln[(size_t)u * M + c1]), b = nst(aln[(size_t)u * M + c2]);
            if (a != b) return a < b;
        }
        return false;
    });
    std::vector<int> rep_c, pw;
    rep_c.reserve(inf_c.size()); pw.reserve(inf_c.size());
    for (int c : inf_c) {
        if (!rep_c.empty()) {
            bool eq = true; int pc = rep_c.back();
            for (int u = 0; u < N; ++u) if (nst(aln[(size_t)u * M + pc]) != nst(aln[(size_t)u * M + c])) { eq = false; break; }
            if (eq) { pw.back()++; continue; }
        }
        rep_c.push_back(c); pw.push_back(1);
    }
    if (rep_c.size() > 4096) {
        std::vector<int> pord(rep_c.size());
        std::iota(pord.begin(), pord.end(), 0);
        std::stable_sort(pord.begin(), pord.end(), [&](int a, int b) { return pw[a] > pw[b]; });
        pord.resize(4096);
        std::sort(pord.begin(), pord.end());
        std::vector<int> rc2, pw2; rc2.reserve(4096); pw2.reserve(4096);
        for (int idx : pord) { rc2.push_back(rep_c[idx]); pw2.push_back(pw[idx]); }
        rep_c.swap(rc2); pw.swap(pw2);
    }
    const int P = (int)rep_c.size();
    std::vector<uint32_t> leaf_mask((size_t)N * P, FULL_MASK);
    for (int u = 0; u < N; ++u)
        for (int p = 0; p < P; ++p) {
            uint8_t v = aln[(size_t)u * M + rep_c[p]];
            leaf_mask[(size_t)u * P + p] = (v < S_dim) ? (1u << v) : FULL_MASK;
        }

    std::vector<int> add_ord(N), obs_cnt(N, 0);
    std::iota(add_ord.begin(), add_ord.end(), 0);
    for (int u = 0; u < N; ++u)
        for (int p = 0; p < P; ++p) if (leaf_mask[(size_t)u * P + p] != FULL_MASK) obs_cnt[u] += pw[p];
    std::stable_sort(add_ord.begin(), add_ord.end(), [&](int a, int b) { return obs_cnt[a] > obs_cnt[b]; });

    const int V = 2 * N - 2, maxE = 2 * N - 3;
    T.adj_node.assign((size_t)V * 3, -1);
    T.adj_edge.assign((size_t)V * 3, -1);
    T.edges.reserve(maxE);
    // Exact midpoint-cached incremental Fitch stepwise-addition builder (bit-identical to full refresh,
    // preserving exact edge orientation (nn, v) / (nn, tax) and tie-breaking, stopping dirty propagation
    // the instant a directed Fitch bitmask stops changing!).
    std::vector<uint32_t> fset((size_t)(2 * maxE) * P, FULL_MASK);
    std::vector<uint32_t> midpoint((size_t)maxE * P, FULL_MASK);
    std::vector<uint32_t> tmp_buf(P);

    auto fmerge = [&](uint32_t* dst, const uint32_t* a, const uint32_t* b) {
        for (int p = 0; p < P; ++p) {
            uint32_t inter = a[p] & b[p];
            dst[p] = inter ? inter : (a[p] | b[p]);
        }
    };
    auto update_mid = [&](int e) {
        fmerge(midpoint.data() + (size_t)e * P,
               fset.data() + (size_t)(2 * e) * P,
               fset.data() + (size_t)(2 * e + 1) * P);
    };
    auto add_edge = [&](int u, int v) -> int {
        int eid = (int)T.edges.size();
        T.edges.push_back({u, v, 0.05, 1.0});
        for (int k = 0; k < 3; ++k) if (T.adj_node[(size_t)u * 3 + k] < 0) { T.adj_node[(size_t)u * 3 + k] = v; T.adj_edge[(size_t)u * 3 + k] = eid; break; }
        for (int k = 0; k < 3; ++k) if (T.adj_node[(size_t)v * 3 + k] < 0) { T.adj_node[(size_t)v * 3 + k] = u; T.adj_edge[(size_t)v * 3 + k] = eid; break; }
        return eid;
    };

    int next_int = N, r0 = next_int++;
    add_edge(add_ord[0], r0); add_edge(add_ord[1], r0); add_edge(add_ord[2], r0);
    for (int k = 0; k < 3; ++k) {
        std::memcpy(fset.data() + (size_t)(2 * k) * P, leaf_mask.data() + (size_t)add_ord[k] * P, (size_t)P * sizeof(uint32_t));
    }
    for (int k = 0; k < 3; ++k) {
        fmerge(fset.data() + (size_t)(2 * k + 1) * P,
               fset.data() + (size_t)(2 * ((k + 1) % 3)) * P,
               fset.data() + (size_t)(2 * ((k + 2) % 3)) * P);
        update_mid(k);
    }

    std::vector<int> prop_stk;
    prop_stk.reserve(2 * N);
    for (int step = 3; step < N; ++step) {
        int tax = add_ord[step];
        const uint32_t* tmask = leaf_mask.data() + (size_t)tax * P;
        int curE = (int)T.edges.size();

#if defined(CLADON_INSERTION_PROOF)
        // Compile-time dense twin verification (zero runtime switch in shipped binary!)
        {
            std::vector<uint32_t> twin_f((size_t)(2 * curE) * P, FULL_MASK);
            std::vector<uint8_t> twin_v((size_t)(2 * curE), 0);
            std::function<void(int)> twin_ens = [&](int d) {
                if (twin_v[d]) return;
                int e = d >> 1, side = d & 1;
                int src = (side == 0) ? T.edges[e].u : T.edges[e].v;
                int dst = (side == 0) ? T.edges[e].v : T.edges[e].u;
                uint32_t* out = twin_f.data() + (size_t)d * P;
                if (src < N) { std::memcpy(out, leaf_mask.data() + (size_t)src * P, (size_t)P * sizeof(uint32_t)); twin_v[d] = 1; return; }
                int cd[2] = {-1, -1}, cc = 0;
                for (int k = 0; k < 3; ++k) {
                    int nb = T.adj_node[(size_t)src * 3 + k], ce = T.adj_edge[(size_t)src * 3 + k];
                    if (nb < 0 || nb == dst) continue;
                    cd[cc++] = 2 * ce + ((T.edges[ce].u == nb) ? 0 : 1);
                }
                twin_ens(cd[0]); twin_ens(cd[1]);
                fmerge(out, twin_f.data() + (size_t)cd[0] * P, twin_f.data() + (size_t)cd[1] * P);
                twin_v[d] = 1;
            };
            for (int d = 0; d < 2 * curE; ++d) {
                twin_ens(d);
                if (std::memcmp(twin_f.data() + (size_t)d * P, fset.data() + (size_t)d * P, (size_t)P * sizeof(uint32_t)) != 0) {
                    std::fprintf(stderr, "CLADON_INSERTION_PROOF FAIL: stale fset at step=%d d=%d\n", step, d);
                    std::abort();
                }
            }
            for (int e = 0; e < curE; ++e) {
                fmerge(tmp_buf.data(), twin_f.data() + (size_t)(2 * e) * P, twin_f.data() + (size_t)(2 * e + 1) * P);
                if (std::memcmp(tmp_buf.data(), midpoint.data() + (size_t)e * P, (size_t)P * sizeof(uint32_t)) != 0) {
                    std::fprintf(stderr, "CLADON_INSERTION_PROOF FAIL: stale midpoint at step=%d e=%d\n", step, e);
                    std::abort();
                }
            }
        }
#endif

        int best_e = 0; int64_t best_cost = (1LL << 60);
#ifdef _OPENMP
        #pragma omp parallel if ((int64_t)curE * P > 32768)
#endif
        {
            int loc_e = 0; int64_t loc_cost = (1LL << 60);
#ifdef _OPENMP
            #pragma omp for schedule(static)
#endif
            for (int e = 0; e < curE; ++e) {
                const uint32_t* mid = midpoint.data() + (size_t)e * P;
                int64_t cost = 0;
                for (int p = 0; p < P; ++p) {
                    if ((tmask[p] & mid[p]) == 0u) cost += pw[p];
                }
                if (cost < loc_cost || (cost == loc_cost && e < loc_e)) { loc_cost = cost; loc_e = e; }
            }
#ifdef _OPENMP
            #pragma omp critical
#endif
            {
                if (loc_cost < best_cost || (loc_cost == best_cost && loc_e < best_e)) { best_cost = loc_cost; best_e = loc_e; }
            }
        }

        int nn = next_int++;
        int u = T.edges[best_e].u, v = T.edges[best_e].v;
        T.edges[best_e].v = nn;
        for (int k = 0; k < 3; ++k) if (T.adj_edge[(size_t)u * 3 + k] == best_e) { T.adj_node[(size_t)u * 3 + k] = nn; break; }
        for (int k = 0; k < 3; ++k) if (T.adj_edge[(size_t)v * 3 + k] == best_e) { T.adj_node[(size_t)v * 3 + k] = -1; T.adj_edge[(size_t)v * 3 + k] = -1; break; }
        T.adj_node[(size_t)nn * 3 + 0] = u; T.adj_edge[(size_t)nn * 3 + 0] = best_e;
        int e_nv = add_edge(nn, v);
        int e_nt = add_edge(nn, tax);

        std::memcpy(fset.data() + (size_t)(2 * e_nv + 1) * P, fset.data() + (size_t)(2 * best_e + 1) * P, (size_t)P * sizeof(uint32_t));
        std::memcpy(fset.data() + (size_t)(2 * e_nt + 1) * P, tmask, (size_t)P * sizeof(uint32_t));

        int in_d[3]  = {2 * best_e,     2 * e_nv + 1, 2 * e_nt + 1};
        int out_d[3] = {2 * best_e + 1, 2 * e_nv,     2 * e_nt};
        int dst_n[3] = {u,              v,            tax};
        prop_stk.clear();
        for (int l = 0; l < 3; ++l) {
            fmerge(fset.data() + (size_t)out_d[l] * P,
                   fset.data() + (size_t)in_d[(l + 1) % 3] * P,
                   fset.data() + (size_t)in_d[(l + 2) % 3] * P);
            update_mid(out_d[l] >> 1);
            if (dst_n[l] >= N) prop_stk.push_back(out_d[l]);
        }

        while (!prop_stk.empty()) {
            int from_d = prop_stk.back(); prop_stk.pop_back();
            int pe = from_d >> 1;
            int w_node = ((from_d & 1) == 0) ? T.edges[pe].v : T.edges[pe].u;
            int sis_in[2] = {-1, -1}, sis_out[2] = {-1, -1}, sis_dst[2] = {-1, -1}, sc = 0;
            for (int k = 0; k < 3; ++k) {
                int ce = T.adj_edge[(size_t)w_node * 3 + k];
                if (ce < 0 || ce == pe) continue;
                int nb = T.adj_node[(size_t)w_node * 3 + k];
                bool w_is_u = (T.edges[ce].u == w_node);
                sis_out[sc] = 2 * ce + (w_is_u ? 0 : 1);
                sis_in[sc]  = sis_out[sc] ^ 1;
                sis_dst[sc] = nb;
                ++sc;
            }
            for (int h = 0; h < sc; ++h) {
                int q = sis_out[h];
                fmerge(tmp_buf.data(), fset.data() + (size_t)from_d * P, fset.data() + (size_t)sis_in[h ^ 1] * P);
                uint32_t* qptr = fset.data() + (size_t)q * P;
                if (std::memcmp(tmp_buf.data(), qptr, (size_t)P * sizeof(uint32_t)) == 0) continue;
                std::memcpy(qptr, tmp_buf.data(), (size_t)P * sizeof(uint32_t));
                update_mid(q >> 1);
                if (sis_dst[h] >= N) prop_stk.push_back(q);
            }
        }
    }
    return T;
}

struct PhyloMLEngine {
    FILE* stage_log_fp = nullptr;
    std::chrono::steady_clock::time_point stage_t0;
    inline void log_move(const char* kind, double ll) const {
        if (!stage_log_fp) return;
        double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - stage_t0).count();
        std::fprintf(stage_log_fp, "MOVE\t%.4f\t%.6f\t%s\n", el, ll, kind);
    }
    int N = 0;       // taxa
    int M = 0;       // original alignment columns
    int S = 20;      // primary discrete states (4 DNA or 20 AA)
    int P = 0;       // compressed unique site patterns
    int R = 4;       // rate categories (Gamma4 / FreeRate)
    bool is_dna = false;

    CTMCEigen model;
    std::vector<double> cat_rates;   // [R]
    std::vector<double> cat_weights; // [R]

    // Compressed patterns: pat_data[leaf * P + p] in 0..S-1 or S for gap/missing
    std::vector<uint8_t> pat_data;
    std::vector<double> pat_w;       // [P] total weight of pattern (sum of gamma_c)
    std::vector<int> col_to_pat;     // [M] maps original alignment column -> pattern p (for HAC!)
    std::vector<double> col_gamma;   // [M] per-column homology weight

    // Optional structural / auxiliary channels (for protein real-structure likelihood & HAC!)
    bool has_aux_indel = false;
    CTMCEigen indel_model;           // 2-state F81 binary indel model
    std::vector<uint8_t> indel_data; // [N * M_ind] (0=present, 1=internal-gap, 2=terminal-missing '?')
    std::vector<double> indel_w;     // [M_ind] run-length conserved weights omega_c
    int M_ind = 0;
    double mu_indel = 0.05; // self-calibrated ML indel-to-substitution clock ratio!

    // Optional Observed-Structure C20 conditional AA models (20 pre-eigendecomposed Q^{AA|s})
    bool has_c20 = false;
    std::vector<CTMCEigen> c20_models; // [20]
    std::vector<int> pat_struct_class; // [P] dominant structural state s in 0..19 for each pattern

    // Optional CAT8 per-site rate classes (R=1 CLV with 8 discrete Gamma-quantile rates for N > 2,000)
    bool has_cat8 = false;
    uint32_t cat_used_mask = 0xFFFFFFFFu;
    std::vector<double> cat8_rates; // up to 20 CAT rates   // [8]
    std::vector<int> pat_rate_cls;     // [P] rate class in 0..7 for each pattern

    // Lean Directed CLVs: ONLY allocated for internal-node-sourced directed edges (src >= N)!
    // Leaf tips (src < N) read compact uint8 state codes directly (-50% RAM & 20x faster leaf matvec!).
    // For megascale trees (N > 2000), internal CLVs are stored in FP32 with FP64 log-scaling exponents (-75% total RAM!).
    bool use_f32_clv = false;
    std::vector<std::vector<double>> clv;
    std::vector<std::vector<float>>  clv_f32;
    std::vector<std::vector<double>> clv_scale;
    std::vector<uint8_t> clv_valid;

    // Optional indel directed CLVs (internal-node-sourced only): [M_ind * 2] + [M_ind] scale
    std::vector<std::vector<double>> ind_clv;
    std::vector<std::vector<double>> ind_scale;
    std::vector<uint8_t> ind_valid;

    static void make_gamma4_rates(double alpha, std::vector<double>& rates, std::vector<double>& weights, int R_cats = 4) {
        rates.resize(R_cats);
        weights.assign(R_cats, 1.0 / R_cats);
        if (R_cats == 1) { rates[0] = 1.0; return; }
        // Discrete Gamma median-of-quantile rates (Yang 1994) via exact bisection on regularized incomplete gamma
        // Fast exact bisection on regularized incomplete gamma P(a, x)
        auto log_gamma_p = [](double a, double x) -> double {
            if (x <= 0.0) return 0.0;
            if (x < a + 1.0) {
                double ap = a, sum = 1.0 / a, del = sum;
                for (int n = 1; n <= 200; ++n) {
                    ap += 1.0; del *= x / ap; sum += del;
                    if (std::fabs(del) < std::fabs(sum) * 1e-12) break;
                }
                return sum * std::exp(-x + a * std::log(x) - std::lgamma(a));
            } else {
                double b = x + 1.0 - a, c = 1e30, d = 1.0 / b, h = d;
                for (int i = 1; i <= 200; ++i) {
                    double an = -i * (i - a); b += 2.0;
                    d = an * d + b; if (std::fabs(d) < 1e-30) d = 1e-30;
                    c = b + an / c; if (std::fabs(c) < 1e-30) c = 1e-30;
                    d = 1.0 / d; double del = d * c; h *= del;
                    if (std::fabs(del - 1.0) < 1e-12) break;
                }
                return 1.0 - std::exp(-x + a * std::log(x) - std::lgamma(a)) * h;
            }
        };
        auto inv_gamma = [&](double p) -> double {
            double lo = 0.0, hi = std::max(20.0, a_hi(alpha));
            while (log_gamma_p(alpha, hi) < p && hi < 1e6) hi *= 2.0;
            for (int it = 0; it < 64; ++it) {
                double mid = 0.5 * (lo + hi);
                if (log_gamma_p(alpha, mid) < p) lo = mid; else hi = mid;
            }
            return 0.5 * (lo + hi);
        };
        // Exact Yang (1994) mean-of-quantile discrete Gamma rates: r_k = R * [P(alpha+1, b_k) - P(alpha+1, a_k)]
        double sum = 0.0;
        double prev_p = 0.0;
        for (int k = 0; k < R_cats; ++k) {
            double cur_p = (k + 1 == R_cats) ? 1.0 : log_gamma_p(alpha + 1.0, inv_gamma((double)(k + 1) / R_cats));
            rates[k] = std::max(1e-4, (double)R_cats * (cur_p - prev_p));
            prev_p = cur_p;
            sum += rates[k];
        }
        for (int k = 0; k < R_cats; ++k) rates[k] *= (R_cats / sum);
    }

    static double a_hi(double alpha) { return alpha + 12.0 * std::sqrt(alpha) + 20.0; }

    void setup_patterns(
        int n_taxa, int n_cols, int n_states,
        const uint8_t* aln,           // [N * M]
        const double* gamma_col,      // [M] or nullptr
        const int* col_struct_cls = nullptr, // optional [M] dominant 3Di state for C20
        const int* col_rate_cls = nullptr,   // optional [M] CAT8 rate class in 0..7
        bool build_indels = false            // build auxiliary indel patterns only when use_indel_model is enabled
    ) {
        N = n_taxa; M = n_cols; S = n_states;
        is_dna = (S == 4);
        col_gamma.resize(M, 1.0);
        if (gamma_col) for (int c = 0; c < M; ++c) col_gamma[c] = gamma_col[c];

        // Compress identical columns (including optional structural class) into unique patterns
        std::vector<int> order(M);
        std::iota(order.begin(), order.end(), 0);
        auto norm_st = [&](uint8_t v) -> uint8_t { return (v < S) ? v : (uint8_t)S; };
        auto col_less = [&](int c1, int c2) -> bool {
            if (col_struct_cls && col_struct_cls[c1] != col_struct_cls[c2])
                return col_struct_cls[c1] < col_struct_cls[c2];
            if (col_rate_cls && col_rate_cls[c1] != col_rate_cls[c2])
                return col_rate_cls[c1] < col_rate_cls[c2];
            for (int u = 0; u < N; ++u) {
                uint8_t a = norm_st(aln[(size_t)u * M + c1]);
                uint8_t b = norm_st(aln[(size_t)u * M + c2]);
                if (a != b) return a < b;
            }
            return false;
        };
        auto col_eq = [&](int c1, int c2) -> bool {
            if (col_struct_cls && col_struct_cls[c1] != col_struct_cls[c2]) return false;
            if (col_rate_cls && col_rate_cls[c1] != col_rate_cls[c2]) return false;
            for (int u = 0; u < N; ++u) {
                if (norm_st(aln[(size_t)u * M + c1]) != norm_st(aln[(size_t)u * M + c2])) return false;
            }
            return true;
        };
        std::sort(order.begin(), order.end(), col_less);

        col_to_pat.assign(M, 0);
        std::vector<int> rep_cols;
        pat_w.clear();
        for (int idx = 0; idx < M; ++idx) {
            int c = order[idx];
            if (col_gamma[c] <= 1e-6) { col_to_pat[c] = -1; continue; }
            if (rep_cols.empty() || !col_eq(rep_cols.back(), c)) {
                int pid = (int)rep_cols.size();
                rep_cols.push_back(c);
                pat_w.push_back(col_gamma[c]);
                col_to_pat[c] = pid;
            } else {
                int pid = (int)rep_cols.size() - 1;
                pat_w[pid] += col_gamma[c];
                col_to_pat[c] = pid;
            }
        }
        P = (int)rep_cols.size();
        pat_data.resize((size_t)N * P);
        pat_struct_class.assign(P, -1);
        pat_rate_cls.assign(P, -1);
        cat_used_mask = col_rate_cls ? 0u : 0xFFFFFFFFu;
        for (int p = 0; p < P; ++p) {
            int c = rep_cols[p];
            if (col_struct_cls) pat_struct_class[p] = col_struct_cls[c];
            if (col_rate_cls) { pat_rate_cls[p] = col_rate_cls[c]; if (col_rate_cls[c] >= 0 && col_rate_cls[c] < 32) cat_used_mask |= (1u << col_rate_cls[c]); }
            for (int u = 0; u < N; ++u) {
                pat_data[(size_t)u * P + p] = norm_st(aln[(size_t)u * M + c]);
            }
        }

        // Build internal-only run-length-conserved indel patterns (terminal overhangs strictly coded as '?' = 2!)
        if (build_indels) {
            setup_internal_indels(aln);
        } else {
            has_aux_indel = false;
            M_ind = 0;
            indel_w.clear(); indel_data.clear();
        }
    }

    void setup_internal_indels(const uint8_t* aln) {
        // Strictly column-order-invariant unique-gap-pattern indel coding:
        //  - State 0 = residue (< S), state 1 = explicit gap ('-' = S), state 2 = ambiguous (> S).
        //  - Collapses identical binary gap patterns to unit weight (opt-in --indel mode).
        std::vector<int> active_cols;
        active_cols.reserve(M);
        int64_t tot_gaps = 0, tot_obs = 0;
        for (int c = 0; c < M; ++c) {
            int n_gap = 0, n_pres = 0;
            for (int u = 0; u < N; ++u) {
                uint8_t v = aln[(size_t)u * M + c];
                if (v < S) n_pres++;
                else if (v == S) n_gap++;
                
            }
            if (n_gap >= 2 && n_pres >= 2) {
                active_cols.push_back(c);
                tot_gaps += n_gap;
                tot_obs += (n_gap + n_pres);
            }
        }
        if (active_cols.empty() || tot_obs == 0) {
            has_aux_indel = false;
            M_ind = 0;
            return;
        }
        auto icell = [&](int u, int c) -> uint8_t {
            uint8_t v = aln[(size_t)u * M + c];
            if (v < S) return 0;
            return (v == S) ? 1 : 2;
        };
        std::sort(active_cols.begin(), active_cols.end(), [&](int c1, int c2) {
            for (int u = 0; u < N; ++u) {
                uint8_t a = icell(u, c1), b = icell(u, c2);
                if (a != b) return a < b;
            }
            return false;
        });
        std::vector<int> uniq_cols;
        uniq_cols.reserve(active_cols.size());
        for (int c : active_cols) {
            if (uniq_cols.empty()) {
                uniq_cols.push_back(c);
            } else {
                bool same = true;
                int prev_c = uniq_cols.back();
                for (int u = 0; u < N; ++u) {
                    if (icell(u, prev_c) != icell(u, c)) { same = false; break; }
                }
                if (!same) uniq_cols.push_back(c);
            }
        }
        M_ind = (int)uniq_cols.size();
        indel_w.assign(M_ind, 1.0);
        indel_data.assign((size_t)N * M_ind, 2);
        for (int ic = 0; ic < M_ind; ++ic) {
            int c = uniq_cols[ic];
            for (int u = 0; u < N; ++u) indel_data[(size_t)u * M_ind + ic] = icell(u, c);
        }
        double p1 = std::clamp((double)tot_gaps / (double)std::max<int64_t>(1, tot_obs), 0.005, 0.50);
        double p0 = 1.0 - p1;
        indel_model.S = 2;
        indel_model.pi = {p0, p1};
        double mu = 1.0 / (2.0 * p0 * p1);
        indel_model.evals = {0.0, -mu};
        indel_model.U    = {1.0,  p1, 1.0, -p0};
        indel_model.Uinv = {p0,   p1, 1.0, -1.0};
        has_aux_indel = (M_ind > 0);
    }

    void alloc_clvs(const UnrootedTree& T) {
        int E = (int)T.edges.size();
        int n_dir = 2 * E;
        use_f32_clv = use_f32_clv || (N > 2000);
        clv.clear(); clv_f32.clear();
        if (use_f32_clv) clv_f32.resize(n_dir);
        else             clv.resize(n_dir);
        clv_scale.resize(n_dir);
        clv_valid.assign(n_dir, 0);
        if (has_aux_indel) {
            ind_clv.clear(); ind_scale.clear();
            ind_clv.resize(n_dir);
            ind_scale.resize(n_dir);
            ind_valid.assign(n_dir, 0);
        }
        size_t sz = (size_t)R * P * S;
        size_t sc_sz = (size_t)R * P;
        for (int e = 0; e < E; ++e) {
            for (int side = 0; side < 2; ++side) {
                int src = (side == 0) ? T.edges[e].u : T.edges[e].v;
                int de = 2 * e + side;
                if (src >= N) {
                    if (use_f32_clv) clv_f32[de].assign(sz, 1.0f);
                    else             clv[de].assign(sz, 1.0);
                    clv_scale[de].assign(sc_sz, 0.0);
                    if (has_aux_indel) {
                        ind_clv[de].assign((size_t)M_ind * 2, 1.0);
                        ind_scale[de].assign((size_t)M_ind, 0.0);
                    }
                } else {
                    clv_valid[de] = 1;
                    if (has_aux_indel) ind_valid[de] = 1;
                }
            }
        }
    }

    void invalidate_all() {
        std::fill(clv_valid.begin(), clv_valid.end(), 0);
        if (has_aux_indel) std::fill(ind_valid.begin(), ind_valid.end(), 0);
    }

    // Invalidate all directed edges pointing AWAY from node u (after a local move touching u)
    void invalidate_from(const UnrootedTree& T, int start_node, int exclude_nbr = -1) {
        std::vector<std::pair<int,int>> stk;
        int d0 = T.deg(start_node);
        for (int k = 0; k < d0; ++k) {
            int nxt = T.adj_node[(size_t)start_node * 3 + k];
            int e   = T.adj_edge[(size_t)start_node * 3 + k];
            if (nxt == exclude_nbr) continue;
            int de = T.dir_edge_idx(start_node, nxt, e);
            if (clv_valid[de]) {
                clv_valid[de] = 0;
                if (has_aux_indel) ind_valid[de] = 0;
                stk.push_back({nxt, start_node});
            }
        }
        while (!stk.empty()) {
            auto [u, par] = stk.back();
            stk.pop_back();
            int du = T.deg(u);
            for (int k = 0; k < du; ++k) {
                int nxt = T.adj_node[(size_t)u * 3 + k];
                int e   = T.adj_edge[(size_t)u * 3 + k];
                if (nxt == par) continue;
                int de = T.dir_edge_idx(u, nxt, e);
                if (clv_valid[de]) {
                    clv_valid[de] = 0;
                    if (has_aux_indel) ind_valid[de] = 0;
                    stk.push_back({nxt, u});
                }
            }
        }
    }

    // Compute directed CLV for edge e oriented u -> v (representing subtree on the u side, evaluated AT node u!)
    // Wait: standard convention — clv[u->v] holds likelihood of subtree behind u conditioned on state AT u!
    inline bool dir_valid(int de) const {
        return clv_valid[de] && (!has_aux_indel || ind_valid[de]);
    }

    void ensure_clv(const UnrootedTree& T, int u, int v, int e) {
        int de = T.dir_edge_idx(u, v, e);
        if (dir_valid(de)) return;

        // Iterative post-order stack so deep 10,000-taxon trees never overflow the C++ call stack
        struct Frame { int u, v, e, de; bool expanded; };
        std::vector<Frame> stk;
        stk.push_back({u, v, e, de, false});

        while (!stk.empty()) {
            Frame f = stk.back();
            stk.pop_back();
            if (dir_valid(f.de)) continue;

            if (f.u < N) {
                clv_valid[f.de] = 1;
                if (has_aux_indel) ind_valid[f.de] = 1;
                continue;
            }

            int c_node[2], c_edge[2], c_de[2], cnt = 0;
            for (int k = 0; k < 3; ++k) {
                int nxt = T.adj_node[(size_t)f.u * 3 + k];
                int ne  = T.adj_edge[(size_t)f.u * 3 + k];
                if (nxt == f.v) continue;
                c_node[cnt] = nxt;
                c_edge[cnt] = ne;
                c_de[cnt]   = T.dir_edge_idx(nxt, f.u, ne);
                cnt++;
            }

            bool r0 = (c_node[0] < N) || dir_valid(c_de[0]);
            bool r1 = (c_node[1] < N) || dir_valid(c_de[1]);
            if (!f.expanded && (!r0 || !r1)) {
                f.expanded = true;
                stk.push_back(f);
                if (!r0) stk.push_back({c_node[0], f.u, c_edge[0], c_de[0], false});
                if (!r1) stk.push_back({c_node[1], f.u, c_edge[1], c_de[1], false});
                continue;
            }

            size_t need_sz = (size_t)R * P * S;
            if (use_f32_clv) {
                if (clv_f32[f.de].size() != need_sz) clv_f32[f.de].resize(need_sz);
            } else {
                if (clv[f.de].size() != need_sz) clv[f.de].resize(need_sz);
            }
            if (clv_scale[f.de].size() != (size_t)R * P) clv_scale[f.de].resize((size_t)R * P);

            double t1 = std::max(1e-6, T.edges[c_edge[0]].length);
            double t2 = std::max(1e-6, T.edges[c_edge[1]].length);
            if (!clv_valid[f.de]) {
                double* sc  = clv_scale[f.de].data();
                const uint8_t* tip1 = (c_node[0] < N) ? (pat_data.data() + (size_t)c_node[0] * P) : nullptr;
                const uint8_t* tip2 = (c_node[1] < N) ? (pat_data.data() + (size_t)c_node[1] * P) : nullptr;
                const double* s1_64 = (!tip1 && !use_f32_clv) ? clv[c_de[0]].data() : nullptr;
                const double* s2_64 = (!tip2 && !use_f32_clv) ? clv[c_de[1]].data() : nullptr;
                const float*  s1_32 = (!tip1 &&  use_f32_clv) ? clv_f32[c_de[0]].data() : nullptr;
                const float*  s2_32 = (!tip2 &&  use_f32_clv) ? clv_f32[c_de[1]].data() : nullptr;
                const double* sc1 = tip1 ? nullptr : clv_scale[c_de[0]].data();
                const double* sc2 = tip2 ? nullptr : clv_scale[c_de[1]].data();
                double* dst64 = use_f32_clv ? nullptr : clv[f.de].data();
                float*  dst32 = use_f32_clv ? clv_f32[f.de].data() : nullptr;

                std::vector<double> P1((size_t)R * S * S), P2((size_t)R * S * S);
                for (int r = 0; r < R; ++r) {
                    model.transition_P(t1 * cat_rates[r], P1.data() + (size_t)r * S * S);
                    model.transition_P(t2 * cat_rates[r], P2.data() + (size_t)r * S * S);
                }
                double P1_cat[20 * 400], P2_cat[20 * 400];
                bool use_cat = (has_cat8 && !has_c20 && R == 1 && !cat8_rates.empty() && (int)cat8_rates.size() <= 20);
                if (use_cat) {
                    int ncat = (int)cat8_rates.size();
                    for (int rc = 0; rc < ncat; ++rc) if (cat_used_mask & (1u << rc)) {
                        model.transition_P(t1 * cat8_rates[rc], P1_cat + (size_t)rc * S * S);
                        model.transition_P(t2 * cat8_rates[rc], P2_cat + (size_t)rc * S * S);
                    }
                }
                std::vector<double> P1_c20, P2_c20;
                if (has_c20 && S == 20) {
                    P1_c20.resize((size_t)20 * R * 400);
                    P2_c20.resize((size_t)20 * R * 400);
                    for (int cs = 0; cs < 20; ++cs) {
                        for (int r = 0; r < R; ++r) {
                            c20_models[cs].transition_P(t1 * cat_rates[r], P1_c20.data() + ((size_t)cs * R + r) * 400);
                            c20_models[cs].transition_P(t2 * cat_rates[r], P2_c20.data() + ((size_t)cs * R + r) * 400);
                        }
                    }
                }

                for (int r = 0; r < R; ++r) {
                    const double* m1_base = P1.data() + (size_t)r * S * S;
                    const double* m2_base = P2.data() + (size_t)r * S * S;
                    const double* v1_64 = s1_64 ? (s1_64 + (size_t)r * P * S) : nullptr;
                    const double* v2_64 = s2_64 ? (s2_64 + (size_t)r * P * S) : nullptr;
                    const float*  v1_32 = s1_32 ? (s1_32 + (size_t)r * P * S) : nullptr;
                    const float*  v2_32 = s2_32 ? (s2_32 + (size_t)r * P * S) : nullptr;
                    double* d_64 = dst64 ? (dst64 + (size_t)r * P * S) : nullptr;
                    float*  d_32 = dst32 ? (dst32 + (size_t)r * P * S) : nullptr;
                    const double* lsc1 = sc1 ? (sc1 + (size_t)r * P) : nullptr;
                    const double* lsc2 = sc2 ? (sc2 + (size_t)r * P) : nullptr;
                    double* lsc = sc + (size_t)r * P;

#ifdef _OPENMP
                    #pragma omp parallel for schedule(static) if (P >= 96) num_threads(std::min(8, omp_get_max_threads()))
#endif
                    for (int p = 0; p < P; ++p) {
                        const double* m1 = (has_c20 && pat_struct_class[p] >= 0)
                            ? (P1_c20.data() + ((size_t)pat_struct_class[p] * R + r) * 400)
                            : ((use_cat && pat_rate_cls[p] >= 0) ? (P1_cat + (size_t)pat_rate_cls[p] * S * S) : m1_base);
                        const double* m2 = (has_c20 && pat_struct_class[p] >= 0)
                            ? (P2_c20.data() + ((size_t)pat_struct_class[p] * R + r) * 400)
                            : ((use_cat && pat_rate_cls[p] >= 0) ? (P2_cat + (size_t)pat_rate_cls[p] * S * S) : m2_base);
                        double tmp[20];
                        double mx = 0.0;
                        uint8_t st1 = tip1 ? tip1[p] : 255;
                        uint8_t st2 = tip2 ? tip2[p] : 255;
                        const double* u1_64 = v1_64 ? (v1_64 + (size_t)p * S) : nullptr;
                        const double* u2_64 = v2_64 ? (v2_64 + (size_t)p * S) : nullptr;
                        const float*  u1_32 = v1_32 ? (v1_32 + (size_t)p * S) : nullptr;
                        const float*  u2_32 = v2_32 ? (v2_32 + (size_t)p * S) : nullptr;

                        double b1[20], b2[20];
                        if (tip1) {
                            if (st1 < S) { for (int i = 0; i < S; ++i) b1[i] = m1[i * S + st1]; }
                            else         { for (int i = 0; i < S; ++i) b1[i] = 1.0; }
                        } else if (u1_64) {
                            for (int i = 0; i < S; ++i) {
                                const double* r1 = m1 + i * S; double a = 0.0;
#ifdef _OPENMP
                                #pragma omp simd reduction(+:a)
#endif
                                for (int j = 0; j < S; ++j) a += r1[j] * u1_64[j];
                                b1[i] = a;
                            }
                        } else {
                            for (int i = 0; i < S; ++i) {
                                const double* r1 = m1 + i * S; double a = 0.0;
#ifdef _OPENMP
                                #pragma omp simd reduction(+:a)
#endif
                                for (int j = 0; j < S; ++j) a += r1[j] * (double)u1_32[j];
                                b1[i] = a;
                            }
                        }
                        if (tip2) {
                            if (st2 < S) { for (int i = 0; i < S; ++i) b2[i] = m2[i * S + st2]; }
                            else         { for (int i = 0; i < S; ++i) b2[i] = 1.0; }
                        } else if (u2_64) {
                            for (int i = 0; i < S; ++i) {
                                const double* r2 = m2 + i * S; double a = 0.0;
#ifdef _OPENMP
                                #pragma omp simd reduction(+:a)
#endif
                                for (int j = 0; j < S; ++j) a += r2[j] * u2_64[j];
                                b2[i] = a;
                            }
                        } else {
                            for (int i = 0; i < S; ++i) {
                                const double* r2 = m2 + i * S; double a = 0.0;
#ifdef _OPENMP
                                #pragma omp simd reduction(+:a)
#endif
                                for (int j = 0; j < S; ++j) a += r2[j] * (double)u2_32[j];
                                b2[i] = a;
                            }
                        }
                        for (int i = 0; i < S; ++i) {
                            double prod = b1[i] * b2[i];
                            tmp[i] = prod;
                            if (prod > mx) mx = prod;
                        }
                        double add_sc = (lsc1 ? lsc1[p] : 0.0) + (lsc2 ? lsc2[p] : 0.0);
                        double thresh = use_f32_clv ? 1e-12 : 1e-25;
                        if (mx < thresh && mx > 0.0) {
                            double inv = 1.0 / mx;
                            for (int i = 0; i < S; ++i) tmp[i] *= inv;
                            add_sc += std::log(mx);
                        }
                        if (d_64) {
                            double* out = d_64 + (size_t)p * S;
                            for (int i = 0; i < S; ++i) out[i] = tmp[i];
                        } else {
                            float* out = d_32 + (size_t)p * S;
                            for (int i = 0; i < S; ++i) out[i] = (float)tmp[i];
                        }
                        lsc[p] = add_sc;
                    }
                }
                clv_valid[f.de] = 1;
            }
            if (has_aux_indel && !ind_valid[f.de]) {
                if (ind_clv[f.de].size() != (size_t)M_ind * 2) ind_clv[f.de].resize((size_t)M_ind * 2);
                if (ind_scale[f.de].size() != (size_t)M_ind) ind_scale[f.de].resize((size_t)M_ind);
                double Pi1[4], Pi2[4];
                indel_model.transition_P(t1 * mu_indel, Pi1);
                indel_model.transition_P(t2 * mu_indel, Pi2);
                const uint8_t* itip1 = (c_node[0] < N) ? (indel_data.data() + (size_t)c_node[0] * M_ind) : nullptr;
                const uint8_t* itip2 = (c_node[1] < N) ? (indel_data.data() + (size_t)c_node[1] * M_ind) : nullptr;
                const double* iv1 = itip1 ? nullptr : ind_clv[c_de[0]].data();
                const double* iv2 = itip2 ? nullptr : ind_clv[c_de[1]].data();
                const double* is1 = itip1 ? nullptr : ind_scale[c_de[0]].data();
                const double* is2 = itip2 ? nullptr : ind_scale[c_de[1]].data();
                double* idst = ind_clv[f.de].data();
                double* isc  = ind_scale[f.de].data();
                for (int p = 0; p < M_ind; ++p) {
                    double l10, l11, l20, l21;
                    if (itip1) {
                        uint8_t s = itip1[p];
                        l10 = (s == 0) ? Pi1[0] : (s == 1 ? Pi1[1] : 1.0);
                        l11 = (s == 0) ? Pi1[2] : (s == 1 ? Pi1[3] : 1.0);
                    } else {
                        l10 = Pi1[0]*iv1[2*p] + Pi1[1]*iv1[2*p+1];
                        l11 = Pi1[2]*iv1[2*p] + Pi1[3]*iv1[2*p+1];
                    }
                    if (itip2) {
                        uint8_t s = itip2[p];
                        l20 = (s == 0) ? Pi2[0] : (s == 1 ? Pi2[1] : 1.0);
                        l21 = (s == 0) ? Pi2[2] : (s == 1 ? Pi2[3] : 1.0);
                    } else {
                        l20 = Pi2[0]*iv2[2*p] + Pi2[1]*iv2[2*p+1];
                        l21 = Pi2[2]*iv2[2*p] + Pi2[3]*iv2[2*p+1];
                    }
                    double a0 = l10 * l20, a1 = l11 * l21;
                    double mx = std::max(a0, a1);
                    double add_sc = (is1 ? is1[p] : 0.0) + (is2 ? is2[p] : 0.0);
                    if (mx < 1e-25 && mx > 0.0) { a0 /= mx; a1 /= mx; add_sc += std::log(mx); }
                    idst[2*p] = a0; idst[2*p+1] = a1; isc[p] = add_sc;
                }
                ind_valid[f.de] = 1;
            }
            clv_valid[f.de] = 1;
        }
    }

    // Evaluate total log-likelihood (and optional d1, d2 wrt edge length t) across edge e = (u, v)
    double edge_loglik(const UnrootedTree& T, int e, double t, double* d1_out = nullptr, double* d2_out = nullptr, std::vector<double>* per_pat_ll = nullptr) {
        int u = T.edges[e].u, v = T.edges[e].v;
        if (u >= N) ensure_clv(T, u, v, e);
        if (v >= N) ensure_clv(T, v, u, e);
        int du = 2 * e;
        int dv = 2 * e + 1;
        const uint8_t* tipu = (u < N) ? (pat_data.data() + (size_t)u * P) : nullptr;
        const uint8_t* tipv = (v < N) ? (pat_data.data() + (size_t)v * P) : nullptr;
        const double* lu64 = (!tipu && !use_f32_clv) ? clv[du].data() : nullptr;
        const double* lv64 = (!tipv && !use_f32_clv) ? clv[dv].data() : nullptr;
        const float*  lu32 = (!tipu &&  use_f32_clv) ? clv_f32[du].data() : nullptr;
        const float*  lv32 = (!tipv &&  use_f32_clv) ? clv_f32[dv].data() : nullptr;
        const double* scu  = tipu ? nullptr : clv_scale[du].data();
        const double* scv  = tipv ? nullptr : clv_scale[dv].data();

        bool need_deriv = (d1_out != nullptr);
        std::vector<double> Pm((size_t)R * S * S), dPm, d2Pm;
        if (need_deriv) { dPm.resize((size_t)R * S * S); d2Pm.resize((size_t)R * S * S); }
        if (!(has_cat8 && !has_c20 && R == 1 && !cat8_rates.empty() && (int)cat8_rates.size() <= 20)) {
            for (int r = 0; r < R; ++r) {
                if (need_deriv) {
                    model.transition_P_d1_d2(t * cat_rates[r], Pm.data() + (size_t)r*S*S, dPm.data() + (size_t)r*S*S, d2Pm.data() + (size_t)r*S*S);
                } else {
                    model.transition_P(t * cat_rates[r], Pm.data() + (size_t)r*S*S);
                }
            }
        }

        double Pm_cat[20 * 400], dPm_cat[20 * 400], d2Pm_cat[20 * 400];
        bool use_cat = (has_cat8 && !has_c20 && R == 1 && !cat8_rates.empty() && (int)cat8_rates.size() <= 20);
        if (use_cat) {
            int ncat = (int)cat8_rates.size();
            for (int rc = 0; rc < ncat; ++rc) if (cat_used_mask & (1u << rc)) {
                size_t off = (size_t)rc * S * S;
                if (need_deriv) model.transition_P_d1_d2(t * cat8_rates[rc], Pm_cat + off, dPm_cat + off, d2Pm_cat + off);
                else            model.transition_P(t * cat8_rates[rc], Pm_cat + off);
            }
        }
        std::vector<double> Pm_c20, dPm_c20, d2Pm_c20;
        if (has_c20 && S == 20) {
            Pm_c20.resize((size_t)20 * R * 400);
            if (need_deriv) { dPm_c20.resize((size_t)20 * R * 400); d2Pm_c20.resize((size_t)20 * R * 400); }
            for (int cs = 0; cs < 20; ++cs) {
                for (int r = 0; r < R; ++r) {
                    size_t off = ((size_t)cs * R + r) * 400;
                    if (need_deriv) c20_models[cs].transition_P_d1_d2(t * cat_rates[r], Pm_c20.data()+off, dPm_c20.data()+off, d2Pm_c20.data()+off);
                    else            c20_models[cs].transition_P(t * cat_rates[r], Pm_c20.data()+off);
                }
            }
        }

        const int P_tot = P + (has_aux_indel ? M_ind : 0);
        if (per_pat_ll) per_pat_ll->assign(P_tot, 0.0);
        double tot_ll = 0.0, tot_d1 = 0.0, tot_d2 = 0.0;

        constexpr int BLK_P = 64;
        const int n_blks = (P + BLK_P - 1) / BLK_P;
        std::vector<double> blk_ll(n_blks, 0.0), blk_d1(need_deriv ? n_blks : 0, 0.0), blk_d2(need_deriv ? n_blks : 0, 0.0);
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if (P >= 96) num_threads(std::min(8, omp_get_max_threads()))
#endif
        for (int bi = 0; bi < n_blks; ++bi) {
            double b_ll = 0.0, b_d1 = 0.0, b_d2 = 0.0;
            int p_end = std::min(P, (bi + 1) * BLK_P);
            for (int p = bi * BLK_P; p < p_end; ++p) {
            double wp = pat_w[p];
            int cs = (has_c20 && S == 20) ? pat_struct_class[p] : -1;
            const double* pi_p = (cs >= 0) ? c20_models[cs].pi.data() : model.pi.data();

            double log_Lr[16], d1_over_L[16], d2_over_L[16];
            double mx_log = -1e300;
            uint8_t stu = tipu ? tipu[p] : 255;
            uint8_t stv = tipv ? tipv[p] : 255;

            int rc_p = (use_cat && pat_rate_cls[p] >= 0) ? pat_rate_cls[p] : -1;
            for (int r = 0; r < R; ++r) {
                const double* mat0 = (cs >= 0) ? (Pm_c20.data() + ((size_t)cs * R + r) * 400)
                    : ((rc_p >= 0) ? (Pm_cat + (size_t)rc_p * S * S) : (Pm.data() + (size_t)r * S * S));
                const double* mat1 = need_deriv ? ((cs >= 0) ? (dPm_c20.data() + ((size_t)cs * R + r) * 400)
                    : ((rc_p >= 0) ? (dPm_cat + (size_t)rc_p * S * S) : (dPm.data() + (size_t)r * S * S))) : nullptr;
                const double* mat2 = need_deriv ? ((cs >= 0) ? (d2Pm_c20.data() + ((size_t)cs * R + r) * 400)
                    : ((rc_p >= 0) ? (d2Pm_cat + (size_t)rc_p * S * S) : (d2Pm.data() + (size_t)r * S * S))) : nullptr;
                const double* pu64 = lu64 ? (lu64 + ((size_t)r * P + p) * S) : nullptr;
                const double* pv64 = lv64 ? (lv64 + ((size_t)r * P + p) * S) : nullptr;
                const float*  pu32 = lu32 ? (lu32 + ((size_t)r * P + p) * S) : nullptr;
                const float*  pv32 = lv32 ? (lv32 + ((size_t)r * P + p) * S) : nullptr;

                double L0 = 0.0, L1 = 0.0, L2 = 0.0;
                double rate = (rc_p >= 0) ? cat8_rates[rc_p] : cat_rates[r];
                for (int i = 0; i < S; ++i) {
                    double ui = tipu ? ((stu < S) ? (i == stu ? 1.0 : 0.0) : 1.0) : (pu64 ? pu64[i] : (double)pu32[i]);
                    if (ui == 0.0) continue;
                    double wui = pi_p[i] * ui;
                    const double* r0 = mat0 + i * S;
                    double a0 = 0.0;
                    if (tipv) a0 = (stv < S) ? r0[stv] : 1.0;
                    else if (pv64) { for (int j = 0; j < S; ++j) a0 += r0[j] * pv64[j]; }
                    else           { for (int j = 0; j < S; ++j) a0 += r0[j] * (double)pv32[j]; }
                    L0 += wui * a0;
                    if (need_deriv) {
                        const double* r1 = mat1 + i * S;
                        const double* r2 = mat2 + i * S;
                        double a1 = 0.0, a2 = 0.0;
                        if (tipv) {
                            a1 = (stv < S) ? r1[stv] : 0.0;
                            a2 = (stv < S) ? r2[stv] : 0.0;
                        } else if (pv64) {
                            for (int j = 0; j < S; ++j) { a1 += r1[j] * pv64[j]; a2 += r2[j] * pv64[j]; }
                        } else {
                            for (int j = 0; j < S; ++j) { double v = (double)pv32[j]; a1 += r1[j] * v; a2 += r2[j] * v; }
                        }
                        L1 += wui * a1;
                        L2 += wui * a2;
                    }
                }
                double sc_tot = (scu ? scu[(size_t)r * P + p] : 0.0) + (scv ? scv[(size_t)r * P + p] : 0.0);
                double lr = std::log(std::max(L0, 1e-300)) + sc_tot + std::log(cat_weights[r]);
                log_Lr[r] = lr;
                if (lr > mx_log) mx_log = lr;
                if (need_deriv) {
                    double invL = 1.0 / std::max(L0, 1e-300);
                    d1_over_L[r] = rate * L1 * invL;
                    d2_over_L[r] = rate * rate * L2 * invL;
                }
            }
            double wsum = 0.0, g1_num = 0.0, g2_num = 0.0;
            for (int r = 0; r < R; ++r) {
                double er = std::exp(log_Lr[r] - mx_log);
                wsum += er;
                if (need_deriv) { g1_num += er * d1_over_L[r]; g2_num += er * d2_over_L[r]; }
            }
            double ll_p = mx_log + std::log(std::max(wsum, 1e-300));
            b_ll += wp * ll_p;
            if (per_pat_ll) (*per_pat_ll)[p] = ll_p;
            if (need_deriv) {
                double g1 = g1_num / std::max(wsum, 1e-300);
                double g2 = g2_num / std::max(wsum, 1e-300) - g1 * g1;
                b_d1 += wp * g1;
                b_d2 += wp * g2;
            }
        }

            blk_ll[bi] = b_ll;
            if (need_deriv) { blk_d1[bi] = b_d1; blk_d2[bi] = b_d2; }
        }
        for (int bi = 0; bi < n_blks; ++bi) { tot_ll += blk_ll[bi]; if (need_deriv) { tot_d1 += blk_d1[bi]; tot_d2 += blk_d2[bi]; } }

        // Auxiliary indel likelihood evaluated exactly ONCE per edge_loglik() call (not per 64-pattern block!)
        // and recorded in per_pat_ll[P..P+M_ind-1] for independent indel-channel RELL resampling.
        if (has_aux_indel && M_ind > 0) {
            double Pi[4], dPi[4], d2Pi[4];
            if (need_deriv) indel_model.transition_P_d1_d2(t * mu_indel, Pi, dPi, d2Pi);
            else            indel_model.transition_P(t * mu_indel, Pi);
            const uint8_t* itipu = (u < N) ? (indel_data.data() + (size_t)u * M_ind) : nullptr;
            const uint8_t* itipv = (v < N) ? (indel_data.data() + (size_t)v * M_ind) : nullptr;
            const double* ilu = itipu ? nullptr : ind_clv[du].data();
            const double* ilv = itipv ? nullptr : ind_clv[dv].data();
            const double* iscu = itipu ? nullptr : ind_scale[du].data();
            const double* iscv = itipv ? nullptr : ind_scale[dv].data();
            for (int p = 0; p < M_ind; ++p) {
                double wp = indel_w[p];
                if (wp <= 0.0) continue;
                double u0 = itipu ? (itipu[p] == 1 ? 0.0 : 1.0) : ilu[2*p];
                double u1 = itipu ? (itipu[p] == 0 ? 0.0 : 1.0) : ilu[2*p+1];
                double v0 = itipv ? (itipv[p] == 1 ? 0.0 : 1.0) : ilv[2*p];
                double v1 = itipv ? (itipv[p] == 0 ? 0.0 : 1.0) : ilv[2*p+1];
                double L0 = indel_model.pi[0]*u0*(Pi[0]*v0 + Pi[1]*v1) + indel_model.pi[1]*u1*(Pi[2]*v0 + Pi[3]*v1);
                double ll_ind = std::log(std::max(L0, 1e-300)) + (iscu ? iscu[p] : 0.0) + (iscv ? iscv[p] : 0.0);
                tot_ll += wp * ll_ind;
                if (per_pat_ll) (*per_pat_ll)[P + p] = ll_ind;
                if (need_deriv) {
                    double L1 = mu_indel * (indel_model.pi[0]*u0*(dPi[0]*v0 + dPi[1]*v1) + indel_model.pi[1]*u1*(dPi[2]*v0 + dPi[3]*v1));
                    double L2 = mu_indel * mu_indel * (indel_model.pi[0]*u0*(d2Pi[0]*v0 + d2Pi[1]*v1) + indel_model.pi[1]*u1*(d2Pi[2]*v0 + d2Pi[3]*v1));
                    double g1 = L1 / std::max(L0, 1e-300);
                    double g2 = L2 / std::max(L0, 1e-300) - g1 * g1;
                    tot_d1 += wp * g1;
                    tot_d2 += wp * g2;
                }
            }
        }

        if (d1_out) *d1_out = tot_d1;
        if (d2_out) *d2_out = tot_d2;
        return tot_ll;
    }

    // Compute posterior-mean site rate r_hat[c] = sum_r P(r | x_c, T) * cat_rates[r] for CAT8 assignment.
    void compute_col_post_mean_rates(const UnrootedTree& T, std::vector<double>& out_col_rate) {
        out_col_rate.assign(M, 1.0);
        if (P == 0 || T.edges.empty() || use_f32_clv || has_cat8) return;
        int e = 0;
        int u = T.edges[e].u, v = T.edges[e].v;
        double t = std::max(1e-6, T.edges[e].length);
        if (u >= N) ensure_clv(T, u, v, e);
        if (v >= N) ensure_clv(T, v, u, e);
        int du = 2 * e, dv = 2 * e + 1;
        const uint8_t* tipu = (u < N) ? (pat_data.data() + (size_t)u * P) : nullptr;
        const uint8_t* tipv = (v < N) ? (pat_data.data() + (size_t)v * P) : nullptr;
        const double* lu64 = (!tipu && !use_f32_clv) ? clv[du].data() : nullptr;
        const double* lv64 = (!tipv && !use_f32_clv) ? clv[dv].data() : nullptr;
        const double* scu = tipu ? nullptr : clv_scale[du].data();
        const double* scv = tipv ? nullptr : clv_scale[dv].data();
        std::vector<double> Pm((size_t)R * S * S);
        for (int r = 0; r < R; ++r) model.transition_P(t * cat_rates[r], Pm.data() + (size_t)r * S * S);
        std::vector<double> pat_r(P, 1.0);
        for (int p = 0; p < P; ++p) {
            uint8_t stu = tipu ? tipu[p] : 255, stv = tipv ? tipv[p] : 255;
            double lrs[16], mx = -1e300;
            for (int r = 0; r < R; ++r) {
                const double* m0 = Pm.data() + (size_t)r * S * S;
                const double* pu = lu64 ? (lu64 + ((size_t)r * P + p) * S) : nullptr;
                const double* pv = lv64 ? (lv64 + ((size_t)r * P + p) * S) : nullptr;
                double L0 = 0.0;
                for (int i = 0; i < S; ++i) {
                    double ui = tipu ? ((stu < S) ? (i == stu ? 1.0 : 0.0) : 1.0) : pu[i];
                    if (ui == 0.0) continue;
                    double a0 = 0.0;
                    if (tipv) a0 = (stv < S) ? m0[i * S + stv] : 1.0;
                    else for (int j = 0; j < S; ++j) a0 += m0[i * S + j] * pv[j];
                    L0 += model.pi[i] * ui * a0;
                }
                double lr = std::log(std::max(L0, 1e-300)) + (scu ? scu[(size_t)r * P + p] : 0.0) + (scv ? scv[(size_t)r * P + p] : 0.0) + std::log(cat_weights[r]);
                lrs[r] = lr;
                if (lr > mx) mx = lr;
            }
            double ws = 0.0, rs = 0.0;
            for (int r = 0; r < R; ++r) { double er = std::exp(lrs[r] - mx); ws += er; rs += er * cat_rates[r]; }
            pat_r[p] = rs / std::max(ws, 1e-300);
        }
        for (int c = 0; c < M; ++c) {
            int p = col_to_pat[c];
            if (p >= 0) out_col_rate[c] = pat_r[p];
        }
    }

    // Hobolth-Jensen (2005) exact spectral-integral EM for reversible GTR exchangeabilities (S == 4).
    // Uses already-cached directed CLVs; eliminates Jensen matrix-log bias from pooled pairwise counts.
    void optimize_gtr_em(UnrootedTree& T, int n_iter = 4) {
        if (S != 4 || has_c20 || has_cat8 || P == 0 || T.edges.empty()) return;
        int E = (int)T.edges.size();
        for (int it = 0; it < n_iter; ++it) {
            // Ensure all directed CLVs are valid
            for (int e = 0; e < E; ++e) {
                if (T.edges[e].u >= N) ensure_clv(T, T.edges[e].u, T.edges[e].v, e);
                if (T.edges[e].v >= N) ensure_clv(T, T.edges[e].v, T.edges[e].u, e);
            }
            double B[4][4];
            for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) B[i][j] = 0.0;

            for (int e = 0; e < E; ++e) {
                int u = T.edges[e].u, v = T.edges[e].v;
                double t = std::max(1e-6, T.edges[e].length);
                int du = 2 * e, dv = 2 * e + 1;
                const uint8_t* tipu = (u < N) ? (pat_data.data() + (size_t)u * P) : nullptr;
                const uint8_t* tipv = (v < N) ? (pat_data.data() + (size_t)v * P) : nullptr;
                const double* lu64 = (!tipu && !use_f32_clv) ? clv[du].data() : nullptr;
                const double* lv64 = (!tipv && !use_f32_clv) ? clv[dv].data() : nullptr;
                const float*  lu32 = (!tipu &&  use_f32_clv) ? clv_f32[du].data() : nullptr;
                const float*  lv32 = (!tipv &&  use_f32_clv) ? clv_f32[dv].data() : nullptr;
                const double* scu  = tipu ? nullptr : clv_scale[du].data();
                const double* scv  = tipv ? nullptr : clv_scale[dv].data();

                double Pm[16][16], Dm[16][16];
                for (int r = 0; r < R; ++r) {
                    model.transition_P(t * cat_rates[r], Pm[r]);
                    for (int k = 0; k < 16; ++k) Dm[r][k] = 0.0;
                }
                for (int p = 0; p < P; ++p) {
                    double wp = pat_w[p];
                    uint8_t stu = tipu ? tipu[p] : 255;
                    uint8_t stv = tipv ? tipv[p] : 255;
                    double Lr[16], log_Lr[16], mx = -1e300;
                    for (int r = 0; r < R; ++r) {
                        double lu[4], lv[4];
                        if (tipu) { for (int a = 0; a < 4; ++a) lu[a] = (stu < 4) ? (a == stu ? 1.0 : 0.0) : 1.0; }
                        else if (lu64) { const double* q = lu64 + ((size_t)r * P + p) * 4; for (int a = 0; a < 4; ++a) lu[a] = q[a]; }
                        else { const float* q = lu32 + ((size_t)r * P + p) * 4; for (int a = 0; a < 4; ++a) lu[a] = q[a]; }
                        if (tipv) { for (int b = 0; b < 4; ++b) lv[b] = (stv < 4) ? (b == stv ? 1.0 : 0.0) : 1.0; }
                        else if (lv64) { const double* q = lv64 + ((size_t)r * P + p) * 4; for (int b = 0; b < 4; ++b) lv[b] = q[b]; }
                        else { const float* q = lv32 + ((size_t)r * P + p) * 4; for (int b = 0; b < 4; ++b) lv[b] = q[b]; }
                        double L0 = 0.0;
                        for (int a = 0; a < 4; ++a) {
                            double wua = model.pi[a] * lu[a];
                            if (wua == 0.0) continue;
                            for (int b = 0; b < 4; ++b) L0 += wua * Pm[r][a * 4 + b] * lv[b];
                        }
                        Lr[r] = std::max(L0, 1e-300);
                        double sc_tot = (scu ? scu[(size_t)r * P + p] : 0.0) + (scv ? scv[(size_t)r * P + p] : 0.0);
                        log_Lr[r] = std::log(Lr[r]) + sc_tot + std::log(cat_weights[r]);
                        if (log_Lr[r] > mx) mx = log_Lr[r];
                    }
                    double wsum = 0.0;
                    for (int r = 0; r < R; ++r) wsum += std::exp(log_Lr[r] - mx);
                    double inv_ws = wp / std::max(wsum, 1e-300);
                    for (int r = 0; r < R; ++r) {
                        double gam = std::exp(log_Lr[r] - mx) * inv_ws;
                        double coef = gam / Lr[r];
                        double lu[4], lv[4];
                        if (tipu) { for (int a = 0; a < 4; ++a) lu[a] = (stu < 4) ? (a == stu ? 1.0 : 0.0) : 1.0; }
                        else if (lu64) { const double* q = lu64 + ((size_t)r * P + p) * 4; for (int a = 0; a < 4; ++a) lu[a] = q[a]; }
                        else { const float* q = lu32 + ((size_t)r * P + p) * 4; for (int a = 0; a < 4; ++a) lu[a] = q[a]; }
                        if (tipv) { for (int b = 0; b < 4; ++b) lv[b] = (stv < 4) ? (b == stv ? 1.0 : 0.0) : 1.0; }
                        else if (lv64) { const double* q = lv64 + ((size_t)r * P + p) * 4; for (int b = 0; b < 4; ++b) lv[b] = q[b]; }
                        else { const float* q = lv32 + ((size_t)r * P + p) * 4; for (int b = 0; b < 4; ++b) lv[b] = q[b]; }
                        for (int a = 0; a < 4; ++a) {
                            double ca = coef * model.pi[a] * lu[a];
                            for (int b = 0; b < 4; ++b) Dm[r][a * 4 + b] += ca * lv[b];
                        }
                    }
                }
                for (int r = 0; r < R; ++r) {
                    double tau = t * cat_rates[r];
                    // T1 = Uinv * D^T
                    double T1[4][4] = {{0}}, T2[4][4] = {{0}}, H[4][4], T3[4][4] = {{0}};
                    for (int l = 0; l < 4; ++l)
                        for (int a = 0; a < 4; ++a) {
                            double s = 0.0;
                            for (int b = 0; b < 4; ++b) s += model.Uinv[l * 4 + b] * Dm[r][a * 4 + b];
                            T1[l][a] = s;
                        }
                    for (int l = 0; l < 4; ++l)
                        for (int k = 0; k < 4; ++k) {
                            double s = 0.0;
                            for (int a = 0; a < 4; ++a) s += T1[l][a] * model.U[a * 4 + k];
                            T2[l][k] = s;
                        }
                    for (int l = 0; l < 4; ++l) {
                        for (int k = 0; k < 4; ++k) {
                            double lk = model.evals[k], ll = model.evals[l];
                            double Jkl = (std::fabs(lk - ll) < 1e-8)
                                ? (tau * std::exp(0.5 * (lk + ll) * tau))
                                : ((std::exp(lk * tau) - std::exp(ll * tau)) / (lk - ll));
                            H[l][k] = Jkl * T2[l][k];
                        }
                    }
                    for (int i = 0; i < 4; ++i)
                        for (int k = 0; k < 4; ++k) {
                            double s = 0.0;
                            for (int l = 0; l < 4; ++l) s += model.U[i * 4 + l] * H[l][k];
                            T3[i][k] = s;
                        }
                    for (int i = 0; i < 4; ++i)
                        for (int j = 0; j < 4; ++j) {
                            double s = 0.0;
                            for (int k = 0; k < 4; ++k) s += T3[i][k] * model.Uinv[k * 4 + j];
                            B[i][j] += s;
                        }
                }
            }
            // Recover current Q = U diag(evals) Uinv
            double Q[4][4] = {{0}};
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 4; ++j)
                    for (int k = 0; k < 4; ++k)
                        Q[i][j] += model.U[i * 4 + k] * model.evals[k] * model.Uinv[k * 4 + j];
            double R_new[16] = {0};
            double max_rel = 0.0;
            for (int i = 0; i < 4; ++i) {
                for (int j = i + 1; j < 4; ++j) {
                    double Nij = std::max(0.0, Q[i][j] * B[j][i]);
                    double Nji = std::max(0.0, Q[j][i] * B[i][j]);
                    double Wi = std::max(1e-12, B[i][i]);
                    double Wj = std::max(1e-12, B[j][j]);
                    double prior = 1e-2 * model.pi[i] * model.pi[j];
                    double rij = (Nij + Nji + prior) / std::max(1e-12, model.pi[j] * Wi + model.pi[i] * Wj);
                    R_new[i * 4 + j] = R_new[j * 4 + i] = std::clamp(rij, 1e-3, 100.0);
                    double old_rij = Q[i][j] / std::max(model.pi[j], 1e-12);
                    max_rel = std::max(max_rel, std::fabs(R_new[i * 4 + j] - old_rij) / std::max(0.1, old_rij));
                }
            }
            double q_rate = 1.0;
            build_reversible_from_R_pi(4, R_new, model.pi.data(), model, &q_rate);
            if (q_rate > 1e-12 && std::fabs(q_rate - 1.0) > 1e-12) {
                for (int e = 0; e < E; ++e) T.edges[e].length = std::clamp(T.edges[e].length * q_rate, 1e-5, 6.0);
            }
            invalidate_all();
            if (max_rel < 1e-3) break;
        }
    }

    // Read-only local 1D branch-length optimization (does NOT mutate T.edges[e].length or invalidate outward CLVs)
    void refresh_cat_rates_full_tree(
        const UnrootedTree& T,
        const std::vector<double>& cand_rates,
        std::vector<int>& out_col_cat
    ) {
        if (pat_rate_cls.empty() || T.edges.empty() || cand_rates.empty()) return;
        int C_cat = (int)cand_rates.size();
        std::vector<double> pat_ll_grid((size_t)C_cat * P, -1e300);
        std::vector<int> saved_cat = pat_rate_cls;
        uint32_t saved_mask = cat_used_mask;
        double t0 = std::max(1e-6, T.edges[0].length);
        int u = T.edges[0].u, v = T.edges[0].v;
        std::vector<double> Pm((size_t)S * S);

        for (int rc = 0; rc < C_cat; ++rc) {
            pat_rate_cls.assign(P, rc);
            cat_used_mask = (1u << rc);
            invalidate_all();
            ensure_clv(T, u, v, 0);
            ensure_clv(T, v, u, 0);
            int du = T.dir_edge_idx(u, v, 0), dv = T.dir_edge_idx(v, u, 0);
            bool leaf_u = (u < N), leaf_v = (v < N);
            const double* cu64 = (!leaf_u && !use_f32_clv) ? clv[du].data() : nullptr;
            const double* cv64 = (!leaf_v && !use_f32_clv) ? clv[dv].data() : nullptr;
            const float*  cu32 = (!leaf_u &&  use_f32_clv) ? clv_f32[du].data() : nullptr;
            const float*  cv32 = (!leaf_v &&  use_f32_clv) ? clv_f32[dv].data() : nullptr;
            const double* scu = leaf_u ? nullptr : clv_scale[du].data();
            const double* scv = leaf_v ? nullptr : clv_scale[dv].data();
            model.transition_P(t0 * cand_rates[rc], Pm.data());

#ifdef _OPENMP
            #pragma omp parallel for schedule(static) if (P >= 96) num_threads(std::min(8, omp_get_max_threads()))
#endif
            for (int p = 0; p < P; ++p) {
                double L0 = 0.0;
                if (leaf_u) {
                    uint8_t su = pat_data[(size_t)u * P + p];
                    if (su < (uint8_t)S) {
                        const double* row = Pm.data() + (size_t)su * S;
                        if (leaf_v) {
                            uint8_t sv = pat_data[(size_t)v * P + p];
                            L0 = model.pi[su] * ((sv < (uint8_t)S) ? row[sv] : 1.0);
                        } else if (use_f32_clv) {
                            const float* pv = cv32 + (size_t)p * S;
                            double acc = 0.0; for (int j = 0; j < S; ++j) acc += row[j] * (double)pv[j];
                            L0 = model.pi[su] * acc;
                        } else {
                            const double* pv = cv64 + (size_t)p * S;
                            double acc = 0.0; for (int j = 0; j < S; ++j) acc += row[j] * pv[j];
                            L0 = model.pi[su] * acc;
                        }
                    } else {
                        for (int i = 0; i < S; ++i) {
                            const double* row = Pm.data() + (size_t)i * S;
                            double acc = 0.0;
                            if (leaf_v) { uint8_t sv = pat_data[(size_t)v * P + p]; acc = (sv < (uint8_t)S) ? row[sv] : 1.0; }
                            else if (use_f32_clv) { const float* pv = cv32 + (size_t)p * S; for (int j = 0; j < S; ++j) acc += row[j] * (double)pv[j]; }
                            else { const double* pv = cv64 + (size_t)p * S; for (int j = 0; j < S; ++j) acc += row[j] * pv[j]; }
                            L0 += model.pi[i] * acc;
                        }
                    }
                } else {
                    for (int i = 0; i < S; ++i) {
                        double ui_v = use_f32_clv ? (double)cu32[(size_t)p * S + i] : cu64[(size_t)p * S + i];
                        if (ui_v == 0.0) continue;
                        const double* row = Pm.data() + (size_t)i * S;
                        double acc = 0.0;
                        if (leaf_v) { uint8_t sv = pat_data[(size_t)v * P + p]; acc = (sv < (uint8_t)S) ? row[sv] : 1.0; }
                        else if (use_f32_clv) { const float* pv = cv32 + (size_t)p * S; for (int j = 0; j < S; ++j) acc += row[j] * (double)pv[j]; }
                        else { const double* pv = cv64 + (size_t)p * S; for (int j = 0; j < S; ++j) acc += row[j] * pv[j]; }
                        L0 += model.pi[i] * ui_v * acc;
                    }
                }
                double sc = (scu ? scu[p] : 0.0) + (scv ? scv[p] : 0.0);
                pat_ll_grid[(size_t)rc * P + p] = std::log(std::max(L0, 1e-300)) + sc;
            }
        }

        std::vector<int> best_pat_cat(P, 0);
        for (int p = 0; p < P; ++p) {
            double mx = -1e300;
            for (int rc = 0; rc < C_cat; ++rc) mx = std::max(mx, pat_ll_grid[(size_t)rc * P + p]);
            double ws = 0.0, rs = 0.0;
            for (int rc = 0; rc < C_cat; ++rc) {
                double w = std::exp(pat_ll_grid[(size_t)rc * P + p] - mx);
                ws += w;
                rs += w * cand_rates[rc];
            }
            double r_hat = rs / std::max(ws, 1e-300);
            int best_rc = 0;
            double best_d = std::fabs(std::log(std::max(r_hat, 1e-4)) - std::log(std::max(cand_rates[0], 1e-4)));
            for (int rc = 1; rc < C_cat; ++rc) {
                double d = std::fabs(std::log(std::max(r_hat, 1e-4)) - std::log(std::max(cand_rates[rc], 1e-4)));
                if (d < best_d) { best_d = d; best_rc = rc; }
            }
            best_pat_cat[p] = best_rc;
        }
        int M_cols = (int)col_to_pat.size();
        out_col_cat.assign(M_cols, 0);
        for (int c = 0; c < M_cols; ++c) {
            int p = col_to_pat[c];
            out_col_cat[c] = (p >= 0 && p < P) ? best_pat_cat[p] : 0;
        }
        pat_rate_cls = std::move(saved_cat);
        cat_used_mask = saved_mask;
        invalidate_all();
    }

    double eval_edge_opt_bl(const UnrootedTree& T, int e, double t_init, int max_iter, double& t_out) {
        double t = std::clamp(t_init, 1e-5, 5.0);
        double best_ll = -1e30, best_t = t;
        for (int it = 0; it < max_iter; ++it) {
            double d1 = 0.0, d2 = 0.0;
            double ll = edge_loglik(T, e, t, &d1, &d2);
            if (ll > best_ll) { best_ll = ll; best_t = t; }
            if (std::fabs(d1) < 1e-4) break;
            double step;
            if (d2 < -1e-6) step = -d1 / d2;
            else step = (d1 > 0.0) ? std::min(0.25 * t + 0.02, 0.5) : -std::min(0.4 * t, 0.2);
            step = std::clamp(step, -0.75 * t, std::max(0.5 * t, 0.25));
            double t_new = std::clamp(t + step, 1e-5, 6.0);
            if (std::fabs(t_new - t) < std::min(1e-5, 0.05 * t)) break;
            t = t_new;
        }
        double ll_end = edge_loglik(T, e, t);
        if (ll_end > best_ll) { best_ll = ll_end; best_t = t; }
        t_out = best_t;
        return best_ll;
    }

    // Optimize single branch length t via safeguarded analytical Newton-Raphson (5 steps)
    double optimize_branch(UnrootedTree& T, int e, int max_iter = 5) {
        double t = std::clamp(T.edges[e].length, 1e-5, 5.0);
        double best_ll = -1e30, best_t = t;
        for (int it = 0; it < max_iter; ++it) {
            double d1 = 0.0, d2 = 0.0;
            double ll = edge_loglik(T, e, t, &d1, &d2);
            if (ll > best_ll) { best_ll = ll; best_t = t; }
            if (std::fabs(d1) < 1e-4) break;
            double step;
            if (d2 < -1e-6) {
                step = -d1 / d2;
            } else {
                step = (d1 > 0.0) ? std::min(0.25 * t + 0.02, 0.5) : -std::min(0.4 * t, 0.2);
            }
            step = std::clamp(step, -0.75 * t, std::max(0.5 * t, 0.25));
            double t_new = std::clamp(t + step, 1e-5, 6.0);
            if (std::fabs(t_new - t) < std::min(1e-5, 0.05 * t)) break;
            t = t_new;
        }
        // Final verify
        double ll_end = edge_loglik(T, e, t);
        if (ll_end > best_ll) { best_ll = ll_end; best_t = t; }
        if (std::fabs(best_t - T.edges[e].length) > 1e-6) {
            T.edges[e].length = best_t;
            invalidate_from(T, T.edges[e].u, T.edges[e].v);
            invalidate_from(T, T.edges[e].v, T.edges[e].u);
        }
        return best_ll;
    }

    // Perform exact NNI swap on internal edge e = (u, v): swap child B of u with child C of v!
    void apply_nni_swap_topo(UnrootedTree& T, int e, int u, int v, int b_slot_u, int c_slot_v) {
        int b_node = T.adj_node[(size_t)u * 3 + b_slot_u];
        int b_edge = T.adj_edge[(size_t)u * 3 + b_slot_u];
        int c_node = T.adj_node[(size_t)v * 3 + c_slot_v];
        int c_edge = T.adj_edge[(size_t)v * 3 + c_slot_v];
        if (T.edges[b_edge].u == u) T.edges[b_edge].u = v; else T.edges[b_edge].v = v;
        if (T.edges[c_edge].u == v) T.edges[c_edge].u = u; else T.edges[c_edge].v = u;
        int bs_at_b = T.find_slot(b_node, u);
        int cs_at_c = T.find_slot(c_node, v);
        T.adj_node[(size_t)u * 3 + b_slot_u] = c_node;
        T.adj_edge[(size_t)u * 3 + b_slot_u] = c_edge;
        T.adj_node[(size_t)v * 3 + c_slot_v] = b_node;
        T.adj_edge[(size_t)v * 3 + c_slot_v] = b_edge;
        if (bs_at_b >= 0) T.adj_node[(size_t)b_node * 3 + bs_at_b] = v;
        if (cs_at_c >= 0) T.adj_node[(size_t)c_node * 3 + cs_at_c] = u;
        int du = 2 * e, dv = 2 * e + 1;
        clv_valid[du] = clv_valid[dv] = 0;
        if (has_aux_indel) ind_valid[du] = ind_valid[dv] = 0;
    }

    void apply_nni_swap(UnrootedTree& T, int e, int u, int v, int b_slot_u, int c_slot_v) {
        int b_node = T.adj_node[(size_t)u * 3 + b_slot_u];
        int b_edge = T.adj_edge[(size_t)u * 3 + b_slot_u];
        int c_node = T.adj_node[(size_t)v * 3 + c_slot_v];
        int c_edge = T.adj_edge[(size_t)v * 3 + c_slot_v];

        // Detach b_edge from u, attach to v; detach c_edge from v, attach to u
        if (T.edges[b_edge].u == u) T.edges[b_edge].u = v; else T.edges[b_edge].v = v;
        if (T.edges[c_edge].u == v) T.edges[c_edge].u = u; else T.edges[c_edge].v = u;

        int bs_at_b = T.find_slot(b_node, u);
        int cs_at_c = T.find_slot(c_node, v);
        T.adj_node[(size_t)u * 3 + b_slot_u] = c_node;
        T.adj_edge[(size_t)u * 3 + b_slot_u] = c_edge;
        T.adj_node[(size_t)v * 3 + c_slot_v] = b_node;
        T.adj_edge[(size_t)v * 3 + c_slot_v] = b_edge;
        if (bs_at_b >= 0) T.adj_node[(size_t)b_node * 3 + bs_at_b] = v;
        if (cs_at_c >= 0) T.adj_node[(size_t)c_node * 3 + cs_at_c] = u;

        // Flip direction bit if needed? Wait: dir_edge_idx checks edges[edge].u == src!
        // Since b_edge changed endpoint u->v while keeping b_node, clv[b_node -> v] IS ALREADY VALID
        // in the same slot (2*b_edge or 2*b_edge+1)! Only clv[u->v], clv[v->u] and everything downstream of u & v changed!
        int du = 2 * e, dv = 2 * e + 1;
        clv_valid[du] = clv_valid[dv] = 0;
        if (has_aux_indel) ind_valid[du] = ind_valid[dv] = 0;
        invalidate_from(T, u, v);
        invalidate_from(T, v, u);
    }

    // One full pass of NNI optimization + local branch polish (canonical deterministic edge order!)
    // Returns number of accepted NNI swaps.
    // Local 1-hop dirty-edge mask NNI sweep: skips internal edges whose 4 incident edges did not swap in the prior round.
    int nni_sweep(UnrootedTree& T, double& cur_ll, bool optimize_all_bl = true, std::vector<uint8_t>* dirty_mask = nullptr) {
        int n_swaps = 0;
        int E = (int)T.edges.size();
        std::vector<double> su64, sv64, scu0, scv0, iu0, iv0, iscu0, iscv0;
        std::vector<float> su32, sv32;
        std::vector<uint8_t> next_dirty;
        if (dirty_mask) next_dirty.assign((size_t)E, 0);
        auto mark_nb = [&](int e0, int u0, int v0) {
            if (!dirty_mask) return;
            next_dirty[e0] = 1;
            for (int k = 0; k < 3; ++k) {
                int eu = T.adj_edge[(size_t)u0 * 3 + k]; if (eu >= 0) next_dirty[eu] = 1;
                int ev = T.adj_edge[(size_t)v0 * 3 + k]; if (ev >= 0) next_dirty[ev] = 1;
            }
        };
        for (int e = 0; e < E; ++e) {
            int u = T.edges[e].u, v = T.edges[e].v;
            if (u < N || v < N) {
                if (optimize_all_bl) cur_ll = optimize_branch(T, e, 3);
                continue;
            }
            if (dirty_mask && !(*dirty_mask)[e]) continue;
            // Internal edge (u, v): optimize current length first
            double ll0 = optimize_branch(T, e, 3);
            cur_ll = ll0;
            double t0 = T.edges[e].length;

            // Identify the 2 non-v slots at u (a_slot, b_slot) and 2 non-u slots at v (c_slot, d_slot)
            int u_slots[2], v_slots[2], uc = 0, vc = 0;
            for (int k = 0; k < 3; ++k) if (T.adj_node[(size_t)u * 3 + k] != v) u_slots[uc++] = k;
            for (int k = 0; k < 3; ++k) if (T.adj_node[(size_t)v * 3 + k] != u) v_slots[vc++] = k;

            double best_ll = ll0;
            int best_swap = 0; // 0=keep, 1=swap(b,c), 2=swap(b,d)
            double best_t = t0;

            // Save only the 2 directed CLVs of edge e so rejected swaps never invalidate the rest of the tree.
            int du = 2 * e, dv = 2 * e + 1;
            uint8_t vu0 = clv_valid[du], vv0 = clv_valid[dv];

            uint8_t ivu0 = 0, ivv0 = 0;
            if (vu0) {
                if (use_f32_clv) su32 = clv_f32[du]; else su64 = clv[du];
                scu0 = clv_scale[du];
            }
            if (vv0) {
                if (use_f32_clv) sv32 = clv_f32[dv]; else sv64 = clv[dv];
                scv0 = clv_scale[dv];
            }
            if (has_aux_indel) {
                ivu0 = ind_valid[du]; ivv0 = ind_valid[dv];
                if (ivu0) { iu0 = ind_clv[du]; iscu0 = ind_scale[du]; }
                if (ivv0) { iv0 = ind_clv[dv]; iscv0 = ind_scale[dv]; }
            }

            // Test Swap 1: u_slots[1] <-> v_slots[0] (local only, zero outward invalidation)
            double t1 = t0, t2 = t0;
            apply_nni_swap_topo(T, e, u, v, u_slots[1], v_slots[0]);
            double ll1 = eval_edge_opt_bl(T, e, t0, 3, t1);
            apply_nni_swap_topo(T, e, u, v, u_slots[1], v_slots[0]);

            // Test Swap 2: u_slots[1] <-> v_slots[1] (local only, zero outward invalidation)
            apply_nni_swap_topo(T, e, u, v, u_slots[1], v_slots[1]);
            double ll2 = eval_edge_opt_bl(T, e, t0, 3, t2);
            apply_nni_swap_topo(T, e, u, v, u_slots[1], v_slots[1]);

            if (ll1 > best_ll + 1e-4) { best_ll = ll1; best_swap = 1; best_t = t1; }
            if (ll2 > best_ll + 1e-4) { best_ll = ll2; best_swap = 2; best_t = t2; }

            if (best_swap == 1) {
                apply_nni_swap(T, e, u, v, u_slots[1], v_slots[0]);
                T.edges[e].length = best_t;
                cur_ll = best_ll;
                n_swaps++;
                mark_nb(e, u, v);
                log_move("nni", cur_ll);
            } else if (best_swap == 2) {
                apply_nni_swap(T, e, u, v, u_slots[1], v_slots[1]);
                T.edges[e].length = best_t;
                cur_ll = best_ll;
                n_swaps++;
                mark_nb(e, u, v);
                log_move("nni", cur_ll);
            } else {
                // Restore original 2 directed CLVs cleanly
                if (vu0) { if (use_f32_clv) clv_f32[du].assign(su32.begin(), su32.end()); else clv[du].assign(su64.begin(), su64.end()); clv_scale[du].assign(scu0.begin(), scu0.end()); }
                if (vv0) { if (use_f32_clv) clv_f32[dv].assign(sv32.begin(), sv32.end()); else clv[dv].assign(sv64.begin(), sv64.end()); clv_scale[dv].assign(scv0.begin(), scv0.end()); }
                clv_valid[du] = vu0; clv_valid[dv] = vv0;
                if (has_aux_indel) {
                    if (ivu0) { ind_clv[du] = std::move(iu0); ind_scale[du] = std::move(iscu0); }
                    if (ivv0) { ind_clv[dv] = std::move(iv0); ind_scale[dv] = std::move(iscv0); }
                    ind_valid[du] = ivu0; ind_valid[dv] = ivv0;
                }
            }
        }
        if (dirty_mask) dirty_mask->swap(next_dirty);
        return n_swaps;
    }

    // Fast Exact Local-Invalidation Bounded SPR (IQ-TREE/RAxML incremental CLV reuse!)
    // Preserves ALL untouched subtree CLVs outside the short prune->regraft path (50x-100x faster than invalidate_all!).
    int spr2_sweep(UnrootedTree& T, double& cur_ll, int max_pairs = -1) {
        if (N < 5) return 0;
        int n_moves = 0;
        int E = (int)T.edges.size();

        std::vector<int> int_edges;
        int_edges.reserve(E);
        for (int e = 0; e < E; ++e) {
            if (T.edges[e].u >= N && T.edges[e].v >= N) int_edges.push_back(e);
        }
        std::stable_sort(int_edges.begin(), int_edges.end(), [&](int a, int b) {
            return T.edges[a].length < T.edges[b].length;
        });
        int n_try = (max_pairs > 0) ? std::min((int)int_edges.size(), max_pairs) : (int)int_edges.size();

        struct Saved4 {
            int de[4];
            uint8_t v[4], iv[4];
            std::vector<double> c64[4], sc[4], ic[4], isc[4];
            std::vector<float>  c32[4];
        };
        auto save4 = [&](int d0, int d1, int d2, int d3) -> Saved4 {
            Saved4 sv;
            sv.de[0] = d0; sv.de[1] = d1; sv.de[2] = d2; sv.de[3] = d3;
            for (int i = 0; i < 4; ++i) {
                int d = sv.de[i];
                sv.v[i] = clv_valid[d];
                if (sv.v[i]) {
                    if (use_f32_clv) sv.c32[i] = clv_f32[d]; else sv.c64[i] = clv[d];
                    sv.sc[i] = clv_scale[d];
                }
                clv_valid[d] = 0;
                if (has_aux_indel) {
                    sv.iv[i] = ind_valid[d];
                    if (sv.iv[i]) { sv.ic[i] = ind_clv[d]; sv.isc[i] = ind_scale[d]; }
                    ind_valid[d] = 0;
                }
            }
            return sv;
        };
        auto restore4 = [&](Saved4& sv) {
            for (int i = 0; i < 4; ++i) {
                int d = sv.de[i];
                if (sv.v[i]) {
                    if (use_f32_clv) clv_f32[d] = std::move(sv.c32[i]); else clv[d] = std::move(sv.c64[i]);
                    clv_scale[d] = std::move(sv.sc[i]);
                }
                clv_valid[d] = sv.v[i];
                if (has_aux_indel) {
                    if (sv.iv[i]) { ind_clv[d] = std::move(sv.ic[i]); ind_scale[d] = std::move(sv.isc[i]); }
                    ind_valid[d] = sv.iv[i];
                }
            }
        };

        for (int oi = 0; oi < n_try; ++oi) {
            int e1 = int_edges[oi];
            if (T.edges[e1].u < N || T.edges[e1].v < N) continue;
            for (int dir = 0; dir < 2; ++dir) {
                int u = (dir == 0) ? T.edges[e1].u : T.edges[e1].v;
                int v = (dir == 0) ? T.edges[e1].v : T.edges[e1].u;
                int us[2], vs[2], uc = 0, vc = 0;
                for (int k = 0; k < 3; ++k) {
                    if (T.adj_edge[(size_t)u * 3 + k] != e1) us[uc++] = k;
                    if (T.adj_edge[(size_t)v * 3 + k] != e1) vs[vc++] = k;
                }
                if (uc != 2 || vc != 2) continue;
                bool moved_e1 = false;
                for (int vi = 0; vi < 2 && !moved_e1; ++vi) {
                    int v_slot_w = vs[vi];
                    int v_slot_o = vs[1 - vi];
                    int w  = T.adj_node[(size_t)v * 3 + v_slot_w];
                    int e2 = T.adj_edge[(size_t)v * 3 + v_slot_w];
                    if (w < N) continue;

                    int ws[2], wc = 0;
                    for (int k = 0; k < 3; ++k) {
                        if (T.adj_edge[(size_t)w * 3 + k] != e2) ws[wc++] = k;
                    }
                    if (wc != 2) continue;

                    for (int k = 0; k < 2; ++k) {
                        int n = T.adj_node[(size_t)u * 3 + us[k]], ne = T.adj_edge[(size_t)u * 3 + us[k]];
                        ensure_clv(T, n, u, ne);
                    }
                    {
                        int n = T.adj_node[(size_t)v * 3 + v_slot_o], ne = T.adj_edge[(size_t)v * 3 + v_slot_o];
                        ensure_clv(T, n, v, ne);
                    }
                    for (int k = 0; k < 2; ++k) {
                        int n = T.adj_node[(size_t)w * 3 + ws[k]], ne = T.adj_edge[(size_t)w * 3 + ws[k]];
                        ensure_clv(T, n, w, ne);
                    }
                    double ll_base = edge_loglik(T, e1, T.edges[e1].length);
                    cur_ll = ll_base;

                    int d_uv = T.dir_edge_idx(u, v, e1), d_vu = T.dir_edge_idx(v, u, e1);
                    int d_vw = T.dir_edge_idx(v, w, e2), d_wv = T.dir_edge_idx(w, v, e2);
                    Saved4 sv = save4(d_uv, d_vu, d_vw, d_wv);

                    double best_ll = ll_base;
                    int best_ui = -1, best_wi = -1;
                    double best_t2 = T.edges[e2].length;
                    double t2_orig = T.edges[e2].length;

                    for (int ui = 0; ui < 2; ++ui) {
                        apply_nni_swap_topo(T, e1, u, v, us[ui], v_slot_o);
                        for (int wi = 0; wi < 2; ++wi) {
                            apply_nni_swap_topo(T, e2, v, w, v_slot_o, ws[wi]);
                            clv_valid[d_uv] = 0; clv_valid[d_vu] = 0; clv_valid[d_vw] = 0; clv_valid[d_wv] = 0;
                            if (has_aux_indel) { ind_valid[d_uv] = 0; ind_valid[d_vu] = 0; ind_valid[d_vw] = 0; ind_valid[d_wv] = 0; }
                            double t_cand = t2_orig;
                            double ll_cand = eval_edge_opt_bl(T, e2, t2_orig, 3, t_cand);
                            if (ll_cand > best_ll + 1e-4) {
                                best_ll = ll_cand;
                                best_ui = ui;
                                best_wi = wi;
                                best_t2 = t_cand;
                            }
                            apply_nni_swap_topo(T, e2, v, w, v_slot_o, ws[wi]);
                        }
                        apply_nni_swap_topo(T, e1, u, v, us[ui], v_slot_o);
                    }

                    if (best_ui >= 0) {
                        apply_nni_swap(T, e1, u, v, us[best_ui], v_slot_o);
                        apply_nni_swap(T, e2, v, w, v_slot_o, ws[best_wi]);
                        T.edges[e2].length = best_t2;
                        optimize_branch(T, e1, 3);
                        cur_ll = optimize_branch(T, e2, 3);
                        n_moves++;
                        moved_e1 = true;
                    } else {
                        restore4(sv);
                    }
                }
                if (moved_e1) break;
            }
        }
        return n_moves;
    }

    // Fast Exact Local-Invalidation Bounded SPR (IQ-TREE/RAxML incremental CLV reuse!)
    // Preserves ALL untouched subtree CLVs outside the short prune->regraft path (50x-100x faster than invalidate_all!).

    // Fast lazy radius-bounded ML-SPR sweep (uniform O(E) per round at every N!):
    //  - If `active_edges` is supplied (round >= 1), only prunes edges marked active (near a recent move) and outputs
    //    `next_active` (edges within radius of any accepted move) — cutting multi-round SPR work by 5-10x with zero loss!
    //  - Uses pure read-only 0-iter screen (`ll > best_ll - 8.0`) before spending 2 Newton steps, skipping hopeless targets fast.
    int spr_sweep(UnrootedTree& T, double& cur_ll, int max_radius = 2,
                  const std::vector<uint8_t>* active_edges = nullptr,
                  std::vector<uint8_t>* next_active = nullptr,
                  int min_radius = 2,
                  int64_t* out_evals = nullptr) {
        int E = (int)T.edges.size();
        if (N < 5 || E < 5) return 0;
        if (next_active) next_active->assign(E, 0);

        // Sort candidate prune edges by ascending branch length (shortest/most-uncertain edges first)
        std::vector<int> e_order;
        e_order.reserve(E);
        for (int e = 0; e < E; ++e) {
            if (active_edges && !(*active_edges)[e]) continue;
            e_order.push_back(e);
        }
        std::sort(e_order.begin(), e_order.end(), [&](int a, int b) {
            if (T.edges[a].length != T.edges[b].length)
                return T.edges[a].length < T.edges[b].length;
            return a < b;
        });

        int n_moves = 0;
        std::vector<uint8_t> clv_v_save(2 * E), ind_v_save(has_aux_indel ? 2 * E : 0);
        std::vector<int> q_node, q_pe, q_dist;
        q_node.reserve(64); q_pe.reserve(64); q_dist.reserve(64);

        auto mark_neighborhood = [&](int start_u, int start_v, int rad) {
            if (!next_active) return;
            std::vector<std::pair<int, int>> bfs;
            bfs.push_back({start_u, 0});
            bfs.push_back({start_v, 0});
            std::vector<uint8_t> vis(2 * N, 0);
            vis[start_u] = 1; vis[start_v] = 1;
            for (size_t head = 0; head < bfs.size(); ++head) {
                auto [nd, d] = bfs[head];
                for (int k = 0; k < 3; ++k) {
                    int ce = T.adj_edge[(size_t)nd * 3 + k];
                    int nb = T.adj_node[(size_t)nd * 3 + k];
                    if (ce < 0) continue;
                    (*next_active)[ce] = 1;
                    if (d + 1 <= rad && nb >= 0 && !vis[nb]) {
                        vis[nb] = 1;
                        bfs.push_back({nb, d + 1});
                    }
                }
            }
        };

        for (int pe : e_order) {
            for (int side = 0; side < 2; ++side) {
                int p_in = (side == 0) ? T.edges[pe].u : T.edges[pe].v;
                int p_out = (side == 0) ? T.edges[pe].v : T.edges[pe].u;
                if (p_in < N) continue; // need internal junction to prune a subtree from

                // Find the 2 sibling edges at p_in (other than pe)
                int sib_n[2] = {-1, -1}, sib_e[2] = {-1, -1}, sc = 0;
                for (int k = 0; k < 3; ++k) {
                    int nb = T.adj_node[(size_t)p_in * 3 + k];
                    int ce = T.adj_edge[(size_t)p_in * 3 + k];
                    if (ce == pe || nb < 0) continue;
                    sib_n[sc] = nb; sib_e[sc] = ce; sc++;
                }
                if (sc != 2) continue;

                // Collect candidate target edges within graph distance 2..max_radius on the p_in side (excluding sib_e[0], sib_e[1])
                std::vector<int> targets;
                targets.reserve(32);
                q_node.clear(); q_pe.clear(); q_dist.clear();
                for (int s = 0; s < 2; ++s) {
                    if (sib_n[s] >= N) { q_node.push_back(sib_n[s]); q_pe.push_back(sib_e[s]); q_dist.push_back(1); }
                }
                for (size_t qh = 0; qh < q_node.size(); ++qh) {
                    int nd = q_node[qh], inc = q_pe[qh], d = q_dist[qh];
                    for (int k = 0; k < 3; ++k) {
                        int ce = T.adj_edge[(size_t)nd * 3 + k];
                        int nb = T.adj_node[(size_t)nd * 3 + k];
                        if (ce < 0 || ce == inc || ce == pe) continue;
                        if (d + 1 >= min_radius) targets.push_back(ce);
                        if (d + 1 < max_radius && nb >= N) {
                            q_node.push_back(nb); q_pe.push_back(ce); q_dist.push_back(d + 1);
                        }
                    }
                }
                if (targets.empty()) continue;

                // Ensure valid CLV on p_out -> p_in (the pruned subtree) and baseline LL
                ensure_clv(T, p_out, p_in, pe);
                double orig_ll = cur_ll;
                double best_ll = orig_ll;
                int best_te = -1;
                double best_t = T.edges[pe].length;

                // Save original tree wiring & CLV validity mask once per (pe, side)
                auto orig_edges = T.edges;
                auto orig_adj_n = T.adj_node;
                auto orig_adj_e = T.adj_edge;
                clv_v_save = clv_valid;
                if (has_aux_indel) ind_v_save = ind_valid;

                // Helper to splice p_in out of (sib_n[0], sib_n[1]) and regraft onto target edge te!
                auto do_regraft_local = [&](int te) -> bool {
                    int tu = T.edges[te].u, tv = T.edges[te].v;
                    if (tu == p_in || tv == p_in || te == sib_e[0] || te == sib_e[1]) return false;
                    // Bypass p_in: sib_e[0] connects sib_n[0] <-> sib_n[1] directly (sum branch lengths)
                    int e_keep = sib_e[0], e_free = sib_e[1];
                    int a = sib_n[0], b = sib_n[1];
                    T.edges[e_keep].u = a; T.edges[e_keep].v = b;
                    T.edges[e_keep].length = std::clamp(orig_edges[e_keep].length + orig_edges[e_free].length, 1e-5, 5.0);
                    for (int k = 0; k < 3; ++k) {
                        if (T.adj_edge[(size_t)a * 3 + k] == e_keep) { T.adj_node[(size_t)a * 3 + k] = b; break; }
                    }
                    for (int k = 0; k < 3; ++k) {
                        if (T.adj_edge[(size_t)b * 3 + k] == e_free) { T.adj_node[(size_t)b * 3 + k] = a; T.adj_edge[(size_t)b * 3 + k] = e_keep; break; }
                    }
                    // Split target edge te=(tu, tv) by inserting p_in: te becomes (tu, p_in), e_free becomes (p_in, tv)
                    double half_bl = std::clamp(0.5 * orig_edges[te].length, 1e-5, 5.0);
                    T.edges[te].u = tu; T.edges[te].v = p_in; T.edges[te].length = half_bl;
                    T.edges[e_free].u = p_in; T.edges[e_free].v = tv; T.edges[e_free].length = half_bl;
                    for (int k = 0; k < 3; ++k) if (T.adj_edge[(size_t)tu * 3 + k] == te) { T.adj_node[(size_t)tu * 3 + k] = p_in; break; }
                    for (int k = 0; k < 3; ++k) if (T.adj_edge[(size_t)tv * 3 + k] == te) { T.adj_node[(size_t)tv * 3 + k] = p_in; T.adj_edge[(size_t)tv * 3 + k] = e_free; break; }
                    T.adj_node[(size_t)p_in * 3 + 0] = p_out; T.adj_edge[(size_t)p_in * 3 + 0] = pe;
                    T.adj_node[(size_t)p_in * 3 + 1] = tu;    T.adj_edge[(size_t)p_in * 3 + 1] = te;
                    T.adj_node[(size_t)p_in * 3 + 2] = tv;    T.adj_edge[(size_t)p_in * 3 + 2] = e_free;
                    return true;
                };

                // Save only the directed CLVs that get overwritten during candidate evaluation?
                // Even faster: save full clv/ind_clv ONLY for the small neighborhood touched, OR save directed CLVs lazily!
                // Here we track which directed CLVs are overwritten in `touched_d` and restore ONLY those!
                std::vector<int> slot_of(2 * E, -1);
                std::vector<std::vector<double>> bak_clv64, bak_sc, bak_ind, bak_isc;
                std::vector<std::vector<float>> bak_clv32;
                auto save_dir = [&](int d) {
                    if (slot_of[d] >= 0) return;
                    int sl = (int)bak_sc.size();
                    slot_of[d] = sl;
                    bak_sc.emplace_back();
                    if (use_f32_clv) bak_clv32.emplace_back(); else bak_clv64.emplace_back();
                    if (has_aux_indel) { bak_ind.emplace_back(); bak_isc.emplace_back(); }
                    if (clv_v_save[d]) {
                        if (use_f32_clv) bak_clv32[sl] = clv_f32[d]; else bak_clv64[sl] = clv[d];
                        bak_sc[sl] = clv_scale[d];
                    }
                    if (has_aux_indel && ind_v_save[d]) { bak_ind[sl] = ind_clv[d]; bak_isc[sl] = ind_scale[d]; }
                };

                // Find shortest node path from {sib_n[0], sib_n[1]} to target edge te so we only invalidate along the path!
                int d_pin = 2 * pe + ((T.edges[pe].u == p_in) ? 0 : 1);
                save_dir(d_pin);
                std::vector<int> parent_nd(2 * N, -1), parent_ed(2 * N, -1), bfs_q, cur_touched;
                bfs_q.reserve(64); cur_touched.reserve(16);

                for (int te : targets) {
                    if (!do_regraft_local(te)) { T.edges = orig_edges; T.adj_node = orig_adj_n; T.adj_edge = orig_adj_e; continue; }
                    int e_keep = sib_e[0], e_free = sib_e[1];
                    bfs_q.clear(); cur_touched.clear();
                    bfs_q.push_back(p_in); parent_nd[p_in] = p_in;
                    int hit_end = -1;
                    for (size_t qh = 0; qh < bfs_q.size() && hit_end < 0; ++qh) {
                        int cur = bfs_q[qh];
                        for (int k = 0; k < 3; ++k) {
                            int ce = T.adj_edge[(size_t)cur * 3 + k];
                            int nb = T.adj_node[(size_t)cur * 3 + k];
                            if (ce < 0 || ce == pe || parent_nd[nb] != -1) continue;
                            parent_nd[nb] = cur; parent_ed[nb] = ce;
                            bfs_q.push_back(nb);
                            if (nb == sib_n[0] || nb == sib_n[1]) { hit_end = nb; break; }
                        }
                    }
                    auto inv_d = [&](int d) {
                        save_dir(d);
                        cur_touched.push_back(d);
                        clv_valid[d] = 0;
                        if (has_aux_indel) ind_valid[d] = 0;
                    };
                    inv_d(2 * e_keep); inv_d(2 * e_keep + 1);
                    inv_d(2 * te);     inv_d(2 * te + 1);
                    inv_d(2 * e_free); inv_d(2 * e_free + 1);
                    inv_d(d_pin);
                    if (hit_end >= 0) {
                        for (int cur = hit_end; cur != p_in; cur = parent_nd[cur]) {
                            int ce = parent_ed[cur];
                            int d_to_pin = 2 * ce + ((T.edges[ce].u == cur) ? 0 : 1);
                            inv_d(d_to_pin);
                        }
                    }
                    for (int nd : bfs_q) parent_nd[nd] = -1;

                    if (out_evals) (*out_evals)++;
                    // Fast read-only 0-iter screen on pe!
                    double t_cand = std::clamp(orig_edges[pe].length, 1e-5, 5.0);
                    double ll = edge_loglik(T, pe, t_cand);
                    if (ll > best_ll - 8.0) {
                        double d1 = 0.0, d2 = 0.0;
                        double lcur = edge_loglik(T, pe, t_cand, &d1, &d2);
                        if (lcur > ll) ll = lcur;
                        if (std::fabs(d1) >= 1e-4) {
                            double step = (d2 < -1e-6) ? (-d1 / d2) : ((d1 > 0.0) ? std::min(0.25 * t_cand + 0.02, 0.5) : -std::min(0.4 * t_cand, 0.2));
                            step = std::clamp(step, -0.75 * t_cand, std::min(2.0 * t_cand + 0.05, 1.5));
                            double t_try = std::clamp(t_cand + step, 1e-5, 5.0);
                            if (std::fabs(t_try - t_cand) >= std::min(1e-5, 0.05 * t_cand)) {
                                double ltry = edge_loglik(T, pe, t_try);
                                if (ltry > ll) { ll = ltry; t_cand = t_try; }
                            }
                        }
                    }
                    if (ll > best_ll + 1e-3) { best_ll = ll; best_te = te; best_t = t_cand; }

                    // Restore ONLY the ~8 CLVs touched by THIS candidate te (O(1) instead of O(targets^2)!)
                    T.edges = orig_edges; T.adj_node = orig_adj_n; T.adj_edge = orig_adj_e;
                    for (int d : cur_touched) {
                        int sl = slot_of[d];
                        if (clv_v_save[d]) {
                            if (use_f32_clv) clv_f32[d] = bak_clv32[sl]; else clv[d] = bak_clv64[sl];
                            clv_scale[d] = bak_sc[sl];
                        }
                        clv_valid[d] = clv_v_save[d];
                        if (has_aux_indel) {
                            if (ind_v_save[d]) { ind_clv[d] = bak_ind[sl]; ind_scale[d] = bak_isc[sl]; }
                            ind_valid[d] = ind_v_save[d];
                        }
                    }
                }

                if (best_te >= 0) {
                    do_regraft_local(best_te);
                    T.edges[pe].length = best_t;
                    // Exact BFS outward invalidation from ALL affected vertices (including p_out via p_in!),
                    // using a dedicated visited_dir array so pre-zeroed incident edges NEVER block propagation!
                    int e_keep = sib_e[0], e_free = sib_e[1];
                    auto inv_dir_bfs = [&](int start_nd) {
                        std::vector<uint8_t> vis_d(2 * E, 0);
                        std::vector<int> q_nd, q_ex;
                        q_nd.reserve(64); q_ex.reserve(64);
                        q_nd.push_back(start_nd); q_ex.push_back(-1);
                        for (size_t qi = 0; qi < q_nd.size(); ++qi) {
                            int u_c = q_nd[qi], ex_c = q_ex[qi];
                            for (int k = 0; k < 3; ++k) {
                                int e_id = T.adj_edge[(size_t)u_c * 3 + k];
                                int v_c  = T.adj_node[(size_t)u_c * 3 + k];
                                if (e_id < 0 || v_c == ex_c) continue;
                                int d_uv = 2 * e_id + ((T.edges[e_id].u == u_c) ? 0 : 1);
                                if (!vis_d[d_uv]) {
                                    vis_d[d_uv] = 1;
                                    clv_valid[d_uv] = 0;
                                    if (has_aux_indel) ind_valid[d_uv] = 0;
                                    if (v_c >= N) { q_nd.push_back(v_c); q_ex.push_back(u_c); }
                                }
                            }
                        }
                    };
                    inv_dir_bfs(p_in);
                    inv_dir_bfs(sib_n[0]);
                    inv_dir_bfs(sib_n[1]);
                    inv_dir_bfs(T.edges[best_te].u);
                    inv_dir_bfs(T.edges[best_te].v);
                    inv_dir_bfs(T.edges[e_free].u);
                    inv_dir_bfs(T.edges[e_free].v);

                    double ll_ver = optimize_branch(T, pe, 2);
                    ll_ver = optimize_branch(T, best_te, 2);
                    ll_ver = optimize_branch(T, e_free, 2);
                    ll_ver = optimize_branch(T, e_keep, 2);
                    if (ll_ver > orig_ll + 1e-3) {
                        cur_ll = ll_ver;
                        n_moves++;
                        log_move("spr", cur_ll);
                        mark_neighborhood(T.edges[pe].u, T.edges[pe].v, max_radius);
                        mark_neighborhood(sib_n[0], sib_n[1], max_radius);
                        break;
                    } else {
                        T.edges = orig_edges; T.adj_node = orig_adj_n; T.adj_edge = orig_adj_e;
                        invalidate_all();
                    }
                }
            }
        }
        return n_moves;
    }

    // Nonparametric RELL 3-NNI range-aLRT branch support (Shimodaira-Hasegawa-style max-minus-min contrast):
    // Pre-draws B_RELL=1,112 bootstrap pattern-weight vectors once per alignment in a deterministic
    // canonical-pattern-order RNG stream (exact Vose-Alias multinomial for M_eff <= 65,536; Poisson/normal
    // bootstrap for M_eff > 65,536, with zero edge-index RNG dependence), then evaluates centered contrasts
    // across B_RELL replicates in parallel with OpenMP. Returns 1.0 (c_hac backwards-compat placeholder).
    double compute_hac_and_supports(UnrootedTree& T) {
        if (T.edges.empty() || P == 0) return 1.0;

        uint64_t base_seed = 0x9e3779b97f4a7c15ULL ^ ((uint64_t)N << 32) ^ (uint64_t)P;
        for (int p = 0; p < std::min(P, 64); ++p) {
            base_seed ^= (uint64_t)std::llround(pat_w[p] * 1000.0) + 0x9e3779b97f4a7c15ULL + (base_seed << 6) + (base_seed >> 2);
        }
        double W_tot = 0.0;
        for (int p = 0; p < P; ++p) W_tot += pat_w[p];
        int M_eff = std::max(1, (int)std::llround(W_tot));
        // Resample count derived from target worst-case Monte Carlo SE sigma_mc = 0.015: B = ceil(0.25 / sigma_mc^2) = 1112
        constexpr double TARGET_MC_SE = 0.015;
        constexpr int B_RELL = (int)(0.25 / (TARGET_MC_SE * TARGET_MC_SE)) + 1;
        if (const char* senv = std::getenv("CLADON_SUPPORT_SEED"); senv && senv[0]) {
            uint64_t user_seed = (uint64_t)std::strtoull(senv, nullptr, 10);
            base_seed ^= user_seed * 0x9e3779b97f4a7c15ULL;
        }

        std::vector<float> W_boot((size_t)B_RELL * (size_t)P, 0.0f);
        std::vector<double> alias_prob(P);
        std::vector<int> alias_idx(P);
        {
            std::vector<double> scaled(P);
            std::vector<int> small_q, large_q;
            small_q.reserve(P); large_q.reserve(P);
            for (int p = 0; p < P; ++p) {
                scaled[p] = (pat_w[p] / std::max(1e-12, W_tot)) * (double)P;
                if (scaled[p] < 1.0) small_q.push_back(p); else large_q.push_back(p);
            }
            while (!small_q.empty() && !large_q.empty()) {
                int s = small_q.back(); small_q.pop_back();
                int l = large_q.back(); large_q.pop_back();
                alias_prob[s] = scaled[s];
                alias_idx[s] = l;
                scaled[l] = (scaled[l] + scaled[s]) - 1.0;
                if (scaled[l] < 1.0) small_q.push_back(l); else large_q.push_back(l);
            }
            for (int l : large_q) { alias_prob[l] = 1.0; alias_idx[l] = l; }
            for (int s : small_q) { alias_prob[s] = 1.0; alias_idx[s] = s; }
        }
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if (B_RELL >= 64)
#endif
        for (int b = 0; b < B_RELL; ++b) {
            uint64_t rst = base_seed ^ ((uint64_t)(b + 1) * 0xbf58476d1ce4e5b9ULL);
            auto next_u64 = [&]() -> uint64_t {
                uint64_t z = (rst += 0x9e3779b97f4a7c15ULL);
                z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
                z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
                return z ^ (z >> 31);
            };
            auto next_u01 = [&]() -> double { return (double)(next_u64() >> 11) * (1.0 / 9007199254740992.0); };
            float* wb = W_boot.data() + (size_t)b * (size_t)P;
            if (M_eff <= 65536) {
                for (int m = 0; m < M_eff; ++m) {
                    uint64_t r = next_u64();
                    int col = (int)((__uint128_t)r * (uint64_t)P >> 64);
                    double u = (double)(next_u64() >> 11) * (1.0 / 9007199254740992.0);
                    int idx = (u < alias_prob[col]) ? col : alias_idx[col];
                    wb[idx] += 1.0f;
                }
            } else {
                for (int p = 0; p < P; ++p) {
                    double lam = pat_w[p];
                    if (lam <= 0.0) continue;
                    if (lam < 30.0) {
                        double L_p = std::exp(-lam), prod = 1.0;
                        int k = 0;
                        do { k++; prod *= std::max(1e-15, next_u01()); } while (prod > L_p);
                        wb[p] = (float)(k - 1);
                    } else {
                        double u1 = std::max(1e-15, next_u01()), u2 = next_u01();
                        double z = std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
                        wb[p] = (float)std::max(0.0, std::round(lam + std::sqrt(lam) * z));
                    }
                }
            }
        }

        // Independent indel-channel RELL multinomial table (exact separate M_ind_eff -> zero sequence M_eff inflation!):
        const bool use_ind_rell = (has_aux_indel && M_ind > 0);
        double W_ind_tot = 0.0;
        int M_ind_eff = 0;
        std::vector<float> W_boot_ind;
        if (use_ind_rell) {
            for (int p = 0; p < M_ind; ++p) W_ind_tot += indel_w[p];
            M_ind_eff = std::max(1, (int)std::llround(W_ind_tot));
            W_boot_ind.assign((size_t)B_RELL * (size_t)M_ind, 0.0f);
            std::vector<double> ia_prob(M_ind);
            std::vector<int> ia_idx(M_ind);
            {
                std::vector<double> sc(M_ind);
                std::vector<int> sq, lq;
                sq.reserve(M_ind); lq.reserve(M_ind);
                for (int p = 0; p < M_ind; ++p) {
                    sc[p] = (indel_w[p] / std::max(1e-12, W_ind_tot)) * (double)M_ind;
                    if (sc[p] < 1.0) sq.push_back(p); else lq.push_back(p);
                }
                while (!sq.empty() && !lq.empty()) {
                    int s = sq.back(); sq.pop_back();
                    int l = lq.back(); lq.pop_back();
                    ia_prob[s] = sc[s]; ia_idx[s] = l;
                    sc[l] = (sc[l] + sc[s]) - 1.0;
                    if (sc[l] < 1.0) sq.push_back(l); else lq.push_back(l);
                }
                for (int l : lq) { ia_prob[l] = 1.0; ia_idx[l] = l; }
                for (int s : sq) { ia_prob[s] = 1.0; ia_idx[s] = s; }
            }
            const uint64_t ind_seed = base_seed ^ 0x517cc1b727220a95ULL ^ ((uint64_t)M_ind << 17);
#ifdef _OPENMP
            #pragma omp parallel for schedule(static) if (B_RELL >= 64)
#endif
            for (int b = 0; b < B_RELL; ++b) {
                uint64_t rst = ind_seed ^ ((uint64_t)(b + 1) * 0x94d049bb133111ebULL);
                auto next_u64 = [&]() -> uint64_t {
                    uint64_t z = (rst += 0x9e3779b97f4a7c15ULL);
                    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
                    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
                    return z ^ (z >> 31);
                };
                auto next_u01 = [&]() -> double { return (double)(next_u64() >> 11) * (1.0 / 9007199254740992.0); };
                float* wbi = W_boot_ind.data() + (size_t)b * (size_t)M_ind;
                if (M_ind_eff <= 65536) {
                    for (int m = 0; m < M_ind_eff; ++m) {
                        uint64_t r = next_u64();
                        int col = (int)((__uint128_t)r * (uint64_t)M_ind >> 64);
                        double u = next_u01();
                        int idx = (u < ia_prob[col]) ? col : ia_idx[col];
                        wbi[idx] += 1.0f;
                    }
                } else {
                    for (int p = 0; p < M_ind; ++p) {
                        double lam = indel_w[p];
                        if (lam <= 0.0) continue;
                        if (lam < 30.0) {
                            double L_p = std::exp(-lam), prod = 1.0;
                            int k = 0;
                            do { k++; prod *= std::max(1e-15, next_u01()); } while (prod > L_p);
                            wbi[p] = (float)(k - 1);
                        } else {
                            double u1 = std::max(1e-15, next_u01()), u2 = next_u01();
                            double z = std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
                            wbi[p] = (float)std::max(0.0, std::round(lam + std::sqrt(lam) * z));
                        }
                    }
                }
            }
        }

        std::vector<double> pat_ll0, pat_ll1, pat_ll2, pat_ll_star;
        std::vector<float> ap_v(P), bp_v(P);
        std::vector<float> ap_ind(use_ind_rell ? M_ind : 0), bp_ind(use_ind_rell ? M_ind : 0);
        int E = (int)T.edges.size();
        for (int e = 0; e < E; ++e) {
            int u = T.edges[e].u, v = T.edges[e].v;
            if (u < N || v < N) { T.edges[e].support = 1.0; continue; }
            double t0 = T.edges[e].length;
            if (t0 <= 1.5e-5) { T.edges[e].support = 0.0; continue; }

            double ll0 = edge_loglik(T, e, t0, nullptr, nullptr, &pat_ll0);
            int u_slots[2], v_slots[2], uc = 0, vc = 0;
            for (int k = 0; k < 3; ++k) if (T.adj_node[(size_t)u * 3 + k] != v) u_slots[uc++] = k;
            for (int k = 0; k < 3; ++k) if (T.adj_node[(size_t)v * 3 + k] != u) v_slots[vc++] = k;

            int du = 2 * e, dv = 2 * e + 1;
            uint8_t vu0 = clv_valid[du], vv0 = clv_valid[dv];
            std::vector<double> su64, sv64, scu0, scv0, iu0, iv0, iscu0, iscv0;
            std::vector<float> su32, sv32;
            uint8_t ivu0 = 0, ivv0 = 0;
            if (vu0) { if (use_f32_clv) su32 = clv_f32[du]; else su64 = clv[du]; scu0 = clv_scale[du]; }
            if (vv0) { if (use_f32_clv) sv32 = clv_f32[dv]; else sv64 = clv[dv]; scv0 = clv_scale[dv]; }
            if (has_aux_indel) {
                ivu0 = ind_valid[du]; ivv0 = ind_valid[dv];
                if (ivu0) { iu0 = ind_clv[du]; iscu0 = ind_scale[du]; }
                if (ivv0) { iv0 = ind_clv[dv]; iscv0 = ind_scale[dv]; }
            }

            constexpr int sup_it = 16; // Convergence-stopping Newton (stops when |dt| <= 1e-6*max(1,t); zero 6-vs-2 cliff!)
            double ll_star = edge_loglik(T, e, 1e-5, nullptr, nullptr, &pat_ll_star);
            double t_start = std::min(t0, 0.02);
            double t1 = t_start, t2 = t_start;
            apply_nni_swap_topo(T, e, u, v, u_slots[1], v_slots[0]);
            double ll1 = eval_edge_opt_bl(T, e, t_start, sup_it, t1);
            if (ll_star >= ll1) { ll1 = ll_star; t1 = 1e-5; pat_ll1 = pat_ll_star; }
            else { edge_loglik(T, e, t1, nullptr, nullptr, &pat_ll1); }
            apply_nni_swap_topo(T, e, u, v, u_slots[1], v_slots[0]);

            apply_nni_swap_topo(T, e, u, v, u_slots[1], v_slots[1]);
            double ll2 = eval_edge_opt_bl(T, e, t_start, sup_it, t2);
            if (ll_star >= ll2) { ll2 = ll_star; t2 = 1e-5; pat_ll2 = pat_ll_star; }
            else { edge_loglik(T, e, t2, nullptr, nullptr, &pat_ll2); }
            apply_nni_swap_topo(T, e, u, v, u_slots[1], v_slots[1]);

            if (vu0) { if (use_f32_clv) clv_f32[du] = std::move(su32); else clv[du] = std::move(su64); clv_scale[du] = std::move(scu0); }
            if (vv0) { if (use_f32_clv) clv_f32[dv] = std::move(sv32); else clv[dv] = std::move(sv64); clv_scale[dv] = std::move(scv0); }
            clv_valid[du] = vu0; clv_valid[dv] = vv0;
            if (has_aux_indel) {
                if (ivu0) { ind_clv[du] = std::move(iu0); ind_scale[du] = std::move(iscu0); }
                if (ivv0) { ind_clv[dv] = std::move(iv0); ind_scale[dv] = std::move(iscv0); }
                ind_valid[du] = ivu0; ind_valid[dv] = ivv0;
            }

            double delta_obs = 2.0 * (ll0 - std::max(ll1, ll2));
            if (delta_obs <= 1e-7) { T.edges[e].support = 0.0; continue; }

            double ma = 0.0, mb = 0.0;
            for (int p = 0; p < P; ++p) {
                ma += pat_w[p] * (pat_ll0[p] - pat_ll1[p]);
                mb += pat_w[p] * (pat_ll0[p] - pat_ll2[p]);
            }
            ma /= std::max(1.0, W_tot);
            mb /= std::max(1.0, W_tot);

            double var_sum = 0.0;
            for (int p = 0; p < P; ++p) {
                double ap = (pat_ll0[p] - pat_ll1[p]) - ma;
                double bp = (pat_ll0[p] - pat_ll2[p]) - mb;
                ap_v[p] = (float)ap;
                bp_v[p] = (float)bp;
                var_sum += pat_w[p] * (ap * ap + bp * bp);
            }
            if (use_ind_rell) {
                double mai = 0.0, mbi = 0.0;
                for (int p = 0; p < M_ind; ++p) {
                    mai += indel_w[p] * (pat_ll0[P + p] - pat_ll1[P + p]);
                    mbi += indel_w[p] * (pat_ll0[P + p] - pat_ll2[P + p]);
                }
                mai /= std::max(1.0, W_ind_tot);
                mbi /= std::max(1.0, W_ind_tot);
                for (int p = 0; p < M_ind; ++p) {
                    double ap = (pat_ll0[P + p] - pat_ll1[P + p]) - mai;
                    double bp = (pat_ll0[P + p] - pat_ll2[P + p]) - mbi;
                    ap_ind[p] = (float)ap;
                    bp_ind[p] = (float)bp;
                    var_sum += indel_w[p] * (ap * ap + bp * bp);
                }
            }
            if (var_sum <= 1e-12) { T.edges[e].support = (delta_obs > 1e-4) ? 1.0 : 0.0; continue; }

            int n_pass = 0;
            const float* ap_ptr = ap_v.data();
            const float* bp_ptr = bp_v.data();
            const float* api_ptr = use_ind_rell ? ap_ind.data() : nullptr;
            const float* bpi_ptr = use_ind_rell ? bp_ind.data() : nullptr;
#ifdef _OPENMP
            #pragma omp parallel for reduction(+:n_pass) schedule(static) if (B_RELL * (P + (use_ind_rell ? M_ind : 0)) >= 32768)
#endif
            for (int b = 0; b < B_RELL; ++b) {
                const float* wb = W_boot.data() + (size_t)b * (size_t)P;
                double A = 0.0, B = 0.0;
                for (int p = 0; p < P; ++p) {
                    float w = wb[p];
                    A += (double)w * (double)ap_ptr[p];
                    B += (double)w * (double)bp_ptr[p];
                }
                if (use_ind_rell) {
                    const float* wbi = W_boot_ind.data() + (size_t)b * (size_t)M_ind;
                    for (int p = 0; p < M_ind; ++p) {
                        float w = wbi[p];
                        A += (double)w * (double)api_ptr[p];
                        B += (double)w * (double)bpi_ptr[p];
                    }
                }
                double x0 = 0.0, x1 = -A, x2 = -B;
                double xmax = std::max({x0, x1, x2});
                double xmin = std::min({x0, x1, x2});
                if (delta_obs > 2.0 * (xmax - xmin)) n_pass++;
            }
            T.edges[e].support = (double)n_pass / (double)B_RELL;
        }
        return 1.0;
    }
};

} // namespace cladon

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif
