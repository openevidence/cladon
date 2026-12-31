#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include <string>
#include <algorithm>
#include <numeric>
#include <limits>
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
            if (static_cast<unsigned char>(c) <= ' ' || c == '(' || c == ')' || c == ':' || c == ',' || c == ';' || c == '[' || c == ']' || c == '\'' || c == '"') {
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
    std::string to_newick(const std::vector<std::string>& names, bool collapse_zero = false, double min_support = 0.0, const std::vector<uint8_t>* protected_edges = nullptr) const {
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
                    const bool is_prot = (protected_edges && ie >= 0 && ie < (int)protected_edges->size() && (*protected_edges)[ie] != 0);
                    fr.collapsed = collapse_zero && !is_prot && (edges[ie].support < min_support || bl <= 1.5e-5);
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

} // namespace cladon

#if defined(__clang__)
#pragma STDC FP_CONTRACT DEFAULT
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
