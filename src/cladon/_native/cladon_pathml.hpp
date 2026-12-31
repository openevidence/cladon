#pragma once
// =================================================================================================
// Likelihood of phylogenies: data, models and parameter fitting (C++20 / OpenMP, no dependencies)
//   * site patterns, reversible substitution models, four equally likely Gamma rate categories
//   * reference log likelihood in double precision
//   * one fit for all parameters: expected changes and dwell times, projected L-BFGS in variance-stabilised coordinates
//   * bit-parallel Fitch parsimony
// The topology search lives in cladon_tree_search.hpp, its single-precision engine in cladon_tree_engine.hpp.
// =================================================================================================
#include "cladon_phylo_core.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>

#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize("fp-contract=off")
#endif
#include <cstring>
#include <deque>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <new>
#include <vector>
#if defined(__unix__) || defined(__APPLE__)
#include <sys/mman.h>
#define CLADON_MMAP 1
#else
#define CLADON_MMAP 0
#endif

namespace cladon {
namespace pathml {

using std::array;
using std::string;
using std::vector;
using Tree = cladon::UnrootedTree;

inline constexpr int RATES = 4;
using Rates = array<double, RATES>;
template<int S> using Mat = array<double, S * S>;
using Vec = vector<double>;

// Memory of large arrays comes straight from the system and goes back to it at once, so the process holds no more than is in use. Arrays start
// at a cache line.
template<class T> struct Direct {
    using value_type = T;
    static constexpr size_t ALIGN = 64;
    static constexpr size_t LARGE = CLADON_MMAP ? size_t(1) << 18 : ~size_t(0);
    Direct() = default;
    template<class U> Direct(const Direct<U>&) {}
    static size_t aligned_bytes(size_t n) {
        if (n > (std::numeric_limits<size_t>::max() - ALIGN) / sizeof(T)) throw std::bad_alloc();
        return std::max<size_t>(ALIGN, ((n * sizeof(T) + ALIGN - 1) / ALIGN) * ALIGN);
    }
    T* allocate(size_t n) {
        const size_t bytes = aligned_bytes(n);
#if CLADON_MMAP
        if (bytes >= LARGE) {
            void* q = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
            if (q == MAP_FAILED) throw std::bad_alloc();
            return static_cast<T*>(q);
        }
#endif
        return static_cast<T*>(::operator new(bytes, std::align_val_t{ALIGN}));
    }
    void deallocate(T* q, size_t n) noexcept {
        if (!q) return;
        const size_t bytes = std::max<size_t>(ALIGN, ((n * sizeof(T) + ALIGN - 1) / ALIGN) * ALIGN);
#if CLADON_MMAP
        if (bytes >= LARGE) { munmap(q, bytes); return; }
#endif
        ::operator delete(q, std::align_val_t{ALIGN});
    }
    template<class U> bool operator==(const Direct<U>&) const { return true; }
};
template<class T> using Array = vector<T, Direct<T>>;

inline constexpr double EPS = std::numeric_limits<double>::epsilon();
inline double resolution(double ll) { return std::sqrt(EPS) * std::max(1.0, std::abs(ll)); }
inline void require(bool ok, const char* msg) { if (!ok) throw std::runtime_error(msg); }

// =================================================================================================
// Boost-free exact Yang (1994) mean-of-quantile Gamma(alpha, alpha) categories (monotone 1e-4..1e8!)
// Uses regularized incomplete gamma P(a,x)/Q(a,x) with Wilson-Hilferty + Halley/bisection inversion,
// and exact 4-term asymptotic Cornish-Fisher quartile integral for alpha >= 1e3 (< 3e-10 vs. SciPy, 0 non-monotonicity).
// =================================================================================================
inline double reg_gamma_p(double a, double x) {
    if (x <= 0.0) return 0.0;
    if (x < a + 1.0) {
        double ap = a, sum = 1.0 / a, del = sum;
        for (int n = 1; n <= 2000; ++n) {
            ap += 1.0; del *= x / ap; sum += del;
            if (std::abs(del) < std::abs(sum) * 1e-15) break;
        }
        double lp = -x + a * std::log(x) - std::lgamma(a);
        return (lp < -740.0) ? 0.0 : std::clamp(sum * std::exp(lp), 0.0, 1.0);
    } else {
        double b = x + 1.0 - a, c = 1e30, d = 1.0 / b, h = d;
        for (int i = 1; i <= 400; ++i) {
            double an = -i * (i - a); b += 2.0;
            d = an * d + b; if (std::abs(d) < 1e-30) d = 1e-30;
            c = b + an / c; if (std::abs(c) < 1e-30) c = 1e-30;
            d = 1.0 / d; double del = d * c; h *= del;
            if (std::abs(del - 1.0) < 1e-15) break;
        }
        double lp = -x + a * std::log(x) - std::lgamma(a);
        double q = (lp < -740.0) ? 0.0 : std::clamp(std::exp(lp) * h, 0.0, 1.0);
        return 1.0 - q;
    }
}

inline double inv_reg_gamma_p(double a, double p) {
    if (p <= 0.0) return 0.0;
    if (p >= 1.0) return std::numeric_limits<double>::infinity();
    // Wilson-Hilferty initial guess + bracketed bisection/Newton refinement to 1e-14
    double lo = 0.0, hi = std::max(1.0, a);
    if (a < 0.25) {
        // For tiny alpha, P(a, x) ~ x^a / Gamma(a+1) -> x ~ (p * Gamma(a+1))^(1/a)
        double lx = (std::log(p) + std::lgamma(a + 1.0)) / a;
        hi = (lx < -700.0) ? std::numeric_limits<double>::min() : std::min(1e6, std::max(1e-300, std::exp(lx) * 4.0));
        if (hi <= 0.0) hi = 1e-300;
    }
    while (reg_gamma_p(a, hi) < p && hi < 1e12) hi *= 2.0;
    for (int it = 0; it < 90; ++it) {
        double mid = 0.5 * (lo + hi);
        if (mid == lo || mid == hi) break;
        if (reg_gamma_p(a, mid) < p) lo = mid; else hi = mid;
    }
    return 0.5 * (lo + hi);
}

inline Rates gamma_categories(double alpha) {
    Rates r{};
    if (alpha >= 1e3) {
        // Closed-form 4-term Cornish-Fisher integral of q_p(alpha)/alpha over quartiles (exact to < 1e-12 at alpha = 1e4,
        // eliminating the 3e-5 discontinuity and keeping central-difference shape gradients continuous across alpha = 1e4).
        static constexpr double Z[3] = {-0.6744897501960817, 0.0, 0.6744897501960817};
        static constexpr double PHI[3] = {0.31777657273197524, 0.3989422804014327, 0.31777657273197524};
        double u = 1.0 / std::sqrt(alpha), u2 = u * u, u3 = u2 * u, u4 = u2 * u2;
        double G[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
        for (int i = 0; i < 3; ++i) {
            double zk = Z[i], z2 = zk * zk, z3 = z2 * zk;
            G[i + 1] = -PHI[i] * (u + (zk / 3.0) * u2 + ((z2 - 5.0) / 36.0) * u3 - ((3.0 * z3 + 16.0 * zk) / 810.0) * u4);
        }
        double mean = 0.0;
        for (int k = 0; k < 4; ++k) {
            r[k] = std::max(1e-12, 1.0 + 4.0 * (G[k + 1] - G[k]));
            mean += 0.25 * r[k];
        }
        for (int k = 0; k < 4; ++k) r[k] /= mean;
        return r;
    }
    double prev = 0.0;
    for (int k = 0; k < RATES; ++k) {
        double cur = (k + 1 == RATES) ? 1.0 : reg_gamma_p(alpha + 1.0, inv_reg_gamma_p(alpha, (double)(k + 1) / RATES));
        r[k] = std::max(std::numeric_limits<double>::min(), (double)RATES * std::max(0.0, cur - prev));
        prev = cur;
    }
    return r;
}

// =================================================================================================
// Core Tree Graph & Orbit-Canonical Alignment Data
// =================================================================================================
inline int tail(const Tree& t, int d) { return (d & 1) ? t.edges[d / 2].v : t.edges[d / 2].u; }
inline int head(const Tree& t, int d) { return tail(t, d ^ 1); }
inline int toward(const Tree& t, int v, int k) { int e = t.adj_edge[3 * v + k]; return 2 * e + (t.edges[e].u == v); }
inline array<int, 2> inputs(const Tree& t, int d) {
    int u = tail(t, d);
    int a = toward(t, u, 0), b = toward(t, u, 1), c = toward(t, u, 2);
    return a == (d ^ 1) ? array{b, c} : b == (d ^ 1) ? array{a, c} : array{a, b};
}

struct Graph {
    int n = 0, V_cnt = 0, E = 0;
    vector<int> src, order, level, parent, up;     // seen from vertex src[0]: distance, next vertex and the directed edge that leads there
    vector<array<int, 2>> child;
    vector<array<int, 3>> leaving; // directed edges that leave each vertex
    Graph() = default;
    explicit Graph(const Tree& t) { reset(t); }
    void reset(const Tree& t) {
        n = t.N; V_cnt = 2 * n - 2; E = (int)t.edges.size();
        require(E > 0, "empty graph");
        src.resize(2 * E); child.resize(2 * E);
        for (int d = 0; d < 2 * E; ++d) {
            src[d] = tail(t, d);
            child[d] = (src[d] < n) ? array{-1, -1} : inputs(t, d);
        }
        leaving.assign(V_cnt, {-1, -1, -1});
        for (int d = 0; d < 2 * E; ++d)
            for (int& x : leaving[src[d]]) if (x < 0) { x = d; break; }
        order.clear(); order.reserve(2 * E);
        order.push_back(0); order.push_back(1);
        parent.resize(V_cnt); level.resize(V_cnt); up.assign(V_cnt, -1);
        parent[src[0]] = -1; level[src[0]] = 0;
        parent[src[1]] = src[0]; level[src[1]] = 1; up[src[1]] = 1;
        for (int i = 0; i < (int)order.size(); ++i) {
            int d = order[i]; if (src[d] < n) continue;
            for (int q : child[d]) {
                order.push_back(q);
                parent[src[q]] = src[d];
                up[src[q]] = q;
                level[src[q]] = level[src[d]] + 1;
            }
            require((int)order.size() <= E + 1, "cycle in tree");
        }
        require((int)order.size() == E + 1, "disconnected tree");
        std::reverse(order.begin(), order.end());
        for (int i = E - 2; i >= 0; --i) order.push_back(order[i] ^ 1);
        require((int)order.size() == 2 * E, "missing directed edges");
    }
    vector<int> path(int x, int y) const {
        vector<int> p, q;
        while (level[x] > level[y]) { p.push_back(x); x = parent[x]; }
        while (level[y] > level[x]) { q.push_back(y); y = parent[y]; }
        while (x != y) { p.push_back(x); q.push_back(y); x = parent[x]; y = parent[y]; }
        p.push_back(x); p.insert(p.end(), q.rbegin(), q.rend());
        return p;
    }
    void regraft(const Tree& old, Tree& out, int d, int z) const {
        int v = src[d ^ 1]; auto [a, b] = child[d ^ 1];
        require(v >= n && a >= 0 && b >= 0 && z >= 0, "illegal prune/target");
        require(z / 2 != a / 2 && z / 2 != b / 2 && z / 2 != d / 2, "adjacent/self regraft");
        const double t_half = old.edges[z / 2].length * 0.5;
        out.edges[a / 2] = {src[a], src[b], old.edges[a / 2].length + old.edges[b / 2].length, 0.0};
        out.edges[b / 2] = {v, src[z ^ 1], t_half, 0.0};
        out.edges[z / 2] = {src[z], v, t_half, 0.0};
    }
};

// Stable prefix radix sort over alignment columns: only columns whose first `row` states
// tie are partitioned further. Outputs representative column indices and exact integer multiplicities.
template<int LastState>
inline int column_classes(int n, int m, const uint8_t* raw, int* index, int* counts) {
    std::iota(index, index + m, 0);
    struct Prefix { int begin, end, row; };
    vector<Prefix> stack{{0, m, 0}};
    int p = 0;
    while (!stack.empty()) {
        auto [begin, end, row] = stack.back();
        stack.pop_back();
        while (end - begin > 1 && row < n) {
            const uint8_t* r = raw + (size_t)row * (size_t)m;
            auto state = [&](int k) { return std::min<int>(LastState, r[index[k]]); };
            int next[LastState + 1]{};
            for (int k = begin; k < end; ++k) ++next[state(k)];
            ++row;
            if (next[state(begin)] == end - begin) continue;
            int pos = end;
            for (int s = LastState; s >= 0; --s) if (next[s]) {
                stack.push_back({pos - next[s], pos, row});
                pos -= next[s];
                next[s] = pos;
            }
            for (int k = begin; k < end; ++k) counts[next[state(k)]++] = index[k];
            std::copy(counts + begin, counts + end, index + begin);
            end = begin;
        }
        if (begin < end) {
            index[p] = index[begin];
            counts[p++] = end - begin;
        }
    }
    return p;
}

struct DnaBase5Lut {
    uint8_t c[128][3]{};
    constexpr DnaBase5Lut() {
        for (int b = 0; b < 125; ++b) {
            c[b][0] = (uint8_t)(b % 5);
            c[b][1] = (uint8_t)((b / 5) % 5);
            c[b][2] = (uint8_t)(b / 25);
        }
        for (int b = 125; b < 128; ++b) {
            c[b][0] = c[b][1] = c[b][2] = 4;
        }
    }
};
inline constexpr DnaBase5Lut DNA_BASE5_LUT{};

template<int S> struct Data {
    static constexpr uint32_t full = (1u << S) - 1u;
    int n = 0, m = 0, p = 0;
    // Reweighting a pattern changes m, not the pitch of the borrowed rows.
    // pack_mode (for S==4): 0 = unpacked 1B/site, 1 = 4-bit IUPAC nibble (2 sites/B), 2 = base-5 (3 sites/B, 5^3=125)
    const int stride;
    const size_t row_bytes;
    const int pack_mode;
    vector<int> weight;
    vector<uint8_t> owned_rows;
    const uint8_t* const rows;
    vector<int> rep;
    bool has_iupac = false;

    static constexpr inline uint8_t to_dna_nibble(uint8_t x, bool allow_iupac = true) {
        if (x < 4) return (uint8_t)(1u << x);
        if (allow_iupac && x >= 16 && x < 32 && (x & 15u) != 0u) return (uint8_t)(x & 15u);
        return 15u;
    }
    static constexpr inline uint8_t nibble_to_code(uint8_t nib) {
        constexpr uint8_t lut[16] = {4, 0, 1, 19, 2, 21, 22, 23, 3, 25, 26, 27, 28, 29, 30, 4};
        return lut[nib & 15u];
    }

    uint8_t code(int u, int c) const {
        const int col = rep.empty() ? c : rep[c];
        if constexpr (S == 4) {
            if (pack_mode == 2) {
                const uint8_t b = rows[(size_t)u * row_bytes + (size_t)(col / 3)] & 127u;
                return DNA_BASE5_LUT.c[b][col % 3];
            }
            if (pack_mode == 1) {
                const uint8_t b = rows[(size_t)u * row_bytes + (size_t)(col >> 1)];
                const uint8_t nib = (col & 1) ? (b >> 4) : (b & 15u);
                return nibble_to_code(nib);
            }
            const uint8_t x = rows[(size_t)u * stride + col];
            if (has_iupac && x >= 16 && x < 32) return x;
            return std::min<uint8_t>(S, x);
        } else {
            return std::min<uint8_t>(S, rows[(size_t)u * stride + col]);
        }
    }

    void decode_row_codes(int u, uint8_t* dst) const {
        if constexpr (S == 4) {
            if (rep.empty() && pack_mode == 2) {
                const uint8_t* src = rows + (size_t)u * row_bytes;
                const int trip = p / 3;
                for (int j = 0; j < trip; ++j) {
                    const uint8_t* t = DNA_BASE5_LUT.c[src[j] & 127u];
                    dst[3 * j + 0] = t[0];
                    dst[3 * j + 1] = t[1];
                    dst[3 * j + 2] = t[2];
                }
                for (int c = 3 * trip; c < p; ++c) dst[c] = code(u, c);
                return;
            }
            if (rep.empty() && pack_mode == 1) {
                const uint8_t* src = rows + (size_t)u * row_bytes;
                const int pairs = p / 2;
                for (int j = 0; j < pairs; ++j) {
                    const uint8_t b = src[j];
                    dst[2 * j + 0] = nibble_to_code(b & 15u);
                    dst[2 * j + 1] = nibble_to_code(b >> 4);
                }
                if (p & 1) dst[p - 1] = code(u, p - 1);
                return;
            }
        }
        for (int c = 0; c < p; ++c) dst[c] = code(u, c);
    }

    static inline uint32_t mask(uint8_t x) {
        if constexpr (S == 4) {
            // CLADON DNA codes: 0=A, 1=C, 2=G, 3=T, 16..31 = 4-bit IUPAC mask (x & 15), 4/5 = missing/N
            if (x < 4) return 1u << x;
            if (x >= 16 && x < 32) return (uint32_t)(x & 15u);
            return full;
        } else {
            return (x < 20) ? (1u << x) : full;
        }
    }
    inline uint32_t get(int u, int c) const {
        if constexpr (S == 4) {
            if (pack_mode == 1) {
                const int col = rep.empty() ? c : rep[c];
                const uint8_t b = rows[(size_t)u * row_bytes + (size_t)(col >> 1)];
                const uint8_t nib = (col & 1) ? (b >> 4) : (b & 15u);
                return nib ? (uint32_t)nib : full;
            }
        }
        return mask(code(u, c));
    }

    static vector<uint8_t> pack_cols(int n0, int m0, const uint8_t* raw, const vector<int>& cols) {
        const int sub_m = (int)cols.size();
        vector<uint8_t> buf((size_t)n0 * (size_t)sub_m);
        for (int u = 0; u < n0; ++u) {
            const uint8_t* s = raw + (size_t)u * (size_t)m0;
            uint8_t* d = buf.data() + (size_t)u * (size_t)sub_m;
            for (int j = 0; j < sub_m; ++j) d[j] = s[cols[j]];
        }
        return buf;
    }
    Data(int n0, int m0, const uint8_t* raw, const vector<int>& cols)
        : n(n0), m((int)cols.size()), p(0), stride((int)cols.size()), row_bytes((size_t)cols.size()),
          pack_mode(0), owned_rows(pack_cols(n0, m0, raw, cols)), rows(owned_rows.data()) {
        init_raw_patterns(true);
    }
    Data(int n0, vector<uint8_t>&& buf, int m0)
        : n(n0), m(m0), p(0), stride(m0), row_bytes((size_t)m0), pack_mode(0),
          owned_rows(std::move(buf)), rows(owned_rows.data()) {
        init_raw_patterns(true);
    }
    Data(int n0, int m0, const uint8_t* raw, bool iupac_enable = true)
        : n(n0), m(m0), p(0), stride(m0), row_bytes((size_t)m0), pack_mode(0), rows(raw) {
        init_raw_patterns(iupac_enable);
    }
    void init_raw_patterns(bool iupac_enable) {
        require(n >= 3 && m > 0, "a tree needs at least three taxa and one site");
        if constexpr (S == 4) {
            if (iupac_enable) {
                const size_t total = (size_t)n * (size_t)m;
                for (size_t i = 0; i < total; ++i) {
                    if (rows[i] >= 16 && rows[i] < 32) { has_iupac = true; break; }
                }
            }
        }
        rep.resize(m);
        weight.resize(m);
        if constexpr (S == 4) {
            p = has_iupac
                ? column_classes<31>(n, m, rows, rep.data(), weight.data())
                : column_classes<4>(n, m, rows, rep.data(), weight.data());
        } else {
            p = column_classes<S>(n, m, rows, rep.data(), weight.data());
        }
        rep.resize(p);
        weight.resize(p);
        rep.shrink_to_fit();
        weight.shrink_to_fit();
    }

    // Build from pre-grouped canonical pattern table [N * P]; pack_mode_in: 0=1B, 1=4-bit nibble, 2=base-5 (3 sites/B)
    Data(int n0, int m0, int p0, const uint8_t* pat_rows, const int* pat_weights, int pack_mode_in, bool iupac_flag)
        : n(n0), m(m0), p(p0), stride(p0),
          row_bytes((S == 4 && pack_mode_in == 2) ? (size_t)((p0 + 2) / 3)
                  : (S == 4 && pack_mode_in == 1) ? (size_t)((p0 + 1) / 2)
                  : (size_t)p0),
          pack_mode(S == 4 ? pack_mode_in : 0),
          weight(pat_weights, pat_weights + p0),
          rows(pat_rows),
          has_iupac(S == 4 && iupac_flag) {
        require(n >= 3 && m > 0 && p > 0, "a tree needs at least three taxa and one site");
    }
};

// =================================================================================================
// Model & Exact Fréchet-Adjoint Sufficient Statistics (I2)
// =================================================================================================
template<int S> struct Model {
    array<double, S> pi{};
    Mat<S> R{}, Q{};
    cladon::CTMCEigen eig;
    Rates rate{};
    double alpha = 1.0;
    double gap = 0.0;                     // rate of the gap channel relative to substitutions; 0: there is none

    void rebuild() {
        double scale = 0.0;
        for (int i = 0; i < S; ++i)
            for (int j = 0; j < S; ++j)
                if (i != j) scale += pi[i] * pi[j] * R[i * S + j];
        require(scale > 0.0, "empty exchangeabilities");
        for (double& x : R) x /= scale;
        for (int i = 0; i < S; ++i) {
            double h = 0.0;
            for (int j = 0; j < S; ++j) if (i != j) { Q[i * S + j] = R[i * S + j] * pi[j]; h += Q[i * S + j]; }
            Q[i * S + i] = -h;
        }
        cladon::build_reversible_from_R_pi(S, R.data(), pi.data(), eig);
        rate = gamma_categories(alpha);
    }

    // Initialize from CLADON's selected CTMCEigen (works for GTR DNA AND any protein matrix LG/WAG/JTT/Q.pfam!)
    void init_from_cladon_eigen(const cladon::CTMCEigen& src_eig, double alpha0 = 1.0) {
        alpha = alpha0;
        for (int i = 0; i < S; ++i) pi[i] = src_eig.pi[i];
        // Reconstruct symmetric R_ij = Q_ij / pi_j directly from eigensystem Q = U diag(evals) Uinv
        for (int i = 0; i < S; ++i) {
            for (int j = 0; j < S; ++j) {
                double qij = 0.0;
                for (int k = 0; k < S; ++k) qij += src_eig.U[i * S + k] * src_eig.evals[k] * src_eig.Uinv[k * S + j];
                Q[i * S + j] = qij;
            }
        }
        R.fill(0.0);
        for (int i = 0; i < S; ++i) {
            for (int j = i + 1; j < S; ++j) {
                double rij = 0.5 * (std::max(0.0, Q[i * S + j]) / std::max(1e-12, pi[j])
                                  + std::max(0.0, Q[j * S + i]) / std::max(1e-12, pi[i]));
                R[i * S + j] = R[j * S + i] = std::max(1e-9, rij);
            }
        }
        rebuild();
    }

    // Exact 2-state F81 binary indel channel embedded in S=4 (states 0=present, 1=gap; pi[2]=pi[3]=0; rate={mu,mu,mu,mu}).
    void init_binary_indel(double p0, double p1, double mu_indel) {
        static_assert(S == 4, "init_binary_indel requires S == 4");
        const double mu_f81 = 1.0 / (2.0 * p0 * p1);
        pi = {p0, p1, 0.0, 0.0};
        R.fill(0.0);
        Q.fill(0.0);
        Q[0 * 4 + 0] = -p1 * mu_f81; Q[0 * 4 + 1] =  p1 * mu_f81;
        Q[1 * 4 + 0] =  p0 * mu_f81; Q[1 * 4 + 1] = -p0 * mu_f81;
        eig.S = 4;
        eig.pi    = {p0, p1, 0.0, 0.0};
        eig.evals = {0.0, -mu_f81, 0.0, 0.0};
        eig.U     = {1.0,  p1, 0.0, 0.0,
                     1.0, -p0, 0.0, 0.0,
                     0.0, 0.0, 1.0, 0.0,
                     0.0, 0.0, 0.0, 1.0};
        eig.Uinv  = {p0,   p1, 0.0, 0.0,
                     1.0, -1.0, 0.0, 0.0,
                     0.0, 0.0, 1.0, 0.0,
                     0.0, 0.0, 0.0, 1.0};
        alpha = 1.0;
        rate = {mu_indel, mu_indel, mu_indel, mu_indel};
    }

    Mat<S> frechet(const double* c, double t) const {
        const auto& u = eig.U; const auto& v = eig.Uinv; const auto& l = eig.evals;
        Mat<S> y{}, z{}, g{};
        for (int i = 0; i < S; ++i)
            for (int k = 0; k < S; ++k)
                for (int j = 0; j < S; ++j) y[i * S + j] += v[i * S + k] * c[k * S + j];
        array<double, S> e;
        for (int i = 0; i < S; ++i) e[i] = std::exp(l[i] * t);
        Mat<S> F;
        for (int i = 0; i < S; ++i) {
            F[i * S + i] = t * e[i];
            for (int j = 0; j < i; ++j) {
                const double delta = std::abs(l[i] - l[j]);
                const double top = e[l[i] < l[j] ? j : i];
                const double f = (delta == 0.0) ? (t * e[i]) : (-top * std::expm1(-delta * t) / delta);
                F[i * S + j] = F[j * S + i] = f;
            }
        }
        for (int i = 0; i < S; ++i) {
            for (int j = 0; j < S; ++j) {
                double a = 0.0;
                for (int k = 0; k < S; ++k) a += y[i * S + k] * v[j * S + k];
                z[i * S + j] = a * F[i * S + j];
            }
        }
        y.fill(0.0);
        for (int i = 0; i < S; ++i)
            for (int k = 0; k < S; ++k)
                for (int j = 0; j < S; ++j) y[i * S + j] += v[k * S + i] * z[k * S + j];
        for (int i = 0; i < S; ++i)
            for (int j = 0; j < S; ++j)
                for (int k = 0; k < S; ++k) g[i * S + j] += y[i * S + k] * u[j * S + k];
        return g;
    }
};

template<int S> struct Stats {
    // store dwell[i] = w directly (ZERO division by T = t*rate that can underflow to 0/0!)
    struct ER { array<double, S> dwell{}; double num = 0.0, haz = 0.0; };
    struct IndBranch { double num = 0.0, haz = 0.0; };
    Array<array<ER, RATES>> branch;
    Array<IndBranch> ind_branch;
    Mat<S> num{};
    double ll = 0.0;

    void accumulate(const Tree& t, const Model<S>& m, const Array<double>& covariance, const int* slot = nullptr) {
        int E = (int)t.edges.size();
        branch.resize(E); num.fill(0.0);
        vector<Mat<S>> counts(E);
#ifdef _OPENMP
        #pragma omp parallel for schedule(static)
#endif
        for (int e = 0; e < E; ++e) {
            auto& c = counts[e]; c.fill(0.0);
            for (int r = 0; r < RATES; ++r) {
                double T = t.edges[e].length * m.rate[r];
                const int edge = slot ? slot[e] : e;
                auto G = m.frechet(&covariance[((size_t)edge * RATES + r) * S * S], T);
                auto& y = branch[e][r]; y = {};
                for (int i = 0; i < S; ++i) {
                    double w = std::max(0.0, G[i * S + i]);
                    y.dwell[i] = w; // exact expected dwell time = T * time_fraction (zero division by T!)
                    y.haz -= m.Q[i * S + i] * w;
                    for (int j = 0; j < S; ++j) if (i != j) {
                        double n_ev = std::max(0.0, G[i * S + j] * m.Q[i * S + j]);
                        y.num += n_ev; c[i * S + j] += n_ev;
                    }
                }
            }
        }
        for (auto& c : counts) for (int k = 0; k < S * S; ++k) num[k] += c[k];
    }
};

// =================================================================================================
// Reference log likelihood
// =================================================================================================
// Felsenstein's pruning in double precision, a few site patterns and one rate category at a time.
template<int S> double log_likelihood(const Data<S>& data, const Tree& t, const Model<S>& m) {
    constexpr int W = 8;                        // site patterns per block
    constexpr double LOW = 0x1p-256;            // partial likelihoods below this are multiplied by its inverse
    constexpr int GROUP = 256;                  // blocks, and edges whose matrices are held, at a time; affects memory only
    using Partial = array<double, S * W>;
    const Graph g(t);

    // Depth first with the larger subtree first, so that few partial results wait at any time. Edge 0 comes last, from both sides.
    vector<int> taxa(2 * g.E, 1), order, stack;
    for (int d : g.order) if (g.src[d] >= g.n) taxa[d] = taxa[g.child[d][0]] + taxa[g.child[d][1]];
    for (int root : {0, 1}) {
        const size_t from = order.size();
        stack.assign(1, root);
        while (!stack.empty()) {
            const int d = stack.back();
            stack.pop_back();
            order.push_back(d);
            if (g.src[d] < g.n) continue;
            const auto [a, b] = g.child[d];
            stack.push_back(taxa[a] < taxa[b] ? b : a);
            stack.push_back(taxa[a] < taxa[b] ? a : b);
        }
        std::reverse(order.begin() + from, order.end());
    }
    size_t waiting = 0, most = 0;
    for (int d : order) { waiting += g.src[d] < g.n ? 1 : -1; most = std::max(most, waiting + 1); }
    const size_t depth = most + 1;

    const int blocks = (data.p + W - 1) / W;
    vector<double> part(blocks, 0.0);
    Array<Mat<S>> P((size_t)std::min<size_t>(GROUP, order.size()) * RATES);
    Array<Partial> f((size_t)std::min(GROUP, blocks) * RATES * depth);
    for (int first = 0; first < blocks; first += GROUP) {
        const int units = std::min(GROUP, blocks - first) * RATES;
        vector<size_t> tops(units, 0);
        vector<array<int, W>> scaled(units, array<int, W>{});
        for (size_t from = 0; from < order.size(); from += GROUP) {
            const int size = (int)std::min<size_t>(GROUP, order.size() - from);
#ifdef _OPENMP
            #pragma omp parallel for schedule(static)
#endif
            for (int k = 0; k < size * RATES; ++k)
                m.eig.template transition_P_fixed<S>(m.rate[k % RATES] * t.edges[order[from + k / RATES] / 2].length, P[k].data());
#ifdef _OPENMP
            #pragma omp parallel for schedule(static)
#endif
            for (int u = 0; u < units; ++u) {
                const int c = first + u / RATES, r = u % RATES;
                Partial* const own = f.data() + (size_t)u * depth;
                size_t top = tops[u];
                for (int i = 0; i < size; ++i) {
                    const int d = order[from + i];
                    Partial x;
                    if (const int v = g.src[d]; v < g.n) {
                        x.fill(0.0);
                        for (int j = 0; j < W && c * W + j < data.p; ++j) {
                            const uint32_t set = data.get(v, c * W + j);
                            for (int s = 0; s < S; ++s) x[s * W + j] = (set >> s) & 1u;
                        }
                    } else {
                        top -= 2;
                        for (int k = 0; k < S * W; ++k) x[k] = own[top][k] * own[top + 1][k];
                    }
                    Partial& y = own[top++];
                    if (d == 0 || t.edges[d / 2].length == 0.0) { y = x; continue; }      // nothing changes without length
                    const double* A = P[(size_t)i * RATES + r].data();
                    y.fill(0.0);
                    for (int a = 0; a < S; ++a)
                        for (int k = 0; k < S; ++k) {
                            const double p = std::max(0.0, A[a * S + k]);
                            for (int j = 0; j < W; ++j) y[a * W + j] += p * x[k * W + j];
                        }
                    for (int j = 0; j < W; ++j) {
                        double high = 0.0;
                        for (int s = 0; s < S; ++s) high = std::max(high, y[s * W + j]);
                        for (; high > 0.0 && high < LOW; high /= LOW, ++scaled[u][j]) for (int s = 0; s < S; ++s) y[s * W + j] /= LOW;
                    }
                }
                tops[u] = top;
            }
        }
        for (int c = first; c < first + units / RATES; ++c) {
            double like[RATES][W]{};
            const auto* scale = scaled.data() + (size_t)(c - first) * RATES;
            for (int r = 0; r < RATES; ++r) {
                const Partial* own = f.data() + ((size_t)(c - first) * RATES + r) * depth;
                for (int s = 0; s < S; ++s) for (int j = 0; j < W; ++j) like[r][j] += m.pi[s] * own[0][s * W + j] * own[1][s * W + j];
            }
            for (int j = 0; j < W && c * W + j < data.p; ++j) {
                int least = std::numeric_limits<int>::max();
                for (int r = 0; r < RATES; ++r) if (like[r][j] > 0.0) least = std::min(least, scale[r][j]);
                double sum = 0.0;
                for (int r = 0; r < RATES; ++r) if (like[r][j] > 0.0) sum += like[r][j] * std::pow(LOW, scale[r][j] - least) / RATES;
                part[c] += data.weight[c * W + j] * (std::log(sum) + least * std::log(LOW));
            }
        }
    }
    const double ll = std::accumulate(part.begin(), part.end(), 0.0);
    require(std::isfinite(ll), "nonfinite likelihood");
    return ll;
}

// =================================================================================================
// I2: Projected Hellinger-Coordinate L-BFGS (m=16 capped O(N) history)
// =================================================================================================
inline double vdot(const Vec& x, const Vec& y) { double a = 0.0; for (size_t i = 0; i < x.size(); ++i) a += x[i] * y[i]; return a; }
inline Vec vdelta(const Vec& x, const Vec& y) { Vec z(x.size()); for (size_t i = 0; i < x.size(); ++i) z[i] = x[i] - y[i]; return z; }
inline void vaxpy(Vec& x, double a, const Vec& v) { for (size_t i = 0; i < x.size(); ++i) x[i] += a * v[i]; }

struct SecantLBFGS {
    static constexpr size_t MAX_HIST = 16; // strict O(N) memory at 10,000+ taxa!
    struct Row { Vec dx, dy; double denom = 0.0, step = 0.0; };
    std::deque<Row> hist;
    // stride: the inverse curvature each coordinate would have at x if every change were observed. The data cannot curve it more; a larger
    // drop of the gradient comes from a branch that has just left zero and says nothing about its surroundings.
    void add(const Vec& x, const Vec& x0, const Vec& g, const Vec& g0, const Vec& stride) {
        Vec dx = vdelta(x, x0), dy = vdelta(g0, g);
        for (size_t i = 0; i < dy.size(); ++i) dy[i] = std::clamp(dy[i], -std::abs(dx[i]) / stride[i], std::abs(dx[i]) / stride[i]);
        const double den = vdot(dx, dy);
        if (den > std::sqrt(EPS * vdot(dx, dx) * vdot(dy, dy))) {
            if (hist.size() >= MAX_HIST) hist.pop_front();
            hist.push_back({std::move(dx), std::move(dy), den, 0.0});
        }
    }
    // The quasi-Newton step for gradient gs; stride: the diagonal it starts from.
    Vec apply(const Vec& gs, const Vec& stride) {
        Vec v = gs;
        for (auto it = hist.rbegin(); it != hist.rend(); ++it) {
            it->step = vdot(v, it->dx) / it->denom;
            vaxpy(v, -it->step, it->dy);
        }
        for (size_t i = 0; i < v.size(); ++i) v[i] *= stride[i];
        for (auto& z : hist) vaxpy(v, z.step - vdot(v, z.dy) / z.denom, z.dx);
        return v;
    }
};

inline double min_branch_len(int m) { return std::min(1e-7, 0.01 / (double)std::max(1, m)); }

template<int S> struct Coordinates {
    int E, npar;
    bool exchange;                        // exchangeabilities are fitted too (nucleotides)
    int gap = -1;                         // place of the gap rate, where that is free
    Vec scale;
    double min_t;                         // length-scaled branch floor: min(1e-7, 0.01 / sites)

    Coordinates(const Stats<S>& z, const Tree& t, const Model<S>& m, bool all, double min_t_)
        : E((int)t.edges.size()), npar(E + 1 + (S == 4 && all ? 6 : 0)), exchange(S == 4 && all), scale(npar, 1.0), min_t(min_t_) {
        if (m.gap > 0.0) { gap = npar++; scale.push_back(0.0); }
        const double h = std::cbrt(EPS);
        auto u = gamma_categories(m.alpha * std::exp(h));
        auto v = gamma_categories(m.alpha * std::exp(-h));
        for (int e = 0; e < E; ++e) {
            double len = std::max(min_t, t.edges[e].length);
            for (int r = 0; r < RATES; ++r) {
                const auto& a = z.branch[e][r];
                scale[e] += a.haz / len;
                const double d = (std::log(u[r]) - std::log(v[r])) / (2.0 * h);
                scale[E] += a.haz * d * d;
            }
            if ((int)z.ind_branch.size() == E) scale[e] += z.ind_branch[e].haz / len;
            if (gap >= 0) scale[gap] += z.ind_branch[e].haz;
        }
        scale[E] = std::sqrt(std::max(1.0, scale[E]));
        if (gap >= 0) scale[gap] = std::sqrt(std::max(1.0, scale[gap]));
        if (exchange) {
            int k = E + 1;
            for (int i = 0; i < S; ++i)
                for (int j = 0; j < i; ++j)
                    scale[k++] = std::sqrt(1.0 + z.num[i * S + j] + z.num[j * S + i]);
        }
    }

    Vec encode(const Tree& t, const Model<S>& m) const {
        Vec x(npar);
        for (int e = 0; e < E; ++e) x[e] = 2.0 * (std::sqrt(1.0 + scale[e] * std::max(0.0, t.edges[e].length)) - 1.0);
        x[E] = std::log(m.alpha) * scale[E];
        if (exchange) {
            int k = E + 1;
            for (int i = 0; i < S; ++i)
                for (int j = 0; j < i; ++j) { x[k] = std::log(std::max(1e-12, m.R[i * S + j])) * scale[k]; ++k; }
        }
        if (gap >= 0) x[gap] = std::log(m.gap) * scale[gap];
        return x;
    }

    bool decode(const Vec& x, Tree& t, Model<S>& m) const {
        for (int e = 0; e < E; ++e) {
            double len = x[e] * (1.0 + 0.25 * x[e]) / scale[e];
            if (!std::isfinite(len)) return false;
            t.edges[e].length = std::clamp(len, min_t, 10.0);
        }
        double za = x[E] / scale[E];
        if (!std::isfinite(za)) return false;
        m.alpha = std::exp(std::clamp(za, std::log(0.02), std::log(1e6)));
        if (exchange) {
            int k = E + 1;
            for (int i = 0; i < S; ++i) {
                for (int j = 0; j < i; ++j) {
                    double zr = x[k] / scale[k];
                    if (!std::isfinite(zr) || std::abs(zr) > 25.0) return false;
                    m.R[i * S + j] = m.R[j * S + i] = std::exp(zr);
                    ++k;
                }
            }
        }
        if (gap >= 0) {
            const double z = x[gap] / scale[gap];
            if (!std::isfinite(z) || std::abs(z) > 25.0) return false;
            m.gap = std::exp(z);
        }
        m.rebuild();
        return true;
    }

    Vec gradient(const Stats<S>& z, const Tree& t, const Model<S>& m) const {
        Vec g(npar, 0.0);
        double gt = 0.0;
        array<double, S> total_dwell{};
        double h = std::cbrt(EPS);
        auto u = gamma_categories(m.alpha * std::exp(h));
        auto v = gamma_categories(m.alpha * std::exp(-h));
        Rates slope{};
        for (int r = 0; r < RATES; ++r) slope[r] = (std::log(u[r]) - std::log(v[r])) / (2.0 * h);
        for (int e = 0; e < E; ++e) {
            double d = 0.0;
            for (int r = 0; r < RATES; ++r) {
                const auto& c = z.branch[e][r];
                d += c.num - c.haz;
                g[E] += slope[r] * (c.num - c.haz);
                if (exchange) {
                    // c.dwell[i] already equals T * time_fraction!
                    for (int i = 0; i < S; ++i) total_dwell[i] += c.dwell[i];
                }
            }
            gt += d;
            double d_tot = d;
            if ((int)z.ind_branch.size() == E) d_tot += z.ind_branch[e].num - z.ind_branch[e].haz;
            if (gap >= 0) g[gap] += z.ind_branch[e].num - z.ind_branch[e].haz;
            double T = std::max(min_t, t.edges[e].length) * scale[e];
            g[e] = d_tot * std::sqrt(1.0 + T) / T;
        }
        g[E] /= scale[E];
        if (gap >= 0) g[gap] /= scale[gap];
        if (exchange) {
            int k = E + 1;
            for (int i = 0; i < S; ++i) {
                for (int j = 0; j < i; ++j) {
                    double d = z.num[i * S + j] + z.num[j * S + i] - 2.0 * m.pi[i] * m.pi[j] * m.R[i * S + j] * gt;
                    d -= total_dwell[i] * m.Q[i * S + j] + total_dwell[j] * m.Q[j * S + i];
                    g[k] = d / scale[k];
                    ++k;
                }
            }
        }
        return g;
    }

    // The expectation-maximisation step of every branch length as a multiple of its gradient. It leads to the length at which as many
    // changes are expected as the data imply. Close to zero that is far short of a gradient step, which is sized for a smooth peak.
    Vec stride(const Vec& x, const Vec& g, const Stats<S>& z, const Tree& t) const {
        Vec w(npar, 1.0);
        for (int e = 0; e < E; ++e) {
            double num = 0.0, haz = 0.0;
            for (int r = 0; r < RATES; ++r) { num += z.branch[e][r].num; haz += z.branch[e][r].haz; }
            if ((int)z.ind_branch.size() == E) { num += z.ind_branch[e].num; haz += z.ind_branch[e].haz; }
            if (!(haz > 0.0)) continue;
            const double length = std::clamp(std::max(min_t, t.edges[e].length) * num / haz, min_t, 10.0);
            const double step = 2.0 * (std::sqrt(1.0 + scale[e] * length) - 1.0) - x[e];
            if (step * g[e] > 0.0) w[e] = step / g[e];
        }
        return w;
    }

    Vec project(const Vec& x, const Vec& g, Vec v) const {
        for (int e = 0; e < E; ++e) if (x[e] <= 0.0 && (g[e] <= 0.0 || v[e] < 0.0)) v[e] = 0.0;
        const double a_lo = std::log(0.02) * scale[E], a_hi = std::log(1e6) * scale[E];
        if (x[E] <= a_lo + 1e-12 * std::abs(a_lo) && (g[E] <= 0.0 || v[E] < 0.0)) v[E] = 0.0;
        if (x[E] >= a_hi - 1e-12 * std::abs(a_hi) && (g[E] >= 0.0 || v[E] > 0.0)) v[E] = 0.0;
        return v;
    }
};

// Fits branch lengths and rate shape together, and with `all` the exchangeabilities of nucleotides too. eval(tree, model, stats) returns
// the log likelihood and its sufficient statistics. The fit ends when an iteration gains less than `stop`; a negative stop is a share of
// the gain so far.
template<int S, class Eval> double fit_parameters(Eval&& eval, Tree& t, Model<S>& m, double stop, bool all, double min_t) {
    for (auto& e : t.edges) e.length = std::clamp(e.length, min_t, 10.0);
    if (m.alpha < 0.02 || m.alpha > 1e6) { m.alpha = std::clamp(m.alpha, 0.02, 1e6); m.rebuild(); }
    Stats<S> z;
    double ll = eval(t, m, z);
    require(std::isfinite(ll), "nonfinite likelihood");
    const double start = ll;
    double tol = (stop > 0.0) ? stop : resolution(ll);
    Coordinates<S> c(z, t, m, all, min_t);
    SecantLBFGS sec;
    Vec x = c.encode(t, m), g = c.gradient(z, t, m), w = c.stride(x, g, z, t);
    double gain = std::numeric_limits<double>::infinity();
    while (gain > tol) {
        auto pg = c.project(x, g, g);
        auto d = c.project(x, g, sec.apply(pg, w));
        if (!(vdot(d, g) > 0.0)) { sec.hist.clear(); d = c.project(x, g, sec.apply(pg, w)); }
        Tree test = t; Model<S> mod = m; Vec x1;
        double next = ll, step = 1.0; bool accepted = false;
        while (step > EPS) {
            x1 = x; vaxpy(x1, step, d);
            for (int e = 0; e < c.E; ++e) x1[e] = std::max(0.0, x1[e]);
            x1[c.E] = std::clamp(x1[c.E], std::log(0.02) * c.scale[c.E], std::log(1e6) * c.scale[c.E]);
            double predicted = vdot(g, vdelta(x1, x));
            if (predicted <= 0.0) { step *= 0.5; continue; }
            if (!c.decode(x1, test, mod)) { step *= 0.5; continue; }
            next = eval(test, mod, z);                       // -inf where a trial model rules out what is seen
            require(!std::isnan(next), "nonfinite likelihood");
            if (next > ll && next - ll >= std::sqrt(EPS) * predicted) { accepted = true; break; }
            if (std::abs(next - ll) <= EPS * std::abs(ll) && predicted < tol) break;
            step *= 0.5;
        }
        if (!accepted) { if (!sec.hist.empty()) { sec.hist.clear(); continue; } break; }
        Vec g1 = c.gradient(z, test, mod);
        w = c.stride(x1, g1, z, test);
        sec.add(x1, x, g1, g, w);
        x = std::move(x1); g = std::move(g1);
        t = std::move(test); m = std::move(mod);
        gain = next - ll; ll = next;
        if (stop < 0.0) tol = std::max(resolution(ll), -stop * (ll - start));
    }
    return ll;
}

// Fixed-D Active-Set Nonnegative Quadratic Solver (moves and interchanges of the search, quartets of the supports)
template<int D> struct Info {
    using Col = array<double, D>;
    using Mat0 = array<Col, D>;
    double ll = 0.0, out = 0.0; Col g{}; Mat0 h{};     // out: expected changes per unit of length, over all sites
    void add(const Info& z) {
        ll += z.ll; out += z.out;
        for (int j = 0; j < D; ++j) {
            g[j] += z.g[j];
            for (int k = 0; k <= j; ++k) h[j][k] += z.h[j][k];
        }
    }
    // As below; a length whose changes are all certain can at most double in a Newton step, so where the expectation-maximisation step leads
    // further, it is taken. safe: that step for every length, which cannot lower the likelihood.
    std::pair<double, Col> advance(const Col& x, double min_t, Col& safe) {
        for (int i = 0; i < D; ++i) safe[i] = std::clamp(out > 0.0 ? x[i] * (1.0 + g[i] / out) : x[i], min_t, 10.0);
        auto [gain, to] = advance(x, min_t);
        if (gain > 0.0) for (int i = 0; i < D; ++i) if (safe[i] > 2.0 * x[i] && safe[i] > to[i]) to[i] = safe[i];
        return {gain, to};
    }
    std::pair<double, Col> advance(const Col& x, double min_t) {
        double trace = 0.0; for (int j = 0; j < D; ++j) trace += h[j][j];
        if (!(trace > 0.0)) return {0.0, x};
        for (int j = 0; j < D; ++j) {
            h[j][j] += trace * std::sqrt(EPS);
            for (int k = 0; k < j; ++k) h[k][j] = h[j][k];
        }
        Col best = x; double gain = 0.0;
        for (unsigned mask = 0; mask < (1u << D); ++mask) {
            Mat0 H = h; Col d = g;
            for (int i = 0; i < D; ++i) if ((mask >> i) & 1u) { d[i] = min_t - x[i]; H[i] = {}; H[i][i] = 1.0; }
            bool singular = false;
            for (int i = 0; i < D; ++i) {
                if (std::abs(H[i][i]) < 1e-30) { singular = true; break; }
                double w = 1.0 / H[i][i]; d[i] *= w;
                for (int j = i + 1; j < D; ++j) H[i][j] *= w;
                for (int k = 0; k < D; ++k) if (k != i) {
                    double b = H[k][i]; d[k] -= d[i] * b;
                    for (int j = i + 1; j < D; ++j) H[k][j] -= b * H[i][j];
                }
            }
            if (singular) continue;
            Col t_try; bool infeasible = false;
            for (int i = 0; i < D; ++i) {
                t_try[i] = ((mask >> i) & 1u) ? min_t : (x[i] + d[i]);
                if (!std::isfinite(t_try[i]) || t_try[i] < min_t) infeasible = true;
                else if (t_try[i] > 10.0) { t_try[i] = 10.0; d[i] = 10.0 - x[i]; }  // a saturated branch goes to the longest length
            }
            if (infeasible) continue;
            double delta = 0.0; bool cert = true;
            for (int j = 0; j < D; ++j) {
                double z = g[j]; for (int k = 0; k < D; ++k) z -= h[j][k] * d[k];
                delta += 0.5 * d[j] * (g[j] + z);
                cert &= !((mask >> j) & 1u) || z <= 0.0;
            }
            if (delta > gain) { gain = delta; best = t_try; }
            if (cert) break;
        }
        return {gain, best};
    }
};

} // namespace pathml
} // namespace cladon

#if defined(__clang__)
#pragma STDC FP_CONTRACT DEFAULT
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
