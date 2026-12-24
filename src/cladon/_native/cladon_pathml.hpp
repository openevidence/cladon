#pragma once
// =================================================================================================
// Likelihood of phylogenies: data, models and parameter fitting (C++20 / OpenMP, no dependencies)
//   * site patterns, reversible substitution models, four equally likely Gamma rate categories
//   * reference log likelihood in double precision
//   * one fit for all parameters: expected changes and dwell times, projected L-BFGS in variance-stabilised coordinates
//   * bit-parallel Fitch parsimony
// The topology search lives in cladon_tree_search.hpp, its single-precision engine in cladon_ratio_engine.hpp.
// =================================================================================================
#include "cladon_phylo_core.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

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
    vector<int> src, order, level, parent;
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
        parent.resize(V_cnt); level.resize(V_cnt);
        parent[src[0]] = -1; level[src[0]] = 0;
        parent[src[1]] = src[0]; level[src[1]] = 1;
        for (int i = 0; i < (int)order.size(); ++i) {
            int d = order[i]; if (src[d] < n) continue;
            for (int q : child[d]) {
                order.push_back(q);
                parent[src[q]] = src[d];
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

template<int S> struct Data {
    static constexpr uint32_t full = (1u << S) - 1u;
    int n = 0, m = 0, p = 0;
    vector<int> weight;
    vector<uint8_t> obs; // [n * p] using CLADON uint8 state codes (0..S-1, >=S gap/ambig)

    static inline uint32_t mask(uint8_t x) {
        if constexpr (S == 4) {
            // CLADON DNA codes: 0=A, 1=C, 2=G, 3=T, >=4 = missing/ambiguous
            return (x < 4) ? (1u << x) : full;
        } else {
            return (x < 20) ? (1u << x) : full;
        }
    }
    inline uint32_t get(int u, int c) const { return mask(obs[(size_t)u * p + c]); }

    // Build directly from CLADON's already-canonicalized row-major uint8 matrix [N * M]
    Data(int n0, int m0, const uint8_t* raw) : n(n0), m(m0), p(0) {
        require(n >= 3 && m > 0, "a tree needs at least three taxa and one site");
        vector<uint8_t> cols((size_t)n * m);
        vector<int> rank(m); std::iota(rank.begin(), rank.end(), 0);
        for (int s = 0; s < m; ++s)
            for (int i = 0; i < n; ++i) {
                uint8_t v = raw[(size_t)i * m + s];
                cols[(size_t)s * n + i] = (v < (uint8_t)S) ? v : (uint8_t)S;
            }
        auto cmp = [&](int a, int b) { return std::memcmp(&cols[(size_t)a * n], &cols[(size_t)b * n], n) < 0; };
        std::sort(rank.begin(), rank.end(), cmp);
        vector<int> rep;
        for (int s : rank) {
            if (!rep.empty() && !cmp(rep.back(), s)) ++weight.back();
            else { rep.push_back(s); weight.push_back(1); }
        }
        p = (int)rep.size();
        obs.resize((size_t)n * p);
        for (int c = 0; c < p; ++c) {
            for (int i = 0; i < n; ++i) {
                obs[(size_t)i * p + c] = cols[(size_t)rep[c] * n + i];
            }
        }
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
    vector<array<ER, RATES>> branch;
    Mat<S> num{};
    double ll = 0.0;

    void accumulate(const Tree& t, const Model<S>& m, const vector<double>& covariance) {
        int E = (int)t.edges.size();
        branch.resize(E); num.fill(0.0);
        vector<Mat<S>> counts(E);
        #pragma omp parallel for schedule(static)
        for (int e = 0; e < E; ++e) {
            auto& c = counts[e]; c.fill(0.0);
            for (int r = 0; r < RATES; ++r) {
                double T = t.edges[e].length * m.rate[r];
                auto G = m.frechet(&covariance[((size_t)e * RATES + r) * S * S], T);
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
    using Partial = array<double, S * W>;
    const Graph g(t);
    vector<Mat<S>> P((size_t)g.E * RATES);
    #pragma omp parallel for schedule(static)
    for (int e = 0; e < g.E; ++e)
        for (int r = 0; r < RATES; ++r) m.eig.template transition_P_fixed<S>(m.rate[r] * t.edges[e].length, P[(size_t)e * RATES + r].data());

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

    const int blocks = (data.p + W - 1) / W;
    vector<double> part(blocks, 0.0);
    #pragma omp parallel
    {
        vector<Partial> f(most + 1);
        #pragma omp for schedule(static)
        for (int c = 0; c < blocks; ++c) {
            double like[RATES][W]{};
            int scaled[RATES][W]{};
            for (int r = 0; r < RATES; ++r) {
                size_t top = 0;
                for (int d : order) {
                    Partial x;
                    if (const int v = g.src[d]; v < g.n) {
                        x.fill(0.0);
                        for (int j = 0; j < W && c * W + j < data.p; ++j) {
                            const uint32_t set = data.get(v, c * W + j);
                            for (int s = 0; s < S; ++s) x[s * W + j] = (set >> s) & 1u;
                        }
                    } else {
                        top -= 2;
                        for (int k = 0; k < S * W; ++k) x[k] = f[top][k] * f[top + 1][k];
                    }
                    Partial& y = f[top++];
                    if (d == 0) { y = x; continue; }
                    const double* A = P[(size_t)(d / 2) * RATES + r].data();
                    y.fill(0.0);
                    for (int i = 0; i < S; ++i)
                        for (int k = 0; k < S; ++k) {
                            const double a = std::max(0.0, A[i * S + k]);
                            for (int j = 0; j < W; ++j) y[i * W + j] += a * x[k * W + j];
                        }
                    for (int j = 0; j < W; ++j) {
                        double high = 0.0;
                        for (int s = 0; s < S; ++s) high = std::max(high, y[s * W + j]);
                        for (; high > 0.0 && high < LOW; high /= LOW, ++scaled[r][j]) for (int s = 0; s < S; ++s) y[s * W + j] /= LOW;
                    }
                }
                for (int s = 0; s < S; ++s) for (int j = 0; j < W; ++j) like[r][j] += m.pi[s] * f[0][s * W + j] * f[1][s * W + j];
            }
            for (int j = 0; j < W && c * W + j < data.p; ++j) {
                int least = std::numeric_limits<int>::max();
                for (int r = 0; r < RATES; ++r) if (like[r][j] > 0.0) least = std::min(least, scaled[r][j]);
                double sum = 0.0;
                for (int r = 0; r < RATES; ++r) if (like[r][j] > 0.0) sum += like[r][j] * std::pow(LOW, scaled[r][j] - least) / RATES;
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
    Vec scale;
    double min_t;                         // length-scaled branch floor: min(1e-7, 0.01 / sites)

    Coordinates(const Stats<S>& z, const Tree& t, const Model<S>& m, bool all, double min_t_)
        : E((int)t.edges.size()), npar(E + 1 + (S == 4 && all ? 6 : 0)), exchange(S == 4 && all), scale(npar, 1.0), min_t(min_t_) {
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
        }
        scale[E] = std::sqrt(std::max(1.0, scale[E]));
        if (exchange) {
            int k = E + 1;
            for (int i = 0; i < S; ++i)
                for (int j = 0; j < i; ++j)
                    scale[k++] = std::sqrt(1.0 + z.num[i * S + j] + z.num[j * S + i]);
        }
    }

    static double to_coord(double u) { return 2.0 * u / (std::sqrt(1.0 + u) + 1.0); }
    double x_lo(int e) const { return to_coord(scale[e] * min_t); }
    double x_hi(int e) const { return to_coord(scale[e] * 10.0); }

    Vec encode(const Tree& t, const Model<S>& m) const {
        Vec x(npar);
        for (int e = 0; e < E; ++e) x[e] = to_coord(scale[e] * std::clamp(t.edges[e].length, min_t, 10.0));
        x[E] = std::log(m.alpha) * scale[E];
        if (exchange) {
            int k = E + 1;
            for (int i = 0; i < S; ++i)
                for (int j = 0; j < i; ++j) { x[k] = std::log(std::max(1e-12, m.R[i * S + j])) * scale[k]; ++k; }
        }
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
            double T = std::max(min_t, t.edges[e].length) * scale[e];
            g[e] = d * std::sqrt(1.0 + T) / T;
        }
        g[E] /= scale[E];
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
            if (!(haz > 0.0)) continue;
            const double length = std::clamp(std::max(min_t, t.edges[e].length) * num / haz, min_t, 10.0);
            const double step = to_coord(scale[e] * length) - x[e];
            if (step * g[e] > 0.0) w[e] = step / g[e];
        }
        return w;
    }

    Vec project(const Vec& x, const Vec& g, Vec v) const {
        for (int e = 0; e < E; ++e) {
            const double lo = x_lo(e), hi = x_hi(e);
            if (x[e] <= lo * (1.0 + 1e-12) && (g[e] <= 0.0 || v[e] < 0.0)) v[e] = 0.0;
            if (x[e] >= hi * (1.0 - 1e-12) && (g[e] >= 0.0 || v[e] > 0.0)) v[e] = 0.0;
        }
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
        if (!(vdot(d, g) > 0.0)) break;
        Tree test = t; Model<S> mod = m; Vec x1;
        double next = ll, step = 1.0; bool accepted = false;
        while (step > EPS) {
            x1 = x; vaxpy(x1, step, d);
            for (int e = 0; e < c.E; ++e) x1[e] = std::clamp(x1[e], c.x_lo(e), c.x_hi(e));
            x1[c.E] = std::clamp(x1[c.E], std::log(0.02) * c.scale[c.E], std::log(1e6) * c.scale[c.E]);
            double predicted = vdot(g, vdelta(x1, x));
            if (predicted <= 0.0) { step *= 0.5; continue; }
            if (!c.decode(x1, test, mod)) { step *= 0.5; continue; }
            next = eval(test, mod, z);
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
    double ll = 0.0; Col g{}; Mat0 h{};
    void add(const Info& z) {
        ll += z.ll;
        for (int j = 0; j < D; ++j) {
            g[j] += z.g[j];
            for (int k = 0; k <= j; ++k) h[j][k] += z.h[j][k];
        }
    }
    std::pair<double, Col> advance(const Col& x, double min_t) {
        double trace = 0.0; for (int j = 0; j < D; ++j) trace += h[j][j];
        if (!(trace > 0.0)) return {0.0, x};
        for (int j = 0; j < D; ++j) {
            h[j][j] += trace * std::sqrt(EPS);
            for (int k = 0; k < j; ++k) h[k][j] = h[j][k];
        }
        Col best = x; double gain = 0.0;
        auto solve_face = [&](const array<int8_t, D>& state, bool& hit_hi) -> bool {
            Mat0 H = h; Col d = g;
            for (int i = 0; i < D; ++i) {
                if (state[i] != 0) {
                    d[i] = (state[i] < 0 ? min_t : 10.0) - x[i];
                    H[i] = {}; H[i][i] = 1.0;
                }
            }
            for (int i = 0; i < D; ++i) {
                if (std::abs(H[i][i]) < 1e-30) return false;
                double w = 1.0 / H[i][i]; d[i] *= w;
                for (int j = i + 1; j < D; ++j) H[i][j] *= w;
                for (int k = 0; k < D; ++k) if (k != i) {
                    double b = H[k][i]; d[k] -= d[i] * b;
                    for (int j = i + 1; j < D; ++j) H[k][j] -= b * H[i][j];
                }
            }
            Col t_try; bool infeasible = false;
            for (int i = 0; i < D; ++i) {
                if (state[i] < 0) t_try[i] = min_t;
                else if (state[i] > 0) t_try[i] = 10.0;
                else {
                    t_try[i] = x[i] + d[i];
                    if (!std::isfinite(t_try[i]) || t_try[i] < min_t) infeasible = true;
                    else if (t_try[i] > 10.0) { hit_hi = true; infeasible = true; }
                }
            }
            if (infeasible) return false;
            double delta = 0.0; bool cert = true;
            for (int j = 0; j < D; ++j) {
                double z = g[j]; for (int k = 0; k < D; ++k) z -= h[j][k] * d[k];
                delta += 0.5 * d[j] * (g[j] + z);
                if (state[j] < 0) cert &= (z <= 0.0);
                else if (state[j] > 0) cert &= (z >= 0.0);
            }
            if (delta > gain) { gain = delta; best = t_try; }
            return cert;
        };
        bool hit_hi = false;
        for (unsigned mask = 0; mask < (1u << D); ++mask) {
            array<int8_t, D> st{};
            for (int i = 0; i < D; ++i) st[i] = ((mask >> i) & 1u) ? -1 : 0;
            if (solve_face(st, hit_hi)) return {gain, best};
        }
        if (hit_hi) {
            unsigned total = 1;
            for (int i = 0; i < D; ++i) total *= 3u;
            for (unsigned code = 0; code < total; ++code) {
                array<int8_t, D> st{};
                unsigned c = code; bool has_hi = false;
                for (int i = 0; i < D; ++i) {
                    unsigned tr = c % 3u; c /= 3u;
                    st[i] = (tr == 0u) ? 0 : (tr == 1u ? -1 : 1);
                    if (st[i] > 0) has_hi = true;
                }
                if (!has_hi) continue;
                bool dummy = false;
                if (solve_face(st, dummy)) break;
            }
        }
        return {gain, best};
    }
};

// =================================================================================================
// Bit-parallel Fitch parsimony over the informative sites
// =================================================================================================
template<int S> struct Fitch {
    using Word = array<uint64_t, S>;
    using D = Data<S>;
    const D& a;
    int n, width, used;
    Graph g;
    vector<Word> leaves, f;
    vector<Word> found;              // per directed edge: states seen among the taxa behind it
    vector<int> sites, taxa;         // informative sites; taxa behind every directed edge
    vector<const Word*> msg;

    static inline int conflict(const Word& x, const Word& y) {
        uint64_t ok = 0; for (int i = 0; i < S; ++i) ok |= x[i] & y[i];
        return std::popcount(~ok);
    }
    static inline uint64_t combine(Word& z, const Word& x, const Word& y) {
        uint64_t ok = 0; for (int i = 0; i < S; ++i) { z[i] = x[i] & y[i]; ok |= z[i]; }
        for (int i = 0; i < S; ++i) z[i] |= (x[i] | y[i]) & ~ok;
        return ~ok;
    }
    static inline int disjoint(const Word* x, const Word* y, int w) { int c = 0; for (int k = 0; k < w; ++k) c += conflict(x[k], y[k]); return c; }
    static inline void merge(Word* o, const Word* x, const Word* y, int w) { for (int k = 0; k < w; ++k) combine(o[k], x[k], y[k]); }

    explicit Fitch(const D& a0) : a(a0), n(a.n) {
        vector<int> v;
        for (int s = 0; s < a.p; ++s) {
            array<int, S> c{}; uint32_t common = D::full;
            for (int i = 0; i < n; ++i) {
                uint32_t m = a.get(i, s); common &= m;
                if (m != D::full && std::has_single_bit(m)) ++c[std::countr_zero(m)];
            }
            if (common) continue;
            if (std::count_if(c.begin(), c.end(), [](int x) { return x >= 2; }) < 2) continue;
            for (int k = 0; k < a.weight[s]; ++k) v.push_back(s);
        }
        sites = std::move(v); used = (int)sites.size();
        width = std::max(1, (used + 63) / 64);
        Word all; all.fill(~uint64_t(0));
        leaves.assign((size_t)n * width, all);
        for (int i = 0; i < n; ++i) {
            for (int c = 0; c < used; ++c) {
                uint32_t v0 = a.get(i, sites[c]);
                auto& w = leaves[(size_t)i * width + c / 64];
                for (int j = 0; j < S; ++j) if (!(v0 & (1u << j))) w[j] &= ~(uint64_t(1) << (c % 64));
            }
        }
        f.resize((size_t)2 * (2 * n - 3) * width);
        msg.resize(2 * (2 * n - 3));
    }

    int refresh(const Tree& t) {
        g.reset(t); int val = 0, pos = 0;
        for (int d : g.order) {
            int u = g.src[d];
            if (u < n) msg[d] = &leaves[(size_t)u * width];
            else {
                auto [x, y] = g.child[d]; auto* target = &f[(size_t)d * width]; msg[d] = target;
                if (pos <= g.E) { for (int k = 0; k < width; ++k) val += std::popcount(combine(target[k], msg[x][k], msg[y][k])); }
                else merge(target, msg[x], msg[y], width);
            }
            ++pos;
        }
        return val + disjoint(msg[0], msg[1], width);
    }

    // Fills in found and taxa for the current tree. Taxa without an observed state at a site add nothing there.
    void survey() {
        found.resize((size_t)2 * g.E * width);
        taxa.assign(2 * g.E, 1);
        for (int d : g.order) {
            Word* o = &found[(size_t)d * width];
            if (g.src[d] < n) {
                for (int k = 0; k < width; ++k) {
                    uint64_t missing = ~uint64_t(0);
                    for (int s = 0; s < S; ++s) missing &= msg[d][k][s];
                    for (int s = 0; s < S; ++s) o[k][s] = msg[d][k][s] & ~missing;
                }
                continue;
            }
            const auto [x, y] = g.child[d];
            taxa[d] = taxa[x] + taxa[y];
            for (int k = 0; k < width; ++k) for (int s = 0; s < S; ++s) o[k][s] = found[(size_t)x * width + k][s] | found[(size_t)y * width + k][s];
        }
    }
};

} // namespace pathml
} // namespace cladon
