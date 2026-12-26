#pragma once
// =================================================================================================
// Single-precision likelihood-ratio engine for the topology search.
//
// Sixteen site patterns form a block, and one rate category is processed at a time, so a thread holds the messages of a single
// rate only. Everything reported is a ratio to the current tree or a posterior mean, for which 24-bit arithmetic is ample;
// the log likelihood that is returned to the user is computed in double precision.
//
// Messages: a[d] is the likelihood of everything behind the directed edge d, seen from its far end, scaled by a power of two.
// Vertices are visited depth first and transition matrices are stored in visiting order, so memory is read in sequence.
// Every row of a stored transition matrix ends with its row sum, 1, which is what an unobserved tip contributes.
// Fixed lane order and no fused operations: results depend neither on the instruction set nor on the number of threads.
// =================================================================================================
#include "cladon_pathml.hpp"
#include "cladon_spectral.hpp"
#ifdef CLADON_CUDA
#include "cladon_cuda.hpp"
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

#define CLADON_INLINE __attribute__((always_inline)) static inline
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#define CLADON_WIDE __attribute__((target("avx2,popcnt"))) static
#else
#define CLADON_WIDE static
#endif

namespace cladon {
namespace pathml {

inline bool wide_cpu() {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    static const bool yes = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("popcnt");
    return yes;
#else
    return false;
#endif
}

// Cache-line aligned, uninitialised storage that only grows.
template<class T> struct AlignedArray {
    T* q = nullptr;
    size_t room = 0;
    AlignedArray() = default;
    explicit AlignedArray(size_t n) { size(n); }
    AlignedArray(const AlignedArray&) = delete;
    AlignedArray& operator=(const AlignedArray&) = delete;
    ~AlignedArray() { std::free(q); }
    void size(size_t n) {
        if (n <= room) return;
        std::free(q);
        q = static_cast<T*>(std::aligned_alloc(64, (n * sizeof(T) + 63) / 64 * 64));
        room = q ? n : 0;
        if (!q) throw std::bad_alloc();
    }
    T* get() const { return q; }
};

inline int worker() {
#ifdef _OPENMP
    return omp_get_thread_num();
#else
    return 0;
#endif
}
inline int workers() {
#ifdef _OPENMP
    return std::max(1, omp_get_max_threads());
#else
    return 1;
#endif
}

// The way from the vacated junction of subtree d to an edge. The edge may be given in either direction; z is the one that points back
// towards the junction. An edge next to the junction or behind d has an empty way.
struct Route {
    int d, z, other = -1;
    vector<int> side, through;     // inputs that join along the way (the first one stays at the junction); edges that are crossed
    Route(const Graph& g, int d0, int z0) : d(d0), z(z0) {
        const auto [a, b] = g.child[d ^ 1];
        auto at = g.path(g.src[d ^ 1], g.src[z ^ 1]);         // vertices
        if (at.size() > 1 && at[at.size() - 2] == g.src[z]) { z ^= 1; at.pop_back(); }
        if (at.size() < 2 || at[1] == g.src[d]) return;
        auto edge = [&](int u, int v) {
            for (int e : g.leaving[u]) if (e >= 0 && g.src[e ^ 1] == v) return e;
            throw std::runtime_error("missing edge on a route");
        };
        for (size_t i = 0; i + 1 < at.size(); ++i) {
            const int e = edge(at[i], at[i + 1]);
            if (i == 0) side.push_back(e == (a ^ 1) ? b : a);
            else { const auto in = g.child[e]; side.push_back(in[0] == through.back() ? in[1] : in[0]); }
            through.push_back(e);
        }
        const auto in = g.child[z ^ 1];
        other = in[0] == through.back() ? in[1] : in[0];
    }
};

// Eight lanes. Declared here because inside a template the compiler forgets their alignment.
typedef float Floats __attribute__((vector_size(32), aligned(32)));
typedef int32_t Ints __attribute__((vector_size(32), aligned(32)));

// Shared by support generation and the matching transfer layout.
inline constexpr int SUPPORT_DRAWS = 1112;

template<int S> struct RatioEngine {
    static constexpr size_t draws = SUPPORT_DRAWS;
    using F = Floats;
    using I = Ints;
    static constexpr int H = 2;               // vectors per block
    static constexpr int W = 8 * H;           // site patterns per block
    static constexpr int L = S + 1;           // stored row length
    static constexpr int MS = S * L;          // stored matrix size
    static constexpr int SV = (S + 7) / 8;    // vectors that hold one value per state

    struct Message { F f[S * H]; F mul[H]; }; // values and the power of two they were multiplied by
    struct Weights {
        F v[RATES * H];        // posterior probability of every rate at every site of a block
        F p_val[RATES * H];    // normalized mantissa of posterior probability (avoids float32 underflow in patch_kernel)
        I p_exp[RATES * H];    // exact base-2 exponent of posterior probability
    };

    // A pruned subtree d placed on edge z: free lengths are the moved branch and the two halves of z. a, b: messages that meet at
    // the vacated junction; the edge that closes this gap has length `gap`. path: offset of the (edge, side input) steps from the
    // junction to z; share: number of leading steps in common with the candidate before it.
    struct Move { int d, z, a, b, path, len, share; float t[3], gap; };
    // The subtrees around internal edge e, a0 a1 | b0 b1, arranged as a0 b0 | a1 b1 (which = 0), a0 b1 | a1 b0 (1) or as they are (2),
    // with all five lengths free: those of a0, a1, b0, b1 and of the inner branch.
    struct Interchange { int e, which; float t[5]; };
    static constexpr int PAIRS[3][4] = {{0, 2, 1, 3}, {0, 3, 1, 2}, {0, 1, 2, 3}};
    // Another version of a part of the tree, valued inside this one. Inputs of a join are directed edges of the tree that lead into the
    // part (>= 0) or earlier joins (~index), each crossed at its own length; the last join closes the part. scale: the messages of the
    // tree's own version, from the border of the part inwards to those that meet at the near end of directed edge `at`.
    struct Patch {
        struct Join { int in[2]; float t[2]; };
        vector<Join> join;
        vector<int> scale;
        int at = -1;
    };
    // What to evaluate and the results; gap lists the moved subtrees whose gap length is evaluated along with their first move.
    struct Pass {
        vector<int> move, swap, gap;
        vector<Info<3>> m;
        vector<Info<5>> s;
        vector<Info<1>> g;
    };
    template<int D> struct Sites { F v[D + 1][H]; };  // likelihood ratio of every site and its derivatives
    struct PatchAcc { F v[RATES][H]; I e[RATES][H]; }; // per-rate mantissa and exact base-2 exponent for patch gains
    struct Slope {                                    // d log L / dT and mean exit rate of one edge and rate, summed over sites
        double d = 0.0, h = 0.0;
        void add(const Slope& o) { d += o.d; h += o.h; }
    };
    // The tree cut into pieces of consecutive edges in visiting order, small enough that the messages of a piece stay in the cache. An edge
    // whose upper end lies in a later piece has a slot, where its messages wait. Numbers are positions in visiting order.
    struct Place {
        int below[2] = {-1, -1};                      // the edges behind this one; -1 at a tip
        int above = -1, beside = -1;                  // the next edge towards edge 0 (E if that is edge 0 seen from its other end) and the third edge there
        int slot = -1;
    };
    static constexpr int PIECE = (1 << 19) / (2 * sizeof(Message));
    struct Arena {                                    // working memory of one thread, kept from call to call
        AlignedArray<Message> msg, ref;
        AlignedArray<Message> in, out, wait;          // of the current piece, both ways; inward messages that wait, by rate
        AlignedArray<Message> over;                   // for every slot, the likelihood of everything beyond the edge at its upper end
        AlignedArray<Sites<3>> moves;
        AlignedArray<Sites<5>> swaps;
        AlignedArray<Sites<1>> gaps;
        AlignedArray<PatchAcc> ratios;
        AlignedArray<Info<3>> m;
        AlignedArray<Info<5>> s;
        AlignedArray<Info<1>> g;
        AlignedArray<Slope> slope;
        AlignedArray<double> joint;
        void pieces(const RatioEngine& q) {
            in.size(PIECE);
            out.size(PIECE);
            wait.size((size_t)RATES * q.slots);
            over.size(q.slots);
        }
        void size(const RatioEngine& q, const Pass& p) {
            msg.size((size_t)2 * q.g.E);
            ref.size((size_t)q.depth);
            moves.size(p.move.size());
            swaps.size(p.swap.size());
            gaps.size(p.gap.size());
            m.size(p.move.size());
            s.size(p.swap.size());
            g.size(p.gap.size());
        }
    };

#ifdef CLADON_CUDA
    device::Backend<S> gpu;
#endif
    const Data<S>& data;
    Graph g;
    vector<int> tu, tv;                       // topology the graph was built for
    vector<int> order, slot;                  // visiting order of the directed edges; position of an edge
    vector<Place> place;                      // of every position
    int slots = 0;
    vector<uint8_t> tips;                     // states by block and taxon
    vector<float> P, U, Ui, Q;                // transition matrices, eigenvectors, their inverse, rate matrix
    vector<Move> move;
    vector<Interchange> swap;
    vector<array<int, 2>> steps;
    int depth = 1;                            // longest path among the candidates
    vector<uint8_t> modal;                    // most probable rate category of every site pattern
    AlignedArray<Weights> weight;             // by block
    vector<Arena> arena;                      // by thread
    float pi[S], exit[S], rate[RATES];        // exit: pi times exit rate
    F lam[SV];                                // eigenvalues
    float min_lam = -1.0f;                    // most negative eigenvalue for small-rt Taylor switch

    explicit RatioEngine(const Data<S>& d) : data(d), tips((size_t)blocks() * d.n * W, S), U(MS), Ui(MS), Q(MS), modal(d.p, 0), weight(blocks()), arena(workers()) {
#ifdef CLADON_CUDA
        gpu.check_extent(*this);
#endif
        for (int v = 0; v < d.n; ++v) for (int c = 0; c < d.p; ++c) tips[((size_t)(c / W) * d.n + v) * W + c % W] = std::min<uint8_t>(d.obs[(size_t)v * d.p + c], S);
    }
    int blocks() const { return (data.p + W - 1) / W; }

    // Children before parents with every subtree contiguous, the larger one first, so that few messages wait at a time; the two directions
    // of edge 0 meet in the middle, then the way back.
    void set_order() {
        const int E = g.E;
        vector<int> size(2 * E, 1);
        for (int d : g.order) if (g.src[d] >= g.n) size[d] += size[g.child[d][0]] + size[g.child[d][1]];
        order.clear();
        slot.assign(E, 0);
        vector<array<int, 2>> stack;
        auto behind = [&](int d) { auto c = g.child[d]; if (size[c[1]] > size[c[0]]) std::swap(c[0], c[1]); return c; };
        auto visit = [&](int root) {
            stack.push_back({root, 0});
            while (!stack.empty()) {
                auto& [d, k] = stack.back();
                if (g.src[d] < g.n || k == 2) { order.push_back(d); stack.pop_back(); }
                else { const int c = behind(d)[k++]; stack.push_back({c, 0}); }
            }
        };
        if (g.src[0] >= g.n) for (int c : behind(0)) visit(c);
        visit(1);
        order.push_back(0);
        for (int i = E - 2; i >= 0; --i) order.push_back(order[i] ^ 1);
        for (int i = 0; i < E; ++i) slot[order[i] / 2] = i;

        place.assign(E + 1, {});                                             // the last one stands for edge 0 seen from its other end
        for (int i = 0; i <= E; ++i) {
            const int d = order[i];
            if (g.src[d] < g.n) continue;
            const int a = slot[g.child[d][0] / 2], b = slot[g.child[d][1] / 2];
            place[i].below[0] = a; place[i].below[1] = b;
            place[a].above = place[b].above = i;
            place[a].beside = b; place[b].beside = a;
        }
        slots = 0;
        for (int i = 0; i + 1 < E; ++i) if (std::min(place[i].above, E - 1) / PIECE != i / PIECE) place[i].slot = slots++;
    }

    const float* matrix(int d, int r) const { return P.data() + ((size_t)r * g.E + slot[d / 2]) * MS; }

    void set(const Tree& t, const Model<S>& m) {
        const int E = (int)t.edges.size();
        bool same = (int)tu.size() == E;
        for (int e = 0; same && e < E; ++e) same = t.edges[e].u == tu[e] && t.edges[e].v == tv[e];
#ifdef CLADON_CUDA
        gpu.ready = false;
        if (!same) gpu.structure = false;
#endif
        if (!same) {
            g.reset(t);
            set_order();
            tu.resize(E); tv.resize(E);
            for (int e = 0; e < E; ++e) { tu[e] = t.edges[e].u; tv[e] = t.edges[e].v; }
        }
        for (int i = 0; i < S; ++i) {
            for (int j = 0; j < S; ++j) {
                U[i * L + j] = (float)m.eig.U[i * S + j];
                Ui[i * L + j] = (float)m.eig.Uinv[i * S + j];
                Q[i * L + j] = (float)m.Q[i * S + j];
            }
            // Sequential binary32 row sums matching multiply(Ui/Q, [1..1]) bit-for-bit on masked/gap tips (CPU == CUDA)!
            float ui_sum = Ui[i * L], q_sum = Q[i * L];
            for (int j = 1; j < S; ++j) {
                ui_sum += Ui[i * L + j];
                q_sum  += Q[i * L + j];
            }
            U[i * L + S] = 0.0f;
            Q[i * L + S] = q_sum;
            Ui[i * L + S] = ui_sum;
        }
        for (int s = 0; s < S; ++s) { pi[s] = (float)m.pi[s]; exit[s] = (float)(-m.pi[s] * m.Q[s * S + s]); }
        min_lam = 0.0f;
        for (int s = 0; s < 8 * SV; ++s) {
            const float lv = s < S ? (float)m.eig.evals[s] : 0.0f;
            lam[s / 8][s % 8] = lv;
            if (lv < min_lam) min_lam = lv;
        }
        for (int r = 0; r < RATES; ++r) rate[r] = (float)m.rate[r];
        P.resize((size_t)E * RATES * MS);
        #pragma omp parallel for schedule(static)
        for (int k = 0; k < E; ++k)
            for (int r = 0; r < RATES; ++r) {
                double x[S * S];
                m.eig.template transition_P_fixed<S>(m.rate[r] * t.edges[order[k] / 2].length, x);
                float* y = P.data() + ((size_t)r * E + k) * MS;
                for (int i = 0; i < S; ++i) {
                    double sum = 0.0;
                    for (int j = 0; j < S; ++j) sum += (x[i * S + j] = std::max(0.0, x[i * S + j]));
                    for (int j = 0; j < S; ++j) y[i * L + j] = (float)(x[i * S + j] / sum);
                    y[i * L + S] = 1.0f;
                }
            }
    }

    void clear() { move.clear(); swap.clear(); steps.clear(); depth = 1; }

    void add_move(const Route& q, const array<double, 3>& t, double gap) {
        const auto [a, b] = g.child[q.d ^ 1];
        const int len = (int)q.through.size();
        move.push_back({q.d, q.z, a, b, (int)steps.size(), len, 0, {(float)t[0], (float)t[1], (float)t[2]}, (float)gap});
        steps.push_back({q.side[0], -1});
        for (int i = 0; i < len; ++i) steps.push_back({q.through[i], i + 1 < len ? q.side[i + 1] : q.other});
        depth = std::max(depth, len);
    }

    // Neighbours in the list share the common part of their path.
    void link(const vector<int>& ids) {
        int before = -1;
        for (int j : ids) {
            Move& c = move[j];
            c.share = 0;
            if (before >= 0 && move[before].d == c.d && steps[move[before].path][0] == steps[c.path][0]) {
                const Move& q = move[before];
                while (c.share < std::min(c.len, q.len) && steps[c.path + 1 + c.share] == steps[q.path + 1 + c.share]) ++c.share;
            }
            before = j;
        }
    }

    // ---------------------------------------------------------------------------------------------
    // Vector primitives
    // ---------------------------------------------------------------------------------------------
    CLADON_INLINE void multiply(F* __restrict y, const float* __restrict A, const F* __restrict x) {
        constexpr int B = (S == 20) ? 5 : 4;  // rows held in registers together
        for (int i = 0; i < S; i += B) {
            F s[B][H];
            for (int b = 0; b < B; ++b) for (int h = 0; h < H; ++h) s[b][h] = A[(i + b) * L] * x[h];
            for (int j = 1; j < S; ++j) {
                const F x0 = x[j * H], x1 = x[j * H + 1];
                for (int b = 0; b < B; ++b) { const float c = A[(i + b) * L + j]; s[b][0] += c * x0; s[b][1] += c * x1; }
            }
            for (int b = 0; b < B; ++b) for (int h = 0; h < H; ++h) y[(i + b) * H + h] = s[b][h];
        }
    }
    CLADON_INLINE void multiply2(
        F* __restrict y1, F* __restrict y2,
        const float* __restrict A,
        const F* __restrict x1, const F* __restrict x2
    ) {
        constexpr int B = (S == 20) ? 5 : 4;
        for (int i = 0; i < S; i += B) {
            F s1[B][H], s2[B][H];
            for (int b = 0; b < B; ++b) {
                const float c0 = A[(i + b) * L];
                for (int h = 0; h < H; ++h) {
                    s1[b][h] = c0 * x1[h];
                    s2[b][h] = c0 * x2[h];
                }
            }
            for (int j = 1; j < S; ++j) {
                const F a0 = x1[j * H], a1 = x1[j * H + 1];
                const F b0 = x2[j * H], b1 = x2[j * H + 1];
                for (int b = 0; b < B; ++b) {
                    const float c = A[(i + b) * L + j];
                    s1[b][0] += c * a0; s1[b][1] += c * a1;
                    s2[b][0] += c * b0; s2[b][1] += c * b1;
                }
            }
            for (int b = 0; b < B; ++b) {
                for (int h = 0; h < H; ++h) {
                    y1[(i + b) * H + h] = s1[b][h];
                    y2[(i + b) * H + h] = s2[b][h];
                }
            }
        }
    }
    CLADON_INLINE void times(F* y, const F* a, const F* b) { for (int s = 0; s < S * H; ++s) y[s] = a[s] * b[s]; }
    CLADON_INLINE void dot(F* s, const F* a, const F* b, const float* w) {
        for (int h = 0; h < H; ++h) s[h] = w[0] * a[h] * b[h];
        for (int i = 1; i < S; ++i) for (int h = 0; h < H; ++h) s[h] += w[i] * a[i * H + h] * b[i * H + h];
    }
    // Multiplies by the power of two that brings the largest entry into [1, 2).
    CLADON_INLINE void normalize(F* f, F* k) {
        for (int h = 0; h < H; ++h) {
            F top = f[h];
            for (int s = 1; s < S; ++s) top = top > f[s * H + h] ? top : f[s * H + h];
            const I e = (I)top & (I{} + 0x7f800000);
            k[h] = (F)((I{} + 0x7f000000) - e);
            for (int s = 0; s < S; ++s) f[s * H + h] *= k[h];
        }
    }
    CLADON_INLINE void add_power(I& e, const F& k, const I& mask) { e += (((I)k >> 23) - 127) & mask; }
    // Splits finite x >= 0 into mantissa in [1, 2) (0 if x <= 0) and base-2 exponent accumulated in e.
    // Pre-scales positive subnormals by 2^24 so bit extraction never inflates subnormals, and leaves non-finite lanes intact.
    CLADON_INLINE void split(F& x, I& e) {
        const I fin = (((I)x & (I{} + 0x7f800000)) != (I{} + 0x7f800000));
        const I keep = (x > F{}) & fin;
        const I sub = keep & (x < (F{} + std::numeric_limits<float>::min()));
        F xn = sub ? x * 16777216.0f : x;
        e -= (I{} + 24) & sub;
        e += (((I)xn >> 23) - 127) & keep;
        const F norm = (F)((((I)xn & (I{} + 0x007fffff)) | (I{} + 0x3f800000)) & keep);
        x = fin ? norm : x;
    }
    CLADON_INLINE void two_pow(const I& e0, F& out) {
        const I low = I{} - 126, high = I{} + 120;
        const I e = e0 > low ? (e0 < high ? e0 : high) : low;
        out = (F)((e + 127) << 23);
    }
    CLADON_INLINE void dot_pi(F* s, const F* a, const float* w) {
        for (int h = 0; h < H; ++h) s[h] = w[0] * a[h];
        for (int i = 1; i < S; ++i) for (int h = 0; h < H; ++h) s[h] += w[i] * a[i * H + h];
    }
    CLADON_INLINE void states(const RatioEngine& q, int v, int start, int32_t* st) {
        const uint8_t* o = q.tips.data() + (size_t)start * q.data.n + (size_t)v * W;
        for (int j = 0; j < W; ++j) st[j] = o[j];
    }
    CLADON_INLINE void certain(const RatioEngine& q, int v, int start, F* y) {
        int32_t st[W];
        states(q, v, start, st);
        float* o = reinterpret_cast<float*>(y);
        for (int s = 0; s < S; ++s) for (int j = 0; j < W; ++j) o[s * W + j] = (st[j] == s || st[j] == S) ? 1.0f : 0.0f;
    }
    // Columns of A chosen by the observed state of each site.
    CLADON_INLINE void pick(F* __restrict y, const float* __restrict A, const int32_t* st) {
        float* o = reinterpret_cast<float*>(y);
        for (int i = 0; i < S; ++i) for (int j = 0; j < W; ++j) o[i * W + j] = A[i * L + st[j]];
    }
    // Likelihood of what lies behind d at its near end, before it crosses the edge.
    CLADON_INLINE const F* near_end(const RatioEngine& q, const Message* a, int d, F* tmp, int start) {
        const int v = q.g.src[d];
        if (v < q.g.n) certain(q, v, start, tmp);
        else times(tmp, a[q.g.child[d][0]].f, a[q.g.child[d][1]].f);
        return tmp;
    }
    CLADON_INLINE void near_end_hat(const RatioEngine& q, const Message* a, int d, F* raw, F* hat, int start) {
        const int v = q.g.src[d];
        if (v < q.g.n) {
            int32_t st[W];
            states(q, v, start, st);
            float* o = reinterpret_cast<float*>(raw);
            for (int s = 0; s < S; ++s) for (int j = 0; j < W; ++j) o[s * W + j] = (st[j] == s || st[j] == S) ? 1.0f : 0.0f;
            pick(hat, q.Ui.data(), st);
        } else {
            times(raw, a[q.g.child[d][0]].f, a[q.g.child[d][1]].f);
            multiply(hat, q.Ui.data(), raw);
        }
    }
    CLADON_INLINE void near_end_norm_hat(const RatioEngine& q, const Message* a, int d, F* raw, F* rk, F* hat, int start) {
        const int v = q.g.src[d];
        if (v < q.g.n) {
            int32_t st[W];
            states(q, v, start, st);
            float* o = reinterpret_cast<float*>(raw);
            for (int s = 0; s < S; ++s) for (int j = 0; j < W; ++j) o[s * W + j] = (st[j] == s || st[j] == S) ? 1.0f : 0.0f;
            for (int h = 0; h < H; ++h) rk[h] = F{} + 1.0f;
            pick(hat, q.Ui.data(), st);
        } else {
            times(raw, a[q.g.child[d][0]].f, a[q.g.child[d][1]].f);
            normalize(raw, rk);
            multiply(hat, q.Ui.data(), raw);
        }
    }
    // exp(lambda_k t) and expm1(lambda_k t) for all eigenvalues: 2^n times a degree-six polynomial on [-ln 2 / 2, ln 2 / 2].
    CLADON_INLINE void decay(const RatioEngine& q, float t, F* e, F* less) {
        for (int k = 0; k < SV; ++k) {
            F n, q0;
            spectral::reduce(q.lam[k] * t, n, q0);
            const F big = F{} + spectral::rounding_bias;
            const I m = (I)(n + big) - (I)big;
            const F w2 = (F)((m + 127) << 23);
            e[k] = (1.0f + q0) * w2;
            less[k] = q0 * w2 + (w2 - 1.0f);                // exp(x) - 1 without cancellation
        }
    }
    // Out-of-line small-rt Taylor-2 flow directly from q.Q (keeps hot kernels small & fast to compile while
    // eliminating small-rt float32 cancellation completely down to rt = 1e-30).
    __attribute__((noinline)) static void flow_taylor(const float* __restrict Q, float r, float t, const float* __restrict raw, float* __restrict y, float* __restrict dy) {
        const float rt = r * t, c2 = 0.5f * rt * rt;
        alignas(32) float q1[S * W]{}, q2[S * W]{};
        for (int i = 0; i < S; ++i) {
            const float* Qi = Q + i * L;
            float* o1 = q1 + i * W;
            for (int k = 0; k < S; ++k) {
                const float qik = Qi[k];
                const float* rk = raw + k * W;
                for (int j = 0; j < W; ++j) o1[j] += qik * rk[j];
            }
        }
        for (int i = 0; i < S; ++i) {
            const float* Qi = Q + i * L;
            float* o2 = q2 + i * W;
            for (int k = 0; k < S; ++k) {
                const float qik = Qi[k];
                const float* rk = q1 + k * W;
                for (int j = 0; j < W; ++j) o2[j] += qik * rk[j];
            }
        }
        for (int i = 0; i < S * W; ++i) {
            const float w = raw[i] + rt * q1[i] + c2 * q2[i];
            y[i] = w > 0.0f ? w : 0.0f;
        }
        if (dy) for (int i = 0; i < S * W; ++i) dy[i] = r * (q1[i] + rt * q2[i]);
    }
    // y = exp(Q r t) raw, and its derivative in t: Taylor-2 directly from q.Q within the derived binary32
    // 3rd-order Lagrange remainder bound cbrt(6 * eps_f32), and expm1 spectral evaluation otherwise.
    CLADON_INLINE void flow(const RatioEngine& q, float r, float t, const F* raw, const F* hat, F* y, F* dy) {
        const float rt = r * t;
        if (std::fabs(rt * q.min_lam) <= spectral::short_radius) {
            flow_taylor(q.Q.data(), r, t, reinterpret_cast<const float*>(raw), reinterpret_cast<float*>(y), dy ? reinterpret_cast<float*>(dy) : nullptr);
            return;
        }
        F e[SV], less[SV], u[S * H], du[S * H], v[S * H];
        decay(q, rt, e, less);
        const float *p = reinterpret_cast<const float*>(e), *l = reinterpret_cast<const float*>(q.lam), *m = reinterpret_cast<const float*>(less);
        for (int s = 0; s < S; ++s) for (int h = 0; h < H; ++h) u[s * H + h] = m[s] * hat[s * H + h];
        if (!dy) {
            multiply(v, q.U.data(), u);
            for (int i = 0; i < S * H; ++i) { const F w = raw[i] + v[i]; y[i] = w > F{} ? w : F{}; }
            return;
        }
        for (int s = 0; s < S; ++s) for (int h = 0; h < H; ++h) du[s * H + h] = (r * l[s] * p[s]) * hat[s * H + h];
        multiply2(v, dy, q.U.data(), u, du);
        for (int i = 0; i < S * H; ++i) { const F w = raw[i] + v[i]; y[i] = w > F{} ? w : F{}; }
    }

    // ---------------------------------------------------------------------------------------------
    // Kernels: one block of sites
    // ---------------------------------------------------------------------------------------------
    // All messages of rate r, both ways.
    CLADON_INLINE void sweep(const RatioEngine& q, Message* a, int r, int start) {
        F tmp[S * H];
        int32_t st[W];
        for (int k = 0; k < 2 * q.g.E; ++k) {
            const int d = q.order[k], v = q.g.src[d];
            const float* A = q.matrix(d, r);
            Message& o = a[d];
            if (v < q.g.n) { states(q, v, start, st); pick(o.f, A, st); }
            else { const auto in = q.g.child[d]; times(tmp, a[in[0]].f, a[in[1]].f); multiply(o.f, A, tmp); }
            normalize(o.f, o.mul);
        }
    }

    // Where the inward message at position i is while its piece, or the piece of the edge above it, is being worked on.
    CLADON_INLINE Message& inward(const RatioEngine& q, Arena& w, int r, int i) {
        const int slot = q.place[i].slot;
        return slot < 0 ? w.in.get()[i % PIECE] : w.wait.get()[(size_t)r * q.slots + slot];
    }
    // The inward messages of the piece that starts at position `from`, at rate r; shift collects the exponents of the scale factors.
    CLADON_INLINE void gather(const RatioEngine& q, Arena& w, int r, int from, int start, I* shift) {
        F tmp[S * H];
        int32_t st[W];
        for (int i = from; i < std::min(from + PIECE, q.g.E); ++i) {
            const auto& below = q.place[i].below;
            const float* A = q.P.data() + ((size_t)r * q.g.E + i) * MS;
            Message& o = inward(q, w, r, i);
            if (below[0] < 0) { states(q, q.g.src[q.order[i]], start, st); pick(o.f, A, st); }
            else { times(tmp, inward(q, w, r, below[0]).f, inward(q, w, r, below[1]).f); multiply(o.f, A, tmp); }
            normalize(o.f, o.mul);
            if (shift) for (int h = 0; h < H; ++h) shift[h] += ((I)o.mul[h] >> 23) - 127;
        }
    }
    // Likelihood of what lies behind the edge at position i (E: edge 0 seen from its other end), before it crosses the edge.
    CLADON_INLINE void behind(const RatioEngine& q, Arena& w, int r, int i, int start, F* y) {
        const auto& below = q.place[i].below;
        if (below[0] < 0) certain(q, q.g.src[q.order[i]], start, y);
        else times(y, inward(q, w, r, below[0]).f, inward(q, w, r, below[1]).f);
    }

    // Posterior weight of every rate at every site; returns the block's log likelihood. The last piece of the first rate stays in the arena.
    CLADON_INLINE double rate_kernel(const RatioEngine& q, Arena& w, int start, Weights& wt, uint8_t* modal) {
        const int E = q.g.E;
        F* post = wt.v;
        F tmp[S * H];
        I shift[RATES][H];
        for (int r = RATES - 1; r >= 0; --r) {
            for (int h = 0; h < H; ++h) shift[r][h] = I{};
            for (int from = 0; from < E; from += PIECE) gather(q, w, r, from, start, shift[r]);
            behind(q, w, r, E, start, tmp);
            dot(post + r * H, inward(q, w, r, E - 1).f, tmp, q.pi);
        }
        return finish_rates(q, start, post, modal, shift);
    }
    static double finish_rates(const RatioEngine& q, int start, F* post, uint8_t* modal, const I (&shift)[RATES][H]) {
        double ll = 0.0;
        for (int j = 0; j < W; ++j) {
            const int h = j / 8, l = j % 8;
            int low = std::numeric_limits<int>::max();
            for (int r = 0; r < RATES; ++r) if (post[r * H + h][l] > 0.0f) low = std::min(low, (int)shift[r][h][l]);
            double sum = 0.0, v[RATES], raw[RATES];
            for (int r = 0; r < RATES; ++r) {
                const double x = post[r * H + h][l];
                raw[r] = x;
                v[r] = x > 0.0 ? std::ldexp(x, low - (int)shift[r][h][l]) : 0.0;
                sum += v[r];
            }
            int top = 0;
            for (int r = 0; r < RATES; ++r) {
                if (std::isnan(raw[r])) {
                    post[r * H + h][l] = (float)raw[r];
                    wt.p_val[r * H + h][l] = (float)raw[r];
                    wt.p_exp[r * H + h][l] = 0;
                } else if (raw[r] > 0.0 && sum > 0.0) {
                    post[r * H + h][l] = (float)(v[r] / sum);
                    int ef = 0;
                    const double fm = std::frexp(raw[r] / sum, &ef);
                    wt.p_val[r * H + h][l] = (float)fm;
                    wt.p_exp[r * H + h][l] = (low - (int)shift[r][h][l]) + ef;
                } else {
                    post[r * H + h][l] = 0.0f;
                    wt.p_val[r * H + h][l] = 0.0f;
                    wt.p_exp[r * H + h][l] = 0;
                }
                if (v[r] > v[top]) top = r;
            }
            const int c = start + j;
            if (c >= q.data.p) continue;
            modal[c] = (uint8_t)top;
            ll += q.data.weight[c] * (sum > 0.0 ? std::log(sum / RATES) - low * 0.693147180559945309417 : -INFINITY);
        }
        return ll;
    }

    // joint: also the expected products of the likelihoods of the states at both ends of every edge, S x S for every edge and rate.
    CLADON_INLINE double slope_kernel(const RatioEngine& q, int start, Arena& w, Weights& wt, uint8_t* modal, bool joint) {
        const int E = q.g.E, last = (E - 1) / PIECE * PIECE;
        const double ll = rate_kernel(q, w, start, wt, modal);
        const F* post = wt.v;
        F count[H];
        for (int j = 0; j < W; ++j) count[j / 8][j % 8] = start + j < q.data.p ? (float)q.data.weight[start + j] : 0.0f;
        for (int r = 0; r < RATES; ++r)
            for (int from = last; from >= 0; from -= PIECE) {
                if (r > 0 || from < last) gather(q, w, r, from, start, nullptr);
                const F* top = inward(q, w, r, E - 1).f;                      // what the other end of edge 0 gets
                if (from == last) for (int i : q.place[E].below) if (i >= 0 && q.place[i].slot >= 0) times(w.over.get()[q.place[i].slot].f, top, inward(q, w, r, q.place[i].beside).f);
                for (int i = std::min(from + PIECE, E) - 1; i >= from; --i) {
                    const Place& x = q.place[i];
                    const int d = q.order[i], e = d / 2;
                    const float* A = q.P.data() + ((size_t)r * E + i) * MS;
                    F beyond[S * H], below[S * H], y[S * H], all[H], change[H], leave[H];
                    Message& out = w.out.get()[i - from];
                    // the likelihood of everything beyond the edge at its upper end, and across it
                    if (i == E - 1) behind(q, w, r, E, start, beyond);
                    else if (x.slot >= 0) std::copy_n(w.over.get()[x.slot].f, S * H, beyond);
                    else times(beyond, x.above == E ? top : w.out.get()[x.above - from].f, inward(q, w, r, x.beside).f);
                    if (i == E - 1 && q.g.src[0] < q.g.n) { int32_t st[W]; states(q, q.g.src[0], start, st); pick(out.f, A, st); }
                    else multiply(out.f, A, beyond);
                    normalize(out.f, out.mul);
                    behind(q, w, r, i, start, below);
                    for (int c : x.below) if (c >= 0 && q.place[c].slot >= 0) times(w.over.get()[q.place[c].slot].f, out.f, inward(q, w, r, q.place[c].beside).f);

                    int near = 2 * e + 1;                                     // near end: the tip where there is one
                    if (q.g.src[near] >= q.g.n && q.g.src[near ^ 1] < q.g.n) near ^= 1;
                    const Message& far = near == d ? out : inward(q, w, r, i);
                    const F *z = near == d ? below : beyond, *b = near == d ? beyond : below;
                    dot(all, far.f, z, q.pi);
                    if (q.g.src[near] < q.g.n) {
                        int32_t st[W];
                        states(q, q.g.src[near], start, st);
                        pick(y, q.Q.data(), st);                              // reversible: pi_i Q_ij = pi_j Q_ji
                        dot(change, far.f, y, q.pi);
                    } else {
                        multiply(y, q.Q.data(), far.f);
                        dot(change, y, z, q.pi);
                    }
                    dot(leave, far.f, z, q.exit);
                    double sum_d = 0.0, sum_h = 0.0;
                    for (int h = 0; h < H; ++h) {
                        const F k = all[h] > F{} ? count[h] * post[r * H + h] / all[h] : F{};
                        change[h] *= k;
                        leave[h] *= k;
                        for (int l = 0; l < 8; ++l) { sum_d += change[h][l]; sum_h += leave[h][l]; }
                    }
                    w.slope.get()[(size_t)e * RATES + r] = {sum_d, sum_h};
                    if (!joint) continue;
                    double* o = w.joint.get() + ((size_t)e * RATES + r) * S * S;
                    for (int s = 0; s < S; ++s)
                        for (int k = 0; k < S; ++k) {
                            double sum = 0.0;
                            for (int h = 0; h < H; ++h) {
                                const F v = all[h] > F{} ? count[h] * post[r * H + h] / all[h] * far.mul[h] * z[s * H + h] * b[k * H + h] : F{};
                                for (int l = 0; l < 8; ++l) sum += v[l];
                            }
                            o[s * S + k] = sum;
                        }
                }
            }
        return ll;
    }

    template<bool NEED_DERIV = true>
    CLADON_INLINE void move_kernel(const RatioEngine& q, const Pass& p, int r, int start, const F* post, Arena& w) {
        const Message* a = w.msg.get();
        Message* ref = w.ref.get();                                       // everything but the moved subtree, along the path
        const float rate = q.rate[r];
        int last = -1;
        float last_t = -1.0f;
        size_t next_gap = 0;
        F tmp[S * H], hat[S * H], hat_d[S * H]{}, raw_d[S * H]{}, rd_k[H]{}, d_marg[H]{}, arm0[S * H]{}, d_arm0[S * H]{}, pruned[H]{};
        I pruned_e[H]{};
        for (size_t k = 0; k < p.move.size(); ++k) {
            const Move& c = q.move[p.move[k]];
            const auto* st = q.steps.data() + c.path;
            if (c.d != last) {
                near_end_norm_hat(q, a, c.d, raw_d, rd_k, hat_d, start);
                dot_pi(d_marg, raw_d, q.pi);
                last = c.d; last_t = -1.0f;
            }
            if (c.t[0] != last_t) { flow(q, rate, c.t[0], raw_d, hat_d, arm0, NEED_DERIV ? d_arm0 : nullptr); last_t = c.t[0]; }
            if (!c.share) {                                               // leave the junction across the edge that closes the gap
                const bool open = next_gap < p.gap.size() && p.gap[next_gap] == c.d;
                F joint[S * H], d_gap[S * H], whole[H], rest[H], slope[H]{};
                near_end_hat(q, a, st[0][0], tmp, hat, start);
                flow(q, rate, c.gap, tmp, hat, ref[0].f, open ? d_gap : nullptr);
                times(joint, a[c.a].f, a[c.b].f);
                dot(whole, a[c.d].f, joint, q.pi);
                const F* far = near_end(q, a, st[1][0] ^ 1, tmp, start);
                dot(rest, ref[0].f, far, q.pi);
                if (open) dot(slope, d_gap, far, q.pi);
                for (int h = 0; h < H; ++h) {
                    const I alive = (whole[h] > F{}) & (post[r * H + h] > F{});
                    F scale = alive ? post[r * H + h] / whole[h] : F{};
                    I e{};
                    split(scale, e);
                    add_power(e, a[c.a].mul[h], alive); add_power(e, a[c.b].mul[h], alive); add_power(e, a[c.d].mul[h], alive);
                    pruned[h] = rest[h] * scale; pruned_e[h] = e;
                    split(pruned[h], pruned_e[h]);
                    if (open) {
                        F g_scale = scale * d_marg[h];
                        I ge = e; I md{}; add_power(md, rd_k[h], alive); ge -= md;
                        split(g_scale, ge);
                        F gt; two_pow(ge, gt);
                        Sites<1>& o = w.gaps.get()[next_gap];
                        o.v[0][h] += (g_scale * rest[h]) * gt;
                        o.v[1][h] += (g_scale * slope[h]) * gt;
                    }
                }
                next_gap += open;
                times(ref[0].f, ref[0].f, a[st[1][1]].f);
                normalize(ref[0].f, ref[0].mul);
            }
            for (int i = std::max(1, c.share); i < c.len; ++i) {
                multiply(ref[i].f, q.matrix(st[i + 1][0], r), ref[i - 1].f);
                times(ref[i].f, ref[i].f, a[st[i + 1][1]].f);
                normalize(ref[i].f, ref[i].mul);
            }
            const F* here = ref[c.len - 1].f;
            F arm1[S * H], d_arm1[S * H], arm2[S * H], d_arm2[S * H], rest[H];
            dot(rest, here, a[c.z].f, q.pi);
            multiply(hat, q.Ui.data(), here);
            flow(q, rate, c.t[1], here, hat, arm1, NEED_DERIV ? d_arm1 : nullptr);
            F kz[H]{};
            near_end_norm_hat(q, a, c.z, tmp, kz, hat, start);
            flow(q, rate, c.t[2], tmp, hat, arm2, NEED_DERIV ? d_arm2 : nullptr);
            Sites<3>& o = w.moves.get()[k];
            for (int h = 0; h < H; ++h) {
                const I alive = (rest[h] > F{}) & (pruned[h] > F{});
                F scale = alive ? pruned[h] / rest[h] : F{};
                I e = pruned_e[h] & alive; add_power(e, a[c.z].mul[h], alive);
                I md{}, mz{}; add_power(md, rd_k[h], alive); add_power(mz, kz[h], alive); e -= (md + mz);
                split(scale, e);
                if constexpr (NEED_DERIV) {
                    F v[4]{};
                    for (int s = 0; s < S; ++s) {
                        const int i = s * H + h;
                        const F edge = arm1[i] * arm2[i] * q.pi[s], stem = arm0[i] * q.pi[s];
                        v[0] += arm0[i] * edge;
                        v[1] += d_arm0[i] * edge;
                        v[2] += d_arm1[i] * arm2[i] * stem;
                        v[3] += arm1[i] * d_arm2[i] * stem;
                    }
                    F t; two_pow(e, t);
                    for (int i = 0; i < 4; ++i) o.v[i][h] += (scale * v[i]) * t;
                } else {
                    F v0{};
                    for (int s = 0; s < S; ++s) {
                        const int i = s * H + h;
                        v0 += arm0[i] * (arm1[i] * arm2[i] * q.pi[s]);
                    }
                    F t; two_pow(e, t);
                    o.v[0][h] += (scale * v0) * t;
                }
            }
        }
    }

    template<bool NEED_DERIV = true>
    CLADON_INLINE void interchange_kernel_impl(const RatioEngine& q, const Pass& p, int r, int start, const F* post, Arena& w) {
        const Message* a = w.msg.get();
        const float rate = q.rate[r];
        int last = -1;
        F tmp[S * H], hat[4][S * H]{}, raws[4][S * H]{}, scale[H]{};
        I sum_e[H]{}; F rk[4][H]{};
        for (size_t k = 0; k < p.swap.size(); ++k) {
            const Interchange& c = q.swap[p.swap[k]];
            const auto x = q.g.child[2 * c.e], y = q.g.child[2 * c.e + 1];
            const int corner[4] = {x[0], x[1], y[0], y[1]};
            if (c.e != last) {
                for (int i = 0; i < 4; ++i) {
                    near_end_norm_hat(q, a, corner[i], raws[i], rk[i], hat[i], start);
                }
                F whole[H];
                times(tmp, a[y[0]].f, a[y[1]].f);
                dot(whole, a[2 * c.e].f, tmp, q.pi);
                for (int h = 0; h < H; ++h) {
                    const I alive = (whole[h] > F{}) & (post[r * H + h] > F{});
                    scale[h] = alive ? post[r * H + h] / whole[h] : F{};
                    I e{}; add_power(e, a[2 * c.e].mul[h], alive);
                    for (int i = 0; i < 4; ++i) { add_power(e, a[corner[i]].mul[h], alive); I m{}; add_power(m, rk[i][h], alive); e -= m; }
                    sum_e[h] = e;
                    split(scale[h], sum_e[h]);
                }
                last = c.e;
            }
            const int* at = PAIRS[c.which];                               // (A, B) at one end, (C, D) at the other
            F A[S * H], dA[S * H], B[S * H], dB[S * H], C[S * H], dC[S * H], D[S * H], dD[S * H];
            F left[S * H], right[S * H], h_[S * H], over[S * H], d_over[S * H], back[S * H];
            flow(q, rate, c.t[at[0]], raws[at[0]], hat[at[0]], A, NEED_DERIV ? dA : nullptr);
            flow(q, rate, c.t[at[1]], raws[at[1]], hat[at[1]], B, NEED_DERIV ? dB : nullptr);
            flow(q, rate, c.t[at[2]], raws[at[2]], hat[at[2]], C, NEED_DERIV ? dC : nullptr);
            flow(q, rate, c.t[at[3]], raws[at[3]], hat[at[3]], D, NEED_DERIV ? dD : nullptr);
            times(left, A, B);
            times(right, C, D);
            F kr[H], kl[H]; normalize(right, kr);
            multiply(h_, q.Ui.data(), right);
            flow(q, rate, c.t[4], right, h_, over, NEED_DERIV ? d_over : nullptr);
            Sites<5>& o = w.swaps.get()[k];
            if constexpr (NEED_DERIV) {
                F lf[S * H]; std::copy_n(left, S * H, lf); normalize(lf, kl);
                multiply(h_, q.Ui.data(), lf);
                flow(q, rate, c.t[4], lf, h_, back, nullptr);
                for (int h = 0; h < H; ++h) {
                    F v[6]{};
                    for (int s = 0; s < S; ++s) {
                        const int i = s * H + h;
                        const F pl = over[i] * q.pi[s], pr = back[i] * q.pi[s];
                        v[0] += left[i] * pl;
                        v[1 + at[0]] += dA[i] * B[i] * pl;
                        v[1 + at[1]] += A[i] * dB[i] * pl;
                        v[1 + at[2]] += dC[i] * D[i] * pr;
                        v[1 + at[3]] += C[i] * dD[i] * pr;
                        v[5] += left[i] * d_over[i] * q.pi[s];
                    }
                    const I all = (I{} - 1); I er{}, el{}; add_power(er, kr[h], all); add_power(el, kl[h], all);
                    F t, u; two_pow(sum_e[h] - er, t); two_pow(sum_e[h] - el, u);
                    for (int i = 0; i < 6; ++i) { const bool far = i == 1 + at[2] || i == 1 + at[3]; o.v[i][h] += (scale[h] * v[i]) * (far ? u : t); }
                }
            } else {
                (void)kl; (void)back;
                for (int h = 0; h < H; ++h) {
                    F v0{};
                    for (int s = 0; s < S; ++s) {
                        const int i = s * H + h;
                        v0 += left[i] * (over[i] * q.pi[s]);
                    }
                    const I all = (I{} - 1); I er{}; add_power(er, kr[h], all);
                    F t; two_pow(sum_e[h] - er, t);
                    o.v[0][h] += (scale[h] * v0) * t;
                }
            }
        }
    }

    template<bool NEED_DERIV = true>
    CLADON_WIDE __attribute__((noinline)) void interchange_wide(const RatioEngine& q, const Pass& p, int r, int start, const F* post, Arena& w) {
        interchange_kernel_impl<NEED_DERIV>(q, p, r, start, post, w);
    }
    template<bool NEED_DERIV = true>
    static __attribute__((noinline)) void interchange_base(const RatioEngine& q, const Pass& p, int r, int start, const F* post, Arena& w) {
        interchange_kernel_impl<NEED_DERIV>(q, p, r, start, post, w);
    }
    template<bool NEED_DERIV = true>
    CLADON_INLINE void interchange_kernel(const RatioEngine& q, const Pass& p, int r, int start, const F* post, Arena& w) {
        if (wide_cpu()) interchange_wide<NEED_DERIV>(q, p, r, start, post, w);
        else interchange_base<NEED_DERIV>(q, p, r, start, post, w);
    }

    CLADON_INLINE void patch_kernel(const RatioEngine& q, const vector<Patch>& patch, int start, const Weights& wt, Arena& w, double* gain) {
        Message *a = w.msg.get(), *part = w.ref.get();
        PatchAcc* ratio = w.ratios.get();
        F tmp[S * H], hat[S * H], side[2][S * H]{}, whole[H]{}, other[H]{};
        for (int r = 0; r < RATES; ++r) {
            sweep(q, a, r, start);
            for (size_t k = 0; k < patch.size(); ++k) {
                const Patch& p = patch[k];
                I power[H]{};                                             // binary scale of the other version relative to the own one
                for (int d : p.scale) for (int h = 0; h < H; ++h) power[h] += ((I)a[d].mul[h] >> 23) - 127;
                dot(whole, a[p.at].f, near_end(q, a, p.at ^ 1, tmp, start), q.pi);
                for (size_t j = 0; j < p.join.size(); ++j) {
                    for (int i = 0; i < 2; ++i) {
                        const int in = p.join[j].in[i];
                        const F* own = tmp;
                        if (in >= 0) near_end_hat(q, a, in, tmp, hat, start);
                        else { own = part[~in].f; multiply(hat, q.Ui.data(), own); }
                        flow(q, q.rate[r], p.join[j].t[i], own, hat, side[i], nullptr);
                    }
                    if (j + 1 == p.join.size()) { dot(other, side[0], side[1], q.pi); break; }
                    times(part[j].f, side[0], side[1]);
                    normalize(part[j].f, part[j].mul);
                    for (int h = 0; h < H; ++h) power[h] -= ((I)part[j].mul[h] >> 23) - 127;
                }
                for (int h = 0; h < H; ++h) {
                    const F pv = wt.p_val[r * H + h];
                    const I pe = wt.p_exp[r * H + h];
                    const I nan_lane = (other[h] != other[h]) | (whole[h] != whole[h]) | (pv != pv);
                    const I alive = (whole[h] > F{}) & (pv > F{}) & (other[h] > F{}) & ~nan_lane;
                    F p_r = alive ? pv : F{};
                    F o_r = alive ? other[h] : F{};
                    F w_r = alive ? whole[h] : (F{} + 1.0f);
                    I e = (power[h] + pe) & alive, ew{};
                    split(p_r, e);
                    split(o_r, e);
                    split(w_r, ew);
                    e -= ew;
                    ratio[k].v[r][h] = nan_lane ? (F{} + std::numeric_limits<float>::quiet_NaN()) : (alive ? (p_r * o_r) / w_r : F{});
                    ratio[k].e[r][h] = e;
                }
            }
        }
        for (size_t k = 0; k < patch.size(); ++k) {
            gain[k] = 0.0;
            for (int j = 0; j < W && start + j < q.data.p; ++j) {
                const int h = j / 8, l = j % 8;
                bool any_nan = false, any_inf = false, any_pos = false;
                int top = std::numeric_limits<int>::min();
                for (int r = 0; r < RATES; ++r) {
                    const float vr = ratio[k].v[r][h][l];
                    if (std::isnan(vr)) { any_nan = true; break; }
                    if (std::isinf(vr) && vr > 0.0f) { any_inf = true; continue; }
                    if (vr > 0.0f) {
                        const int er = (int)ratio[k].e[r][h][l];
                        if (!any_pos || er > top) { top = er; any_pos = true; }
                    }
                }
                if (any_nan) gain[k] = std::numeric_limits<double>::quiet_NaN();
                else if (any_inf) gain[k] += q.data.weight[start + j] * std::log((double)std::numeric_limits<float>::max());
                else if (!any_pos) gain[k] += q.data.weight[start + j] * std::log((double)std::numeric_limits<float>::min());
                else {
                    double sum = 0.0;
                    for (int r = 0; r < RATES; ++r) {
                        const double x = ratio[k].v[r][h][l];
                        if (x > 0.0) sum += std::ldexp(x, (int)ratio[k].e[r][h][l] - top);
                    }
                    gain[k] += q.data.weight[start + j] * (std::log(sum) + top * 0.693147180559945309417);
                }
            }
        }
    }

    // Site ratios and scores -> value, gradient and outer-product curvature.
    template<int D> static void close(const RatioEngine& q, const Sites<D>& a, int start, Info<D>& o) {
        o = Info<D>{};
        for (int j = 0; j < W && start + j < q.data.p; ++j) {
            const int h = j / 8, l = j % 8;
            const double count = q.data.weight[start + j], v = a.v[0][h][l];
            if (std::isnan(v)) { o.ll = std::numeric_limits<double>::quiet_NaN(); return; }
            if (!(v > 0.0)) { o.ll = -INFINITY; return; }
            o.ll += count * std::log(v);
            double s[D];
            for (int i = 0; i < D; ++i) {
                s[i] = a.v[i + 1][h][l] / v;
                o.g[i] += count * s[i];
                for (int f = 0; f <= i; ++f) o.h[i][f] += count * s[i] * s[f];
            }
        }
    }
    CLADON_INLINE void pass_kernel(const RatioEngine& q, const Pass& p, int start, const F* post, Arena& w) {
        std::fill_n(w.moves.get(), p.move.size(), Sites<3>{});
        std::fill_n(w.swaps.get(), p.swap.size(), Sites<5>{});
        std::fill_n(w.gaps.get(), p.gap.size(), Sites<1>{});
        for (int r = 0; r < RATES; ++r) {
            sweep(q, w.msg.get(), r, start);
            move_kernel<true>(q, p, r, start, post, w);
            interchange_kernel<true>(q, p, r, start, post, w);
        }
        for (size_t k = 0; k < p.move.size(); ++k) close<3>(q, w.moves.get()[k], start, w.m.get()[k]);
        for (size_t k = 0; k < p.swap.size(); ++k) close<5>(q, w.swaps.get()[k], start, w.s.get()[k]);
        for (size_t k = 0; k < p.gap.size(); ++k) close<1>(q, w.gaps.get()[k], start, w.g.get()[k]);
    }

    // Log ratios themselves, a row over all patterns for each: the interchanges, the moves.
    CLADON_INLINE void site_kernel(const RatioEngine& q, const Pass& p, int start, const F* post, Arena& w, float* row) {
        std::fill_n(w.moves.get(), p.move.size(), Sites<3>{});
        std::fill_n(w.swaps.get(), p.swap.size(), Sites<5>{});
        for (int r = 0; r < RATES; ++r) {
            sweep(q, w.msg.get(), r, start);
            move_kernel<false>(q, p, r, start, post, w);
            interchange_kernel<false>(q, p, r, start, post, w);
        }
        auto put = [&](const F* v) {
            for (int j = 0; j < W && start + j < q.data.p; ++j) {
                const float val = v[j / 8][j % 8];
                row[start + j] = std::isfinite(val) ? std::log(val > std::numeric_limits<float>::min() ? val : std::numeric_limits<float>::min()) : std::numeric_limits<float>::quiet_NaN();
            }
            row += q.data.p;
        };
        for (size_t k = 0; k < p.swap.size(); ++k) put(w.swaps.get()[k].v[0]);
        for (size_t k = 0; k < p.move.size(); ++k) put(w.moves.get()[k].v[0]);
    }

    // d log L / dt of every site pattern at length t = 0 of an inner edge, a row for each edge.
    CLADON_INLINE void slope_at_zero_kernel(const RatioEngine& q, const vector<int>& edges, int start, const F* post, Arena& w, float* row) {
        const Message* a = w.msg.get();
        Sites<1>* sum = w.gaps.get();
        std::fill_n(sum, edges.size(), Sites<1>{});
        F tmp[2][S * H], y[S * H], whole[H], value[H], slope[H];
        for (int r = 0; r < RATES; ++r) {
            sweep(q, w.msg.get(), r, start);
            for (size_t k = 0; k < edges.size(); ++k) {
                const int d = 2 * edges[k];
                const F *near = near_end(q, a, d, tmp[0], start), *far = near_end(q, a, d ^ 1, tmp[1], start);
                if (q.g.src[d] < q.g.n) { int32_t st_n[W]; states(q, q.g.src[d], start, st_n); pick(y, q.Q.data(), st_n); }
                else multiply(y, q.Q.data(), near);
                dot(whole, a[d].f, far, q.pi);
                dot(value, near, far, q.pi);
                dot(slope, y, far, q.pi);
                for (int h = 0; h < H; ++h) {
                    const I alive = (whole[h] > F{}) & (post[r * H + h] > F{});
                    F scale = alive ? post[r * H + h] / whole[h] : F{};
                    I e{}; add_power(e, a[d].mul[h], alive);
                    split(scale, e);
                    F t; two_pow(e, t);
                    sum[k].v[0][h] += (scale * value[h]) * t;
                    sum[k].v[1][h] += (scale * slope[h] * q.rate[r]) * t;
                }
            }
        }
        for (size_t k = 0; k < edges.size(); ++k, row += q.data.p)
            for (int j = 0; j < W && start + j < q.data.p; ++j) {
                const float v = sum[k].v[0][j / 8][j % 8];
                const float sl = sum[k].v[1][j / 8][j % 8];
                row[start + j] = v > 0.0f ? sl / v : (sl > 0.0f ? 1e20f : (sl < 0.0f ? -1e20f : 0.0f));
            }
    }

    // The same source compiled for two instruction sets.
    CLADON_WIDE double rate_wide(const RatioEngine& q, Arena& w, int start, Weights& wt, uint8_t* modal) { return rate_kernel(q, w, start, wt, modal); }
    static double rate_base(const RatioEngine& q, Arena& w, int start, Weights& wt, uint8_t* modal) { return rate_kernel(q, w, start, wt, modal); }
    CLADON_WIDE double slope_wide(const RatioEngine& q, int start, Arena& w, Weights& wt, uint8_t* modal, bool joint) { return slope_kernel(q, start, w, wt, modal, joint); }
    static double slope_base(const RatioEngine& q, int start, Arena& w, Weights& wt, uint8_t* modal, bool joint) { return slope_kernel(q, start, w, wt, modal, joint); }
    CLADON_WIDE void site_wide(const RatioEngine& q, const Pass& p, int start, const F* post, Arena& w, float* row) { site_kernel(q, p, start, post, w, row); }
    static void site_base(const RatioEngine& q, const Pass& p, int start, const F* post, Arena& w, float* row) { site_kernel(q, p, start, post, w, row); }
    CLADON_WIDE void slope_at_zero_wide(const RatioEngine& q, const vector<int>& edges, int start, const F* post, Arena& w, float* row) { slope_at_zero_kernel(q, edges, start, post, w, row); }
    static void slope_at_zero_base(const RatioEngine& q, const vector<int>& edges, int start, const F* post, Arena& w, float* row) { slope_at_zero_kernel(q, edges, start, post, w, row); }
    CLADON_WIDE void pass_wide(const RatioEngine& q, const Pass& p, int start, const F* post, Arena& w) { pass_kernel(q, p, start, post, w); }
    static void pass_base(const RatioEngine& q, const Pass& p, int start, const F* post, Arena& w) { pass_kernel(q, p, start, post, w); }

    CLADON_WIDE void patch_wide(const RatioEngine& q, const vector<Patch>& patch, int start, const Weights& wt, Arena& w, double* gain) { patch_kernel(q, patch, start, wt, w, gain); }
    static void patch_base(const RatioEngine& q, const vector<Patch>& patch, int start, const Weights& wt, Arena& w, double* gain) { patch_kernel(q, patch, start, wt, w, gain); }

    // ---------------------------------------------------------------------------------------------
    // Whole alignment. Block results are added in block order, so sums do not depend on the number of threads.
    // ---------------------------------------------------------------------------------------------
    // Refreshes the posterior rate weights and the most probable rate category of every pattern; returns log L(tree).
    double posterior() {
#ifdef CLADON_CUDA
        return gpu.posterior(*this);
#else
        const int nt = blocks();
        const auto run = wide_cpu() ? rate_wide : rate_base;
        vector<double> part(nt, 0.0);
        #pragma omp parallel
        {
            Arena& w = arena[worker()];
            w.pieces(*this);
            #pragma omp for schedule(static, 1)
            for (int c = 0; c < nt; ++c) part[c] = run(*this, w, c * W, weight.get()[c], modal.data());
        }
        return std::accumulate(part.begin(), part.end(), 0.0);
#endif
    }

    // log L(tree) and the statistics that branch lengths and rate shape are fitted with; with `all` also those for the exchangeabilities.
    double eval(const Tree& t, const Model<S>& m, Stats<S>& z, bool all) {
        set(t, m);
#ifdef CLADON_CUDA
        if (!all || S == 4) {
            z.ll = gpu.posterior(*this, true, all);
            require(std::isfinite(z.ll), "nonfinite likelihood");
            const auto& stat = gpu.sums;
            if (all) z.accumulate(t, m, stat);
            else {
                z.branch.resize(g.E);
                for (int e = 0; e < g.E; ++e) for (int r = 0; r < RATES; ++r) {
                    const auto i = ((size_t)e * RATES + r) * 2;
                    const double T = t.edges[e].length * m.rate[r];
                    auto& y = z.branch[e][r];
                    y.haz = T * stat[i + 1];
                    y.num = y.haz + T * stat[i];
                }
            }
            return z.ll;
        }
#endif
        const int nt = blocks(), n = g.E * RATES;
        const size_t cells = all ? (size_t)n * S * S : 0;
        const auto run = wide_cpu() ? slope_wide : slope_base;
        vector<Slope> sum(n);
        vector<double> part(nt, 0.0), joint(cells, 0.0);
        #pragma omp parallel
        {
            Arena& w = arena[worker()];
            w.pieces(*this);
            w.slope.size(n);
            w.joint.size(cells);
            #pragma omp for schedule(static, 1) ordered
            for (int c = 0; c < nt; ++c) {
                part[c] = run(*this, c * W, w, weight.get()[c], modal.data(), all);
                #pragma omp ordered
                {
                    for (int j = 0; j < n; ++j) sum[j].add(w.slope.get()[j]);
                    for (size_t j = 0; j < cells; ++j) joint[j] += w.joint.get()[j];
                }
            }
        }
        z.ll = std::accumulate(part.begin(), part.end(), 0.0);
        require(std::isfinite(z.ll), "nonfinite likelihood");
        if (all) { z.accumulate(t, m, joint); return z.ll; }
        z.branch.resize(g.E);
        for (int e = 0; e < g.E; ++e)
            for (int r = 0; r < RATES; ++r) {
                const double T = t.edges[e].length * m.rate[r];
                auto& y = z.branch[e][r];
                y.haz = T * sum[(size_t)e * RATES + r].h;
                y.num = y.haz + T * sum[(size_t)e * RATES + r].d;
            }
        return z.ll;
    }

    // Value, gradient and curvature of log L(candidate) - log L(tree) for the listed moves and interchanges, and of the pruned
    // trees as functions of the gap length. Needs set() and posterior() for the current tree. Moves of one subtree are neighbours in the
    // list; about 2E moves are evaluated at a time, which limits the memory.
    void check_order(const Pass& p) const {
        for (size_t k = 1; k < p.move.size(); ++k)
            if (move[p.move[k]].d < move[p.move[k - 1]].d) throw std::invalid_argument("RatioEngine: moves must be in ascending subtree order");
        for (size_t k = 1; k < p.gap.size(); ++k)
            if (p.gap[k] < p.gap[k - 1]) throw std::invalid_argument("RatioEngine: gaps must be in ascending subtree order");
    }
    void run(Pass& p) {
        check_order(p);
        p.m.clear(); p.s.clear(); p.g.clear();
        size_t from = 0, gap = 0;
        do {
            Pass part;
            size_t to = std::min(p.move.size(), from + 2 * g.E);
            while (to > from && to < p.move.size() && move[p.move[to]].d == move[p.move[to - 1]].d) ++to;
            part.move.assign(p.move.begin() + from, p.move.begin() + to);
            while (to > from && gap < p.gap.size() && p.gap[gap] <= move[p.move[to - 1]].d) part.gap.push_back(p.gap[gap++]);
            if (from == 0) part.swap = p.swap;
            evaluate(part);
            p.m.insert(p.m.end(), part.m.begin(), part.m.end());
            p.s.insert(p.s.end(), part.s.begin(), part.s.end());
            p.g.insert(p.g.end(), part.g.begin(), part.g.end());
            from = to;
        } while (from < p.move.size());
    }
    struct SubChunk { Pass part; size_t m0 = 0, s0 = 0, g0 = 0; };
    vector<SubChunk> split_pass_chunks(const Pass& p, int nt) const {
        const int nw = workers();
        int target_chunks = (nt > 0 && nt < 2 * nw && p.move.size() >= 128) ? std::min(8, (4 * nw + nt - 1) / nt) : 1;
        if (target_chunks <= 1) {
            SubChunk sc; sc.part.move = p.move; sc.part.swap = p.swap; sc.part.gap = p.gap;
            return {sc};
        }
        vector<size_t> bounds = {0};
        for (size_t k = 1; k < p.move.size(); ++k)
            if (move[p.move[k]].d != move[p.move[k - 1]].d) bounds.push_back(k);
        bounds.push_back(p.move.size());
        const int n_sub = (int)bounds.size() - 1;
        target_chunks = std::min(target_chunks, std::max(1, n_sub));
        if (target_chunks <= 1) {
            SubChunk sc; sc.part.move = p.move; sc.part.swap = p.swap; sc.part.gap = p.gap;
            return {sc};
        }
        vector<SubChunk> out;
        out.reserve(target_chunks);
        size_t g_idx = 0, cur_b = 0;
        for (int ch = 0; ch < target_chunks && cur_b < (size_t)n_sub; ++ch) {
            const size_t rem_moves = p.move.size() - bounds[cur_b];
            const size_t goal = bounds[cur_b] + (rem_moves + (target_chunks - ch) - 1) / (target_chunks - ch);
            size_t nxt_b = cur_b + 1;
            while (nxt_b < (size_t)n_sub && bounds[nxt_b] < goal) ++nxt_b;
            SubChunk sc;
            sc.m0 = bounds[cur_b];
            sc.part.move.assign(p.move.begin() + bounds[cur_b], p.move.begin() + bounds[nxt_b]);
            if (ch == 0) { sc.s0 = 0; sc.part.swap = p.swap; } else sc.s0 = p.swap.size();
            sc.g0 = g_idx;
            const int max_d = move[sc.part.move.back()].d;
            while (g_idx < p.gap.size() && p.gap[g_idx] <= max_d) sc.part.gap.push_back(p.gap[g_idx++]);
            out.push_back(std::move(sc));
            cur_b = nxt_b;
        }
        return out;
    }

    void evaluate(Pass& p) {
        link(p.move);
        const size_t nm = p.move.size(), ns = p.swap.size(), ng = p.gap.size();
        p.m.assign(nm, {});
        p.s.assign(ns, {});
        p.g.assign(ng, {});
#ifdef CLADON_CUDA
        gpu.run(*this, p, nullptr);
#else
        const int nt = blocks();
        const auto fn = wide_cpu() ? pass_wide : pass_base;
        const auto chunks = split_pass_chunks(p, nt);
        const int nch = (int)chunks.size();
        if (nch <= 1) {
            #pragma omp parallel
            {
                Arena& w = arena[worker()];
                w.size(*this, p);
                #pragma omp for schedule(static, 1) ordered
                for (int c = 0; c < nt; ++c) {
                    fn(*this, p, c * W, weight.get()[c].v, w);
                    #pragma omp ordered
                    {
                        for (size_t j = 0; j < nm; ++j) p.m[j].add(w.m.get()[j]);
                        for (size_t j = 0; j < ns; ++j) p.s[j].add(w.s.get()[j]);
                        for (size_t j = 0; j < ng; ++j) p.g[j].add(w.g.get()[j]);
                    }
                }
            }
        } else {
            vector<Info<3>> bm((size_t)nt * nm);
            vector<Info<5>> bs((size_t)nt * ns);
            vector<Info<1>> bg((size_t)nt * ng);
            const int n_tasks = nt * nch;
            #pragma omp parallel
            {
                Arena& w = arena[worker()];
                #pragma omp for schedule(dynamic, 1)
                for (int tid = 0; tid < n_tasks; ++tid) {
                    const int c = tid / nch, ch = tid % nch;
                    const auto& sc = chunks[ch];
                    w.size(*this, sc.part);
                    fn(*this, sc.part, c * W, weight.get()[c].v, w);
                    std::copy_n(w.m.get(), sc.part.move.size(), bm.data() + (size_t)c * nm + sc.m0);
                    if (!sc.part.swap.empty()) std::copy_n(w.s.get(), sc.part.swap.size(), bs.data() + (size_t)c * ns + sc.s0);
                    if (!sc.part.gap.empty())  std::copy_n(w.g.get(), sc.part.gap.size(),  bg.data() + (size_t)c * ng + sc.g0);
                }
                #pragma omp for schedule(static) nowait
                for (size_t j = 0; j < nm; ++j) for (int c = 0; c < nt; ++c) p.m[j].add(bm[(size_t)c * nm + j]);
                #pragma omp for schedule(static) nowait
                for (size_t j = 0; j < ns; ++j) for (int c = 0; c < nt; ++c) p.s[j].add(bs[(size_t)c * ns + j]);
                #pragma omp for schedule(static)
                for (size_t j = 0; j < ng; ++j) for (int c = 0; c < nt; ++c) p.g[j].add(bg[(size_t)c * ng + j]);
            }
        }
#endif
        auto bad_ll = [](double v) { return std::isnan(v) || (std::isinf(v) && v > 0.0); };
        for (const auto& x : p.m) if (bad_ll(x.ll)) throw std::runtime_error("RatioEngine::evaluate: non-finite move log-likelihood");
        for (const auto& x : p.s) if (bad_ll(x.ll)) throw std::runtime_error("RatioEngine::evaluate: non-finite interchange log-likelihood");
        for (const auto& x : p.g) if (bad_ll(x.ll)) throw std::runtime_error("RatioEngine::evaluate: non-finite gap log-likelihood");
    }

    // log(likelihood of the candidate / likelihood of the tree) at every site pattern, one row each: the interchanges, the moves.
    void sites(Pass& p, float* row) {
        check_order(p);
        link(p.move);
        p.gap.clear();
#ifdef CLADON_CUDA
        gpu.run(*this, p, row);
#else
        const auto fn = wide_cpu() ? site_wide : site_base;
        const int nt = blocks();
        const auto chunks = split_pass_chunks(p, nt);
        const int nch = (int)chunks.size();
        if (nch <= 1) {
            #pragma omp parallel
            {
                Arena& w = arena[worker()];
                w.size(*this, p);
                #pragma omp for schedule(static)
                for (int c = 0; c < nt; ++c) fn(*this, p, c * W, weight.get()[c].v, w, row);
            }
        } else {
            const int n_tasks = nt * nch;
            const size_t ns = p.swap.size();
            #pragma omp parallel
            {
                Arena& w = arena[worker()];
                #pragma omp for schedule(dynamic, 1)
                for (int tid = 0; tid < n_tasks; ++tid) {
                    const int c = tid / nch, ch = tid % nch;
                    const auto& sc = chunks[ch];
                    w.size(*this, sc.part);
                    float* dst_row = (ch == 0) ? row : (row + (ns + sc.m0) * (size_t)data.p);
                    fn(*this, sc.part, c * W, weight.get()[c].v, w, dst_row);
                }
            }
        }
#endif
        const size_t n_vals = (p.swap.size() + p.move.size()) * (size_t)data.p;
        for (size_t i = 0; i < n_vals; ++i)
            if (!std::isfinite(row[i])) throw std::runtime_error("RatioEngine::sites: non-finite site log-ratio");
    }

    // d log L / dt at every site pattern for each of the listed inner edges, if that edge had no length: one row each.
    void slopes_at_zero(const vector<int>& edges, float* row) {
        const auto fn = wide_cpu() ? slope_at_zero_wide : slope_at_zero_base;
        const int nt = blocks();
        #pragma omp parallel
        {
            Arena& w = arena[worker()];
            w.msg.size((size_t)2 * g.E);
            w.gaps.size(edges.size());
            #pragma omp for schedule(static)
            for (int c = 0; c < nt; ++c) fn(*this, edges, c * W, weight.get()[c].v, w, row);
        }
        const size_t n_vals = edges.size() * (size_t)data.p;
        for (size_t i = 0; i < n_vals; ++i)
            if (!std::isfinite(row[i])) throw std::runtime_error("RatioEngine::slopes_at_zero: non-finite site slope");
    }

    // log L(tree with one part replaced) - log L(tree) for every patch.
    vector<double> gains(const vector<Patch>& patch) {
        const int nt = blocks();
        const auto fn = wide_cpu() ? patch_wide : patch_base;
        size_t most = 1;
        for (const Patch& p : patch) most = std::max(most, p.join.size());
        vector<double> part((size_t)nt * patch.size()), sum(patch.size(), 0.0);
        #pragma omp parallel
        {
            Arena& w = arena[worker()];
            w.msg.size((size_t)2 * g.E);
            w.ref.size(most);
            w.ratios.size(patch.size());
            #pragma omp for schedule(static, 1)
            for (int c = 0; c < nt; ++c) fn(*this, patch, c * W, weight.get()[c], w, part.data() + (size_t)c * patch.size());
        }
        for (int c = 0; c < nt; ++c) for (size_t k = 0; k < patch.size(); ++k) sum[k] += part[(size_t)c * patch.size() + k];
        for (double v : sum) if (std::isnan(v) || (std::isinf(v) && v > 0.0)) throw std::runtime_error("RatioEngine::gains: non-finite patch gain");
        return sum;
    }
};

} // namespace pathml
} // namespace cladon
