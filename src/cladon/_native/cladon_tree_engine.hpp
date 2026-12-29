#pragma once
// =================================================================================================
// Likelihood engine of the tree search: the likelihood of a tree with the slope of every branch, and the exact profile of many
// rearrangements of it (value, scores and curvature of log L(candidate) - log L(tree)).
//
// Sixteen site patterns form a block, and one rate category is processed at a time. A message is the likelihood of everything behind a
// directed edge, seen from its far end and scaled by a power of two. At the present lengths the arms of a rearrangement are messages of the
// tree itself: an interchange needs three matrix products beyond them, a regraft two and its way to the target. Derivatives are one product
// with the rate matrix. Candidate lengths are evaluated directly along continuous branch-length arms without grid discretization. Only the rate
// categories that carry posterior mass at a block are visited.
//
// Everything reported is a ratio to the current tree or a posterior mean, for which single precision is ample; the log likelihood that is
// returned to the user is computed in double precision. Sixteen lanes run as one or two vectors with the same operations in the same order,
// so results depend neither on the vector length nor on the number of threads.
// =================================================================================================
#include "cladon_pathml.hpp"
#ifdef __linux__
#include <unistd.h>
#endif
#ifdef CLADON_CUDA
#include "cladon_cuda.hpp"
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

#define CLADON_INLINE __attribute__((always_inline)) static inline
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define CLADON_X86 1
#define CLADON_ZMM __attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,avx2,fma,popcnt"))) static
#define CLADON_YMM __attribute__((target("avx2,fma,popcnt"))) static
#else
#define CLADON_X86 0
#define CLADON_ZMM static
#define CLADON_YMM static
#endif

#if defined(__clang__)
#pragma clang diagnostic ignored "-Wpsabi"      // vectors are passed between inlined functions only
#elif defined(__GNUC__)
#pragma GCC diagnostic ignored "-Wpsabi"        // vectors are passed between inlined functions only
#endif

namespace cladon {
namespace pathml {

inline bool ymm_cpu() {
#if CLADON_X86
    static const bool yes = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("popcnt");
    return yes;
#else
    return false;
#endif
}
inline bool zmm_cpu() {
#if CLADON_X86
    static const bool yes = ymm_cpu() && __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512vl");
    return yes;
#else
    return false;
#endif
}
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

// Uninitialised storage that starts at a cache line and only grows.
template<class T> struct AlignedArray {
    T* q = nullptr;
    size_t room = 0;
    AlignedArray() = default;
    explicit AlignedArray(size_t n) { size(n); }
    AlignedArray(const AlignedArray&) = delete;
    AlignedArray& operator=(const AlignedArray&) = delete;
    ~AlignedArray() { clear(); }
    void clear() { if (q) Direct<T>{}.deallocate(q, room); q = nullptr; room = 0; }
    void size(size_t n) {
        if (n <= room) return;
        clear();
        q = Direct<T>{}.allocate(n);
        room = n;
    }
    T* get() const { return q; }
};

// A phase starts only after every consumer of the preceding one returns.
// Reuse the same cache-aligned storage for trivially constructed rows of
// different types, beginning the new object's lifetime explicitly.
struct WorkSpace {
    AlignedArray<unsigned char> bytes;
    template<class T> T* begin(size_t n) {
        static_assert(alignof(T) <= Direct<T>::ALIGN && std::is_trivial_v<T>);
        bytes.size(Direct<T>::aligned_bytes(n));
        return ::new (static_cast<void*>(bytes.get())) T[n];
    }
    void clear() { bytes.clear(); }
};

// Sixteen lanes as one or two vectors. fused: a * b + c with a single rounding, spelled out so that no compiler decides where and every
// processor gets the same bits.
typedef float Floats __attribute__((vector_size(32), aligned(32)));
typedef int32_t Ints __attribute__((vector_size(32), aligned(32)));
typedef float Floats16 __attribute__((vector_size(64), aligned(64)));
typedef int32_t Ints16 __attribute__((vector_size(64), aligned(64)));
struct Plain {
    using F = Floats; using I = Ints;
    CLADON_INLINE F fused(const F& a, const F& b, const F& c) {
#ifdef __FP_FAST_FMAF
        F y;
        for (int j = 0; j < 8; ++j) y[j] = __builtin_fmaf(a[j], b[j], c[j]);
        return y;
#else
        // In double precision the product is exact. The sum is rounded to odd (Boldo and Melquiond 2008), so rounding it again to single
        // precision gives what one rounding would have given.
        typedef double D __attribute__((vector_size(64)));
        typedef int64_t L __attribute__((vector_size(64)));
        const D p = __builtin_convertvector(a, D) * __builtin_convertvector(b, D), z = __builtin_convertvector(c, D), s = p + z, t = s - p, off = (p - (s - t)) + (z - t);
        const L up = (off > 0.0) ^ (s < 0.0), odd = ((off > 0.0) | (off < 0.0)) & (((L)s & 1) == 0);
        return __builtin_convertvector((D)((L)s + (odd & (up ? L{} + 1 : L{} - 1))), F);
#endif
    }
};
#if CLADON_X86
#if defined(__clang__)
#if __has_builtin(__builtin_elementwise_fma)
struct Zmm { using F = Floats16; using I = Ints16; CLADON_INLINE F fused(const F& a, const F& b, const F& c) { return (F)__builtin_elementwise_fma(a, b, c); } };
struct Ymm { using F = Floats; using I = Ints; CLADON_INLINE F fused(const F& a, const F& b, const F& c) { return (F)__builtin_elementwise_fma(a, b, c); } };
#else
struct Zmm { using F = Floats16; using I = Ints16; CLADON_INLINE F fused(const F& a, const F& b, const F& c) { F r = a; __asm__("vfmadd213ps %2, %1, %0" : "+v"(r) : "v"(b), "v"(c)); return r; } };
struct Ymm { using F = Floats; using I = Ints; CLADON_INLINE F fused(const F& a, const F& b, const F& c) { F r = a; __asm__("vfmadd213ps %2, %1, %0" : "+x"(r) : "x"(b), "x"(c)); return r; } };
#endif
#else
struct Zmm { using F = Floats16; using I = Ints16; CLADON_INLINE F fused(const F& a, const F& b, const F& c) { return (F)__builtin_ia32_vfmaddps512_mask((__v16sf)a, (__v16sf)b, (__v16sf)c, (__mmask16)-1, 4); } };
struct Ymm { using F = Floats; using I = Ints; CLADON_INLINE F fused(const F& a, const F& b, const F& c) { return (F)__builtin_ia32_vfmaddps256((__v8sf)a, (__v8sf)b, (__v8sf)c); } };
#endif
#else
using Zmm = Plain;
using Ymm = Plain;
#endif

// exp(Q x) for any x >= 0 from its value and first two derivatives at FINE points per doubling of x.
// Universal 3rd-order Lagrange remainder bound over all u = |lambda| x >= 0:
//   sup_{u >= 0} (u^3 e^{-u} / 6) = 9 / (2 e^3) -> FINE = ceil(0.5 * ln(2) * cbrt(9 / (2 * e^3 * FLT_EPSILON))) = 43 (<= 1 ULP).
// Value y[0] uses exact I + U * diag(expm1(lam * x)) * U^{-1} to prevent catastrophic cancellation near x = 0.
template<int S> struct Exponentials {
    static constexpr int L = S + 1, M = (S * L + 15) / 16 * 16;                 // floats of a row and of a padded matrix
    static constexpr int FINE = 43;                                             // derived from IEEE-754 binary32 3rd-order Lagrange bound
    struct At { int node; float off; };                                         // the nearest node and exact continuous offset
    int low_exp = 43, nodes = 0;
    uint64_t version = 1;
    Mat<S> U{}, Ui{};
    array<double, S> lam{};
    vector<double> point;
    vector<uint8_t> made;
    AlignedArray<float> table;                                                  // [point][value, first, half the second derivative][matrix]

    explicit Exponentials(double min_t = 1e-7) {
        const double floor_x = std::max(1e-30, min_t * 1e-3);
        low_exp = std::max(43, (int)std::ceil(-std::log2(floor_x)));
        nodes = (low_exp + 10) * FINE + 2;                                      // point[0] = 0, point[1] = 2^-low_exp, last = 2^10
        point.assign(nodes, 0.0);
        made.assign(nodes, 0);
        table.size((size_t)nodes * 3 * M);
        for (int i = 1; i < nodes; ++i) point[i] = std::exp2((double)(i - 1) / FINE - low_exp);
    }
    At at(double x, double log2_x) const {
        if (!(x >= point[1])) return {0, (float)x};
        const int i = std::min(nodes - 1, 1 + (int)std::lround((log2_x + low_exp) * FINE));
        return {i, (float)(x - point[i])};
    }
    // Returns false if the entries were made for this rate matrix already.
    bool reset(const CTMCEigen& m) {
        const auto same = [](const auto& a, const auto& b) { return std::equal(a.begin(), a.end(), b.begin()); };
        if (same(U, m.U) && same(Ui, m.Uinv) && same(lam, m.evals)) return false;
        std::copy_n(m.U.begin(), S * S, U.begin()); std::copy_n(m.Uinv.begin(), S * S, Ui.begin()); std::copy_n(m.evals.begin(), S, lam.begin());
        made.assign(nodes, 0);
        ++version;
        return true;
    }
    void make(int i) {
        array<double, S> em1, e;
        const double x = point[i];
        for (int k = 0; k < S; ++k) { em1[k] = (i == 0) ? 0.0 : std::expm1(lam[k] * x); e[k] = 1.0 + em1[k]; }
        float* o = table.get() + (size_t)i * 3 * M;
        std::fill_n(o, 3 * M, 0.0f);
        for (int s = 0; s < S; ++s) {
            double y[3][S]{}, sum = 0.0;
            y[0][s] = 1.0;
            for (int k = 0; k < S; ++k) {
                const double c0 = U[s * S + k] * em1[k];
                const double c1 = U[s * S + k] * e[k] * lam[k], c2 = 0.5 * c1 * lam[k];
                for (int j = 0; j < S; ++j) {
                    const double z = Ui[k * S + j];
                    y[0][j] += c0 * z; y[1][j] += c1 * z; y[2][j] += c2 * z;
                }
            }
            if (i == 0) {
                for (int j = 0; j < S; ++j) y[0][j] = (s == j) ? 1.0 : 0.0;
                sum = 1.0;
            } else {
                for (int j = 0; j < S; ++j) sum += y[0][j] = std::max(0.0, y[0][j]);
            }
            for (int j = 0; j < S; ++j) { o[s * L + j] = (float)(y[0][j] / sum); o[M + s * L + j] = (float)y[1][j]; o[2 * M + s * L + j] = (float)y[2][j]; }
            o[s * L + S] = 1.0f;
        }
    }
    void prepare(const vector<At>& want) {
        vector<int> todo;
        for (const At& a : want) if (!made[a.node]) { todo.push_back(a.node); made[a.node] = 1; }
        if (!todo.empty()) {
#ifdef _OPENMP
            #pragma omp parallel for schedule(static) if (todo.size() * S > 100)
#endif
            for (int k = 0; k < (int)todo.size(); ++k) make(todo[k]);
            ++version;
        }
    }
    // P = exp(Q x) and, if wanted, D = scale * Q P.
    template<class X> CLADON_INLINE void read_impl(const Exponentials& q, const At& a, float scale, float* P, float* D) {
        using F = typename X::F;
        constexpr int N = sizeof(F) / 4;
        const F *v = reinterpret_cast<const F*>(q.table.get() + (size_t)a.node * 3 * M), *f = v + M / N, *s = f + M / N, d = F{} + a.off;
        if (P) for (int j = 0; j < M / N; ++j) { const F y = X::fused(d, X::fused(d, s[j], f[j]), v[j]); const F py = y > F{} ? y : F{}; std::memcpy(P + j * N, &py, sizeof(F)); }
        if (D) for (int j = 0; j < M / N; ++j) { const F dy = scale * X::fused(2.0f * d, s[j], f[j]); std::memcpy(D + j * N, &dy, sizeof(F)); }
    }
    __attribute__((noinline)) CLADON_ZMM void read_zmm(const Exponentials& q, const At& a, float scale, float* P, float* D) { read_impl<Zmm>(q, a, scale, P, D); }
    __attribute__((noinline)) CLADON_YMM void read_ymm(const Exponentials& q, const At& a, float scale, float* P, float* D) { read_impl<Ymm>(q, a, scale, P, D); }
    __attribute__((noinline)) static void read_base(const Exponentials& q, const At& a, float scale, float* P, float* D) { read_impl<Plain>(q, a, scale, P, D); }
    template<class X> CLADON_INLINE void read_for(const Exponentials& q, const At& a, float scale, float* P, float* D) {
        read_impl<X>(q, a, scale, P, D);
    }
    void read(const At& a, float scale, float* P, float* D) const { (zmm_cpu() ? read_zmm : ymm_cpu() ? read_ymm : read_base)(*this, a, scale, P, D); }
};

template<int D> inline constexpr int CURVES = D * (D + 1) / 2;
template<int D> inline constexpr int SUMS = 2 + D + CURVES<D>;                  // log ratio, exits, scores, curvature

template<int S> struct TreeEngine {
    using Table = Exponentials<S>;
    using At = typename Table::At;
    static constexpr int W = 16, L = S + 1, M = Table::M;                       // site patterns of a block; floats of a row and of a matrix
    static constexpr size_t MSG = (size_t)(S + 1) * W;                          // floats of a message
    static constexpr int PIECE = (1 << 17) / (2 * (int)MSG);

    // Subtree d hung from edge z: free lengths are its branch and the near and far part of z. a, b: what meets at the junction it leaves; the
    // edge that closes this gap has length `gap`. The way there: `len` steps (edge crossed, input that joins behind it) that follow the
    // input which stays at the junction.
    struct Move { int d, z, a, b, path, len; float t[3], gap; };
    // The subtrees around inner edge e, a0 a1 | b0 b1, arranged as a0 b0 | a1 b1 (which = 0), a0 b1 | a1 b0 (1) or as they are (2), with all five
    // lengths free: those of a0, a1, b0, b1 and of the inner branch.
    struct Interchange { int e, which; float t[5]; };
    static constexpr int PAIRS[3][4] = {{0, 2, 1, 3}, {0, 3, 1, 2}, {0, 1, 2, 3}};
    // Another version of a part of the tree. Inputs of a join are directed edges of the tree that lead into the part (>= 0) or earlier joins
    // (~index), each crossed at its own length; the last join closes the part. here: a vertex of the tree's own version.
    struct Patch {
        struct Join { int in[2]; float t[2]; };
        vector<Join> join;
        int here = -1;
    };
    // What to evaluate, by place in the lists, and the results; gap: moved subtrees whose gap length is evaluated along with their first move.
    struct Pass {
        vector<int> move, swap, gap;
        Array<Info<3>> m;
        Array<Info<5>> s;
        Array<Info<1>> g;
    };
    // The tree cut into pieces of consecutive edges in visiting order, small enough that the messages of a piece stay in the cache. An edge
    // whose upper end lies in a later piece has a slot, where its messages wait. Numbers are positions in visiting order.
    struct Place {
        int below[2] = {-1, -1};                      // the edges behind this one; -1 at a tip
        int above = -1, beside = -1;                  // the next edge towards edge 0 (E if that is edge 0 seen from its other end) and the third edge there
        int slot = -1, tip = -1;
    };
    // A directed edge that leads into an inner vertex: the taxon behind it or -1; else the two that lead into its near end; its branch.
    struct Input { int tip, from[2], branch; };
    struct Arena {                                    // phase-overlaid per-thread scratch (whole() and visit() share slab)
        AlignedArray<float> slab, site, sum;
        float *msg = nullptr, *ref = nullptr;
        float *in = nullptr, *out = nullptr, *over = nullptr, *wait = nullptr, *slope = nullptr, *joint = nullptr;
        vector<double> slope_sum, joint_sum;          // plain std::vector inside OpenMP loops (zero mmap_lock contention)
        static size_t align16(size_t n) { return (n + 15) & ~size_t(15); }
        void bind_whole(size_t n_in, size_t n_out, size_t n_over, size_t n_wait, size_t n_slope, size_t n_joint) {
            const size_t o_in = 0, o_out = o_in + align16(n_in), o_over = o_out + align16(n_out),
                         o_wait = o_over + align16(n_over), o_slope = o_wait + align16(n_wait),
                         o_joint = o_slope + align16(n_slope), tot = o_joint + align16(n_joint);
            slab.size(std::max<size_t>(16, tot));
            float* b = slab.get();
            in = b + o_in; out = b + o_out; over = b + o_over;
            wait = b + o_wait; slope = b + o_slope; joint = n_joint ? (b + o_joint) : nullptr;
            msg = ref = nullptr;
        }
        void bind_visit(size_t n_msg, size_t n_ref, float* shared = nullptr) {
            const size_t o_ref = shared ? 0 : align16(n_msg), tot = o_ref + align16(n_ref);
            slab.size(std::max<size_t>(16, tot));
            float* b = slab.get();
            msg = shared ? shared : (n_msg ? b : nullptr);
            ref = b + o_ref;
            in = out = over = wait = slope = joint = nullptr;
        }
        void release() {
            slab.clear(); site.clear(); sum.clear();
            slope_sum.clear(); slope_sum.shrink_to_fit();
            joint_sum.clear(); joint_sum.shrink_to_fit();
            msg = ref = in = out = over = wait = slope = joint = nullptr;
        }
    };

    // Capacity affects only materialization and traversal. Retain at least
    // as much as the interpolation table we already have to keep; on hosts
    // with a larger shared cache use that hardware capacity directly.
    size_t reusable() const {
#if defined(__linux__) && defined(_SC_LEVEL3_CACHE_SIZE)
        static const long bytes = sysconf(_SC_LEVEL3_CACHE_SIZE);
        if (bytes > 0) return std::max(table.table.room, (size_t)bytes / sizeof(float));
#endif
        return table.table.room;
    }

    const Data<S>& data;
    Graph g;
    vector<int> tu, tv;                               // topology the graph was built for
    vector<double> length;
    vector<int> order, slot;                          // visiting order of the directed edges; position of an edge
    vector<Place> place;                              // of every position; one more for edge 0 seen from its other end
    int slots = 0;
    size_t waiting = 0;                               // most messages that wait at a time on the way in
    vector<Input> input;                              // in visiting order
    vector<int> pos;                                  // where a directed edge stands among these

    Table table;
    vector<At> branch;                                // where the transitions of every branch are, [rate][position]
    AlignedArray<float> P;                            // and the matrices themselves
    double rates[RATES]{}, log_rates[RATES]{};
    float pi[S], rate[RATES], leave[(RATES + 1) * S]; // leave: exit rate of every state, by rate; then pi times exit rate at rate 1
    AlignedArray<float> flux;                         // rate * Q, by rate; then Q

    vector<int> site;                                 // pattern at every position; patterns that need the same rate categories are neighbours
    vector<float> count;                              // how often it occurs; 0 where the last block is not full
    Array<uint8_t> tips;                              // states by block and taxon
    vector<uint8_t> mask;                             // rate categories that carry posterior mass, by block
    vector<uint8_t> modal;                            // most probable rate category of every site pattern
    AlignedArray<float> weight;                       // posterior probability of every rate, [block][rate][site]
    double value = NAN;                               // the last log likelihood
    bool weighted = false;                            // does `weight` belong to the present tree?
    uint64_t sites_ver = 1, tree_ver = 0, post_ver = 0;
#ifdef CLADON_CUDA
    device::Device<S> gpu;
#endif

    Array<Move> move;
    Array<Interchange> swap;
    Array<array<int, 2>> steps;
    vector<Arena> arena;
    WorkSpace scratch;
    Array<double> all_slopes, eval_joint;     // hoisted L-BFGS buffers (zero per-call mmap churn)

    explicit TreeEngine(const Data<S>& d)
        : data(d), table(min_branch_len(d.m)), flux((RATES + 1) * M), site(d.p), tips((size_t)blocks() * d.n * W, S), mask(blocks(), (1 << RATES) - 1), modal(d.p, 0),
          weight((size_t)blocks() * RATES * W), arena(std::max(workers(), RATES)) {
        std::iota(site.begin(), site.end(), 0);
        place_sites();
    }
    void release_scratch() {
        for (Arena& w : arena) w.release();
        scratch.clear();
        all_slopes.clear(); all_slopes.shrink_to_fit();
        eval_joint.clear(); eval_joint.shrink_to_fit();
// Keep GPU 4-rate sweep cache warm across climb -> branch_supports!
    }
    int blocks() const { return (data.p + W - 1) / W; }
    float* post(int b) const { return weight.get() + (size_t)b * RATES * W; }

    // ---------------------------------------------------------------------------------------------
    // Sites
    // ---------------------------------------------------------------------------------------------
    void place_sites() {
        count.assign((size_t)blocks() * W, 0.0f);
        for (int c = 0; c < data.p; ++c) count[c] = (float)data.weight[site[c]];
#ifdef _OPENMP
        #pragma omp parallel for schedule(static)
#endif
        for (int b = 0; b < blocks(); ++b)
            for (int v = 0; v < data.n; ++v)
                for (int j = 0; j < W && b * W + j < data.p; ++j) tips[((size_t)b * data.n + v) * W + j] = std::min<uint8_t>(data.obs[(size_t)v * data.p + site[b * W + j]], S);
        ++sites_ver;
    }
    // N-independent per-site rate-skipping tolerance capped at FLT_EPSILON / max(1, M) for local candidate rearrangements only.
    float spare() const { return std::numeric_limits<float>::epsilon(); }
    // Finds the rate categories that every block needs for local NNI/SPR search (dividing slow-rate threshold by single-sub jump r_modal / r).
    void arrange() {
        const double least = (double)spare();
        const int nb = blocks();
        vector<uint8_t> need(data.p);                                           // by pattern
        vector<uint8_t> stay(nb, 0), sorted(nb, 0);
        for (int c = 0; c < data.p; ++c) {
            const int rm = (int)modal[site[c]];
            const double r_mod = std::max(rates[rm], 1e-4);
            int keep = 0;
            for (int r = 0; r < RATES; ++r) {
                const double r_eff = std::max(rates[r], 1e-4);
                const double jump = std::max(1.0, r_mod / r_eff);
                keep |= ((double)post(c / W)[r * W + c % W] > (least / jump)) << r;
            }
            if (!keep) keep = (1 << RATES) - 1;
            need[site[c]] = (uint8_t)keep;
            stay[c / W] |= (uint8_t)keep;
        }
        array<int, 1 << RATES> many{}, rank{}, from{};
        for (uint8_t y : need) ++many[y];
        std::iota(rank.begin(), rank.end(), 0);
        auto key = [](unsigned y) { return std::tuple(std::countr_zero(y), std::bit_width(y), y); };
        std::sort(rank.begin() + 1, rank.end(), [&](int a, int b) { return key(a) < key(b); });
        int at = 0, work[2] = {0, 0};
        for (int y : rank) if (many[y]) { from[y] = at; at += many[y]; for (int b = from[y] / W; b <= (at - 1) / W; ++b) sorted[b] |= (uint8_t)y; }
        for (int b = 0; b < nb; ++b) { work[0] += std::popcount((unsigned)stay[b]); work[1] += std::popcount((unsigned)sorted[b]); }
        if (work[1] > 0.9 * work[0]) { mask = std::move(stay); ++post_ver; return; }
        vector<int> was(data.p), next(data.p);                                   // position of every pattern; pattern at every new position
        for (int c = 0; c < data.p; ++c) was[site[c]] = c;
        for (int x = 0; x < data.p; ++x) next[from[need[x]]++] = x;
        const vector<float> old(weight.get(), weight.get() + (size_t)nb * RATES * W);
        for (int c = 0; c < data.p; ++c) for (int r = 0; r < RATES; ++r) post(c / W)[r * W + c % W] = old[((size_t)(was[next[c]] / W) * RATES + r) * W + was[next[c]] % W];
        site = std::move(next);
        mask = std::move(sorted);
        place_sites();
        ++post_ver;
    }

    // ---------------------------------------------------------------------------------------------
    // Tree and model
    // ---------------------------------------------------------------------------------------------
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

        place.assign(E + 1, {});
        for (int i = 0; i <= E; ++i) {
            const int d = order[i];
            if (g.src[d] < g.n) { place[i].tip = g.src[d]; continue; }
            const int a = slot[g.child[d][0] / 2], b = slot[g.child[d][1] / 2];
            place[i].below[0] = a; place[i].below[1] = b;
            place[a].above = place[b].above = i;
            place[a].beside = b; place[b].beside = a;
        }
        slots = 0;
        for (int i = 0; i + 1 < E; ++i) if (std::min(place[i].above, E - 1) / PIECE != i / PIECE) place[i].slot = slots++;
        waiting = 0;
        for (size_t i = 0, now = 0; i < (size_t)E; ++i) { now = place[i].tip >= 0 ? now + 1 : now - 1; waiting = std::max(waiting, now); }

        pos.assign(2 * E, -1);
        input.clear();
        for (int k = 0; k < 2 * E; ++k) {
            const int d = order[k];
            if (g.src[d ^ 1] < g.n) continue;
            pos[d] = (int)input.size();
            input.push_back({g.src[d] < g.n ? g.src[d] : -1, {-1, -1}, slot[d / 2]});
            if (g.src[d] >= g.n) for (int i = 0; i < 2; ++i) input.back().from[i] = pos[g.child[d][i]];
        }
    }
    At locate(double t, double log_t, int r) const { return table.at(rates[r] * t, log_t + log_rates[r]); }
    const float* matrix(int k, int r) const { return P.get() + ((size_t)r * g.E + k) * M; }


    void set(const Tree& t, const Model<S>& m) {
        const int E = (int)t.edges.size();
        bool same = (int)tu.size() == E, still = same;
        for (int e = 0; same && e < E; ++e) same = t.edges[e].u == tu[e] && t.edges[e].v == tv[e];
        for (int e = 0; still && e < E; ++e) still = length[e] == t.edges[e].length;
        for (int r = 0; still && r < RATES; ++r) still = rates[r] == m.rate[r];
        for (int s = 0; still && s < S; ++s) still = pi[s] == (float)m.pi[s];
        const bool other = table.reset(m.eig);
        if (!other && same && still) return;
        weighted = false;
        if (!same) {
            g.reset(t);
            set_order();
            tu.resize(E); tv.resize(E);
            for (int e = 0; e < E; ++e) { tu[e] = t.edges[e].u; tv[e] = t.edges[e].v; }
        }
        length.resize(E);
        for (int e = 0; e < E; ++e) length[e] = t.edges[e].length;
        for (int r = 0; r < RATES; ++r) { rates[r] = m.rate[r]; rate[r] = (float)rates[r]; log_rates[r] = std::log2(rates[r]); }
        std::fill_n(flux.get(), (RATES + 1) * M, 0.0f);
        for (int s = 0; s < S; ++s) {
            pi[s] = (float)m.pi[s];
            for (int r = 0; r <= RATES; ++r) {
                float* row = flux.get() + r * M + s * L;
                for (int j = 0; j < S; ++j) { row[j] = (float)((r < RATES ? rates[r] : 1.0) * m.Q[s * S + j]); row[S] += row[j]; }
                leave[r * S + s] = (float)(r < RATES ? -rates[r] * m.Q[s * S + s] : -m.pi[s] * m.Q[s * S + s]);
            }
        }
        branch.resize((size_t)E * RATES);
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if (E > 1024)
#endif
        for (int k = 0; k < E; ++k) { const double t = length[order[k] / 2], y = std::log2(t); for (int r = 0; r < RATES; ++r) branch[(size_t)r * E + k] = locate(t, y, r); }
        table.prepare(branch);
        // At already identifies a transition without approximation. Do not
        // duplicate a full transition bank that is too large for reuse.
        const size_t need = (size_t)E * RATES * M;
#ifdef CLADON_CUDA
        const bool retain = true;   // the device interface reads the complete bank
#else
        const bool retain = need <= reusable();
#endif
        if (retain) {
            P.size(need);
#ifdef _OPENMP
            #pragma omp parallel for schedule(static) if (E * S > 2000)
#endif
            for (int k = 0; k < E * RATES; ++k) table.read(branch[k], 1.0f, P.get() + (size_t)k * M, nullptr);
        } else {
            P.clear();
        }
        ++tree_ver;
    }

    // ---------------------------------------------------------------------------------------------
    // Lists of candidates
    // ---------------------------------------------------------------------------------------------
    void clear() { move.clear(); swap.clear(); steps.clear(); }

    // Appends the way from the junction that subtree d leaves to edge z, which is turned to point back there. Returns how many edges are
    // crossed: none if z is next to the junction or behind d.
    int way(int d, int& z, Array<array<int, 2>>& out, vector<int>& down) const {
        const int low = g.up[g.src[z]] / 2 == z / 2 && g.parent[g.src[z]] >= 0 ? g.src[z] : g.src[z ^ 1];      // the end that is farther from the root
        const size_t from = out.size();
        const auto [a, b] = g.child[d ^ 1];
        out.push_back({-1, -1});
        int x = g.src[d ^ 1], y = low;
        down.clear();
        auto climb = [&] { out.push_back({g.up[x], -1}); x = g.parent[x]; };
        while (g.level[x] > g.level[low]) climb();
        if (x == low) z = g.up[low] ^ 1;
        else {
            z = g.up[low];
            y = g.parent[low];
            while (g.level[x] > g.level[y]) climb();
            while (g.level[y] > g.level[x]) { down.push_back(g.up[y] ^ 1); y = g.parent[y]; }
            while (x != y) { climb(); down.push_back(g.up[y] ^ 1); y = g.parent[y]; }
        }
        for (size_t i = down.size(); i-- > 0;) out.push_back({down[i], -1});
        const int len = (int)(out.size() - from) - 1;
        if (len == 0 || out[from + 1][0] == (d ^ 1)) { out.resize(from); return 0; }
        auto third = [&](int e, int not_this) { const auto in = g.child[e]; return in[0] == not_this ? in[1] : in[0]; };
        out[from][0] = out[from + 1][0] == (a ^ 1) ? b : a;
        for (int i = 1; i < len; ++i) out[from + i][1] = third(out[from + i + 1][0], out[from + i][0]);
        out[from + len][1] = third(z ^ 1, out[from + len][0]);
        return len;
    }
    // Lists n regrafts; target(k): subtree and edge of the k-th, in ascending order of subtrees. The entries of a subtree come in an order in which
    // neighbours share most of their way. Leaves out edges next to the junction. Returns the k of every entry; lengths are not set.
    template<class Target> vector<int> list(int n, Target&& target) {
        vector<int> first;                                                      // of every subtree
        for (int k = 0; k < n; ++k) if (k == 0 || target(k)[0] != target(k - 1)[0]) first.push_back(k);
        const int subtrees = (int)first.size(), SPAN = 32, batches = (subtrees + SPAN - 1) / SPAN;
        first.push_back(n);
        struct Batch { Array<Move> move; Array<array<int, 2>> steps; vector<int> of; };
        vector<Batch> batch(batches);
#ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic, 1) if (n > 256)
#endif
        for (int c = 0; c < batches; ++c) {
            Array<array<int, 2>> way_to;
            vector<int> down, rank;
            Array<Move> own;
            for (int s = c * SPAN; s < std::min(subtrees, (c + 1) * SPAN); ++s) {
                way_to.clear(); own.clear(); rank.clear();
                for (int k = first[s]; k < first[s + 1]; ++k) {
                    auto [d, z] = target(k);
                    const auto [a, b] = g.child[d ^ 1];
                    const int path = (int)way_to.size(), len = way(d, z, way_to, down);
                    own.push_back({d, z, a, b, path, len, {}, 0.0f});
                    if (len) rank.push_back(k - first[s]);
                }
                std::sort(rank.begin(), rank.end(), [&](int x, int y) {
                    const auto p = way_to.begin() + own[x].path, q = way_to.begin() + own[y].path;
                    return std::lexicographical_compare(p, p + own[x].len + 1, q, q + own[y].len + 1);
                });
                for (int k : rank) {
                    batch[c].of.push_back(first[s] + k);
                    batch[c].move.push_back(own[k]);
                    batch[c].move.back().path = (int)batch[c].steps.size();
                    batch[c].steps.insert(batch[c].steps.end(), way_to.begin() + own[k].path, way_to.begin() + own[k].path + own[k].len + 1);
                }
            }
        }
        vector<int> of;
        size_t moves = move.size(), all = steps.size();
        for (const Batch& x : batch) { moves += x.move.size(); all += x.steps.size(); }
        move.reserve(moves); steps.reserve(all); of.reserve(moves);
        for (Batch& x : batch) {
            for (Move& y : x.move) { y.path += (int)steps.size(); move.push_back(y); }
            steps.insert(steps.end(), x.steps.begin(), x.steps.end());
            of.insert(of.end(), x.of.begin(), x.of.end());
            x = {};
        }
        return of;
    }

    // A stretch of a pass, small enough to share out. Entries: place in the list; steps of the way shared with the entry before; place among
    // the closed gaps or -1; is it the first of its subtree or edge? Its lengths on the grid: of a regraft the branch, the near and the far part of
    // the target and the gap; of an interchange all five.
    struct Entry { int id, out, share, gap; bool fresh; array<At, 5 * RATES> at; };
    struct Part {
        vector<Entry> move, swap;
        int gaps = 0, depth = 1;
        bool first = false;                                                     // at the present lengths?
        vector<int> g_out;
        const At& arm_at(const Entry& c, int slot_i, int r) const { return c.at[slot_i * RATES + r]; }
    };

    // Compile the union of all requested cuts into one directed evaluation
    // program. Non-terminal messages die after their last parent reads them;
    // keep the messages exposed to a trial until the entire pass has ended.
    // Calls outside a pass use the original, dense directed index.
    struct Instruction { Input read; int to; };
    struct Storage {
        vector<int> last, row, free, pos;
        vector<Input> live;
        vector<Instruction> code;
    } store;
    struct Cuts {
        TreeEngine& q;
        Storage& s;
        const int n;
        bool mapped = false;
        explicit Cuts(TreeEngine& engine) : q(engine), s(engine.store), n((int)q.input.size()) {
            s.last.assign(n, -1);
        }
        Cuts(const Cuts&) = delete;
        Cuts& operator=(const Cuts&) = delete;
        void hold(int d) { s.last[q.pos[d]] = n; }
        // A newly fitted length reads the two messages below this branch,
        // not the old result across it.
        void branch(int d) {
            hold(d);
            const auto& v = q.input[q.pos[d]];
            if (v.tip < 0) for (int k : v.from) s.last[k] = n;
        }
        void inner(int e, bool lengths = false) {
            hold(2 * e);
            for (int d : {2 * e, 2 * e + 1}) for (int z : q.g.child[d]) {
                if (lengths) branch(z); else hold(z);
            }
        }
        void prepare(const vector<Part>& parts) {
            for (const Part& p : parts) {
                for (const Entry& c : p.swap) inner(q.swap[c.id].e, !p.first);
                for (const Entry& c : p.move) {
                    const auto& m = q.move[c.id];
                    const auto* way = q.steps.data() + m.path;
                    hold(m.d); hold(m.a); hold(m.b);
                    if (!p.first) { branch(m.d); branch(way[0][0]); }
                    if (c.gap >= 0) for (int d : q.g.child[way[1][0] ^ 1]) hold(d);
                    for (int i = 1; i <= m.len; ++i) hold(way[i][1]);
                    branch(m.z);
                }
            }
            compile();
        }
        void compile() {
            // The canonical order is topological in both directions. A child
            // first reached in reverse order has just met its last consumer.
            for (int k = n; k-- > 0;) if (s.last[k] >= 0 && q.input[k].tip < 0)
                for (int c : q.input[k].from) if (s.last[c] < 0) s.last[c] = k;
            s.row.resize(n);
            s.pos.assign(q.pos.size(), -1);
            s.free.clear(); s.live.clear(); s.code.clear();
            for (int k = 0; k < n; ++k) if (s.last[k] >= 0) {
                Input v = q.input[k];
                int row;
                if (s.free.empty()) { row = (int)s.live.size(); s.live.push_back({}); }
                else { row = s.free.back(); s.free.pop_back(); }
                if (v.tip < 0) for (int& c : v.from) {
                    if (s.last[c] == k) s.free.push_back(s.row[c]);
                    c = s.row[c];
                }
                s.row[k] = row;
                if (s.last[k] == n) s.live[row] = v;
                s.code.push_back({v, row});
            }
            for (int d = 0; d < (int)q.pos.size(); ++d) {
                const int k = q.pos[d];
                if (k >= 0 && s.last[k] == n) s.pos[d] = s.row[k];
            }
            q.input.swap(s.live); q.pos.swap(s.pos); mapped = true;
        }
        ~Cuts() {
            if (mapped) { q.input.swap(s.live); q.pos.swap(s.pos); }
            s.code.clear();
        }
    };

    template<class X> struct Kernel {
        using F = typename X::F;
        using I = typename X::I;
        static constexpr int N = sizeof(F) / 4, H = W / N, SH = S * H;
        struct Msg { F f[SH]; I e[H]; };              // values; exponent of the power of two that the likelihood was multiplied by

        CLADON_INLINE F load(const float* p) { F x; std::memcpy(&x, p, sizeof x); return x; }
        // Force one broadcast before the explicit FMA. A scalar copy into an
        // aggregate vector can be lowered to a separate masked move per lane.
        template<bool Signed> CLADON_INLINE F coefficient(float x) {
            if constexpr (Signed) return F{} + x;
#if CLADON_X86 && defined(__GNUC__) && !defined(__clang__)
            if constexpr (std::is_same_v<X, Zmm>)
                return (F)__builtin_ia32_broadcastss512((__v4sf){x}, (__v16sf){}, (__mmask16)-1);
#endif
            return (F)(I{} + std::bit_cast<int32_t>(x));
        }
        // Hold one full row tile of site vectors across the contraction. Expanding
        // the output indices lets the compiler keep independent sums in registers;
        // the only loop carries the state index, in its original order.
        template<bool Signed, size_t... I>
        CLADON_INLINE void tile(F* __restrict y, const float* __restrict A, const F* __restrict x, std::index_sequence<I...>, const float* first = nullptr) {
            if (!first) first = A;
            F accum[sizeof...(I)];
            ((accum[I] = first[(I / H) * L] * x[I % H]), ...);
            for (int j = 1; j < S; ++j) {
                ((accum[I] = X::fused(coefficient<Signed>(A[(I / H) * L + j]), x[j * H + I % H], accum[I])), ...);
            }
            ((y[I] = accum[I]), ...);
        }
#if CLADON_X86
        template<bool Signed> __attribute__((noinline)) CLADON_ZMM void large_zmm(F* __restrict y, const float* __restrict A, const F* __restrict x) {
            // Canonicalize signed products in packed rows rather than with a
            // scalar addition in each iteration. The first column is still used
            // verbatim, including possible negative zero.
            if constexpr (Signed) {
                alignas(64) float c[M];
                for (int i = 0; i < M; i += N) {
                    F v; std::memcpy(&v, A + i, sizeof v);
                    v += F{};
                    std::memcpy(c + i, &v, sizeof v);
                }
                tile<false>(y, c, x, std::make_index_sequence<S>{}, A);
            } else tile<false>(y, A, x, std::make_index_sequence<S>{});
        }
        template<bool Signed> __attribute__((noinline)) CLADON_YMM void large_ymm(F* __restrict y, const float* __restrict A, const F* __restrict x) {
            // Two vectors per row; a five-row tile leaves room for a pair of inputs and coefficients.
            constexpr int rows = 5;
            for (int i = 0; i < S; i += rows)
                tile<Signed>(y + i * H, A + i * L, x, std::make_index_sequence<rows * H>{});
        }
#endif
        template<bool Signed = false>
        CLADON_INLINE void multiply(F* __restrict y, const float* __restrict A, const F* __restrict x) {
#if CLADON_X86
            if constexpr (S == 20 && std::is_same_v<X, Zmm>) return large_zmm<Signed>(y, A, x);
            if constexpr (S == 20 && std::is_same_v<X, Ymm>) return large_ymm<Signed>(y, A, x);
            if constexpr (S == 4 && !std::is_same_v<X, Plain>) return tile<Signed>(y, A, x, std::make_index_sequence<SH>{});
#endif
            constexpr int B = S == 4 ? 4 : H == 1 ? 20 : 5;
            for (int i = 0; i < S; i += B) {
                F s[B][H];
                for (int b = 0; b < B; ++b) for (int h = 0; h < H; ++h) s[b][h] = A[(i + b) * L] * x[h];
                for (int j = 1; j < S; ++j) for (int b = 0; b < B; ++b) { const F c = F{} + A[(i + b) * L + j]; for (int h = 0; h < H; ++h) s[b][h] = X::fused(c, x[j * H + h], s[b][h]); }
                for (int b = 0; b < B; ++b) for (int h = 0; h < H; ++h) y[(i + b) * H + h] = s[b][h];
            }
        }
        CLADON_INLINE void states(const TreeEngine& q, int v, int start, I* st) {
            const uint8_t* o = q.tips.data() + (size_t)start * q.data.n + (size_t)v * W;
            int32_t x[W];
            for (int j = 0; j < W; ++j) x[j] = o[j];
            std::memcpy(st, x, sizeof x);
        }
        // Columns of A chosen by the observed state of each site.
        CLADON_INLINE void pick(F* __restrict y, const float* __restrict A, const I* st) {
#if defined(__GNUC__) && !defined(__clang__)
            for (int i = 0; i < S; ++i) {
                const float* row = A + i * L;
                if constexpr (S == 4) { const F t = load(row); for (int h = 0; h < H; ++h) y[i * H + h] = __builtin_shuffle(t, st[h]); }
                else if constexpr (N == 16) { const F t = load(row), u = load(row + 16); for (int h = 0; h < H; ++h) y[i * H + h] = __builtin_shuffle(t, u, st[h]); }
                else {
                    const F t = load(row), u = load(row + 8), v = load(row + 16);
                    for (int h = 0; h < H; ++h) y[i * H + h] = st[h] < 16 ? __builtin_shuffle(t, u, st[h]) : __builtin_shuffle(v, st[h]);
                }
            }
#else
            int32_t x[W]; float o[S * W];
            std::memcpy(x, st, sizeof x);
            for (int i = 0; i < S; ++i) for (int j = 0; j < W; ++j) o[i * W + j] = A[i * L + x[j]];
            std::memcpy(y, o, sizeof o);
#endif
        }
        // For nonnegative int lanes, XOR is zero iff the codes are identical.
        // Subtracting one makes just those lanes negative.
        CLADON_INLINE I same_code(const I& x, int s) { return ((x ^ s) - 1) >> 31; }
        // What a taxon says about each state: 1 for the one observed, or for all.
        CLADON_INLINE void certain(F* y, const I* st) {
            const F one = F{} + 1.0f;
            for (int s = 0; s < S; ++s) for (int h = 0; h < H; ++h) y[s * H + h] = (F)((I)one & (same_code(st[h], s) | same_code(st[h], S)));
        }
        CLADON_INLINE void times(F* y, const F* a, const F* b) { for (int s = 0; s < SH; ++s) y[s] = a[s] * b[s]; }
        CLADON_INLINE void normalize(F* f, I* e) {
            for (int h = 0; h < H; ++h) {
                F top = f[h];
                for (int s = 1; s < S; ++s) top = top > f[s * H + h] ? top : f[s * H + h];
                const I k = (I{} + 0x7f000000) - ((I)top & (I{} + 0x7f800000));
                for (int s = 0; s < S; ++s) f[s * H + h] *= (F)k;
                e[h] += (k >> 23) - 127;
            }
        }
        // Keep predicates as lane masks until use, including when the outer
        // translation unit is compiled for a machine without wide vectors.
        template<bool Strict = true>
        CLADON_INLINE I greater(const F& a, const F& b) {
#if CLADON_X86 && defined(__GNUC__) && !defined(__clang__)
            constexpr int predicate = Strict ? _CMP_GT_OQ : _CMP_GE_OQ;
            if constexpr (std::is_same_v<X, Zmm>) {
                const __mmask16 m = __builtin_ia32_cmpps512_mask((__v16sf)a, (__v16sf)b, predicate, (__mmask16)-1, _MM_FROUND_CUR_DIRECTION);
                return (I)__builtin_ia32_cvtmask2d512(m);
            }
            if constexpr (std::is_same_v<X, Ymm>) return (I)__builtin_ia32_cmpps256((__v8sf)a, (__v8sf)b, predicate);
#endif
            if constexpr (Strict) return a > b; else return a >= b;
        }
        // An inactive lane is exactly +0, even for NaN or infinite unselected data.
        // Vector bit selection avoids per-lane branching in wide score reductions.
        CLADON_INLINE F selected(const I& mask, const F& v) { return (F)(mask & (I)v); }
        CLADON_INLINE F choose(const I& mask, const F& a, const F& b) { return (F)((mask & (I)a) | (~mask & (I)b)); }
        CLADON_INLINE F quotient(const I& mask, const F& a, const F& b) {
            return selected(mask, a) / choose(mask, b, F{} + 1.0f);
        }
        CLADON_INLINE void split(F& x, I& e) {                                    // exact subnormal pre-scale + isfinite guard (Fix 2)
            const F fmin = F{} + std::numeric_limits<float>::min();
            const I sub = greater(x, F{}) & greater(fmin, x);
            const F xs = x * choose(sub, F{} + 16777216.0f, F{} + 1.0f);
            e += sub & (I{} - 24);
            const I finite = ~same_code((I)xs & (I{} + 0x7f800000), 0x7f800000);
            const I keep = greater<false>(xs, fmin) & finite;
            e += (((I)xs >> 23) - 127) & keep;
            x = choose(finite, (F)((((I)xs & (I{} + 0x007fffff)) | (I{} + 0x3f800000)) & keep), xs);
        }
        CLADON_INLINE F two_pow(const I& e0) {                                    // returns 0.0f for e0 < -126 (Fix 1)
            // Exponent -127 encodes positive zero. Clamping to [-127,120]
            // therefore also handles every underflow, without a second mask.
            const I low = I{} - 127, high = I{} + 120;
            const I e = e0 > low ? (e0 < high ? e0 : high) : low;
            return (F)((e + 127) << 23);
        }
        CLADON_INLINE F log_of(const F& x0) {                                     // const-ref (Fix 7); positive finite fast path
            const F least = F{} + std::numeric_limits<float>::min(), most = F{} + std::numeric_limits<float>::max();
            F x = x0 > least ? x0 : least;
            x = x < most ? x : most;
            const I ix = (I)x, e = (ix - 0x3f3504f3) >> 23;
            const F m = (F)(ix - (e << 23)) - 1.0f, z = m * m, k = __builtin_convertvector(e, F);
            F p = F{} + 7.0376836292e-2f;
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 8
#endif
            for (float c : {-1.1514610310e-1f, 1.1676998740e-1f, -1.2420140846e-1f, 1.4249322787e-1f, -1.6668057665e-1f, 2.0000714765e-1f, -2.4999993993e-1f, 3.3333331174e-1f}) p = X::fused(p, m, F{} + c);
            return ((p * m * z - 2.12194440e-4f * k) - 0.5f * z) + m + 0.693359375f * k;
        }
        CLADON_INLINE float total(const F* v) {                                   // over the lanes, in one order for both widths
            Floats t;
            if constexpr (N == 16) { Floats z[2]; std::memcpy(z, v, sizeof z); t = z[0] + z[1]; }
            else t = v[0] + v[1];
            typedef float Quad __attribute__((vector_size(16)));
            Quad z[2]; std::memcpy(z, &t, sizeof z);
            const Quad y = z[0] + z[1];
            return (y[0] + y[1]) + (y[2] + y[3]);
        }
        // sum[h] += w a b over the states
        CLADON_INLINE void dot(F* sum, const float* w, const F* a, const F* b) { for (int s = 0; s < S; ++s) for (int h = 0; h < H; ++h) sum[h] = X::fused(w[s] * a[s * H + h], b[s * H + h], sum[h]); }
        CLADON_INLINE void put(F* o, const F* a) { std::memcpy((void*)o, a, sizeof(F) * SH); }

        // -----------------------------------------------------------------------------------------
        // Decode at the consumer using exactly the same interpolator and
        // operands as the materialized bank. Storage only, never a score test.
        CLADON_INLINE const float* fixed(const TreeEngine& q, int i, int r, float* scratch) {
            if (q.P.get()) return q.matrix(i, r);
            Table::template read_for<X>(q.table, q.branch[(size_t)r * q.g.E + i], 1.0f, scratch, nullptr);
            return scratch;
        }

        // The whole tree: inward messages piece by piece, then back out with the slope of every branch
        // -----------------------------------------------------------------------------------------
        CLADON_INLINE void tip_message(const TreeEngine& q, int v, const float* A, int start, Msg& o) {
            I st[H];
            states(q, v, start, st);
            pick(o.f, A, st);
            for (int h = 0; h < H; ++h) o.e[h] = I{};
            normalize(o.f, o.e);
        }
        CLADON_INLINE void inner_message(const Msg& a, const Msg& b, const float* A, Msg& o) {
            F x[SH]; I e[H];
            times(x, a.f, b.f);
            for (int h = 0; h < H; ++h) e[h] = a.e[h] + b.e[h];
            multiply(o.f, A, x);
            normalize(o.f, e);
            for (int h = 0; h < H; ++h) o.e[h] = e[h];
        }
        // Likelihood of every site under rate r and the exponent of the power of two it was multiplied by. Messages stay on a stack in the
        // first-level cache; those that wait for a later piece are copied.
        CLADON_INLINE void up(const TreeEngine& q, Msg* f, Msg* wait, int r, int start, float* like, int32_t* shift) {
            alignas(64) float buf[M];
            const int E = q.g.E;
            int top = 0;
            for (int i = 0; i < E; ++i) {
                const Place& y = q.place[i];
                const float* A = fixed(q, i, r, buf);
                if (y.tip >= 0) tip_message(q, y.tip, A, start, f[top++]);
                else { top -= 2; inner_message(f[top], f[top + 1], A, f[top]); ++top; }
                if (y.slot >= 0) wait[y.slot] = f[top - 1];
            }
            const Msg& last = f[top - 1];
            F x[SH], sum[H]{}; I e[H];
            for (int h = 0; h < H; ++h) e[h] = last.e[h];
            if (top == 1) { I st[H]; states(q, q.place[E].tip, start, st); certain(x, st); }
            else { times(x, f[0].f, f[1].f); for (int h = 0; h < H; ++h) e[h] += f[0].e[h] + f[1].e[h]; }
            dot(sum, q.pi, last.f, x);
            std::memcpy(like, sum, sizeof sum);
            std::memcpy(shift, e, sizeof e);
        }
        // Posterior probability of every rate; returns the block's log likelihood and which rates have more than `spare` anywhere.
        CLADON_INLINE double combine(TreeEngine& q, int start, const float* like, const int32_t* shift, float spare, int& active) {
            F v[RATES][H], sum[H]{};
            I e[RATES][H], low[H];
            std::memcpy(v, like, sizeof v);
            std::memcpy(e, shift, sizeof e);
            const I far = I{} + std::numeric_limits<int32_t>::max() / 2;
            for (int h = 0; h < H; ++h) low[h] = far;
            for (int r = 0; r < RATES; ++r) for (int h = 0; h < H; ++h) { const I live = greater(v[r][h], F{}), x = (live & e[r][h]) | (~live & far); low[h] = low[h] < x ? low[h] : x; }
            for (int r = 0; r < RATES; ++r) for (int h = 0; h < H; ++h) { v[r][h] = selected(greater(v[r][h], F{}), v[r][h] * two_pow(low[h] - e[r][h])); sum[h] += v[r][h]; }
            F top[H]{}, count[H], value[H];
            I best[H]{};
            std::memcpy(count, q.count.data() + start, sizeof count);
            active = 0;
            for (int r = 0; r < RATES; ++r) {
                I any{};
                for (int h = 0; h < H; ++h) {
                    const I more = greater(v[r][h], top[h]);
                    top[h] = choose(more, v[r][h], top[h]);
                    best[h] = (more & (I{} + r)) | (~more & best[h]);
                    v[r][h] = quotient(greater(sum[h], F{}), v[r][h], sum[h]);
                    any |= greater(v[r][h], F{} + spare) & greater(count[h], F{});
                }
                int32_t some = 0;
                for (int j = 0; j < N; ++j) some |= any[j];
                active |= (some != 0) << r;
            }
            std::memcpy(q.post(start / W), v, sizeof v);
            for (int h = 0; h < H; ++h) value[h] = log_of(sum[h] * (1.0f / RATES));
            float x[W], alive[W]; int32_t k[W], b[W];
            std::memcpy(x, value, sizeof x); std::memcpy(k, low, sizeof k); std::memcpy(b, best, sizeof b); std::memcpy(alive, sum, sizeof alive);
            double ll = 0.0;
            for (int j = 0; j < W && start + j < q.data.p; ++j) {
                q.modal[q.site[start + j]] = (uint8_t)b[j];
                ll += (double)q.count[start + j] * (alive[j] > 0.0f ? (double)x[j] - (double)k[j] * 0.693147180559945309417 : -INFINITY);
            }
            return ll;
        }
        CLADON_INLINE const Msg& inward(const TreeEngine& q, const Msg* in, const Msg* wait, int from, int i) {
            const int slot = q.place[i].slot;
            return slot < 0 ? in[i - from] : wait[slot];
        }
        // d log L / dT and the mean exit rate for every edge at rate r; joint: also the expected products of the likelihoods of the states at
        // both ends of every edge, S x S for each.
        CLADON_INLINE void down(const TreeEngine& q, Arena& w, Msg* wait, int r, int start, float* slope, float* joint) {
            alignas(64) float buf[M];
            const int E = q.g.E, last = (E - 1) / PIECE * PIECE;
            const float *Q = q.flux.get() + RATES * M, *leave = q.leave + RATES * S;
            Msg *in = reinterpret_cast<Msg*>(w.in), *out = reinterpret_cast<Msg*>(w.out);
            F* over = reinterpret_cast<F*>(w.over);                         // by slot: the likelihood of everything beyond the edge at its upper end
            F post[H], count[H], beyond[SH], y[SH];
            std::memcpy(post, q.post(start / W) + r * W, sizeof post);
            std::memcpy(count, q.count.data() + start, sizeof count);
            for (int h = 0; h < H; ++h) post[h] *= count[h];
            for (int from = last; from >= 0; from -= PIECE) {
                for (int i = from; i < std::min(from + PIECE, E); ++i) {
                    const Place& x = q.place[i];
                    if (x.slot >= 0) continue;
                    const float* A = fixed(q, i, r, buf);
                    if (x.tip >= 0) tip_message(q, x.tip, A, start, in[i - from]);
                    else inner_message(inward(q, in, wait, from, x.below[0]), inward(q, in, wait, from, x.below[1]), A, in[i - from]);
                }
                const F* top = inward(q, in, wait, from == last ? from : E - 1, E - 1).f;                       // read only in the last piece
                auto hand_over = [&](int c, const F* above) __attribute__((always_inline)) { if (c >= 0 && q.place[c].slot >= 0) times(over + (size_t)q.place[c].slot * SH, above, inward(q, in, wait, from, q.place[c].beside).f); };
                if (from == last) for (int c : q.place[E].below) hand_over(c, top);
                for (int i = std::min(from + PIECE, E) - 1; i >= from; --i) {
                    const Place& x = q.place[i];
                    const Msg& own = inward(q, in, wait, from, i);
                    I st[H]{};
                    if (i == E - 1) {
                        if (q.place[E].tip >= 0) { states(q, q.place[E].tip, start, st); certain(beyond, st); }
                        else times(beyond, inward(q, in, wait, from, q.place[E].below[0]).f, inward(q, in, wait, from, q.place[E].below[1]).f);
                    }
                    else if (x.slot >= 0) put(beyond, over + (size_t)x.slot * SH);
                    else times(beyond, x.above == E ? top : out[x.above - from].f, inward(q, in, wait, from, x.beside).f);
                    if (x.tip >= 0) { alignas(64) float D[M]; Table::template read_for<X>(q.table, q.branch[(size_t)r * E + i], 1.0f, nullptr, D); states(q, x.tip, start, st); pick(y, D, st); for (int h = 0; h < H; ++h) { const F sc = two_pow(own.e[h]); for (int s = 0; s < S; ++s) y[s * H + h] *= sc; } }
                    else {
                        multiply<true>(y, Q, own.f);
                        Msg& o = out[i - from];
                        multiply(o.f, fixed(q, i, r, buf), beyond);
                        for (int h = 0; h < H; ++h) o.e[h] = I{};
                        normalize(o.f, o.e);
                        for (int c : x.below) hand_over(c, o.f);
                    }
                    F all[H]{}, change[H]{}, go[H]{};
                    dot(all, q.pi, own.f, beyond); dot(go, leave, own.f, beyond); dot(change, q.pi, y, beyond);
                    F k[H];
                    for (int h = 0; h < H; ++h) { k[h] = quotient(greater(all[h], F{}), post[h], all[h]); change[h] *= k[h]; go[h] *= k[h]; }
                    slope[2 * i] = total(change);
                    slope[2 * i + 1] = total(go);
                    if (!joint) continue;
                    F below[SH];
                    if (x.tip >= 0) { certain(below, st); for (int h = 0; h < H; ++h) k[h] *= two_pow(own.e[h]); }
                    else {
                        const Msg &a = inward(q, in, wait, from, x.below[0]), &b = inward(q, in, wait, from, x.below[1]);
                        times(below, a.f, b.f);
                        for (int h = 0; h < H; ++h) k[h] *= two_pow(own.e[h] - a.e[h] - b.e[h]);
                    }
                    for (int s = 0; s < S; ++s) for (int j = 0; j < S; ++j) {
                        F v[H];
                        for (int h = 0; h < H; ++h) v[h] = k[h] * beyond[s * H + h] * below[j * H + h];
                        joint[(size_t)i * S * S + s * S + j] = total(v);
                    }
                }
            }
        }

        // -----------------------------------------------------------------------------------------
        // Rearrangements
        // -----------------------------------------------------------------------------------------
        // All messages of rate r that lead into inner vertices, with the scale of everything behind them.
        CLADON_INLINE void sweep(const TreeEngine& q, Msg* a, int r, int start) {
            alignas(64) float buf[M];
            if (!q.store.code.empty()) {
                for (const auto& i : q.store.code) {
                    const auto& v = i.read;
                    const float* A = fixed(q, v.branch, r, buf);
                    if (v.tip >= 0) tip_message(q, v.tip, A, start, a[i.to]);
                    else inner_message(a[v.from[0]], a[v.from[1]], A, a[i.to]);
                }
                return;
            }
            for (size_t k = 0; k < q.input.size(); ++k) {
                const Input& v = q.input[k];
                const float* A = fixed(q, v.branch, r, buf);
                if (v.tip >= 0) tip_message(q, v.tip, A, start, a[k]);
                else inner_message(a[v.from[0]], a[v.from[1]], A, a[k]);
            }
        }
        // What is behind input k, crossed over a branch with the transitions A; dy: derivative by its length, if wanted (A is followed by its own).
        CLADON_INLINE void cross(const TreeEngine& q, const Msg* a, int k, const float* A, int start, F* y, F* dy, I* e) {
            const Input& v = q.input[k];
            if (v.tip >= 0) {
                I st[H];
                states(q, v.tip, start, st);
                pick(y, A, st);
                if (dy) pick(dy, A + M, st);
                for (int h = 0; h < H; ++h) e[h] = I{};
            } else {
                F x[SH];
                times(x, a[v.from[0]].f, a[v.from[1]].f);
                multiply(y, A, x);
                if (dy) multiply<true>(dy, A + M, x);
                for (int h = 0; h < H; ++h) e[h] = a[v.from[0]].e[h] + a[v.from[1]].e[h];
            }
        }
        // The posterior of the rate over the likelihood of the tree, where three messages meet, as mantissa and exponent.
        CLADON_INLINE void share_of(const TreeEngine& q, const Msg& a, const Msg& b, const Msg& c, const F* post, F* inv, I* base) {
            F whole[H]{}, ab[SH];
            times(ab, a.f, b.f);
            dot(whole, q.pi, ab, c.f);
            for (int h = 0; h < H; ++h) {
                const I alive = greater(whole[h], F{}) & greater(post[h], F{});
                inv[h] = quotient(alive, post[h], whole[h]);
                base[h] = a.e[h] + b.e[h] + c.e[h];
                split(inv[h], base[h]);
            }
        }

        // FIRST: branch and gap at the present lengths, the target split in the middle.
        template<bool FIRST, bool SLOPES>
        CLADON_INLINE void regrafts(const TreeEngine& q, const Part& part, const Msg* a, Msg* ref, int r, int start, const F* post, F* site, F* gap_site) {
            constexpr int V = SLOPES ? 5 : 1;
            const float *Q = q.flux.get() + r * M, *pi = q.pi, *leave = q.leave + r * S;
            F g0[SH]{}, dg0[SH]{}, inv[H]{};
            I base[H]{}, own[H]{};                                                   // exponents: of the tree; of the moved subtree
            float last_t0 = -1.0f;
            alignas(64) float A[2 * M];
            for (size_t k = 0; k < part.move.size(); ++k) {
                const Entry& c = part.move[k];
                const Move& m = q.move[c.id];
                const auto* way = q.steps.data() + m.path;
                if (c.fresh) {
                    const Msg& D = a[q.pos[m.d]];
                    share_of(q, D, a[q.pos[m.a]], a[q.pos[m.b]], post, inv, base);
                    last_t0 = -1.0f;
                    if (FIRST) {
                        for (int s = 0; s < S; ++s) for (int h = 0; h < H; ++h) g0[s * H + h] = pi[s] * D.f[s * H + h];
                        if (SLOPES) { multiply<true>(dg0, Q, D.f); for (int s = 0; s < S; ++s) for (int h = 0; h < H; ++h) dg0[s * H + h] *= pi[s]; }
                        for (int h = 0; h < H; ++h) own[h] = D.e[h];
                    }
                }
                if (!FIRST && m.t[0] != last_t0) {
                    F y[SH], dy[SH];
                    Table::template read_for<X>(q.table, part.arm_at(c, 0, r), q.rate[r], A, SLOPES ? A + M : nullptr);
                    cross(q, a, q.pos[m.d], A, start, y, SLOPES ? dy : nullptr, own);
                    for (int s = 0; s < S; ++s) for (int h = 0; h < H; ++h) { g0[s * H + h] = pi[s] * y[s * H + h]; if (SLOPES) dg0[s * H + h] = pi[s] * dy[s * H + h]; }
                    last_t0 = m.t[0];
                }
                if (!c.share) {                                                      // leave the junction across the closed gap
                    Msg& o = ref[0];
                    const bool open = SLOPES && c.gap >= 0;
                    const Msg& stays = a[q.pos[way[0][0]]];
                    F dy[SH];
                    if (FIRST) {                                                     // its branch goes on at the length of the next one
                        multiply(o.f, fixed(q, q.slot[way[1][0] / 2], r, A), stays.f);
                        for (int h = 0; h < H; ++h) o.e[h] = stays.e[h];
                        if (open) multiply<true>(dy, Q, o.f);
                    } else {
                        Table::template read_for<X>(q.table, part.arm_at(c, 3, r), q.rate[r], A, open ? A + M : nullptr);
                        cross(q, a, q.pos[way[0][0]], A, start, o.f, open ? dy : nullptr, o.e);
                    }
                    if (open) {                                                      // the tree without the subtree, by the length of the gap
                        const auto far = q.g.child[way[1][0] ^ 1];
                        const Msg &A = a[q.pos[far[0]]], &B = a[q.pos[far[1]]];
                        F ab[SH], rest[H]{}, slope[H]{}, margin[H]{}, go[H]{};
                        times(ab, A.f, B.f);
                        dot(rest, pi, ab, o.f); dot(slope, pi, ab, dy);
                        for (int s = 0; s < S; ++s) for (int h = 0; h < H; ++h) { go[h] = X::fused(leave[s] * pi[s] * ab[s * H + h], o.f[s * H + h], go[h]); margin[h] += g0[s * H + h]; }
                        F* w = gap_site + c.gap * 3 * H;
                        for (int h = 0; h < H; ++h) {
                            const F f = inv[h] * margin[h] * two_pow(base[h] - own[h] - o.e[h] - A.e[h] - B.e[h]);
                            w[h] = X::fused(f, rest[h], w[h]); w[H + h] = X::fused(f, go[h], w[H + h]); w[2 * H + h] = X::fused(f, slope[h], w[2 * H + h]);
                        }
                    }
                    const Msg& side = a[q.pos[way[1][1]]];
                    times(o.f, o.f, side.f);
                    for (int h = 0; h < H; ++h) o.e[h] += side.e[h];
                    normalize(o.f, o.e);
                }
                for (int i = std::max(1, c.share); i < m.len; ++i) {
                    Msg& o = ref[i];
                    const Msg& side = a[q.pos[way[i + 1][1]]];
                    multiply(o.f, fixed(q, q.slot[way[i + 1][0] / 2], r, A), ref[i - 1].f);
                    times(o.f, o.f, side.f);
                    for (int h = 0; h < H; ++h) o.e[h] = ref[i - 1].e[h] + side.e[h];
                    normalize(o.f, o.e);
                }
                const Msg& here = ref[m.len - 1];
                F near[SH], dnear[SH], far[SH], dfar[SH];
                I ez[H];
                Table::template read_for<X>(q.table, part.arm_at(c, 1, r), q.rate[r], A, SLOPES ? A + M : nullptr);
                multiply(near, A, here.f);
                if (SLOPES) multiply<true>(dnear, A + M, here.f);
                if (!FIRST && m.t[2] != m.t[1]) Table::template read_for<X>(q.table, part.arm_at(c, 2, r), q.rate[r], A, SLOPES ? A + M : nullptr);
                cross(q, a, q.pos[m.z], A, start, far, SLOPES ? dfar : nullptr, ez);
                F v[5][H]{};
                for (int s = 0; s < S; ++s) for (int h = 0; h < H; ++h) {
                    const int i = s * H + h;
                    const F y = g0[i] * far[i];
                    v[0][h] = X::fused(y, near[i], v[0][h]);
                    if (SLOPES) {
                        v[1][h] = X::fused(leave[s] * y, near[i], v[1][h]);
                        v[2][h] = X::fused(dg0[i] * near[i], far[i], v[2][h]);
                        v[3][h] = X::fused(y, dnear[i], v[3][h]);
                        v[4][h] = X::fused(g0[i] * near[i], dfar[i], v[4][h]);
                    }
                }
                F* o = site + k * V * H;
                for (int h = 0; h < H; ++h) {
                    const F w = inv[h] * two_pow(base[h] - own[h] - here.e[h] - ez[h]);
                    for (int i = 0; i < V; ++i) o[i * H + h] = X::fused(v[i][h], w, o[i * H + h]);
                }
            }
        }

        template<bool FIRST, bool SLOPES>
        CLADON_INLINE void interchanges(const TreeEngine& q, const Part& part, const Msg* a, int r, int start, const F* post, F* site) {
            constexpr int V = SLOPES ? 7 : 1;
            const float *Q = q.flux.get() + r * M, *pi = q.pi, *leave = q.leave + r * S;
            F arm[4][SH]{}, darm[4][SH]{}, inv[H]{};
            I base[H]{};
            for (size_t k = 0; k < part.swap.size(); ++k) {
                const Entry& c = part.swap[k];
                const Interchange& m = q.swap[c.id];
                const auto x = q.g.child[2 * m.e], y = q.g.child[2 * m.e + 1];
                const int in[4] = {q.pos[x[0]], q.pos[x[1]], q.pos[y[0]], q.pos[y[1]]};
                if (c.fresh) {
                    share_of(q, a[q.pos[2 * m.e]], a[in[2]], a[in[3]], post, inv, base);
                    if (FIRST) for (int i = 0; i < 4; ++i) { put(arm[i], a[in[i]].f); if (SLOPES) multiply<true>(darm[i], Q, arm[i]); }
                }
                I e[H];
                for (int h = 0; h < H; ++h) e[h] = base[h];
                alignas(64) float Pbuf[2 * M];
                for (int i = 0; i < 4; ++i) {
                    if (FIRST) { for (int h = 0; h < H; ++h) e[h] -= a[in[i]].e[h]; continue; }
                    I z[H];
                    Table::template read_for<X>(q.table, part.arm_at(c, i, r), q.rate[r], Pbuf, SLOPES ? Pbuf + M : nullptr);
                    cross(q, a, in[i], Pbuf, start, arm[i], SLOPES ? darm[i] : nullptr, z);
                    for (int h = 0; h < H; ++h) e[h] -= z[h];
                }
                const int* o = PAIRS[m.which];
                const F *A = arm[o[0]], *B = arm[o[1]], *C = arm[o[2]], *D = arm[o[3]];
                if (!FIRST) Table::template read_for<X>(q.table, part.arm_at(c, 4, r), q.rate[r], Pbuf, nullptr);
                const float* P = FIRST ? fixed(q, q.slot[m.e], r, Pbuf) : Pbuf;
                F left[SH], right[SH], over[SH], back[SH], dover[SH];
                times(left, A, B);
                times(right, C, D);
                multiply(over, P, right);
                if (SLOPES) { multiply<true>(dover, Q, over); multiply(back, P, left); }
                F v[7][H]{};
                for (int s = 0; s < S; ++s) for (int h = 0; h < H; ++h) {
                    const int i = s * H + h;
                    const F u = pi[s] * over[i];
                    v[0][h] = X::fused(left[i], u, v[0][h]);
                    if (SLOPES) {
                        const F z = pi[s] * back[i];
                        v[1][h] = X::fused(leave[s] * left[i], u, v[1][h]);
                        v[2 + o[0]][h] = X::fused(darm[o[0]][i] * B[i], u, v[2 + o[0]][h]);
                        v[2 + o[1]][h] = X::fused(A[i] * darm[o[1]][i], u, v[2 + o[1]][h]);
                        v[2 + o[2]][h] = X::fused(darm[o[2]][i] * D[i], z, v[2 + o[2]][h]);
                        v[2 + o[3]][h] = X::fused(C[i] * darm[o[3]][i], z, v[2 + o[3]][h]);
                        v[6][h] = X::fused(pi[s] * left[i], dover[i], v[6][h]);
                    }
                }
                F* to = site + k * V * H;
                for (int h = 0; h < H; ++h) {
                    const F w = inv[h] * two_pow(e[h]);
                    for (int i = 0; i < V; ++i) to[i * H + h] = X::fused(v[i][h], w, to[i * H + h]);
                }
            }
        }
        // The likelihood with another version of a part of the tree. at: transitions of the joins, [join][input][rate].
        CLADON_INLINE void patch(const TreeEngine& q, const Patch& x, const At* at, const Msg* a, Msg* join, int r, int start, const F* post, F* site) {
            const auto& at_v = q.g.leaving[x.here];
            F inv[H], side[2][SH], other[H]{}; I base[H], e[2][H];
            share_of(q, a[q.pos[at_v[0] ^ 1]], a[q.pos[at_v[1] ^ 1]], a[q.pos[at_v[2] ^ 1]], post, inv, base);
            for (size_t j = 0; j < x.join.size(); ++j) {
                for (int i = 0; i < 2; ++i) {
                    const int in = x.join[j].in[i];
                    alignas(64) float A[M];
                    Table::template read_for<X>(q.table, at[(2 * j + i) * RATES + r], 0.0f, A, nullptr);
                    if (in >= 0) { cross(q, a, q.pos[in], A, start, side[i], nullptr, e[i]); continue; }
                    multiply(side[i], A, join[~in].f);
                    for (int h = 0; h < H; ++h) e[i][h] = join[~in].e[h];
                }
                times(join[j].f, side[0], side[1]);
                for (int h = 0; h < H; ++h) join[j].e[h] = e[0][h] + e[1][h];
                if (j + 1 < x.join.size()) normalize(join[j].f, join[j].e);
            }
            const Msg& last = join[x.join.size() - 1];
            for (int s = 0; s < S; ++s) for (int h = 0; h < H; ++h) other[h] = X::fused(F{} + q.pi[s], last.f[s * H + h], other[h]);
            for (int h = 0; h < H; ++h) site[h] = X::fused(other[h], inv[h] * two_pow(base[h] - last.e[h]), site[h]);
        }
        // The likelihood and its slope at length zero of inner edge e.
        CLADON_INLINE void bare(const TreeEngine& q, int e, const Msg* a, int r, const F* post, F* site) {
            const auto x = q.g.child[2 * e], y = q.g.child[2 * e + 1];
            const Msg &A = a[q.pos[x[0]]], &B = a[q.pos[x[1]]], &C = a[q.pos[y[0]]], &D = a[q.pos[y[1]]];
            F inv[H], near[SH], far[SH], dy[SH], same[H]{}, slope[H]{}; I base[H];
            share_of(q, a[q.pos[2 * e]], C, D, post, inv, base);
            times(near, A.f, B.f);
            times(far, C.f, D.f);
            multiply<true>(dy, q.flux.get() + r * M, near);
            dot(same, q.pi, near, far); dot(slope, q.pi, dy, far);
            for (int h = 0; h < H; ++h) {
                const F w = inv[h] * two_pow(base[h] - A.e[h] - B.e[h] - C.e[h] - D.e[h]);
                site[h] = X::fused(same[h], w, site[h]); site[H + h] = X::fused(slope[h], w, site[H + h]);
            }
        }

        // Site ratios and their derivatives -> sums over the sites of the block (exact NaN / -INFINITY propagation, Fix 3).
        template<int D> CLADON_INLINE void close(const F* v, const F* count, float* sum, size_t n) {
            for (size_t k = 0; k < n; ++k, v += (D + 2) * H, sum += SUMS<D>) {
                F y[SUMS<D>][H];
                bool has_nan = false, has_zero = false;
                for (int h = 0; h < H; ++h) {
                    const F vh = v[h], w = count[h];
                    const I pos = greater(vh, F{}), act = greater(w, F{});
                    const F x = log_of(vh), u = quotient(pos, F{} + 1.0f, vh);
                    F s[D];
                    int o = 0;
                    y[o++][h] = selected(act, w * x);
                    y[o++][h] = selected(act, w * (v[H + h] * u));
                    for (int i = 0; i < D; ++i) { s[i] = v[(i + 2) * H + h] * u; y[o++][h] = selected(act, w * s[i]); }
                    for (int i = 0; i < D; ++i) for (int f = 0; f <= i; ++f) y[o++][h] = selected(act, w * s[i] * s[f]);
                    // Fast lane check: branchless bit-OR over active lanes where !(vh > 0) (catches both 0.0 and NaN)
                    const I bad = act & ~pos;
                    int32_t any_bad = 0;
                    for (int j = 0; j < N; ++j) any_bad |= bad[j];
                    if (any_bad) {
                        for (int j = 0; j < N; ++j) if (w[j] > 0.0f) {
                            if (std::isnan(vh[j])) has_nan = true;
                            else if (!(vh[j] > 0.0f)) has_zero = true;
                        }
                    }
                }
                for (int i = 0; i < SUMS<D>; ++i) sum[i] = total(y[i]);
                if (has_nan) sum[0] = std::numeric_limits<float>::quiet_NaN();
                else if (has_zero) sum[0] = -std::numeric_limits<float>::infinity();
            }
        }
        // The candidates of one part of the lists at one rate; site: their ratios so far.
        template<bool FIRST, bool SLOPES>
        CLADON_INLINE void part(const TreeEngine& q, const Part& x, int r, int start, const Msg* a, Msg* ref, float* site) {
            constexpr int VM = SLOPES ? 5 : 1, VS = SLOPES ? 7 : 1;
            const F* post = reinterpret_cast<const F*>(q.post(start / W) + r * W);
            regrafts<FIRST, SLOPES>(q, x, a, ref, r, start, post, reinterpret_cast<F*>(site), reinterpret_cast<F*>(site + (x.move.size() * VM + x.swap.size() * VS) * W));
            interchanges<FIRST, SLOPES>(q, x, a, r, start, post, reinterpret_cast<F*>(site + x.move.size() * VM * W));
        }
        CLADON_INLINE void finish(const TreeEngine& q, const Part& x, int start, const float* site, float* sum) {
            F count[H];
            std::memcpy(count, q.count.data() + start, sizeof count);
            const size_t nm = x.move.size(), ns = x.swap.size();
            close<3>(reinterpret_cast<const F*>(site), count, sum, nm);
            close<5>(reinterpret_cast<const F*>(site + nm * 5 * W), count, sum + nm * SUMS<3>, ns);
            close<1>(reinterpret_cast<const F*>(site + (nm * 5 + ns * 7) * W), count, sum + nm * SUMS<3> + ns * SUMS<5>, x.gaps);
        }
        // Logarithms of n rows of W ratios, in place (exact NaN / -INFINITY propagation, Fix 3).
        CLADON_INLINE void logs(float* site, size_t n) {
            for (F *x = reinterpret_cast<F*>(site), *end = x + n * H; x < end; ++x) {
                const F v = *x;
                F lv = log_of(v);
                const I bad = ~greater(v, F{});
                int32_t any_bad = 0;
                for (int j = 0; j < N; ++j) any_bad |= bad[j];
                if (any_bad) {
                    for (int j = 0; j < N; ++j) {
                        if (std::isnan(v[j])) lv[j] = std::numeric_limits<float>::quiet_NaN();
                        else if (!(v[j] > 0.0f)) lv[j] = -std::numeric_limits<float>::infinity();
                    }
                }
                *x = lv;
            }
        }
    };

#define CLADON_KERNELS(TAG, ATTR, X) \
    ATTR void sweep_##TAG(const TreeEngine& q, float* a, int r, int start) { Kernel<X>::sweep(q, reinterpret_cast<typename Kernel<X>::Msg*>(a), r, start); } \
    template<bool FIRST, bool SLOPES> ATTR void part_##TAG(const TreeEngine& q, const Part& x, int r, int start, const float* a, float* ref, float* site) { \
        using Msg = typename Kernel<X>::Msg; Kernel<X>::template part<FIRST, SLOPES>(q, x, r, start, reinterpret_cast<const Msg*>(a), reinterpret_cast<Msg*>(ref), site); } \
    ATTR void finish_##TAG(const TreeEngine& q, const Part& x, int start, const float* site, float* sum) { Kernel<X>::finish(q, x, start, site, sum); } \
    ATTR void logs_##TAG(float* site, size_t n) { Kernel<X>::logs(site, n); } \
    ATTR void patch_##TAG(const TreeEngine& q, const Patch& x, const At* at, const float* a, float* ref, int r, int start, float* site) { \
        using Msg = typename Kernel<X>::Msg; using F = typename X::F; \
        Kernel<X>::patch(q, x, at, reinterpret_cast<const Msg*>(a), reinterpret_cast<Msg*>(ref), r, start, reinterpret_cast<const F*>(q.post(start / W) + r * W), reinterpret_cast<F*>(site)); } \
    ATTR void bare_##TAG(const TreeEngine& q, int e, const float* a, int r, int start, float* site) { \
        using F = typename X::F; Kernel<X>::bare(q, e, reinterpret_cast<const typename Kernel<X>::Msg*>(a), r, reinterpret_cast<const F*>(q.post(start / W) + r * W), reinterpret_cast<F*>(site)); } \
    ATTR void up_##TAG(const TreeEngine& q, float* stack, float* wait, int r, int start, float* like, int32_t* shift) { \
        using Msg = typename Kernel<X>::Msg; Kernel<X>::up(q, reinterpret_cast<Msg*>(stack), reinterpret_cast<Msg*>(wait), r, start, like, shift); } \
    ATTR double combine_##TAG(TreeEngine& q, int start, const float* like, const int32_t* shift, float spare, int& active) { return Kernel<X>::combine(q, start, like, shift, spare, active); } \
    ATTR void down_##TAG(const TreeEngine& q, Arena& w, float* wait, int r, int start, float* slope, float* joint) { Kernel<X>::down(q, w, reinterpret_cast<typename Kernel<X>::Msg*>(wait), r, start, slope, joint); }
    CLADON_KERNELS(zmm, CLADON_ZMM, Zmm)
    CLADON_KERNELS(ymm, CLADON_YMM, Ymm)
    CLADON_KERNELS(base, static, Plain)
#undef CLADON_KERNELS
#define CLADON_PICK(NAME, ...) (zmm_cpu() ? NAME##_zmm __VA_ARGS__ : ymm_cpu() ? NAME##_ymm __VA_ARGS__ : NAME##_base __VA_ARGS__)

    // ---------------------------------------------------------------------------------------------
    // Whole alignment, whole tree. slopes: d log L / dT and exit rate summed over sites, [position][rate][2]; joint: [position][rate][S x S].
    // ---------------------------------------------------------------------------------------------
    double whole(Array<double>* slopes, Array<double>* joint) {
        const auto combine = CLADON_PICK(combine);
#ifdef CLADON_CUDA
        value = gpu.run_whole(*this, workers(), slopes, joint, combine);
        weighted = true;
        ++post_ver;
        return value;
#endif
        const int nb = blocks(), nw = workers(), E = g.E;
        const auto up = CLADON_PICK(up);
        const auto down = CLADON_PICK(down);
        // Compute every forward message. After normalization a rate whose
        // posterior is exactly zero on every observed site contributes an
        // identically zero derivative, so its reverse pass is unnecessary.
        const float least = 0.0f;
        const size_t held = (size_t)slots * MSG;
        vector<double> part(nb, 0.0);
        if (slopes) slopes->assign((size_t)E * RATES * 2, 0.0);
        if (joint) joint->assign((size_t)E * RATES * S * S, 0.0);
        auto ready = [&](Arena& w, size_t n_wait, size_t copies = 1) {
            w.bind_whole(
                std::max<size_t>(PIECE, waiting + 1) * MSG,
                (size_t)std::min(E, PIECE) * MSG,
                (size_t)slots * S * W + 1,
                n_wait,
                copies * (size_t)E * 2,
                joint ? copies * (size_t)E * S * S : 0
            );
        };
        auto add = [&](int r, const Arena& w, auto& s_sum, auto* j_sum, size_t k0 = 0) {
            for (int i = 0; i < E; ++i) for (int k = 0; k < 2; ++k) s_sum[((size_t)i * RATES + r) * 2 + k] += w.slope[2 * (i + k0) + k];
            if (joint) for (int i = 0; i < E; ++i) for (int k = 0; k < S * S; ++k) (*j_sum)[((size_t)i * RATES + r) * S * S + k] += w.joint[(i + k0) * S * S + k];
        };
        // Activity is read only from this evaluation, never from the candidate mask.
        if (nb >= 4 * nw || nw == 1 || nb > 128) {
            const int span = (nb + 127) / 128, tasks = (nb + span - 1) / span;
#ifdef _OPENMP
            #pragma omp parallel
#endif
            {
                Arena& w = arena[worker()];
                // With one block per span there is exactly one float for
                // each (edge, rate, statistic). The reference's double
                // subtotal just widens it. Store each rate directly in the
                // overlaid scratch instead, widening in the ordered merge.
                const bool single = span == 1;
                ready(w, held * RATES + 1, single && slopes ? RATES : 1);
                float like[RATES * W]; int32_t shift[RATES * W];
                auto &s_sum = w.slope_sum, &j_sum = w.joint_sum;
                s_sum.resize(slopes && !single ? slopes->size() : 0);
                j_sum.resize(joint && !single ? joint->size() : 0);
#ifdef _OPENMP
                #pragma omp for schedule(dynamic, 1) ordered
#endif
                for (int c = 0; c < tasks; ++c) {
                    int used = 0;
                    std::fill(s_sum.begin(), s_sum.end(), 0.0);
                    std::fill(j_sum.begin(), j_sum.end(), 0.0);
                    for (int b = c * span; b < std::min(nb, (c + 1) * span); ++b) {
                        for (int r = 0; r < RATES; ++r) up(*this, w.in, w.wait + r * held, r, b * W, like + r * W, shift + r * W);
                        int active = 0;
                        part[b] = combine(*this, b * W, like, shift, least, active);
                        if (slopes) for (int r = 0; r < RATES; ++r) if ((active >> r) & 1) {
                            const size_t at = single ? (size_t)r * E : 0;
                            down(*this, w, w.wait + r * held, r, b * W, w.slope + at * 2, joint ? w.joint + at * S * S : nullptr);
                            if (single) used |= 1 << r;
                            else add(r, w, s_sum, &j_sum);
                        }
                    }
#ifdef _OPENMP
                    #pragma omp ordered
#endif
                    {
                        for (int r = 0; r < RATES; ++r) if ((used >> r) & 1) add(r, w, *slopes, joint, (size_t)r * E);
                        for (size_t k = 0; k < s_sum.size(); ++k) (*slopes)[k] += s_sum[k];
                        for (size_t k = 0; k < j_sum.size(); ++k) (*joint)[k] += j_sum[k];
                    }
                }
            }
        } else {
            float* const wait = scratch.begin<float>((size_t)nb * RATES * held + 1);
            vector<float> like((size_t)nb * RATES * W);
            vector<int32_t> shift((size_t)nb * RATES * W);
            vector<int> active(nb, 0);
#ifdef _OPENMP
            #pragma omp parallel
#endif
            {
                Arena& w = arena[worker()];
                ready(w, 0);
#ifdef _OPENMP
                #pragma omp for schedule(dynamic, 1)
#endif
                for (int u = 0; u < nb * RATES; ++u) up(*this, w.in, wait + (size_t)u * held, u % RATES, u / RATES * W, like.data() + (size_t)u * W, shift.data() + (size_t)u * W);
#ifdef _OPENMP
                #pragma omp for schedule(static)
#endif
                for (int b = 0; b < nb; ++b) part[b] = combine(*this, b * W, like.data() + (size_t)b * RATES * W, shift.data() + (size_t)b * RATES * W, least, active[b]);
                if (slopes) {
#ifdef _OPENMP
                    #pragma omp for schedule(dynamic, 1) ordered
#endif
                    for (int u = 0; u < nb * RATES; ++u) {
                        if ((active[u / RATES] >> (u % RATES)) & 1) {
                            down(*this, w, wait + (size_t)u * held, u % RATES, u / RATES * W, w.slope, w.joint);
#ifdef _OPENMP
                            #pragma omp ordered
#endif
                            add(u % RATES, w, *slopes, joint);
                        }
                    }
                }
            }
        }
        value = std::accumulate(part.begin(), part.end(), 0.0);
        weighted = true;
        ++post_ver;
        return value;
    }
    // log L(tree); from here on the engine knows which rate categories every block needs for local candidate screening.
    double posterior() {
        if (!weighted) whole(nullptr, nullptr);
        arrange();
        return value;
    }
    // log L(tree) and the statistics that branch lengths and rate shape are fitted with; with `all` also those for the exchangeabilities.
    double eval(const Tree& t, const Model<S>& m, Stats<S>& z, bool all) {
        set(t, m);
        Array<double>& slopes = all_slopes;
        z.ll = whole(&slopes, all ? &eval_joint : nullptr);
        const int E = g.E;
        if (all) {
            z.accumulate(t, m, eval_joint, slot.data());
            return z.ll;
        }
        z.branch.resize(E);
        for (int e = 0; e < E; ++e) for (int r = 0; r < RATES; ++r) {
            const double T = length[e] * rates[r];
            const double* s = slopes.data() + ((size_t)slot[e] * RATES + r) * 2;
            auto& y = z.branch[e][r];
            y.haz = T * s[1];
            y.num = y.haz + T * s[0];
        }
        return z.ll;
    }

    // ---------------------------------------------------------------------------------------------
    // Whole alignment, many candidates (Fix 4/11: all_rates=true for fuse() & slopes_at_zero(); Fix 8a: bounded msg slabs!)
    // ---------------------------------------------------------------------------------------------
    struct Load { size_t values, sums; };
    template<class Rate, class Done, class Add> void visit(const vector<Load>& load, size_t room, const Rate& rate, const Done& done, const Add& add, bool all_rates = false) {
        const int nb = blocks(), nw = workers(), np = (int)load.size();
        const auto sweep = CLADON_PICK(sweep);
        vector<size_t> value_at(np + 1, 0), sum_at(np + 1, 0);
        size_t most = 0;
        for (int i = 0; i < np; ++i) {
            value_at[i + 1] = value_at[i] + load[i].values;
            sum_at[i + 1] = sum_at[i] + load[i].sums;
            most = std::max(most, load[i].values);
        }
        auto bmask = [&](int b) -> unsigned { return all_rates ? ((1u << RATES) - 1u) : (unsigned)mask[b]; };
        auto needs = [&](int b, int r) { return (bmask(b) >> r) & 1u; };
        auto rates_of = [&](int b) { return std::popcount(bmask(b)); };
        auto one = [&](int i, int b, int r, const Arena& from, Arena& w, float* values) {
            if (r == std::countr_zero(bmask(b))) std::memset(values, 0, load[i].values * sizeof(float));
            rate(i, b, r, from.msg, w.ref, values);
        };
        const size_t msg_floats = input.size() * MSG, ref_floats = room * MSG;
        // Every block with a single rate finishes each part immediately.
        // Only a mixture has to retain all its parts between successive
        // sweeps. Index this workspace by the smaller of the number of
        // mixtures and the number of simultaneous workers, not by every
        // worker that has ever received a mixture.
        vector<int> mixture(nb, -1);
        int mixed = 0;
        for (int b = 0; b < nb; ++b) if (rates_of(b) > 1) mixture[b] = mixed++;
        const size_t stride = value_at[np] + W;
        const size_t pool = std::min(mixed, nw) * stride;
        float* mixtures = nullptr;
        auto block = [&](int b, Arena& w, float* sum) {
            const int last = std::bit_width(bmask(b)) - 1;
            const bool alone = mixture[b] < 0;
            const int slot = mixed < nw ? mixture[b] : worker();
            float* const base = alone ? w.site.get() : mixtures + slot * stride;
            for (int r = 0; r <= last; ++r) if (needs(b, r)) {
                sweep(*this, w.msg, r, b * W);
                for (int i = 0; i < np; ++i) {
                    float* values = base + (alone ? 0 : value_at[i]);
                    one(i, b, r, w, w, values);
                    if (r == last) done(i, b, values, sum + sum_at[i]);
                }
            }
        };
        // Independent blocks keep their own windows. Sharing a wave among
        // the workers exposes one task per part, so use that schedule only
        // if it exposes more concurrent work, or the private windows and
        // their partial mixtures would exceed the shared cache footprint.
        const int parallel = std::min(nb, nw);
        if (nw == 1 || (parallel >= std::min(np, nw) && parallel * msg_floats + pool <= reusable())) {
            float* const windows = scratch.begin<float>(parallel * msg_floats + pool + W);
            mixtures = windows + parallel * msg_floats;
#ifdef _OPENMP
            #pragma omp parallel num_threads(parallel)
#endif
            {
                Arena& w = arena[worker()];
                w.bind_visit(msg_floats, ref_floats, windows + worker() * msg_floats);
                w.site.size(most + W);
                w.sum.size(sum_at[np] + 1);
#ifdef _OPENMP
                #pragma omp for schedule(dynamic, 1) ordered
#endif
                for (int b = 0; b < nb; ++b) {
                    block(b, w, w.sum.get());
#ifdef _OPENMP
                    #pragma omp ordered
#endif
                    if (sum_at[np]) for (int i = 0; i < np; ++i) add(i, w.sum.get() + sum_at[i]);
                }
            }
            return;
        }
        // A message belongs to one (block, rate). Process successive blocks
        // in waves that fit the sweep buffers. Each part owns its outputs and
        // consumes all its blocks in order; no whole-pass value or sum tensor.
        const int slots = std::max(RATES, (int)std::min<size_t>(nw, reusable() / std::max<size_t>(1, msg_floats)));
        float* const windows = scratch.begin<float>(slots * msg_floats + W);
        size_t max_sums = 0;
        for (const Load& v : load) max_sums = std::max(max_sums, v.sums);
#ifdef _OPENMP
        #pragma omp parallel
#endif
        {
            Arena& w = arena[worker()];
#ifdef _OPENMP
            #pragma omp for schedule(static)
#endif
            for (int t = 0; t < (int)arena.size(); ++t)
                arena[t].bind_visit(0, ref_floats, t < slots ? windows + t * msg_floats : nullptr);
            w.site.size(most + W);
            w.sum.size(max_sums + 1);
            vector<array<int, 2>> rows;
            vector<int> start;
            for (int left = 0, right; left < nb; left = right) {
                rows.clear();
                start.clear();
                for (right = left; right < nb && (int)rows.size() + rates_of(right) <= slots; ++right) {
                    start.push_back((int)rows.size());
                    for (int r = 0; r < RATES; ++r) if (needs(right, r)) rows.push_back({right, r});
                }
                start.push_back((int)rows.size());
#ifdef _OPENMP
                #pragma omp for schedule(static, 1)
#endif
                for (int u = 0; u < (int)rows.size(); ++u)
                    sweep(*this, arena[u].msg, rows[u][1], rows[u][0] * W);
#ifdef _OPENMP
                #pragma omp for schedule(dynamic, 1)
#endif
                for (int i = 0; i < np; ++i) {
                    for (int b = left; b < right; ++b) {
                        for (int j = start[b - left]; j < start[b + 1 - left]; ++j)
                            one(i, b, rows[j][1], arena[j], w, w.site.get());
                        done(i, b, w.site.get(), w.sum.get());
                        if (load[i].sums) add(i, w.sum.get());
                    }
                }
            }
        }
    }

    // Cuts a stretch of a pass into parts, deduplicates exact continuous candidate lengths per part, and materializes exact arm matrices (Fix 5).
    struct Stretch { size_t move[2], swap[2]; };
    void plan(vector<Part>& out, const Pass& p, const Stretch& x, bool first) {
        struct Group { int at; bool swap; int from, to; };
        vector<Group> group;
        for (size_t k = x.move[0]; k < x.move[1]; ++k) {
            const int d = move[p.move[k]].d;
            if (k == x.move[0] || d != move[p.move[k - 1]].d) group.push_back({slot[d / 2] * 2 + (d & 1), false, (int)k, 0});
            group.back().to = (int)k + 1;
        }
        for (size_t k = x.swap[0]; k < x.swap[1]; ++k) {
            const int e = swap[p.swap[k]].e;
            if (k == x.swap[0] || e != swap[p.swap[k - 1]].e) group.push_back({slot[e] * 2, true, (int)k, 0});
            group.back().to = (int)k + 1;
        }
        std::sort(group.begin(), group.end(), [](const Group& a, const Group& b) { return std::tie(a.at, a.swap) < std::tie(b.at, b.swap); });
        const int nw = workers(), n = (int)(x.move[1] - x.move[0] + x.swap[1] - x.swap[0]);
        const int want = blocks() >= 4 * nw || nw == 1 ? 256 : std::clamp(n / (4 * nw) + 1, 16, 256);
        vector<size_t> cut{0};
        for (size_t i = 0, size = 0; i < group.size(); ++i) if ((size += group[i].to - group[i].from) >= (size_t)want || i + 1 == group.size()) { cut.push_back(i + 1); size = 0; }
        const size_t base = out.size();
        out.resize(base + cut.size() - 1);
        vector<vector<uint8_t>> part_nodes(out.size() - base);
#ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic, 1) if (n > 256)
#endif
        for (size_t c = base; c < out.size(); ++c) {
            Part& y = out[c];
            y.first = first;
            for (size_t i = cut[c - base]; i < cut[c - base + 1]; ++i)
                for (int k = group[i].from; k < group[i].to; ++k) (group[i].swap ? y.swap : y.move).push_back({(group[i].swap ? p.swap : p.move)[k], k, 0, -1, k == group[i].from, {}});
            auto& seen = part_nodes[c - base];
            seen.assign(table.nodes, 0);
            auto fill_slot = [&](Entry& v, int slot_i, double t) {
                const double lt = t > 0.0 ? std::log2(t) : -1e30;
                for (int r = 0; r < RATES; ++r) {
                    const At a = locate(t, lt, r);
                    v.at[slot_i * RATES + r] = a;
                    seen[a.node] = 1;
                }
            };
            for (size_t k = 0; k < y.move.size(); ++k) {
                Entry& v = y.move[k];
                const Move& m = move[v.id];
                const auto* way = steps.data() + m.path;
                y.depth = std::max(y.depth, m.len);
                if (v.fresh) {
                    const auto at = std::lower_bound(p.gap.begin(), p.gap.end(), m.d);
                    if (at != p.gap.end() && *at == m.d) { v.gap = y.gaps++; y.g_out.push_back((int)(at - p.gap.begin())); }
                } else {
                    const Move& before = move[y.move[k - 1].id];
                    const auto* other = steps.data() + before.path;
                    if (way[0] == other[0]) while (v.share < std::min(m.len, before.len) && way[1 + v.share] == other[1 + v.share]) ++v.share;
                }
                if (first) {
                    fill_slot(v, 1, 0.5 * length[m.z / 2]);
                    for (int r = 0; r < RATES; ++r) v.at[2 * RATES + r] = v.at[1 * RATES + r];
                } else {
                    for (int i = 0; i < 3; ++i) fill_slot(v, i, (double)m.t[i]);
                    fill_slot(v, 3, (double)m.gap);
                }
            }
            if (!first) for (Entry& v : y.swap) for (int i = 0; i < 5; ++i) fill_slot(v, i, (double)swap[v.id].t[i]);
        }
        // Prepare any missing exponential table nodes once across all parts (0 bytes of materialized arm caches!)
        vector<At> need_nodes;
        for (int node = 0; node < table.nodes; ++node) {
            if (table.made[node]) continue;
            for (const auto& sn : part_nodes) if (sn[node]) { need_nodes.push_back({node, 0.0f}); break; }
        }
        table.prepare(need_nodes);
    }

    // Value, gradient and curvature of log L(candidate) - log L(tree) for the listed regrafts and interchanges, and of the trees without the moved
    // subtree as functions of the gap length.
    void run(Pass& now, Pass& later) {
        const auto part_now = CLADON_PICK(part, <true, true>), part_later = CLADON_PICK(part, <false, true>);
        const auto finish = CLADON_PICK(finish);
        Pass* list[2] = {&now, &later};
        size_t moved[2]{}, swapped[2]{};
        for (Pass* x : list) {
            if (!std::is_sorted(x->move.begin(), x->move.end(), [&](int a, int b) { return move[a].d < move[b].d; }) || !std::is_sorted(x->gap.begin(), x->gap.end()))
                throw std::invalid_argument("TreeEngine: regrafts out of order");
            x->m.assign(x->move.size(), {}); x->s.assign(x->swap.size(), {}); x->g.assign(x->gap.size(), {});
        }
        while (true) {
            size_t room = 2 * (size_t)g.E;
            vector<Part> parts;
            size_t border = 0;
            for (int i = 0; i < 2; ++i) {
                const Pass& x = *list[i];
                size_t to = std::min(x.move.size(), moved[i] + room), s = std::min(x.swap.size(), swapped[i] + room - std::min(room, to - moved[i]));
                while (to > moved[i] && to < x.move.size() && move[x.move[to]].d == move[x.move[to - 1]].d) ++to;
                while (s > swapped[i] && s < x.swap.size() && swap[x.swap[s]].e == swap[x.swap[s - 1]].e) ++s;
                room -= std::min(room, to - moved[i] + s - swapped[i]);
                if (i == 1) border = parts.size();
                plan(parts, x, {{moved[i], to}, {swapped[i], s}}, i == 0);
                moved[i] = to; swapped[i] = s;
            }
            if (parts.empty()) return;
#ifdef CLADON_CUDA
            gpu.run_parts(*this, parts, border, list);
            continue;
#endif
            vector<Load> load;
            size_t depth = 1;
            for (const Part& x : parts) {
                load.push_back({(x.move.size() * 5 + x.swap.size() * 7 + x.gaps * 3) * W, x.move.size() * SUMS<3> + x.swap.size() * SUMS<5> + x.gaps * SUMS<1>});
                depth = std::max<size_t>(depth, x.depth);
            }
            Cuts cuts(*this); cuts.prepare(parts);
            visit(load, depth,
                [&](int i, int b, int r, const float* msg, float* ref, float* values) { (parts[i].first ? part_now : part_later)(*this, parts[i], r, b * W, msg, ref, values); },
                [&](int i, int b, const float* values, float* sum) { finish(*this, parts[i], b * W, values, sum); },
                [&](int i, const float* sum) {
                    Pass& x = *list[(size_t)i >= border];
                    for (const Entry& y : parts[i].move) take(sum, x.m[y.out]);
                    for (const Entry& y : parts[i].swap) take(sum, x.s[y.out]);
                    for (int k : parts[i].g_out) take(sum, x.g[k]);
                });
        }
    }
    void run(Pass& x, bool first) { Pass none; if (first) run(x, none); else run(none, x); }
    template<int D> static void take(const float*& sum, Info<D>& z) {
        z.ll += *sum++;
        z.out += *sum++;
        for (int i = 0; i < D; ++i) z.g[i] += *sum++;
        for (int i = 0; i < D; ++i) for (int f = 0; f <= i; ++f) z.h[i][f] += *sum++;
    }
    template<int D> static void take_f64(const double*& sum, Info<D>& z) {
        z.ll += *sum++;
        z.out += *sum++;
        for (int i = 0; i < D; ++i) z.g[i] += *sum++;
        for (int i = 0; i < D; ++i) for (int f = 0; f <= i; ++f) z.h[i][f] += *sum++;
    }

    // Site values of a block to rows over all patterns.
    void spread(int b, const float* values, float* row) const { for (int j = 0; j < W && b * W + j < data.p; ++j) row[site[b * W + j]] = values[j]; }

    // log(likelihood of the candidate / likelihood of the tree) at every site pattern, one row each: the interchanges, the regrafts.
    void sites(const Pass& x, float* row) {
        const auto part_at = CLADON_PICK(part, <false, false>);
        const auto logs = CLADON_PICK(logs);
        vector<Part> parts;
        plan(parts, x, {{0, x.move.size()}, {0, x.swap.size()}}, false);
#ifdef CLADON_CUDA
        gpu.run_sites(*this, parts, x, row);
        return;
#endif
        vector<Load> load;
        size_t depth = 1;
        for (const Part& y : parts) { load.push_back({(y.move.size() + y.swap.size()) * W, 0}); depth = std::max<size_t>(depth, y.depth); }
        Cuts cuts(*this); cuts.prepare(parts);
        visit(load, depth,
            [&](int i, int b, int r, const float* msg, float* ref, float* values) { part_at(*this, parts[i], r, b * W, msg, ref, values); },
            [&](int i, int b, float* values, float*) {
                logs(values, parts[i].move.size() + parts[i].swap.size());
                for (const Entry& y : parts[i].move) { spread(b, values, row + (x.swap.size() + y.out) * data.p); values += W; }
                for (const Entry& y : parts[i].swap) { spread(b, values, row + (size_t)y.out * data.p); values += W; }
            }, [](int, const float*) {});
    }

    // d log L / dt at every site pattern for each of the listed inner edges, if that edge had no length: one row each (Fix 11: all 4 rates!).
    void slopes_at_zero(const vector<int>& edges, float* row) {
#ifdef CLADON_CUDA
        gpu.run_slopes_at_zero(*this, edges, row);
        return;
#endif
        const auto bare = CLADON_PICK(bare);
        constexpr size_t GROUP = 64;
        const vector<Load> load((edges.size() + GROUP - 1) / GROUP, {GROUP * 2 * W, 0});
        auto to = [&](int i) { return std::min(edges.size(), (i + 1) * GROUP); };
        Cuts cuts(*this);
        for (int e : edges) cuts.inner(e);
        cuts.compile();
        visit(load, 1,
            [&](int i, int b, int r, const float* msg, float*, float* values) { for (size_t k = i * GROUP; k < to(i); ++k, values += 2 * W) bare(*this, edges[k], msg, r, b * W, values); },
            [&](int i, int b, float* values, float*) {
                for (size_t k = i * GROUP; k < to(i); ++k, values += 2 * W) {
                    for (int j = 0; j < W; ++j) values[j] = values[j] > 0.0f ? values[W + j] / values[j] : values[W + j] > 0.0f ? 1e20f : values[W + j] < 0.0f ? -1e20f : 0.0f;
                    spread(b, values, row + k * data.p);
                }
            }, [](int, const float*) {}, /*all_rates=*/true);
    }

    // log L(tree with one part replaced) - log L(tree) for every patch (Fix 4: always all 4 rates!).
    vector<double> gains(const vector<Patch>& patch) {
        const auto value_of = CLADON_PICK(patch);
        const auto logs = CLADON_PICK(logs);
        vector<vector<At>> at(patch.size());
        size_t most = 1;
        for (size_t k = 0; k < patch.size(); ++k) {
            for (const auto& j : patch[k].join) for (double t : j.t) {
                const double lt = t > 0.0 ? std::log2(t) : -1e30;
                for (int r = 0; r < RATES; ++r) at[k].push_back(locate(t, lt, r));
            }
            table.prepare(at[k]);
            most = std::max(most, patch[k].join.size());
        }
        vector<double> gain(patch.size(), 0.0);
        Cuts cuts(*this);
        for (const auto& x : patch) {
            for (int d : g.leaving[x.here]) cuts.hold(d ^ 1);
            for (const auto& pair : x.join) for (int d : pair.in) if (d >= 0) cuts.branch(d);
        }
        cuts.compile();
        visit(vector<Load>(patch.size(), {W, 1}), most,
            [&](int i, int b, int r, const float* msg, float* ref, float* values) { value_of(*this, patch[i], at[i].data(), msg, ref, r, b * W, values); },
            [&](int, int b, float* values, float* sum) { logs(values, 1); *sum = 0.0f; for (int j = 0; j < W; ++j) if (count[b * W + j] > 0.0f) *sum += count[b * W + j] * values[j]; },
            [&](int i, const float* sum) { gain[i] += *sum; }, /*all_rates=*/true);
        return gain;
    }
};

} // namespace pathml
} // namespace cladon
