#pragma once
// =================================================================================================
// Turner-2004 Nearest-Neighbor McCaskill Partition Function with Unlimited Base-Pair Span,
// Reversible 16-State Helix-CTMC, and Sparse PMcomp / Covariance-Model Alignment for CLADON.
// =================================================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <utility>
#include <vector>

#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wpsabi"
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize("fp-contract=off")
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wpsabi"
#endif

#if !defined(CLADON_PE_X86)
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#define CLADON_PE_X86 1
#else
#define CLADON_PE_X86 0
#endif
#endif
#define CLADON_RNA_INLINE __attribute__((always_inline)) static inline

namespace cladon {
namespace rna_struct {

// Canonical RNA base encoding in CLADON: A=0, C=1, G=2, U=3 (>=4 ambiguous).
// Canonical Watson-Crick + Wobble base-pair types:
//   0: A-U, 1: U-A, 2: G-C, 3: C-G, 4: G-U, 5: U-G, -1: non-canonical.
static inline int rna_pair_type(uint8_t a, uint8_t b) noexcept {
    if (a == 0 && b == 3) return 0; // A-U
    if (a == 3 && b == 0) return 1; // U-A
    if (a == 2 && b == 1) return 2; // G-C
    if (a == 1 && b == 2) return 3; // C-G
    if (a == 2 && b == 3) return 4; // G-U
    if (a == 3 && b == 2) return 5; // U-G
    return -1;
}

// Physical Turner 2004 (Mathews et al. 2004 PNAS 101:7287) nearest-neighbor thermodynamic parameters
// at T = 37 C (310.15 K, RT = 0.61632 kcal/mol) in 1M NaCl.
struct TurnerTables {
    static constexpr double RT = 0.61632098;
    static constexpr int MAX_LOOP = 30;  // Physical single bulge/internal loop span

    double w_stack[6][6];       // Boltzmann weight exp(-dG_stack / RT), [outer pair][inner pair]
    float w_term[6];            // Terminal AU/GU factor exp(-dG_term / RT)
    float w_ml_stem[6];         // Multi-loop stem factor exp(-(b_ml + dG_term) / RT)
    float w_ml_close;           // Multi-loop closing factor exp(-a_ml / RT) (terminal factor applied separately)
    float w_bulge1;             // 1-nt bulge, which keeps coaxial stacking (dG_bulge(1) = 3.80 kcal/mol)
    float w_stack_open[5][5][5][5]; // [outer 5'][outer 3'][inner 5'][inner 3']: stack / (terminal factors of both pairs), 0 if either cannot pair
    alignas(64) float w_loop[MAX_LOOP + 1][32]; // [l2][30 - l1]: bulges >= 2 nt and internal loops (terminal factors applied separately)

    TurnerTables() noexcept {
        // Turner 2004 canonical helix stacking free energies dG^0_37 (kcal/mol),
        // indexed by [outer pair (i, j)][inner pair (i+1, j-1)] in {AU, UA, GC, CG, GU, UG}:
        static constexpr double dg_stack[6][6] = {
            // inner:   AU     UA     GC     CG     GU     UG
            /* AU */ {-0.93, -1.10, -2.08, -2.24, -0.55, -1.36},
            /* UA */ {-1.33, -0.93, -2.11, -2.35, -1.00, -1.27},
            /* GC */ {-2.35, -2.24, -3.26, -3.42, -1.53, -2.51},
            /* CG */ {-2.11, -2.08, -2.36, -3.26, -1.41, -2.11},
            /* GU */ {-1.27, -1.36, -2.11, -2.51, -0.50, +1.29},
            /* UG */ {-1.00, -0.55, -1.41, -1.53, +0.30, -0.50},
        };
        static constexpr double dg_term[6] = {0.45, 0.45, 0.00, 0.00, 0.45, 0.45};
        static constexpr double a_ml = 3.40, b_ml = 0.40; // unpaired multi-loop bases are free (c_ml = 0)
        for (int p = 0; p < 6; ++p) {
            w_term[p] = (float)std::exp(-dg_term[p] / RT);
            w_ml_stem[p] = (float)std::exp(-(b_ml + dg_term[p]) / RT);
            for (int q = 0; q < 6; ++q) w_stack[p][q] = std::exp(-dg_stack[p][q] / RT);
        }
        w_ml_close = (float)std::exp(-a_ml / RT);
        w_bulge1 = (float)std::exp(-3.80 / RT);
        for (int a = 0; a < 5; ++a) for (int b = 0; b < 5; ++b) for (int c = 0; c < 5; ++c) for (int d = 0; d < 5; ++d) {
            const int po = rna_pair_type((uint8_t)a, (uint8_t)b), pi = rna_pair_type((uint8_t)c, (uint8_t)d);
            w_stack_open[a][b][c][d] = (po < 0 || pi < 0) ? 0.0f : (float)std::exp(-(dg_stack[po][pi] - dg_term[po] - dg_term[pi]) / RT);
        }
        for (int l2 = 0; l2 <= MAX_LOOP; ++l2) for (int r = 0; r < 32; ++r) {
            const int l1 = 30 - r, n = l1 + l2;
            double w = 0.0;
            if (l1 >= 0 && n >= 2 && n <= MAX_LOOP) {
                if (l1 == 0 || l2 == 0) w = std::exp(-((n == 2) ? 2.80 : (3.20 + 1.75 * RT * std::log((double)n / 3.0))) / RT);
                else w = std::exp(-(1.70 + 1.75 * RT * std::log((double)n / 2.0) + std::min(3.0, 0.60 * (double)std::abs(l1 - l2))) / RT);
            }
            w_loop[l2][r] = (float)w;
        }
    }

    // Turner 2004 hairpin initiation + Jacobson-Stockmayer polymer closure entropy for n unpaired bases
    static double hairpin(int n) noexcept {
        static constexpr double hp_tab[7] = {0.0, 0.0, 0.0, 5.40, 5.60, 5.70, 5.40};
        return (n < 3) ? 0.0 : std::exp(-((n <= 6) ? hp_tab[n] : (5.40 + 1.75 * RT * std::log((double)n / 3.0))) / RT);
    }

    static const TurnerTables& instance() noexcept {
        static const TurnerTables tab;
        return tab;
    }
};

struct RnaArc {
    int partner; // j != i
    float p;     // B(min(i,j), max(i,j))
    uint8_t pair_type; // 0..5 for (min(i,j), max(i,j))
};

struct RnaSeqFold {
    int L = 0;
    double ln_z = 0.0;           // ln of the partition function
    std::vector<int> arc_off;    // [L + 1] CSR offsets of bidirectional arcs (both j > i and j < i)
    std::vector<RnaArc> arcs;    // sorted by partner ascending per i
    std::vector<float> p_left;   // [L] sum_{j > i} B(i, j)  (5' opening stem probability)
    std::vector<float> p_right;  // [L] sum_{j < i} B(j, i)  (3' closing stem probability)
};

// What the homologs of a sequence say about its base pairs: `ratio` = probability of the pair among the homologs relative to chance pairing
// of the same columns (pairs with ratio > 1 only), listed per 3' end; `agree` = how often homologs share a pair. In the partition function a
// helix that starts with such a pair gains 1 + agree (ratio - 1), once: from pair to pair along a stack only the change of the ratio counts,
// because the pairs of a helix are one observation, not many.
struct PairPrior {
    float agree = 0.0f;
    float fresh = 1.0f;
    std::vector<int> at;       // [L + 1]
    std::vector<int> i;        // 5' ends, ascending per 3' end
    std::vector<float> ratio;
};

// 16 float lanes held in the registers the target really has (four 16-byte, two 32-byte or one 64-byte vector).
// Every operation is element-wise, so all instruction sets return the same bits.
struct Vec128 { typedef float T __attribute__((vector_size(16), aligned(16))); static constexpr int n = 4; };
struct Vec256 { typedef float T __attribute__((vector_size(32), aligned(32))); static constexpr int n = 2; };
struct Vec512 { typedef float T __attribute__((vector_size(64), aligned(64))); static constexpr int n = 1; };
template<class V> struct Lanes16 {
    typename V::T x[V::n];
    CLADON_RNA_INLINE Lanes16 load(const float* p) { Lanes16 r; std::memcpy(&r, p, 64); return r; }
    CLADON_RNA_INLINE Lanes16 all(float f) { Lanes16 r; for (int k = 0; k < V::n; ++k) r.x[k] = typename V::T{} + f; return r; }
    CLADON_RNA_INLINE void store(float* p, const Lanes16& a) { std::memcpy(p, &a, 64); }
    CLADON_RNA_INLINE float sum(const Lanes16& a) { float t[16]; std::memcpy(t, &a, 64); float s = 0.0f; for (int k = 0; k < 16; ++k) s += t[k]; return s; }
    CLADON_RNA_INLINE Lanes16 at_least(const Lanes16& a, const Lanes16& b) { Lanes16 r; for (int k = 0; k < V::n; ++k) r.x[k] = (a.x[k] >= b.x[k]) ? a.x[k] : typename V::T{}; return r; }
    CLADON_RNA_INLINE float fold(const Lanes16& a) { // halves are added until one number is left
        typedef float F4 __attribute__((vector_size(16), aligned(16)));
        F4 q[4];
        std::memcpy(q, &a, 64);
        const F4 x = (q[0] + q[2]) + (q[1] + q[3]);
        return (x[0] + x[2]) + (x[1] + x[3]);
    }
};
template<class V> CLADON_RNA_INLINE Lanes16<V> operator+(const Lanes16<V>& a, const Lanes16<V>& b) { Lanes16<V> r; for (int k = 0; k < V::n; ++k) r.x[k] = a.x[k] + b.x[k]; return r; }
template<class V> CLADON_RNA_INLINE Lanes16<V> operator*(const Lanes16<V>& a, const Lanes16<V>& b) { Lanes16<V> r; for (int k = 0; k < V::n; ++k) r.x[k] = a.x[k] * b.x[k]; return r; }

struct FloatRoom { // zeroed, 64-byte aligned
    float* p;
    explicit FloatRoom(size_t n) : p(static_cast<float*>(std::aligned_alloc(64, (n * sizeof(float) / 64 + 2) * 64))) {
        if (!p) throw std::bad_alloc();
        std::memset(p, 0, (n * sizeof(float) / 64 + 2) * 64);
    }
    ~FloatRoom() { std::free(p); }
    FloatRoom(const FloatRoom&) = delete;
    FloatRoom& operator=(const FloatRoom&) = delete;
};

// Marginals value * adjoint and their bidirectional CSR, sorted by partner.
static inline void write_arcs(RnaSeqFold& out, float min_arc_p, const std::vector<size_t>& pair_at, const std::vector<int>& pair_i, const std::vector<float>& pair_v, const std::vector<int8_t>& pair_t, std::vector<float>& pair_y) {
    const int L = out.L;
    std::vector<double> left(L, 0.0), right(L, 0.0);
    for (int j = 0; j < L; ++j) for (size_t k = pair_at[j]; k < pair_at[j + 1]; ++k) {
        const float p = std::clamp(pair_v[k] * pair_y[k], 0.0f, 1.0f);
        pair_y[k] = p;
        left[pair_i[k]] += (double)p;
        right[j] += (double)p;
        if (p >= min_arc_p) { ++out.arc_off[pair_i[k] + 1]; ++out.arc_off[j + 1]; }
    }
    for (int i = 0; i < L; ++i) {
        out.p_left[i] = (float)std::min(1.0, left[i]);
        out.p_right[i] = (float)std::min(1.0, right[i]);
        out.arc_off[i + 1] += out.arc_off[i];
    }
    out.arcs.resize(out.arc_off[L]);
    std::vector<int> at(out.arc_off.begin(), out.arc_off.end() - 1);
    for (int j = 0; j < L; ++j) for (size_t k = pair_at[j]; k < pair_at[j + 1]; ++k) // partners below i first ...
        if (pair_y[k] >= min_arc_p) out.arcs[at[j]++] = {pair_i[k], pair_y[k], (uint8_t)pair_t[k]};
    for (int j = 0; j < L; ++j) for (size_t k = pair_at[j]; k < pair_at[j + 1]; ++k) // ... then those above
        if (pair_y[k] >= min_arc_p) out.arcs[at[pair_i[k]]++] = {j, pair_y[k], (uint8_t)pair_t[k]};
}

// McCaskill inside-outside partition function with no limit on the span of a base pair.
//
// The sweep runs over the 3' end j. Let G[j] be the partition function of the prefix [0, j) read as the inside of a multi-loop: any
// number of stems, each with its multi-loop weight. Every inside quantity X(i, j) is kept as X(i, j) * G[i] / G[j + 1], for the
// multi-loop content the probability that no pair spans the cut before i. Values therefore stay in [0, 1] (pairs in [0, 1 / stem
// weight]) and do not decay with the span, and only local ratios g[k] = G[k] / G[k + 1] <= 1 enter the recurrences (no log-space, no
// per-nucleotide scale, no overflow). The exterior loop, whose stems weigh more, is carried as R[j] = F[j] / G[j] in doubles.
//   Pairs    (p, q)  scaled ZB, listed per 3' end q
//   Content  M(i, j) >= 1 multi-loop stems, the first one starting at i, unpaired bases allowed after the last (blocks of 16 i)
//   Closed   M2(i, j) the same with >= 2 stems, needed for the current column only
// The outside pass is the exact adjoint of the inside pass over the stored states.
//
// This kernel keeps the WIDTH most probable 5' ends per column, a pair being ranked by the best probability it can still reach by
// stacking outward: O(L) memory (about 200 MB at 30,000 nt) and time. RNAs of up to EXACT_NT nucleotides go to RnaFoldTiles below,
// which keeps every state.
template<class V> struct RnaFoldBeam {
    typedef Lanes16<V> F16;
    static constexpr int WIDTH = 512; // 5' ends kept per column
    static constexpr int PAD = 64;
    static constexpr float TINY = 0x1p-63f; // products of two kept values stay above FLT_MIN
    static constexpr float LEAST = 0x1p-120f; // smallest pair value kept: it can still grow by stacking

    CLADON_RNA_INLINE RnaSeqFold run(const uint8_t* seq, int L, float min_arc_p, const PairPrior* prior) {
        RnaSeqFold out;
        out.L = L;
        out.arc_off.assign(std::max(0, L) + 1, 0);
        out.p_left.assign(std::max(0, L), 0.0f);
        out.p_right.assign(std::max(0, L), 0.0f);
        if (L < 5) return out;

        const TurnerTables& T = TurnerTables::instance();
        std::vector<uint8_t> padded((size_t)L + 3, 4); // out-of-range neighbors read as unpairable
        for (int i = 0; i < L; ++i) padded[i + 1] = std::min<uint8_t>(seq[i], 4);
        const uint8_t* const s = padded.data() + 1;
        const size_t N = ((size_t)L + 2 * PAD + 63) / 64 * 64;
        const int n_blocks = L / 16 + 2;
        const size_t cap_pairs = WIDTH * 3 / 8, cap_blocks = WIDTH / 16; // 6 of 16 base combinations can pair

        std::vector<float> hp_rev((size_t)L + 80, 0.0f); // hp_rev[L + 1 - n] = hairpin weight of n unpaired bases
        for (int n = 3; n <= L; ++n) hp_rev[L + 1 - n] = (float)TurnerTables::hairpin(n);
        FloatRoom term_room(4 * N); // [3' base][i] terminal factor when (seq[i], base) can pair, else 0
        for (int c = 0; c < 4; ++c) for (int i = 0; i < L; ++i) {
            const int t = rna_pair_type(s[i], (uint8_t)c);
            if (t >= 0) term_room.p[(size_t)c * N + i] = T.w_term[t];
        }

        std::vector<double> g(L + 1, 1.0), lnG(L + 1, 0.0), R(L + 1, 1.0);
        std::vector<int> exp_R(L + 1, 0);
        FloatRoom near_room((size_t)(L + 1) * 32); // [p][31 - k] = G[p - k] / G[p], k = 1..31
        FloatRoom block_room(N);                   // G[i] / G[end of i's 16-block]
        FloatRoom recent_room((size_t)(L + 1) * 32); // [p][q % 32] = pair (p, q) * terminal factor over the last 32 columns
        std::vector<uint32_t> recent(L + 1, 0);    // which of those 32 are set
        std::vector<uint64_t> live((size_t)L / 64 + 2, 0); // 5' ends p with recent[p] != 0
        FloatRoom gather_room(16 * N), special_room(N), stack_room(N), sum_room(N), stem_room(N), m1_room(N), m2_room(N);
        float* const sum = sum_room.p + PAD;
        float *const special = special_room.p + PAD, *const stacked = stack_room.p + PAD; // stacked[i] = pair (i + 1, j - 1) stacked inside (i, j)
        float *const am = stem_room.p, *const m1 = m1_room.p, *const m2 = m2_room.p;

        std::vector<size_t> pair_at(L + 2, 0), cont_at(L + 2, 0);
        std::vector<int> pair_i, cont_b;
        std::vector<float> pair_v, cont_v;
        std::vector<int8_t> pair_t;
        std::vector<uint8_t> in_cont(n_blocks, 0), in_sum(n_blocks, 0);
        std::vector<int> cont, cont_new, touched;
        struct Cand { float rank, v; int i; };
        std::vector<Cand> cand;
        std::vector<float> cut(L + 1, 0.0f); // [j] weakest content block kept in column j - 1: a stem below it cannot lift content into column j
        alignas(64) float loop_w[31][32];
        auto touch = [&](int b) { if (!in_sum[b]) { in_sum[b] = 1; touched.push_back(b); } };
        // Factor of a pair with ratio `r` that starts a helix (`inner` = 1), or continues one whose last pair has ratio `inner`.
        const float agree = prior ? prior->agree : 0.0f, fresh = prior ? prior->fresh : 0.0f;
        auto support = [&](float r, float inner) -> float { return (float)std::pow((1.0 - (double)agree) + (double)agree * std::max(1.0, (double)r / std::max(1e-30, (double)inner)), (double)fresh); };
        // Visits (i, ratio of (i, j), ratio of (i + 1, j - 1)) for every i where one of the two is supported.
        auto supported = [&](int j, auto&& f) {
            if (!prior) return;
            int a = prior->at[j], b = (j > 0) ? prior->at[j - 1] : 0;
            const int ae = prior->at[j + 1], be = (j > 0) ? prior->at[j] : 0;
            while (a < ae || b < be) {
                const int ia = (a < ae) ? prior->i[a] : L, ib = (b < be) ? prior->i[b] - 1 : L, i = std::min(ia, ib);
                const float ra = (ia == i) ? prior->ratio[a++] : 1.0f, rb = (ib == i) ? prior->ratio[b++] : 1.0f;
                if (i >= 0) f(i, ra, rb);
            }
        };

        // ------------------------------------------------ inside ------------------------------------------------
        for (int j = 0; j < L; ++j) {
            {
                float* const r = near_room.p + (size_t)j * 32;
                double x = 1.0;
                for (int k = 1; k <= 31 && k <= j; ++k) { x *= g[j - k]; r[31 - k] = (float)x; }
            }
            const int slot = j & 31;
            if (j >= 32) for (size_t k = pair_at[j - 32]; k < pair_at[j - 31]; ++k) {
                const int p = pair_i[k];
                recent_room.p[(size_t)p * 32 + slot] = 0.0f;
                recent[p] &= ~(1u << slot);
                if (!recent[p]) live[p >> 6] &= ~(1ull << (p & 63));
            }
            const uint8_t cj = s[j];
            const size_t first = pair_i.size();
            double add = 0.0, ext = 0.0;
            pair_at[j] = first;
            if (cj < 4 && j >= 4) {
                // Stacks, bulges and internal loops around every recent pair (p, q = j - 1 - l2), summed per p in registers.
                const float* const rj = near_room.p + (size_t)j * 32;
                for (int l2 = 0; l2 <= 30; ++l2) {
                    const F16 r = F16::all(l2 ? rj[31 - l2] : 1.0f);
                    F16::store(loop_w[l2], r * F16::load(T.w_loop[l2]));
                    F16::store(loop_w[l2] + 16, r * F16::load(T.w_loop[l2] + 16));
                }
                const int s0 = (j - 1) & 31, s1 = (j - 2) & 31;
                const uint8_t q0 = s[j - 1], q1 = s[j - 2];
                for (int w = 0; w <= (j - 1) >> 6; ++w) for (uint64_t bits = live[w]; bits; bits &= bits - 1) {
                    const int p = w * 64 + __builtin_ctzll(bits);
                    if (p == 0) continue;
                    const float* const v = recent_room.p + (size_t)p * 32;
                    const float* const rp = near_room.p + (size_t)p * 32;
                    F16 h0 = F16::all(0.0f), h1 = h0;
                    for (uint32_t m = recent[p]; m; m &= m - 1) {
                        const int b = __builtin_ctz(m), l2 = (j - 1 - b) & 31;
                        const F16 c = F16::all(v[b]);
                        if (l2 < 16) h0 = h0 + c * F16::load(loop_w[l2]);
                        h1 = h1 + c * F16::load(loop_w[l2] + 16);
                    }
                    // Sixteen lanes of accumulators keep the two overlapping windows of neighboring p in separate, aligned stores.
                    const int lane = p & 15;
                    float* const a = gather_room.p + (size_t)lane * N + PAD + (p >> 4) * 16 - 16;
                    F16::store(a, F16::load(a) + h0 * F16::load(rp));
                    F16::store(a + 16, F16::load(a + 16) + h1 * F16::load(rp + 16));
                    float z = 0.0f;
                    if (v[s0] > 0.0f) {
                        stacked[p - 1] = v[s0] * T.w_stack_open[s[p - 1]][cj][s[p]][q0] * rp[30];
                        if (p >= 2) special[p - 2] += v[s0] * T.w_bulge1 * T.w_stack_open[s[p - 2]][cj][s[p]][q0] * rp[29];
                    }
                    if (v[s1] > 0.0f) z = v[s1] * rj[30] * T.w_bulge1 * T.w_stack_open[s[p - 1]][cj][s[p]][q1];
                    special[p - 1] += z * rp[30];
                    for (int b = std::max(0, p - 31) >> 4; b <= (p - 1) >> 4; ++b) touch(b);
                }
                for (int b : touched) {
                    F16 v = F16::load(special + b * 16);
                    F16::store(special + b * 16, F16::all(0.0f));
                    for (int lane = 0; lane < 16; ++lane) v = v + F16::load(gather_room.p + (size_t)lane * N + PAD + b * 16 + 15 - lane);
                    F16::store(sum + b * 16, v);
                }
                for (int b : touched) for (int lane = 0; lane < 16; ++lane) {
                    float* const a = gather_room.p + (size_t)lane * N + PAD + b * 16;
                    if (b == 0) F16::store(a - 16, F16::all(0.0f));
                    F16::store(a, F16::all(0.0f));
                    F16::store(a + 16, F16::all(0.0f));
                }
                // Multi-loop closure sum_{k > i} M2(k, j-1) G[i]/G[k] and hairpins G[i]/G[j], swept leftwards.
                {
                    const float* const hr = hp_rev.data() + (L + 2 - j); // hr[i] = hairpin(j - 1 - i)
                    float S = 0.0f, H = 1.0f;
                    int c = (int)cont.size() - 1, b = j >> 4, hi = j - 1;
                    while (b >= 0) {
                        const int lo = b * 16;
                        const bool has = (c >= 0 && cont[c] == b);
                        if (has || hi < lo + 15) {
                            for (int i = hi; i >= lo; --i) {
                                if (i + 1 < j && ((i + 1) >> 4) == b) S += m2[i + 1];
                                const float gi = (float)g[i];
                                S *= gi; H *= gi;
                                sum[i] += T.w_ml_close * S + hr[i] * H;
                            }
                            if (has) { S += m2[lo]; --c; }
                        } else {
                            const F16 r = F16::load(block_room.p + lo);
                            F16::store(sum + lo, F16::load(sum + lo) + r * (F16::all(T.w_ml_close * S) + F16::all(H) * F16::load(hr + lo)));
                            S *= block_room.p[lo]; H *= block_room.p[lo];
                        }
                        touch(b);
                        if (S < TINY && H < TINY) { // nothing left to carry: jump to the next block that holds multi-loop content
                            S = H = 0.0f;
                            if (c < 0) break;
                            b = cont[c];
                        } else --b;
                        hi = b * 16 + 15;
                    }
                }
                supported(j, [&](int i, float r, float inner) { sum[i] *= support(r, 1.0f); stacked[i] *= support(r, inner); });
                std::sort(touched.begin(), touched.end());
                const float* const term = term_room.p + (size_t)cj * N;
                const float in_loop = T.w_ml_stem[2]; // stem weight without the terminal factor
                cand.clear();
                for (int b : touched) {
                    alignas(64) float v[16], e[16];
                    const F16 t = F16::load(term + b * 16), z = (F16::load(sum + b * 16) + F16::load(stacked + b * 16)) * t;
                    F16::store(v, z);
                    F16::store(e, z * t);
                    F16::store(sum + b * 16, F16::all(0.0f));
                    F16::store(stacked + b * 16, F16::all(0.0f));
                    in_sum[b] = 0;
                    for (int r = 0, end = std::min(16, j - 3 - b * 16); r < end; ++r) {
                        if (!(v[r] > 0.0f)) continue;
                        const int i = b * 16 + r;
                        add += (double)(e[r] * in_loop);
                        ext += std::ldexp((double)e[r] * R[i], exp_R[i] - exp_R[j]);
                        float rank = e[r];
                        if (v[r] < LEAST) continue;
                        { // best probability reachable by stacking outward from (i, j)
                            float gain = e[r] / term[i];
                            for (int a = i - 1, z3 = j + 1, in = rna_pair_type(s[i], cj);; --a, ++z3) {
                                const int o = rna_pair_type(s[a], s[z3]);
                                if (o < 0) break;
                                gain *= (float)(T.w_stack[o][in] * g[a]);
                                rank = std::max(rank, gain * T.w_term[o]);
                                in = o;
                            }
                        }
                        cand.push_back({rank, v[r], i});
                    }
                }
                touched.clear();
                if (cand.size() > cap_pairs) {
                    std::nth_element(cand.begin(), cand.begin() + (std::ptrdiff_t)cap_pairs, cand.end(), [](const Cand& a, const Cand& b) { return (a.rank != b.rank) ? (a.rank > b.rank) : (a.i > b.i); });
                    cand.resize(cap_pairs);
                    std::sort(cand.begin(), cand.end(), [](const Cand& a, const Cand& b) { return a.i < b.i; });
                }
                for (const Cand& c : cand) { pair_i.push_back(c.i); pair_v.push_back(c.v); pair_t.push_back((int8_t)rna_pair_type(s[c.i], cj)); }
            }
            const double f = 1.0 + add; // G[j + 1] / G[j]
            g[j] = 1.0 / f;
            lnG[j + 1] = lnG[j] + std::log(f);
            double rn = (R[j] + ext) * g[j];
            int en = exp_R[j];
            if (rn > 0x1p500) { int sft = 0; rn = std::frexp(rn, &sft); en += sft; }
            R[j + 1] = rn;
            exp_R[j + 1] = en;
            const float gj = (float)g[j];
            pair_at[j + 1] = pair_i.size();
            for (size_t k = first; k < pair_i.size(); ++k) {
                const int p = pair_i[k];
                pair_v[k] *= gj;
                recent_room.p[(size_t)p * 32 + slot] = pair_v[k] * T.w_term[pair_t[k]];
                recent[p] |= 1u << slot;
                live[p >> 6] |= 1ull << (p & 63);
            }
            if ((j & 15) == 15) { double x = 1.0; for (int i = j; i > j - 16; --i) { x *= g[i]; block_room.p[i] = (float)x; } }

            // Multi-loop content ending at j: one more unpaired base, or one more stem (k, j) after content that ends at k - 1.
            cont_new.assign(cont.begin(), cont.end());
            for (size_t k = first; k < pair_i.size(); ++k) {
                const int i = pair_i[k];
                const F16 w = F16::all(pair_v[k] * T.w_ml_stem[pair_t[k]]);
                if (!in_cont[i >> 4]) { in_cont[i >> 4] = 1; cont_new.push_back(i >> 4); }
                if (i > 0 && pair_v[k] * T.w_ml_stem[pair_t[k]] >= cut[j]) for (size_t m = cont_at[i - 1]; m < cont_at[i]; ++m) {
                    const int b = cont_b[m];
                    float* const a = am + (size_t)b * 16;
                    F16::store(a, F16::load(a) + w * F16::load(cont_v.data() + m * 16));
                    if (!in_cont[b]) { in_cont[b] = 1; cont_new.push_back(b); }
                }
            }
            std::sort(cont_new.begin(), cont_new.end());
            for (int b : cont_new) {
                const size_t o = (size_t)b * 16;
                const F16 a = F16::load(am + o), r = F16::all(gj);
                F16::store(m1 + o, F16::load(m1 + o) * r + a);
                F16::store(m2 + o, F16::load(m2 + o) * r + a);
                F16::store(am + o, F16::all(0.0f));
                in_cont[b] = 0;
            }
            for (size_t k = first; k < pair_i.size(); ++k) m1[pair_i[k]] += pair_v[k] * T.w_ml_stem[pair_t[k]];
            cand.clear();
            for (int b : cont_new) {
                float top = 0.0f;
                for (int r = 0; r < 16; ++r) top = std::max(top, m1[(size_t)b * 16 + r]);
                if (top >= TINY) cand.push_back({top, 0.0f, b});
                else { F16::store(m1 + (size_t)b * 16, F16::all(0.0f)); F16::store(m2 + (size_t)b * 16, F16::all(0.0f)); }
            }
            if (cand.size() > cap_blocks) {
                std::nth_element(cand.begin(), cand.begin() + (std::ptrdiff_t)cap_blocks, cand.end(), [](const Cand& a, const Cand& b) { return (a.rank != b.rank) ? (a.rank > b.rank) : (a.i > b.i); });
                for (size_t k = cap_blocks; k < cand.size(); ++k) { F16::store(m1 + (size_t)cand[k].i * 16, F16::all(0.0f)); F16::store(m2 + (size_t)cand[k].i * 16, F16::all(0.0f)); }
                cand.resize(cap_blocks);
                cut[j + 1] = std::min_element(cand.begin(), cand.end(), [](const Cand& a, const Cand& b) { return a.rank < b.rank; })->rank;
                std::sort(cand.begin(), cand.end(), [](const Cand& a, const Cand& b) { return a.i < b.i; });
            }
            cont.clear();
            cont_at[j] = cont_b.size();
            for (const Cand& c : cand) {
                cont.push_back(c.i);
                cont_b.push_back(c.i);
                cont_v.insert(cont_v.end(), m1 + (size_t)c.i * 16, m1 + (size_t)c.i * 16 + 16);
                in_cont[c.i] = 1;
            }
            cont_at[j + 1] = cont_b.size();
        }

        out.ln_z = lnG[L] + std::log(R[L]) + (double)exp_R[L] * std::log(2.0);

        // ------------------------------------------------ outside ------------------------------------------------
        // U[j] = G[j] * (partition function of the suffix from j) / F[L]; R[j] U[j] is the probability that no pair spans the cut before j.
        // Adjoints are scaled so that value * adjoint = posterior.
        std::vector<double> U(L + 2, 0.0);
        U[L] = 1.0 / R[L];
        std::vector<float> pair_y(pair_i.size(), 0.0f);
        FloatRoom cont_room(cont_v.size() + 16), y2_room(N), outer_room(32 * N), over_room(2 * N); // over: outer pairs of column j + 1 for stacking
        float *const cont_y = cont_room.p, *const y2 = y2_room.p;
        std::vector<uint32_t> outer(n_blocks + 1, 0); // which of the last 32 columns hold an outer pair in this block
        for (int j = L - 1; j >= 0; --j) {
            const int slot = j & 31;
            const float gj = (float)g[j];
            float* const dj = outer_room.p + (size_t)slot * N + PAD;
            if (j + 32 < L) for (size_t k = pair_at[j + 32]; k < pair_at[j + 33]; ++k) { dj[pair_i[k]] = 0.0f; outer[pair_i[k] >> 4] &= ~(1u << slot); }

            // Stems (k, j) inside multi-loops.
            {
                size_t m = cont_at[j];
                for (size_t k = pair_at[j]; k < pair_at[j + 1]; ++k) {
                    const int i = pair_i[k];
                    while (m < cont_at[j + 1] && cont_b[m] < (i >> 4)) ++m;
                    if (m < cont_at[j + 1] && cont_b[m] == (i >> 4)) pair_y[k] = cont_y[m * 16 + (i & 15)] * T.w_ml_stem[pair_t[k]];
                }
            }
            for (size_t m = cont_at[j]; m < cont_at[j + 1]; ++m) F16::store(am + (size_t)cont_b[m] * 16, F16::load(cont_y + m * 16) + F16::load(y2 + (size_t)cont_b[m] * 16));
            for (size_t k = pair_at[j]; k < pair_at[j + 1]; ++k) {
                const int i = pair_i[k];
                if (i == 0) continue;
                const float w = T.w_ml_stem[pair_t[k]];
                if (pair_v[k] * w < cut[j]) continue;
                const F16 vw = F16::all(pair_v[k] * w);
                F16 h = F16::all(0.0f);
                for (size_t m = cont_at[i - 1]; m < cont_at[i]; ++m) {
                    const F16 y = F16::load(am + (size_t)cont_b[m] * 16);
                    h = h + y * F16::load(cont_v.data() + m * 16);
                    F16::store(cont_y + m * 16, F16::load(cont_y + m * 16) + vw * y);
                }
                pair_y[k] += F16::sum(h) * w;
            }
            for (size_t m = cont_at[j]; m < cont_at[j + 1]; ++m) F16::store(am + (size_t)cont_b[m] * 16, F16::all(0.0f));
            if (j > 0) { // unpaired base j after content that ends at j - 1
                size_t a = cont_at[j], b = cont_at[j - 1];
                const size_t ae = cont_at[j + 1], be = cont_at[j];
                while (a < ae || b < be) {
                    if (b >= be || (a < ae && cont_b[a] < cont_b[b])) { F16::store(y2 + (size_t)cont_b[a] * 16, F16::all(0.0f)); ++a; }
                    else if (a >= ae || cont_b[b] < cont_b[a]) ++b;
                    else {
                        float* const y = y2 + (size_t)cont_b[a] * 16;
                        F16::store(cont_y + b * 16, F16::load(cont_y + b * 16) + F16::all(gj) * F16::load(cont_y + a * 16));
                        F16::store(y, F16::all(gj) * F16::load(y));
                        ++a; ++b;
                    }
                }
            }

            float* const over_j = over_room.p + (size_t)(j & 1) * N + PAD;
            if (j + 2 < L) for (size_t k = pair_at[j + 2]; k < pair_at[j + 3]; ++k) over_j[pair_i[k]] = 0.0f;

            U[j] += std::ldexp(g[j] * U[j + 1], exp_R[j] - exp_R[j + 1]);
            if (pair_at[j + 1] == pair_at[j]) continue;
            // Exterior loop, then the stacks, bulges and internal loops closed by the outer pairs of the next 31 columns.
            {
                double x = 1.0;
                for (int l2 = 0; l2 <= 30 && j + 1 + l2 < L; ++l2) {
                    if (l2) x *= g[j + l2];
                    const F16 r = F16::all((float)x);
                    F16::store(loop_w[l2], r * F16::load(T.w_loop[l2]));
                    F16::store(loop_w[l2] + 16, r * F16::load(T.w_loop[l2] + 16));
                }
            }
            const float* const d0 = outer_room.p + (size_t)((j + 1) & 31) * N + PAD;
            const float* const d1 = outer_room.p + (size_t)((j + 2) & 31) * N + PAD;
            const float* const over = over_room.p + (size_t)((j + 1) & 1) * N + PAD;
            const uint8_t cj = s[j], c1 = s[j + 1], c2 = (j + 2 < L) ? s[j + 2] : (uint8_t)4;
            const float r1 = (j + 1 < L) ? (float)g[j + 1] : 0.0f;
            for (size_t k = pair_at[j]; k < pair_at[j + 1]; ++k) {
                const int p = pair_i[k];
                const float t = T.w_term[pair_t[k]];
                float y = pair_y[k] + t * (float)std::ldexp(R[p] * U[j + 1], exp_R[p] - exp_R[j + 1]);
                if (p > 0) {
                    const int b1 = (p - 1) >> 4, b0 = std::max(0, p - 31) >> 4;
                    uint32_t m = (outer[b0] | outer[(b0 + b1) >> 1] | outer[b1]) & ~(1u << slot);
                    if (m) {
                        const float* const rp = near_room.p + (size_t)p * 32;
                        F16 h0 = F16::all(0.0f), h1 = h0;
                        for (; m; m &= m - 1) {
                            const int c = __builtin_ctz(m), l2 = (c - j - 1) & 31;
                            const float* const d = outer_room.p + (size_t)c * N + PAD + p - 31;
                            if (l2 < 16) h0 = h0 + F16::load(d) * F16::load(loop_w[l2]);
                            h1 = h1 + F16::load(d + 16) * F16::load(loop_w[l2] + 16);
                        }
                        float z = (over[p - 1] * T.w_stack_open[s[p - 1]][c1][s[p]][cj] + d1[p - 1] * r1 * T.w_bulge1 * T.w_stack_open[s[p - 1]][c2][s[p]][cj]) * rp[30];
                        if (p >= 2) z += d0[p - 2] * T.w_bulge1 * T.w_stack_open[s[p - 2]][c1][s[p]][cj] * rp[29];
                        y += (z + F16::sum(h0 * F16::load(rp) + h1 * F16::load(rp + 16))) * t;
                    }
                }
                pair_y[k] = y;
            }
            for (size_t k = pair_at[j]; k < pair_at[j + 1]; ++k) {
                const int p = pair_i[k];
                const float t = T.w_term[pair_t[k]];
                dj[p] = over_j[p] = pair_y[k] * t * gj;
                outer[p >> 4] |= 1u << slot;
                U[p] += std::ldexp((double)(pair_v[k] * t) * U[j + 1], exp_R[p] - exp_R[j + 1]);
            }
            supported(j, [&](int i, float r, float inner) { dj[i] *= support(r, 1.0f); over_j[i] *= support(r, inner); });
            // Multi-loops closed by the pairs (i, j): adjoint of M2(k, j-1) for k > i.
            if (j > 0 && cont_at[j] > cont_at[j - 1]) {
                size_t k = pair_at[j];
                float S = 0.0f; // sum_{i < at} dj[i] G[i] / G[at]
                int at = 0;
                auto move_to = [&](int to) {
                    while (k < pair_at[j + 1] && pair_i[k] < to) {
                        const int i = pair_i[k++];
                        if (S > 0.0f && at < i) S *= (float)std::exp(lnG[at] - lnG[i]);
                        S = (S + dj[i]) * (float)g[i];
                        at = i + 1;
                    }
                    if (at < to) { if (S > 0.0f) S *= (float)std::exp(lnG[at] - lnG[to]); at = to; }
                };
                for (size_t m = cont_at[j - 1]; m < cont_at[j]; ++m) {
                    const int lo = cont_b[m] * 16;
                    move_to(lo);
                    for (int i = lo; i < std::min(lo + 16, j); ++i) {
                        y2[i] += T.w_ml_close * S;
                        float d = 0.0f;
                        if (k < pair_at[j + 1] && pair_i[k] == i) { d = dj[i]; ++k; }
                        S = (S + d) * (float)g[i];
                        at = i + 1;
                    }
                }
            }
        }

        write_arcs(out, min_arc_p, pair_at, pair_i, pair_v, pair_t, pair_y);
        return out;
    }
};

// The exact partition function for RNAs of up to EXACT_NT nucleotides: the recurrences and scaling of RnaFoldBeam in tile order.
//
// Columns are taken in blocks. Within a block, rows advance in tiles of 64, from the diagonal upwards in the inside pass and from the
// top down in the outside pass. The multi-loop sums  A(i, j) = sum_k M(i, k - 1) W(k, j)  (W = weight of a stem) and their adjoints
// then run over small tiles, each part of the triangle is read once per block of columns instead of once per column, and everything
// a tile works on lies in a few kilobytes.
//
// G[j + 1] is known only when a whole column is done. The inside pass therefore scales a block by a guess that grows by `rate` per
// nucleotide, as the block before did, and rescales it exactly afterwards. If the guess is off by more than a float can absorb, the
// block is redone with 16 columns and the middle of the possible growth (0 to 5.6 nats, the strongest stack), which cannot fail.
template<class V> struct RnaFoldTiles {
    typedef Lanes16<V> F16;
    static constexpr int TILE = 64, WIDE = 96;      // rows per tile; with the 32 rows above it that loops reach
    static constexpr int INSIDE = 32, OUTSIDE = 64; // columns per block
    static constexpr float TINY = 0x1p-63f;         // products of two kept values stay above FLT_MIN
    static constexpr float LEAST = 0x1p-120f;       // smallest pair value kept: it can still grow by stacking

    // Pairs of one column: ascending 5' end k within a row tile, tiles in the order they were made. [at, end) = those of a tile.
    struct Column {
        std::vector<int> k, at, end;
        std::vector<float> v, w; // pair value, and as a stem in a multi-loop
        void reset(int tiles) { k.clear(); v.clear(); w.clear(); at.assign(tiles, 0); end.assign(tiles, 0); }
    };
    struct Known { int i; float ratio, inner; };
    // Working data of one tile, [column of the block][row]; the first 32 of 96 rows are those above the tile.
    struct alignas(64) Inside {
        float loops[INSIDE][WIDE], stack[INSIDE][WIDE];    // loops closed by (i, j), and the pair (i + 1, j - 1) stacked in it
        float one[INSIDE + 1][TILE], two[INSIDE + 1][TILE]; // content with >= 1 / >= 2 stems that ends just before the column
        float more[INSIDE][TILE], lanes[16][128], value[TILE];
        float loop_w[INSIDE][31][32];
    };
    struct alignas(64) Outside {
        float outer[OUTSIDE + 31][WIDE], over[OUTSIDE + 1][WIDE]; // outer pairs (i, j) for the loops and for the stack inside them, also right of the block
        float am[OUTSIDE][TILE], loop_w[31][32];
    };

    CLADON_RNA_INLINE void add_scaled(float* a, float w, const float* c) {
        const F16 v = F16::all(w);
        for (int r = 0; r < TILE; r += 16) F16::store(a + r, F16::load(a + r) + v * F16::load(c + r));
    }
    // A stem of weight w behind the content m with outer adjoint x: adds the content's adjoint, returns the stem's.
    CLADON_RNA_INLINE float join(float* z, const float* m, const float* x, float w) {
        const F16 v = F16::all(w), x0 = F16::load(x), x1 = F16::load(x + 16), x2 = F16::load(x + 32), x3 = F16::load(x + 48);
        F16::store(z, F16::load(z) + v * x0); F16::store(z + 16, F16::load(z + 16) + v * x1);
        F16::store(z + 32, F16::load(z + 32) + v * x2); F16::store(z + 48, F16::load(z + 48) + v * x3);
        return F16::fold((x0 * F16::load(m) + x1 * F16::load(m + 16)) + (x2 * F16::load(m + 32) + x3 * F16::load(m + 48)));
    }

    CLADON_RNA_INLINE RnaSeqFold run(const uint8_t* seq, int L, float min_arc_p, const PairPrior* prior) {
        RnaSeqFold out;
        out.L = L;
        out.arc_off.assign(std::max(0, L) + 1, 0);
        out.p_left.assign(std::max(0, L), 0.0f);
        out.p_right.assign(std::max(0, L), 0.0f);
        if (L < 5) return out;

        const TurnerTables& T = TurnerTables::instance();
        std::vector<uint8_t> padded((size_t)L + 3, 4); // out-of-range neighbors read as unpairable
        for (int i = 0; i < L; ++i) padded[i + 1] = std::min<uint8_t>(seq[i], 4);
        const uint8_t* const s = padded.data() + 1;
        const int tiles = L / TILE + 1;
        const size_t N = (size_t)tiles * TILE; // rows, padded
        std::vector<float> hp(L + 1, 0.0f);
        for (int n = 3; n <= L; ++n) hp[n] = (float)TurnerTables::hairpin(n);
        FloatRoom term_room(4 * N); // [3' base][i] terminal factor when (seq[i], base) can pair, else 0
        for (int c = 0; c < 4; ++c) for (int i = 0; i < L; ++i) {
            const int t = rna_pair_type(s[i], (uint8_t)c);
            if (t >= 0) term_room.p[(size_t)c * N + i] = T.w_term[t];
        }

        // Content M(i, k - 1) of >= 1 stems and, in the outside pass, its adjoint: tiles of 64 columns k x 64 rows i, I <= K.
        auto tile = [](int I, int K) { return ((size_t)K * (K + 1) / 2 + I) * TILE * TILE; };
        auto cell = [&](int k, int I) { return tile(I, k / TILE) + (size_t)(k % TILE) * TILE; }; // row 0 of tile I in column k
        const size_t triangle = tile(0, tiles);
        FloatRoom cont_room(triangle);
        float* const cont = cont_room.p;

        std::vector<double> g(L + 1, 1.0), lnG(L + 1, 0.0), R(L + 1, 1.0); // g[j] = G[j] / G[j + 1], R[j] = F[j] / G[j]
        std::vector<size_t> pair_at(L + 2, 0);
        std::vector<int> pair_i;
        std::vector<float> pair_v;
        std::vector<int8_t> pair_t;
        FloatRoom near_room((size_t)(L + 1) * 32); // [p][31 - k] = G[p - k] / G[p], k = 1 .. 31

        const float agree = prior ? prior->agree : 0.0f, fresh = prior ? prior->fresh : 0.0f;
        auto support = [&](float r, float inner) -> float { return (float)std::pow((1.0 - (double)agree) + (double)agree * std::max(1.0, (double)r / std::max(1e-30, (double)inner)), (double)fresh); };
        // Rows i for which (i, j) or (i + 1, j - 1) has support from the homologs, ascending, with both ratios.
        auto supported = [&](int j, std::vector<Known>& list) {
            list.clear();
            if (!prior) return;
            int a = prior->at[j], b = (j > 0) ? prior->at[j - 1] : 0;
            const int ae = prior->at[j + 1], be = (j > 0) ? prior->at[j] : 0;
            while (a < ae || b < be) {
                const int ia = (a < ae) ? prior->i[a] : L, ib = (b < be) ? prior->i[b] - 1 : L, i = std::min(ia, ib);
                const float ra = (ia == i) ? prior->ratio[a++] : 1.0f, rb = (ib == i) ? prior->ratio[b++] : 1.0f;
                if (i >= 0) list.push_back({i, ra, rb});
            }
        };

        // ------------------------------------------------ inside ------------------------------------------------
        {
            const std::unique_ptr<Inside> work(new Inside());
            auto &loops = work->loops, &stack = work->stack;
            auto &one = work->one, &two = work->two;
            auto& more = work->more;
            auto& lanes = work->lanes;
            auto& value = work->value;
            auto& loop_w = work->loop_w;
            FloatRoom one_room(2 * N), two_room(2 * N);    // content that ends just before the block, and just before the next
            FloatRoom recent_room((size_t)(L + 1) * 64);   // [p][q % 64] = pair (p, q) * terminal factor
            std::vector<uint64_t> recent(N, 0);            // which of the last columns are set
            std::vector<Column> col(INSIDE);
            std::vector<std::vector<Known>> known(INSIDE);
            std::vector<size_t> known_end(INSIDE, 0);
            float carry_s[INSIDE], carry_h[INSIDE], below[INSIDE];
            double P[INSIDE + 1], phi[INSIDE + 1], open[INSIDE];
            double rate = 0.0;
            bool safe = false;
            size_t now = 0; // which half of one_room and two_room holds the content before the block
            for (int j0 = 0; j0 < L;) {
                const int nb = std::min(safe ? 16 : INSIDE, L - j0), J = j0 / TILE;
                if (safe) rate = 2.8;
                for (int c = 0; c <= nb; ++c) P[c] = std::exp(rate * c); // guess of G[j0 + c] / G[j0]
                const float step = (float)std::exp(-rate);
                auto before = [&](int i) { return (i <= j0) ? std::exp(lnG[i] - lnG[j0]) : P[i - j0]; };
                for (int p = std::max(1, j0); p < j0 + nb; ++p) {
                    float* const r = near_room.p + (size_t)p * 32;
                    const double inv = 1.0 / before(p);
                    for (int k = 1; k <= 31 && k <= p; ++k) r[31 - k] = (float)(before(p - k) * inv);
                }
                for (int c = 0; c < nb; ++c) {
                    const int j = j0 + c;
                    for (int l2 = 0; l2 <= 30; ++l2) { // inner 3' end q = j - 1 - l2: G[q + 1] / G[j]
                        const F16 r = F16::all((j >= l2) ? (float)(before(j - l2) / P[c]) : 0.0f);
                        F16::store(loop_w[c][l2], r * F16::load(T.w_loop[l2]));
                        F16::store(loop_w[c][l2] + 16, r * F16::load(T.w_loop[l2] + 16));
                    }
                    col[c].reset(tiles);
                    supported(j, known[c]);
                    known_end[c] = known[c].size();
                    carry_s[c] = below[c] = 0.0f; carry_h[c] = 1.0f; open[c] = 0.0;
                }
                std::memset(loops, 0, sizeof loops);
                std::memset(stack, 0, sizeof stack);
                for (int I = (j0 + nb - 1) / TILE; I >= 0; --I) {
                    const int i0 = I * TILE;
                    std::memset(more, 0, sizeof more);
                    for (int K = I + 1; K <= J; ++K) for (int c = 0; c < nb; ++c) {
                        // Content columns k > j0 belong to this block; they are added below, as they appear.
                        const Column& q = col[c];
                        int e = q.end[K];
                        while (e > q.at[K] && q.k[e - 1] > j0) --e;
                        float* const a = more[c];
                        const float* const block = cont + tile(I, K) - (size_t)K * TILE * TILE;
                        F16 a0 = F16::load(a), a1 = F16::load(a + 16), a2 = F16::load(a + 32), a3 = F16::load(a + 48);
                        for (int n = q.at[K]; n < e; ++n) {
                            const float* const m = block + (size_t)q.k[n] * TILE;
                            const F16 w = F16::all(q.w[n]);
                            a0 = a0 + w * F16::load(m); a1 = a1 + w * F16::load(m + 16); a2 = a2 + w * F16::load(m + 32); a3 = a3 + w * F16::load(m + 48);
                        }
                        F16::store(a, a0); F16::store(a + 16, a1); F16::store(a + 32, a2); F16::store(a + 48, a3);
                    }
                    std::memcpy(one[0], one_room.p + now * N + i0, sizeof one[0]);
                    std::memcpy(two[0], two_room.p + now * N + i0, sizeof two[0]);
                    for (int c = 0; c < nb; ++c) {
                        const int j = j0 + c, top = std::min(i0 + TILE - 1, j - 1), slot = j & 63; // rows i0 .. top lie below j
                        const uint8_t cj = s[j];
                        Column& q = col[c];
                        q.at[I] = (int)q.k.size();
                        for (int p = i0; p < i0 + TILE; ++p) recent[p] &= ~(1ull << slot);
                        if (cj < 4 && top >= i0) {
                            float *const lj = loops[c] + 32, *const kj = stack[c] + 32; // row 0 of the tile
                            // Stacks, bulges and internal loops around the pairs (p, q), q = j - 31 .. j - 1, of this tile; they reach 31 rows up.
                            const uint8_t q0 = (j >= 1) ? s[j - 1] : (uint8_t)4, q1 = (j >= 2) ? s[j - 2] : (uint8_t)4;
                            const int s0 = (j - 1) & 63, s1 = (j - 2) & 63, turn = (j - 31) & 63;
                            const uint64_t last31 = 0x7FFFFFFFull, valid = turn ? ((last31 << turn) | (last31 >> (64 - turn))) : last31;
                            const float bulge1 = T.w_bulge1 * ((c > 0) ? step : (j > 0) ? (float)g[j - 1] : 0.0f);
                            bool any = false;
                            for (int p = std::max(1, i0); p <= top; ++p) {
                                const uint64_t set = recent[p];
                                uint64_t m = set & valid;
                                if (!m) continue;
                                any = true;
                                const int r = p - i0;
                                const float* const x = recent_room.p + (size_t)p * 64;
                                const float* const rp = near_room.p + (size_t)p * 32;
                                F16 h0 = F16::all(0.0f), h1 = h0;
                                for (; m; m &= m - 1) {
                                    const int b = __builtin_ctzll(m), l2 = (j - 1 - b) & 63;
                                    const F16 f = F16::all(x[b]);
                                    if (l2 < 16) h0 = h0 + f * F16::load(loop_w[c][l2]);
                                    h1 = h1 + f * F16::load(loop_w[c][l2] + 16);
                                }
                                // Sixteen lanes of accumulators keep the two overlapping windows of neighboring p in separate, aligned stores.
                                float* const a = lanes[r & 15] + (r & ~15);
                                F16::store(a, F16::load(a) + h0 * F16::load(rp));
                                F16::store(a + 16, F16::load(a + 16) + h1 * F16::load(rp + 16));
                                if ((set >> s0) & 1) {
                                    kj[r - 1] = x[s0] * T.w_stack_open[s[p - 1]][cj][s[p]][q0] * rp[30];
                                    if (p >= 2) lj[r - 2] += x[s0] * T.w_bulge1 * T.w_stack_open[s[p - 2]][cj][s[p]][q0] * rp[29];
                                }
                                if ((set >> s1) & 1) lj[r - 1] += x[s1] * bulge1 * T.w_stack_open[s[p - 1]][cj][s[p]][q1] * rp[30];
                            }
                            if (any) for (int lane = 0; lane < 16; ++lane) { // element x of lane l is row l - 31 + x
                                float *const a = lanes[lane], *const d = lj + lane - 31;
                                for (int x = 0; x < TILE + 16; x += 16) { F16::store(d + x, F16::load(d + x) + F16::load(a + x)); F16::store(a + x, F16::all(0.0f)); }
                            }
                            // Multi-loop closure sum_{k > i} M2(k, j - 1) G[i] / G[k] and hairpins G[i] / G[j], swept upwards.
                            {
                                const float* const m2 = two[c];
                                float S = carry_s[c], F = carry_h[c], next = (top == i0 + TILE - 1 && top + 1 < j) ? below[c] : 0.0f;
                                for (int i = top; i >= i0; --i) {
                                    S += next;
                                    next = m2[i - i0];
                                    const float gi = (i < j0) ? (float)g[i] : step;
                                    S *= gi; F *= gi;
                                    lj[i - i0] += T.w_ml_close * S + hp[j - 1 - i] * F;
                                }
                                carry_s[c] = S; carry_h[c] = F;
                            }
                            for (size_t& e = known_end[c]; e > 0 && known[c][e - 1].i >= i0; --e) {
                                const Known& h = known[c][e - 1];
                                lj[h.i - i0] *= support(h.ratio, 1.0f);
                                kj[h.i - i0] *= support(h.ratio, h.inner);
                            }
                            const float* const term = term_room.p + (size_t)cj * N + i0;
                            const F16 u = F16::all(step);
                            for (int r = 0; r < TILE; r += 16) F16::store(value + r, (F16::load(lj + r) + F16::load(kj + r)) * F16::load(term + r) * u);
                            for (int i = i0; i <= std::min(top, j - 4); ++i) {
                                const float x = value[i - i0];
                                if (!(x > 0.0f)) continue;
                                const int t = rna_pair_type(s[i], cj);
                                const float w = x * T.w_ml_stem[t];
                                recent_room.p[(size_t)i * 64 + slot] = x * T.w_term[t];
                                recent[i] |= 1ull << slot;
                                if (i <= j0) open[c] += (double)w;
                                q.k.push_back(i); q.v.push_back(x); q.w.push_back(w);
                            }
                        }
                        // What reached above the tile waits for the next one.
                        std::memcpy(loops[c] + 64, loops[c], 32 * sizeof(float)); std::memset(loops[c], 0, 64 * sizeof(float));
                        std::memcpy(stack[c] + 64, stack[c], 32 * sizeof(float)); std::memset(stack[c], 0, 64 * sizeof(float));
                        q.end[I] = (int)q.k.size();

                        // Content that starts in this tile and ends at j: one more unpaired base, or one more stem (k, j) after content that ends at k - 1.
                        float* const a = more[c];
                        for (int K = I; K <= j / TILE; ++K) {
                            if (K > I && (K + 1) * TILE <= j0 + 1) continue;
                            for (int n = q.at[K]; n < q.end[K]; ++n) {
                                const int k = q.k[n];
                                if (k > j0) add_scaled(a, q.w[n], one[k - j0]);
                                else if (K == I && k > i0) add_scaled(a, q.w[n], cont + cell(k, I));
                            }
                        }
                        const F16 u = F16::all(step);
                        for (int r = 0; r < TILE; r += 16) {
                            const F16 x = F16::load(a + r);
                            F16::store(one[c + 1] + r, F16::load(one[c] + r) * u + x);
                            F16::store(two[c + 1] + r, F16::load(two[c] + r) * u + x);
                        }
                        for (int n = q.at[I]; n < q.end[I]; ++n) one[c + 1][q.k[n] - i0] += q.w[n];
                    }
                    for (int c = 0; c < nb; ++c) {
                        below[c] = two[c][0];
                        if (I <= (j0 + c + 1) / TILE) std::memcpy(cont + cell(j0 + c + 1, I), one[c + 1], sizeof one[0]);
                    }
                    std::memcpy(one_room.p + (1 - now) * N + i0, one[nb], sizeof one[0]);
                    std::memcpy(two_room.p + (1 - now) * N + i0, two[nb], sizeof two[0]);
                }

                // Exact G of the block: phi[c] = G[j0 + c] / guess.
                phi[0] = 1.0;
                double f = 1.0;
                bool good = true;
                for (int c = 0; c < nb; ++c) {
                    const Column& q = col[c];
                    double in = 0.0;
                    for (int K = (j0 + c) / TILE; K >= J; --K) for (int n = q.at[K]; n < q.end[K]; ++n) if (q.k[n] > j0) in += (double)q.w[n] * phi[q.k[n] - j0];
                    f += P[c + 1] * (open[c] + in);
                    phi[c + 1] = f / P[c + 1];
                    good = good && phi[c + 1] < 0x1p100 && phi[c + 1] > 0x1p-64;
                }
                if (!good && !safe) { // too far off: forget the block and redo it in the safe way
                    const int turn = j0 & 63;
                    const uint64_t cols = (1ull << nb) - 1, made = turn ? ((cols << turn) | (cols >> (64 - turn))) : cols;
                    for (uint64_t& r : recent) r &= ~made;
                    safe = true;
                    continue;
                }
                for (int c = 0; c < nb; ++c) { g[j0 + c] = phi[c] * P[c] / (phi[c + 1] * P[c + 1]); lnG[j0 + c + 1] = lnG[j0 + c] - std::log(g[j0 + c]); }
                for (int p = std::max(1, j0); p < j0 + nb; ++p) {
                    float* const r = near_room.p + (size_t)p * 32;
                    double x = 1.0;
                    for (int k = 1; k <= 31 && k <= p; ++k) { x *= g[p - k]; r[31 - k] = (float)x; }
                }
                {
                    alignas(64) float slot_f[64];
                    bool touched[4] = {};
                    for (float& x : slot_f) x = 1.0f;
                    for (int c = 0; c < nb; ++c) { slot_f[(j0 + c) & 63] = (float)(1.0 / phi[c + 1]); touched[((j0 + c) & 63) >> 4] = true; }
                    for (int p = 0; p < j0 + nb; ++p) {
                        if (!recent[p]) continue;
                        float* const x = recent_room.p + (size_t)p * 64;
                        const F16 row = F16::all((p > j0) ? (float)phi[p - j0] : 1.0f);
                        for (int r = 0; r < 4; ++r) if (touched[r]) F16::store(x + r * 16, F16::load(x + r * 16) * F16::load(slot_f + r * 16) * row);
                    }
                }
                for (int I = 0; I <= (j0 + nb - 1) / TILE; ++I) {
                    const int i0 = I * TILE;
                    alignas(64) float row_f[TILE];
                    for (int r = 0; r < TILE; ++r) row_f[r] = (i0 + r > j0 && i0 + r <= j0 + nb) ? (float)phi[i0 + r - j0] : 1.0f;
                    const F16 least = F16::all(TINY);
                    for (int c = 0; c < nb; ++c) {
                        if (I > (j0 + c + 1) / TILE) continue;
                        float* const m = cont + cell(j0 + c + 1, I);
                        const F16 x = F16::all((float)(1.0 / phi[c + 1]));
                        for (int r = 0; r < TILE; r += 16) F16::store(m + r, F16::at_least(F16::load(m + r) * (x * F16::load(row_f + r)), least));
                    }
                    const F16 x = F16::all((float)(1.0 / phi[nb]));
                    float *const m1 = one_room.p + (1 - now) * N + i0, *const m2 = two_room.p + (1 - now) * N + i0;
                    for (int r = 0; r < TILE; r += 16) {
                        F16::store(m1 + r, F16::load(m1 + r) * (x * F16::load(row_f + r)));
                        F16::store(m2 + r, F16::load(m2 + r) * (x * F16::load(row_f + r)));
                    }
                }
                now = 1 - now;
                for (int c = 0; c < nb; ++c) {
                    const int j = j0 + c;
                    const Column& q = col[c];
                    const float x = (float)(1.0 / phi[c + 1]);
                    double ext = g[j] * R[j];
                    pair_at[j] = pair_i.size();
                    for (int K = 0; K <= j / TILE; ++K) for (int n = q.at[K]; n < q.end[K]; ++n) {
                        const int i = q.k[n], t = rna_pair_type(s[i], s[j]);
                        const float v = q.v[n] * ((i > j0) ? (float)phi[i - j0] * x : x);
                        if (v < LEAST) continue;
                        pair_i.push_back(i); pair_v.push_back(v); pair_t.push_back((int8_t)t);
                        ext += (double)(v * T.w_term[t]) * R[i];
                    }
                    R[j + 1] = ext;
                    pair_at[j + 1] = pair_i.size();
                }
                rate = (lnG[j0 + nb] - lnG[j0]) / nb;
                j0 += nb;
                safe = false;
            }
        }
        out.ln_z = lnG[L] + std::log(R[L]);

        // ------------------------------------------------ outside ------------------------------------------------
        std::vector<double> U(L + 2, 0.0); // as in RnaFoldBeam
        U[L] = 1.0 / R[L];
        for (int j = L - 1; j >= 0; --j) {
            U[j] += g[j] * U[j + 1];
            for (size_t n = pair_at[j]; n < pair_at[j + 1]; ++n) U[pair_i[n]] += (double)(pair_v[n] * T.w_term[pair_t[n]]) * U[j + 1];
        }
        std::vector<float> pair_y(pair_i.size(), 0.0f);
        {
            const std::unique_ptr<Outside> work(new Outside());
            auto &outer = work->outer;
            auto &over = work->over;
            auto &am = work->am;
            auto &loop_w = work->loop_w;
            FloatRoom adj_room(triangle);                        // adjoint of the content, same layout
            FloatRoom y2_room(N);                                // adjoint of the content with >= 2 stems at the current column
            FloatRoom edge_room((size_t)tiles * 32 * TILE);      // outer pairs of the 31 columns right of the block, then `over` of the first of them
            float *const adj = adj_room.p, *const y2 = y2_room.p;
            std::vector<std::vector<Known>> known(OUTSIDE);
            std::vector<size_t> known_at(OUTSIDE, 0), next(OUTSIDE), from(OUTSIDE);
            float carry[OUTSIDE];
            for (int J = (L - 1) / OUTSIDE; J >= 0; --J) {
                const int j0 = J * OUTSIDE, nb = std::min(OUTSIDE, L - j0);
                for (int c = 0; c < nb; ++c) { next[c] = pair_at[j0 + c]; supported(j0 + c, known[c]); known_at[c] = 0; carry[c] = 0.0f; }
                std::memset(outer, 0, sizeof outer);
                std::memset(over, 0, sizeof over);
                for (int I = 0; I <= (j0 + nb - 1) / TILE; ++I) {
                    const int i0 = I * TILE;
                    float* const edge = edge_room.p + (size_t)I * 32 * TILE;
                    for (int c = 0; c < 31; ++c) std::memcpy(outer[OUTSIDE + c] + 32, edge + (size_t)c * TILE, TILE * sizeof(float));
                    std::memcpy(over[OUTSIDE] + 32, edge + 31 * TILE, TILE * sizeof(float));
                    for (int c = 0; c < OUTSIDE; ++c) { std::memset(outer[c] + 32, 0, TILE * sizeof(float)); std::memset(over[c] + 32, 0, TILE * sizeof(float)); }
                    std::memset(am, 0, sizeof am);
                    for (int c = nb - 1; c >= 0; --c) {
                        const int j = j0 + c;
                        const float gj = (float)g[j];
                        float *const oj = outer[c] + 32, *const vj = over[c] + 32; // row 0 of the tile
                        from[c] = next[c];
                        size_t e = next[c];
                        while (e < pair_at[j + 1] && pair_i[e] < i0 + TILE) ++e;
                        next[c] = e;
                        if (i0 > j) continue;
                        const float* const y1 = adj + cell(j + 1, I); // adjoint of the content that ends at j
                        for (int r = 0; r < TILE; r += 16) F16::store(am[c] + r, F16::load(y1 + r) + F16::load(y2 + i0 + r));

                        // Stems (k, j) inside multi-loops: first stem, or after content that starts in this tile (tiles above are added already).
                        for (size_t n = from[c]; n < e; ++n) {
                            const int k = pair_i[n];
                            const float w = T.w_ml_stem[pair_t[n]];
                            float y = pair_y[n] + y1[k - i0];
                            if (k > i0) y += join(adj + cell(k, I), cont + cell(k, I), am[c], pair_v[n] * w);
                            pair_y[n] = y * w;
                        }
                        // Stems in the row tiles below: those after content of this block now, the others together after the tile.
                        for (size_t n = pair_at[j + 1]; n > e && pair_i[n - 1] > j0; --n) pair_y[n - 1] += join(adj + cell(pair_i[n - 1], I), cont + cell(pair_i[n - 1], I), am[c], pair_v[n - 1] * T.w_ml_stem[pair_t[n - 1]]);
                        // Unpaired base j after content that ends at j - 1.
                        if (i0 < j) add_scaled(adj + cell(j, I), gj, y1);
                        for (int r = 0; r < TILE; r += 16) F16::store(y2 + i0 + r, F16::load(y2 + i0 + r) * F16::all(gj));

                        // Exterior loop, then the stacks, bulges and internal loops closed by the outer pairs of the next 31 columns.
                        if (e > from[c]) {
                            double x = 1.0;
                            for (int l2 = 0; l2 <= 30; ++l2) {
                                if (l2) x = (j + l2 < L) ? x * g[j + l2] : 0.0;
                                const F16 r = F16::all((float)x);
                                F16::store(loop_w[l2], r * F16::load(T.w_loop[l2]));
                                F16::store(loop_w[l2] + 16, r * F16::load(T.w_loop[l2] + 16));
                            }
                            const float *const o1 = outer[c + 1] + 32, *const o2 = outer[c + 2] + 32, *const v1 = over[c + 1] + 32;
                            const int far = std::min(30, L - 2 - j);
                            const uint8_t cj = s[j], c1 = s[j + 1], c2 = (j + 2 < L) ? s[j + 2] : (uint8_t)4;
                            const float r1 = (j + 1 < L) ? (float)g[j + 1] : 0.0f;
                            for (size_t n = from[c]; n < e; ++n) {
                                const int p = pair_i[n], r = p - i0;
                                const float t = T.w_term[pair_t[n]];
                                const float* const rp = near_room.p + (size_t)p * 32;
                                float y = pair_y[n] + t * (float)(R[p] * U[j + 1]);
                                F16 h0 = F16::all(0.0f), h1 = h0;
                                for (int l2 = 0; l2 <= far; ++l2) {
                                    const float* const d = outer[c + 1 + l2] + r + 1; // rows p - 31 .. p
                                    if (l2 < 16) h0 = h0 + F16::load(d) * F16::load(loop_w[l2]);
                                    h1 = h1 + F16::load(d + 16) * F16::load(loop_w[l2] + 16);
                                }
                                float z = F16::fold(h0 * F16::load(rp) + h1 * F16::load(rp + 16));
                                if (p >= 1) z += (v1[r - 1] * T.w_stack_open[s[p - 1]][c1][s[p]][cj] + o2[r - 1] * r1 * T.w_bulge1 * T.w_stack_open[s[p - 1]][c2][s[p]][cj]) * rp[30];
                                if (p >= 2) z += o1[r - 2] * T.w_bulge1 * T.w_stack_open[s[p - 2]][c1][s[p]][cj] * rp[29];
                                y += z * t;
                                pair_y[n] = y;
                                oj[r] = vj[r] = y * t * gj;
                            }
                        }
                        for (size_t& a = known_at[c]; a < known[c].size() && known[c][a].i < i0 + TILE; ++a) {
                            const Known& h = known[c][a];
                            oj[h.i - i0] *= support(h.ratio, 1.0f);
                            vj[h.i - i0] *= support(h.ratio, h.inner);
                        }
                        // Multi-loops closed by the pairs (i, j): adjoint of M2(k, j - 1) for k > i.
                        float S = carry[c]; // sum of outer pairs (i, j), i < k, * G[i] / G[k]
                        for (int k = i0; k < std::min(i0 + TILE, j); ++k) { y2[k] += T.w_ml_close * S; S = (S + oj[k - i0]) * (float)g[k]; }
                        carry[c] = S;
                    }
                    for (int c = 0; c < 31; ++c) std::memcpy(edge + (size_t)c * TILE, outer[c] + 32, TILE * sizeof(float));
                    std::memcpy(edge + 31 * TILE, over[0] + 32, TILE * sizeof(float));
                    for (auto& o : outer) std::memcpy(o, o + 64, 32 * sizeof(float));
                    for (auto& o : over) std::memcpy(o, o + 64, 32 * sizeof(float));
                    // Stems in the row tiles below, over content that starts in this tile and ends before the block.
                    for (int c = 0; c < nb; ++c) from[c] = next[c];
                    for (int K = I + 1; K * TILE <= j0; ++K) {
                        const size_t shift = tile(I, K) - (size_t)K * TILE * TILE;
                        for (int c = 0; c < nb; ++c) {
                            size_t n = from[c];
                            for (const size_t end = pair_at[j0 + c + 1]; n < end && pair_i[n] < (K + 1) * TILE && pair_i[n] <= j0; ++n)
                                pair_y[n] += join(adj + shift + (size_t)pair_i[n] * TILE, cont + shift + (size_t)pair_i[n] * TILE, am[c], pair_v[n] * T.w_ml_stem[pair_t[n]]);
                            from[c] = n;
                        }
                    }
                }
            }
        }
        write_arcs(out, min_arc_p, pair_at, pair_i, pair_v, pair_t, pair_y);
        return out;
    }
};

// Memory tile: up to this length every state is kept (about 100 MB), beyond it a beam.
static constexpr int EXACT_NT = 4096;

#if CLADON_PE_X86
__attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,avx2,popcnt"))) static RnaSeqFold fold_rna_v4(const uint8_t* s, int L, float p, const PairPrior* h) { return (L <= EXACT_NT) ? RnaFoldTiles<Vec512>::run(s, L, p, h) : RnaFoldBeam<Vec512>::run(s, L, p, h); }
__attribute__((target("avx2,popcnt"))) static RnaSeqFold fold_rna_v3(const uint8_t* s, int L, float p, const PairPrior* h) { return (L <= EXACT_NT) ? RnaFoldTiles<Vec256>::run(s, L, p, h) : RnaFoldBeam<Vec256>::run(s, L, p, h); }
#endif
static RnaSeqFold fold_rna_v1(const uint8_t* s, int L, float p, const PairPrior* h) { return (L <= EXACT_NT) ? RnaFoldTiles<Vec128>::run(s, L, p, h) : RnaFoldBeam<Vec128>::run(s, L, p, h); }

// Base-pair probabilities of one RNA, on its own or with what its homologs say (`prior`).
static inline RnaSeqFold fold_rna_mccaskill(const uint8_t* seq, int L, float min_arc_p = 0.005f, const PairPrior* prior = nullptr) {
#if CLADON_PE_X86
    static const int level = (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512vl"))
                           ? 4 : ((__builtin_cpu_supports("avx2") && __builtin_cpu_supports("popcnt")) ? 3 : 1);
    if (level == 4) return fold_rna_v4(seq, L, min_arc_p, prior);
    if (level == 3) return fold_rna_v3(seq, L, min_arc_p, prior);
#endif
    return fold_rna_v1(seq, L, min_arc_p, prior);
}

// Slice a whole-sequence RnaSeqFold onto a subsegment [from, to) (restricting arcs strictly inside [from, to)).
static inline RnaSeqFold slice_rna_fold(const RnaSeqFold& src, int from, int to) {
    RnaSeqFold sub;
    const int L = std::max(0, to - from);
    sub.L = L;
    sub.arc_off.assign(L + 1, 0);
    sub.p_left.assign(L, 0.0f);
    sub.p_right.assign(L, 0.0f);
    if (L <= 0 || from < 0 || to > src.L) return sub;

    for (int i = 0; i < L; ++i) {
        const int gi = from + i;
        for (int k = src.arc_off[gi]; k < src.arc_off[gi + 1]; ++k) {
            const auto& a = src.arcs[k];
            if (a.partner >= from && a.partner < to) {
                sub.arcs.push_back({a.partner - from, a.p, a.pair_type});
                if (a.partner > gi) sub.p_left[i] += a.p;
                else                sub.p_right[i] += a.p;
            }
        }
        sub.p_left[i]  = std::clamp(sub.p_left[i], 0.0f, 1.0f);
        sub.p_right[i] = std::clamp(sub.p_right[i], 0.0f, 1.0f);
        sub.arc_off[i + 1] = (int)sub.arcs.size();
    }
    return sub;
}

static inline double rna_null_pair_prob_ab(const double* piA, const double* piB) noexcept {
    double p = 0.0;
    for (int a = 0; a < 4; ++a) {
        const double pa = 0.5 * (piA[a] + piB[a]);
        for (int b = 0; b < 4; ++b) {
            if (rna_pair_type((uint8_t)a, (uint8_t)b) >= 0) p += pa * (0.5 * (piA[b] + piB[b]));
        }
    }
    return std::clamp(p, 1e-4, 0.99);
}

// Exact Reversible 16-State RNA Helix Dinucleotide CTMC derived analytically from Turner (2004) stacking free energies:
//   - Equilibrium helix enrichment kappa(ab) = sqrt(mean_inner w_stack_raw(ab, inner)) = exp(-mean_dG_stack(ab) / (2 * RT))
//   - Single-step canonical<->non-canonical fixation rate via exact Haldane-Bruno (1927) selection formula ln(kappa)/(kappa - 1)
//   - Double compensatory Watson-Crick/wobble substitution rate via Kramers breathing barrier 1 / sqrt(kappa_u * kappa_v)
//   - Evaluated at UnifiedSolver's MI-quadrature times (t_near, t_far); satisfies exact martingale sum_{cd} pi_c pi_d M_pair == 1!
struct RnaHelixCTMC {
    float M_pair[2][256]; // [0]=near, [1]=far, indexed by [anc_ab * 16 + qry_cd]

    void init(const double* pi4, double t_near, double t_far) noexcept {
        const TurnerTables& T = TurnerTables::instance();
        // Symmetric outer+inner Boltzmann half-stacking stability kappa_pt[0..5] from TurnerTables::w_stack
        // (averaging both outer & inner sides yields exact 5'<->3' symmetry kappa_pt[AU]==UA, GC==CG, GU==UG):
        double kappa_pt[6];
        for (int p = 0; p < 6; ++p) {
            double mean_boltz = 0.0;
            for (int q = 0; q < 6; ++q) mean_boltz += 0.5 * (T.w_stack[p][q] + T.w_stack[q][p]);
            mean_boltz /= 6.0;
            kappa_pt[p] = std::max(1.01, std::sqrt(mean_boltz));
        }

        double p4[4], s4 = 0.0;
        for (int a = 0; a < 4; ++a) { p4[a] = std::max(1e-3, pi4[a]); s4 += p4[a]; }
        for (int a = 0; a < 4; ++a) p4[a] /= s4;

        double kappa16[16], pi16[16], s16 = 0.0;
        for (int a = 0; a < 4; ++a) {
            for (int b = 0; b < 4; ++b) {
                const int u = 4 * a + b;
                const int pt = rna_pair_type((uint8_t)a, (uint8_t)b);
                kappa16[u] = (pt >= 0) ? kappa_pt[pt] : 1.0;
                pi16[u] = p4[a] * p4[b] * kappa16[u];
                s16 += pi16[u];
            }
        }
        for (int u = 0; u < 16; ++u) pi16[u] /= s16;

        double Q[16][16];
        for (int u = 0; u < 16; ++u) {
            const int a1 = u >> 2, b1 = u & 3;
            const int pt1 = rna_pair_type((uint8_t)a1, (uint8_t)b1);
            for (int v = 0; v < 16; ++v) {
                if (u == v) { Q[u][v] = 0.0; continue; }
                const int a2 = v >> 2, b2 = v & 3;
                const int pt2 = rna_pair_type((uint8_t)a2, (uint8_t)b2);
                const int ham = (a1 != a2 ? 1 : 0) + (b1 != b2 ? 1 : 0);
                double r = 0.0;
                if (ham == 1) {
                    if (pt1 >= 0 && pt2 >= 0) {
                        r = 1.0; // Neutral/near-neutral GU wobble bridge
                    } else {
                        // Exact Haldane-Bruno fixation factor ln(k)/(k - 1) across helix-breaking barrier:
                        const double km = std::max(kappa16[u], kappa16[v]);
                        r = (km > 1.0001) ? (std::log(km) / (km - 1.0)) : 1.0;
                    }
                } else {
                    if (pt1 >= 0 && pt2 >= 0) {
                        // Kramers transient-opening compensatory substitution rate 1 / sqrt(kappa_u * kappa_v):
                        r = 1.0 / std::sqrt(kappa16[u] * kappa16[v]);
                    } else {
                        const double km = kappa16[u] * kappa16[v];
                        r = 1.0 / (km * km + 16.0);
                    }
                }
                Q[u][v] = r * pi16[v];
            }
        }
        double rate = 0.0;
        for (int u = 0; u < 16; ++u) {
            double rsum = 0.0;
            for (int v = 0; v < 16; ++v) if (v != u) rsum += Q[u][v];
            Q[u][u] = -rsum;
            rate += pi16[u] * rsum;
        }
        const double inv_rate = (rate > 0.0) ? (1.0 / rate) : 1.0;

        double sq[16], isq[16], A[16][16], V[16][16];
        for (int u = 0; u < 16; ++u) { sq[u] = std::sqrt(pi16[u]); isq[u] = 1.0 / sq[u]; }
        for (int u = 0; u < 16; ++u) {
            for (int v = 0; v < 16; ++v) {
                A[u][v] = 0.5 * ((Q[u][v] * sq[u] * isq[v]) + (Q[v][u] * sq[v] * isq[u])) * inv_rate;
                V[u][v] = (u == v) ? 1.0 : 0.0;
            }
        }
        for (int sw = 0; sw < 24; ++sw) {
            double off = 0.0;
            for (int p = 0; p < 16; ++p)
                for (int q = p + 1; q < 16; ++q) off += A[p][q] * A[p][q];
            if (off < 1e-28) break;
            for (int p = 0; p < 16; ++p) {
                for (int q = p + 1; q < 16; ++q) {
                    const double apq = A[p][q];
                    if (std::fabs(apq) < 1e-16) continue;
                    const double tau = (A[q][q] - A[p][p]) / (2.0 * apq);
                    const double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                                  : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                    const double c = 1.0 / std::sqrt(1.0 + t * t), s = t * c;
                    A[p][p] -= t * apq; A[q][q] += t * apq; A[p][q] = A[q][p] = 0.0;
                    for (int k = 0; k < 16; ++k) {
                        if (k != p && k != q) {
                            const double akp = A[k][p], akq = A[k][q];
                            A[k][p] = A[p][k] = c * akp - s * akq;
                            A[k][q] = A[q][k] = s * akp + c * akq;
                        }
                        const double vkp = V[k][p], vkq = V[k][q];
                        V[k][p] = c * vkp - s * vkq;
                        V[k][q] = s * vkp + c * vkq;
                    }
                }
            }
        }

        const double times[2] = {std::max(0.02, t_near), std::max(0.10, t_far)};
        for (int ti = 0; ti < 2; ++ti) {
            double ev_t[16];
            for (int k = 0; k < 16; ++k) ev_t[k] = std::exp(std::min(0.0, A[k][k]) * times[ti]);
            for (int u = 0; u < 16; ++u) {
                double row_p[16], psum = 0.0;
                for (int v = 0; v < 16; ++v) {
                    double s = 0.0;
                    for (int k = 0; k < 16; ++k) s += V[u][k] * ev_t[k] * V[v][k];
                    row_p[v] = std::max(1e-9, s * isq[u] * sq[v]);
                    psum += row_p[v];
                }
                for (int v = 0; v < 16; ++v) {
                    row_p[v] /= psum;
                    const int c = v >> 2, d = v & 3;
                    M_pair[ti][u * 16 + v] = (float)(row_p[v] / (p4[c] * p4[d]));
                }
            }
        }
    }
};

} // namespace rna_struct
} // namespace cladon

#if defined(__clang__)
#pragma clang diagnostic pop
#pragma STDC FP_CONTRACT DEFAULT
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#pragma GCC pop_options
#endif
