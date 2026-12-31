#pragma once
// =================================================================================================
// Pair-HMM and Template-HMM forward-backward on 64 x 64 tiles, each tile with its own binary exponent.
//
// * One kernel for every length. Inside a tile values are plain doubles; between tiles only the exponent changes, so nothing
//   under- or overflows however long the sequences are and no log-space fallback is needed.
// * The forward pass keeps the lower and right edge of every tile (one byte per cell). The backward pass visits tiles in
//   reverse, reads from the edges how much posterior probability flows through a tile, and recomputes the inside of a tile only
//   when that flow is above FLOW_MIN. A long pair therefore costs about one forward sweep.
// * Every 64-row strip has its own column window, so the same kernel solves full matrices and narrow bands.
// The arithmetic (operation order, 8-lane grouping) is that of cladon_pair_engine.hpp; scaling by powers of two is exact.
// =================================================================================================
#include "cladon_pair_engine.hpp"

#include <type_traits>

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

namespace cladon {
namespace tiles {

using pairs::Gaps;
using pairs::Room;
using pairs::Sparse;
using pairs::TemplateSteps;
using std::vector;

#define CLADON_PE_ALWAYS __attribute__((always_inline)) inline
#define CLADON_PE_LAMBDA __attribute__((always_inline)) // a lambda does not inherit the instruction set of the function around it

static constexpr int TILE = 64;
static constexpr int PART = 8, PARTS = TILE / PART; // rows or columns that share one binary exponent on a tile's edge
static constexpr double FLOW_MIN = 0x1p-40; // posterior probability below which a tile cannot change a float result
static constexpr size_t EDGE_TILES = 16384; // memory tile: 64 MB of tile edges per problem, before they are kept in groups

// Eight double lanes in the registers the target really has.
struct D8x1 { typedef double T __attribute__((vector_size(64), aligned(64))); typedef float F __attribute__((vector_size(32), aligned(32))); static constexpr int n = 1, w = 8; };
struct D4x2 { typedef double T __attribute__((vector_size(32), aligned(32))); typedef float F __attribute__((vector_size(16), aligned(16))); static constexpr int n = 2, w = 4; };
struct D2x4 { typedef double T __attribute__((vector_size(16), aligned(16))); typedef float F __attribute__((vector_size(8), aligned(8))); static constexpr int n = 4, w = 2; };

template<class S> struct Vec8 {
    typename S::T x[S::n];
    CLADON_PE_INLINE Vec8 load(const double* p) { Vec8 r; std::memcpy(&r, p, 64); return r; }
    CLADON_PE_INLINE void store(double* p, const Vec8& a) { std::memcpy(p, &a, 64); }
    CLADON_PE_INLINE Vec8 all(double v) { Vec8 r; for (int k = 0; k < S::n; ++k) r.x[k] = typename S::T{} + v; return r; }
    CLADON_PE_INLINE Vec8 wide(const typename S::T& v) { Vec8 r; for (int k = 0; k < S::n; ++k) r.x[k] = v; return r; }
    CLADON_PE_INLINE Vec8 widen(const float* p) { Vec8 r; for (int k = 0; k < S::n; ++k) { typename S::F f; std::memcpy(&f, p + k * S::w, sizeof f); r.x[k] = __builtin_convertvector(f, typename S::T); } return r; }
    CLADON_PE_INLINE void narrow(float* p, const Vec8& a) { for (int k = 0; k < S::n; ++k) { const typename S::F f = __builtin_convertvector(a.x[k], typename S::F); std::memcpy(p + k * S::w, &f, sizeof f); } }
    template<int I, size_t... J> CLADON_PE_INLINE typename S::T splat(const typename S::T& a, std::index_sequence<J...>) { return __builtin_shufflevector(a, a, (int)(I + 0 * J)...); }
    CLADON_PE_INLINE typename S::T splat_first(const Vec8& a) { return splat<0>(a.x[0], std::make_index_sequence<S::w>{}); }
    CLADON_PE_INLINE typename S::T splat_last(const Vec8& a) { return splat<S::w - 1>(a.x[S::n - 1], std::make_index_sequence<S::w>{}); }
    CLADON_PE_INLINE void add_at(Vec8& a, int i, double v) { a.x[i / S::w][i % S::w] += v; }
    CLADON_PE_INLINE Vec8 max(const Vec8& a, const Vec8& b) { Vec8 r; for (int k = 0; k < S::n; ++k) r.x[k] = (a.x[k] > b.x[k]) ? a.x[k] : b.x[k]; return r; }
    CLADON_PE_INLINE Vec8 min(const Vec8& a, const Vec8& b) { Vec8 r; for (int k = 0; k < S::n; ++k) r.x[k] = (a.x[k] < b.x[k]) ? a.x[k] : b.x[k]; return r; }
    CLADON_PE_INLINE double top(const Vec8& a) { double t[8]; std::memcpy(t, &a, 64); double m = t[0]; for (int k = 1; k < 8; ++k) m = (t[k] > m) ? t[k] : m; return m; }
    CLADON_PE_INLINE double sum(const Vec8& a) { double t[8]; std::memcpy(t, &a, 64); return ((t[0] + t[1]) + (t[2] + t[3])) + ((t[4] + t[5]) + (t[6] + t[7])); }

    template<int R, size_t... I> CLADON_PE_INLINE typename S::T join(const typename S::T& a, const typename S::T& b, std::index_sequence<I...>) { return __builtin_shufflevector(a, b, (int)(R + I)...); }
    // Lanes move up by K; the K lowest come from the top of `low`.
    template<int K> CLADON_PE_INLINE Vec8 up(const Vec8& low, const Vec8& a) {
        Vec8 r;
        constexpr int Q = K / S::w, B = K % S::w;
        auto part = [&](int k) -> const typename S::T& { return (k < 0) ? low.x[S::n + k] : a.x[k]; };
        for (int k = 0; k < S::n; ++k) {
            if constexpr (B == 0) r.x[k] = part(k - Q);
            else r.x[k] = join<S::w - B>(part(k - Q - 1), part(k - Q), std::make_index_sequence<S::w>{});
        }
        return r;
    }
    // Lanes move down by K; the K highest come from the bottom of `high`.
    template<int K> CLADON_PE_INLINE Vec8 down(const Vec8& a, const Vec8& high) {
        Vec8 r;
        constexpr int Q = K / S::w, B = K % S::w;
        auto part = [&](int k) -> const typename S::T& { return (k >= S::n) ? high.x[k - S::n] : a.x[k]; };
        for (int k = 0; k < S::n; ++k) {
            if constexpr (B == 0) r.x[k] = part(k + Q);
            else r.x[k] = join<B>(part(k + Q), part(k + Q + 1), std::make_index_sequence<S::w>{});
        }
        return r;
    }
};
template<class S> CLADON_PE_INLINE Vec8<S> operator+(const Vec8<S>& a, const Vec8<S>& b) { Vec8<S> r; for (int k = 0; k < S::n; ++k) r.x[k] = a.x[k] + b.x[k]; return r; }
template<class S> CLADON_PE_INLINE Vec8<S> operator*(const Vec8<S>& a, const Vec8<S>& b) { Vec8<S> r; for (int k = 0; k < S::n; ++k) r.x[k] = a.x[k] * b.x[k]; return r; }

// Geometric gap run y[j] = x[j] + c y[j - 1] (or y[j + 1]) over eight lanes at a time. The carry y[7] = local[7] + c^8 carry is formed
// next to the lanes, by the same operations as lane 7, so that consecutive calls wait for one multiply-add only.
template<class S> struct Run {
    typedef Vec8<S> V;
    typedef typename S::T R;
    R c1, c2, c4, c8;
    V up_pow, down_pow;
    CLADON_PE_ALWAYS explicit Run(double c) {
        double u[8], x = 1.0;
        for (int k = 0; k < 8; ++k) { x *= c; u[k] = x; }
        c1 = R{} + c; c2 = R{} + c * c; c4 = R{} + (c * c) * (c * c); c8 = R{} + x;
        up_pow = V::load(u);
        std::reverse(u, u + 8);
        down_pow = V::load(u);
    }
    CLADON_PE_INLINE V times(const R& c, const V& a) { V r; for (int k = 0; k < S::n; ++k) r.x[k] = c * a.x[k]; return r; }
    CLADON_PE_ALWAYS V right(const V& x, R& carry) const {
        const V o = V::all(0.0);
        V y = x + times(c1, V::template up<1>(o, x));
        y = y + times(c2, V::template up<2>(o, y));
        y = y + times(c4, V::template up<4>(o, y));
        const V full = y + times(carry, up_pow);
        carry = V::splat_last(y) + carry * c8;
        return full;
    }
    CLADON_PE_ALWAYS V left(const V& x, R& carry) const {
        const V o = V::all(0.0);
        V y = x + times(c1, V::template down<1>(x, o));
        y = y + times(c2, V::template down<2>(y, o));
        y = y + times(c4, V::template down<4>(y, o));
        const V full = y + times(carry, down_pow);
        carry = V::splat_first(y) + carry * c8;
        return full;
    }
};

// Column windows, in blocks of 64 columns, one per strip of 64 rows. Consecutive windows overlap; the first starts at column 0
// and the last ends at the last column.
struct Windows {
    vector<int> lo, hi; // [lo, hi) per strip
    int widest() const { int w = 0; for (size_t s = 0; s < lo.size(); ++s) w = std::max(w, hi[s] - lo[s]); return w; }
    static Windows full(int rows, int cols) {
        Windows w;
        w.lo.assign((size_t)(rows + TILE - 1) / TILE, 0);
        w.hi.assign(w.lo.size(), (cols + TILE - 1) / TILE);
        return w;
    }
};

// Columns that an alignment touches in every strip of 64 rows, and the windows around it.
struct Path {
    int rows, cols;
    vector<int> first, last;
    Path(int r, int c) : rows(r), cols(c), first((size_t)(r + TILE - 1) / TILE, c), last(first.size(), -1) {}
    void add(int i, int j) { int &a = first[i / TILE], &b = last[i / TILE]; a = std::min(a, j); b = std::max(b, j); }
    // Every strip spans the columns it touches and reaches to its neighbors on both sides, so that a gap may lie anywhere between them;
    // `margin` blocks are added on either side.
    Windows windows(int margin) const {
        Windows w = Windows::full(rows, cols);
        const int ns = (int)first.size(), nb = (cols + TILE - 1) / TILE;
        int seen = 0;
        for (int s = 0; s < ns; ++s) { w.lo[s] = std::max(0, std::min(seen, first[s]) / TILE - margin); seen = std::max(seen, last[s]); }
        int next = cols - 1;
        for (int s = ns - 1; s >= 0; --s) { w.hi[s] = std::min(nb, std::max(next, last[s]) / TILE + 1 + margin); next = std::min(next, first[s]); }
        for (int s = ns - 2; s >= 0; --s) w.lo[s] = std::min(w.lo[s], w.lo[s + 1]);
        for (int s = 1; s < ns; ++s) w.hi[s] = std::max(w.hi[s], w.hi[s - 1]);
        return w;
    }
};

// Callback that writes match weights: out[r * wide + j] for rows i0 + r and columns j0 + j, 0 <= r < rows, 0 <= j < cols. Called per strip
// and per tile, so it costs nothing and keeps the kernels free of template parameters.
class Weights {
    const void* self;
    void (*call)(const void*, int, int, int, int, float*, size_t);
public:
    template<class F> Weights(const F& f) : self(&f), call([](const void* p, int i0, int rows, int j0, int cols, float* out, size_t wide) { (*static_cast<const F*>(p))(i0, rows, j0, cols, out, wide); }) {}
    void operator()(int i0, int rows, int j0, int cols, float* out, size_t wide) const { call(self, i0, rows, j0, cols, out, wide); }
};

struct Work {
    struct Exponents { // of the values on each part of a tile's lower and right edge, and of the largest value there
        int64_t low_e[PARTS], low_top[PARTS], side_e[PARTS], side_top[PARTS];
        bool steep; // match weights that may take a path out of the range of a double
    };
    Room<double> edge, inner, state;
    Room<float> emit, post;
    vector<Exponents> exps;
    vector<size_t> at;
};

// Expected numbers over the alignments of two sequences, gaps at the ends left out. Every opened gap closes again.
struct GapCounts { double match_steps = 0.0, open1 = 0.0, open2 = 0.0, more1 = 0.0, more2 = 0.0; };

// A positive number with an unbounded binary exponent.
struct Wide {
    double m = 0.0;
    int64_t e = 0;
    void norm() { if (m > 0.0 && (m > 0x1p300 || m < 0x1p-300)) { const int k = std::ilogb(m); m = std::ldexp(m, -k); e += k; } }
    double at(int64_t ref) const { return shift(m, e - ref); }
    static double shift(double v, int64_t k) { return (v == 0.0 || k < -2200) ? 0.0 : std::ldexp(v, (int)std::min<int64_t>(k, 2200)); }
};

// o m^k at k = 64 b (`at`) and k = 64 b - 1 (`before`).
struct Decay {
    vector<Wide> at, before;
    Decay(double o, double m, int n) : at(n + 1), before(n + 1) {
        at[0] = {o, 0};
        for (int b = 1; b <= n; ++b) {
            Wide v = at[b - 1];
            for (int t = 1; t < TILE; ++t) v.m *= m;
            before[b] = v;
            v.m *= m;
            v.norm();
            at[b] = v;
        }
    }
};

template<class S> struct Kernel {
    typedef Vec8<S> V;

    static constexpr int64_t NONE = std::numeric_limits<int64_t>::min() / 4; // exponent of "all zero"

    static CLADON_PE_ALWAYS int64_t exponent(double v) { uint64_t u; std::memcpy(&u, &v, 8); return (v > 0.0) ? (int64_t)((u >> 52) & 0x7FF) - 1023 : NONE; }
    static CLADON_PE_ALWAYS double power(int64_t k) { if (k < -1022) return 0.0; const uint64_t u = (uint64_t)(std::min<int64_t>(k, 1023) + 1023) << 52; double v; std::memcpy(&v, &u, 8); return v; }

    // ---------------------------------------------------------------------------------------------------------------------
    // Pair-HMM. Cell (i, j) aligns residues i and j; states M, X1, X2 (i against a gap), Y1, Y2 (j against a gap).
    //   T(i, j)  = go M + s1 (X1 + Y1) + s2 (X2 + Y2)        weight of all paths that may match (i + 1, j + 1) next
    //   M(i, j)  = e(i, j) T(i-1, j-1),   Xk(i, j) = ok M(i-1, j) + mk Xk(i-1, j),   Yk(i, j) = ok M(i, j-1) + mk Yk(i, j-1)
    // ---------------------------------------------------------------------------------------------------------------------
    struct PairCoef {
        double o1, o2, m1, m2, s1, s2, go;
        explicit PairCoef(const Gaps& g) : o1(g.open1), o2(g.open2), m1(g.more1), m2(g.more2), s1(1.0 - g.more1), s2(1.0 - g.more2), go(std::max(0.05, 1.0 - 2.0 * (g.open1 + g.open2))) {}
    };
    static constexpr int EDGE = 8 * TILE; // doubles kept per tile
    static constexpr size_t CELLS = (size_t)TILE * TILE;

    // A piece of a tile, COLS columns wide; all arrays keep the layout of the tile.
    // low: T, X1, X2, M of the row above (in), of the last row (out). side: T, M, Y1, Y2 left of each row (in), of the last column (out).
    // corner: T above and left of the first cell. f: M of all cells (KEEP = 1), then X1, X2, Y1, Y2 (KEEP = 2).
    template<int KEEP, int COLS> CLADON_PE_INLINE void pair_forward(const float* e, size_t wide, int bh, const PairCoef& c, const Run<S>& r1, const Run<S>& r2, double* low, double* side, double corner, double* f) {
        const V o1 = V::all(c.o1), o2 = V::all(c.o2), m1 = V::all(c.m1), m2 = V::all(c.m2), s1 = V::all(c.s1), s2 = V::all(c.s2), go = V::all(c.go);
        double *const T = low, *const X1 = low + TILE, *const X2 = low + 2 * TILE, *const M = low + 3 * TILE;
        double *const sT = side, *const sM = side + TILE, *const sY1 = side + 2 * TILE, *const sY2 = side + 3 * TILE;
        for (int r = 0; r < bh; ++r) {
            typename S::T c1 = typename S::T{} + sY1[r], c2 = typename S::T{} + sY2[r];
            V t_left = V::all(corner), m_left = V::all(sM[r]);
            corner = sT[r];
            for (int j = 0; j < COLS; j += 8) {
                const V tp = V::load(T + j), q = V::load(M + j);
                const V m = V::widen(e + (size_t)r * wide + j) * V::template up<1>(t_left, tp);
                const V x1 = o1 * q + m1 * V::load(X1 + j), x2 = o2 * q + m2 * V::load(X2 + j);
                const V ms = V::template up<1>(m_left, m);
                const V y1 = r1.right(o1 * ms, c1), y2 = r2.right(o2 * ms, c2);
                V::store(T + j, go * m + s1 * (x1 + y1) + s2 * (x2 + y2));
                V::store(X1 + j, x1); V::store(X2 + j, x2); V::store(M + j, m);
                if (KEEP) V::store(f + (size_t)r * TILE + j, m);
                if (KEEP == 2) {
                    double* const x = f + CELLS + (size_t)r * TILE + j;
                    V::store(x, x1); V::store(x + CELLS, x2); V::store(x + 2 * CELLS, y1); V::store(x + 3 * CELLS, y2);
                }
                t_left = tp; m_left = m;
            }
            sT[r] = T[COLS - 1]; sM[r] = M[COLS - 1]; sY1[r] = c1[0]; sY2[r] = c2[0];
        }
    }

    // under: U(i, j) = e(i, j) B_M(i, j), B_X1, B_X2 of the row below (in), of the tile's first row (out). side: per row, U one row down
    // in the first column to the right, B_Y1 and B_Y2 of that column (in); the same for the tile to the left (out).
    // COUNT adds the expected number of M -> M steps, and of openings and residues of either gap type, to `count`. Gaps at the ends of the
    // matrix are left out: rows against a gap in column last_col, columns against a gap in row last_row (-1: not in this tile).
    template<bool COUNT, int COLS> CLADON_PE_INLINE void pair_backward(const float* e, size_t wide, int bh, const PairCoef& c, const Run<S>& r1, const Run<S>& r2, double* under, double* side, int end_col, const double* f, double sc, float* post, size_t pwide, double* col_sum, double* row_sum, float* row_top, int last_col, int last_row, double* count) {
        const V o1 = V::all(c.o1), o2 = V::all(c.o2), m1 = V::all(c.m1), m2 = V::all(c.m2), s1 = V::all(c.s1), s2 = V::all(c.s2), go = V::all(c.go), vs = V::all(sc), zero = V::all(0.0), one = V::all(1.0);
        double *const U = under, *const X1 = under + TILE, *const X2 = under + 2 * TILE;
        double *const sU = side, *const sY1 = side + TILE, *const sY2 = side + 2 * TILE;
        V n_mm = zero, n_o1 = zero, n_o2 = zero, n_r1 = zero, n_r2 = zero;
        alignas(64) double inner_col[TILE];
        if (COUNT) for (int j = 0; j < COLS; ++j) inner_col[j] = (j == last_col) ? 0.0 : 1.0;
        for (int r = bh - 1; r >= 0; --r) {
            const V inner_row = V::all((r == last_row) ? 0.0 : 1.0);
            typename S::T c1 = typename S::T{} + sY1[r], c2 = typename S::T{} + sY2[r];
            V u_right = V::all(sU[r]);
            sU[r] = U[0];
            V rs = zero, rt = zero;
            for (int j = COLS - 8; j >= 0; j -= 8) {
                const V bu = V::load(U + j), u = V::template down<1>(bu, u_right), px1 = V::load(X1 + j), px2 = V::load(X2 + j);
                u_right = bu;
                V v1 = s1 * u, v2 = s2 * u, x1 = v1 + m1 * px1, x2 = v2 + m2 * px2, end = zero;
                if (r == bh - 1 && end_col >= j && end_col < j + 8) {
                    V::add_at(end, end_col - j, 1.0);
                    v1 = v1 + end; v2 = v2 + end; x1 = x1 + end; x2 = x2 + end;
                }
                const V k1 = V::wide(c1), k2 = V::wide(c2);
                const V y1 = r1.left(v1, c1), y2 = r2.left(v2, c2);
                const V m = go * u + o1 * (px1 + V::template down<1>(y1, k1)) + o2 * (px2 + V::template down<1>(y2, k2)) + end;
                const V p = V::min(V::max(V::load(f + (size_t)r * TILE + j) * m * vs, zero), one);
                if (COUNT) {
                    const V fm = V::load(f + (size_t)r * TILE + j) * vs, in_col = V::load(inner_col + j);
                    const double* const x = f + CELLS + (size_t)r * TILE + j;
                    n_mm = n_mm + fm * (go * u);
                    n_o1 = n_o1 + fm * o1 * (px1 * in_col + V::template down<1>(y1, k1) * inner_row);
                    n_o2 = n_o2 + fm * o2 * (px2 * in_col + V::template down<1>(y2, k2) * inner_row);
                    n_r1 = n_r1 + (V::load(x) * x1 * in_col + V::load(x + 2 * CELLS) * y1 * inner_row) * vs;
                    n_r2 = n_r2 + (V::load(x + CELLS) * x2 * in_col + V::load(x + 3 * CELLS) * y2 * inner_row) * vs;
                }
                V::store(col_sum + j, V::load(col_sum + j) + p);
                rs = rs + p; rt = V::max(rt, p);
                V::narrow(post + (size_t)r * pwide + j, p);
                V::store(U + j, V::widen(e + (size_t)r * wide + j) * m);
                V::store(X1 + j, x1); V::store(X2 + j, x2);
            }
            sY1[r] = c1[0]; sY2[r] = c2[0];
            row_sum[r] += V::sum(rs);
            row_top[r] = std::max(row_top[r], (float)V::top(rt));
        }
        if (COUNT) { count[0] += V::sum(n_mm); count[1] += V::sum(n_o1); count[2] += V::sum(n_o2); count[3] += V::sum(n_r1); count[4] += V::sum(n_r2); }
    }

    // ---------------------------------------------------------------------------------------------------------------------
    // Template-HMM. Row c = template column, position j = residues consumed (0 .. L). States F (match), D (delete), I1, I2 (insert after c).
    //   P = F + q1 I1 + q2 I2 of column c - 1
    //   F(c, j) = s(c, j) (mm P(j-1) + dm D(j-1)),   D(c, j) = md P(j) + dd D(j),   Ik(c, j) = ik (F + D)(c, j-1) + ek Ik(c, j-1)
    // ---------------------------------------------------------------------------------------------------------------------
    struct TplCoef {
        const TemplateSteps& t;
        double e1, e2, q1, q2;
        explicit TplCoef(const TemplateSteps& ts) : t(ts), e1(ts.e1), e2(ts.e2), q1(1.0 - ts.e1), q2(1.0 - ts.e2) {}
    };

    template<bool KEEP, int COLS> CLADON_PE_INLINE void tpl_forward(const float* e, size_t wide, int c0, int bh, const TplCoef& k, const Run<S>& r1, const Run<S>& r2, double* low, double* side, double p_corner, double d_corner, double* f) {
        const V q1 = V::all(k.q1), q2 = V::all(k.q2);
        double *const F = low, *const D = low + TILE, *const I1 = low + 2 * TILE, *const I2 = low + 3 * TILE;
        double *const sF = side, *const sD = side + TILE, *const s1 = side + 2 * TILE, *const s2 = side + 3 * TILE;
        for (int r = 0; r < bh; ++r) {
            const int c = c0 + r;
            const V mm = V::all(k.t.mm[c]), md = V::all(k.t.md[c]), dm = V::all(k.t.dm[c]), dd = V::all(k.t.dd[c]), i1 = V::all(k.t.i1[c + 1]), i2 = V::all(k.t.i2[c + 1]);
            V p_left = V::all(p_corner), d_left = V::all(d_corner), x_left = V::all(sF[r] + sD[r]);
            typename S::T c1 = typename S::T{} + s1[r], c2 = typename S::T{} + s2[r];
            p_corner = sF[r] + k.q1 * s1[r] + k.q2 * s2[r];
            d_corner = sD[r];
            for (int j = 0; j < COLS; j += 8) {
                const V p = V::load(F + j) + q1 * V::load(I1 + j) + q2 * V::load(I2 + j), d = V::load(D + j);
                const V nd = md * p + dd * d;
                const V nf = V::widen(e + (size_t)r * wide + j) * (mm * V::template up<1>(p_left, p) + dm * V::template up<1>(d_left, d));
                const V x = nf + nd, xs = V::template up<1>(x_left, x);
                V::store(F + j, nf); V::store(D + j, nd);
                V::store(I1 + j, r1.right(i1 * xs, c1)); V::store(I2 + j, r2.right(i2 * xs, c2));
                if (KEEP) V::store(f + (size_t)r * TILE + j, nf);
                p_left = p; d_left = d; x_left = x;
            }
            sF[r] = F[COLS - 1]; sD[r] = D[COLS - 1]; s1[r] = c1[0]; s2[r] = c2[0];
        }
    }

    // under: G(c, j) = s(c, j) B_F(c, j) and B_D of the row below (in), of the tile's first row (out). side: per row, G one row down in the
    // first position to the right, B_I1 and B_I2 there (in); the same for the tile to the left (out).
    template<int COLS> CLADON_PE_INLINE void tpl_backward(const float* e, size_t wide, int c0, int bh, const TplCoef& k, const Run<S>& r1, const Run<S>& r2, double* under, double* side, int end_col, const double* f, double sc, float* post, size_t pwide, double* col_sum) {
        const V q1 = V::all(k.q1), q2 = V::all(k.q2), vs = V::all(sc), zero = V::all(0.0), one = V::all(1.0);
        double *const G = under, *const D = under + TILE;
        double *const sG = side, *const s1 = side + TILE, *const s2 = side + 2 * TILE;
        for (int r = bh - 1; r >= 0; --r) {
            const int c = c0 + r + 1;
            const V mm = V::all(k.t.mm[c]), md = V::all(k.t.md[c]), dm = V::all(k.t.dm[c]), dd = V::all(k.t.dd[c]), i1 = V::all(k.t.i1[c]), i2 = V::all(k.t.i2[c]);
            typename S::T c1 = typename S::T{} + s1[r], c2 = typename S::T{} + s2[r];
            V g_right = V::all(sG[r]);
            sG[r] = G[0];
            for (int j = COLS - 8; j >= 0; j -= 8) {
                const V gv = V::load(G + j), u = V::template down<1>(gv, g_right), d = V::load(D + j);
                g_right = gv;
                const V x = mm * u + md * d;
                V v1 = q1 * x, v2 = q2 * x, end = zero;
                if (r == bh - 1 && end_col >= j && end_col < j + 8) { V::add_at(end, end_col - j, 1.0); v1 = v1 + end; v2 = v2 + end; }
                const V k1 = V::wide(c1), k2 = V::wide(c2);
                const V a1 = r1.left(v1, c1), a2 = r2.left(v2, c2);
                const V in = i1 * V::template down<1>(a1, k1) + i2 * V::template down<1>(a2, k2) + end;
                const V bf = x + in, bd = dm * u + dd * d + in;
                const V p = V::min(V::max(V::load(f + (size_t)r * TILE + j) * bf * vs, zero), one);
                V::store(col_sum + j, V::load(col_sum + j) + p);
                V::narrow(post + (size_t)r * pwide + j, p);
                V::store(G + j, V::widen(e + (size_t)r * wide + j) * bf);
                V::store(D + j, bd);
            }
            s1[r] = c1[0]; s2[r] = c2[0];
        }
    }

    // Edges of the tiles inside the windows. Lower edge: four arrays of the last row; right edge: four arrays of the last column.
    // Strips form groups. One group if all edges fit EDGE_TILES; otherwise about sqrt(strips) groups, of which only the last strip is
    // kept, and the backward pass computes a group again when it gets there: the same bits for one more forward sweep.
    struct Edges {
        const Windows& win;
        Work& w;
        double* v = nullptr;
        int strips, group, groups; // strips per group
        size_t base = 0;           // tiles set aside for the last strips of the groups
        size_t width(int s) const { return (size_t)(win.hi[s] - win.lo[s]); }
        Edges(const Windows& n, Work& k) : win(n), w(k), strips((int)n.lo.size()) {
            size_t all = 0, room = 0;
            for (int s = 0; s < strips; ++s) all += width(s);
            group = (all <= EDGE_TILES) ? strips : (int)std::ceil(std::sqrt((double)strips));
            groups = (strips + group - 1) / group;
            for (int g = 0; g < groups; ++g) {
                size_t sum = 0;
                for (int s = first(g); s < end(g); ++s) sum += width(s);
                room = std::max(room, sum);
                if (g + 1 < groups) base += width(end(g) - 1);
            }
            w.at.assign(strips, 0);
            v = w.edge.get((base + room) * EDGE + 8);
            w.exps.resize(base + room);
        }
        int first(int g) const { return g * group; }
        int end(int g) const { return std::min(strips, (g + 1) * group); }
        size_t kept(int g) const { size_t at = 0; for (int q = 0; q < g; ++q) at += width(end(q) - 1); return at; }
        void open(int g) {
            size_t at = base;
            for (int s = first(g); s < end(g); ++s) { w.at[s] = at; at += width(s); }
            if (g > 0) w.at[first(g) - 1] = kept(g - 1);
        }
        void close(int g) {
            if (g + 1 == groups) return;
            const int s = end(g) - 1;
            const size_t from = w.at[s], to = kept(g);
            std::memcpy(v + to * EDGE, v + from * EDGE, width(s) * EDGE * sizeof(double));
            std::copy_n(w.exps.begin() + (std::ptrdiff_t)from, width(s), w.exps.begin() + (std::ptrdiff_t)to);
        }
        CLADON_PE_ALWAYS bool has(int s, int b) const { return s >= 0 && b >= win.lo[s] && b < win.hi[s]; }
        CLADON_PE_ALWAYS double* low(int s, int b) const { return v + (w.at[s] + (size_t)(b - win.lo[s])) * EDGE; }
        CLADON_PE_ALWAYS double* side(int s, int b) const { return low(s, b) + 4 * TILE; }
        CLADON_PE_ALWAYS Work::Exponents& exps(int s, int b) const { return w.exps[w.at[s] + (size_t)(b - win.lo[s])]; }
        CLADON_PE_ALWAYS void keep(int s, int b, const int64_t* low_e, const int64_t* side_e, const double* lo, const double* sd) const {
            Work::Exponents& x = exps(s, b);
            settle(low(s, b), lo, 4, low_e, x.low_e, x.low_top);
            settle(side(s, b), sd, 4, side_e, x.side_e, x.side_top);
        }
    };
    // Values along one side of a tile: a few arrays of 64, each part with its own exponent.
    struct Line {
        const double* v = nullptr;
        int64_t e[PARTS], top[PARTS];
        Line() { clear(); }
        void clear() { std::fill_n(e, PARTS, (int64_t)0); std::fill_n(top, PARTS, NONE); }
        CLADON_PE_ALWAYS void set(const double* values, const int64_t* exps, const int64_t* tops) { v = values; std::copy_n(exps, PARTS, e); std::copy_n(tops, PARTS, top); }
    };
    CLADON_PE_INLINE int64_t shifted(int64_t top, int64_t e) { return top == NONE ? NONE : top + e; }
    CLADON_PE_INLINE int64_t part_top(const double* v, int n, int p) { V m = V::load(v + p * PART); for (int k = 1; k < n; ++k) m = V::max(m, V::load(v + k * TILE + p * PART)); return exponent(V::top(m)); }
    // Copies n arrays, every part scaled so that its largest value lies in [1, 2): products of two edges then stay in range.
    CLADON_PE_INLINE void settle_part(double* to, const double* v, int n, int p, int64_t E, int64_t& e, int64_t& top) {
        const int64_t t = part_top(v, n, p);
        const V f = V::all(t == NONE ? 0.0 : power(-t));
        for (int k = 0; k < n; ++k) V::store(to + k * TILE + p * PART, V::load(v + k * TILE + p * PART) * f);
        e = (t == NONE) ? 0 : E + t;
        top = (t == NONE) ? NONE : e;
    }
    CLADON_PE_INLINE void settle(double* to, const double* v, int n, const int64_t* E, int64_t* e, int64_t* top) { for (int p = 0; p < PARTS; ++p) settle_part(to, v, n, p, E[p], e[p], top[p]); }

    // Brings what enters a piece of a tile, rows r0 .. r0 + size - 1 and columns c0 .. c0 + size - 1, to one scale at which the largest value
    // lies in [1, 2), and returns its exponent. low: NL arrays above (or below) it; side: NS arrays beside it; corner: NC single values.
    template<int NL, int NS, int NC> CLADON_PE_INLINE int64_t merge(double* low, const Line& above, double* side, const Line& beside, int r0, int c0, int size, double* corner, int64_t corner_e) {
        int64_t E = NONE;
        for (int k = 0; k < size / PART; ++k) E = std::max({E, above.top[c0 / PART + k], beside.top[r0 / PART + k]});
        double c = 0.0;
        for (int k = 0; k < NC; ++k) c = std::max(c, corner[k]);
        if (c > 0.0) E = std::max(E, corner_e + exponent(c));
        if (E == NONE) E = 0;
        auto bring = [&](double* to, const Line& from, int p, int n) CLADON_PE_LAMBDA {
            const V f = V::all(from.top[p] == NONE ? 0.0 : power(from.e[p] - E));
            for (int k = 0; k < n; ++k) { double* const d = to + k * TILE + p * PART; V::store(d, from.top[p] == NONE ? V::all(0.0) : V::load(from.v + k * TILE + p * PART) * f); }
        };
        for (int k = 0; k < size / PART; ++k) { bring(low, above, c0 / PART + k, NL); bring(side, beside, r0 / PART + k, NS); }
        for (int k = 0; k < NC; ++k) corner[k] *= power(corner_e - E);
        return E;
    }
    // A double leaves room for 2^1000 more, or less. A tile is done in one piece if no path can gain more than 2^RANGE inside it and the
    // values that enter do not differ by more. Otherwise it is done in pieces of 8 x 8 cells, each at its own scale: eight match weights of
    // 2^115, more than exp_of returns, still fit. A value that merge() drops there was 2^1000 smaller than another one entering the same
    // 8 x 8 cells; whatever path it leads to, the other can join within those cells at a loss of less than 2^940.
    static constexpr int64_t RANGE = 900;
    CLADON_PE_INLINE bool narrow(const Line& a, const Line& b, int64_t corner) {
        int64_t most = corner, least = (corner == NONE) ? std::numeric_limits<int64_t>::max() : corner;
        for (int p = 0; p < PARTS; ++p) for (const int64_t t : {a.top[p], b.top[p]}) if (t != NONE) { most = std::max(most, t); least = std::min(least, t); }
        return most == NONE || most - least <= RANGE;
    }
    CLADON_PE_INLINE bool steep(const float* e, size_t wide, int bh) { // no path gains more than the product of the largest weights of all rows
        pairs::F16 m[TILE], top{};
        for (int r = 0; r < bh; ++r) {
            pairs::F16 t{};
            for (int j = 0; j < TILE; j += 16) { const pairs::F16 x = pairs::vload<pairs::F16>(e + (size_t)r * wide + j); t = x > t ? x : t; }
            m[r] = t;
            top = t > top ? t : top;
        }
        float all = 0.0f;
        for (int k = 0; k < 16; ++k) all = std::max(all, top[k]);
        if (all <= 0x1p14f) return false; // 64 x 14 < RANGE
        int64_t gain = 0;
        for (int r = 0; r < bh; ++r) {
            float t = 0.0f;
            for (int k = 0; k < 16; ++k) t = std::max(t, m[r][k]);
            gain += std::max<int64_t>(0, exponent((double)t) + 1);
        }
        return gain > RANGE;
    }

    // ---------------------------------------------------------------------------------------------------------------------
    // The two models, as sweep() sees them: match weights, what enters from outside the matrix, kernels, weight that crosses an edge.
    // ---------------------------------------------------------------------------------------------------------------------
    template<bool COUNT> struct PairModel {
        static constexpr int UNDER = 3;           // arrays that the backward kernel passes up
        static constexpr int FIRST = 0;           // column of the first residue
        static constexpr int KEEP = COUNT ? 2 : 1, KEEP_LAST = 2; // states that the forward kernel keeps for the backward one, and for total()
        static constexpr bool ENDS_INSIDE = true; // total() reads the states of the last cell, not the lower edge
        const int rows, cols;
        const Weights& emit;
        const PairCoef c;
        const Run<S> run1, run2;
        const Decay gap1, gap2;
        Sparse& out;
        GapCounts* const counts;
        double tally[5] = {}, sum_top = 0.0, sum_score = 0.0, row_sum[TILE];
        float row_top[TILE];

        PairModel(int A, int B, const Weights& e, const Gaps& g, Sparse& o, GapCounts* n)
            : rows(A), cols(B), emit(e), c(g), run1(c.m1), run2(c.m2), gap1(c.o1, c.m1, std::max(A, B) / TILE + 1), gap2(c.o2, c.m2, std::max(A, B) / TILE + 1), out(o), counts(n) {
            out.alone_x.assign(A, 1.0f); out.alone_y.assign(B, 1.0f);
        }
        // T outside the matrix, after a leading gap: s1 a m1^k + s2 b m2^k.
        int64_t lead(const Wide& a, const Wide& b, int n, double* p) const {
            const int64_t ref = std::max(a.e, b.e);
            double x = a.at(ref), y = b.at(ref);
            for (int k = 0; k < n; ++k) { p[k] = c.s1 * x + c.s2 * y; x *= c.m1; y *= c.m2; }
            return ref;
        }
        int64_t above(int b, double* v) const { return lead(gap1.at[b], gap2.at[b], TILE, v); }
        int64_t beside(int s, int n, double* v) const { return lead(gap1.at[s], gap2.at[s], n, v); }
        int64_t corner(int s, int b, double* k) const { if (s + b == 0) { k[0] = 1.0; return 0; } return lead(gap1.before[s + b], gap2.before[s + b], 1, k); }
        CLADON_PE_ALWAYS void corner_of(const double* v, double* k) const { k[0] = v[0]; }

        template<int MODE, int COLS> CLADON_PE_ALWAYS void forward(const float* e, size_t wide, int, int n, double* low, double* side, const double* k, double* f) const {
            pair_forward<MODE, COLS>(e, wide, n, c, run1, run2, low, side, k[0], f);
        }
        double total(const double* f, const double*) const { return f[0] + f[CELLS] + f[2 * CELLS] + f[3 * CELLS] + f[4 * CELLS]; }
        template<int COLS> CLADON_PE_ALWAYS void backward(const float* e, int i, int n, int j, double* under, double* side, int end_col, const double* f, double sc, float* post, size_t pwide, double* col_sum) {
            pair_backward<COUNT, COLS>(e, TILE, n, c, run1, run2, under, side, end_col, f, sc, post, pwide, col_sum, row_sum + i % TILE, row_top + i % TILE, cols - 1 - j, rows - 1 - i, tally);
        }
        // Over the lower edge: diagonal step after column j; everything else within a part. Over the right edge: within a part.
        CLADON_PE_ALWAYS double step(const double* lo, int) const { return lo[0]; }
        CLADON_PE_ALWAYS double below(const double* lo, const double* ub, int) const {
            const V m = V::load(lo + 3 * TILE);
            return V::sum(V::load(lo) * V::template down<1>(V::load(ub), V::all(0.0)) + (V::all(c.o1) * m + V::all(c.m1) * V::load(lo + TILE)) * V::load(ub + TILE) + (V::all(c.o2) * m + V::all(c.m2) * V::load(lo + 2 * TILE)) * V::load(ub + 2 * TILE));
        }
        CLADON_PE_ALWAYS double across(const double* sd, const double* nx, int, int) const {
            const V m = V::load(sd + TILE);
            return V::sum(V::load(sd) * V::load(nx) + (V::all(c.o1) * m + V::all(c.m1) * V::load(sd + 2 * TILE)) * V::load(nx + TILE) + (V::all(c.o2) * m + V::all(c.m2) * V::load(sd + 3 * TILE)) * V::load(nx + 2 * TILE));
        }

        void strip_begins() { std::memset(row_sum, 0, sizeof row_sum); std::memset(row_top, 0, sizeof row_top); }
        void tile_done(const float* e, const float* post, size_t pwide, int n) { // expected score, while the weights are at hand
            for (int r = 0; r < n; ++r) if (row_top[r] > 1e-5f) {
                const float *er = e + (size_t)r * TILE, *pr = post + (size_t)r * pwide;
                for (int j = 0; j < TILE; ++j) if (pr[j] > 1e-5f) sum_score += (double)pr[j] * std::log((double)er[j]);
            }
        }
        void strip_done(int i0, int n) {
            for (int r = n - 1; r >= 0; --r) {
                out.alone_x[i0 + r] = (float)std::clamp(1.0 - row_sum[r], 0.0, 1.0);
                sum_top += (row_top[r] > 1e-5f) ? row_top[r] : 0.0f;
            }
        }
        void done(const double* col_sum) {
            if (counts) *counts = {tally[0], tally[1], tally[2], std::max(0.0, tally[3] - tally[1]), std::max(0.0, tally[4] - tally[2])};
            for (int j = 0; j < cols; ++j) out.alone_y[j] = (float)std::clamp(1.0 - col_sum[j], 0.0, 1.0);
            out.mean_max_p = (float)(sum_top / std::max(1, rows));
            out.exp_score_per_res = (float)(sum_score / std::max(1, std::min(rows, cols)));
        }
    };

    struct TemplateModel { // rows are template columns, columns are positions 0 .. L: position j holds residue j - 1
        static constexpr int UNDER = 2, FIRST = 1, KEEP = 1, KEEP_LAST = 1;
        static constexpr bool ENDS_INSIDE = false;
        const int rows, cols;
        const Weights& emit;
        const TplCoef k;
        const Run<S> run1, run2;
        const Decay ins1, ins2; // leading inserts: ik ek^(j - 1), j >= 1
        vector<double>& mass;

        TemplateModel(int M, int L, const Weights& e, const TemplateSteps& ts, vector<double>& m)
            : rows(M), cols(L + 1), emit(e), k(ts), run1(k.e1), run2(k.e2), ins1(ts.i1[0] / k.e1, k.e1, L / TILE + 2), ins2(ts.i2[0] / k.e2, k.e2, L / TILE + 2), mass(m) {}
        int64_t lead(const Wide& a, const Wide& b, int n, double* p1, double* p2) const {
            const int64_t ref = std::max(a.e, b.e);
            double x = a.at(ref), y = b.at(ref);
            for (int t = 0; t < n; ++t) { p1[t] = x; p2[t] = y; x *= k.e1; y *= k.e2; }
            return ref;
        }
        int64_t above(int b, double* v) const {
            const int64_t e = lead(ins1.at[b], ins2.at[b], TILE, v + 2 * TILE, v + 3 * TILE);
            if (b == 0) { v[0] = 1.0; v[2 * TILE] = v[3 * TILE] = 0.0; }
            return e;
        }
        int64_t beside(int, int, double*) const { return 0; }
        int64_t corner(int s, int b, double* q) const {
            if (s > 0 || b == 0) return 0;
            double x, y;
            const int64_t e = lead(ins1.before[b], ins2.before[b], 1, &x, &y);
            q[0] = k.q1 * x + k.q2 * y;
            return e;
        }
        CLADON_PE_ALWAYS double through(const double* v) const { return v[0] + k.q1 * v[2 * TILE] + k.q2 * v[3 * TILE]; } // P
        CLADON_PE_ALWAYS void corner_of(const double* v, double* q) const { q[0] = through(v); q[1] = v[TILE]; }

        template<int MODE, int COLS> CLADON_PE_ALWAYS void forward(const float* e, size_t wide, int row, int n, double* low, double* side, const double* q, double* f) const {
            tpl_forward<MODE, COLS>(e, wide, row, n, k, run1, run2, low, side, q[0], q[1], f);
        }
        double total(const double*, const double* low) const { return low[0] + low[TILE] + low[2 * TILE] + low[3 * TILE]; }
        template<int COLS> CLADON_PE_ALWAYS void backward(const float* e, int row, int n, int, double* under, double* side, int end_col, const double* f, double sc, float* post, size_t pwide, double* col_sum) {
            tpl_backward<COLS>(e, TILE, row, n, k, run1, run2, under, side, end_col, f, sc, post, pwide, col_sum);
        }
        CLADON_PE_ALWAYS double step(const double* lo, int next) const { return k.t.mm[next] * through(lo) + k.t.dm[next] * lo[TILE]; }
        CLADON_PE_ALWAYS double below(const double* lo, const double* ub, int next) const {
            double q = 0.0;
            for (int j = 0; j < PART; ++j) {
                if (j + 1 < PART) q += step(lo + j, next) * ub[j + 1];
                q += (k.t.md[next] * through(lo + j) + k.t.dd[next] * lo[TILE + j]) * ub[TILE + j];
            }
            return q;
        }
        CLADON_PE_ALWAYS double across(const double* sd, const double* nx, int row, int n) const {
            double q = 0.0;
            for (int r = 0; r < n; ++r) {
                const int c = row + r + 1;
                const double x = sd[r] + sd[TILE + r];
                q += (k.t.mm[c] * through(sd + r) + k.t.dm[c] * sd[TILE + r]) * nx[r] + (k.t.i1[c] * x + k.e1 * sd[2 * TILE + r]) * nx[TILE + r] + (k.t.i2[c] * x + k.e2 * sd[3 * TILE + r]) * nx[2 * TILE + r];
            }
            return q;
        }
        void strip_begins() {}
        void tile_done(const float*, const float*, size_t, int) {}
        void strip_done(int, int) {}
        void done(const double* col_sum) { for (int j = 1; j < cols; ++j) mass[j - 1] = col_sum[j]; }
    };

    // Rows and entries were appended from the end.
    static void flip(Sparse& out, int rows) {
        std::reverse(out.col.begin(), out.col.end());
        std::reverse(out.p.begin(), out.p.end());
        const int all = (int)out.col.size();
        out.start[rows] = 0;
        for (int i = 0; i < rows; ++i) out.start[i] = all - out.start[i];
        for (int i = rows; i > 0; --i) out.start[i] = out.start[i - 1];
        out.start[0] = 0;
    }

    // Forward-backward over the windows. Returns the largest posterior mass that runs through a border block of a window where the window
    // does not end at the edge of the matrix.
    template<class Model> CLADON_PE_INLINE double sweep(Model& m, const Windows& win, float least, Sparse& out, Work& w) {
        const int R = m.rows, C = m.cols, ns = (R + TILE - 1) / TILE, nb = (C + TILE - 1) / TILE, last = (C - 1) % TILE;
        constexpr int UNDER = Model::UNDER;
        Edges edge(win, w);
        const size_t pwide = (size_t)win.widest() * TILE;
        float* const em = w.emit.get((size_t)TILE * pwide);
        double* const f = w.inner.get(5 * CELLS);
        auto evaluate = [&](int s, int b0, int b1, float* dst, size_t wide) CLADON_PE_LAMBDA {
            const int i0 = s * TILE, bh = std::min(R - i0, TILE), p0 = b0 * TILE, skip = (b0 == 0) ? Model::FIRST : 0, n = std::min(C, b1 * TILE) - p0;
            if (n > skip) m.emit(i0, bh, p0 + skip - Model::FIRST, n - skip, dst + skip, wide);
            for (int r = 0; r < bh; ++r) {
                float* const row = dst + (size_t)r * wide;
                for (int j = 0; j < skip; ++j) row[j] = 0.0f;
                if ((size_t)n < wide) std::memset(row + n, 0, (wide - n) * sizeof(float));
            }
        };

        // ------------------------------------------------------- forward --------------------------------------------------------
        alignas(64) double low[4 * TILE], side[4 * TILE], out_up[4 * TILE], out_left[4 * TILE];
        int64_t low_e[PARTS], side_e[PARTS], inside_e[PARTS][PARTS]; // exponents of the edges, and of every piece
        bool whole = true;                                          // the tile was done in one piece
        auto tile_forward = [&](auto mode, int s, int b, const float* e, size_t wide, bool in_pieces) CLADON_PE_LAMBDA {
            constexpr int MODE = decltype(mode)::value;
            const int i0 = s * TILE, bh = std::min(R - i0, TILE);
            Line up, left;
            double corner[2] = {0.0, 0.0};
            int64_t corner_e = 0;
            auto from_outside = [&](Line& l, double* v, int64_t E) CLADON_PE_LAMBDA { l.v = v; for (int p = 0; p < PARTS; ++p) { l.e[p] = E; l.top[p] = shifted(part_top(v, 4, p), E); } };
            if (s == 0) { std::memset(out_up, 0, sizeof out_up); from_outside(up, out_up, m.above(b, out_up)); }
            else if (edge.has(s - 1, b)) { const auto& x = edge.exps(s - 1, b); up.set(edge.low(s - 1, b), x.low_e, x.low_top); }
            if (b == 0) { std::memset(out_left, 0, sizeof out_left); from_outside(left, out_left, m.beside(s, bh, out_left)); }
            else if (edge.has(s, b - 1)) { const auto& x = edge.exps(s, b - 1); left.set(edge.side(s, b - 1), x.side_e, x.side_top); }
            if (s == 0 || b == 0) corner_e = m.corner(s, b, corner);
            else if (edge.has(s - 1, b - 1)) { m.corner_of(edge.low(s - 1, b - 1) + TILE - 1, corner); corner_e = edge.exps(s - 1, b - 1).low_e[PARTS - 1]; }
            const double c = std::max(corner[0], corner[1]);
            whole = !in_pieces && !edge.exps(s, b).steep && narrow(up, left, c > 0.0 ? corner_e + exponent(c) : NONE);
            if (whole) {
                const int64_t E = merge<4, 4, 2>(low, up, side, left, 0, 0, TILE, corner, corner_e);
                m.template forward<MODE, TILE>(e, wide, i0, bh, low, side, corner, f);
                std::fill_n(low_e, PARTS, E); std::fill_n(side_e, PARTS, E); std::fill_n(&inside_e[0][0], PARTS * PARTS, E);
                return;
            }
            std::memset(side, 0, sizeof side);
            std::fill_n(side_e, PARTS, (int64_t)0);
            for (int r0 = 0; r0 < bh; r0 += PART) {
                const int p = r0 / PART;
                Line beside = left;
                if (r0 > 0) { corner[0] = corner[1] = 0.0; if (left.top[p - 1] != NONE) m.corner_of(left.v + r0 - 1, corner); corner_e = left.e[p - 1]; }
                for (int c0 = 0; c0 < TILE; c0 += PART) {
                    const int q = c0 / PART;
                    double next[2] = {0.0, 0.0}; // above and left of the next piece
                    const int64_t next_e = up.e[q];
                    if (up.top[q] != NONE) m.corner_of(up.v + c0 + PART - 1, next);
                    const int64_t E = merge<4, 4, 2>(low, up, side, beside, r0, c0, PART, corner, corner_e);
                    m.template forward<MODE, PART>(e + (size_t)r0 * wide + c0, wide, i0 + r0, std::min(PART, bh - r0), low + c0, side + r0, corner, f + (size_t)r0 * TILE + c0);
                    inside_e[p][q] = E;
                    settle_part(low, low, 4, q, E, up.e[q], up.top[q]);
                    settle_part(side, side, 4, p, E, beside.e[p], beside.top[p]);
                    beside.v = side;
                    corner[0] = next[0]; corner[1] = next[1]; corner_e = next_e;
                }
                side_e[p] = beside.e[p];
                up.v = low;
            }
            std::copy_n(up.e, PARTS, low_e);
        };
        auto forward = [&](int g) CLADON_PE_LAMBDA {
            edge.open(g);
            for (int s = edge.first(g); s < edge.end(g); ++s) {
                const size_t wide = edge.width(s) * TILE;
                evaluate(s, win.lo[s], win.hi[s], em, wide);
                for (int b = win.lo[s]; b < win.hi[s]; ++b) {
                    const float* const e = em + (size_t)(b - win.lo[s]) * TILE;
                    edge.exps(s, b).steep = steep(e, wide, std::min(R - s * TILE, TILE));
                    tile_forward(std::integral_constant<int, 0>{}, s, b, e, wide, false);
                    edge.keep(s, b, low_e, side_e, low, side);
                }
            }
        };
        for (int g = 0; g < edge.groups; ++g) { forward(g); edge.close(g); }
        tile_forward(std::integral_constant<int, Model::KEEP_LAST>{}, ns - 1, nb - 1, em + (size_t)(nb - 1 - win.lo[ns - 1]) * TILE, edge.width(ns - 1) * TILE, false);
        const double z = m.total(f + (size_t)((R - 1) % TILE) * TILE + last, low + last);
        const int64_t ez = Model::ENDS_INSIDE ? inside_e[(R - 1) % TILE / PART][last / PART] : low_e[last / PART];
        if (!(z > 0.0) || !std::isfinite(z)) { out.log_z = -1e300; return 0.0; }
        out.log_z = std::log(z) + (double)ez * 0.693147180559945309417;
        const double inverse = 1.0 / z;

        // ------------------------------------------------------- backward -------------------------------------------------------
        double* const state = w.state.get((size_t)nb * TILE * (UNDER + 1));
        double* const col_sum = state + (size_t)nb * TILE * UNDER;
        std::memset(col_sum, 0, (size_t)nb * TILE * sizeof(double));
        vector<Line> under(nb); // the row below the current strip, per block
        for (int b = 0; b < nb; ++b) under[b].v = state + (size_t)b * TILE * UNDER;
        float* const post = w.post.get((size_t)TILE * pwide);
        alignas(64) double beside_v[3 * TILE], bu[3 * TILE], bs[3 * TILE];
        double border = 0.0;
        vector<int> active;
        for (int g = edge.groups - 1; g >= 0; --g) {
            if (g + 1 < edge.groups) forward(g);
            for (int s = edge.end(g) - 1; s >= edge.first(g); --s) {
                const int i0 = s * TILE, bh = std::min(R - i0, TILE);
                m.strip_begins();
                active.clear();
                Line right; // what the tile to the right hands over
                right.v = beside_v;
                auto pass_corner = [&](int b) CLADON_PE_LAMBDA { // only the diagonal step into the first cell of block b in the strip below
                    const double u = (under[b].top[0] == NONE) ? 0.0 : under[b].v[0];
                    std::memset(beside_v, 0, sizeof beside_v);
                    right.clear();
                    beside_v[bh - 1] = u;
                    right.e[(bh - 1) / PART] = under[b].e[0];
                    if (u > 0.0) right.top[(bh - 1) / PART] = under[b].e[0] + exponent(u);
                };
                if (win.hi[s] < nb && s + 1 < ns && edge.has(s + 1, win.hi[s])) pass_corner(win.hi[s]);
                for (int b = win.hi[s] - 1; b >= win.lo[s]; --b) {
                    double* const ub = state + (size_t)b * TILE * UNDER;
                    Line& bottom = under[b];
                    const bool is_end = (s == ns - 1 && b == nb - 1);
                    const auto& x = edge.exps(s, b);
                    const double *const lo = edge.low(s, b), *const sd = edge.side(s, b);
                    double flow = is_end ? 1.0 : 0.0; // posterior mass that leaves the tile through its lower and right edge
                    for (int p = 0; p < PARTS; ++p) {
                        const int j = p * PART;
                        if (x.low_top[p] != NONE) {
                            if (bottom.top[p] != NONE) flow += Wide::shift(m.below(lo + j, ub + j, i0 + bh) * inverse, x.low_e[p] + bottom.e[p] - ez);
                            if (p + 1 < PARTS && bottom.top[p + 1] != NONE) flow += Wide::shift(m.step(lo + j + PART - 1, i0 + bh) * ub[j + PART] * inverse, x.low_e[p] + bottom.e[p + 1] - ez);
                        }
                        if (right.top[p] != NONE && x.side_top[p] != NONE) flow += Wide::shift(m.across(sd + j, beside_v + j, i0 + j, std::min(PART, bh - j)) * inverse, x.side_e[p] + right.e[p] - ez);
                    }
                    if ((b == win.lo[s] && b > 0) || (b == win.hi[s] - 1 && b < nb - 1)) border = std::max(border, flow);
                    if (!(flow >= FLOW_MIN)) { pass_corner(b); bottom.clear(); continue; }

                    // The inside of the tile again, then its adjoint, in the same pieces.
                    active.push_back(b);
                    evaluate(s, b, b + 1, em, TILE);
                    tile_forward(std::integral_constant<int, Model::KEEP>{}, s, b, em, TILE, !narrow(bottom, right, is_end ? 0 : NONE));
                    float* const pt = post + (size_t)(b - win.lo[s]) * TILE;
                    if (whole) {
                        double one = is_end ? 1.0 : 0.0; // the end of the alignment enters with weight 1
                        const int64_t E = merge<UNDER, 3, 1>(bu, bottom, bs, right, 0, 0, TILE, &one, 0);
                        m.template backward<TILE>(em, i0, bh, b * TILE, bu, bs, is_end ? last : -1, f, Wide::shift(inverse, inside_e[0][0] + E - ez), pt, pwide, col_sum + (size_t)b * TILE);
                        std::fill_n(low_e, PARTS, E); std::fill_n(side_e, PARTS, E);
                    } else {
                        std::memset(bs, 0, sizeof bs);
                        std::fill_n(side_e, PARTS, (int64_t)0);
                        for (int r0 = (bh - 1) / PART * PART; r0 >= 0; r0 -= PART) {
                            const int p = r0 / PART;
                            Line beside = right;
                            for (int c0 = TILE - PART; c0 >= 0; c0 -= PART) {
                                const int q = c0 / PART;
                                const bool here = is_end && r0 + PART >= bh && q == last / PART;
                                double one = here ? 1.0 : 0.0;
                                const int64_t E = merge<UNDER, 3, 1>(bu, bottom, bs, beside, r0, c0, PART, &one, 0);
                                m.template backward<PART>(em + (size_t)r0 * TILE + c0, i0 + r0, std::min(PART, bh - r0), b * TILE + c0, bu + c0, bs + r0, here ? last - c0 : -1, f + (size_t)r0 * TILE + c0, Wide::shift(inverse, inside_e[p][q] + E - ez), pt + (size_t)r0 * pwide + c0, pwide, col_sum + (size_t)b * TILE + c0);
                                settle_part(bu, bu, UNDER, q, E, bottom.e[q], bottom.top[q]);
                                settle_part(bs, bs, 3, p, E, beside.e[p], beside.top[p]);
                                beside.v = bs;
                            }
                            side_e[p] = beside.e[p];
                            bottom.v = bu;
                        }
                        std::copy_n(bottom.e, PARTS, low_e);
                        bottom.v = ub;
                    }
                    settle(ub, bu, UNDER, low_e, bottom.e, bottom.top);
                    settle(beside_v, bs, 3, side_e, right.e, right.top);
                    m.tile_done(em, pt, pwide, bh);
                }
                for (int b = 0; b < win.lo[s]; ++b) under[b].clear();
                for (int b = win.hi[s]; b < nb; ++b) under[b].clear();
                for (int r = bh - 1; r >= 0; --r) {
                    out.start[i0 + r] = (int)out.col.size();
                    for (int b : active) { // from right to left
                        const float* const pr = post + (size_t)r * pwide + (size_t)(b - win.lo[s]) * TILE;
                        for (int j = TILE - 1; j >= 0; --j) if (pr[j] > least && b * TILE + j >= Model::FIRST) { out.col.push_back(b * TILE + j - Model::FIRST); out.p.push_back(pr[j]); }
                    }
                }
                m.strip_done(i0, bh);
            }
        }
        m.done(col_sum);
        flip(out, R);
        return border;
    }

    static bool begin(int rows, int cols, Sparse& out) {
        out.rows = rows; out.cols = cols;
        out.start.assign(std::max(0, rows) + 1, 0); out.col.clear(); out.p.clear();
        out.log_z = 0.0; out.mean_max_p = 0.0f; out.exp_score_per_res = 0.0f;
        out.alone_x.clear(); out.alone_y.clear();
        return rows > 0 && cols > 0;
    }
    CLADON_PE_INLINE double pair_run(int A, int B, const Weights& e, const Gaps& g, const Windows& win, float least, Sparse& out, Work& w, GapCounts* counts) {
        if (!begin(A, B, out)) { out.alone_x.assign(std::max(0, A), 1.0f); out.alone_y.assign(std::max(0, B), 1.0f); return 0.0; }
        if (counts) { PairModel<true> m(A, B, e, g, out, counts); return sweep(m, win, least, out, w); }
        PairModel<false> m(A, B, e, g, out, nullptr);
        return sweep(m, win, least, out, w);
    }
    CLADON_PE_INLINE double template_run(int M, int L, const Weights& e, const TemplateSteps& ts, const Windows& win, float least, Sparse& out, vector<double>& mass, Work& w) {
        mass.assign(std::max(0, L), 0.0);
        if (!begin(M, L, out)) return 0.0;
        TemplateModel m(M, L, e, ts, mass);
        return sweep(m, win, least, out, w);
    }
};

CLADON_PE_V4 double pair_v4(int A, int B, const Weights& e, const Gaps& g, const Windows& n, float t, Sparse& o, Work& w, GapCounts* c) { return Kernel<D8x1>::pair_run(A, B, e, g, n, t, o, w, c); }
CLADON_PE_V3 double pair_v3(int A, int B, const Weights& e, const Gaps& g, const Windows& n, float t, Sparse& o, Work& w, GapCounts* c) { return Kernel<D4x2>::pair_run(A, B, e, g, n, t, o, w, c); }
static double pair_v1(int A, int B, const Weights& e, const Gaps& g, const Windows& n, float t, Sparse& o, Work& w, GapCounts* c) { return Kernel<D2x4>::pair_run(A, B, e, g, n, t, o, w, c); }
static inline double sum_pair(int A, int B, const Weights& e, const Gaps& g, const Windows& n, float least, Sparse& o, Work& w, int level = 0, GapCounts* counts = nullptr) {
    const int lv = level ? level : pairs::isa_level();
    return (lv == 4 ? pair_v4 : lv == 3 ? pair_v3 : pair_v1)(A, B, e, g, n, least, o, w, counts);
}
CLADON_PE_V4 double tpl_v4(int M, int L, const Weights& e, const TemplateSteps& t, const Windows& n, float x, Sparse& o, vector<double>& m, Work& w) { return Kernel<D8x1>::template_run(M, L, e, t, n, x, o, m, w); }
CLADON_PE_V3 double tpl_v3(int M, int L, const Weights& e, const TemplateSteps& t, const Windows& n, float x, Sparse& o, vector<double>& m, Work& w) { return Kernel<D4x2>::template_run(M, L, e, t, n, x, o, m, w); }
static double tpl_v1(int M, int L, const Weights& e, const TemplateSteps& t, const Windows& n, float x, Sparse& o, vector<double>& m, Work& w) { return Kernel<D2x4>::template_run(M, L, e, t, n, x, o, m, w); }
static inline double sum_template(int M, int L, const Weights& e, const TemplateSteps& t, const Windows& n, float least, Sparse& o, vector<double>& mass, Work& w, int level = 0) {
    const int lv = level ? level : pairs::isa_level();
    return (lv == 4 ? tpl_v4 : lv == 3 ? tpl_v3 : tpl_v1)(M, L, e, t, n, least, o, mass, w);
}

} // namespace tiles

namespace pairs {
// w0 a + (1 - w0) b, entries of at least `least`.
static inline Sparse mix_sparse(const Sparse& a, const Sparse& b, float w0, float least) {
    const float w1 = 1.0f - w0;
    Sparse r;
    r.rows = a.rows; r.cols = a.cols;
    r.log_z = (double)w0 * a.log_z + (double)w1 * b.log_z;
    r.mean_max_p = w0 * a.mean_max_p + w1 * b.mean_max_p;
    r.exp_score_per_res = w0 * a.exp_score_per_res + w1 * b.exp_score_per_res;
    r.start.assign((size_t)a.rows + 1, 0);
    r.alone_x.resize(a.alone_x.size()); r.alone_y.resize(a.alone_y.size());
    for (size_t i = 0; i < r.alone_x.size(); ++i) r.alone_x[i] = w0 * a.alone_x[i] + w1 * b.alone_x[i];
    for (size_t j = 0; j < r.alone_y.size(); ++j) r.alone_y[j] = w0 * a.alone_y[j] + w1 * b.alone_y[j];
    for (int i = 0; i < a.rows; ++i) {
        int p = a.start[i], q = b.start[i];
        const int pe = a.start[i + 1], qe = b.start[i + 1];
        while (p < pe || q < qe) {
            const int c = std::min(p < pe ? a.col[p] : a.cols, q < qe ? b.col[q] : a.cols);
            float v = 0.0f;
            if (p < pe && a.col[p] == c) v += w0 * a.p[p++];
            if (q < qe && b.col[q] == c) v += w1 * b.p[q++];
            if (v >= least) { r.col.push_back(c); r.p.push_back(v); }
        }
        r.start[i + 1] = (int)r.col.size();
    }
    return r;
}
} // namespace pairs
} // namespace cladon

#undef CLADON_PE_ALWAYS

#if defined(__clang__)
#pragma clang diagnostic pop
#pragma STDC FP_CONTRACT DEFAULT
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#pragma GCC pop_options
#endif
