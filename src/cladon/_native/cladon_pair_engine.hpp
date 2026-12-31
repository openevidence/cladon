#pragma once
// =================================================================================================
// Vectorized 8-lane double-precision Pair-HMM, Two-Stage Template-HMM, and O(nnz log M) Sparse MEA DP
// with 64-row L2-cache strip checkpointing (O((A/64 + 65) * B) memory, bit-exact across threads & ISAs)
// and automatic 64-row-checkpointed exact log-space fallback whenever log dynamic range >= 450 nats.
// =================================================================================================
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

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

#define CLADON_PE_INLINE __attribute__((always_inline)) static inline
#if !defined(CLADON_PE_X86)
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#define CLADON_PE_X86 1
#else
#define CLADON_PE_X86 0
#endif
#endif
#if CLADON_PE_X86
#include <immintrin.h>
#define CLADON_PE_V4 __attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,avx2,popcnt"))) static
#define CLADON_PE_V3 __attribute__((target("avx2,popcnt"))) static
#else
#define CLADON_PE_V4 static
#define CLADON_PE_V3 static
#endif

namespace cladon {
namespace pairs {

using std::array;
using std::pair;
using std::vector;

static inline int isa_level() {
#if CLADON_PE_X86
    static const int v = [] {
        const bool a = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("popcnt");
        const bool b = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq")
                    && __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512vl");
        return a ? (b ? 4 : 3) : 1;
    }();
    return v;
#else
    return 1;
#endif
}

typedef float    F16 __attribute__((vector_size(64), aligned(64)));
typedef int32_t  I16 __attribute__((vector_size(64), aligned(64)));
typedef uint32_t U16 __attribute__((vector_size(64), aligned(64)));
typedef double   D8  __attribute__((vector_size(64), aligned(64)));
typedef float    F8  __attribute__((vector_size(32), aligned(32)));

template<class V, class T> CLADON_PE_INLINE V vload(const T* p) { V v; std::memcpy(&v, p, sizeof v); return v; }
template<class V, class T> CLADON_PE_INLINE void vstore(T* p, const V& v) { std::memcpy(p, &v, sizeof v); }

template<class T> struct Room {
    T* q = nullptr;
    size_t n = 0;
    Room() = default;
    Room(const Room&) = delete;
    Room& operator=(const Room&) = delete;
    ~Room() { std::free(q); }
    T* get(size_t m) {
        if (m > n) {
            std::free(q);
            size_t bytes = ((m * sizeof(T) + 63) / 64) * 64;
            if (bytes == 0) bytes = 64;
            q = static_cast<T*>(std::aligned_alloc(64, bytes));
            n = q ? m : 0;
            if (!q) throw std::bad_alloc();
        }
        return q;
    }
};

// UBSan-clean 16-lane exp(x): clamps x to [-87, +80] before integer conversion, uses unsigned bit shifts,
// returns 0 for x < -87 (including -Inf), exp(80) for x > 80 (including +Inf), and propagates NaN.
CLADON_PE_INLINE F16 exp_of(const F16& x_in) {
    const I16 nan_mask = (x_in != x_in);
    const F16 hi = F16{} + 80.0f;
    const F16 lo = F16{} - 87.0f;
    F16 x = x_in < hi ? x_in : hi;
    const I16 keep_pos = (x >= lo);
    x = x > lo ? x : lo;
    const F16 t = x * 1.44269504088896f + 12582912.0f;
    const F16 n = t - 12582912.0f;
    const F16 r = (x - n * 0.693145751953125f) - n * 1.42860682030941723212e-6f;
    F16 p = r * 1.9875691500e-4f + 1.3981999507e-3f;
    p = p * r + 8.3334519073e-3f;
    p = p * r + 4.1665795894e-2f;
    p = p * r + 1.6666665459e-1f;
    p = p * r + 5.0000001201e-1f;
    p = p * r * r + r + 1.0f;
    const U16 ku = (U16)t - 0x4B400000u;
    const U16 yu = (U16)p + (ku << 23u);
    const U16 valid_u = (U16)keep_pos & yu;
    const U16 out_u = ((U16)nan_mask & (U16)x_in) | (~(U16)nan_mask & valid_u);
    return (F16)out_u;
}

// UBSan-clean 16-lane log(x) for x > 0 with NaN propagation.
CLADON_PE_INLINE F16 log_of(const F16& x_in) {
    const I16 nan_mask = (x_in != x_in);
    const F16 min_pos = F16{} + 1.17549435e-38f;
    const F16 x = x_in > min_pos ? x_in : min_pos;
    const I16 b = (I16)((U16)x - 0x3F3504F3u);
    const I16 k = b >> 23;
    const F16 m = (F16)(((U16)b & 0x007FFFFFu) + 0x3F3504F3u) - 1.0f;
    const F16 z = m * m;
    const F16 e = __builtin_convertvector(k, F16);
    F16 p = m * 7.0376836292e-2f - 1.1514610310e-1f;
    p = p * m + 1.1676998740e-1f;
    p = p * m - 1.2420140846e-1f;
    p = p * m + 1.4249322787e-1f;
    p = p * m - 1.6668057665e-1f;
    p = p * m + 2.0000714765e-1f;
    p = p * m - 2.4999993993e-1f;
    p = p * m + 3.3333331174e-1f;
    const F16 y = m * z * p + e * -2.12194440e-4f - 0.5f * z;
    const F16 res = m + y + e * 0.693359375f;
    return (F16)(((U16)nan_mask & (U16)x_in) | (~(U16)nan_mask & (U16)res));
}

struct Gaps {
    double open1 = 0.03, open2 = 0.006, more1 = 0.68, more2 = 0.94;
};

struct TemplateSteps {
    vector<double> mm, md, dm, dd, i1, i2;
    double e1 = 0.68, e2 = 0.94;
};

struct Sparse {
    int rows = 0, cols = 0;
    vector<int> start;
    vector<int> col;
    vector<float> p;
    double log_z = 0.0;
    float mean_max_p = 0.0f;
    float exp_score_per_res = 0.0f;
    vector<float> alone_x;
    vector<float> alone_y;
};

struct Work {
    Room<float> e;
    Room<double> tile, ckpt, state;
    vector<int> ck_tot;
    vector<float> row_buf;
};

static constexpr double LOG_NEG_INF = -1e100;

CLADON_PE_INLINE double lse2(double a, double b) {
    if (b > a) std::swap(a, b);
    if (a <= LOG_NEG_INF * 0.5) return LOG_NEG_INF;
    const double d = b - a;
    return (d > -37.0) ? (a + std::log1p(std::exp(d))) : a;
}
CLADON_PE_INLINE double lse3(double a, double b, double c) { return lse2(lse2(a, b), c); }
CLADON_PE_INLINE double lse4(double a, double b, double c, double d) { return lse2(lse2(a, b), lse2(c, d)); }
CLADON_PE_INLINE double lse5(double a, double b, double c, double d, double e) { return lse2(lse4(a, b, c, d), e); }

// 64-row-checkpointed exact double-precision log-space Pair-HMM (zero underflow/overflow across +-1e100 nats!).
// Works identically for dense `e` and strip-callback `EvalLogStrip(i0, bh, log_tile, wide, raw_tile)`.
template<class EvalLogStrip>
static void sum_pair_log_checkpointed(
    int A, int B, EvalLogStrip&& eval_log_strip, const Gaps& g, float least,
    Sparse& out, Work& w, bool has_raw_log
) {
    static constexpr int STEP = 64;
    out.rows = A; out.cols = B;
    out.start.assign(std::max(0, A) + 1, 0);
    out.col.clear(); out.p.clear();
    out.log_z = 0.0; out.mean_max_p = 0.0f; out.exp_score_per_res = 0.0f;
    out.alone_x.assign(std::max(0, A), 1.0f);
    out.alone_y.assign(std::max(0, B), 1.0f);
    if (A <= 0 || B <= 0) return;

    const double o1 = std::max(g.open1, 1e-300), o2 = std::max(g.open2, 1e-300);
    const double m1 = std::clamp(g.more1, 1e-12, 1.0 - 1e-12), m2 = std::clamp(g.more2, 1e-12, 1.0 - 1e-12);
    const double s1 = 1.0 - m1, s2 = 1.0 - m2;
    const double go = std::max(0.05, 1.0 - 2.0 * (g.open1 + g.open2));
    const double lo1 = std::log(o1), lo2 = std::log(o2), lm1 = std::log(m1), lm2 = std::log(m2);
    const double ls1 = std::log(s1), ls2 = std::log(s2), lgo = std::log(go);

    const size_t n = (size_t)B;
    const size_t wide = ((size_t)B + 15) / 16 * 16;
    const int n_strips = (A + STEP - 1) / STEP;
    // Checkpoint per strip: T[-1..B-1] (B+1), X1[0..B-1] (B), X2[0..B-1] (B), FP[0..B-1] (B), lb1, lb2 -> 4*B + 3
    const size_t ck_stride = 4 * n + 4;
    double* const ck = w.ckpt.get((size_t)n_strips * ck_stride);
    double* const f_tile = w.tile.get((size_t)STEP * n);

    double* const st = w.state.get(11 * (n + 8));
    double *T = st + 1, *TT = st + (n + 8) + 1;
    double *X1 = st + 2 * (n + 8), *X2 = st + 3 * (n + 8), *FP = st + 4 * (n + 8);
    double *BM = st + 5 * (n + 8), *BN = st + 6 * (n + 8), *BX1 = st + 7 * (n + 8), *BX2 = st + 8 * (n + 8), *BU = st + 9 * (n + 8);
    double *CSUM = st + 10 * (n + 8);
    std::fill(CSUM, CSUM + n, 0.0);

    vector<double> l_tile((size_t)STEP * wide, LOG_NEG_INF);
    vector<float> r_tile(has_raw_log ? ((size_t)STEP * wide) : 0, 0.0f);
    vector<double> next_le(n, LOG_NEG_INF);

    T[-1] = 0.0;
    for (size_t j = 0; j < n; ++j) {
        T[j] = lse2(ls1 + lo1 + (double)j * lm1, ls2 + lo2 + (double)j * lm2);
        X1[j] = LOG_NEG_INF;
        X2[j] = LOG_NEG_INF;
        FP[j] = LOG_NEG_INF;
    }
    double lb1 = lo1, lb2 = lo2;
    double log_z = LOG_NEG_INF;

    auto fwd_row_log = [&](int i, const double* le_row, const double* fp_in, double* fi_out, double& lz_out) {
        double y1 = LOG_NEG_INF, y2 = LOG_NEG_INF;
        for (size_t j = 0; j < n; ++j) {
            const double m = le_row[j] + T[(int)j - 1];
            const double q = (i > 0) ? fp_in[j] : LOG_NEG_INF;
            const double x1 = lse2(lo1 + q, lm1 + X1[j]);
            const double x2 = lse2(lo2 + q, lm2 + X2[j]);
            if (j > 0) {
                y1 = lse2(lo1 + fi_out[j - 1], lm1 + y1);
                y2 = lse2(lo2 + fi_out[j - 1], lm2 + y2);
            }
            fi_out[j] = m;
            X1[j] = x1;
            X2[j] = x2;
            TT[j] = lse5(lgo + m, ls1 + x1, ls1 + y1, ls2 + x2, ls2 + y2);
            if (i == A - 1 && (int)j == B - 1) {
                lz_out = lse5(m, x1, x2, y1, y2);
            }
        }
        TT[-1] = lse2(ls1 + lb1, ls2 + lb2);
        lb1 += lm1;
        lb2 += lm2;
        std::swap(T, TT);
    };

    for (int s = 0; s < n_strips; ++s) {
        const int i0 = s * STEP, i1 = std::min(A, i0 + STEP), bh = i1 - i0;
        double* ckp = ck + (size_t)s * ck_stride;
        std::memcpy(ckp, T - 1, (n + 1) * sizeof(double));
        std::memcpy(ckp + (n + 1), X1, n * sizeof(double));
        std::memcpy(ckp + (2 * n + 1), X2, n * sizeof(double));
        std::memcpy(ckp + (3 * n + 1), FP, n * sizeof(double));
        ckp[4 * n + 1] = lb1;
        ckp[4 * n + 2] = lb2;

        eval_log_strip(i0, bh, l_tile.data(), wide, has_raw_log ? r_tile.data() : nullptr);
        for (int i = i0; i < i1; ++i) {
            double* fi = f_tile + (size_t)(i - i0) * n;
            fwd_row_log(
                i, l_tile.data() + (size_t)(i - i0) * wide,
                (i == i0) ? FP : (f_tile + (size_t)(i - 1 - i0) * n),
                fi, log_z
            );
        }
        std::memcpy(FP, f_tile + (size_t)(bh - 1) * n, n * sizeof(double));
    }

    if (!(log_z > LOG_NEG_INF * 0.5) || !std::isfinite(log_z)) {
        out.log_z = -1e30;
        return;
    }
    out.log_z = log_z;

    std::fill(BM, BM + n + 2, LOG_NEG_INF);
    std::fill(BN, BN + n + 2, LOG_NEG_INF);
    std::fill(BX1, BX1 + n + 2, LOG_NEG_INF);
    std::fill(BX2, BX2 + n + 2, LOG_NEG_INF);

    vector<int>& col = out.col;
    vector<float>& val = out.p;
    w.row_buf.resize(n);
    float* const line = w.row_buf.data();
    double sum_max_p = 0.0, sum_exp_s = 0.0;

    for (int s = n_strips - 1; s >= 0; --s) {
        const int i0 = s * STEP, i1 = std::min(A, i0 + STEP), bh = i1 - i0;
        const double* ckp = ck + (size_t)s * ck_stride;
        T = st + 1; TT = st + (n + 8) + 1;
        std::memcpy(T - 1, ckp, (n + 1) * sizeof(double));
        std::memcpy(X1, ckp + (n + 1), n * sizeof(double));
        std::memcpy(X2, ckp + (2 * n + 1), n * sizeof(double));
        std::memcpy(FP, ckp + (3 * n + 1), n * sizeof(double));
        lb1 = ckp[4 * n + 1];
        lb2 = ckp[4 * n + 2];

        eval_log_strip(i0, bh, l_tile.data(), wide, has_raw_log ? r_tile.data() : nullptr);
        double dummy_lz = LOG_NEG_INF;
        for (int i = i0; i < i1; ++i) {
            double* fi = f_tile + (size_t)(i - i0) * n;
            fwd_row_log(
                i, l_tile.data() + (size_t)(i - i0) * wide,
                (i == i0) ? FP : (f_tile + (size_t)(i - 1 - i0) * n),
                fi, dummy_lz
            );
        }

        for (int i = i1 - 1; i >= i0; --i) {
            const double* const fi = f_tile + (size_t)(i - i0) * n;
            if (i + 1 < A) {
                const double* en_row = (i + 1 < i1) ? (l_tile.data() + (size_t)(i + 1 - i0) * wide) : next_le.data();
                for (size_t j = 0; j < n; ++j) BU[j] = en_row[j] + BM[j];
            } else {
                std::fill(BU, BU + n, LOG_NEG_INF);
            }
            BU[n] = LOG_NEG_INF;

            double z1 = LOG_NEG_INF, z2 = LOG_NEG_INF;
            for (int j = B - 1; j >= 0; --j) {
                const double u = BU[j + 1];
                const bool is_end = (i == A - 1 && j == B - 1);
                const double v1 = is_end ? lse2(ls1 + u, 0.0) : (ls1 + u);
                const double v2 = is_end ? lse2(ls2 + u, 0.0) : (ls2 + u);
                const double nx1 = lse2(v1, lm1 + BX1[j]);
                const double nx2 = lse2(v2, lm2 + BX2[j]);
                const double bm = lse4(
                    lgo + u,
                    lo1 + lse2(BX1[j], z1),
                    lo2 + lse2(BX2[j], z2),
                    is_end ? 0.0 : LOG_NEG_INF
                );
                z1 = lse2(v1, lm1 + z1);
                z2 = lse2(v2, lm2 + z2);
                BN[j] = bm;
                BX1[j] = nx1;
                BX2[j] = nx2;

                const double lp = fi[j] + bm - log_z;
                const double pd = (lp > -80.0) ? std::clamp(std::exp(lp), 0.0, 1.0) : 0.0;
                CSUM[j] += pd;
                line[j] = (float)pd;
            }

            out.start[i] = (int)col.size();
            float rmx = 0.0f;
            double rsum_all = 0.0;
            const float* lrow = has_raw_log ? (r_tile.data() + (size_t)(i - i0) * wide) : nullptr;
            for (int j = B - 1; j >= 0; --j) {
                const float pv = std::clamp(line[j], 0.0f, 1.0f);
                if (pv > 0.0f) rsum_all += (double)pv;
                if (pv > 1e-5f) {
                    if (pv > rmx) rmx = pv;
                    if (lrow) sum_exp_s += (double)pv * (double)lrow[j];
                }
                if (pv > least) { col.push_back(j); val.push_back(pv); }
            }
            out.alone_x[i] = (float)std::clamp(1.0 - rsum_all, 0.0, 1.0);
            sum_max_p += rmx;
            std::swap(BM, BN);
        }
        std::memcpy(next_le.data(), l_tile.data(), n * sizeof(double));
    }

    std::reverse(col.begin(), col.end());
    std::reverse(val.begin(), val.end());
    const int all = (int)col.size();
    out.start[A] = 0;
    for (int i = 0; i < A; ++i) out.start[i] = all - out.start[i];
    for (int i = A; i > 0; --i) out.start[i] = out.start[i - 1];
    out.start[0] = 0;
    for (int j = 0; j < B; ++j) out.alone_y[j] = (float)std::clamp(1.0 - CSUM[j], 0.0, 1.0);
    out.mean_max_p = (float)(sum_max_p / std::max(1, A));
    out.exp_score_per_res = (float)(sum_exp_s / std::max(1, std::min(A, B)));
}

// 64-row-checkpointed exact double-precision log-space Template-HMM (zero underflow at 25k+ or >708 nats!).
template<class EvalStrip>
static double sum_template_log_checkpointed(
    int M, int L, EvalStrip& eval_strip, const TemplateSteps& ts, float least,
    Sparse& out, vector<double>& col_mass, Work& w
) {
    static constexpr int STEP = 64;
    out.rows = M; out.cols = L;
    out.start.assign(std::max(0, M) + 1, 0);
    out.col.clear(); out.p.clear();
    out.log_z = 0.0; out.mean_max_p = 0.0f; out.exp_score_per_res = 0.0f;
    col_mass.assign(std::max(0, L), 0.0);
    if (M <= 0 || L <= 0) return 0.0;

    const double e1 = std::clamp(ts.e1, 1e-12, 1.0 - 1e-12), e2 = std::clamp(ts.e2, 1e-12, 1.0 - 1e-12);
    const double le1 = std::log(e1), le2 = std::log(e2), lq1 = std::log(1.0 - e1), lq2 = std::log(1.0 - e2);
    auto slog = [](double v) -> double { return (v > 0.0) ? std::log(v) : LOG_NEG_INF; };

    const size_t W = (size_t)L + 1;
    const size_t wide = (W + 15) / 16 * 16;
    const int n_strips = (M + STEP - 1) / STEP;
    const size_t ck_stride = 4 * W;
    double* const ck = w.ckpt.get((size_t)n_strips * ck_stride);
    double* const f_tile = w.tile.get((size_t)STEP * W);
    float* const s_tile = w.e.get((size_t)(STEP + 1) * wide);

    double* const st = w.state.get(12 * (W + 4));
    double *Fm = st, *Fd = st + (W + 4), *F1 = st + 2 * (W + 4), *F2 = st + 3 * (W + 4);
    double *Nm = st + 4 * (W + 4), *Nd = st + 5 * (W + 4), *PE = st + 6 * (W + 4);
    double *Bm = st + 7 * (W + 4), *Bd = st + 8 * (W + 4), *B1 = st + 9 * (W + 4), *B2 = st + 10 * (W + 4);
    double *Um = st + 11 * (W + 4);
    vector<double> Ud(W, LOG_NEG_INF);

    auto run_ins_log = [&](int c) {
        const double li1 = slog(ts.i1[c]), li2 = slog(ts.i2[c]);
        F1[0] = F2[0] = LOG_NEG_INF;
        for (int j = 1; j <= L; ++j) {
            const double xp = lse2(Fm[j - 1], Fd[j - 1]);
            F1[j] = lse2(li1 + xp, le1 + F1[j - 1]);
            F2[j] = lse2(li2 + xp, le2 + F2[j - 1]);
        }
    };

    std::fill(Fm, Fm + W, LOG_NEG_INF);
    std::fill(Fd, Fd + W, LOG_NEG_INF);
    Fm[0] = 0.0;
    run_ins_log(0);

    auto fwd_col_log = [&](int c, const float* s_row, double* fm_out) {
        const double lMM = slog(ts.mm[c]), lMD = slog(ts.md[c]), lDM = slog(ts.dm[c]), lDD = slog(ts.dd[c]);
        for (int j = 0; j <= L; ++j) {
            PE[j] = lse3(Fm[j], lq1 + F1[j], lq2 + F2[j]);
            Nd[j] = lse2(lMD + PE[j], lDD + Fd[j]);
        }
        Nm[0] = LOG_NEG_INF;
        fm_out[0] = LOG_NEG_INF;
        for (int j = 1; j <= L; ++j) {
            const double ls = (s_row[j] > 0.0f) ? std::log((double)s_row[j]) : LOG_NEG_INF;
            const double mc = ls + lse2(lMM + PE[j - 1], lDM + Fd[j - 1]);
            Nm[j] = mc;
            fm_out[j] = mc;
        }
        std::swap(Fm, Nm);
        std::swap(Fd, Nd);
        run_ins_log(c + 1);
    };

    for (int s = 0; s < n_strips; ++s) {
        const int c0 = s * STEP, c1 = std::min(M, c0 + STEP);
        double* ckp = ck + (size_t)s * ck_stride;
        std::memcpy(ckp, Fm, W * sizeof(double));
        std::memcpy(ckp + W, Fd, W * sizeof(double));
        std::memcpy(ckp + 2 * W, F1, W * sizeof(double));
        std::memcpy(ckp + 3 * W, F2, W * sizeof(double));

        eval_strip(c0, c1, s_tile, wide);
        for (int c = c0; c < c1; ++c) {
            fwd_col_log(c, s_tile + (size_t)(c - c0) * wide, f_tile + (size_t)(c - c0) * W);
        }
    }

    const double log_z = lse4(Fm[L], Fd[L], F1[L], F2[L]);
    if (!(log_z > LOG_NEG_INF * 0.5) || !std::isfinite(log_z)) {
        out.log_z = -1e300;
        return -1e300;
    }
    out.log_z = log_z;

    Bm[L] = Bd[L] = B1[L] = B2[L] = 0.0;
    const double li1M = slog(ts.i1[M]), li2M = slog(ts.i2[M]);
    for (int j = L - 1; j >= 0; --j) {
        B1[j] = le1 + B1[j + 1];
        B2[j] = le2 + B2[j + 1];
        Bm[j] = Bd[j] = lse2(li1M + B1[j + 1], li2M + B2[j + 1]);
    }

    vector<int>& col = out.col;
    vector<float>& val = out.p;

    for (int s = n_strips - 1; s >= 0; --s) {
        const int c0 = s * STEP, c1 = std::min(M, c0 + STEP);
        const double* ckp = ck + (size_t)s * ck_stride;
        Fm = st; Fd = st + (W + 4); Nm = st + 4 * (W + 4); Nd = st + 5 * (W + 4);
        std::memcpy(Fm, ckp, W * sizeof(double));
        std::memcpy(Fd, ckp + W, W * sizeof(double));
        std::memcpy(F1, ckp + 2 * W, W * sizeof(double));
        std::memcpy(F2, ckp + 3 * W, W * sizeof(double));

        eval_strip(c0, c1, s_tile, wide);
        for (int c = c0; c < c1; ++c) {
            fwd_col_log(c, s_tile + (size_t)(c - c0) * wide, f_tile + (size_t)(c - c0) * W);
        }

        for (int c = c1 - 1; c >= c0; --c) {
            const double* const fm_cur = f_tile + (size_t)(c - c0) * W;
            out.start[c] = (int)col.size();
            for (int j = L; j >= 1; --j) {
                const double lp = fm_cur[j] + Bm[j] - log_z;
                const float pv = (lp > -80.0) ? (float)std::clamp(std::exp(lp), 0.0, 1.0) : 0.0f;
                if (pv > 0.0f) col_mass[j - 1] += (double)pv;
                if (pv > least) { col.push_back(j - 1); val.push_back(pv); }
            }

            const float* const s_row = s_tile + (size_t)(c - c0) * wide;
            const double lMM = slog(ts.mm[c]), lMD = slog(ts.md[c]), lDM = slog(ts.dm[c]), lDD = slog(ts.dd[c]);
            const double li1 = slog(ts.i1[c]), li2 = slog(ts.i2[c]);
            double b1_next = LOG_NEG_INF, b2_next = LOG_NEG_INF;
            for (int j = L; j >= 0; --j) {
                double go_v = LOG_NEG_INF;
                if (j < L) {
                    const double ls = (s_row[j + 1] > 0.0f) ? std::log((double)s_row[j + 1]) : LOG_NEG_INF;
                    go_v = ls + Bm[j + 1];
                }
                const double skip = Bd[j];
                const double x = lse2(lMM + go_v, lMD + skip);
                const double a1 = lse2(lq1 + x, le1 + b1_next);
                const double a2 = lse2(lq2 + x, le2 + b2_next);
                const double in_v = lse2(li1 + b1_next, li2 + b2_next);
                Um[j] = lse2(x, in_v);
                Ud[j] = lse3(lDM + go_v, lDD + skip, in_v);
                b1_next = a1;
                b2_next = a2;
            }
            std::memcpy(Bm, Um, W * sizeof(double));
            std::memcpy(Bd, Ud.data(), W * sizeof(double));
        }
    }

    std::reverse(col.begin(), col.end());
    std::reverse(val.begin(), val.end());
    const int all = (int)col.size();
    out.start[M] = 0;
    for (int c = 0; c < M; ++c) out.start[c] = all - out.start[c];
    for (int c = M; c > 0; --c) out.start[c] = out.start[c - 1];
    out.start[0] = 0;
    return out.log_z;
}

template<int LEVEL> struct EngineKernel {
    static constexpr int STEP = 64;

    CLADON_PE_INLINE D8 run_right(const D8& y_in, double c, double c2, double c4, const D8& powers, double& carry) {
        D8 y = y_in;
        const D8 o{};
        y = y + c  * __builtin_shufflevector(y, o, 8, 0, 1, 2, 3, 4, 5, 6);
        y = y + c2 * __builtin_shufflevector(y, o, 8, 8, 0, 1, 2, 3, 4, 5);
        y = y + c4 * __builtin_shufflevector(y, o, 8, 8, 8, 8, 0, 1, 2, 3);
        y = y + carry * powers;
        carry = y[7];
        return y;
    }

    CLADON_PE_INLINE D8 run_left(const D8& y_in, double c, double c2, double c4, const D8& powers, double& carry) {
        D8 y = y_in;
        const D8 o{};
        y = y + c  * __builtin_shufflevector(y, o, 1, 2, 3, 4, 5, 6, 7, 8);
        y = y + c2 * __builtin_shufflevector(y, o, 2, 3, 4, 5, 6, 7, 8, 8);
        y = y + c4 * __builtin_shufflevector(y, o, 4, 5, 6, 7, 8, 8, 8, 8);
        y = y + carry * powers;
        carry = y[0];
        return y;
    }

    CLADON_PE_INLINE double top8(const D8& v) {
        double m = v[0];
        if (std::isnan(m)) return m;
        for (int k = 1; k < 8; ++k) {
            if (std::isnan(v[k])) return v[k];
            if (v[k] > m) m = v[k];
        }
        return m;
    }

    CLADON_PE_INLINE D8 vmax_nan(const D8& a, const D8& b) {
        // Propagate NaN from either operand (IEEE max where a!=a stays a, else b!=b picks b, else max(a,b)).
        return (a != a) ? a : ((b != b) ? b : ((a > b) ? a : b));
    }

    CLADON_PE_INLINE bool p_raw_exceeds_bound(const D8& v, double bound) {
        for (int k = 0; k < 8; ++k) {
            if (!(v[k] <= bound)) return true;
        }
        return false;
    }

    CLADON_PE_INLINE void sum_pair_impl(
        int A, int B, const float* e, size_t wide, const Gaps& g, float least,
        Sparse& out, Work& w, const float* raw_log = nullptr, size_t log_stride = 0, float raw_scale = 1.0f
    ) {
        out.rows = A; out.cols = B;
        out.start.assign(std::max(0, A) + 1, 0); out.col.clear(); out.p.clear();
        out.log_z = 0.0; out.mean_max_p = 0.0f; out.exp_score_per_res = 0.0f;
        out.alone_x.assign(std::max(0, A), 1.0f);
        out.alone_y.assign(std::max(0, B), 1.0f);
        if (A <= 0 || B <= 0) return;

        const double o1 = g.open1, o2 = g.open2, m1 = g.more1, m2 = g.more2;
        const double s1 = 1.0 - m1, s2 = 1.0 - m2, go = std::max(0.05, 1.0 - 2.0 * (o1 + o2));

        auto run_log_fallback = [&]() {
                sum_pair_log_checkpointed(
                    A, B,
                    [&](int i0, int bh, double* l_out, size_t wstr, float* r_out) {
                        for (int r = 0; r < bh; ++r) {
                            const int i = i0 + r;
                            const float* er = e + (size_t)i * wide;
                            const float* lr = raw_log ? (raw_log + (size_t)i * log_stride) : nullptr;
                            double* dst = l_out + (size_t)r * wstr;
                            float* rdst = r_out ? (r_out + (size_t)r * wstr) : nullptr;
                            for (int j = 0; j < B; ++j) {
                                dst[j] = (er[j] > 0.0f) ? std::log((double)er[j]) : LOG_NEG_INF;
                                if (rdst) rdst[j] = lr ? (raw_scale * lr[j]) : 0.0f;
                            }
                            for (size_t j = B; j < wstr; ++j) {
                                dst[j] = LOG_NEG_INF;
                                if (rdst) rdst[j] = 0.0f;
                            }
                        }
                    },
                    g, least, out, w, (raw_log != nullptr)
                );
        };
        const double max_ext = std::max(m1, m2);
        const double max_span = (double)std::max(A, B) * ((max_ext > 1e-12) ? -std::log(max_ext) : 30.0);
        if (max_span >= 450.0 || o1 <= 0.0 || o2 <= 0.0) {
            run_log_fallback();
            return;
        }

        const double m1_2 = m1 * m1, m1_4 = m1_2 * m1_2, m2_2 = m2 * m2, m2_4 = m2_2 * m2_2;
        D8 p1, p2, r1, r2;
        {
            double x = 1.0, y = 1.0;
            for (int k = 0; k < 8; ++k) { x *= m1; y *= m2; p1[k] = x; p2[k] = y; r1[7 - k] = x; r2[7 - k] = y; }
        }

        const size_t n = ((size_t)B + 7) / 8 * 8, pad = n + 16;
        const int n_strips = (A + STEP - 1) / STEP;
        const size_t ck_stride = 4 * n + 4;
        double* const ck = w.ckpt.get((size_t)n_strips * ck_stride);
        w.ck_tot.resize(n_strips);
        double* const f_tile = w.tile.get((size_t)STEP * n);
        int up_tile[STEP];

        double* const st = w.state.get(11 * pad);
        std::memset(st, 0, 11 * pad * sizeof(double));
        double* const CSUM = st + 10 * pad + 8;
        double *T = st + 8, *X1 = st + pad + 8, *X2 = st + 2 * pad + 8, *TT = st + 3 * pad + 8, *FP = st + 4 * pad + 8;

        T[-1] = 1.0;
        {
            double x = o1, y = o2;
            for (int j = 0; j < B; ++j) { T[j] = s1 * x + s2 * y; x *= m1; y *= m2; }
        }
        double b1 = o1, b2 = o2;
        int total = 0;
        double last = 0.0;
        bool pair_need_log = false;

        auto fwd_row = [&](int i, const double* fp_in, double* fi_out, int& up_out, double& last_out) {
            const float* const ei = e + (size_t)i * wide;
            double c1 = 0.0, c2 = 0.0;
            D8 mb{}, most{};
            for (size_t j = 0; j < n; j += 8) {
                const D8 m = __builtin_convertvector(vload<F8>(ei + j), D8) * vload<D8>(T + j - 1);
                const D8 q = i ? vload<D8>(fp_in + j) : D8{};
                const D8 x1 = o1 * q + m1 * vload<D8>(X1 + j), x2 = o2 * q + m2 * vload<D8>(X2 + j);
                const D8 ms = __builtin_shufflevector(mb, m, 7, 8, 9, 10, 11, 12, 13, 14);
                const D8 y1 = run_right(o1 * ms, m1, m1_2, m1_4, p1, c1);
                const D8 y2 = run_right(o2 * ms, m2, m2_2, m2_4, p2, c2);
                const D8 t = go * m + s1 * (x1 + y1) + s2 * (x2 + y2);
                vstore(fi_out + j, m); vstore(X1 + j, x1); vstore(X2 + j, x2); vstore(TT + j, t);
                most = vmax_nan(most, t);
                mb = m;
                if (i == A - 1 && j + 8 >= (size_t)B && (size_t)B > j) {
                    const int k = B - 1 - (int)j;
                    last_out = m[k] + x1[k] + x2[k] + y1[k] + y2[k];
                }
            }
            TT[-1] = s1 * b1 + s2 * b2;
            b1 *= m1; b2 *= m2;
            std::swap(T, TT);
            const double top_v = top8(most);
            up_out = total;
            if (!std::isfinite(top_v)) { pair_need_log = true; return; }
            if (top_v > 0.0 && (top_v > 0x1p200 || top_v < 0x1p-200)) {
                const int k = -std::ilogb(top_v);
                const double c = std::ldexp(1.0, k);
                for (size_t j = 0; j < n; ++j) { fi_out[j] *= c; X1[j] *= c; X2[j] *= c; T[j] *= c; }
                T[-1] *= c; b1 *= c; b2 *= c; last_out *= c;
                total -= k;
                up_out = total;
            }
            if ((o2 > 0.0 && m2 > 0.0 && b2 < 0x1p-800) || (o2 <= 0.0 && o1 > 0.0 && m1 > 0.0 && b1 < 0x1p-800)) pair_need_log = true;
        };

        for (int s = 0; s < n_strips; ++s) {
            const int i0 = s * STEP, i1 = std::min(A, i0 + STEP);
            double* ckp = ck + (size_t)s * ck_stride;
            std::memcpy(ckp, T - 1, (n + 1) * sizeof(double));
            std::memcpy(ckp + (n + 1), X1, n * sizeof(double));
            std::memcpy(ckp + (2 * n + 1), X2, n * sizeof(double));
            std::memcpy(ckp + (3 * n + 1), FP, n * sizeof(double));
            ckp[4 * n + 1] = b1;
            ckp[4 * n + 2] = b2;
            w.ck_tot[s] = total;

            for (int i = i0; i < i1; ++i) {
                int dummy_up = 0;
                double* fi = f_tile + (size_t)(i - i0) * n;
                fwd_row(i, (i == i0) ? FP : (f_tile + (size_t)(i - 1 - i0) * n), fi, dummy_up, last);
            }
            std::memcpy(FP, f_tile + (size_t)(i1 - 1 - i0) * n, n * sizeof(double));
        }

        const int total_final = total;
        const double last_final = last;
        if (pair_need_log || !(last_final > 0.0) || !std::isfinite(last_final)) {
            run_log_fallback();
            return;
        }
        out.log_z = std::log(last_final) + total_final * 0.693147180559945309417;

        double *BM = st + 5 * pad + 8, *BN = st + 6 * pad + 8, *BX1 = st + 7 * pad + 8, *BX2 = st + 8 * pad + 8, *BU = st + 9 * pad + 8;
        std::memset(st + 5 * pad, 0, 5 * pad * sizeof(double));
        const double inverse = 1.0 / last_final;
        int down = 0;
        double b_x1_col0 = 0.0, b_x2_col0 = 0.0;
        w.row_buf.resize(n);
        float* const line = w.row_buf.data();
        vector<int>& col = out.col;
        vector<float>& val = out.p;
        double sum_max_p = 0.0, sum_exp_s = 0.0;

        for (int s = n_strips - 1; s >= 0; --s) {
            const int i0 = s * STEP, i1 = std::min(A, i0 + STEP);
            const double* ckp = ck + (size_t)s * ck_stride;
            T = st + 8; TT = st + 3 * pad + 8;
            std::memset(T - 8, 0, pad * sizeof(double));
            std::memset(TT - 8, 0, pad * sizeof(double));
            std::memcpy(T - 1, ckp, (n + 1) * sizeof(double));
            std::memcpy(X1, ckp + (n + 1), n * sizeof(double));
            std::memcpy(X2, ckp + (2 * n + 1), n * sizeof(double));
            std::memcpy(FP, ckp + (3 * n + 1), n * sizeof(double));
            b1 = ckp[4 * n + 1];
            b2 = ckp[4 * n + 2];
            total = w.ck_tot[s];
            double dummy_last = 0.0;
            for (int i = i0; i < i1; ++i) {
                double* fi = f_tile + (size_t)(i - i0) * n;
                fwd_row(i, (i == i0) ? FP : (f_tile + (size_t)(i - 1 - i0) * n), fi, up_tile[i - i0], dummy_last);
            }

            for (int i = i1 - 1; i >= i0; --i) {
                const float* const en = (i + 1 < A) ? (e + (size_t)(i + 1) * wide) : nullptr;
                const double* const fi = f_tile + (size_t)(i - i0) * n;
                if (en) {
                    for (size_t j = 0; j < n; j += 8) vstore(BU + j, __builtin_convertvector(vload<F8>(en + j), D8) * vload<D8>(BM + j));
                    b_x1_col0 = s1 * BU[0] + m1 * b_x1_col0;
                    b_x2_col0 = s2 * BU[0] + m2 * b_x2_col0;
                } else {
                    for (size_t j = 0; j < n; ++j) BU[j] = 0.0;
                }
                BU[n] = 0.0;
                if ((size_t)B < n) { for (size_t j = B; j < n; ++j) BU[j] = 0.0; }
                double c1 = 0.0, c2 = 0.0;
                D8 most{};
                const double scale = std::ldexp(inverse, up_tile[i - i0] + down - total_final);
                for (size_t j = n; j > 0;) {
                    j -= 8;
                    const D8 u = vload<D8>(BU + j + 1);
                    D8 v1 = s1 * u, v2 = s2 * u;
                    D8 x1 = v1 + m1 * vload<D8>(BX1 + j), x2 = v2 + m2 * vload<D8>(BX2 + j);
                    D8 end{};
                    if (i == A - 1 && j + 8 >= (size_t)B && (size_t)B > j) {
                        end[B - 1 - (int)j] = 1.0;
                        v1 += end; v2 += end; x1 += end; x2 += end;
                    }
                    const double k1 = c1, k2 = c2;
                    const D8 y1 = run_left(v1, m1, m1_2, m1_4, r1, c1);
                    const D8 y2 = run_left(v2, m2, m2_2, m2_4, r2, c2);
                    const D8 z1 = __builtin_shufflevector(y1, D8{} + k1, 1, 2, 3, 4, 5, 6, 7, 8);
                    const D8 z2 = __builtin_shufflevector(y2, D8{} + k2, 1, 2, 3, 4, 5, 6, 7, 8);
                    const D8 m = go * u + o1 * (vload<D8>(BX1 + j) + z1) + o2 * (vload<D8>(BX2 + j) + z2) + end;
                    const D8 p_raw = vload<D8>(fi + j) * m * scale;
                    if (p_raw_exceeds_bound(p_raw, 1.001)) { run_log_fallback(); return; }
                    const D8 z0{}, one8 = z0 + 1.0;
                    D8 p = p_raw > z0 ? p_raw : z0;
                    p = p < one8 ? p : one8;
                    vstore(CSUM + j, vload<D8>(CSUM + j) + p);
                    vstore(line + j, __builtin_convertvector(p, F8));
                    vstore(BN + j, m); vstore(BX1 + j, x1); vstore(BX2 + j, x2);
                    most = vmax_nan(most, m); most = vmax_nan(most, x1); most = vmax_nan(most, y1);
                }
                out.start[i] = (int)col.size();
                float rmx = 0.0f;
                const float* lrow = raw_log ? (raw_log + (size_t)i * log_stride) : nullptr;
                double rsum_all = 0.0;
                for (int j = B - 1; j >= 0; --j) {
                    const float pv = std::clamp(line[j], 0.0f, 1.0f);
                    if (pv > 0.0f) rsum_all += (double)pv;
                    if (pv > 1e-5f) {
                        if (pv > rmx) rmx = pv;
                        if (lrow) sum_exp_s += (double)pv * (double)raw_scale * (double)lrow[j];
                    }
                    if (pv > least) { col.push_back(j); val.push_back(pv); }
                }
                out.alone_x[i] = (float)std::clamp(1.0 - rsum_all, 0.0, 1.0);
                sum_max_p += rmx;
                std::swap(BM, BN);
                const double top_v = top8(most);
                if (!std::isfinite(top_v)) { run_log_fallback(); return; }
                if (top_v > 0.0 && (top_v > 0x1p200 || top_v < 0x1p-200)) {
                    const int k = -std::ilogb(top_v);
                    const double c = std::ldexp(1.0, k);
                    for (size_t j = 0; j < n; ++j) { BM[j] *= c; BX1[j] *= c; BX2[j] *= c; }
                    b_x1_col0 *= c; b_x2_col0 *= c;
                    down -= k;
                }
            }
        }

        {
            double z_bwd = (double)e[0] * BM[0] + o1 * b_x1_col0 + o2 * b_x2_col0;
            double x = o1, y = o2;
            for (int j = 1; j < B; ++j) {
                z_bwd += (s1 * x + s2 * y) * (double)e[j] * BM[j];
                x *= m1; y *= m2;
            }
            const double log_z_bwd = (z_bwd > 0.0) ? (std::log(z_bwd) + down * 0.693147180559945309417) : -1e300;
            if (!std::isfinite(log_z_bwd) || std::fabs(log_z_bwd - out.log_z) > 1e-4) {
                run_log_fallback();
                return;
            }
        }

        std::reverse(col.begin(), col.end());
        std::reverse(val.begin(), val.end());
        const int all = (int)col.size();
        out.start[A] = 0;
        for (int i = 0; i < A; ++i) out.start[i] = all - out.start[i];
        for (int i = A; i > 0; --i) out.start[i] = out.start[i - 1];
        out.start[0] = 0;
        for (int j = 0; j < B; ++j) out.alone_y[j] = (float)std::clamp(1.0 - CSUM[j], 0.0, 1.0);
        out.mean_max_p = (float)(sum_max_p / std::max(1, A));
        out.exp_score_per_res = (float)(sum_exp_s / std::max(1, std::min(A, B)));
    }

    // 64-row tiled O((A/64 + 65) * B)-RAM 8-lane double-precision Pair-HMM with automatic log-space fallback
    template<class EvalStrip>
    CLADON_PE_INLINE void sum_pair_tiled_impl(
        int A, int B, EvalStrip& eval_strip, const Gaps& g, float least,
        Sparse& out, Work& w
    ) {
        out.rows = A; out.cols = B;
        out.start.assign(std::max(0, A) + 1, 0);
        out.col.clear(); out.p.clear();
        out.log_z = 0.0; out.mean_max_p = 0.0f; out.exp_score_per_res = 0.0f;
        out.alone_x.assign(std::max(0, A), 1.0f);
        out.alone_y.assign(std::max(0, B), 1.0f);
        if (A <= 0 || B <= 0) return;

        const double o1 = g.open1, o2 = g.open2, m1 = g.more1, m2 = g.more2;
        const double s1 = 1.0 - m1, s2 = 1.0 - m2, go = std::max(0.05, 1.0 - 2.0 * (o1 + o2));
        const size_t wide = ((size_t)B + 15) / 16 * 16;

        auto run_tiled_log_fallback = [&]() {
            std::vector<float> e_tmp((size_t)STEP * wide, 0.0f);
            std::vector<float> l_tmp((size_t)STEP * wide, 0.0f);
            sum_pair_log_checkpointed(
                A, B,
                [&](int i0, int bh, double* l_out, size_t wstr, float* r_out) {
                    eval_strip(i0, bh, e_tmp.data(), l_tmp.data(), wstr);
                    for (int r = 0; r < bh; ++r) {
                        const float* er = e_tmp.data() + (size_t)r * wstr;
                        const float* lr = l_tmp.data() + (size_t)r * wstr;
                        double* dst = l_out + (size_t)r * wstr;
                        float* rdst = r_out ? (r_out + (size_t)r * wstr) : nullptr;
                        for (int j = 0; j < B; ++j) {
                            dst[j] = (er[j] > 0.0f) ? std::log((double)er[j]) : LOG_NEG_INF;
                            if (rdst) rdst[j] = lr[j];
                        }
                        for (size_t j = B; j < wstr; ++j) {
                            dst[j] = LOG_NEG_INF;
                            if (rdst) rdst[j] = 0.0f;
                        }
                    }
                },
                g, least, out, w, true
            );
        };

        const double max_ext = std::max(m1, m2);
        const double max_span = (double)std::max(A, B) * ((max_ext > 1e-12) ? -std::log(max_ext) : 30.0);
        if (max_span >= 450.0 || o1 <= 0.0 || o2 <= 0.0) {
            run_tiled_log_fallback();
            return;
        }

        const double m1_2 = m1 * m1, m1_4 = m1_2 * m1_2, m2_2 = m2 * m2, m2_4 = m2_2 * m2_2;
        D8 p1, p2, r1, r2;
        {
            double x = 1.0, y = 1.0;
            for (int k = 0; k < 8; ++k) { x *= m1; y *= m2; p1[k] = x; p2[k] = y; r1[7 - k] = x; r2[7 - k] = y; }
        }

        const size_t n = ((size_t)B + 7) / 8 * 8, pad = n + 16;
        const int n_strips = (A + STEP - 1) / STEP;
        const size_t ck_stride = 4 * n + 4;
        double* const ck = w.ckpt.get((size_t)n_strips * ck_stride);
        w.ck_tot.resize(n_strips);
        double* const f_tile = w.tile.get((size_t)STEP * n);
        int up_tile[STEP];

        std::vector<float> e_tile((size_t)(STEP + 1) * wide, 0.0f);
        std::vector<float> l_tile((size_t)(STEP + 1) * wide, 0.0f);

        double* const st = w.state.get(11 * pad);
        std::memset(st, 0, 11 * pad * sizeof(double));
        double* const CSUM = st + 10 * pad + 8;
        double *T = st + 8, *X1 = st + pad + 8, *X2 = st + 2 * pad + 8, *TT = st + 3 * pad + 8, *FP = st + 4 * pad + 8;

        T[-1] = 1.0;
        {
            double x = o1, y = o2;
            for (int j = 0; j < B; ++j) { T[j] = s1 * x + s2 * y; x *= m1; y *= m2; }
        }
        double b1 = o1, b2 = o2;
        int total = 0;
        double last = 0.0;
        bool need_log = false;

        auto fwd_row = [&](int i, const float* ei, const double* fp_in, double* fi_out, int& up_out, double& last_out) {
            double c1 = 0.0, c2 = 0.0;
            D8 mb{}, most{};
            for (size_t j = 0; j < n; j += 8) {
                const D8 m = __builtin_convertvector(vload<F8>(ei + j), D8) * vload<D8>(T + j - 1);
                const D8 q = i ? vload<D8>(fp_in + j) : D8{};
                const D8 x1 = o1 * q + m1 * vload<D8>(X1 + j), x2 = o2 * q + m2 * vload<D8>(X2 + j);
                const D8 ms = __builtin_shufflevector(mb, m, 7, 8, 9, 10, 11, 12, 13, 14);
                const D8 y1 = run_right(o1 * ms, m1, m1_2, m1_4, p1, c1);
                const D8 y2 = run_right(o2 * ms, m2, m2_2, m2_4, p2, c2);
                const D8 t = go * m + s1 * (x1 + y1) + s2 * (x2 + y2);
                vstore(fi_out + j, m); vstore(X1 + j, x1); vstore(X2 + j, x2); vstore(TT + j, t);
                most = vmax_nan(most, t);
                mb = m;
                if (i == A - 1 && j + 8 >= (size_t)B && (size_t)B > j) {
                    const int k = B - 1 - (int)j;
                    last_out = m[k] + x1[k] + x2[k] + y1[k] + y2[k];
                }
            }
            TT[-1] = s1 * b1 + s2 * b2;
            b1 *= m1; b2 *= m2;
            std::swap(T, TT);
            const double top_v = top8(most);
            up_out = total;
            if (!std::isfinite(top_v)) { need_log = true; return; }
            if (top_v > 0.0 && (top_v > 0x1p200 || top_v < 0x1p-200)) {
                const int k = -std::ilogb(top_v);
                const double c = std::ldexp(1.0, k);
                for (size_t j = 0; j < n; ++j) { fi_out[j] *= c; X1[j] *= c; X2[j] *= c; T[j] *= c; }
                T[-1] *= c; b1 *= c; b2 *= c; last_out *= c;
                total -= k;
                up_out = total;
            }
            if ((o2 > 0.0 && m2 > 0.0 && b2 < 0x1p-800) || (o2 <= 0.0 && o1 > 0.0 && m1 > 0.0 && b1 < 0x1p-800)) need_log = true;
        };

        for (int s = 0; s < n_strips && !need_log; ++s) {
            const int i0 = s * STEP, i1 = std::min(A, i0 + STEP);
            eval_strip(i0, i1 - i0, e_tile.data(), nullptr, wide);
            double* ckp = ck + (size_t)s * ck_stride;
            std::memcpy(ckp, T - 1, (n + 1) * sizeof(double));
            std::memcpy(ckp + (n + 1), X1, n * sizeof(double));
            std::memcpy(ckp + (2 * n + 1), X2, n * sizeof(double));
            std::memcpy(ckp + (3 * n + 1), FP, n * sizeof(double));
            ckp[4 * n + 1] = b1;
            ckp[4 * n + 2] = b2;
            w.ck_tot[s] = total;

            for (int i = i0; i < i1 && !need_log; ++i) {
                int dummy_up = 0;
                double* fi = f_tile + (size_t)(i - i0) * n;
                const float* ei = e_tile.data() + (size_t)(i - i0) * wide;
                fwd_row(i, ei, (i == i0) ? FP : (f_tile + (size_t)(i - 1 - i0) * n), fi, dummy_up, last);
            }
            std::memcpy(FP, f_tile + (size_t)(i1 - 1 - i0) * n, n * sizeof(double));
        }

        const int total_final = total;
        const double last_final = last;
        if (need_log || !(last_final > 0.0) || !std::isfinite(last_final)) {
            run_tiled_log_fallback();
            return;
        }
        out.log_z = std::log(last_final) + total_final * 0.693147180559945309417;

        double *BM = st + 5 * pad + 8, *BN = st + 6 * pad + 8, *BX1 = st + 7 * pad + 8, *BX2 = st + 8 * pad + 8, *BU = st + 9 * pad + 8;
        std::memset(st + 5 * pad, 0, 5 * pad * sizeof(double));
        const double inverse = 1.0 / last_final;
        int down = 0;
        double b_x1_col0 = 0.0, b_x2_col0 = 0.0;
        w.row_buf.resize(n);
        float* const line = w.row_buf.data();
        vector<int>& col = out.col;
        vector<float>& val = out.p;
        double sum_max_p = 0.0, sum_exp_s = 0.0;

        for (int s = n_strips - 1; s >= 0; --s) {
            const int i0 = s * STEP, i1 = std::min(A, i0 + STEP);
            const int bh_ext = std::min(A, i1 + 1) - i0;
            eval_strip(i0, bh_ext, e_tile.data(), l_tile.data(), wide);

            const double* ckp = ck + (size_t)s * ck_stride;
            T = st + 8; TT = st + 3 * pad + 8;
            std::memset(T - 8, 0, pad * sizeof(double));
            std::memset(TT - 8, 0, pad * sizeof(double));
            std::memcpy(T - 1, ckp, (n + 1) * sizeof(double));
            std::memcpy(X1, ckp + (n + 1), n * sizeof(double));
            std::memcpy(X2, ckp + (2 * n + 1), n * sizeof(double));
            std::memcpy(FP, ckp + (3 * n + 1), n * sizeof(double));
            b1 = ckp[4 * n + 1];
            b2 = ckp[4 * n + 2];
            total = w.ck_tot[s];
            double dummy_last = 0.0;
            for (int i = i0; i < i1; ++i) {
                double* fi = f_tile + (size_t)(i - i0) * n;
                const float* ei = e_tile.data() + (size_t)(i - i0) * wide;
                fwd_row(i, ei, (i == i0) ? FP : (f_tile + (size_t)(i - 1 - i0) * n), fi, up_tile[i - i0], dummy_last);
            }

            for (int i = i1 - 1; i >= i0; --i) {
                const float* const en = (i + 1 < A) ? (e_tile.data() + (size_t)(i + 1 - i0) * wide) : nullptr;
                const double* const fi = f_tile + (size_t)(i - i0) * n;
                if (en) {
                    for (size_t j = 0; j < n; j += 8) vstore(BU + j, __builtin_convertvector(vload<F8>(en + j), D8) * vload<D8>(BM + j));
                    b_x1_col0 = s1 * BU[0] + m1 * b_x1_col0;
                    b_x2_col0 = s2 * BU[0] + m2 * b_x2_col0;
                } else {
                    for (size_t j = 0; j < n; ++j) BU[j] = 0.0;
                }
                BU[n] = 0.0;
                if ((size_t)B < n) { for (size_t j = B; j < n; ++j) BU[j] = 0.0; }
                double c1 = 0.0, c2 = 0.0;
                D8 most{};
                const double scale = std::ldexp(inverse, up_tile[i - i0] + down - total_final);
                for (size_t j = n; j > 0;) {
                    j -= 8;
                    const D8 u = vload<D8>(BU + j + 1);
                    D8 v1 = s1 * u, v2 = s2 * u;
                    D8 x1 = v1 + m1 * vload<D8>(BX1 + j), x2 = v2 + m2 * vload<D8>(BX2 + j);
                    D8 end{};
                    if (i == A - 1 && j + 8 >= (size_t)B && (size_t)B > j) {
                        end[B - 1 - (int)j] = 1.0;
                        v1 += end; v2 += end; x1 += end; x2 += end;
                    }
                    const double k1 = c1, k2 = c2;
                    const D8 y1 = run_left(v1, m1, m1_2, m1_4, r1, c1);
                    const D8 y2 = run_left(v2, m2, m2_2, m2_4, r2, c2);
                    const D8 z1 = __builtin_shufflevector(y1, D8{} + k1, 1, 2, 3, 4, 5, 6, 7, 8);
                    const D8 z2 = __builtin_shufflevector(y2, D8{} + k2, 1, 2, 3, 4, 5, 6, 7, 8);
                    const D8 m = go * u + o1 * (vload<D8>(BX1 + j) + z1) + o2 * (vload<D8>(BX2 + j) + z2) + end;
                    const D8 p_raw = vload<D8>(fi + j) * m * scale;
                    if (p_raw_exceeds_bound(p_raw, 1.001)) { run_tiled_log_fallback(); return; }
                    const D8 z0{}, one8 = z0 + 1.0;
                    D8 p = p_raw > z0 ? p_raw : z0;
                    p = p < one8 ? p : one8;
                    vstore(CSUM + j, vload<D8>(CSUM + j) + p);
                    vstore(line + j, __builtin_convertvector(p, F8));
                    vstore(BN + j, m); vstore(BX1 + j, x1); vstore(BX2 + j, x2);
                    most = vmax_nan(most, m); most = vmax_nan(most, x1); most = vmax_nan(most, y1);
                }
                out.start[i] = (int)col.size();
                float rmx = 0.0f;
                const float* lrow = l_tile.data() + (size_t)(i - i0) * wide;
                double rsum_all = 0.0;
                for (int j = B - 1; j >= 0; --j) {
                    const float pv = std::clamp(line[j], 0.0f, 1.0f);
                    if (pv > 0.0f) rsum_all += (double)pv;
                    if (pv > 1e-5f) {
                        if (pv > rmx) rmx = pv;
                        sum_exp_s += (double)pv * (double)lrow[j];
                    }
                    if (pv > least) { col.push_back(j); val.push_back(pv); }
                }
                out.alone_x[i] = (float)std::clamp(1.0 - rsum_all, 0.0, 1.0);
                sum_max_p += rmx;
                std::swap(BM, BN);
                const double top_b = top8(most);
                if (!std::isfinite(top_b)) { run_tiled_log_fallback(); return; }
                if (top_b > 0.0 && (top_b > 0x1p200 || top_b < 0x1p-200)) {
                    const int k = -std::ilogb(top_b);
                    const double c = std::ldexp(1.0, k);
                    for (size_t j = 0; j < n; ++j) { BM[j] *= c; BX1[j] *= c; BX2[j] *= c; }
                    b_x1_col0 *= c; b_x2_col0 *= c;
                    down -= k;
                }
            }
        }
        {
            // Strip s == 0 was just evaluated last, so e_tile[0..B-1] holds exact row 0!
            double z_bwd = (double)e_tile[0] * BM[0] + o1 * b_x1_col0 + o2 * b_x2_col0;
            double x = o1, y = o2;
            for (int j = 1; j < B; ++j) {
                z_bwd += (s1 * x + s2 * y) * (double)e_tile[j] * BM[j];
                x *= m1; y *= m2;
            }
            const double log_z_bwd = (z_bwd > 0.0) ? (std::log(z_bwd) + down * 0.693147180559945309417) : -1e300;
            if (!std::isfinite(log_z_bwd) || std::fabs(log_z_bwd - out.log_z) > 1e-4) {
                run_tiled_log_fallback();
                return;
            }
        }
        std::reverse(col.begin(), col.end());
        std::reverse(val.begin(), val.end());
        const int all = (int)col.size();
        out.start[A] = 0;
        for (int i = 0; i < A; ++i) out.start[i] = all - out.start[i];
        for (int i = A; i > 0; --i) out.start[i] = out.start[i - 1];
        out.start[0] = 0;
        for (int j = 0; j < B; ++j) out.alone_y[j] = (float)std::clamp(1.0 - CSUM[j], 0.0, 1.0);
        out.mean_max_p = (float)(sum_max_p / std::max(1, A));
        out.exp_score_per_res = (float)(sum_exp_s / std::max(1, std::min(A, B)));
    }

    template<class EvalStrip>
    CLADON_PE_INLINE double sum_template_impl(
        int M, int L, EvalStrip& eval_strip, const TemplateSteps& ts, float least,
        Sparse& out, vector<double>& col_mass, Work& w
    ) {
        out.rows = M; out.cols = L;
        out.start.assign(std::max(0, M) + 1, 0);
        out.col.clear(); out.p.clear();
        out.log_z = 0.0; out.mean_max_p = 0.0f; out.exp_score_per_res = 0.0f;
        col_mass.assign(std::max(0, L), 0.0);
        if (M <= 0 || L <= 0) return 0.0;

        const double max_te = std::max(ts.e1, ts.e2);
        const double tpl_h_span = (double)L * ((max_te > 1e-12) ? -std::log(max_te) : 30.0);
        if (tpl_h_span >= 450.0 || ts.e1 < 1e-6 || ts.e2 < 1e-6) {
            return sum_template_log_checkpointed(M, L, eval_strip, ts, least, out, col_mass, w);
        }

        const double e1 = ts.e1, e2 = ts.e2, q1 = 1.0 - e1, q2 = 1.0 - e2;
        const double e1_2 = e1 * e1, e1_4 = e1_2 * e1_2, e2_2 = e2 * e2, e2_4 = e2_2 * e2_2;
        D8 p1, p2, r1, r2;
        {
            double x = 1.0, y = 1.0;
            for (int k = 0; k < 8; ++k) { x *= e1; y *= e2; p1[k] = x; p2[k] = y; r1[7 - k] = x; r2[7 - k] = y; }
        }

        const size_t W = (size_t)L + 1;
        const size_t n = (W + 7) / 8 * 8;
        const size_t wide = (W + 15) / 16 * 16;
        const size_t pad = n + 16;
        const int n_strips = (M + STEP - 1) / STEP;
        const size_t ck_stride = 4 * n;
        double* const ck = w.ckpt.get((size_t)n_strips * ck_stride);
        w.ck_tot.resize(n_strips);
        double* const f_tile = w.tile.get((size_t)STEP * n);
        float* const s_tile = w.e.get((size_t)(STEP + 1) * wide);
        int up_tile[STEP];

        double* const st = w.state.get(12 * pad);
        std::memset(st, 0, 12 * pad * sizeof(double));
        double *Fm = st + 8, *Fd = st + pad + 8, *F1 = st + 2 * pad + 8, *F2 = st + 3 * pad + 8;
        double *Nm = st + 4 * pad + 8, *Nd = st + 5 * pad + 8;

        auto run_ins = [&](int c) {
            const double i1 = ts.i1[c], i2 = ts.i2[c];
            double c1 = 0.0, c2 = 0.0;
            D8 prev_x{};
            for (size_t j = 0; j < n; j += 8) {
                const D8 x = vload<D8>(Fm + j) + vload<D8>(Fd + j);
                const D8 xs = __builtin_shufflevector(prev_x, x, 7, 8, 9, 10, 11, 12, 13, 14);
                D8 a1 = run_right(i1 * xs, e1, e1_2, e1_4, p1, c1);
                D8 a2 = run_right(i2 * xs, e2, e2_2, e2_4, p2, c2);
                vstore(F1 + j, a1);
                vstore(F2 + j, a2);
                prev_x = x;
            }
            for (size_t j = W; j < n; ++j) { F1[j] = 0.0; F2[j] = 0.0; }
        };

        Fm[0] = 1.0;
        run_ins(0);
        int total = 0;
        bool need_log_fallback = false;

        auto fwd_col = [&](int c, const float* s_row, double* fm_out, int& up_out) {
            const double MM = ts.mm[c], MD = ts.md[c], DM = ts.dm[c], DD = ts.dd[c];
            D8 prev_pe{}, prev_fd{}, most{};
            for (size_t j = 0; j < n; j += 8) {
                const D8 pe = vload<D8>(Fm + j) + q1 * vload<D8>(F1 + j) + q2 * vload<D8>(F2 + j);
                const D8 fd = vload<D8>(Fd + j);
                const D8 dc = MD * pe + DD * fd;
                const D8 pe_s = __builtin_shufflevector(prev_pe, pe, 7, 8, 9, 10, 11, 12, 13, 14);
                const D8 fd_s = __builtin_shufflevector(prev_fd, fd, 7, 8, 9, 10, 11, 12, 13, 14);
                const D8 se = __builtin_convertvector(vload<F8>(s_row + j), D8);
                const D8 mc = se * (MM * pe_s + DM * fd_s);
                vstore(Nm + j, mc);
                vstore(Nd + j, dc);
                vstore(fm_out + j, mc);
                most = vmax_nan(most, mc);
                most = vmax_nan(most, dc);
                prev_pe = pe;
                prev_fd = fd;
            }
            for (size_t j = W; j < n; ++j) { Nm[j] = 0.0; Nd[j] = 0.0; fm_out[j] = 0.0; }
            std::swap(Fm, Nm);
            std::swap(Fd, Nd);
            run_ins(c + 1);
            const double top_v = top8(most);
            up_out = total;
            if (!std::isfinite(top_v)) { need_log_fallback = true; return; }
            if (top_v > 0.0 && (top_v > 0x1p200 || top_v < 0x1p-200)) {
                const int k = -std::ilogb(top_v);
                const double sc = std::ldexp(1.0, k);
                for (size_t j = 0; j < n; ++j) {
                    fm_out[j] *= sc; Fm[j] *= sc; Fd[j] *= sc; F1[j] *= sc; F2[j] *= sc;
                }
                total -= k;
                up_out = total;
            }
            if (Fd[0] > 0.0 && Fd[0] < 0x1p-800) need_log_fallback = true;
        };

        for (int s = 0; s < n_strips && !need_log_fallback; ++s) {
            const int c0 = s * STEP, c1 = std::min(M, c0 + STEP);
            double* ckp = ck + (size_t)s * ck_stride;
            std::memcpy(ckp, Fm, n * sizeof(double));
            std::memcpy(ckp + n, Fd, n * sizeof(double));
            std::memcpy(ckp + 2 * n, F1, n * sizeof(double));
            std::memcpy(ckp + 3 * n, F2, n * sizeof(double));
            w.ck_tot[s] = total;

            eval_strip(c0, c1, s_tile, wide);
            for (int c = c0; c < c1 && !need_log_fallback; ++c) {
                int dummy_up = 0;
                fwd_col(c, s_tile + (size_t)(c - c0) * wide, f_tile + (size_t)(c - c0) * n, dummy_up);
            }
        }

        const double last_final = Fm[L] + Fd[L] + F1[L] + F2[L];
        const int total_final = total;
        if (need_log_fallback || !(last_final > 0.0) || !std::isfinite(last_final)) {
            return sum_template_log_checkpointed(M, L, eval_strip, ts, least, out, col_mass, w);
        }
        out.log_z = std::log(last_final) + total_final * 0.693147180559945309417;

        double *Bm = st + 6 * pad + 8, *Bd = st + 7 * pad + 8, *B1 = st + 8 * pad + 8, *B2 = st + 9 * pad + 8;
        double *Um = st + 10 * pad + 8, *Ud = st + 11 * pad + 8;
        std::memset(st + 6 * pad, 0, 6 * pad * sizeof(double));

        Bm[L] = Bd[L] = B1[L] = B2[L] = 1.0;
        for (int j = L - 1; j >= 0; --j) {
            B1[j] = e1 * B1[j + 1];
            B2[j] = e2 * B2[j + 1];
            Bm[j] = Bd[j] = ts.i1[M] * B1[j + 1] + ts.i2[M] * B2[j + 1];
        }

        const double inverse = 1.0 / last_final;
        int down = 0;
        w.row_buf.resize(n);
        float* const line = w.row_buf.data();
        vector<int>& col = out.col;
        vector<float>& val = out.p;

        for (int s = n_strips - 1; s >= 0; --s) {
            const int c0 = s * STEP, c1 = std::min(M, c0 + STEP);
            const double* ckp = ck + (size_t)s * ck_stride;
            Fm = st + 8; Fd = st + pad + 8; Nm = st + 4 * pad + 8; Nd = st + 5 * pad + 8;
            std::memcpy(Fm, ckp, n * sizeof(double));
            std::memcpy(Fd, ckp + n, n * sizeof(double));
            std::memcpy(F1, ckp + 2 * n, n * sizeof(double));
            std::memcpy(F2, ckp + 3 * n, n * sizeof(double));
            total = w.ck_tot[s];

            eval_strip(c0, c1, s_tile, wide);
            for (int c = c0; c < c1; ++c) {
                fwd_col(c, s_tile + (size_t)(c - c0) * wide, f_tile + (size_t)(c - c0) * n, up_tile[c - c0]);
            }

            for (int c = c1 - 1; c >= c0; --c) {
                const double* const fm_cur = f_tile + (size_t)(c - c0) * n;
                const double scale = std::ldexp(inverse, up_tile[c - c0] + down - total_final);
                const D8 z0{}, one8 = z0 + 1.0;
                for (size_t j = 0; j < n; j += 8) {
                    const D8 p_raw = vload<D8>(fm_cur + j) * vload<D8>(Bm + j) * scale;
                    if (p_raw_exceeds_bound(p_raw, 1.001)) {
                        return sum_template_log_checkpointed(M, L, eval_strip, ts, least, out, col_mass, w);
                    }
                    D8 p = p_raw > z0 ? p_raw : z0;
                    p = p < one8 ? p : one8;
                    vstore(line + j, __builtin_convertvector(p, F8));
                }
                out.start[c] = (int)col.size();
                for (int j = L; j >= 1; --j) {
                    const float pv = std::clamp(line[j], 0.0f, 1.0f);
                    if (pv > 0.0f) col_mass[j - 1] += (double)pv;
                    if (pv > least) { col.push_back(j - 1); val.push_back(pv); }
                }

                const float* const s_row = s_tile + (size_t)(c - c0) * wide;
                const double MM = ts.mm[c], MD = ts.md[c], DM = ts.dm[c], DD = ts.dd[c];
                const double i1 = ts.i1[c], i2 = ts.i2[c];
                double c_l1 = 0.0, c_l2 = 0.0;
                double next_sb = 0.0;
                D8 most{};
                for (size_t j = n; j > 0;) {
                    j -= 8;
                    const D8 sb = __builtin_convertvector(vload<F8>(s_row + j), D8) * vload<D8>(Bm + j);
                    const D8 go_v = __builtin_shufflevector(sb, D8{} + next_sb, 1, 2, 3, 4, 5, 6, 7, 8);
                    next_sb = sb[0];
                    D8 skip = vload<D8>(Bd + j);
                    if (j + 8 > W) {
                        for (int k = 0; k < 8; ++k) if (j + k >= W) skip[k] = 0.0;
                    }
                    const D8 x = MM * go_v + MD * skip;
                    const double k1 = c_l1, k2 = c_l2;
                    const D8 a1 = run_left(q1 * x, e1, e1_2, e1_4, r1, c_l1);
                    const D8 a2 = run_left(q2 * x, e2, e2_2, e2_4, r2, c_l2);
                    const D8 b1_s = __builtin_shufflevector(a1, D8{} + k1, 1, 2, 3, 4, 5, 6, 7, 8);
                    const D8 b2_s = __builtin_shufflevector(a2, D8{} + k2, 1, 2, 3, 4, 5, 6, 7, 8);
                    const D8 in_v = i1 * b1_s + i2 * b2_s;
                    const D8 mc = x + in_v;
                    const D8 dc = DM * go_v + DD * skip + in_v;
                    vstore(Um + j, mc);
                    vstore(Ud + j, dc);
                    vstore(B1 + j, a1);
                    vstore(B2 + j, a2);
                    most = vmax_nan(most, mc);
                    most = vmax_nan(most, dc);
                }
                for (size_t j = W; j < n; ++j) { Um[j] = 0.0; Ud[j] = 0.0; B1[j] = 0.0; B2[j] = 0.0; }
                std::swap(Bm, Um);
                std::swap(Bd, Ud);
                const double top_v = top8(most);
                if (!std::isfinite(top_v)) {
                    return sum_template_log_checkpointed(M, L, eval_strip, ts, least, out, col_mass, w);
                }
                if (top_v > 0.0 && (top_v > 0x1p200 || top_v < 0x1p-200)) {
                    const int k = -std::ilogb(top_v);
                    const double sc = std::ldexp(1.0, k);
                    for (size_t j = 0; j < n; ++j) { Bm[j] *= sc; Bd[j] *= sc; B1[j] *= sc; B2[j] *= sc; }
                    down -= k;
                }
            }
        }

        {
            const double log_z_bwd = (Bm[0] > 0.0) ? (std::log(Bm[0]) + down * 0.693147180559945309417) : -1e300;
            if (!std::isfinite(log_z_bwd) || std::fabs(log_z_bwd - out.log_z) > 1e-4) {
                return sum_template_log_checkpointed(M, L, eval_strip, ts, least, out, col_mass, w);
            }
        }

        std::reverse(col.begin(), col.end());
        std::reverse(val.begin(), val.end());
        const int all = (int)col.size();
        out.start[M] = 0;
        for (int c = 0; c < M; ++c) out.start[c] = all - out.start[c];
        for (int c = M; c > 0; --c) out.start[c] = out.start[c - 1];
        out.start[0] = 0;
        return out.log_z;
    }
};

static inline void transpose_sparse_inplace(const Sparse& src, Sparse& dst) {
    dst.rows = src.cols;
    dst.cols = src.rows;
    dst.log_z = src.log_z;
    dst.exp_score_per_res = src.exp_score_per_res;
    dst.alone_x = src.alone_y;
    dst.alone_y = src.alone_x;
    dst.start.assign(std::max(0, src.cols) + 1, 0);
    dst.col.resize(src.col.size());
    dst.p.resize(src.p.size());
    for (int c : src.col) ++dst.start[c + 1];
    for (int j = 0; j < src.cols; ++j) dst.start[j + 1] += dst.start[j];
    vector<int> at(dst.start.begin(), dst.start.end() - 1);
    for (int i = 0; i < src.rows; ++i) {
        for (int k = src.start[i]; k < src.start[i + 1]; ++k) {
            const int q = at[src.col[k]]++;
            dst.col[q] = i;
            dst.p[q] = src.p[k];
        }
    }
    double sum_mx = 0.0;
    for (int i = 0; i < dst.rows; ++i) {
        float rmx = 0.0f;
        for (int k = dst.start[i]; k < dst.start[i + 1]; ++k) if (dst.p[k] > rmx) rmx = dst.p[k];
        sum_mx += rmx;
    }
    dst.mean_max_p = (dst.rows > 0) ? (float)(sum_mx / dst.rows) : 0.0f;
}

CLADON_PE_V4 void sum_pair_v4(int A, int B, const float* e, size_t wide, const Gaps& g, float least, Sparse& out, Work& w, const float* rl = nullptr, size_t ls = 0, float rs = 1.0f) {
    EngineKernel<4>::sum_pair_impl(A, B, e, wide, g, least, out, w, rl, ls, rs);
}
CLADON_PE_V3 void sum_pair_v3(int A, int B, const float* e, size_t wide, const Gaps& g, float least, Sparse& out, Work& w, const float* rl = nullptr, size_t ls = 0, float rs = 1.0f) {
    EngineKernel<3>::sum_pair_impl(A, B, e, wide, g, least, out, w, rl, ls, rs);
}
static void sum_pair_v1(int A, int B, const float* e, size_t wide, const Gaps& g, float least, Sparse& out, Work& w, const float* rl = nullptr, size_t ls = 0, float rs = 1.0f) {
    EngineKernel<1>::sum_pair_impl(A, B, e, wide, g, least, out, w, rl, ls, rs);
}
static inline void sum_alignments(int A, int B, const float* e, size_t wide, const Gaps& g, float least, Sparse& out, Work& w, const float* raw_log = nullptr, size_t log_stride = 0, float raw_scale = 1.0f) {
    const int lv = isa_level();
    auto fn = (lv == 4 ? sum_pair_v4 : lv == 3 ? sum_pair_v3 : sum_pair_v1);
    if (A < B && A > 0) {
        // Canonical A >= B orientation guarantees bit-exact transpose symmetry across unequal sequence lengths!
        const size_t wide_a = ((size_t)A + 15) / 16 * 16;
        vector<float> eT((size_t)B * wide_a, 0.0f);
        vector<float> rlT;
        if (raw_log) rlT.assign((size_t)B * wide_a, 0.0f);
        for (int i = 0; i < A; ++i) {
            const float* er = e + (size_t)i * wide;
            const float* lr = raw_log ? (raw_log + (size_t)i * log_stride) : nullptr;
            for (int j = 0; j < B; ++j) {
                eT[(size_t)j * wide_a + i] = er[j];
                if (lr) rlT[(size_t)j * wide_a + i] = lr[j];
            }
        }
        Sparse tmp;
        fn(B, A, eT.data(), wide_a, g, least, tmp, w, raw_log ? rlT.data() : nullptr, wide_a, raw_scale);
        transpose_sparse_inplace(tmp, out);
        return;
    }
    fn(A, B, e, wide, g, least, out, w, raw_log, log_stride, raw_scale);
}

template<class EvalStrip> CLADON_PE_V4 void sum_pair_tiled_v4(int A, int B, EvalStrip& ev, const Gaps& g, float least, Sparse& out, Work& w) {
    EngineKernel<4>::sum_pair_tiled_impl(A, B, ev, g, least, out, w);
}
template<class EvalStrip> CLADON_PE_V3 void sum_pair_tiled_v3(int A, int B, EvalStrip& ev, const Gaps& g, float least, Sparse& out, Work& w) {
    EngineKernel<3>::sum_pair_tiled_impl(A, B, ev, g, least, out, w);
}
template<class EvalStrip> static void sum_pair_tiled_v1(int A, int B, EvalStrip& ev, const Gaps& g, float least, Sparse& out, Work& w) {
    EngineKernel<1>::sum_pair_tiled_impl(A, B, ev, g, least, out, w);
}
template<class EvalStrip> static inline void sum_alignments_tiled(int A, int B, EvalStrip&& ev, const Gaps& g, float least, Sparse& out, Work& w) {
    const int lv = isa_level();
    (lv == 4 ? sum_pair_tiled_v4<EvalStrip> : lv == 3 ? sum_pair_tiled_v3<EvalStrip> : sum_pair_tiled_v1<EvalStrip>)(A, B, ev, g, least, out, w);
}

template<class EvalStrip> CLADON_PE_V4 double sum_tpl_v4(int M, int L, EvalStrip& ev, const TemplateSteps& ts, float least, Sparse& out, vector<double>& cm, Work& w) {
    return EngineKernel<4>::sum_template_impl(M, L, ev, ts, least, out, cm, w);
}
template<class EvalStrip> CLADON_PE_V3 double sum_tpl_v3(int M, int L, EvalStrip& ev, const TemplateSteps& ts, float least, Sparse& out, vector<double>& cm, Work& w) {
    return EngineKernel<3>::sum_template_impl(M, L, ev, ts, least, out, cm, w);
}
template<class EvalStrip> static double sum_tpl_v1(int M, int L, EvalStrip& ev, const TemplateSteps& ts, float least, Sparse& out, vector<double>& cm, Work& w) {
    return EngineKernel<1>::sum_template_impl(M, L, ev, ts, least, out, cm, w);
}
template<class EvalStrip> static inline double sum_template(int M, int L, EvalStrip&& ev, const TemplateSteps& ts, float least, Sparse& out, vector<double>& col_mass, Work& w) {
    const int lv = isa_level();
    return (lv == 4 ? sum_tpl_v4<EvalStrip> : lv == 3 ? sum_tpl_v3<EvalStrip> : sum_tpl_v1<EvalStrip>)(M, L, ev, ts, least, out, col_mass, w);
}

struct SparseEntry {
    int i, j;
    float w;
};

struct FenwickMax {
    vector<double> val;
    vector<int> idx;
    vector<int> prev;

    double solve(int A, int B, const vector<SparseEntry>& entries, bool pair_zero_gaps, vector<array<int, 2>>& path) {
        path.clear();
        if (A <= 0 || B <= 0) return 0.0;
        if (entries.empty()) {
            if (pair_zero_gaps) {
                const int m = std::min(A, B);
                for (int k = m; k >= 1; --k) path.push_back({A - k, B - k});
                std::reverse(path.begin(), path.end());
            }
            return 0.0;
        }

        val.assign((size_t)B + 1, 0.0);
        idx.assign((size_t)B + 1, -1);
        const int E = (int)entries.size();
        prev.assign(E, -1);

        auto query = [&](int j1, double& best_v, int& best_k) {
            best_v = 0.0; best_k = -1;
            for (int x = j1; x > 0; x -= x & -x) {
                if (val[x] > best_v || (val[x] == best_v && idx[x] > best_k && val[x] > 0.0)) {
                    best_v = val[x];
                    best_k = idx[x];
                }
            }
        };
        auto update = [&](int j1, double v, int k) {
            for (int x = j1; x <= B; x += x & -x) {
                if (v > val[x] || (v == val[x] && k > idx[x])) {
                    val[x] = v;
                    idx[x] = k;
                }
            }
        };

        double best_tot = 0.0;
        int best_end = -1;
        for (int e = 0; e < E; ++e) {
            const float w = entries[e].w;
            if (!(w > 0.0f)) continue;
            const int j = entries[e].j;
            double pv = 0.0;
            int pk = -1;
            query(j, pv, pk);
            const double nv = pv + (double)w;
            prev[e] = pk;
            update(j + 1, nv, e);
            if (nv > best_tot || (nv == best_tot && e > best_end)) {
                best_tot = nv;
                best_end = e;
            }
        }

        vector<array<int, 2>> pos_anchors;
        for (int cur = best_end; cur >= 0; cur = prev[cur]) {
            pos_anchors.push_back({entries[cur].i, entries[cur].j});
        }
        std::reverse(pos_anchors.begin(), pos_anchors.end());

        if (!pair_zero_gaps) {
            path = std::move(pos_anchors);
            return best_tot;
        }

        int pi = -1, pj = -1;
        auto fill_box = [&](int ni, int nj) {
            const int da = ni - 1 - pi, db = nj - 1 - pj;
            const int m = std::min(da, db);
            for (int k = m; k >= 1; --k) path.push_back({ni - k, nj - k});
        };
        for (auto [ai, aj] : pos_anchors) {
            fill_box(ai, aj);
            path.push_back({ai, aj});
            pi = ai; pj = aj;
        }
        fill_box(A, B);
        return best_tot;
    }
};

// Zero-FMA AVX-512 / AVX2 register-blocked matrix multiply C[i * stride + j] = sum_{d=0..K-1} A[i*K + d] * B[j*K + d]
template<int LV>
CLADON_PE_INLINE void products_nt_impl(const float* A, int M, const float* B, int N, int K, float* C, size_t stride) {
    if (M <= 0 || stride == 0) return;
    for (int i = 0; i < M; ++i) std::memset(C + (size_t)i * stride, 0, stride * sizeof(float));
    if (N <= 0 || K <= 0) return;

    auto hsum16 = [](const F16& v) -> float {
        const F8 lo = __builtin_shufflevector(v, v, 0, 1, 2, 3, 4, 5, 6, 7);
        const F8 hi = __builtin_shufflevector(v, v, 8, 9, 10, 11, 12, 13, 14, 15);
        const F8 s8 = lo + hi;
        return (s8[0] + s8[1]) + (s8[2] + s8[3]) + (s8[4] + s8[5]) + (s8[6] + s8[7]);
    };

    const int K16 = (K / 16) * 16;
    int i = 0;
    for (; i + 4 <= M; i += 4) {
        const float* a0 = A + (size_t)(i + 0) * K;
        const float* a1 = A + (size_t)(i + 1) * K;
        const float* a2 = A + (size_t)(i + 2) * K;
        const float* a3 = A + (size_t)(i + 3) * K;
        int j = 0;
        for (; j + 4 <= N; j += 4) {
            const float* b0 = B + (size_t)(j + 0) * K;
            const float* b1 = B + (size_t)(j + 1) * K;
            const float* b2 = B + (size_t)(j + 2) * K;
            const float* b3 = B + (size_t)(j + 3) * K;
            F16 s00{}, s01{}, s02{}, s03{};
            F16 s10{}, s11{}, s12{}, s13{};
            F16 s20{}, s21{}, s22{}, s23{};
            F16 s30{}, s31{}, s32{}, s33{};
            for (int d = 0; d < K16; d += 16) {
                const F16 u0 = vload<F16>(a0 + d), u1 = vload<F16>(a1 + d), u2 = vload<F16>(a2 + d), u3 = vload<F16>(a3 + d);
                const F16 v0 = vload<F16>(b0 + d), v1 = vload<F16>(b1 + d), v2 = vload<F16>(b2 + d), v3 = vload<F16>(b3 + d);
                s00 += u0 * v0; s01 += u0 * v1; s02 += u0 * v2; s03 += u0 * v3;
                s10 += u1 * v0; s11 += u1 * v1; s12 += u1 * v2; s13 += u1 * v3;
                s20 += u2 * v0; s21 += u2 * v1; s22 += u2 * v2; s23 += u2 * v3;
                s30 += u3 * v0; s31 += u3 * v1; s32 += u3 * v2; s33 += u3 * v3;
            }
            float c00 = hsum16(s00), c01 = hsum16(s01), c02 = hsum16(s02), c03 = hsum16(s03);
            float c10 = hsum16(s10), c11 = hsum16(s11), c12 = hsum16(s12), c13 = hsum16(s13);
            float c20 = hsum16(s20), c21 = hsum16(s21), c22 = hsum16(s22), c23 = hsum16(s23);
            float c30 = hsum16(s30), c31 = hsum16(s31), c32 = hsum16(s32), c33 = hsum16(s33);
            for (int d = K16; d < K; ++d) {
                c00 += a0[d] * b0[d]; c01 += a0[d] * b1[d]; c02 += a0[d] * b2[d]; c03 += a0[d] * b3[d];
                c10 += a1[d] * b0[d]; c11 += a1[d] * b1[d]; c12 += a1[d] * b2[d]; c13 += a1[d] * b3[d];
                c20 += a2[d] * b0[d]; c21 += a2[d] * b1[d]; c22 += a2[d] * b2[d]; c23 += a2[d] * b3[d];
                c30 += a3[d] * b0[d]; c31 += a3[d] * b1[d]; c32 += a3[d] * b2[d]; c33 += a3[d] * b3[d];
            }
            C[(size_t)(i + 0) * stride + j + 0] = c00; C[(size_t)(i + 0) * stride + j + 1] = c01; C[(size_t)(i + 0) * stride + j + 2] = c02; C[(size_t)(i + 0) * stride + j + 3] = c03;
            C[(size_t)(i + 1) * stride + j + 0] = c10; C[(size_t)(i + 1) * stride + j + 1] = c11; C[(size_t)(i + 1) * stride + j + 2] = c12; C[(size_t)(i + 1) * stride + j + 3] = c13;
            C[(size_t)(i + 2) * stride + j + 0] = c20; C[(size_t)(i + 2) * stride + j + 1] = c21; C[(size_t)(i + 2) * stride + j + 2] = c22; C[(size_t)(i + 2) * stride + j + 3] = c23;
            C[(size_t)(i + 3) * stride + j + 0] = c30; C[(size_t)(i + 3) * stride + j + 1] = c31; C[(size_t)(i + 3) * stride + j + 2] = c32; C[(size_t)(i + 3) * stride + j + 3] = c33;
        }
        for (; j < N; ++j) {
            const float* bj = B + (size_t)j * K;
            F16 s0{}, s1{}, s2{}, s3{};
            for (int d = 0; d < K16; d += 16) {
                const F16 vj = vload<F16>(bj + d);
                s0 += vload<F16>(a0 + d) * vj;
                s1 += vload<F16>(a1 + d) * vj;
                s2 += vload<F16>(a2 + d) * vj;
                s3 += vload<F16>(a3 + d) * vj;
            }
            float c0 = hsum16(s0), c1 = hsum16(s1), c2 = hsum16(s2), c3 = hsum16(s3);
            for (int d = K16; d < K; ++d) {
                c0 += a0[d] * bj[d]; c1 += a1[d] * bj[d]; c2 += a2[d] * bj[d]; c3 += a3[d] * bj[d];
            }
            C[(size_t)(i + 0) * stride + j] = c0;
            C[(size_t)(i + 1) * stride + j] = c1;
            C[(size_t)(i + 2) * stride + j] = c2;
            C[(size_t)(i + 3) * stride + j] = c3;
        }
    }
    for (; i < M; ++i) {
        const float* ai = A + (size_t)i * K;
        float* ci = C + (size_t)i * stride;
        for (int j = 0; j < N; ++j) {
            const float* bj = B + (size_t)j * K;
            F16 s{};
            for (int d = 0; d < K16; d += 16) s += vload<F16>(ai + d) * vload<F16>(bj + d);
            float c = hsum16(s);
            for (int d = K16; d < K; ++d) c += ai[d] * bj[d];
            ci[j] = c;
        }
    }
}

CLADON_PE_V4 void products_nt_v4(const float* A, int M, const float* B, int N, int K, float* C, size_t s) { products_nt_impl<4>(A, M, B, N, K, C, s); }
CLADON_PE_V3 void products_nt_v3(const float* A, int M, const float* B, int N, int K, float* C, size_t s) { products_nt_impl<3>(A, M, B, N, K, C, s); }
static void products_nt_v1(const float* A, int M, const float* B, int N, int K, float* C, size_t s) { products_nt_impl<1>(A, M, B, N, K, C, s); }
static inline void products_nt(const float* A, int M, const float* B, int N, int K, float* C, size_t stride) {
    const int lv = isa_level();
    (lv == 4 ? products_nt_v4 : lv == 3 ? products_nt_v3 : products_nt_v1)(A, M, B, N, K, C, stride);
}

template<int LV>
CLADON_PE_INLINE float dot_f32_impl(const float* a, const float* b, int D) {
    const int D16 = (D / 16) * 16;
    F16 s{};
    for (int d = 0; d < D16; d += 16) s += vload<F16>(a + d) * vload<F16>(b + d);
    const F8 lo = __builtin_shufflevector(s, s, 0, 1, 2, 3, 4, 5, 6, 7);
    const F8 hi = __builtin_shufflevector(s, s, 8, 9, 10, 11, 12, 13, 14, 15);
    const F8 s8 = lo + hi;
    float c = (s8[0] + s8[1]) + (s8[2] + s8[3]) + (s8[4] + s8[5]) + (s8[6] + s8[7]);
    for (int d = D16; d < D; ++d) c += a[d] * b[d];
    return c;
}
CLADON_PE_V4 float dot_f32_v4(const float* a, const float* b, int D) { return dot_f32_impl<4>(a, b, D); }
CLADON_PE_V3 float dot_f32_v3(const float* a, const float* b, int D) { return dot_f32_impl<3>(a, b, D); }
static float dot_f32_v1(const float* a, const float* b, int D) { return dot_f32_impl<1>(a, b, D); }
static inline float dot_f32(const float* a, const float* b, int D) {
    const int lv = isa_level();
    return (lv == 4 ? dot_f32_v4 : lv == 3 ? dot_f32_v3 : dot_f32_v1)(a, b, D);
}

template<int LV>
CLADON_PE_INLINE void scale_exp_rows_impl(const float* S, float* E, int M, int L, size_t wide, float beta) {
    const F16 vb = F16{} + beta;
    for (int i = 0; i < M; ++i) {
        const float* sr = S + (size_t)i * wide;
        float* er = E + (size_t)i * wide;
        for (size_t j = 0; j < wide; j += 16) vstore(er + j, exp_of(vb * vload<F16>(sr + j)));
        for (size_t j = L; j < wide; ++j) er[j] = 0.0f;
    }
}
CLADON_PE_V4 void scale_exp_rows_v4(const float* S, float* E, int M, int L, size_t w, float b) { scale_exp_rows_impl<4>(S, E, M, L, w, b); }
CLADON_PE_V3 void scale_exp_rows_v3(const float* S, float* E, int M, int L, size_t w, float b) { scale_exp_rows_impl<3>(S, E, M, L, w, b); }
static void scale_exp_rows_v1(const float* S, float* E, int M, int L, size_t w, float b) { scale_exp_rows_impl<1>(S, E, M, L, w, b); }
static inline void scale_exp_rows(const float* S, float* E, int M, int L, size_t wide, float beta) {
    const int lv = isa_level();
    (lv == 4 ? scale_exp_rows_v4 : lv == 3 ? scale_exp_rows_v3 : scale_exp_rows_v1)(S, E, M, L, wide, beta);
}

template<int LV>
CLADON_PE_INLINE void add_w_log_impl(float* dst, const float* G, size_t total_padded, float w, float floor_v) {
    const F16 vw = F16{} + w, vfl = F16{} + floor_v;
    for (size_t idx = 0; idx < total_padded; idx += 16) {
        const F16 g = vload<F16>(G + idx);
        const I16 nan_m = (g != g);
        const F16 clamped = g > vfl ? g : vfl;
        const F16 arg = (F16)(((U16)nan_m & (U16)g) | (~(U16)nan_m & (U16)clamped));
        vstore(dst + idx, vload<F16>(dst + idx) + vw * log_of(arg));
    }
}
CLADON_PE_V4 void add_w_log_v4(float* d, const float* G, size_t n, float w, float fl) { add_w_log_impl<4>(d, G, n, w, fl); }
CLADON_PE_V3 void add_w_log_v3(float* d, const float* G, size_t n, float w, float fl) { add_w_log_impl<3>(d, G, n, w, fl); }
static void add_w_log_v1(float* d, const float* G, size_t n, float w, float fl) { add_w_log_impl<1>(d, G, n, w, fl); }
static inline void add_w_log(float* dst, const float* G, size_t total_padded, float w, float floor_v = 1e-12f) {
    const int lv = isa_level();
    (lv == 4 ? add_w_log_v4 : lv == 3 ? add_w_log_v3 : add_w_log_v1)(dst, G, total_padded, w, floor_v);
}

} // namespace pairs
} // namespace cladon

#if defined(__clang__)
#pragma clang diagnostic pop
#pragma STDC FP_CONTRACT DEFAULT
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#pragma GCC pop_options
#endif
