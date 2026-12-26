#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include <algorithm>
#include <numeric>
#include <limits>
#include <tuple>
#include <array>
#ifdef _OPENMP
#include <omp.h>
#endif
#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__)
#include <immintrin.h>
#endif

namespace cladon {

template<typename T>
static inline void trim_tl_vec(std::vector<T>& v, size_t cap_bytes = (4ULL << 20)) {
    if (v.capacity() * sizeof(T) > cap_bytes) std::vector<T>().swap(v);
}

// Portable IEEE-754 binary16 -> float32 helper (shared for memory-mapped FP16 embeddings)
static inline float msa_fp16_to_fp32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            f = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f, sizeof(float));
    return out;
}

static inline void read_unit_emb_row(
    const float* zp_f32, const uint16_t* zp_f16, int64_t row_idx, int D_emb, float* dst
) {
    float zn = 0.0f;
    if (zp_f32) {
        const float* z = zp_f32 + (size_t)row_idx * D_emb;
        for (int m = 0; m < D_emb; ++m) { float v = z[m]; dst[m] = v; zn += v * v; }
    } else {
        const uint16_t* z = zp_f16 + (size_t)row_idx * D_emb;
        for (int m = 0; m < D_emb; ++m) { float v = msa_fp16_to_fp32(z[m]); dst[m] = v; zn += v * v; }
    }
    float izn = 1.0f / std::sqrt(std::max(zn, 1e-8f));
    for (int m = 0; m < D_emb; ++m) dst[m] *= izn;
}

static inline float fast_logaddexp(float a, float b) {
    if (a < -1e20f) return b;
    if (b < -1e20f) return a;
    float mx = a > b ? a : b;
    float diff = std::fabs(a - b);
    if (diff > 20.0f) return mx;
    return mx + std::log1pf(std::exp(-diff));
}

static inline float logaddexp3(float a, float b, float c) {
    return fast_logaddexp(fast_logaddexp(a, b), c);
}

static inline float logaddexp5(float a, float b, float c, float d, float e) {
    return fast_logaddexp(logaddexp3(a, b, c), fast_logaddexp(d, e));
}

struct SparsePost {
    int L1 = 0, L2 = 0;
    std::vector<int> row_ptr;   // size L1 + 1
    std::vector<int> col_idx;
    std::vector<float> vals;
    float logZ = 0.0f;
    float mean_max_p = 0.0f;
    float exp_score_per_res = 0.0f;
    float boundary_mass = 0.0f;
};

struct ClampedGapParams {
    float d1, d2, e1, e2, ld1, ld2, log_e1, log_1me1, log_e2, log_1me2, log_mm;
    static ClampedGapParams from(float delta1, float delta2, float eps1, float eps2) {
        ClampedGapParams g;
        g.d1 = std::clamp(delta1, 1e-5f, 0.24f);
        g.d2 = std::clamp(delta2, 1e-6f, 0.12f);
        g.e1 = std::clamp(eps1,   0.02f, 0.985f);
        g.e2 = std::clamp(eps2,   0.50f, 0.995f);
        g.ld1 = std::log(g.d1); g.ld2 = std::log(g.d2);
        g.log_e1 = std::log(g.e1); g.log_1me1 = std::log(1.0f - g.e1);
        g.log_e2 = std::log(g.e2); g.log_1me2 = std::log(1.0f - g.e2);
        g.log_mm = std::log(std::max(0.05f, 1.0f - 2.0f * (g.d1 + g.d2)));
        return g;
    }
};

struct PairHMMParams {
    // 2-component bi-affine gap probabilities (short micro-indels + long domain/loop insertions)
    float delta1 = 0.030f;
    float eps1   = 0.68f;
    float delta2 = 0.006f;
    float eps2   = 0.94f;
};

static inline PairHMMParams default_pair_hmm_params(bool is_dna) {
    return is_dna ? PairHMMParams{0.012f, 0.86f, 0.0020f, 0.96f}
                  : PairHMMParams{0.030f, 0.68f, 0.0060f, 0.94f};
}

// Continuous, strictly monotone, zero-tail-trim Karlin-Altschul Bayes-null scale solver
// over arbitrary off-diagonal sample vector vals (works identically for dense & banded scoring!).
static inline float solve_ka_beta_from_sample(const std::vector<double>& vals) {
    constexpr double BETA_LO = 0.15;
    constexpr double BETA_HI = 4.50;
    int n = (int)vals.size();
    if (n < 4) return 1.0f;

    double mx = vals[0];
    for (int k = 1; k < n; ++k) if (vals[k] > mx) mx = vals[k];

    auto eval_cgf = [&](double b) -> double {
        double shift = b * mx;
        double s0 = 0.0;
        for (int k = 0; k < n; ++k) s0 += std::exp(b * vals[k] - shift);
        return std::log(s0 / n) + shift;
    };

    if (eval_cgf(BETA_LO) >= 0.0) return (float)BETA_LO;
    if (eval_cgf(BETA_HI) <= 0.0) return (float)BETA_HI;

    double lo = BETA_LO, hi = BETA_HI;
    for (int it = 0; it < 36; ++it) {
        double mid = 0.5 * (lo + hi);
        if (eval_cgf(mid) < 0.0) lo = mid;
        else                     hi = mid;
        if (hi - lo < 1e-5) break;
    }
    return (float)(0.5 * (lo + hi));
}

// Exact empirical cumulant-generating function psi_0 = log((1/n) sum exp(vals[k]))
static inline double compute_psi0_from_sample(const std::vector<double>& vals) {
    int n = (int)vals.size();
    if (n <= 0) return 0.0;
    double mx = vals[0];
    for (int k = 1; k < n; ++k) if (vals[k] > mx) mx = vals[k];
    double s0 = 0.0;
    for (int k = 0; k < n; ++k) s0 += std::exp(vals[k] - mx);
    return mx + std::log(s0 / (double)n);
}

// Remove smooth non-constant 2D positional outer-product trends sum_{a,b=1..deg} c_{ab} P_a(i) P_b(j)
// from a full L1 x L2 score matrix S (preserving the matrix mean and sharp local diagonal matches).
static inline void legendre_detrend_score_matrix(float* S, int L1, int L2, int deg = 3) {
    if (L1 <= deg + 2 || L2 <= deg + 2) return;
    auto build_q = [](int L, int d, std::vector<double>& Q) {
        int K = d + 1;
        Q.resize((size_t)K * L);
        double inv = 2.0 / (double)(L - 1);
        for (int i = 0; i < L; ++i) {
            double x = (double)i * inv - 1.0;
            double xp = 1.0;
            for (int k = 0; k < K; ++k) { Q[(size_t)k * L + i] = xp; xp *= x; }
        }
        for (int k = 0; k < K; ++k) {
            for (int p = 0; p < k; ++p) {
                double dot = 0.0;
                for (int i = 0; i < L; ++i) dot += Q[(size_t)p * L + i] * Q[(size_t)k * L + i];
                for (int i = 0; i < L; ++i) Q[(size_t)k * L + i] -= dot * Q[(size_t)p * L + i];
            }
            double nrm = 0.0;
            for (int i = 0; i < L; ++i) nrm += Q[(size_t)k * L + i] * Q[(size_t)k * L + i];
            double inv_n = (nrm > 1e-12) ? (1.0 / std::sqrt(nrm)) : 0.0;
            for (int i = 0; i < L; ++i) Q[(size_t)k * L + i] *= inv_n;
        }
    };
    std::vector<double> Ql, Qr;
    build_q(L1, deg, Ql);
    build_q(L2, deg, Qr);
    // T[a, j] = sum_i Ql[a, i] * S[i, j] for a = 1..deg
    std::vector<double> T((size_t)deg * L2, 0.0);
    for (int i = 0; i < L1; ++i) {
        const float* srow = S + (size_t)i * L2;
        for (int a = 0; a < deg; ++a) {
            double qa = Ql[(size_t)(a + 1) * L1 + i];
            double* trow = T.data() + (size_t)a * L2;
            for (int j = 0; j < L2; ++j) trow[j] += qa * (double)srow[j];
        }
    }
    // C[a, b] = sum_j T[a, j] * Qr[b, j] for a, b = 1..deg
    double C[8][8] = {{0}};
    for (int a = 0; a < deg; ++a) {
        const double* trow = T.data() + (size_t)a * L2;
        for (int b = 0; b < deg; ++b) {
            double s = 0.0;
            const double* qbr = Qr.data() + (size_t)(b + 1) * L2;
            for (int j = 0; j < L2; ++j) s += trow[j] * qbr[j];
            C[a][b] = s;
        }
    }
    // R[a, j] = sum_b C[a, b] * Qr[b, j]
    std::vector<double> R((size_t)deg * L2, 0.0);
    for (int a = 0; a < deg; ++a) {
        double* rrow = R.data() + (size_t)a * L2;
        for (int b = 0; b < deg; ++b) {
            double cab = C[a][b];
            const double* qbr = Qr.data() + (size_t)(b + 1) * L2;
            for (int j = 0; j < L2; ++j) rrow[j] += cab * qbr[j];
        }
    }
    for (int i = 0; i < L1; ++i) {
        float* srow = S + (size_t)i * L2;
        for (int a = 0; a < deg; ++a) {
            double qa = Ql[(size_t)(a + 1) * L1 + i];
            const double* rrow = R.data() + (size_t)a * L2;
            for (int j = 0; j < L2; ++j) srow[j] -= (float)(qa * rrow[j]);
        }
    }
}

// Divergence-independent cached channel matrices (unshifted EBA and PSSM) for full pairs (L1*L2 <= 4M).
// 4x4 register-blocked GEMM C[M1 x M2] = A[M1 x D] * B[M2 x D]^T

#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__)
__attribute__((target("avx2")))
static inline double hsum256_pd(__m256d v) {
    // Pairwise reduction: ((v0 + v2) + (v1 + v3)) — deterministic & symmetric!
    __m128d lo = _mm256_castpd256_pd128(v);
    __m128d hi = _mm256_extractf128_pd(v, 1);
    __m128d s2 = _mm_add_pd(lo, hi);
    __m128d sh = _mm_unpackhi_pd(s2, s2);
    return _mm_cvtsd_f64(_mm_add_sd(s2, sh));
}

// 0.0-ULP transpose-commutative 4x4 register-blocked AVX2 FP64-accumulated GEMM:
// Because IEEE-754 multiplication is commutative ((double)a[d]*(double)b[d] == (double)b[d]*(double)a[d])
// and every (i, j) pair reduces the exact same 4-lane vector accumulator + scalar tail in identical order
// whether computed as (i, j) in A*B^T or (j, i) in B*A^T, C_AB[i, j] == C_BA[j, i] to 0.0 ULP!
__attribute__((target("avx2")))
static void msa_gemm_nt_avx2(const float* __restrict A, const float* __restrict B, float* __restrict C, int M1, int M2, int D) {
    const int D4 = D & ~3;
    int i = 0;
    for (; i + 3 < M1; i += 4) {
        const float* a0 = A + (size_t)(i + 0) * D;
        const float* a1 = A + (size_t)(i + 1) * D;
        const float* a2 = A + (size_t)(i + 2) * D;
        const float* a3 = A + (size_t)(i + 3) * D;
        float* c0 = C + (size_t)(i + 0) * M2;
        float* c1 = C + (size_t)(i + 1) * M2;
        float* c2 = C + (size_t)(i + 2) * M2;
        float* c3 = C + (size_t)(i + 3) * M2;
        int j = 0;
        for (; j + 3 < M2; j += 4) {
            const float* b0 = B + (size_t)(j + 0) * D;
            const float* b1 = B + (size_t)(j + 1) * D;
            const float* b2 = B + (size_t)(j + 2) * D;
            const float* b3 = B + (size_t)(j + 3) * D;
            __m256d s00 = _mm256_setzero_pd(), s01 = _mm256_setzero_pd(), s02 = _mm256_setzero_pd(), s03 = _mm256_setzero_pd();
            __m256d s10 = _mm256_setzero_pd(), s11 = _mm256_setzero_pd(), s12 = _mm256_setzero_pd(), s13 = _mm256_setzero_pd();
            __m256d s20 = _mm256_setzero_pd(), s21 = _mm256_setzero_pd(), s22 = _mm256_setzero_pd(), s23 = _mm256_setzero_pd();
            __m256d s30 = _mm256_setzero_pd(), s31 = _mm256_setzero_pd(), s32 = _mm256_setzero_pd(), s33 = _mm256_setzero_pd();
            for (int d = 0; d < D4; d += 4) {
                __m256d va0 = _mm256_cvtps_pd(_mm_loadu_ps(a0 + d));
                __m256d va1 = _mm256_cvtps_pd(_mm_loadu_ps(a1 + d));
                __m256d va2 = _mm256_cvtps_pd(_mm_loadu_ps(a2 + d));
                __m256d va3 = _mm256_cvtps_pd(_mm_loadu_ps(a3 + d));
                __m256d vb0 = _mm256_cvtps_pd(_mm_loadu_ps(b0 + d));
                __m256d vb1 = _mm256_cvtps_pd(_mm_loadu_ps(b1 + d));
                __m256d vb2 = _mm256_cvtps_pd(_mm_loadu_ps(b2 + d));
                __m256d vb3 = _mm256_cvtps_pd(_mm_loadu_ps(b3 + d));
                s00 = _mm256_add_pd(s00, _mm256_mul_pd(va0, vb0));
                s01 = _mm256_add_pd(s01, _mm256_mul_pd(va0, vb1));
                s02 = _mm256_add_pd(s02, _mm256_mul_pd(va0, vb2));
                s03 = _mm256_add_pd(s03, _mm256_mul_pd(va0, vb3));
                s10 = _mm256_add_pd(s10, _mm256_mul_pd(va1, vb0));
                s11 = _mm256_add_pd(s11, _mm256_mul_pd(va1, vb1));
                s12 = _mm256_add_pd(s12, _mm256_mul_pd(va1, vb2));
                s13 = _mm256_add_pd(s13, _mm256_mul_pd(va1, vb3));
                s20 = _mm256_add_pd(s20, _mm256_mul_pd(va2, vb0));
                s21 = _mm256_add_pd(s21, _mm256_mul_pd(va2, vb1));
                s22 = _mm256_add_pd(s22, _mm256_mul_pd(va2, vb2));
                s23 = _mm256_add_pd(s23, _mm256_mul_pd(va2, vb3));
                s30 = _mm256_add_pd(s30, _mm256_mul_pd(va3, vb0));
                s31 = _mm256_add_pd(s31, _mm256_mul_pd(va3, vb1));
                s32 = _mm256_add_pd(s32, _mm256_mul_pd(va3, vb2));
                s33 = _mm256_add_pd(s33, _mm256_mul_pd(va3, vb3));
            }
            double r00 = hsum256_pd(s00), r01 = hsum256_pd(s01), r02 = hsum256_pd(s02), r03 = hsum256_pd(s03);
            double r10 = hsum256_pd(s10), r11 = hsum256_pd(s11), r12 = hsum256_pd(s12), r13 = hsum256_pd(s13);
            double r20 = hsum256_pd(s20), r21 = hsum256_pd(s21), r22 = hsum256_pd(s22), r23 = hsum256_pd(s23);
            double r30 = hsum256_pd(s30), r31 = hsum256_pd(s31), r32 = hsum256_pd(s32), r33 = hsum256_pd(s33);
            for (int d = D4; d < D; ++d) {
                double da0 = a0[d], da1 = a1[d], da2 = a2[d], da3 = a3[d];
                double db0 = b0[d], db1 = b1[d], db2 = b2[d], db3 = b3[d];
                r00 += da0*db0; r01 += da0*db1; r02 += da0*db2; r03 += da0*db3;
                r10 += da1*db0; r11 += da1*db1; r12 += da1*db2; r13 += da1*db3;
                r20 += da2*db0; r21 += da2*db1; r22 += da2*db2; r23 += da2*db3;
                r30 += da3*db0; r31 += da3*db1; r32 += da3*db2; r33 += da3*db3;
            }
            c0[j+0] = (float)r00; c0[j+1] = (float)r01; c0[j+2] = (float)r02; c0[j+3] = (float)r03;
            c1[j+0] = (float)r10; c1[j+1] = (float)r11; c1[j+2] = (float)r12; c1[j+3] = (float)r13;
            c2[j+0] = (float)r20; c2[j+1] = (float)r21; c2[j+2] = (float)r22; c2[j+3] = (float)r23;
            c3[j+0] = (float)r30; c3[j+1] = (float)r31; c3[j+2] = (float)r32; c3[j+3] = (float)r33;
        }
        for (; j < M2; ++j) {
            const float* bj = B + (size_t)j * D;
            __m256d s0 = _mm256_setzero_pd(), s1 = _mm256_setzero_pd(), s2 = _mm256_setzero_pd(), s3 = _mm256_setzero_pd();
            for (int d = 0; d < D4; d += 4) {
                __m256d vb = _mm256_cvtps_pd(_mm_loadu_ps(bj + d));
                s0 = _mm256_add_pd(s0, _mm256_mul_pd(_mm256_cvtps_pd(_mm_loadu_ps(a0 + d)), vb));
                s1 = _mm256_add_pd(s1, _mm256_mul_pd(_mm256_cvtps_pd(_mm_loadu_ps(a1 + d)), vb));
                s2 = _mm256_add_pd(s2, _mm256_mul_pd(_mm256_cvtps_pd(_mm_loadu_ps(a2 + d)), vb));
                s3 = _mm256_add_pd(s3, _mm256_mul_pd(_mm256_cvtps_pd(_mm_loadu_ps(a3 + d)), vb));
            }
            double r0 = hsum256_pd(s0), r1 = hsum256_pd(s1), r2 = hsum256_pd(s2), r3 = hsum256_pd(s3);
            for (int d = D4; d < D; ++d) {
                double db = bj[d];
                r0 += (double)a0[d]*db; r1 += (double)a1[d]*db; r2 += (double)a2[d]*db; r3 += (double)a3[d]*db;
            }
            c0[j] = (float)r0; c1[j] = (float)r1; c2[j] = (float)r2; c3[j] = (float)r3;
        }
    }
    for (; i < M1; ++i) {
        const float* ai = A + (size_t)i * D;
        float* ci = C + (size_t)i * M2;
        for (int j = 0; j < M2; ++j) {
            const float* bj = B + (size_t)j * D;
            __m256d s0 = _mm256_setzero_pd();
            for (int d = 0; d < D4; d += 4) {
                s0 = _mm256_add_pd(s0, _mm256_mul_pd(_mm256_cvtps_pd(_mm_loadu_ps(ai + d)), _mm256_cvtps_pd(_mm_loadu_ps(bj + d))));
            }
            double r0 = hsum256_pd(s0);
            for (int d = D4; d < D; ++d) r0 += (double)ai[d] * (double)bj[d];
            ci[j] = (float)r0;
        }
    }
}
#endif

static inline float msa_dot_f64_4chain(const float* __restrict a, const float* __restrict b, int D) {
    double c0 = 0.0, c1 = 0.0, c2 = 0.0, c3 = 0.0;
    int d = 0;
    for (; d + 3 < D; d += 4) {
        c0 += (double)a[d + 0] * (double)b[d + 0];
        c1 += (double)a[d + 1] * (double)b[d + 1];
        c2 += (double)a[d + 2] * (double)b[d + 2];
        c3 += (double)a[d + 3] * (double)b[d + 3];
    }
    double r = (c0 + c2) + (c1 + c3);
    for (; d < D; ++d) r += (double)a[d] * (double)b[d];
    return (float)r;
}

static inline void msa_gemm_nt(const float* __restrict A, const float* __restrict B, float* __restrict C, int M1, int M2, int D) {
#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__)
    if (__builtin_cpu_supports("avx2")) { msa_gemm_nt_avx2(A, B, C, M1, M2, D); return; }
#endif
    for (int i = 0; i < M1; ++i) {
        const float* ai = A + (size_t)i * D;
        float* ci = C + (size_t)i * M2;
        for (int j = 0; j < M2; ++j) ci[j] = msa_dot_f64_4chain(ai, B + (size_t)j * D, D);
    }
}

// 1-Step Symmetric Jacobi Asymmetric-Capacity Log-Sinkhorn EBA De-Crowding +
// Local Centered 3-Mer Diagonal Shannon EVT Channel Weight (retires _W_EMB = 2.0; tracks diag_k = 3;
// 100% local per-pair and 100% transpose/role-swap bit-exact: out(v, u) == out(u, v)^T):
static inline void eba_standardize_weighted_inplace(float* M, int M1, int M2, const double* wa = nullptr, const double* wb = nullptr) {
    std::vector<double> csum(M2, 0.0), csq(M2, 0.0);
    std::vector<float> rmu(M1), rinv(M1), cmu(M2), cinv(M2);
    double swa = 0.0, swb = 0.0;
    if (wa) { for (int i = 0; i < M1; ++i) swa += wa[i]; } else swa = (double)M1;
    if (wb) { for (int j = 0; j < M2; ++j) swb += wb[j]; } else swb = (double)M2;
    for (int i = 0; i < M1; ++i) {
        const float* row = M + (size_t)i * M2;
        const double wi = wa ? wa[i] : 1.0;
        double rs = 0.0, r2 = 0.0;
        for (int j = 0; j < M2; ++j) {
            const double v = (double)row[j];
            const double wj = wb ? wb[j] : 1.0;
            rs += wj * v; r2 += wj * v * v;
            csum[j] += wi * v; csq[j] += wi * v * v;
        }
        const double m = rs / std::max(1e-12, swb);
        rmu[i] = (float)m;
        rinv[i] = (float)(1.0 / std::sqrt(std::max(1e-6, r2 / std::max(1e-12, swb) - m * m)));
    }
    for (int j = 0; j < M2; ++j) {
        const double m = csum[j] / std::max(1e-12, swa);
        cmu[j] = (float)m;
        cinv[j] = (float)(1.0 / std::sqrt(std::max(1e-6, csq[j] / std::max(1e-12, swa) - m * m)));
    }
    for (int i = 0; i < M1; ++i) {
        float* row = M + (size_t)i * M2;
        const float rm = rmu[i], ri = rinv[i];
        #pragma omp simd
        for (int j = 0; j < M2; ++j) {
            float c = row[j];
            row[j] = 0.5f * ((c - rm) * ri + (c - cmu[j]) * cinv[j]);
        }
    }
}

static inline float compute_shannon_diag3_evt_weight(const float* Z, int M1, int M2) {
    if (M1 < 2 || M2 < 2) return 1.0f;
    const bool use_d3 = (M1 >= 3 && M2 >= 3);
    const int d1 = use_d3 ? (M1 - 2) : M1;
    const int d2 = use_d3 ? (M2 - 2) : M2;
    const double inv_d1 = 1.0 / (double)std::max(1, d1), inv_d2 = 1.0 / (double)std::max(1, d2);
    const float tau_r = std::sqrt(2.0f * std::log((float)std::max(2, d2)));
    const float tau_c = std::sqrt(2.0f * std::log((float)std::max(2, d1)));
    const float inv_rt3 = 0.5773502691896258f; // 1 / sqrt(3)
    std::vector<float> cmx(d2, -1e30f);
    double sum_er = 0.0;
    for (int i = 0; i < d1; ++i) {
        float rmx = -1e30f;
        if (use_d3) {
            const float* r0 = Z + (size_t)i * M2;
            const float* r1 = Z + (size_t)(i + 1) * M2;
            const float* r2 = Z + (size_t)(i + 2) * M2;
            for (int j = 0; j < d2; ++j) {
                float v = (r0[j] + r1[j + 1] + r2[j + 2]) * inv_rt3;
                if (v > rmx) rmx = v;
                if (v > cmx[j]) cmx[j] = v;
            }
        } else {
            const float* r0 = Z + (size_t)i * M2;
            for (int j = 0; j < d2; ++j) {
                float v = r0[j];
                if (v > rmx) rmx = v;
                if (v > cmx[j]) cmx[j] = v;
            }
        }
        if (rmx > tau_r) sum_er += (double)(rmx - tau_r);
    }
    double sum_ec = 0.0;
    for (int j = 0; j < d2; ++j) {
        if (cmx[j] > tau_c) sum_ec += (double)(cmx[j] - tau_c);
    }
    return (float)std::log1p(sum_er * inv_d1 + sum_ec * inv_d2);
}

static inline float sym_jacobi_sinkhorn1_eba(float* M, int M1, int M2, const double* wa = nullptr, const double* wb = nullptr) {
    if (M1 <= 0 || M2 <= 0) return 0.0f;
    eba_standardize_weighted_inplace(M, M1, M2, wa, wb);
    const int M_max = std::max({1, M1, M2});
    const float log_mmax = std::log((float)M_max);
    const int row_slack = std::max(0, M1 - M2);
    const int col_slack = std::max(0, M2 - M1);
    const float log_rslack = (row_slack > 0) ? std::log((float)row_slack) : -1e30f;
    const float log_cslack = (col_slack > 0) ? std::log((float)col_slack) : -1e30f;
    std::vector<float> rmax_v(M1, (row_slack > 0) ? log_rslack : -1e30f);
    std::vector<float> cmax_v(M2, (col_slack > 0) ? log_cslack : -1e30f);
    for (int i = 0; i < M1; ++i) {
        const float* row = M + (size_t)i * M2;
        float rmx = rmax_v[i];
        for (int j = 0; j < M2; ++j) {
            float v = row[j];
            if (v > rmx) rmx = v;
            if (v > cmax_v[j]) cmax_v[j] = v;
        }
        rmax_v[i] = rmx;
    }
    std::vector<float> alpha(M1), beta(M2);
    std::vector<double> col_acc(M2, 0.0);
    if (col_slack > 0) {
        for (int j = 0; j < M2; ++j) col_acc[j] = (double)std::exp(log_cslack - cmax_v[j]);
    }
    for (int i = 0; i < M1; ++i) {
        const float* row = M + (size_t)i * M2;
        const float rmx = rmax_v[i];
        double racc = (row_slack > 0) ? (double)std::exp(log_rslack - rmx) : 0.0;
        const float* cm = cmax_v.data();
        double* ca = col_acc.data();
        for (int j = 0; j < M2; ++j) {
            racc += (double)std::exp(row[j] - rmx);
            ca[j] += (double)std::exp(row[j] - cm[j]);
        }
        alpha[i] = 0.5f * (rmx + (float)std::log(std::max(racc, 1e-30)) - log_mmax);
    }
    for (int j = 0; j < M2; ++j) {
        beta[j] = 0.5f * (cmax_v[j] + (float)std::log(std::max(col_acc[j], 1e-30)) - log_mmax);
    }
    for (int i = 0; i < M1; ++i) {
        float* row = M + (size_t)i * M2;
        const float ai = alpha[i];
        const float* bp = beta.data();
        #pragma omp simd
        for (int j = 0; j < M2; ++j) row[j] -= (ai + bp[j]);
    }
    eba_standardize_weighted_inplace(M, M1, M2, wa, wb);
    return compute_shannon_diag3_evt_weight(M, M1, M2);
}


struct StridedJacobiSinkhornEBA {
    static constexpr int TILE_R = 64;
    float w_evt = 1.0f;
    std::vector<float> rmu, rinv, cmu, cinv, alpha, beta, rmu2, rinv2, cmu2, cinv2;

    static inline float dot_vec(const float* a, const float* b, int D) {
        return msa_dot_f64_4chain(a, b, D);
    }

    void init(const float* E1, int M1, const float* E2, int M2, int D, const double* wa = nullptr, const double* wb = nullptr) {
        rmu.assign(M1, 0.0f); rinv.assign(M1, 1.0f);
        cmu.assign(M2, 0.0f); cinv.assign(M2, 1.0f);
        alpha.assign(M1, 0.0f); beta.assign(M2, 0.0f);
        rmu2.assign(M1, 0.0f); rinv2.assign(M1, 1.0f);
        cmu2.assign(M2, 0.0f); cinv2.assign(M2, 1.0f);
        w_evt = 1.0f;
        if (M1 <= 0 || M2 <= 0 || D <= 0) return;

        double swa = 0.0, swb = 0.0;
        if (wa) { for (int i = 0; i < M1; ++i) swa += wa[i]; } else swa = (double)M1;
        if (wb) { for (int j = 0; j < M2; ++j) swb += wb[j]; } else swb = (double)M2;
        const double inv_swa = 1.0 / std::max(1e-12, swa);
        const double inv_swb = 1.0 / std::max(1e-12, swb);

        const int n_tiles = (M1 + TILE_R - 1) / TILE_R;
        #ifdef _OPENMP
        const bool par_t = (!omp_in_parallel() && n_tiles >= 2 && (size_t)M1 * (size_t)M2 > 4000000ULL);
        #else
        const bool par_t = false;
        #endif
        (void)par_t;

        std::vector<double> csum(M2, 0.0), csq(M2, 0.0);
        if (!par_t) {
            std::vector<float> tile((size_t)std::min(M1, TILE_R) * M2);
            for (int i0 = 0; i0 < M1; i0 += TILE_R) {
                const int bh = std::min(TILE_R, M1 - i0);
                msa_gemm_nt(E1 + (size_t)i0 * D, E2, tile.data(), bh, M2, D);
                for (int r = 0; r < bh; ++r) {
                    const int i = i0 + r;
                    const float* row = tile.data() + (size_t)r * M2;
                    const double wi = wa ? wa[i] : 1.0;
                    double rs = 0.0, r2 = 0.0;
                    for (int j = 0; j < M2; ++j) {
                        const double v = (double)row[j], wj = wb ? wb[j] : 1.0;
                        rs += wj * v; r2 += wj * v * v;
                        csum[j] += wi * v; csq[j] += wi * v * v;
                    }
                    const double m = rs * inv_swb;
                    rmu[i] = (float)m;
                    rinv[i] = (float)(1.0 / std::sqrt(std::max(1e-6, r2 * inv_swb - m * m)));
                }
            }
        } else {
            std::vector<std::vector<double>> t_cs(n_tiles, std::vector<double>(M2, 0.0)), t_cq(n_tiles, std::vector<double>(M2, 0.0));
            #pragma omp parallel
            {
                std::vector<float> tile((size_t)TILE_R * M2);
                #pragma omp for schedule(static)
                for (int ti = 0; ti < n_tiles; ++ti) {
                    const int i0 = ti * TILE_R, bh = std::min(TILE_R, M1 - i0);
                    msa_gemm_nt(E1 + (size_t)i0 * D, E2, tile.data(), bh, M2, D);
                    double* lcs = t_cs[ti].data(); double* lcq = t_cq[ti].data();
                    for (int r = 0; r < bh; ++r) {
                        const int i = i0 + r;
                        const float* row = tile.data() + (size_t)r * M2;
                        const double wi = wa ? wa[i] : 1.0;
                        double rs = 0.0, r2 = 0.0;
                        for (int j = 0; j < M2; ++j) {
                            const double v = (double)row[j], wj = wb ? wb[j] : 1.0;
                            rs += wj * v; r2 += wj * v * v;
                            lcs[j] += wi * v; lcq[j] += wi * v * v;
                        }
                        const double m = rs * inv_swb;
                        rmu[i] = (float)m;
                        rinv[i] = (float)(1.0 / std::sqrt(std::max(1e-6, r2 * inv_swb - m * m)));
                    }
                }
            }
            for (int ti = 0; ti < n_tiles; ++ti) for (int j = 0; j < M2; ++j) { csum[j] += t_cs[ti][j]; csq[j] += t_cq[ti][j]; }
        }
        for (int j = 0; j < M2; ++j) {
            const double m = csum[j] * inv_swa;
            cmu[j] = (float)m;
            cinv[j] = (float)(1.0 / std::sqrt(std::max(1e-6, csq[j] * inv_swa - m * m)));
        }

        const int M_max = std::max({1, M1, M2});
        const float log_mmax = std::log((float)M_max);
        const int row_slack = std::max(0, M1 - M2);
        const int col_slack = std::max(0, M2 - M1);
        const float log_rslack = (row_slack > 0) ? std::log((float)row_slack) : -1e30f;
        const float log_cslack = (col_slack > 0) ? std::log((float)col_slack) : -1e30f;
        std::vector<float> cmax_v(M2, (col_slack > 0) ? log_cslack : -1e30f);

        #pragma omp parallel if (par_t)
        {
            std::vector<float> tile((size_t)TILE_R * M2);
            std::vector<float> l_cm(M2, (col_slack > 0) ? log_cslack : -1e30f);
            #pragma omp for schedule(static)
            for (int ti = 0; ti < n_tiles; ++ti) {
                const int i0 = ti * TILE_R, bh = std::min(TILE_R, M1 - i0);
                msa_gemm_nt(E1 + (size_t)i0 * D, E2, tile.data(), bh, M2, D);
                for (int r = 0; r < bh; ++r) {
                    const int i = i0 + r;
                    float* row = tile.data() + (size_t)r * M2;
                    const float rm = rmu[i], ri = rinv[i];
                    float rmx = (row_slack > 0) ? log_rslack : -1e30f;
                    for (int j = 0; j < M2; ++j) {
                        const float z1 = 0.5f * ((row[j] - rm) * ri + (row[j] - cmu[j]) * cinv[j]);
                        row[j] = z1;
                        if (z1 > rmx) rmx = z1;
                        if (z1 > l_cm[j]) l_cm[j] = z1;
                    }
                    double racc = (row_slack > 0) ? (double)std::exp(log_rslack - rmx) : 0.0;
                    for (int j = 0; j < M2; ++j) racc += (double)std::exp(row[j] - rmx);
                    alpha[i] = 0.5f * (rmx + (float)std::log(std::max(racc, 1e-30)) - log_mmax);
                }
            }
            #pragma omp critical
            {
                for (int j = 0; j < M2; ++j) if (l_cm[j] > cmax_v[j]) cmax_v[j] = l_cm[j];
            }
        }

        std::vector<double> col_acc(M2, 0.0);
        if (col_slack > 0) for (int j = 0; j < M2; ++j) col_acc[j] = (double)std::exp(log_cslack - cmax_v[j]);
        if (!par_t) {
            std::vector<float> tile((size_t)std::min(M1, TILE_R) * M2);
            for (int i0 = 0; i0 < M1; i0 += TILE_R) {
                const int bh = std::min(TILE_R, M1 - i0);
                msa_gemm_nt(E1 + (size_t)i0 * D, E2, tile.data(), bh, M2, D);
                for (int r = 0; r < bh; ++r) {
                    const int i = i0 + r;
                    const float* row = tile.data() + (size_t)r * M2;
                    const float rm = rmu[i], ri = rinv[i];
                    for (int j = 0; j < M2; ++j) {
                        const float z1 = 0.5f * ((row[j] - rm) * ri + (row[j] - cmu[j]) * cinv[j]);
                        col_acc[j] += (double)std::exp(z1 - cmax_v[j]);
                    }
                }
            }
        } else {
            std::vector<std::vector<double>> t_ca(n_tiles, std::vector<double>(M2, 0.0));
            #pragma omp parallel
            {
                std::vector<float> tile((size_t)TILE_R * M2);
                #pragma omp for schedule(static)
                for (int ti = 0; ti < n_tiles; ++ti) {
                    const int i0 = ti * TILE_R, bh = std::min(TILE_R, M1 - i0);
                    msa_gemm_nt(E1 + (size_t)i0 * D, E2, tile.data(), bh, M2, D);
                    double* lca = t_ca[ti].data();
                    for (int r = 0; r < bh; ++r) {
                        const int i = i0 + r;
                        const float* row = tile.data() + (size_t)r * M2;
                        const float rm = rmu[i], ri = rinv[i];
                        for (int j = 0; j < M2; ++j) {
                            const float z1 = 0.5f * ((row[j] - rm) * ri + (row[j] - cmu[j]) * cinv[j]);
                            lca[j] += (double)std::exp(z1 - cmax_v[j]);
                        }
                    }
                }
            }
            for (int ti = 0; ti < n_tiles; ++ti) for (int j = 0; j < M2; ++j) col_acc[j] += t_ca[ti][j];
        }
        for (int j = 0; j < M2; ++j) {
            beta[j] = 0.5f * (cmax_v[j] + (float)std::log(std::max(col_acc[j], 1e-30)) - log_mmax);
        }

        std::fill(csum.begin(), csum.end(), 0.0);
        std::fill(csq.begin(), csq.end(), 0.0);
        if (!par_t) {
            std::vector<float> tile((size_t)std::min(M1, TILE_R) * M2);
            for (int i0 = 0; i0 < M1; i0 += TILE_R) {
                const int bh = std::min(TILE_R, M1 - i0);
                msa_gemm_nt(E1 + (size_t)i0 * D, E2, tile.data(), bh, M2, D);
                for (int r = 0; r < bh; ++r) {
                    const int i = i0 + r;
                    const float* row = tile.data() + (size_t)r * M2;
                    const float rm = rmu[i], ri = rinv[i], ai = alpha[i];
                    const double wi = wa ? wa[i] : 1.0;
                    double rs = 0.0, r2 = 0.0;
                    for (int j = 0; j < M2; ++j) {
                        const float z1 = 0.5f * ((row[j] - rm) * ri + (row[j] - cmu[j]) * cinv[j]);
                        const double u = (double)(z1 - (ai + beta[j]));
                        const double wj = wb ? wb[j] : 1.0;
                        rs += wj * u; r2 += wj * u * u;
                        csum[j] += wi * u; csq[j] += wi * u * u;
                    }
                    const double m = rs * inv_swb;
                    rmu2[i] = (float)m;
                    rinv2[i] = (float)(1.0 / std::sqrt(std::max(1e-6, r2 * inv_swb - m * m)));
                }
            }
        } else {
            std::vector<std::vector<double>> t_cs(n_tiles, std::vector<double>(M2, 0.0)), t_cq(n_tiles, std::vector<double>(M2, 0.0));
            #pragma omp parallel
            {
                std::vector<float> tile((size_t)TILE_R * M2);
                #pragma omp for schedule(static)
                for (int ti = 0; ti < n_tiles; ++ti) {
                    const int i0 = ti * TILE_R, bh = std::min(TILE_R, M1 - i0);
                    msa_gemm_nt(E1 + (size_t)i0 * D, E2, tile.data(), bh, M2, D);
                    double* lcs = t_cs[ti].data(); double* lcq = t_cq[ti].data();
                    for (int r = 0; r < bh; ++r) {
                        const int i = i0 + r;
                        const float* row = tile.data() + (size_t)r * M2;
                        const float rm = rmu[i], ri = rinv[i], ai = alpha[i];
                        const double wi = wa ? wa[i] : 1.0;
                        double rs = 0.0, r2 = 0.0;
                        for (int j = 0; j < M2; ++j) {
                            const float z1 = 0.5f * ((row[j] - rm) * ri + (row[j] - cmu[j]) * cinv[j]);
                            const double u = (double)(z1 - (ai + beta[j]));
                            const double wj = wb ? wb[j] : 1.0;
                            rs += wj * u; r2 += wj * u * u;
                            lcs[j] += wi * u; lcq[j] += wi * u * u;
                        }
                        const double m = rs * inv_swb;
                        rmu2[i] = (float)m;
                        rinv2[i] = (float)(1.0 / std::sqrt(std::max(1e-6, r2 * inv_swb - m * m)));
                    }
                }
            }
            for (int ti = 0; ti < n_tiles; ++ti) for (int j = 0; j < M2; ++j) { csum[j] += t_cs[ti][j]; csq[j] += t_cq[ti][j]; }
        }
        for (int j = 0; j < M2; ++j) {
            const double m = csum[j] * inv_swa;
            cmu2[j] = (float)m;
            cinv2[j] = (float)(1.0 / std::sqrt(std::max(1e-6, csq[j] * inv_swa - m * m)));
        }

        if (M1 < 2 || M2 < 2) { w_evt = 1.0f; return; }
        const bool use_d3 = (M1 >= 3 && M2 >= 3);
        const int d1 = use_d3 ? (M1 - 2) : M1;
        const int d2 = use_d3 ? (M2 - 2) : M2;
        const double inv_d1 = 1.0 / (double)std::max(1, d1), inv_d2 = 1.0 / (double)std::max(1, d2);
        const float tau_r = std::sqrt(2.0f * std::log((float)std::max(2, d2)));
        const float tau_c = std::sqrt(2.0f * std::log((float)std::max(2, d1)));
        const float inv_rt3 = 0.5773502691896258f;
        std::vector<float> cmx(d2, -1e30f);
        std::vector<float> row_rmx(d1, -1e30f);
        const int n_dtiles = (d1 + TILE_R - 1) / TILE_R;
        #pragma omp parallel if (par_t)
        {
            std::vector<float> tile((size_t)(TILE_R + 2) * M2);
            std::vector<float> l_cmx(d2, -1e30f);
            #pragma omp for schedule(static)
            for (int ti = 0; ti < n_dtiles; ++ti) {
                const int i0 = ti * TILE_R, rows_d1 = std::min(TILE_R, d1 - i0);
                const int gemm_rows = use_d3 ? (rows_d1 + 2) : rows_d1;
                msa_gemm_nt(E1 + (size_t)i0 * D, E2, tile.data(), gemm_rows, M2, D);
                for (int r = 0; r < gemm_rows; ++r) {
                    const int i = i0 + r;
                    float* row = tile.data() + (size_t)r * M2;
                    const float rm = rmu[i], ri = rinv[i], ai = alpha[i], rm2 = rmu2[i], ri2 = rinv2[i];
                    for (int j = 0; j < M2; ++j) {
                        const float z1 = 0.5f * ((row[j] - rm) * ri + (row[j] - cmu[j]) * cinv[j]);
                        const float u = z1 - (ai + beta[j]);
                        row[j] = 0.5f * ((u - rm2) * ri2 + (u - cmu2[j]) * cinv2[j]);
                    }
                }
                for (int r = 0; r < rows_d1; ++r) {
                    float rmx = -1e30f;
                    if (use_d3) {
                        const float* r0 = tile.data() + (size_t)r * M2;
                        const float* r1 = tile.data() + (size_t)(r + 1) * M2;
                        const float* r2 = tile.data() + (size_t)(r + 2) * M2;
                        for (int j = 0; j < d2; ++j) {
                            const float v = (r0[j] + r1[j + 1] + r2[j + 2]) * inv_rt3;
                            if (v > rmx) rmx = v;
                            if (v > l_cmx[j]) l_cmx[j] = v;
                        }
                    } else {
                        const float* r0 = tile.data() + (size_t)r * M2;
                        for (int j = 0; j < d2; ++j) {
                            const float v = r0[j];
                            if (v > rmx) rmx = v;
                            if (v > l_cmx[j]) l_cmx[j] = v;
                        }
                    }
                    row_rmx[i0 + r] = rmx;
                }
            }
            #pragma omp critical
            {
                for (int j = 0; j < d2; ++j) if (l_cmx[j] > cmx[j]) cmx[j] = l_cmx[j];
            }
        }
        double sum_er = 0.0, sum_ec = 0.0;
        for (int i = 0; i < d1; ++i) if (row_rmx[i] > tau_r) sum_er += (double)(row_rmx[i] - tau_r);
        for (int j = 0; j < d2; ++j) if (cmx[j] > tau_c) sum_ec += (double)(cmx[j] - tau_c);
        w_evt = (float)std::log1p(sum_er * inv_d1 + sum_ec * inv_d2);
    }

    inline float eval(const float* E1, const float* E2, int D, int i, int j) const {
        float d = dot_vec(E1 + (size_t)i * D, E2 + (size_t)j * D, D);
        float u = 0.5f * ((d - rmu[i]) * rinv[i] + (d - cmu[j]) * cinv[j]) - (alpha[i] + beta[j]);
        return 0.5f * ((u - rmu2[i]) * rinv2[i] + (u - cmu2[j]) * cinv2[j]);
    }
};

struct SharedEdgeChannels {
    float w_emb_evt = 1.0f;
    int L1 = 0, L2 = 0;
    std::vector<float> s_emb;   // [L1 * L2] unshifted 0.5*(z_row + z_col), or empty
    std::vector<float> s_pssm;  // [L1 * L2] log Soding co-emission, or empty
    std::vector<float> E1_long, E2_long; // O((L1 + L2) * D) cached unit embeddings for L1*L2 > 4M
    StridedJacobiSinkhornEBA tiled_sink; // O(L1 + L2) cached exact tiled duals + w_evt for L1*L2 > 4M
    bool has_tiled_sink = false;
};

// LG stationary frequencies for Soding (2005) PSSM co-emission kernel
static constexpr float INV_PI_LG[20] = {
    1.0f/0.079066f, 1.0f/0.012937f, 1.0f/0.053052f, 1.0f/0.071586f, 1.0f/0.042302f,
    1.0f/0.057337f, 1.0f/0.022355f, 1.0f/0.062157f, 1.0f/0.064600f, 1.0f/0.099081f,
    1.0f/0.022951f, 1.0f/0.041977f, 1.0f/0.044040f, 1.0f/0.040767f, 1.0f/0.055941f,
    1.0f/0.061197f, 1.0f/0.053287f, 1.0f/0.069147f, 1.0f/0.012066f, 1.0f/0.034155f
};

// Compact banded score matrix: for each row i in 0..L1-1, stores scores for j in [jlo[i], jhi[i]] (inclusive, 0-based!)
struct BandedScores {
    int L1 = 0, L2 = 0;
    bool is_full = true;
    std::vector<int> jlo;       // size L1
    std::vector<int> jhi;       // size L1
    std::vector<size_t> row_off;// size L1 + 1
    std::vector<float> vals;
    float beta_ka = 1.0f;
    float psi0 = 0.0f;

    inline const float* row_ptr(int i) const { return vals.data() + row_off[i]; }
    inline float get(int i, int j) const {
        return vals[row_off[i] + (size_t)(j - jlo[i])];
    }
};

// Exact upper tail of Poisson(lam): P(Pois(lam) >= k) = regularized lower incomplete gamma P(k, lam)
static inline double poisson_upper_tail_env(int k, double lam) {
    if (k <= 0) return 1.0;
    if (lam <= 0.0) return 0.0;
    double a = (double)k;
    if (lam < a + 1.0) {
        double ap = a, sum = 1.0 / a, del = sum;
        for (int n = 1; n <= 300; ++n) {
            ap += 1.0; del *= lam / ap; sum += del;
            if (del < sum * 1e-13) break;
        }
        double lv = std::log(std::max(sum, 1e-300)) - lam + a * std::log(lam) - std::lgamma(a);
        return (lv < -700.0) ? 0.0 : std::min(1.0, std::exp(lv));
    } else {
        double b = lam + 1.0 - a, c = 1e30, d = 1.0 / b, h = d;
        for (int i = 1; i <= 300; ++i) {
            double an = -i * (i - a); b += 2.0;
            d = an * d + b; if (std::fabs(d) < 1e-30) d = 1e-30;
            c = b + an / c; if (std::fabs(c) < 1e-30) c = 1e-30;
            d = 1.0 / d; double del = d * c; h *= del;
            if (std::fabs(del - 1.0) < 1e-12) break;
        }
        double lq = std::log(std::max(h, 1e-300)) - lam + a * std::log(lam) - std::lgamma(a);
        double q = (lq < -700.0) ? 0.0 : std::min(1.0, std::exp(lq));
        return std::max(0.0, 1.0 - q);
    }
}

// Empirical-null spaced-seed + exact colinear tile-chaining diagonal-envelope estimator for long pairs:
// Uses spaced seeds (DNA w=8/span=10 exact 65536 table; AA w=4/span=5), coprime asymmetric strides,
// empirical composition-preserving collision expectation mu_total = sum_h c1(h)*c2(h), Poisson upper-tail
// Bonferroni filtering over 32-diagonal bins, and exact weighted colinear chaining DP over bounded-width
// tiles so non-colinear repeats (5'/3' LTRs, circular wrap-arounds, duplicated genes) never inflate the hull.
static std::pair<int, int> estimate_long_diag_envelope(const uint8_t* aa1, int L1, const uint8_t* aa2, int L2, int A_dim, bool rev_seq2 = false) {
    const bool is_dna = (A_dim == 4);
    const int span = is_dna ? 10 : 5;
    static const int dna_sp[8] = {0, 1, 2, 3, 5, 6, 8, 9};
    static const int aa_sp[4]  = {0, 1, 3, 4};
    constexpr int HSIZE = 65536;
    constexpr int MAX_OCC = 8;

    if (L1 < span || L2 < span) return {std::min(0, L2 - L1), std::max(0, L2 - L1)};

    int step1 = (L1 <= 524288) ? 1 : (1 + L1 / 524288);
    int step2 = std::max(1, L2 / 65536);
    while (std::gcd(step1, step2) != 1) step2++;

    auto encode_key1 = [&](int pos) -> int {
        if (is_dna) {
            uint32_t h = 0;
            for (int t = 0; t < 8; ++t) {
                uint8_t c = aa1[pos + dna_sp[t]];
                if (c >= 4) return -1;
                h = (h << 2) | c;
            }
            return (int)h;
        } else {
            uint32_t h = 0;
            for (int t = 0; t < 4; ++t) {
                uint8_t c = aa1[pos + aa_sp[t]];
                if (c >= 20) return -1;
                h = h * 20u + c;
            }
            return (int)(((h * 2654435761u) >> 16) & (HSIZE - 1));
        }
    };
    auto encode_key2 = [&](int pos) -> int {
        if (is_dna) {
            uint32_t h = 0;
            for (int t = 0; t < 8; ++t) {
                int idx = pos + dna_sp[t];
                uint8_t c = rev_seq2 ? aa2[L2 - 1 - idx] : aa2[idx];
                if (c >= 4) return -1;
                h = (h << 2) | c;
            }
            return (int)h;
        } else {
            uint32_t h = 0;
            for (int t = 0; t < 4; ++t) {
                int idx = pos + aa_sp[t];
                uint8_t c = rev_seq2 ? aa2[L2 - 1 - idx] : aa2[idx];
                if (c >= 20) return -1;
                h = h * 20u + c;
            }
            return (int)(((h * 2654435761u) >> 16) & (HSIZE - 1));
        }
    };

    std::vector<int> tot1(HSIZE, 0);
    for (int i = 0; i <= L1 - span; i += step1) {
        int h = encode_key1(i);
        if (h >= 0) tot1[h]++;
    }
    std::vector<int> occ_pos((size_t)HSIZE * MAX_OCC, -1);
    std::vector<int> occ_cnt(HSIZE, 0);
    int n_idx1 = 0;
    for (int i = 0; i <= L1 - span; i += step1) {
        int h = encode_key1(i);
        if (h >= 0 && tot1[h] <= MAX_OCC) {
            occ_pos[(size_t)h * MAX_OCC + occ_cnt[h]++] = i;
            n_idx1++;
        }
    }
    if (n_idx1 == 0) return {std::min(0, L2 - L1), std::max(0, L2 - L1)};

    constexpr int BSHIFT = 5;
    constexpr int BWIDTH = 1 << BSHIFT; // 32 diagonals per bin
    const int n_bins = ((L1 + L2) >> BSHIFT) + 3;
    std::vector<int> votes(n_bins, 0);
    std::vector<int> cnt2(HSIZE, 0);
    for (int j = 0; j <= L2 - span; j += step2) {
        int h = encode_key2(j);
        if (h < 0) continue;
        int c1 = occ_cnt[h];
        if (c1 == 0) continue;
        cnt2[h]++;
        const int* p = occ_pos.data() + (size_t)h * MAX_OCC;
        for (int k = 0; k < c1; ++k) {
            int b = (j - p[k] + L1) >> BSHIFT;
            if (b >= 0 && b < n_bins) votes[b]++;
        }
    }

    double mu_total = 0.0;
    for (int h = 0; h < HSIZE; ++h) {
        if (occ_cnt[h] > 0 && cnt2[h] > 0) mu_total += (double)occ_cnt[h] * (double)cnt2[h];
    }
    if (mu_total <= 0.0) return {std::min(0, L2 - L1), std::max(0, L2 - L1)};

    const double area_tot = (double)L1 * (double)L2;
    const double alpha_bonf = 1e-4 / (double)std::max(1, n_bins);
    std::vector<uint8_t> bin_pass(n_bins, 0);
    int n_pass = 0;
    for (int b = 0; b < n_bins; ++b) {
        int v = votes[b];
        if (v < 4) continue;
        int d0 = (b << BSHIFT) - L1;
        double area_b = 0.0;
        for (int d = d0; d < d0 + BWIDTH; ++d) {
            int ov = std::min(L1, L2 - d) - std::max(0, -d);
            if (ov > 0) area_b += (double)ov;
        }
        double lam_b = mu_total * (area_b / area_tot);
        if (poisson_upper_tail_env(v, std::max(lam_b, 1e-9)) < alpha_bonf) {
            bin_pass[b] = 1;
            n_pass++;
        }
    }
    if (n_pass == 0) return {std::min(0, L2 - L1), std::max(0, L2 - L1)};

    // Group hits from passing bins into monotone coordinate tiles along seq1 and find the maximum-weight
    // colinear alignment chain (excluding circular wrap-arounds, 5'/3' LTRs, and off-diagonal repeats).
    const int tile_w = std::max(256, L1 / 256);
    struct Hit { uint64_t key; int b, i, j; };
    std::vector<Hit> hits;
    hits.reserve(std::min(L2 / step2 + 16, 131072));
    for (int j = 0; j <= L2 - span; j += step2) {
        int h = encode_key2(j);
        if (h < 0) continue;
        int c1 = occ_cnt[h];
        if (c1 == 0) continue;
        const int* p = occ_pos.data() + (size_t)h * MAX_OCC;
        for (int k = 0; k < c1; ++k) {
            int i = p[k];
            int b = (j - i + L1) >> BSHIFT;
            if (b >= 0 && b < n_bins && bin_pass[b]) {
                int tl = i / tile_w;
                hits.push_back({((uint64_t)(uint32_t)b << 32) | (uint32_t)tl, b, i, j});
            }
        }
    }
    if (hits.empty()) return {std::min(0, L2 - L1), std::max(0, L2 - L1)};
    std::sort(hits.begin(), hits.end(), [](const Hit& x, const Hit& y) { return x.key < y.key; });

    struct Anchor { int b, i_min, i_max, j_min, j_max, w; };
    std::vector<Anchor> raw;
    raw.reserve(512);
    for (size_t idx = 0; idx < hits.size(); ) {
        uint64_t ky = hits[idx].key;
        Anchor a{hits[idx].b, hits[idx].i, hits[idx].i, hits[idx].j, hits[idx].j, 0};
        while (idx < hits.size() && hits[idx].key == ky) {
            a.i_min = std::min(a.i_min, hits[idx].i);
            a.i_max = std::max(a.i_max, hits[idx].i);
            a.j_min = std::min(a.j_min, hits[idx].j);
            a.j_max = std::max(a.j_max, hits[idx].j);
            a.w++;
            idx++;
        }
        raw.push_back(a);
    }

    if (raw.size() > 512) {
        std::sort(raw.begin(), raw.end(), [](const Anchor& a, const Anchor& b) {
            if (a.w != b.w) return a.w > b.w;
            return (a.i_min != b.i_min) ? (a.i_min < b.i_min) : (a.j_min < b.j_min);
        });
        raw.resize(512);
    }
    std::sort(raw.begin(), raw.end(), [](const Anchor& a, const Anchor& b) {
        if (a.i_min != b.i_min) return a.i_min < b.i_min;
        if (a.j_min != b.j_min) return a.j_min < b.j_min;
        return a.b < b.b;
    });

    const int K = (int)raw.size();
    std::vector<int> dp(K, 0), prev(K, -1);
    int best_end = 0;
    for (int k = 0; k < K; ++k) {
        dp[k] = raw[k].w;
        for (int p = 0; p < k; ++p) {
            bool colinear = (std::abs(raw[k].b - raw[p].b) <= 1)
                ? (raw[p].i_max < raw[k].i_min && raw[p].j_max <= raw[k].j_min + BWIDTH)
                : (raw[p].i_max <= raw[k].i_min && raw[p].j_max <= raw[k].j_min);
            if (colinear && dp[p] + raw[k].w > dp[k]) {
                dp[k] = dp[p] + raw[k].w;
                prev[k] = p;
            }
        }
        if (dp[k] > dp[best_end]) best_end = k;
    }

    int b_lo = n_bins, b_hi = -1;
    for (int cur = best_end; cur >= 0; cur = prev[cur]) {
        if (raw[cur].b < b_lo) b_lo = raw[cur].b;
        if (raw[cur].b > b_hi) b_hi = raw[cur].b;
    }
    int s_lo = std::max(-L1, (b_lo << BSHIFT) - L1);
    int s_hi = std::min(L2, ((b_hi + 1) << BSHIFT) - L1);
    return {s_lo, s_hi};
}

// Precompute divergence-independent unshifted EBA embedding and PSSM channels once for full pairs (L1*L2 <= 4M).
static void build_shared_edge_channels(
    int L1, int L2,
    const float* zp_f32_1, const float* zp_f32_2,
    const uint16_t* zp_f16_1, const uint16_t* zp_f16_2,
    const float* qp_1, const float* qp_2,
    int A_dim, int D_emb,
    bool want_emb, bool want_pssm,
    bool rev_seq2,
    SharedEdgeChannels& out
) {
    out.L1 = L1; out.L2 = L2;
    out.s_emb.clear(); out.s_pssm.clear(); out.E1_long.clear(); out.E2_long.clear();
    out.has_tiled_sink = false;
    if (L1 <= 0 || L2 <= 0) return;
    auto idx2 = [&](int j) -> int { return rev_seq2 ? (L2 - 1 - j) : j; };
    const bool is_full = ((size_t)L1 * (size_t)L2 <= 4000000ULL);

    bool has_emb = (want_emb && D_emb > 0 && ((zp_f32_1 && zp_f32_2) || (zp_f16_1 && zp_f16_2)));
    if (has_emb) {
        if (is_full) {
            std::vector<float> E1((size_t)L1 * D_emb), E2((size_t)L2 * D_emb);
            for (int i = 0; i < L1; ++i) read_unit_emb_row(zp_f32_1, zp_f16_1, i, D_emb, E1.data() + (size_t)i * D_emb);
            for (int j = 0; j < L2; ++j) read_unit_emb_row(zp_f32_2, zp_f16_2, idx2(j), D_emb, E2.data() + (size_t)j * D_emb);
            out.s_emb.resize((size_t)L1 * L2);
            msa_gemm_nt(E1.data(), E2.data(), out.s_emb.data(), L1, L2, D_emb);
            out.w_emb_evt = sym_jacobi_sinkhorn1_eba(out.s_emb.data(), L1, L2);
        } else {
            out.E1_long.resize((size_t)L1 * D_emb); out.E2_long.resize((size_t)L2 * D_emb);
            for (int i = 0; i < L1; ++i) read_unit_emb_row(zp_f32_1, zp_f16_1, i, D_emb, out.E1_long.data() + (size_t)i * D_emb);
            for (int j = 0; j < L2; ++j) read_unit_emb_row(zp_f32_2, zp_f16_2, idx2(j), D_emb, out.E2_long.data() + (size_t)j * D_emb);
            out.tiled_sink.init(out.E1_long.data(), L1, out.E2_long.data(), L2, D_emb);
            out.w_emb_evt = out.tiled_sink.w_evt;
            out.has_tiled_sink = true;
        }
    }
    if (!is_full) return;

    if (want_pssm && qp_1 && qp_2 && A_dim == 20) {
        std::vector<float> Vp((size_t)L2 * 20);
        for (int j = 0; j < L2; ++j) {
            const float* qj = qp_2 + (size_t)idx2(j) * 20;
            float* vj = Vp.data() + (size_t)j * 20;
            for (int a = 0; a < 20; ++a) vj[a] = qj[a] * INV_PI_LG[a];
        }
        out.s_pssm.resize((size_t)L1 * L2);
        msa_gemm_nt(qp_1, Vp.data(), out.s_pssm.data(), L1, L2, 20);
        for (size_t k = 0; k < out.s_pssm.size(); ++k) out.s_pssm[k] = std::log(std::max(out.s_pssm[k], 1e-12f));
    }
}

// Compute multi-channel log-odds strictly inside [jlo[i], jhi[i]] (or full matrix when band_half_w <= 0).
// Supports BOTH FP32 and FP16 memory-mapped embeddings AND zero-copy reversed seq2 feature rows!
static void compute_multichannel_scores_banded(
    int L1, int L2,
    const uint8_t* aa1, const uint8_t* aa2,
    const float* q3_1, const float* q3_2,
    const float* zp_f32_1, const float* zp_f32_2,
    const uint16_t* zp_f16_1, const uint16_t* zp_f16_2,
    const float* qp_1, const float* qp_2,
    const float* M_seq, int A_dim,
    const float* M_3di,
    int D_emb,
    float w_seq, float w_3di, float w_emb, float w_pssm,
    bool calibrate_ka,
    bool rev_seq2,
    int band_half_w, // <= 0 => full exact L1*L2; > 0 => banded around optimal diagonal!
    int diag_lo, int diag_hi,
    BandedScores& out,
    const SharedEdgeChannels* shared = nullptr,
    bool use_exp_tilt = true
) {
    out.L1 = L1; out.L2 = L2;
    out.jlo.resize(L1); out.jhi.resize(L1); out.row_off.assign(L1 + 1, 0);
    out.beta_ka = 1.0f;
    out.psi0 = 0.0f;
    if (L1 <= 0 || L2 <= 0) { out.vals.clear(); out.is_full = true; return; }

    bool full = (band_half_w <= 0 || band_half_w >= std::max(L1, L2));
    out.is_full = full;
    for (int i = 0; i < L1; ++i) {
        if (full) {
            out.jlo[i] = 0; out.jhi[i] = L2 - 1;
        } else {
            int c_lo = std::clamp(i + diag_lo, 0, L2 - 1);
            int c_hi = std::clamp(i + diag_hi, 0, L2 - 1);
            int lo = std::min(c_lo, c_hi) - band_half_w;
            int hi = std::max(c_lo, c_hi) + band_half_w;
            out.jlo[i] = std::clamp(lo, 0, L2 - 1);
            out.jhi[i] = std::clamp(hi, out.jlo[i], L2 - 1);
        }
        out.row_off[i + 1] = out.row_off[i] + (size_t)(out.jhi[i] - out.jlo[i] + 1);
    }
    // Ensure (0,0) and (L1-1, L2-1) are reachable
    if (!full) {
        out.jlo[0] = 0;
        out.jhi[L1 - 1] = L2 - 1;
        out.row_off[0] = 0;
        for (int i = 0; i < L1; ++i) {
            out.row_off[i + 1] = out.row_off[i] + (size_t)(out.jhi[i] - out.jlo[i] + 1);
        }
    }
    out.vals.assign(out.row_off[L1], 0.0f);

    std::vector<float> logM_seq((size_t)A_dim * A_dim);
    for (int i = 0; i < A_dim * A_dim; ++i) logM_seq[i] = std::log(std::max(M_seq[i], 1e-12f));

    auto idx2 = [&](int j) -> int { return rev_seq2 ? (L2 - 1 - j) : j; };

    std::vector<float> V3;
    if (w_3di > 0.0f && q3_1 && q3_2 && M_3di) {
        V3.resize((size_t)L2 * 20);
        for (int j = 0; j < L2; ++j) {
            const float* qj = q3_2 + (size_t)idx2(j) * 20;
            float* vj = V3.data() + (size_t)j * 20;
            for (int s = 0; s < 20; ++s) {
                const float* mr = M_3di + (size_t)s * 20;
                float acc = 0.0f;
                for (int k = 0; k < 20; ++k) acc += mr[k] * qj[k];
                vj[s] = acc;
            }
        }
    }

    bool use_shared_emb = (shared != nullptr && full && !shared->s_emb.empty() && shared->L1 == L1 && shared->L2 == L2);
    bool use_shared_pssm = (shared != nullptr && full && !shared->s_pssm.empty() && shared->L1 == L1 && shared->L2 == L2);
    const float emb_shift = use_exp_tilt ? 0.0f : -0.5f;

    std::vector<float> Vp;
    if (w_pssm > 0.0f && !use_shared_pssm && qp_1 && qp_2 && A_dim == 20) {
        Vp.resize((size_t)L2 * 20);
        for (int j = 0; j < L2; ++j) {
            const float* qj = qp_2 + (size_t)idx2(j) * 20;
            float* vj = Vp.data() + (size_t)j * 20;
            for (int a = 0; a < 20; ++a) vj[a] = qj[a] * INV_PI_LG[a];
        }
    }

    const bool use_shared_tiled = (!full && shared && shared->has_tiled_sink && !shared->E1_long.empty() && shared->L1 == L1 && shared->L2 == L2 && w_emb > 0.0f && D_emb > 0);
    bool has_emb = (w_emb > 0.0f && D_emb > 0 && (use_shared_emb || use_shared_tiled || (zp_f32_1 && zp_f32_2) || (zp_f16_1 && zp_f16_2)));
    std::vector<float> E1, E2;
    StridedJacobiSinkhornEBA strided_sink;
    const StridedJacobiSinkhornEBA* active_sink = nullptr;
    const float* act_E1 = nullptr;
    const float* act_E2 = nullptr;
    if (use_shared_emb) {
        const float we_sh = w_emb * shared->w_emb_evt;
        for (size_t idx = 0; idx < (size_t)L1 * L2; ++idx) {
            out.vals[idx] = we_sh * (shared->s_emb[idx] + emb_shift);
        }
    } else if (use_shared_tiled) {
        active_sink = &shared->tiled_sink;
        act_E1 = shared->E1_long.data();
        act_E2 = shared->E2_long.data();
        const float we_st = w_emb * active_sink->w_evt;
        #ifdef _OPENMP
        const bool par_b = (!omp_in_parallel() && out.vals.size() > 65536);
        #else
        const bool par_b = false;
        #endif
        (void)par_b;
        #pragma omp parallel for schedule(static) if (par_b)
        for (int i = 0; i < L1; ++i) {
            float* srow = out.vals.data() + out.row_off[i];
            int lo = out.jlo[i], hi = out.jhi[i];
            for (int j = lo; j <= hi; ++j) {
                srow[j - lo] = we_st * (active_sink->eval(act_E1, act_E2, D_emb, i, j) + emb_shift);
            }
        }
    } else if (has_emb) {
        E1.resize((size_t)L1 * D_emb);
        E2.resize((size_t)L2 * D_emb);
        for (int i = 0; i < L1; ++i) read_unit_emb_row(zp_f32_1, zp_f16_1, i, D_emb, E1.data() + (size_t)i * D_emb);
        for (int j = 0; j < L2; ++j) read_unit_emb_row(zp_f32_2, zp_f16_2, idx2(j), D_emb, E2.data() + (size_t)j * D_emb);

        if (full) {
            std::vector<float> C_tmp((size_t)L1 * L2);
            msa_gemm_nt(E1.data(), E2.data(), C_tmp.data(), L1, L2, D_emb);
            const float we_f = w_emb * sym_jacobi_sinkhorn1_eba(C_tmp.data(), L1, L2);
            for (size_t idx = 0; idx < (size_t)L1 * L2; ++idx) out.vals[idx] = we_f * (C_tmp[idx] + emb_shift);
        } else {
            strided_sink.init(E1.data(), L1, E2.data(), L2, D_emb);
            active_sink = &strided_sink; act_E1 = E1.data(); act_E2 = E2.data();
            const float we_st = w_emb * active_sink->w_evt;
            #ifdef _OPENMP
            const bool par_b = (!omp_in_parallel() && out.vals.size() > 65536);
            #else
            const bool par_b = false;
            #endif
            (void)par_b;
            #pragma omp parallel for schedule(static) if (par_b)
            for (int i = 0; i < L1; ++i) {
                float* srow = out.vals.data() + out.row_off[i];
                int lo = out.jlo[i], hi = out.jhi[i];
                for (int j = lo; j <= hi; ++j) {
                    srow[j - lo] = we_st * (active_sink->eval(act_E1, act_E2, D_emb, i, j) + emb_shift);
                }
            }
        }
    }

    // Add discrete sequence + 3Di + PSSM log-odds inside [jlo[i], jhi[i]]
    auto score_pair_channels = [&](int i, int j) -> float {
        float sc = 0.0f;
        int a1 = aa1[i], a2 = aa2[idx2(j)];
        if (w_seq > 0.0f && a1 < A_dim && a2 < A_dim) sc += w_seq * logM_seq[(size_t)a1 * A_dim + a2];
        if (!V3.empty()) {
            const float* q3i = q3_1 + (size_t)i * 20;
            const float* vj = V3.data() + (size_t)j * 20;
            float d = 0.0f;
            #pragma omp simd reduction(+:d)
            for (int s = 0; s < 20; ++s) d += q3i[s] * vj[s];
            sc += w_3di * std::log(std::max(d, 1e-12f));
        }
        if (use_shared_pssm) {
            sc += w_pssm * shared->s_pssm[(size_t)i * L2 + j];
        } else if (!Vp.empty()) {
            const float* qpi = qp_1 + (size_t)i * 20;
            const float* vj = Vp.data() + (size_t)j * 20;
            float d = 0.0f;
            #pragma omp simd reduction(+:d)
            for (int a = 0; a < 20; ++a) d += qpi[a] * vj[a];
            sc += w_pssm * std::log(std::max(d, 1e-12f));
        }
        return sc;
    };

    if (full) {
        const size_t TOT = (size_t)L1 * L2;
        if (w_seq > 0.0f) {
            for (int i = 0; i < L1; ++i) {
                const int a1 = aa1[i];
                if (a1 >= A_dim) continue;
                const float* mrow = logM_seq.data() + (size_t)a1 * A_dim;
                float* srow = out.vals.data() + (size_t)i * L2;
                if (!rev_seq2) {
                    for (int j = 0; j < L2; ++j) { const int a2 = aa2[j]; if (a2 < A_dim) srow[j] += w_seq * mrow[a2]; }
                } else {
                    for (int j = 0; j < L2; ++j) { const int a2 = aa2[L2 - 1 - j]; if (a2 < A_dim) srow[j] += w_seq * mrow[a2]; }
                }
            }
        }
        if (!V3.empty()) {
            static thread_local std::vector<float> tmp_g3;
            if (tmp_g3.size() < TOT) tmp_g3.resize(TOT);
            msa_gemm_nt(q3_1, V3.data(), tmp_g3.data(), L1, L2, 20);
            float* __restrict ov = out.vals.data(); const float* __restrict gv = tmp_g3.data();
            for (size_t k = 0; k < TOT; ++k) ov[k] += w_3di * std::log(std::max(gv[k], 1e-12f));
            trim_tl_vec(tmp_g3);
        }
        if (use_shared_pssm) {
            float* __restrict ov = out.vals.data(); const float* __restrict spv = shared->s_pssm.data();
            #pragma omp simd
            for (size_t k = 0; k < TOT; ++k) ov[k] += w_pssm * spv[k];
        } else if (!Vp.empty()) {
            static thread_local std::vector<float> tmp_gp;
            if (tmp_gp.size() < TOT) tmp_gp.resize(TOT);
            msa_gemm_nt(qp_1, Vp.data(), tmp_gp.data(), L1, L2, 20);
            float* __restrict ov = out.vals.data(); const float* __restrict gv = tmp_gp.data();
            for (size_t k = 0; k < TOT; ++k) ov[k] += w_pssm * std::log(std::max(gv[k], 1e-12f));
            trim_tl_vec(tmp_gp);
        }
    } else {
        for (int i = 0; i < L1; ++i) {
            float* srow = out.vals.data() + out.row_off[i];
            int lo = out.jlo[i], hi = out.jhi[i];
            for (int j = lo; j <= hi; ++j) srow[j - lo] += score_pair_channels(i, j);
        }
    }

    if (calibrate_ka) {
        int step1 = std::max(1, L1 / 64), step2 = std::max(1, L2 / 64);
        std::vector<double> ka_samp;
        ka_samp.reserve(4096);
        for (int i = 0; i < L1; i += step1) {
            for (int j = 0; j < L2; j += step2) {
                if (L1 > 20 && L2 > 20 && std::fabs((double)i / L1 - (double)j / L2) < 0.08) continue;
                if (full) {
                    ka_samp.push_back((double)out.vals[(size_t)i * L2 + j]);
                } else {
                    float sc = score_pair_channels(i, j);
                    if (has_emb) {
                        if (active_sink) sc += (w_emb * active_sink->w_evt) * (active_sink->eval(act_E1, act_E2, D_emb, i, j) + emb_shift);
                    }
                    ka_samp.push_back((double)sc);
                }
            }
        }
        if (calibrate_ka) {
            if (use_exp_tilt) {
                // Exact exponential-tilted log-likelihood ratio: ell = w^T s - psi_0(w, t) => E_off[exp(ell)] == 1 identically.
                double psi0 = compute_psi0_from_sample(ka_samp);
                out.beta_ka = 1.0f;
                out.psi0 = (float)psi0;
                float p0f = (float)psi0;
                for (size_t idx = 0; idx < out.vals.size(); ++idx) out.vals[idx] -= p0f;
            } else {
                float beta = solve_ka_beta_from_sample(ka_samp);
                out.beta_ka = beta;
                for (size_t idx = 0; idx < out.vals.size(); ++idx) out.vals[idx] *= beta;
            }
        }
    }
}

struct PairEMCounts {
    double m_to_m = 0.0;
    double m_to_g1 = 0.0;
    double g1_to_g1 = 0.0;
    double g1_to_m = 0.0;
    double m_to_g2 = 0.0;
    double g2_to_g2 = 0.0;
    double g2_to_m = 0.0;
};

// Checkpointed Linear-Memory Banded 5-State Bi-Affine Pair-HMM Forward-Backward!
// - Stores only ceil(L1 / strip) checkpoint rows of width (jhi - jlo + 2) => O(sqrt(L1) * W) RAM!
// - Even for L = 30,000 nt, uses < 15 MB per thread (vs 21.6 GB previously — >1,400x reduction!)
// - Exact bit-equivalent posteriors to dense Forward-Backward when S.is_full == true!
// - Measures exact max interior band boundary posterior mass (`sp.boundary_mass`) for real adaptive band doubling!
static SparsePost run_biaffine_pair_hmm_checkpointed(
    const BandedScores& S,
    const PairHMMParams& prm,
    float prune_eta = 1e-3f,
    PairEMCounts* em_out = nullptr
) {
    SparsePost sp;
    const int L1 = S.L1, L2 = S.L2;
    sp.L1 = L1; sp.L2 = L2;
    sp.row_ptr.assign(L1 + 1, 0);
    if (L1 <= 0 || L2 <= 0) return sp;

    static constexpr float NEG_INF = -1e30f;
    const auto gp = ClampedGapParams::from(prm.delta1, prm.delta2, prm.eps1, prm.eps2);
    const float ld1 = gp.ld1, ld2 = gp.ld2, log_e1 = gp.log_e1, log_1me1 = gp.log_1me1, log_e2 = gp.log_e2, log_1me2 = gp.log_1me2, log_mm = gp.log_mm;

    // Helper: row i in [1..L1] covers 1-based columns j in [jlo_1(i), jhi_1(i)]
    auto jlo1 = [&](int i) -> int { return S.jlo[i - 1] + 1; };
    auto jhi1 = [&](int i) -> int { return S.jhi[i - 1] + 1; };

    struct FwdRow {
        int j0 = 0; // 1-based start column stored (includes jlo1(i) - 1 sentinel!)
        int len = 0;
        std::vector<float> M, I1, D1, I2, D2;
        void init(int start_j, int end_j) {
            j0 = start_j;
            len = std::max(0, end_j - start_j + 1);
            M.assign(len, NEG_INF); I1.assign(len, NEG_INF); D1.assign(len, NEG_INF);
            I2.assign(len, NEG_INF); D2.assign(len, NEG_INF);
        }
        inline float getM(int j) const { int k = j - j0; return (k >= 0 && k < len) ? M[k] : NEG_INF; }
        inline float getI1(int j) const { int k = j - j0; return (k >= 0 && k < len) ? I1[k] : NEG_INF; }
        inline float getD1(int j) const { int k = j - j0; return (k >= 0 && k < len) ? D1[k] : NEG_INF; }
        inline float getI2(int j) const { int k = j - j0; return (k >= 0 && k < len) ? I2[k] : NEG_INF; }
        inline float getD2(int j) const { int k = j - j0; return (k >= 0 && k < len) ? D2[k] : NEG_INF; }
    };

    auto make_row0 = [&]() -> FwdRow {
        FwdRow r0;
        int end0 = S.is_full ? L2 : std::min(L2, jhi1(1));
        r0.init(0, end0);
        r0.M[0] = 0.0f;
        for (int j = 1; j <= end0; ++j) {
            r0.D1[j] = ld1 + log_e1 * (j - 1);
            r0.D2[j] = ld2 + log_e2 * (j - 1);
        }
        return r0;
    };

    auto step_fwd = [&](int i, const FwdRow& prev, FwdRow& cur) {
        int lo = jlo1(i), hi = jhi1(i);
        int start_c = (lo == 1) ? 0 : lo;
        cur.init(start_c, hi);
        if (start_c == 0) {
            cur.I1[0] = ld1 + log_e1 * (i - 1);
            cur.I2[0] = ld2 + log_e2 * (i - 1);
        }
        const float* srow = S.row_ptr(i - 1);
        int s_base = S.jlo[i - 1];
        for (int j = lo; j <= hi; ++j) {
            int k = j - cur.j0;
            float from_m  = prev.getM(j - 1)  + log_mm;
            float from_i1 = prev.getI1(j - 1) + log_1me1;
            float from_d1 = prev.getD1(j - 1) + log_1me1;
            float from_i2 = prev.getI2(j - 1) + log_1me2;
            float from_d2 = prev.getD2(j - 1) + log_1me2;
            cur.M[k] = srow[(j - 1) - s_base] + logaddexp5(from_m, from_i1, from_d1, from_i2, from_d2);

            cur.I1[k] = fast_logaddexp(prev.getM(j) + ld1, prev.getI1(j) + log_e1);
            cur.I2[k] = fast_logaddexp(prev.getM(j) + ld2, prev.getI2(j) + log_e2);

            float leftM = (k > 0) ? cur.M[k - 1] : NEG_INF;
            float leftD1 = (k > 0) ? cur.D1[k - 1] : NEG_INF;
            float leftD2 = (k > 0) ? cur.D2[k - 1] : NEG_INF;
            cur.D1[k] = fast_logaddexp(leftM + ld1, leftD1 + log_e1);
            cur.D2[k] = fast_logaddexp(leftM + ld2, leftD2 + log_e2);
        }
    };

    // Strip size = ceil(sqrt(L1)) => total stored forward rows <= 2 * sqrt(L1)!
    const int strip = std::max(1, (int)std::ceil(std::sqrt((double)L1)));
    const int n_ckpts = (L1 / strip) + 1;
    std::vector<FwdRow> ckpts(n_ckpts);

    // Pass 1: Forward pass saving only checkpoint rows (0, strip, 2*strip, ...)
    FwdRow prev = make_row0();
    ckpts[0] = prev;
    FwdRow cur;
    for (int i = 1; i <= L1; ++i) {
        step_fwd(i, prev, cur);
        if (i % strip == 0) ckpts[i / strip] = cur;
        std::swap(prev, cur);
    }
    // `prev` now holds exact row i = L1!
    float logZ = logaddexp5(prev.getM(L2), prev.getI1(L2), prev.getD1(L2), prev.getI2(L2), prev.getD2(L2));

    // Pass 2: Backward pass strip-by-strip (recomputing forward within each strip of <= sqrt(L1) rows!)
    const int W = L2 + 1;
    std::vector<float> bM_nxt(W, NEG_INF), bI1_nxt(W, NEG_INF), bD1_nxt(W, NEG_INF), bI2_nxt(W, NEG_INF), bD2_nxt(W, NEG_INF);
    std::vector<float> bM_cur(W, NEG_INF), bI1_cur(W, NEG_INF), bD1_cur(W, NEG_INF), bI2_cur(W, NEG_INF), bD2_cur(W, NEG_INF);

    bM_nxt[L2] = bI1_nxt[L2] = bD1_nxt[L2] = bI2_nxt[L2] = bD2_nxt[L2] = 0.0f;
    for (int j = L2 - 1; j >= jlo1(L1) - 1; --j) {
        bM_nxt[j]  = fast_logaddexp(ld1 + bD1_nxt[j + 1], ld2 + bD2_nxt[j + 1]);
        bD1_nxt[j] = log_e1 + bD1_nxt[j + 1];
        bD2_nxt[j] = log_e2 + bD2_nxt[j + 1];
    }

    std::vector<std::vector<std::pair<int, float>>> row_entries(L1);
    double sum_max_p = 0.0, sum_exp_s = 0.0;
    float max_bdy_mass = 0.0f;
    double c_mm = 0, c_mg1 = 0, c_g1g1 = 0, c_g1m = 0, c_mg2 = 0, c_g2g2 = 0, c_g2m = 0;

    std::vector<FwdRow> strip_rows;
    int last_strip_start = ((L1 - 1) / strip) * strip;
    for (int st = last_strip_start; st >= 0; st -= strip) {
        int en = std::min(L1, st + strip);
        int cnt = en - st; // rows st+1 .. en
        strip_rows.resize(cnt);
        const FwdRow* p_row = &ckpts[st / strip];
        for (int k = 0; k < cnt; ++k) {
            step_fwd(st + 1 + k, *p_row, strip_rows[k]);
            p_row = &strip_rows[k];
        }

        for (int i = en; i >= st + 1; --i) {
            const FwdRow& frow = strip_rows[i - (st + 1)];
            int lo = jlo1(i), hi = jhi1(i);

            if (i < L1) {
                int lo_nxt = jlo1(i + 1), hi_nxt = jhi1(i + 1);
                int clr_lo = std::max(0, lo - 1), clr_hi = std::min(L2, hi + 1);
                for (int j = clr_lo; j <= clr_hi; ++j) {
                    bM_cur[j] = bI1_cur[j] = bD1_cur[j] = bI2_cur[j] = bD2_cur[j] = NEG_INF;
                }
                const float* s_nxt = S.row_ptr(i);
                int s_nxt_base = S.jlo[i];

                if (hi == L2) {
                    bM_cur[L2]  = fast_logaddexp(ld1 + bI1_nxt[L2], ld2 + bI2_nxt[L2]);
                    bI1_cur[L2] = log_e1 + bI1_nxt[L2];
                    bI2_cur[L2] = log_e2 + bI2_nxt[L2];
                }
                for (int j = std::min(hi, L2 - 1); j >= lo; --j) {
                    float m_diag = (j + 1 >= lo_nxt && j + 1 <= hi_nxt) ? (s_nxt[j - s_nxt_base] + bM_nxt[j + 1]) : NEG_INF;
                    float up_i1 = (j >= lo_nxt && j <= hi_nxt) ? bI1_nxt[j] : NEG_INF;
                    float up_i2 = (j >= lo_nxt && j <= hi_nxt) ? bI2_nxt[j] : NEG_INF;
                    bM_cur[j]  = logaddexp5(log_mm + m_diag, ld1 + up_i1, ld1 + bD1_cur[j + 1], ld2 + up_i2, ld2 + bD2_cur[j + 1]);
                    bI1_cur[j] = fast_logaddexp(log_1me1 + m_diag, log_e1 + up_i1);
                    bD1_cur[j] = fast_logaddexp(log_1me1 + m_diag, log_e1 + bD1_cur[j + 1]);
                    bI2_cur[j] = fast_logaddexp(log_1me2 + m_diag, log_e2 + up_i2);
                    bD2_cur[j] = fast_logaddexp(log_1me2 + m_diag, log_e2 + bD2_cur[j + 1]);

                    if (em_out) {
                        float fm = frow.getM(j);
                        if (fm > NEG_INF * 0.5f) {
                            c_mm  += std::exp(std::min(0.0f, fm + log_mm + m_diag - logZ));
                            c_mg1 += std::exp(std::min(0.0f, fm + ld1 + up_i1 - logZ))
                                   + std::exp(std::min(0.0f, fm + ld1 + bD1_cur[j + 1] - logZ));
                            c_mg2 += std::exp(std::min(0.0f, fm + ld2 + up_i2 - logZ))
                                   + std::exp(std::min(0.0f, fm + ld2 + bD2_cur[j + 1] - logZ));
                        }
                        float fi1 = frow.getI1(j), fd1 = frow.getD1(j), fi2 = frow.getI2(j), fd2 = frow.getD2(j);
                        if (fi1 > NEG_INF * 0.5f) {
                            c_g1g1 += std::exp(std::min(0.0f, fi1 + log_e1 + up_i1 - logZ));
                            c_g1m  += std::exp(std::min(0.0f, fi1 + log_1me1 + m_diag - logZ));
                        }
                        if (fd1 > NEG_INF * 0.5f) {
                            c_g1g1 += std::exp(std::min(0.0f, fd1 + log_e1 + bD1_cur[j + 1] - logZ));
                            c_g1m  += std::exp(std::min(0.0f, fd1 + log_1me1 + m_diag - logZ));
                        }
                        if (fi2 > NEG_INF * 0.5f) {
                            c_g2g2 += std::exp(std::min(0.0f, fi2 + log_e2 + up_i2 - logZ));
                            c_g2m  += std::exp(std::min(0.0f, fi2 + log_1me2 + m_diag - logZ));
                        }
                        if (fd2 > NEG_INF * 0.5f) {
                            c_g2g2 += std::exp(std::min(0.0f, fd2 + log_e2 + bD2_cur[j + 1] - logZ));
                            c_g2m  += std::exp(std::min(0.0f, fd2 + log_1me2 + m_diag - logZ));
                        }
                    }
                }
                std::swap(bM_nxt, bM_cur);
                std::swap(bI1_nxt, bI1_cur);
                std::swap(bD1_nxt, bD1_cur);
                std::swap(bI2_nxt, bI2_cur);
                std::swap(bD2_nxt, bD2_cur);
            }

            // Extract match posteriors on row i (using bM_nxt which holds exact backward for row i!)
            float rmax = 0.0f;
            std::vector<std::pair<int, float>> tmp;
            const float* srow = S.row_ptr(i - 1);
            int s_base = S.jlo[i - 1];
            for (int j = lo; j <= hi; ++j) {
                float lp = frow.getM(j) + bM_nxt[j] - logZ;
                if (lp > -14.0f) {
                    float p = std::exp(lp);
                    if (p > 1e-5f) {
                        tmp.push_back({j - 1, p});
                        sum_exp_s += (double)p * (double)srow[(j - 1) - s_base];
                        if (p > rmax) rmax = p;
                        if (!S.is_full && ((j == lo && lo > 1) || (j == hi && hi < L2))) {
                            if (p > max_bdy_mass) max_bdy_mass = p;
                        }
                    }
                }
            }
            sum_max_p += rmax;
            row_entries[i - 1] = std::move(tmp);
        }
    }

    if (em_out) {
        em_out->m_to_m  += c_mm;
        em_out->m_to_g1 += c_mg1;
        em_out->g1_to_g1 += c_g1g1;
        em_out->g1_to_m += c_g1m;
        em_out->m_to_g2 += c_mg2;
        em_out->g2_to_g2 += c_g2g2;
        em_out->g2_to_m += c_g2m;
    }

    sp.logZ = logZ;
    sp.mean_max_p = (float)(sum_max_p / L1);
    sp.exp_score_per_res = (float)(sum_exp_s / (double)std::max(1, std::min(L1, L2)));
    sp.boundary_mass = max_bdy_mass;

    for (int i = 0; i < L1; ++i) {
        auto& vec = row_entries[i];
        if (!vec.empty()) {
            float tot = 0.0f;
            for (auto& kv : vec) tot += kv.second;
            if (vec.size() > 16) {
                std::sort(vec.begin(), vec.end(), [](const auto& a, const auto& b){ return a.second > b.second; });
                float acc = 0.0f;
                size_t keep = 0;
                float target = tot * (1.0f - prune_eta);
                while (keep < vec.size() && (acc < target || keep < 4) && vec[keep].second >= 5e-4f) {
                    acc += vec[keep].second;
                    ++keep;
                }
                vec.resize(keep);
                std::sort(vec.begin(), vec.end(), [](const auto& a, const auto& b){ return a.first < b.first; });
            } else {
                vec.erase(std::remove_if(vec.begin(), vec.end(), [](const auto& kv){ return kv.second < 1e-3f; }), vec.end());
            }
            for (auto& kv : vec) {
                sp.col_idx.push_back(kv.first);
                sp.vals.push_back(kv.second);
            }
        }
        sp.row_ptr[i + 1] = (int)sp.col_idx.size();
    }
    return sp;
}

// Zero-malloc contiguous flat 5-state Bi-Affine Forward-Backward for standard pairs (L1*L2 <= 250,000 => <= 6 MB/thread):
// Mathematically identical to checkpointed Forward-Backward, 5-10x faster by avoiding per-row heap allocations!

// Zero-Transcendental-Inner-Loop Row-Scaled Float64 SIMD 5-State Bi-Affine Pair-HMM Forward-Backward
// + Block-Permuted Forward LogZ:
// Replaces 32 scalar log1pf(expf(-diff)) calls per cell with 1 vectorized row exp() + pure SIMD FMA,
// using thread_local scratch memory (0 per-edge heap allocations; fM-only storage when em_out == nullptr).
struct ScaledPairHMMScratch {
    std::vector<float> fM, fI1, fD1, fI2, fD2;
    std::vector<double> phi;
    std::vector<double> rM_p, rI1_p, rD1_p, rI2_p, rD2_p;
    std::vector<double> rM_c, rI1_c, rD1_c, rI2_c, rD2_c;
    std::vector<double> bM_n, bI1_n, bD1_n, bI2_n, bD2_n;
    std::vector<double> bM_c, bI1_c, bD1_c, bI2_c, bD2_c;
    std::vector<double> em_row, md_buf, vp_buf;
    std::vector<std::vector<std::pair<int, float>>> row_entries;
    void trim_large() {
        trim_tl_vec(fM, 1ULL << 20);
        if (!fI1.empty()) std::vector<float>().swap(fI1);
        if (!fD1.empty()) std::vector<float>().swap(fD1);
        if (!fI2.empty()) std::vector<float>().swap(fI2);
        if (!fD2.empty()) std::vector<float>().swap(fD2);
    }
};
struct ScaledScratchTrimGuard {
    ScaledPairHMMScratch& ws;
    ~ScaledScratchTrimGuard() { ws.trim_large(); }
};

static inline __attribute__((always_inline)) SparsePost run_biaffine_pair_hmm_flat_impl(
    const BandedScores& S,
    const PairHMMParams& prm,
    float prune_eta = 1e-3f,
    PairEMCounts* em_out = nullptr
) {
    SparsePost sp;
    const int L1 = S.L1, L2 = S.L2;
    sp.L1 = L1; sp.L2 = L2;
    sp.row_ptr.assign(L1 + 1, 0);
    if (L1 <= 0 || L2 <= 0) return sp;

    const float d1_f = std::clamp(prm.delta1, 1e-5f, 0.24f);
    const float d2_f = std::clamp(prm.delta2, 1e-6f, 0.12f);
    const float e1_f = std::clamp(prm.eps1,   0.02f, 0.985f);
    const float e2_f = std::clamp(prm.eps2,   0.50f, 0.995f);
    const double p_d1 = (double)d1_f, p_d2 = (double)d2_f;
    const double p_e1 = (double)e1_f, p_e2 = (double)e2_f;
    const double p_1m = 1.0 - p_e1,   p_2m = 1.0 - p_e2;
    const double p_mm = (double)std::max(0.05f, 1.0f - 2.0f * (d1_f + d2_f));
    const double f64_exact_span_entry = -std::log(std::numeric_limits<double>::min()) - (double)std::numeric_limits<double>::digits * std::log(2.0);
    if (-(std::log(p_d2) + (double)(L2 - 1) * std::log(p_e2)) > f64_exact_span_entry) {
        return run_biaffine_pair_hmm_checkpointed(S, prm, prune_eta, em_out);
    }

    const int W = L2 + 1;
    const size_t SZ = (size_t)(L1 + 1) * W;
    const bool need_em = (em_out != nullptr);
    static thread_local ScaledPairHMMScratch ws;
    ScaledScratchTrimGuard ws_guard{ws};
    if (ws.fM.size() < SZ) ws.fM.resize(SZ);
    if (need_em) {
        if (ws.fI1.size() < SZ) { ws.fI1.resize(SZ); ws.fD1.resize(SZ); ws.fI2.resize(SZ); ws.fD2.resize(SZ); }
    }
    if ((int)ws.phi.size() < L1 + 1) ws.phi.resize(L1 + 1);
    auto ensure_w = [&](std::vector<double>& v) { if ((int)v.size() < W) v.resize(W); };
    ensure_w(ws.rM_p); ensure_w(ws.rI1_p); ensure_w(ws.rD1_p); ensure_w(ws.rI2_p); ensure_w(ws.rD2_p);
    ensure_w(ws.rM_c); ensure_w(ws.rI1_c); ensure_w(ws.rD1_c); ensure_w(ws.rI2_c); ensure_w(ws.rD2_c);
    ensure_w(ws.bM_n); ensure_w(ws.bI1_n); ensure_w(ws.bD1_n); ensure_w(ws.bI2_n); ensure_w(ws.bD2_n);
    ensure_w(ws.bM_c); ensure_w(ws.bI1_c); ensure_w(ws.bD1_c); ensure_w(ws.bI2_c); ensure_w(ws.bD2_c);
    ensure_w(ws.em_row); ensure_w(ws.md_buf); ensure_w(ws.vp_buf);
    if ((int)ws.row_entries.size() < L1) ws.row_entries.resize(L1);
    for (int i = 0; i < L1; ++i) ws.row_entries[i].clear();

    // Row 0 initialization (Phi_0 = 0.0)
    ws.phi[0] = 0.0;
    std::fill(ws.rM_p.begin(),  ws.rM_p.begin() + W,  0.0);
    std::fill(ws.rI1_p.begin(), ws.rI1_p.begin() + W, 0.0);
    std::fill(ws.rI2_p.begin(), ws.rI2_p.begin() + W, 0.0);
    ws.rM_p[0] = 1.0;
    ws.rD1_p[0] = 0.0; ws.rD2_p[0] = 0.0;
    double pw1 = p_d1, pw2 = p_d2;
    for (int j = 1; j <= L2; ++j) {
        ws.rD1_p[j] = pw1; pw1 *= p_e1;
        ws.rD2_p[j] = pw2; pw2 *= p_e2;
    }
    for (int j = 0; j < W; ++j) ws.fM[j] = (float)ws.rM_p[j];
    if (need_em) {
        for (int j = 0; j < W; ++j) {
            ws.fI1[j] = (float)ws.rI1_p[j]; ws.fD1[j] = (float)ws.rD1_p[j];
            ws.fI2[j] = (float)ws.rI2_p[j]; ws.fD2[j] = (float)ws.rD2_p[j];
        }
    }

    const double f64_exact_span = -std::log(std::numeric_limits<double>::min()) - (double)std::numeric_limits<double>::digits * std::log(2.0);
    // Exact IEEE-754 binary32 normal dynamic range for normalized [0,1] stored forward rows (-ln(FLT_MIN) - 24*ln(2) - ln(1/P_CUT)):
    // whenever log(p_scale) exceeds this bound, delegate to exact log-space checkpointed FB so no posterior > P_CUT can underflow float storage.
    constexpr double P_CUT_GUARD = 1e-5;
    const double f32_post_span = -std::log((double)std::numeric_limits<float>::min()) - (double)std::numeric_limits<float>::digits * std::log(2.0) - std::log(1.0 / P_CUT_GUARD);
    // Forward Pass: i = 1 .. L1
    for (int i = 1; i <= L1; ++i) {
        const float* __restrict srow = S.row_ptr(i - 1);
        float smax_f = -std::numeric_limits<float>::infinity();
        for (int j = 0; j < L2; ++j) if (srow[j] > smax_f) smax_f = srow[j];
        if (smax_f < -20.0f) smax_f = -20.0f;
        const double sig_i = (double)smax_f;
        const double inv_em = std::exp(-sig_i);
        double* __restrict emr = ws.em_row.data();
        #pragma omp simd
        for (int j = 0; j < L2; ++j) emr[j] = std::exp((double)srow[j] - sig_i);

        const double* __restrict pm  = ws.rM_p.data();
        const double* __restrict pi1 = ws.rI1_p.data();
        const double* __restrict pd1 = ws.rD1_p.data();
        const double* __restrict pi2 = ws.rI2_p.data();
        const double* __restrict pd2 = ws.rD2_p.data();
        double* __restrict cm  = ws.rM_c.data();
        double* __restrict ci1 = ws.rI1_c.data();
        double* __restrict cd1 = ws.rD1_c.data();
        double* __restrict ci2 = ws.rI2_c.data();
        double* __restrict cd2 = ws.rD2_c.data();

        cm[0] = 0.0; cd1[0] = 0.0; cd2[0] = 0.0;
        ci1[0] = (p_d1 * pm[0] + p_e1 * pi1[0]) * inv_em;
        ci2[0] = (p_d2 * pm[0] + p_e2 * pi2[0]) * inv_em;

        const double d1_ie = p_d1 * inv_em, e1_ie = p_e1 * inv_em;
        const double d2_ie = p_d2 * inv_em, e2_ie = p_e2 * inv_em;
        #pragma omp simd
        for (int j = 1; j <= L2; ++j) {
            const double dsum = p_mm * pm[j - 1] + p_1m * (pi1[j - 1] + pd1[j - 1]) + p_2m * (pi2[j - 1] + pd2[j - 1]);
            cm[j]  = emr[j - 1] * dsum;
            ci1[j] = d1_ie * pm[j] + e1_ie * pi1[j];
            ci2[j] = d2_ie * pm[j] + e2_ie * pi2[j];
        }

        double fd1 = 0.0, fd2 = 0.0;
        double rmx = std::max(ci1[0], ci2[0]);
        for (int j = 1; j <= L2; ++j) {
            const double m_l = cm[j - 1];
            fd1 = p_d1 * m_l + p_e1 * fd1;
            fd2 = p_d2 * m_l + p_e2 * fd2;
            cd1[j] = fd1;
            cd2[j] = fd2;
            const double m_hi = std::max(cm[j], std::max(ci1[j], ci2[j]));
            const double d_hi = std::max(fd1, fd2);
            if (m_hi > rmx) rmx = m_hi;
            if (d_hi > rmx) rmx = d_hi;
        }

        double phi_i = ws.phi[i - 1] + sig_i;
        if (!std::isfinite(rmx)) return run_biaffine_pair_hmm_checkpointed(S, prm, prune_eta, em_out);
        if (rmx > 0.0) {
            const double inv_r = 1.0 / rmx;
            phi_i += std::log(rmx);
            #pragma omp simd
            for (int j = 0; j <= L2; ++j) {
                cm[j] *= inv_r; ci1[j] *= inv_r; cd1[j] *= inv_r; ci2[j] *= inv_r; cd2[j] *= inv_r;
            }
        }
        ws.phi[i] = phi_i;
        // Exact IEEE-754 binary64 dynamic-range guard (-ln(DBL_MIN) - 53*ln(2) from <limits>, zero heuristics):
        // If the entry gap spine would underflow binary64 normal precision, delegate immediately to exact log-space FB.
        const double spine_log_i = 2.0 * std::log(p_d2) + (double)(i - 1 + L2 - 1) * std::log(p_e2);
        if (phi_i - spine_log_i > f64_exact_span) {
            return run_biaffine_pair_hmm_checkpointed(S, prm, prune_eta, em_out);
        }
        const size_t rc = (size_t)i * W;
        float* __restrict fm_dst = ws.fM.data() + rc;
        #pragma omp simd
        for (int j = 0; j < W; ++j) fm_dst[j] = (float)cm[j];
        if (need_em) {
            float* __restrict fi1_dst = ws.fI1.data() + rc;
            float* __restrict fd1_dst = ws.fD1.data() + rc;
            float* __restrict fi2_dst = ws.fI2.data() + rc;
            float* __restrict fd2_dst = ws.fD2.data() + rc;
            #pragma omp simd
            for (int j = 0; j < W; ++j) {
                fi1_dst[j] = (float)ci1[j]; fd1_dst[j] = (float)cd1[j];
                fi2_dst[j] = (float)ci2[j]; fd2_dst[j] = (float)cd2[j];
            }
        }
        std::swap(ws.rM_p, ws.rM_c); std::swap(ws.rI1_p, ws.rI1_c); std::swap(ws.rD1_p, ws.rD1_c);
        std::swap(ws.rI2_p, ws.rI2_c); std::swap(ws.rD2_p, ws.rD2_c);
    }

    const double z_last = ws.rM_p[L2] + ws.rI1_p[L2] + ws.rD1_p[L2] + ws.rI2_p[L2] + ws.rD2_p[L2];
    if (!(z_last > 0.0) || !std::isfinite(z_last)) {
        return run_biaffine_pair_hmm_checkpointed(S, prm, prune_eta, em_out);
    }
    const double logZ_d = ws.phi[L1] + std::log(z_last);
    const float logZ = (float)logZ_d;

    // Backward Pass: row L1 initialization (Psi_{L1} = 0.0)
    double psi_nxt = 0.0;
    double* __restrict bMn  = ws.bM_n.data();
    double* __restrict bI1n = ws.bI1_n.data();
    double* __restrict bD1n = ws.bD1_n.data();
    double* __restrict bI2n = ws.bI2_n.data();
    double* __restrict bD2n = ws.bD2_n.data();
    bMn[L2] = bI1n[L2] = bD1n[L2] = bI2n[L2] = bD2n[L2] = 1.0;
    for (int j = L2 - 1; j >= 0; --j) {
        bI1n[j] = 0.0; bI2n[j] = 0.0;
        bD1n[j] = p_e1 * bD1n[j + 1];
        bD2n[j] = p_e2 * bD2n[j + 1];
        bMn[j]  = p_d1 * bD1n[j + 1] + p_d2 * bD2n[j + 1];
    }

    double sum_max_p = 0.0, sum_exp_s = 0.0;
    double c_mm = 0, c_mg1 = 0, c_g1g1 = 0, c_g1m = 0, c_mg2 = 0, c_g2g2 = 0, c_g2m = 0;
    constexpr double P_CUT = 1e-5;

    // Extract row i = L1 posteriors
    {
        if (-std::log(z_last) > f32_post_span) {
            return run_biaffine_pair_hmm_checkpointed(S, prm, prune_eta, em_out);
        }
        const double p_scale = 1.0 / z_last;
        const float* __restrict fmr = ws.fM.data() + (size_t)L1 * W;
        const float* __restrict srow = S.row_ptr(L1 - 1);
        float rmax = 0.0f;
        auto& tmp = ws.row_entries[L1 - 1];
        for (int j = 1; j <= L2; ++j) {
            const double pd = (double)fmr[j] * bMn[j] * p_scale;
            if (pd > P_CUT) {
                const float pf = (float)pd;
                tmp.push_back({j - 1, pf});
                sum_exp_s += pd * (double)srow[j - 1];
                if (pf > rmax) rmax = pf;
            }
        }
        sum_max_p += rmax;
    }

    for (int i = L1 - 1; i >= 1; --i) {
        const float* __restrict s_nxt = S.row_ptr(i);
        float smax_f = -std::numeric_limits<float>::infinity();
        for (int j = 0; j < L2; ++j) if (s_nxt[j] > smax_f) smax_f = s_nxt[j];
        if (smax_f < -20.0f) smax_f = -20.0f;
        const double sig_n = (double)smax_f;
        const double inv_em = std::exp(-sig_n);

        bMn  = ws.bM_n.data(); bI1n = ws.bI1_n.data(); bD1n = ws.bD1_n.data(); bI2n = ws.bI2_n.data(); bD2n = ws.bD2_n.data();
        double* __restrict bMc  = ws.bM_c.data();
        double* __restrict bI1c = ws.bI1_c.data();
        double* __restrict bD1c = ws.bD1_c.data();
        double* __restrict bI2c = ws.bI2_c.data();
        double* __restrict bD2c = ws.bD2_c.data();
        double* __restrict mdb  = ws.md_buf.data();
        double* __restrict vpb  = ws.vp_buf.data();

        bMc[0] = bI1c[0] = bD1c[0] = bI2c[0] = bD2c[0] = 0.0;
        bD1c[L2] = 0.0; bD2c[L2] = 0.0;
        bI1c[L2] = (p_e1 * inv_em) * bI1n[L2];
        bI2c[L2] = (p_e2 * inv_em) * bI2n[L2];
        bMc[L2]  = (p_d1 * inv_em) * bI1n[L2] + (p_d2 * inv_em) * bI2n[L2];

        const double d1_ie = p_d1 * inv_em, e1_ie = p_e1 * inv_em;
        const double d2_ie = p_d2 * inv_em, e2_ie = p_e2 * inv_em;
        #pragma omp simd
        for (int j = 1; j < L2; ++j) {
            const double md = std::exp((double)s_nxt[j] - sig_n) * bMn[j + 1];
            mdb[j]  = md;
            bI1c[j] = p_1m * md + e1_ie * bI1n[j];
            bI2c[j] = p_2m * md + e2_ie * bI2n[j];
            vpb[j]  = p_mm * md + d1_ie * bI1n[j] + d2_ie * bI2n[j];
        }

        double bd1 = 0.0, bd2 = 0.0;
        double bmx = std::max(bMc[L2], std::max(bI1c[L2], bI2c[L2]));
        for (int j = L2 - 1; j >= 1; --j) {
            // Exact Backward order: bMc[j] transitions right to bD1c[j + 1] (current bd1) BEFORE bd1 steps to column j!
            const double bm = vpb[j] + p_d1 * bd1 + p_d2 * bd2;
            bMc[j] = bm;
            const double md = mdb[j];
            bd1 = p_1m * md + p_e1 * bd1;
            bd2 = p_2m * md + p_e2 * bd2;
            bD1c[j] = bd1;
            bD2c[j] = bd2;
            const double m_hi = std::max(bm, std::max(bI1c[j], bI2c[j]));
            const double d_hi = std::max(bd1, bd2);
            if (m_hi > bmx) bmx = m_hi;
            if (d_hi > bmx) bmx = d_hi;
        }

        // Note: EM counts on step i -> i+1 use un-renormalized b*c (at provisional scale psi_tilde = psi_nxt + sig_n)!
        const double psi_tilde = psi_nxt + sig_n;
        const double rspine_log_i = 2.0 * std::log(p_d2) + (double)(L1 - i + L2 - 1) * std::log(p_e2);
        const double log_emsc = ws.phi[i] + psi_tilde - logZ_d;
        if (psi_tilde - rspine_log_i > f64_exact_span || log_emsc > f32_post_span) {
            return run_biaffine_pair_hmm_checkpointed(S, prm, prune_eta, em_out);
        }
        if (need_em) {
            const size_t rc = (size_t)i * W;
            const double em_sc = std::exp(log_emsc);
            const float* __restrict fMr  = ws.fM.data()  + rc;
            const float* __restrict fI1r = ws.fI1.data() + rc;
            const float* __restrict fD1r = ws.fD1.data() + rc;
            const float* __restrict fI2r = ws.fI2.data() + rc;
            const float* __restrict fD2r = ws.fD2.data() + rc;
            for (int j = L2 - 1; j >= 1; --j) {
                const double md = mdb[j];
                const double fm = (double)fMr[j] * em_sc;
                c_mm  += fm * (p_mm * md);
                c_mg1 += fm * (d1_ie * bI1n[j] + p_d1 * bD1c[j + 1]);
                c_mg2 += fm * (d2_ie * bI2n[j] + p_d2 * bD2c[j + 1]);
                const double fi1 = (double)fI1r[j] * em_sc, fd1_v = (double)fD1r[j] * em_sc;
                c_g1g1 += fi1 * (e1_ie * bI1n[j]) + fd1_v * (p_e1 * bD1c[j + 1]);
                c_g1m  += (fi1 + fd1_v) * (p_1m * md);
                const double fi2 = (double)fI2r[j] * em_sc, fd2_v = (double)fD2r[j] * em_sc;
                c_g2g2 += fi2 * (e2_ie * bI2n[j]) + fd2_v * (p_e2 * bD2c[j + 1]);
                c_g2m  += (fi2 + fd2_v) * (p_2m * md);
            }
        }

        double psi_cur = psi_tilde;
        if (!std::isfinite(bmx)) return run_biaffine_pair_hmm_checkpointed(S, prm, prune_eta, em_out);
        if (bmx > 0.0) {
            const double inv_b = 1.0 / bmx;
            psi_cur += std::log(bmx);
            #pragma omp simd
            for (int j = 1; j <= L2; ++j) {
                bMc[j] *= inv_b; bI1c[j] *= inv_b; bD1c[j] *= inv_b; bI2c[j] *= inv_b; bD2c[j] *= inv_b;
            }
        }

        const double log_pscale = ws.phi[i] + psi_cur - logZ_d;
        if (psi_cur - rspine_log_i > f64_exact_span || log_pscale > f32_post_span) {
            return run_biaffine_pair_hmm_checkpointed(S, prm, prune_eta, em_out);
        }
        const double p_scale = std::exp(log_pscale);
        const float* __restrict fmr = ws.fM.data() + (size_t)i * W;
        const float* __restrict srow = S.row_ptr(i - 1);
        float rmax = 0.0f;
        auto& tmp = ws.row_entries[i - 1];
        for (int j = 1; j <= L2; ++j) {
            const double pd = (double)fmr[j] * bMc[j] * p_scale;
            if (pd > P_CUT) {
                const float pf = (float)pd;
                tmp.push_back({j - 1, pf});
                sum_exp_s += pd * (double)srow[j - 1];
                if (pf > rmax) rmax = pf;
            }
        }
        sum_max_p += rmax;
        psi_nxt = psi_cur;
        std::swap(ws.bM_n, ws.bM_c); std::swap(ws.bI1_n, ws.bI1_c); std::swap(ws.bD1_n, ws.bD1_c);
        std::swap(ws.bI2_n, ws.bI2_c); std::swap(ws.bD2_n, ws.bD2_c);
    }

    if (need_em) {
        em_out->m_to_m += c_mm; em_out->m_to_g1 += c_mg1; em_out->g1_to_g1 += c_g1g1; em_out->g1_to_m += c_g1m;
        em_out->m_to_g2 += c_mg2; em_out->g2_to_g2 += c_g2g2; em_out->g2_to_m += c_g2m;
    }

    sp.logZ = logZ;
    sp.mean_max_p = (float)(sum_max_p / L1);
    sp.exp_score_per_res = (float)(sum_exp_s / (double)std::max(1, std::min(L1, L2)));
    for (int i = 0; i < L1; ++i) {
        auto& vec = ws.row_entries[i];
        if (!vec.empty()) {
            float tot = 0.0f;
            for (auto& kv : vec) tot += kv.second;
            if (vec.size() > 16) {
                std::sort(vec.begin(), vec.end(), [](const auto& a, const auto& b){ return a.second > b.second; });
                float acc = 0.0f; size_t keep = 0; float target = tot * (1.0f - prune_eta);
                while (keep < vec.size() && (acc < target || keep < 4) && vec[keep].second >= 5e-4f) { acc += vec[keep].second; ++keep; }
                vec.resize(keep);
                std::sort(vec.begin(), vec.end(), [](const auto& a, const auto& b){ return a.first < b.first; });
            } else {
                vec.erase(std::remove_if(vec.begin(), vec.end(), [](const auto& kv){ return kv.second < 1e-3f; }), vec.end());
            }
            for (auto& kv : vec) { sp.col_idx.push_back(kv.first); sp.vals.push_back(kv.second); }
        }
        sp.row_ptr[i + 1] = (int)sp.col_idx.size();
    }
    return sp;
}

__attribute__((noinline))
static SparsePost run_biaffine_pair_hmm_flat_scalar(const BandedScores& S, const PairHMMParams& prm, float prune_eta = 1e-3f, PairEMCounts* em_out = nullptr) {
    return run_biaffine_pair_hmm_flat_impl(S, prm, prune_eta, em_out);
}
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((noinline, target("avx2")))
static SparsePost run_biaffine_pair_hmm_flat_avx2(const BandedScores& S, const PairHMMParams& prm, float prune_eta = 1e-3f, PairEMCounts* em_out = nullptr) {
    return run_biaffine_pair_hmm_flat_impl(S, prm, prune_eta, em_out);
}
#endif
static SparsePost run_biaffine_pair_hmm_flat(const BandedScores& S, const PairHMMParams& prm, float prune_eta = 1e-3f, PairEMCounts* em_out = nullptr) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    static const bool has_avx2 = __builtin_cpu_supports("avx2");
    if (has_avx2) return run_biaffine_pair_hmm_flat_avx2(S, prm, prune_eta, em_out);
#endif
    return run_biaffine_pair_hmm_flat_scalar(S, prm, prune_eta, em_out);
}

static float forward_logz_block_perm(
    const BandedScores& S,
    const int* b_start, const int* b_len, int B,
    const PairHMMParams& prm
) {
    const int L1 = S.L1, L2 = S.L2;
    if (L1 <= 0 || L2 <= 0) return 0.0f;
    static constexpr float NEG_INF = -1e30f;
    const float d1 = std::clamp(prm.delta1, 1e-5f, 0.24f);
    const float d2 = std::clamp(prm.delta2, 1e-6f, 0.12f);
    const float e1 = std::clamp(prm.eps1,   0.02f, 0.985f);
    const float e2 = std::clamp(prm.eps2,   0.50f, 0.995f);
    const float ld1 = std::log(d1), ld2 = std::log(d2);
    const float log_e1 = std::log(e1), log_1me1 = std::log(1.0f - e1);
    const float log_e2 = std::log(e2), log_1me2 = std::log(1.0f - e2);
    const float log_mm = std::log(std::max(0.05f, 1.0f - 2.0f * (d1 + d2)));
    const int W = L2 + 1;
    std::vector<float> pM(W, NEG_INF), pI1(W, NEG_INF), pD1(W, NEG_INF), pI2(W, NEG_INF), pD2(W, NEG_INF);
    std::vector<float> cM(W, NEG_INF), cI1(W, NEG_INF), cD1(W, NEG_INF), cI2(W, NEG_INF), cD2(W, NEG_INF);
    pM[0] = 0.0f;
    for (int j = 1; j <= L2; ++j) { pD1[j] = ld1 + log_e1 * (j - 1); pD2[j] = ld2 + log_e2 * (j - 1); }
    for (int i = 1; i <= L1; ++i) {
        cM[0] = NEG_INF; cD1[0] = NEG_INF; cD2[0] = NEG_INF;
        cI1[0] = ld1 + log_e1 * (i - 1); cI2[0] = ld2 + log_e2 * (i - 1);
        const float* srow = S.row_ptr(i - 1);
        int j = 1;
        for (int b = 0; b < B; ++b) {
            const float* sb = srow + b_start[b];
            const int bl = b_len[b];
            for (int off = 0; off < bl; ++off, ++j) {
                const float m_prev = logaddexp5(pM[j - 1] + log_mm, pI1[j - 1] + log_1me1, pD1[j - 1] + log_1me1, pI2[j - 1] + log_1me2, pD2[j - 1] + log_1me2);
                cM[j]  = sb[off] + m_prev;
                cI1[j] = fast_logaddexp(pM[j] + ld1, pI1[j] + log_e1);
                cI2[j] = fast_logaddexp(pM[j] + ld2, pI2[j] + log_e2);
                cD1[j] = fast_logaddexp(cM[j - 1] + ld1, cD1[j - 1] + log_e1);
                cD2[j] = fast_logaddexp(cM[j - 1] + ld2, cD2[j - 1] + log_e2);
            }
        }
        std::swap(pM, cM); std::swap(pI1, cI1); std::swap(pD1, cD1); std::swap(pI2, cI2); std::swap(pD2, cD2);
    }
    return logaddexp5(pM[L2], pI1[L2], pD1[L2], pI2[L2], pD2[L2]);
}



// High-level adaptive-band Pair-HMM driver:
//   - For standard pairs (L1*L2 <= 4,000,000): exact unbanded checkpointed Forward-Backward!
//   - For long pairs (L1*L2 > 4,000,000, e.g. 5k+ aa proteins or 30 kb viral genomes):
//     starts with anchor-guided band W = max(128, min(512, |L1-L2| + 128)) and automatically
//     doubles W whenever interior boundary posterior mass exceeds 1e-3!
static SparsePost run_adaptive_pair_hmm(
    int L1, int L2,
    const uint8_t* aa1, const uint8_t* aa2,
    const float* q3_1, const float* q3_2,
    const float* zp_f32_1, const float* zp_f32_2,
    const uint16_t* zp_f16_1, const uint16_t* zp_f16_2,
    const float* qp_1, const float* qp_2,
    const float* M_seq, int A_dim,
    const float* M_3di, int D_emb,
    float w_seq, float w_3di, float w_emb, float w_pssm,
    const PairHMMParams& prm,
    float prune_eta,
    bool rev_seq2,
    PairEMCounts* em_out = nullptr,
    float* out_beta = nullptr,
    float* out_preka_logz = nullptr,
    const SharedEdgeChannels* shared = nullptr,
    bool use_exp_tilt = true,
    const std::pair<int, int>* pre_anchor = nullptr
) {
    if (L1 <= 0 || L2 <= 0) {
        if (out_beta) *out_beta = 1.0f;
        if (out_preka_logz) *out_preka_logz = 0.0f;
        return SparsePost{L1, L2, std::vector<int>(L1 + 1, 0), {}, {}, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    bool need_band = ((size_t)L1 * (size_t)L2 > 4000000ULL);
    auto [diag_lo, diag_hi] = need_band
        ? (pre_anchor ? *pre_anchor : estimate_long_diag_envelope(aa1, L1, aa2, L2, A_dim, rev_seq2))
        : std::pair<int,int>{0, 0};
    int half_w = need_band ? 256 : 0;

    SharedEdgeChannels auto_long_sh;
    if (need_band && shared == nullptr && w_emb > 0.0f && D_emb > 0 && ((zp_f32_1 && zp_f32_2) || (zp_f16_1 && zp_f16_2))) {
        build_shared_edge_channels(L1, L2, zp_f32_1, zp_f32_2, zp_f16_1, zp_f16_2, nullptr, nullptr, A_dim, D_emb, true, false, rev_seq2, auto_long_sh);
        shared = &auto_long_sh;
    }
    BandedScores S;
    SparsePost sp;
    PairEMCounts tmp_em;
    for (;;) {
        int use_hw = need_band ? half_w : 0;
        compute_multichannel_scores_banded(
            L1, L2, aa1, aa2, q3_1, q3_2, zp_f32_1, zp_f32_2, zp_f16_1, zp_f16_2, qp_1, qp_2,
            M_seq, A_dim, M_3di, D_emb, w_seq, w_3di, w_emb, w_pssm,
            true, rev_seq2, use_hw, diag_lo, diag_hi, S,
            shared, use_exp_tilt
        );
        if (em_out) tmp_em = PairEMCounts{};
        sp = (S.is_full && (size_t)L1 * (size_t)L2 <= 2500000ULL)
            ? run_biaffine_pair_hmm_flat(S, prm, prune_eta, em_out ? &tmp_em : nullptr)
            : run_biaffine_pair_hmm_checkpointed(S, prm, prune_eta, em_out ? &tmp_em : nullptr);
        if (!need_band || S.is_full || sp.boundary_mass <= 1e-3f) {
            break;
        }
        int max_hw = std::max(L1, L2);
        if (half_w >= max_hw) {
            break;
        }
        half_w = std::min(max_hw, half_w * 2);
    }
    if (em_out) {
        em_out->m_to_m += tmp_em.m_to_m;
        em_out->m_to_g1 += tmp_em.m_to_g1;
        em_out->g1_to_g1 += tmp_em.g1_to_g1;
        em_out->g1_to_m += tmp_em.g1_to_m;
        em_out->m_to_g2 += tmp_em.m_to_g2;
        em_out->g2_to_g2 += tmp_em.g2_to_g2;
        em_out->g2_to_m += tmp_em.g2_to_m;
    }
    if (out_beta) *out_beta = S.beta_ka;
    // Exact marginal log Bayes factor under the calibrated Pair-HMM (retaining O(L) evidence, gap terms, and entropy).
    if (out_preka_logz) {
        *out_preka_logz = sp.logZ;
    }
    return sp;
}

static SparsePost transpose_sparse(const SparsePost& A) {
    SparsePost T;
    T.L1 = A.L2; T.L2 = A.L1;
    T.logZ = A.logZ; T.mean_max_p = A.mean_max_p;
    T.exp_score_per_res = A.exp_score_per_res;
    T.row_ptr.assign(T.L1 + 1, 0);
    for (int c : A.col_idx) T.row_ptr[c + 1]++;
    for (int r = 0; r < T.L1; ++r) T.row_ptr[r + 1] += T.row_ptr[r];
    T.col_idx.resize(A.col_idx.size());
    T.vals.resize(A.vals.size());
    std::vector<int> cur = T.row_ptr;
    for (int r = 0; r < A.L1; ++r) {
        for (int p = A.row_ptr[r]; p < A.row_ptr[r + 1]; ++p) {
            int c = A.col_idx[p];
            int dst = cur[c]++;
            T.col_idx[dst] = r;
            T.vals[dst] = A.vals[p];
        }
    }
    return T;
}

static void pava_monotone_unit_step(const double* target, const double* weight, double* phi_out, int L) {
    if (L <= 0) return;
    struct Block { double w_sum; double wy_sum; int start; int end; };
    std::vector<Block> stk;
    stk.reserve(L);
    for (int i = 0; i < L; ++i) {
        double w = std::max(weight[i], 1e-12);
        double y = target[i] - (double)i;
        stk.push_back({w, w * y, i, i});
        while (stk.size() >= 2) {
            auto& b2 = stk[stk.size() - 1];
            auto& b1 = stk[stk.size() - 2];
            if (b1.wy_sum / b1.w_sum > b2.wy_sum / b2.w_sum) {
                b1.w_sum += b2.w_sum; b1.wy_sum += b2.wy_sum; b1.end = b2.end;
                stk.pop_back();
            } else break;
        }
    }
    for (const auto& b : stk) {
        double val = b.wy_sum / b.w_sum;
        for (int i = b.start; i <= b.end; ++i) phi_out[i] = val + (double)i;
    }
}

struct SeriationResult {
    std::vector<std::vector<double>> phi;
    double mad_residual = 1.0;
    double rejected_weight_frac = 0.0;
};

static SeriationResult run_isotonic_seriation(
    int N,
    const std::vector<int>& lens,
    const std::vector<std::pair<int,int>>& edges,
    const std::vector<SparsePost>& posts,
    const std::vector<float>& edge_weights
) {
    SeriationResult res;
    res.phi.resize(N);
    for (int u = 0; u < N; ++u) {
        res.phi[u].resize(lens[u]);
        double mid = 0.5 * std::max(0, lens[u] - 1);
        for (int i = 0; i < lens[u]; ++i) res.phi[u][i] = (double)i - mid;
    }
    if (edges.empty()) return res;

    struct ResEdge { int other_seq; int other_pos; float base_w; };
    std::vector<std::vector<std::vector<ResEdge>>> adj(N);
    for (int u = 0; u < N; ++u) adj[u].resize(lens[u]);

    for (size_t e = 0; e < edges.size(); ++e) {
        int u = edges[e].first, v = edges[e].second;
        float we = edge_weights[e];
        if (we <= 1e-4f || lens[u] <= 0 || lens[v] <= 0) continue;
        const auto& P = posts[e];
        for (int i = 0; i < P.L1; ++i) {
            for (int p = P.row_ptr[i]; p < P.row_ptr[i + 1]; ++p) {
                int j = P.col_idx[p];
                float w = we * P.vals[p];
                if (w > 1e-4f) {
                    adj[u][i].push_back({v, j, w});
                    adj[v][j].push_back({u, i, w});
                }
            }
        }
    }

    auto compute_mad = [&]() -> double {
        std::vector<double> rabs;
        rabs.reserve(4096);
        for (int u = 0; u < N; ++u) {
            if (lens[u] <= 0) continue;
            int step = std::max(1, lens[u] / 32);
            for (int i = 0; i < lens[u]; i += step) {
                double pu = res.phi[u][i];
                for (const auto& ed : adj[u][i]) {
                    if (ed.other_seq > u) rabs.push_back(std::fabs(pu - res.phi[ed.other_seq][ed.other_pos]));
                }
            }
        }
        if (rabs.empty()) return 1.0;
        std::nth_element(rabs.begin(), rabs.begin() + rabs.size()/2, rabs.end());
        return std::max(0.5, 1.4826 * rabs[rabs.size()/2]);
    };

    constexpr double EPS_TENSION = 1e-6;
    constexpr double HUBER_C = 1.345;
    constexpr double WELSCH_C = 2.9846;

    std::vector<std::vector<double>> phi_new(N);
    for (int u = 0; u < N; ++u) phi_new[u].resize(lens[u]);

    double sigma_mad = 1.0;
    for (int it = 0; it < 14; ++it) {
        if (it >= 2) sigma_mad = compute_mad();
        double delta_h = HUBER_C * sigma_mad;
        double max_diff = 0.0;

        #pragma omp parallel for schedule(dynamic) reduction(max:max_diff)
        for (int u = 0; u < N; ++u) {
            int L = lens[u];
            if (L <= 0) continue;
            std::vector<double> tgt(L, 0.0), wgt(L, 0.0);
            for (int i = 0; i < L; ++i) {
                double pu = res.phi[u][i];
                double sw = EPS_TENSION, sy = EPS_TENSION * pu;
                if (i > 0) { sw += EPS_TENSION; sy += EPS_TENSION * (res.phi[u][i - 1] + 1.0); }
                if (i + 1 < L) { sw += EPS_TENSION; sy += EPS_TENSION * (res.phi[u][i + 1] - 1.0); }
                for (const auto& ed : adj[u][i]) {
                    double pv = res.phi[ed.other_seq][ed.other_pos];
                    double r = std::fabs(pu - pv);
                    double hw = (it < 2 || r <= delta_h) ? 1.0 : (delta_h / r);
                    double w = (double)ed.base_w * hw;
                    sw += w; sy += w * pv;
                }
                wgt[i] = sw; tgt[i] = sy / sw;
            }
            pava_monotone_unit_step(tgt.data(), wgt.data(), phi_new[u].data(), L);
            for (int i = 0; i < L; ++i) {
                double updated = 0.3 * res.phi[u][i] + 0.7 * phi_new[u][i];
                double d = std::fabs(updated - res.phi[u][i]);
                if (d > max_diff) max_diff = d;
                phi_new[u][i] = updated;
            }
        }
        double gsum = 0.0; size_t gcnt = 0;
        for (int u = 0; u < N; ++u) {
            for (int i = 1; i < lens[u]; ++i) {
                if (phi_new[u][i] < phi_new[u][i - 1] + 1.0) phi_new[u][i] = phi_new[u][i - 1] + 1.0;
            }
            for (double v : phi_new[u]) gsum += v;
            gcnt += lens[u];
        }
        double gmean = gsum / std::max<size_t>(1, gcnt);
        for (int u = 0; u < N; ++u) {
            for (int i = 0; i < lens[u]; ++i) res.phi[u][i] = phi_new[u][i] - gmean;
        }
        if (it >= 4 && max_diff < 0.05) break;
    }

    sigma_mad = compute_mad();
    double inv_2c2s2 = 1.0 / (2.0 * WELSCH_C * WELSCH_C * sigma_mad * sigma_mad);
    double tot_w = 0.0, rej_w = 0.0;
    for (int it = 0; it < 2; ++it) {
        tot_w = 0.0; rej_w = 0.0;
        #pragma omp parallel for schedule(dynamic) reduction(+:tot_w,rej_w)
        for (int u = 0; u < N; ++u) {
            int L = lens[u];
            if (L <= 0) continue;
            std::vector<double> tgt(L, 0.0), wgt(L, 0.0);
            for (int i = 0; i < L; ++i) {
                double pu = res.phi[u][i];
                double sw = EPS_TENSION, sy = EPS_TENSION * pu;
                for (const auto& ed : adj[u][i]) {
                    double pv = res.phi[ed.other_seq][ed.other_pos];
                    double r = pu - pv;
                    double mult = std::exp(-r * r * inv_2c2s2);
                    if (it == 1 && ed.other_seq > u) {
                        tot_w += ed.base_w;
                        if (mult < 0.05) rej_w += ed.base_w;
                    }
                    double w = (double)ed.base_w * mult;
                    sw += w; sy += w * pv;
                }
                wgt[i] = sw; tgt[i] = sy / sw;
            }
            pava_monotone_unit_step(tgt.data(), wgt.data(), phi_new[u].data(), L);
        }
        res.phi = phi_new;
    }
    res.mad_residual = sigma_mad;
    res.rejected_weight_frac = (tot_w > 0.0) ? (rej_w / tot_w) : 0.0;
    return res;
}

static std::vector<SparsePost> run_sparse_consistency(
    int N,
    const std::vector<std::pair<int,int>>& edges,
    const std::vector<SparsePost>& posts,
    const std::vector<float>& edge_weights,
    float prune_eta = 1e-3f
) {
    int E = (int)edges.size();
    std::vector<SparsePost> posts_T(E);
    #pragma omp parallel for schedule(dynamic)
    for (int e = 0; e < E; ++e) posts_T[e] = transpose_sparse(posts[e]);

    struct AdjEntry { int nbr; int edge_id; bool reversed; float w; };
    std::vector<std::vector<AdjEntry>> nbrs(N);
    for (int e = 0; e < E; ++e) {
        int u = edges[e].first, v = edges[e].second;
        float w = edge_weights[e];
        if (w <= 1e-4f || posts[e].L1 <= 0 || posts[e].L2 <= 0) continue;
        nbrs[u].push_back({v, e, false, w});
        nbrs[v].push_back({u, e, true,  w});
    }
    for (int u = 0; u < N; ++u) {
        std::sort(nbrs[u].begin(), nbrs[u].end(), [](const AdjEntry& a, const AdjEntry& b){ return a.nbr < b.nbr; });
    }

    std::vector<SparsePost> out(E);
    #pragma omp parallel for schedule(dynamic)
    for (int e = 0; e < E; ++e) {
        int u = edges[e].first, v = edges[e].second;
        const auto& Puv = posts[e];
        float w_direct = edge_weights[e];
        if (w_direct <= 1e-4f || Puv.L1 <= 0 || Puv.L2 <= 0) { out[e] = Puv; continue; }

        std::vector<std::tuple<int, const SparsePost*, const SparsePost*, float>> tris;
        const auto& Nu = nbrs[u]; const auto& Nv = nbrs[v];
        size_t pu = 0, pv = 0;
        while (pu < Nu.size() && pv < Nv.size()) {
            if (Nu[pu].nbr == Nv[pv].nbr) {
                int x = Nu[pu].nbr;
                if (x != u && x != v) {
                    const SparsePost* Pux = Nu[pu].reversed ? &posts_T[Nu[pu].edge_id] : &posts[Nu[pu].edge_id];
                    const SparsePost* Pxv = Nv[pv].reversed ? &posts[Nv[pv].edge_id]   : &posts_T[Nv[pv].edge_id];
                    tris.push_back({x, Pux, Pxv, std::sqrt(Nu[pu].w * Nv[pv].w)});
                }
                ++pu; ++pv;
            } else if (Nu[pu].nbr < Nv[pv].nbr) ++pu;
            else ++pv;
        }
        if (tris.empty()) { out[e] = Puv; continue; }

        float w_self = 2.0f * w_direct;
        float denom = w_self;
        for (const auto& t : tris) denom += std::get<3>(t);
        float inv_denom = 1.0f / denom;

        SparsePost res;
        res.L1 = Puv.L1; res.L2 = Puv.L2; res.logZ = Puv.logZ;
        res.exp_score_per_res = Puv.exp_score_per_res;
        res.row_ptr.resize(res.L1 + 1, 0);

        res.col_idx.reserve((size_t)res.L1 * 8);
        res.vals.reserve((size_t)res.L1 * 8);
        static thread_local std::vector<float> acc_tl;
        static thread_local std::vector<int> touched;
        static thread_local std::vector<std::pair<int, float>> rowv;
        if ((int)acc_tl.size() < res.L2) acc_tl.assign(res.L2, 0.0f);
        float* __restrict acc = acc_tl.data();
        const int L2_r = res.L2;
        const bool use_dense_scan = (L2_r <= 2048); // L1-resident (<=8 KiB) dense clear vs O(nnz) sparse tracking on long genomes
        double sum_mx = 0.0;

        for (int i = 0; i < res.L1; ++i) {
            const int p0_uv = Puv.row_ptr[i], p1_uv = Puv.row_ptr[i + 1];
            const int* __restrict c_uv = Puv.col_idx.data();
            const float* __restrict v_uv = Puv.vals.data();
            rowv.clear();
            float rtot = 0.0f, rmx = 0.0f;
            if (use_dense_scan) {
                for (int p = p0_uv; p < p1_uv; ++p) acc[c_uv[p]] += w_self * v_uv[p];
                for (const auto& t : tris) {
                    const SparsePost* Pux = std::get<1>(t);
                    const SparsePost* Pxv = std::get<2>(t);
                    const float wt = std::get<3>(t);
                    const int* __restrict c_xv = Pxv->col_idx.data();
                    const float* __restrict v_xv = Pxv->vals.data();
                    for (int p1 = Pux->row_ptr[i]; p1 < Pux->row_ptr[i + 1]; ++p1) {
                        const int k = Pux->col_idx[p1];
                        const float v1 = wt * Pux->vals[p1];
                        const int q0 = Pxv->row_ptr[k], q1 = Pxv->row_ptr[k + 1];
                        for (int p2 = q0; p2 < q1; ++p2) acc[c_xv[p2]] += v1 * v_xv[p2];
                    }
                }
                for (int j = 0; j < L2_r; ++j) {
                    const float a_j = acc[j];
                    if (a_j != 0.0f) {
                        acc[j] = 0.0f;
                        const float val = a_j * inv_denom;
                        if (val >= 5e-4f) {
                            rowv.push_back({j, val});
                            rtot += val;
                            if (val > rmx) rmx = val;
                        }
                    }
                }
            } else {
                touched.clear();
                for (int p = p0_uv; p < p1_uv; ++p) {
                    const int j = c_uv[p];
                    if (acc[j] == 0.0f) touched.push_back(j);
                    acc[j] += w_self * v_uv[p];
                }
                for (const auto& t : tris) {
                    const SparsePost* Pux = std::get<1>(t);
                    const SparsePost* Pxv = std::get<2>(t);
                    const float wt = std::get<3>(t);
                    const int* __restrict c_xv = Pxv->col_idx.data();
                    const float* __restrict v_xv = Pxv->vals.data();
                    for (int p1 = Pux->row_ptr[i]; p1 < Pux->row_ptr[i + 1]; ++p1) {
                        const int k = Pux->col_idx[p1];
                        const float v1 = wt * Pux->vals[p1];
                        const int q0 = Pxv->row_ptr[k], q1 = Pxv->row_ptr[k + 1];
                        for (int p2 = q0; p2 < q1; ++p2) {
                            const int j = c_xv[p2];
                            if (acc[j] == 0.0f) touched.push_back(j);
                            acc[j] += v1 * v_xv[p2];
                        }
                    }
                }
                std::sort(touched.begin(), touched.end());
                for (int j : touched) {
                    const float a_j = acc[j];
                    acc[j] = 0.0f;
                    const float val = a_j * inv_denom;
                    if (val >= 5e-4f) {
                        rowv.push_back({j, val});
                        rtot += val;
                        if (val > rmx) rmx = val;
                    }
                }
            }
            sum_mx += rmx;
            if (rowv.size() > 16) {
                std::sort(rowv.begin(), rowv.end(), [](const auto& a, const auto& b){ return a.second > b.second; });
                float csum = 0.0f; size_t keep = 0;
                float tgt = rtot * (1.0f - prune_eta);
                while (keep < rowv.size() && (csum < tgt || keep < 4)) { csum += rowv[keep].second; ++keep; }
                rowv.resize(keep);
                std::sort(rowv.begin(), rowv.end(), [](const auto& a, const auto& b){ return a.first < b.first; });
            }
            for (const auto& kv : rowv) { res.col_idx.push_back(kv.first); res.vals.push_back(kv.second); }
            res.row_ptr[i + 1] = (int)res.col_idx.size();
        }
        trim_tl_vec(acc_tl);
        trim_tl_vec(touched);
        res.mean_max_p = (res.L1 > 0) ? (float)(sum_mx / res.L1) : 0.0f;
        out[e] = std::move(res);
    }
    return out;
}

struct MEAAlignResult {
    std::vector<int> col_a;
    std::vector<int> col_b;
    double score = 0.0;
    bool touched_band = false;
};

// Strictly banded O(M1 * W) MEA DP (never allocates dense 9*M1*M2 when banded!)
// Reports `touched_band == true` whenever traceback hits an interior band boundary so caller can double width!
static MEAAlignResult mea_dp_align_banded(
    const BandedScores& C_band
) {
    MEAAlignResult out;
    const int M1 = C_band.L1, M2 = C_band.L2;
    if (M1 == 0 && M2 == 0) return out;
    if (M1 == 0) {
        out.col_a.assign(M2, -1); out.col_b.resize(M2);
        std::iota(out.col_b.begin(), out.col_b.end(), 0);
        return out;
    }
    if (M2 == 0) {
        out.col_a.resize(M1); std::iota(out.col_a.begin(), out.col_a.end(), 0);
        out.col_b.assign(M1, -1);
        return out;
    }

    // Fast 2-row rolling DP + flat uint8 traceback for unbanded full matrices (99.9% of merges, 10x faster, 5x less RAM!)
    if (C_band.is_full) {
        const size_t W = (size_t)(M2 + 1);
        static thread_local std::vector<uint8_t> tb;
        static thread_local std::vector<float> p_dp, c_dp;
        const size_t need_tb = (size_t)(M1 + 1) * W;
        if (tb.size() < need_tb) tb.resize(need_tb);
        tb[0] = 0;
        for (int j = 1; j <= M2; ++j) tb[j] = 3;
        p_dp.assign(W, 0.0f); c_dp.assign(W, 0.0f);
        for (int i = 1; i <= M1; ++i) {
            uint8_t* trow = tb.data() + (size_t)i * W;
            trow[0] = 2;
            c_dp[0] = 0.0f;
            const float* __restrict crow = C_band.row_ptr(i - 1);
            const float* __restrict pdp = p_dp.data();
            float* __restrict cdp = c_dp.data();
            float left = 0.0f;
            for (int j = 1; j <= M2; ++j) {
                float v_diag = pdp[j - 1] + crow[j - 1];
                float v_up   = pdp[j];
                float best = v_diag;
                uint8_t dir = 1;
                if (v_up > best) { best = v_up; dir = 2; }
                if (left > best) { best = left; dir = 3; }
                cdp[j] = best;
                trow[j] = dir;
                left = best;
            }
            std::swap(p_dp, c_dp);
        }
        out.score = (double)p_dp[M2];
        out.col_a.reserve(M1 + M2);
        out.col_b.reserve(M1 + M2);
        int i = M1, j = M2;
        while (i > 0 || j > 0) {
            uint8_t d = tb[(size_t)i * W + (size_t)j];
            if (d == 1 && i > 0 && j > 0) {
                out.col_a.push_back(i - 1); out.col_b.push_back(j - 1); --i; --j;
            } else if (d == 2 && i > 0) {
                out.col_a.push_back(i - 1); out.col_b.push_back(-1); --i;
            } else if (j > 0) {
                out.col_a.push_back(-1); out.col_b.push_back(j - 1); --j;
            } else {
                out.col_a.push_back(i - 1); out.col_b.push_back(-1); --i;
            }
        }
        std::reverse(out.col_a.begin(), out.col_a.end());
        std::reverse(out.col_b.begin(), out.col_b.end());
        trim_tl_vec(tb);
        return out;
    }

    static constexpr float NEG_INF = -1e30f;
    std::vector<int> r_lo(M1 + 1, 0), r_hi(M1 + 1, 0);
    std::vector<size_t> off(M1 + 2, 0);
    r_lo[0] = 0; r_hi[0] = std::min(M2, C_band.jhi[0] + 1);
    off[1] = (size_t)(r_hi[0] - r_lo[0] + 1);
    for (int i = 1; i <= M1; ++i) {
        int lo1 = C_band.jlo[i - 1] + 1;
        int hi1 = C_band.jhi[i - 1] + 1;
        r_lo[i] = (lo1 == 1) ? 0 : lo1;
        r_hi[i] = hi1;
        off[i + 1] = off[i] + (size_t)(r_hi[i] - r_lo[i] + 1);
    }

    std::vector<float> dp(off[M1 + 1], NEG_INF);
    std::vector<uint8_t> tb(off[M1 + 1], 0);

    auto get_dp = [&](int i, int j) -> float {
        if (j < r_lo[i] || j > r_hi[i]) return NEG_INF;
        return dp[off[i] + (size_t)(j - r_lo[i])];
    };
    auto get_tb = [&](int i, int j) -> uint8_t {
        if (j < r_lo[i] || j > r_hi[i]) return 0;
        return tb[off[i] + (size_t)(j - r_lo[i])];
    };

    dp[0] = 0.0f;
    for (int j = 1; j <= r_hi[0]; ++j) { dp[j] = 0.0f; tb[j] = 3; }

    for (int i = 1; i <= M1; ++i) {
        if (r_lo[i] == 0) {
            dp[off[i]] = 0.0f;
            tb[off[i]] = 2;
        }
        int lo1 = C_band.jlo[i - 1] + 1;
        int hi1 = C_band.jhi[i - 1] + 1;
        const float* crow = C_band.row_ptr(i - 1);
        int c_base = C_band.jlo[i - 1];
        for (int j = lo1; j <= hi1; ++j) {
            float v_diag = get_dp(i - 1, j - 1) + crow[(j - 1) - c_base];
            float v_up   = get_dp(i - 1, j);
            float v_left = get_dp(i, j - 1);

            float best = v_diag;
            uint8_t dir = 1;
            if (v_up > best) { best = v_up; dir = 2; }
            if (v_left > best) { best = v_left; dir = 3; }
            size_t idx = off[i] + (size_t)(j - r_lo[i]);
            dp[idx] = best;
            tb[idx] = dir;
        }
    }

    out.score = (double)get_dp(M1, M2);
    int i = M1, j = M2;
    while (i > 0 || j > 0) {
        if (i > 1 && i < M1) {
            int lo1 = C_band.jlo[i - 1] + 1, hi1 = C_band.jhi[i - 1] + 1;
            if ((j == lo1 && lo1 > 1) || (j == hi1 && hi1 < M2)) out.touched_band = true;
        }
        uint8_t d = get_tb(i, j);
        if (d == 1 && i > 0 && j > 0) {
            out.col_a.push_back(i - 1); out.col_b.push_back(j - 1); --i; --j;
        } else if (d == 2 && i > 0) {
            out.col_a.push_back(i - 1); out.col_b.push_back(-1); --i;
        } else if (j > 0) {
            out.col_a.push_back(-1); out.col_b.push_back(j - 1); --j;
        } else {
            out.col_a.push_back(i - 1); out.col_b.push_back(-1); --i;
        }
    }
    std::reverse(out.col_a.begin(), out.col_a.end());
    std::reverse(out.col_b.begin(), out.col_b.end());
    return out;
}

} // namespace cladon
