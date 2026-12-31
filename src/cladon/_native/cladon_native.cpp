#if defined(__unix__) || defined(__APPLE__)
#include <sys/stat.h>
#endif
#include <chrono>
#include "cladon_phylo_core.hpp"
#include "cladon_tree_search.hpp"
#include "cladon_multichannel_pathml.hpp"
// The GPU library (CLADON_CUDA) holds the trees only; alignment and the encoders are in the main one.
#ifndef CLADON_CUDA
#include "cladon_encoder.hpp"
#include "cladon_msa_core.hpp"
#include "cladon_unified_msa.hpp"
#include "cladon_esm35_cpu.hpp"
#include "cladon_esm35_cuda_host.hpp"
#endif
#include <atomic>
#include <mutex>
#include <memory>
#include <cstring>
#include <functional>

using namespace cladon;

struct LastPhyloResult {
    std::string newick;
    double loglik = 0.0;
    double c_hac = 1.0;
    double gamma_alpha = 1.0;
    double mu_indel = 0.05;
    int n_nni = 0;
    int n_spr = 0;
    int used_c20 = 0;
    int used_indel = 0;
    int best_model_idx = 0;
    int used_pathml = 0;
    int used_R = 4;
};
static thread_local LastPhyloResult g_last_phylo;

static thread_local std::string g_ret_str;

#ifndef CLADON_CUDA
static std::mutex g_enc_mtx;
static CladonHybridEncoder g_encoder;
static std::string g_loaded_path;

struct LastMSAResult {
    int N = 0;
    int M = 0;
    std::vector<int32_t> aln_pos;
    std::vector<float> col_gamma;
    cladon::rna_struct::ConsensusStructure structure; // RNA only
    float em_delta1 = 0, em_eps1 = 0, em_delta2 = 0, em_eps2 = 0;
    float mean_beta_ka = 1.0f;
    float rejected_rearr_frac = 0.0f;
};
static thread_local LastMSAResult g_last_msa;

static void compute_M_ratio(const CTMCEigen& ctmc, double t, std::vector<float>& M_out) {
    int S = ctmc.S;
    std::vector<double> P((size_t)S * S);
    ctmc.transition_P(t, P.data());
    M_out.resize((size_t)S * S);
    for (int i = 0; i < S; ++i) {
        for (int j = 0; j < S; ++j) {
            M_out[(size_t)i * S + j] = (float)(P[(size_t)i * S + j] / std::max(ctmc.pi[j], 1e-12));
        }
    }
}

#endif

extern "C" {

#ifndef CLADON_CUDA
int cladon_load_encoder(const char* path) {
    std::lock_guard<std::mutex> lk(g_enc_mtx);
    std::string p(path);
    if (g_encoder.loaded && g_loaded_path == p) return 0;
    if (!g_encoder.load(p)) return -1;
    g_loaded_path = p;
    return 0;
}

// 64-bit offsets batch encoder
int cladon_encode_batch(
    int N,
    const int64_t* offsets,
    const uint8_t* aa_flat,
    float* out_q3di,
    float* out_zperp,
    float* out_qpssm
) {
    if (!g_encoder.loaded) return -1;
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic)
#endif
    for (int u = 0; u < N; ++u) {
        int64_t st = offsets[u];
        int L = (int)(offsets[u + 1] - st);
        if (L <= 0) continue;
        g_encoder.encode_one(
            aa_flat + st, L,
            out_q3di  + (size_t)st * 20,
            out_zperp + (size_t)st * 32,
            out_qpssm ? (out_qpssm + (size_t)st * 20) : nullptr
        );
    }
    return 0;
}

// Orientation-preserving forward column-block permutation homology null test (zero encoder re-encoding!).
// Trims protein pLM terminal residues, computes the
// Karlin-Altschul calibrated log-likelihood-ratio matrix once per pair (for L1*L2 <= 4M), and evaluates
// gap-aware Pair-HMM logZ under forward B=5 column-block permutations.
//   mode == 0 (small N = 1..7): joint sequential Phipson-Smyth permutation test over all 119 non-identity
//     permutations of B=5 blocks, stopping early once n_ge >= 1 && k_eval >= min_k (16 full, 4 long).
//     Writes out_stats4 = [p_val, z_val, null_mu, null_sd].
//   mode == 1 (N >= 8): paired test comparing logZ(u_k, v_k) against the mean of 4 deterministic forward
//     B=5 derangements for each pair k. Writes out_real[k] and out_null[k].

// Exact Shannon-information CTMC quadrature nodes: invert normalized mutual information
//   rho(t) = I(t) / H(pi) = (sum_{a,b} pi_a P_{ab}(t) log(P_{ab}(t) / pi_b)) / (-sum_a pi_a log pi_a)
// at universal 1- and 2-e-folding retention (e^-1, e^-2) directly from the CTMC eigensystem (ZERO alphabet switch!).
static inline void ctmc_mi_quadrature_nodes(
    int A_dim, const double* pi, const double* evals, const double* U, const double* Uinv,
    double& t_near_out, double& t_far_out
) {
    double H = 0.0;
    for (int a = 0; a < A_dim; ++a) if (pi[a] > 1e-15) H -= pi[a] * std::log(pi[a]);
    if (H <= 1e-12) { t_near_out = 0.5; t_far_out = 1.5; return; }
    std::vector<double> ex(A_dim);
    auto eval_rho = [&](double t) -> double {
        for (int k = 0; k < A_dim; ++k) ex[k] = std::exp(evals[k] * t);
        double I = 0.0;
        for (int a = 0; a < A_dim; ++a) {
            double pa = pi[a];
            if (pa <= 1e-15) continue;
            for (int b = 0; b < A_dim; ++b) {
                double pb = pi[b];
                if (pb <= 1e-15) continue;
                double pab = 0.0;
                for (int k = 0; k < A_dim; ++k) pab += U[a * A_dim + k] * ex[k] * Uinv[k * A_dim + b];
                if (pab > 1e-15) I += pa * pab * std::log(pab / pb);
            }
        }
        return I / H;
    };
    auto inv_rho = [&](double target) -> double {
        double lo = 1e-4, hi = 20.0;
        for (int it = 0; it < 36; ++it) {
            double mid = 0.5 * (lo + hi);
            if (eval_rho(mid) > target) lo = mid; else hi = mid;
        }
        return 0.5 * (lo + hi);
    };
    t_near_out = inv_rho(std::exp(-1.0));
    t_far_out  = inv_rho(std::exp(-2.0));
}

// Unified Orientation-Preserving Product-Group S_6^K Homology Calibration (Zero Re-Encoding, Zero Moment-Matching):
//   - Per-sequence 1D degree-3 Legendre log-probability detrending on q3 and qp (eliminates N->C encoder positional
//     drift with zero re-encoding, zero diagonal H1 leakage, and exact struct_3di parity).
//   - Off-diagonal (bu != bv) Karlin-Altschul lambda calibration on a deterministic <=128x128 stride grid.
//   - Unified banded Pair-HMM forward logZ (half-width H = 256) with identical zero-frameshift phase-matched
//     domain-seam reset (sn = sf = 0, M->M uses l_d2) across the 5 block boundaries of v for both identity and
//     every permutation (un-cut u, lossless bit-exact score-matrix cache when L1*L2 <= 4M, zero 4M discontinuity).
//   - Exact finite product-group G = S_6^K exchangeability: R = clamp(199 / K, 15, 199) stratified distinct
//     non-identity S_6 permutations per pair (+ identity at slot 0), yielding exact p = (1 + exceed) / (1 + N_MC)
//     across all K >= 1 with zero k=3->4 cliff and analytical H0 mean/sd strictly over non-identity slots 1..R.
namespace {

static void detrend_1d_prob(const float* in, float* out, int L, int C = 20) {
    if (!in || L <= 0) return;
    if (L < 6) { std::copy_n(in, (size_t)L * C, out); return; }
    std::vector<double> b0(L, 1.0), b1(L), b2(L), b3(L);
    for (int i = 0; i < L; ++i) {
        double x = 2.0 * (double)i / (double)(L - 1) - 1.0;
        b1[i] = x;
        b2[i] = 0.5 * (3.0 * x * x - 1.0);
        b3[i] = 0.5 * (5.0 * x * x * x - 3.0 * x);
    }
    auto orth = [&](std::vector<double>& v, const std::vector<double>& u) {
        double dot = 0.0, uu = 0.0;
        for (int i = 0; i < L; ++i) { dot += v[i] * u[i]; uu += u[i] * u[i]; }
        if (uu > 1e-18) { double a = dot / uu; for (int i = 0; i < L; ++i) v[i] -= a * u[i]; }
    };
    auto norm = [&](std::vector<double>& v) {
        double s = 0.0; for (int i = 0; i < L; ++i) s += v[i] * v[i];
        s = std::sqrt(std::max(1e-18, s));
        for (int i = 0; i < L; ++i) v[i] /= s;
    };
    norm(b0);
    orth(b1, b0); norm(b1);
    orth(b2, b0); orth(b2, b1); norm(b2);
    orth(b3, b0); orth(b3, b1); orth(b3, b2); norm(b3);
    std::vector<double> lq((size_t)L * C);
    double c1[20]{}, c2[20]{}, c3[20]{};
    for (int i = 0; i < L; ++i) {
        const float* row = in + (size_t)i * C;
        double* lrow = lq.data() + (size_t)i * C;
        for (int c = 0; c < C; ++c) {
            double v = std::log((double)std::max(row[c], 1e-7f));
            lrow[c] = v;
            c1[c] += b1[i] * v; c2[c] += b2[i] * v; c3[c] += b3[i] * v;
        }
    }
    for (int i = 0; i < L; ++i) {
        const double* lrow = lq.data() + (size_t)i * C;
        float* orow = out + (size_t)i * C;
        double mx = -1e300, tmp[20];
        for (int c = 0; c < C; ++c) {
            double v = lrow[c] - (b1[i] * c1[c] + b2[i] * c2[c] + b3[i] * c3[c]);
            tmp[c] = v; if (v > mx) mx = v;
        }
        double sum = 0.0;
        for (int c = 0; c < C; ++c) { tmp[c] = std::exp(tmp[c] - mx); sum += tmp[c]; }
        double inv = 1.0 / std::max(1e-300, sum);
        for (int c = 0; c < C; ++c) orow[c] = (float)(tmp[c] * inv);
    }
}

struct HomologyPairScorer {
    static constexpr int H_BAND = 256;
    static constexpr int B_BLOCKS = 6;
    int L1 = 0, L2 = 0, A_dim = 20;
    bool use_3di = false, use_pssm = false, cache_S = false;
    const uint8_t *aa1 = nullptr, *aa2 = nullptr;
    const float *q3_1 = nullptr, *qp_1 = nullptr;
    float w_seq = 1.0f, w_3di = 1.0f, w_pssm = 1.0f;
    float l_d1 = 0.0f, l_e1 = 0.0f, l_d2 = 0.0f, l_e2 = 0.0f, l_mm = 0.0f, l_gm1 = 0.0f, l_gm2 = 0.0f;
    float lam_n = 1.0f, lam_f = 1.0f;
    std::vector<float> lMs_n, lMs_f, V3n, V3f, Vp, Sn_c, Sf_c;

    inline void cell_scores_raw(int i, int j, float& sn, float& sf) const {
        const uint8_t ai = aa1[i], bj = aa2[j];
        sn = (ai < A_dim && bj < A_dim) ? lMs_n[(size_t)ai * A_dim + bj] : 0.0f;
        sf = (ai < A_dim && bj < A_dim) ? lMs_f[(size_t)ai * A_dim + bj] : 0.0f;
        if (use_3di) {
            const float* q3i = q3_1 + (size_t)i * 20;
            const float* vn = V3n.data() + (size_t)j * 20;
            const float* vf = V3f.data() + (size_t)j * 20;
            float dn = 0.0f, df = 0.0f;
            for (int c = 0; c < 20; ++c) { dn += q3i[c] * vn[c]; df += q3i[c] * vf[c]; }
            sn += w_3di * std::log(std::max(dn, 1e-12f));
            sf += w_3di * std::log(std::max(df, 1e-12f));
        }
        if (use_pssm) {
            const float* qpi = qp_1 + (size_t)i * 20;
            const float* qpj = Vp.data() + (size_t)j * 20;
            float dp = 0.0f;
            for (int c = 0; c < 20; ++c) dp += qpi[c] * qpj[c];
            float lp = w_pssm * std::log(std::max(dp, 1e-12f));
            sn += lp; sf += lp;
        }
    }

    void init(
        int l1, int l2, const uint8_t* a1, const uint8_t* a2,
        const float* q31, const float* q32, const float* qp1, const float* qp2,
        int adim, const float* Mn, const float* Mf, const float* M3n, const float* M3f,
        float ws, float w3, float wp, const PairHMMParams& prm,
        bool force_stream = false
    ) {
        L1 = l1; L2 = l2; A_dim = adim; aa1 = a1; aa2 = a2; q3_1 = q31; qp_1 = qp1;
        w_seq = ws; w_3di = w3; w_pssm = wp;
        use_3di = (w3 > 0.0f && q31 && q32 && M3n && M3f);
        use_pssm = (wp > 0.0f && qp1 && qp2 && adim == 20);
        const float d1 = std::clamp(prm.delta1, 1e-5f, 0.24f);
        const float d2 = std::clamp(prm.delta2, 1e-6f, 0.12f);
        const float e1 = std::clamp(prm.eps1,   0.02f, 0.985f);
        const float e2 = std::clamp(prm.eps2,   0.50f, 0.995f);
        l_d1 = std::log(d1); l_e1 = std::log(e1);
        l_d2 = std::log(d2); l_e2 = std::log(e2);
        l_mm = std::log(std::max(0.05f, 1.0f - 2.0f * (d1 + d2)));
        l_gm1 = std::log(std::max(0.01f, 1.0f - e1));
        l_gm2 = std::log(std::max(0.01f, 1.0f - e2));
        lMs_n.resize((size_t)adim * adim); lMs_f.resize((size_t)adim * adim);
        for (int k = 0; k < adim * adim; ++k) {
            lMs_n[k] = ws * std::log(std::max(Mn[k], 1e-12f));
            lMs_f[k] = ws * std::log(std::max(Mf[k], 1e-12f));
        }
        if (use_3di) {
            V3n.resize((size_t)L2 * 20); V3f.resize((size_t)L2 * 20);
            for (int j = 0; j < L2; ++j) {
                const float* qj = q32 + (size_t)j * 20;
                float *vn = V3n.data() + (size_t)j * 20, *vf = V3f.data() + (size_t)j * 20;
                for (int r = 0; r < 20; ++r) {
                    const float *rn = M3n + r * 20, *rf = M3f + r * 20;
                    float sn = 0.0f, sf = 0.0f;
                    for (int c = 0; c < 20; ++c) { sn += rn[c] * qj[c]; sf += rf[c] * qj[c]; }
                    vn[r] = sn; vf[r] = sf;
                }
            }
        }
        if (use_pssm) {
            Vp.resize((size_t)L2 * 20);
            for (int j = 0; j < L2; ++j) {
                const float* qj = qp2 + (size_t)j * 20;
                float* vj = Vp.data() + (size_t)j * 20;
                for (int a = 0; a < 20; ++a) vj[a] = qj[a] * INV_PI_LG[a];
            }
        }
        // Off-diagonal (bu != bv) Karlin-Altschul lambda calibration on deterministic <=128x128 stride grid
        auto solve_ka = [](const std::vector<float>& vals) -> float {
            if (vals.empty()) return 1.0f;
            float mx = -1e30f; double mean = 0.0;
            for (float v : vals) { if (v > mx) mx = v; mean += (double)v; }
            mean /= (double)vals.size();
            if (mx <= 1e-6f || mean >= -1e-6) return 1.0f;
            double lo = 1e-4, hi = 20.0;
            auto f_ka = [&](double lam) -> double {
                double s = 0.0;
                for (float v : vals) s += std::exp(std::min(40.0, lam * (double)v));
                return s / (double)vals.size() - 1.0;
            };
            while (hi < 100.0 && f_ka(hi) < 0.0) hi *= 2.0;
            if (f_ka(hi) < 0.0) return 1.0f;
            for (int it = 0; it < 36; ++it) {
                double mid = 0.5 * (lo + hi);
                if (f_ka(mid) > 0.0) hi = mid; else lo = mid;
            }
            return (float)std::clamp(0.5 * (lo + hi), 0.1, 10.0);
        };
        const int su_st = std::max(1, L1 / 128), sv_st = std::max(1, L2 / 128);
        std::vector<float> samp_n, samp_f;
        samp_n.reserve(16384); samp_f.reserve(16384);
        for (int i = 0; i < L1; i += su_st) {
            const int bu = (int)(((int64_t)i * B_BLOCKS) / L1);
            for (int j = 0; j < L2; j += sv_st) {
                const int bv = (int)(((int64_t)j * B_BLOCKS) / L2);
                if (bu == bv) continue;
                float sn = 0.0f, sf = 0.0f;
                cell_scores_raw(i, j, sn, sf);
                samp_n.push_back(sn); samp_f.push_back(sf);
            }
        }
        lam_n = solve_ka(samp_n);
        lam_f = solve_ka(samp_f);

        // Lossless bit-exact RAM cache for L1*L2 <= 4M (identical float values to streaming cell_scores_raw * lam!)
        cache_S = (!force_stream && (size_t)L1 * (size_t)L2 <= 4000000ULL);
        if (cache_S) {
            Sn_c.resize((size_t)L1 * L2); Sf_c.resize((size_t)L1 * L2);
            for (int i = 0; i < L1; ++i) {
                float *snr = Sn_c.data() + (size_t)i * L2, *sfr = Sf_c.data() + (size_t)i * L2;
                for (int j = 0; j < L2; ++j) {
                    float sn = 0.0f, sf = 0.0f;
                    cell_scores_raw(i, j, sn, sf);
                    snr[j] = sn * lam_n; sfr[j] = sf * lam_f;
                }
            }
        }
    }

    float eval(const int* cmap, const uint8_t* seam) const {
        const float NEG_INF = -1e30f;
        const int W = L2 + 1;
        const double ratio = (double)L2 / (double)std::max(1, L1);
        std::vector<float> M0n(W, NEG_INF), I10n(W, NEG_INF), D10n(W, NEG_INF), I20n(W, NEG_INF), D20n(W, NEG_INF);
        std::vector<float> M1n(W, NEG_INF), I11n(W, NEG_INF), D11n(W, NEG_INF), I21n(W, NEG_INF), D21n(W, NEG_INF);
        std::vector<float> M0f(W, NEG_INF), I10f(W, NEG_INF), D10f(W, NEG_INF), I20f(W, NEG_INF), D20f(W, NEG_INF);
        std::vector<float> M1f(W, NEG_INF), I11f(W, NEG_INF), D11f(W, NEG_INF), I21f(W, NEG_INF), D21f(W, NEG_INF);
        M0n[0] = M0f[0] = 0.0f;
        const int jhi0 = std::min(L2, H_BAND);
        for (int j = 1; j <= jhi0; ++j) {
            D10n[j] = D10f[j] = fast_logaddexp(M0n[j - 1] + l_d1, D10n[j - 1] + l_e1);
            D20n[j] = D20f[j] = fast_logaddexp(M0n[j - 1] + l_d2, D20n[j - 1] + l_e2);
        }
        int prev_jlo = 0, prev_jhi = jhi0;
        for (int i = 1; i <= L1; ++i) {
            const int ri = i - 1;
            const int cen = (int)std::llround((double)i * ratio);
            const int jlo = std::max(1, cen - H_BAND);
            const int jhi = std::min(L2, cen + H_BAND);
            const int cl0 = std::max(0, std::min(prev_jlo, jlo) - 1);
            const int cl1 = std::min(L2, std::max(prev_jhi, jhi) + 1);
            for (int j = cl0; j <= cl1; ++j) {
                M1n[j] = I11n[j] = D11n[j] = I21n[j] = D21n[j] = NEG_INF;
                M1f[j] = I11f[j] = D11f[j] = I21f[j] = D21f[j] = NEG_INF;
            }
            if (jlo == 1) {
                I11n[0] = I11f[0] = fast_logaddexp(M0n[0] + l_d1, I10n[0] + l_e1);
                I21n[0] = I21f[0] = fast_logaddexp(M0n[0] + l_d2, I20n[0] + l_e2);
            }
            const float* snr = cache_S ? (Sn_c.data() + (size_t)ri * L2) : nullptr;
            const float* sfr = cache_S ? (Sf_c.data() + (size_t)ri * L2) : nullptr;
            for (int j = jlo; j <= jhi; ++j) {
                const int cj = cmap[j - 1];
                float sn = 0.0f, sf = 0.0f;
                if (cache_S) {
                    sn = snr[cj]; sf = sfr[cj];
                } else {
                    cell_scores_raw(ri, cj, sn, sf);
                    sn *= lam_n; sf *= lam_f;
                }
                const bool is_seam = (seam && seam[j - 1]);
                float in_mn, in_mf;
                // Zero-frameshift phase-matched domain-seam reset across block boundaries of v identically for identity & all perms:
                // mask the single seam boundary emission and charge long-gap open l_d2 on M->M (zero frameshift, 0 new constants!).
                if (is_seam) { sn = 0.0f; sf = 0.0f; }
                const float mm_tr = is_seam ? l_d2 : l_mm;
                in_mn = fast_logaddexp(fast_logaddexp(M0n[j - 1] + mm_tr, fast_logaddexp(I10n[j - 1] + l_gm1, D10n[j - 1] + l_gm1)),
                                       fast_logaddexp(I20n[j - 1] + l_gm2, D20n[j - 1] + l_gm2));
                in_mf = fast_logaddexp(fast_logaddexp(M0f[j - 1] + mm_tr, fast_logaddexp(I10f[j - 1] + l_gm1, D10f[j - 1] + l_gm1)),
                                       fast_logaddexp(I20f[j - 1] + l_gm2, D20f[j - 1] + l_gm2));
                M1n[j] = sn + in_mn;
                I11n[j] = fast_logaddexp(M0n[j] + l_d1, I10n[j] + l_e1);
                I21n[j] = fast_logaddexp(M0n[j] + l_d2, I20n[j] + l_e2);
                D11n[j] = fast_logaddexp(M1n[j - 1] + l_d1, D11n[j - 1] + l_e1);
                D21n[j] = fast_logaddexp(M1n[j - 1] + l_d2, D21n[j - 1] + l_e2);

                M1f[j] = sf + in_mf;
                I11f[j] = fast_logaddexp(M0f[j] + l_d1, I10f[j] + l_e1);
                I21f[j] = fast_logaddexp(M0f[j] + l_d2, I20f[j] + l_e2);
                D11f[j] = fast_logaddexp(M1f[j - 1] + l_d1, D11f[j - 1] + l_e1);
                D21f[j] = fast_logaddexp(M1f[j - 1] + l_d2, D21f[j - 1] + l_e2);
            }
            std::swap(M0n, M1n); std::swap(I10n, I11n); std::swap(D10n, D11n); std::swap(I20n, I21n); std::swap(D20n, D21n);
            std::swap(M0f, M1f); std::swap(I10f, I11f); std::swap(D10f, D11f); std::swap(I20f, I21f); std::swap(D20f, D21f);
            prev_jlo = jlo; prev_jhi = jhi;
        }
        const float ln = fast_logaddexp(fast_logaddexp(M0n[L2], fast_logaddexp(I10n[L2], D10n[L2])), fast_logaddexp(I20n[L2], D20n[L2]));
        const float lf = fast_logaddexp(fast_logaddexp(M0f[L2], fast_logaddexp(I10f[L2], D10f[L2])), fast_logaddexp(I20f[L2], D20f[L2]));
        return fast_logaddexp(ln, lf) - 0.69314718f;
    }
};

static inline uint64_t hom_splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

} // anonymous namespace

int cladon_score_forward_block_null(
    int n_pairs,
    const int* u_ids, const int* v_ids,
    const int64_t* offsets,
    const uint8_t* aa_flat,
    const float* q3di_flat,
    const float* qpssm_flat,
    int A_dim,
    const double* pi_seq, const double* ev_seq, const double* U_seq, const double* Uinv_seq,
    const double* pi_3di, const double* ev_3di, const double* U_3di, const double* Uinv_3di,
    float rho_3di, float w_seq, float w_3di, float w_pssm,
    float d1, float e1, float d2, float e2,
    float* out_real,
    float* out_null,
    double* out_stats4
) {
    if (n_pairs <= 0) {
        if (out_stats4) { out_stats4[0] = 1.0; out_stats4[1] = 0.0; out_stats4[2] = 0.0; out_stats4[3] = 0.0; }
        return 0;
    }
    if (out_real) std::fill_n(out_real, n_pairs, 0.0f);
    if (out_null) std::fill_n(out_null, n_pairs, 0.0f);

    const bool is_dna = (A_dim == 4);
    CTMCEigen m_seq, m_3di;
    m_seq.S = A_dim;
    m_seq.pi.assign(pi_seq, pi_seq + A_dim);
    m_seq.evals.assign(ev_seq, ev_seq + A_dim);
    m_seq.U.assign(U_seq, U_seq + A_dim * A_dim);
    m_seq.Uinv.assign(Uinv_seq, Uinv_seq + A_dim * A_dim);
    if (q3di_flat && pi_3di && !is_dna) {
        m_3di.S = 20;
        m_3di.pi.assign(pi_3di, pi_3di + 20);
        m_3di.evals.assign(ev_3di, ev_3di + 20);
        m_3di.U.assign(U_3di, U_3di + 400);
        m_3di.Uinv.assign(Uinv_3di, Uinv_3di + 400);
    }
    double t_near = 0.5, t_far = 1.5;
    ctmc_mi_quadrature_nodes(A_dim, pi_seq, ev_seq, U_seq, Uinv_seq, t_near, t_far);
    std::vector<float> M_seq_n, M_seq_f, M_3di_n, M_3di_f;
    compute_M_ratio(m_seq, t_near, M_seq_n);
    compute_M_ratio(m_seq, t_far,  M_seq_f);
    if (q3di_flat && pi_3di && !is_dna) {
        compute_M_ratio(m_3di, rho_3di * t_near, M_3di_n);
        compute_M_ratio(m_3di, rho_3di * t_far,  M_3di_f);
    }
    PairHMMParams prm{d1, e1, d2, e2};

    // Exclude sequences with < 5 canonical residues or homopolymers (matching _is_homology_testable in engine.py).
    auto is_untestable = [&](const uint8_t* a, int L) -> bool {
        if (L < 5) return true;
        int n_valid_res = 0;
        uint8_t first = 255;
        bool all_same = true;
        for (int i = 0; i < L; ++i) {
            if (a[i] < A_dim) {
                if (first == 255) first = a[i];
                else if (a[i] != first) all_same = false;
                if (++n_valid_res >= 5 && !all_same) return false;
            }
        }
        return true;
    };

    static constexpr int B = HomologyPairScorer::B_BLOCKS;
    std::vector<std::array<int, B>> all_s6;
    all_s6.reserve(720);
    {
        std::array<int, B> p = {0, 1, 2, 3, 4, 5};
        do { all_s6.push_back(p); } while (std::next_permutation(p.begin(), p.end()));
    } // all_s6[0] == identity {0, 1, 2, 3, 4, 5}

    std::vector<HomologyPairScorer> scorers(n_pairs);
    std::vector<std::vector<float>> q3u_s(n_pairs), q3v_s(n_pairs), qpu_s(n_pairs), qpv_s(n_pairs);
    std::vector<std::array<int, B + 1>> cv_s(n_pairs);
    std::vector<int> valid_p(n_pairs, 0);

#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic)
#endif
    for (int idx = 0; idx < n_pairs; ++idx) {
        const int u = u_ids[idx], v = v_ids[idx];
        const int64_t su0 = offsets[u], sv0 = offsets[v];
        const int Lu = (int)(offsets[u + 1] - su0), Lv = (int)(offsets[v + 1] - sv0);
        if (is_untestable(aa_flat + su0, Lu) || is_untestable(aa_flat + sv0, Lv)) continue;
        const bool has_plm = (!is_dna && (q3di_flat != nullptr || qpssm_flat != nullptr));
        const int tu = has_plm ? std::min(10, std::max(0, (Lu - 40) / 4)) : 0;
        const int tv = has_plm ? std::min(10, std::max(0, (Lv - 40) / 4)) : 0;
        const int L1 = Lu - 2 * tu, L2 = Lv - 2 * tv;
        if (L1 < 5 || L2 < 5) continue;
        const int64_t su = su0 + tu, sv = sv0 + tv;
        if (has_plm && q3di_flat && w_3di > 0.0f) {
            q3u_s[idx].resize((size_t)L1 * 20); q3v_s[idx].resize((size_t)L2 * 20);
            detrend_1d_prob(q3di_flat + (size_t)su * 20, q3u_s[idx].data(), L1, 20);
            detrend_1d_prob(q3di_flat + (size_t)sv * 20, q3v_s[idx].data(), L2, 20);
        }
        if (has_plm && qpssm_flat && w_pssm > 0.0f) {
            qpu_s[idx].resize((size_t)L1 * 20); qpv_s[idx].resize((size_t)L2 * 20);
            detrend_1d_prob(qpssm_flat + (size_t)su * 20, qpu_s[idx].data(), L1, 20);
            detrend_1d_prob(qpssm_flat + (size_t)sv * 20, qpv_s[idx].data(), L2, 20);
        }
        scorers[idx].init(
            L1, L2, aa_flat + su, aa_flat + sv,
            q3u_s[idx].empty() ? nullptr : q3u_s[idx].data(),
            q3v_s[idx].empty() ? nullptr : q3v_s[idx].data(),
            qpu_s[idx].empty() ? nullptr : qpu_s[idx].data(),
            qpv_s[idx].empty() ? nullptr : qpv_s[idx].data(),
            A_dim, M_seq_n.data(), M_seq_f.data(),
            M_3di_n.empty() ? nullptr : M_3di_n.data(),
            M_3di_f.empty() ? nullptr : M_3di_f.data(),
            w_seq, is_dna ? 0.0f : w_3di, is_dna ? 0.0f : w_pssm, prm
        );
        for (int b = 0; b <= B; ++b) cv_s[idx][b] = (b * L2) / B;
        valid_p[idx] = 1;
    }

    int n_valid = 0;
    for (int idx = 0; idx < n_pairs; ++idx) n_valid += valid_p[idx];
    if (n_valid == 0) {
        if (out_stats4) { out_stats4[0] = 1.0; out_stats4[1] = 0.0; out_stats4[2] = 0.0; out_stats4[3] = 0.0; }
        return 0;
    }

    auto eval_pair_perm = [&](int idx, const std::array<int, B>& pv) -> double {
        const int L2 = scorers[idx].L2;
        std::vector<int> cmap(L2);
        std::vector<uint8_t> seam(L2, 0);
        int pos = 0;
        bool started = false;
        for (int b = 0; b < B; ++b) {
            const int j0 = cv_s[idx][pv[b]], j1 = cv_s[idx][pv[b] + 1];
            if (j1 <= j0) continue;
            if (started && pos < L2) seam[pos] = 1;
            started = true;
            for (int j = j0; j < j1; ++j) cmap[pos++] = j;
        }
        return (double)scorers[idx].eval(cmap.data(), seam.data());
    };

    // About 200 alignments in all, whatever the number of pairs; several pairs are compared with 999 combinations of their orders. One pair has
    // only 719 other orders of its six blocks. It is compared with 199 of them, and with the rest where those leave the call open (see below).
    constexpr int FIRST = 199, ALL = 719;
    int R = std::clamp(FIRST / n_valid, 15, FIRST);
    std::vector<std::vector<double>> tbl(n_pairs, std::vector<double>((n_valid == 1 ? ALL : R) + 1, 0.0));

    // Precompute deterministic per-pair permutation schedule and flatten across all (idx, slot) tasks
    // so OpenMP scales linearly across all CPU cores even at K == 1 (0-ULP 1t == 4t == 8t parity!).
    struct HomTask { int idx; int slot; int perm_id; };
    std::vector<HomTask> tasks;
    tasks.reserve((size_t)n_valid * (size_t)(R + 1));
    std::vector<int> perm_ids(719);
    for (int idx = 0; idx < n_pairs; ++idx) {
        if (!valid_p[idx]) continue;
        tasks.push_back({idx, 0, 0});
        for (int j = 0; j < 719; ++j) perm_ids[j] = j + 1;
        const uint64_t st = hom_splitmix64((uint64_t)idx * 0x517cc1b727220a95ULL ^ 0xabcdef123456789ULL);
        for (int r = 0; r < R; ++r) {
            const int pick = r + (int)(hom_splitmix64(st + (uint64_t)r) % (uint64_t)(719 - r));
            std::swap(perm_ids[r], perm_ids[pick]);
            tasks.push_back({idx, r + 1, perm_ids[r]});
        }
    }
    auto evaluate = [&] {
        const int n_tasks = (int)tasks.size();
#ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic, 1)
#endif
        for (int t = 0; t < n_tasks; ++t) {
            const auto& tk = tasks[t];
            tbl[tk.idx][tk.slot] = eval_pair_perm(tk.idx, all_s6[tk.perm_id]);
        }
    };
    evaluate();
    // One pair, in two stages. If none of the first orders does as well as the real one, p is 1/200, the least there is. If e of all orders do,
    // p is the chance, for unrelated sequences, of that first outcome or of at most e here:
    //     p(e) = 1/200 + sum over j = 1..e of (1 - w(j)) / 720,    w(j): chance that all of j orders are missing among the first,
    // which reaches one percent, the level of the call, at some e. With that many among the first orders already, the rest cannot change the
    // call and are left out; p is then their share. Each value is reached by chance with at most that probability.
    double single_p = 1.0;
    if (n_valid == 1) {
        const int idx = tasks[0].idx;
        auto as_good = [&](int from, int to) {
            int n = 0;
            for (int r = from; r <= to; ++r) n += tbl[idx][r] >= tbl[idx][0] - 1e-9;
            return n;
        };
        auto p_all = [](int e) {
            double p = 1.0 / (FIRST + 1), w = 1.0;
            for (int j = 1; j <= e; ++j) { w *= std::max(0.0, (double)(ALL - FIRST - j + 1) / (ALL - j + 1)); p += (1.0 - w) / (ALL + 1); }
            return p;
        };
        const int first = as_good(1, FIRST);
        if (first == 0 || p_all(first) >= 0.01) single_p = (double)(1 + first) / (FIRST + 1);
        else {
            tasks.clear();
            for (int r = FIRST; r < ALL; ++r) tasks.push_back({idx, r + 1, perm_ids[r]});
            evaluate();
            R = ALL;
            single_p = p_all(as_good(1, ALL));
        }
    }
    for (int idx = 0; idx < n_pairs; ++idx) {
        if (!valid_p[idx]) continue;
        if (out_real) out_real[idx] = (float)tbl[idx][0];
        if (out_null) {
            double mean_null = 0.0;
            for (int r = 0; r < R; ++r) mean_null += tbl[idx][r + 1];
            out_null[idx] = (float)(mean_null / (double)R);
        }
    }

    // Sequential accumulation in exact pair index order 0..n_pairs-1 (bit-exact across any OpenMP thread count!).
    double s_obs = 0.0, mu = 0.0, var = 0.0;
    for (int idx = 0; idx < n_pairs; ++idx) {
        if (!valid_p[idx]) continue;
        s_obs += tbl[idx][0];
        double m = 0.0;
        for (int r = 1; r <= R; ++r) m += tbl[idx][r];
        m /= (double)R;
        double v = 0.0;
        for (int r = 1; r <= R; ++r) { double d = tbl[idx][r] - m; v += d * d; }
        v /= (double)std::max(1, R - 1);
        mu += m;
        var += v;
    }

    double p_val = single_p;
    if (n_valid > 1) {
        constexpr int N_MC = 999;
        int exceed = 0;
        for (int g = 0; g < N_MC; ++g) {
            double sg = 0.0;
            // Draw uniformly from {0..R}^n_valid \ {(0,...,0)} (exact finite-group null excluding identity tuple!)
            for (uint64_t attempt = 0; ; ++attempt) {
                sg = 0.0;
                bool all_zero = true;
                for (int idx = 0; idx < n_pairs; ++idx) {
                    if (!valid_p[idx]) continue;
                    const uint64_t h = hom_splitmix64((((uint64_t)g + attempt * 1009ULL) << 16) ^ ((uint64_t)idx * 0x9e3779b97f4a7c15ULL) ^ 0x77777777ULL);
                    const int slot = (int)(h % (uint64_t)(R + 1));
                    if (slot != 0) all_zero = false;
                    sg += tbl[idx][slot];
                }
                if (!all_zero) break;
            }
            if (sg >= s_obs - 1e-9) exceed++;
        }
        p_val = (double)(1 + exceed) / (double)(1 + N_MC);
    }
    const double sd = std::sqrt(std::max(0.0, var));
    const double z_val = (sd < 1e-6)
        ? ((std::fabs(s_obs - mu) < 1e-4) ? 0.0 : ((s_obs > mu) ? 100.0 : -100.0))
        : ((s_obs - mu) / sd);
    if (out_stats4) {
        out_stats4[0] = p_val;
        out_stats4[1] = z_val;
        out_stats4[2] = mu;
        out_stats4[3] = sd;
    }
    return 0;
}

// Unified Scale-Free Recursive MSA entry point (N = 1 .. 100,000+, all alphabets, O(sum L) coordinates).
int cladon_run_unified_msa(
    int N,
    const int64_t* offsets,
    const uint8_t* aa_flat,
    const float* q3di_flat,
    const float* zperp_f32,
    const uint16_t* zperp_f16,
    const float* qpssm_flat,
    const float* sketches, int sketch_dim,
    int A_dim,
    const double* pi_seq, const double* ev_seq, const double* U_seq, const double* Uinv_seq,
    const double* pi_3di, const double* ev_3di, const double* U_3di, const double* Uinv_3di,
    int D_emb,
    float rho_3di, float w_seq, float w_3di, float w_emb, float w_pssm,
    int n_consistency_rounds,
    int n_refine_rounds,
    int do_em_gaps,
    int use_gpu_msa,
    int32_t* out_col,
    float* out_stats6
) {
    if (N < 0 || !offsets || (N > 0 && (!aa_flat || !pi_seq || !out_col))) return -1;
    try {
        cladon::unified_msa::UnifiedSolver solver;
        solver.N = N;
        solver.offsets = offsets;
        solver.aa_flat = aa_flat;
        solver.q3_flat = q3di_flat;
        solver.z32_flat = zperp_f32;
        solver.z16_flat = zperp_f16;
        solver.qp_flat = qpssm_flat;
        solver.top_sketches = sketches;
        solver.top_sketch_dim = sketch_dim;
        solver.A_dim = A_dim;
        solver.D_emb = D_emb;
        solver.w_seq = w_seq;
        solver.w_3di = w_3di;
        solver.w_emb = w_emb;
        solver.w_pssm = w_pssm;
        solver.n_cons_rounds = n_consistency_rounds;
        solver.n_ref_rounds = n_refine_rounds;
        solver.do_em_gaps = (do_em_gaps & 1);
    solver.is_rna = (((do_em_gaps & 2) != 0) && A_dim == 4);
    solver.use_gpu_msa = (use_gpu_msa != 0);
        if (N > 0) {
            solver.init_models(
                pi_seq, ev_seq, U_seq, Uinv_seq,
                pi_3di, ev_3di, U_3di, Uinv_3di,
                rho_3di, ctmc_mi_quadrature_nodes
            );
        }
        g_last_msa.N = 0;
        g_last_msa.M = 0;
        g_last_msa.aln_pos.clear();
        g_last_msa.col_gamma.clear();
        g_last_msa.structure = {};
        // Run unified recursive solver; collect col_gamma in g_last_msa.col_gamma
        cladon::unified_msa::SubResult R;
        float st6[6] = {0};
        // Allocate conservative upper bound or fill g_last_msa.col_gamma directly inside run_to_last
        std::vector<cladon::unified_msa::Seg> top_segs;
        top_segs.reserve(std::max(0, N));
        std::vector<int> non_empty_u;
        non_empty_u.reserve(std::max(0, N));
        for (int u = 0; u < N; ++u) {
            const int Lu = (int)(offsets[u + 1] - offsets[u]);
            if (Lu > 0) {
                top_segs.push_back({u, 0, Lu});
                non_empty_u.push_back(u);
            }
        }
        R = solver.solve_family(top_segs, 0, true);
        for (size_t i = 0; i < non_empty_u.size(); ++i) {
            const int u = non_empty_u[i];
            const int64_t g0 = offsets[u];
            const auto& cu = R.col[i];
            for (size_t r = 0; r < cu.size(); ++r) out_col[g0 + (int64_t)r] = cu[r];
        }
        g_last_msa.N = N;
        g_last_msa.M = R.M;
        g_last_msa.col_gamma = std::move(R.gamma);
        if (!solver.rna_folds.empty()) g_last_msa.structure = cladon::rna_struct::consensus_structure(N, offsets, aa_flat, out_col, R.M, solver.rna_folds);
        st6[0] = solver.fitted_prm.delta1;
        st6[1] = solver.fitted_prm.eps1;
        st6[2] = solver.fitted_prm.delta2;
        st6[3] = solver.fitted_prm.eps2;
        st6[4] = solver.mean_beta_ka;
        st6[5] = solver.rejected_rearr_frac;
        if (out_stats6) std::memcpy(out_stats6, st6, 6 * sizeof(float));
        return R.M;
    } catch (const std::exception&) {
        return -1;
    }
}

int cladon_msa_copy_gamma(float* out_col_gamma, int max_M) {
    if (out_col_gamma && max_M > 0 && !g_last_msa.col_gamma.empty()) {
        const size_t n_copy = std::min<size_t>(g_last_msa.col_gamma.size(), (size_t)max_M);
        std::memcpy(out_col_gamma, g_last_msa.col_gamma.data(), n_copy * sizeof(float));
    }
    return 0;
}

// Consensus base pairs of the last RNA alignment of this thread: partner column (-1 if unpaired) and pair probability per column. Returns the
// number of columns written, 0 when the last alignment has no structure (not RNA, or nothing homologous to compare).
int cladon_msa_copy_structure(int32_t* out_partner, float* out_prob, int max_M) {
    const auto& s = g_last_msa.structure;
    const int n = std::min((int)s.partner.size(), std::max(0, max_M));
    if (!out_partner || !out_prob) return 0;
    std::copy(s.partner.begin(), s.partner.begin() + n, out_partner);
    std::copy(s.prob.begin(), s.prob.begin() + n, out_prob);
    return n;
}

// Consensus base pairs of any given RNA alignment; col[offsets[u] + i] is the column of residue i of sequence u.
int cladon_rna_consensus_structure(int N, const int64_t* offsets, const uint8_t* aa_flat, const int32_t* col, int M, int32_t* out_partner, float* out_prob) {
    if (N <= 0 || M <= 0 || !offsets || !aa_flat || !col || !out_partner || !out_prob) return -1;
    for (int64_t g = offsets[0]; g < offsets[N]; ++g) if (col[g] < 0 || col[g] >= M) return -1;
    try {
        const auto s = cladon::rna_struct::consensus_structure(N, offsets, aa_flat, col, M, {});
        std::copy(s.partner.begin(), s.partner.end(), out_partner);
        std::copy(s.prob.begin(), s.prob.end(), out_prob);
        return M;
    } catch (const std::exception&) {
        return -1;
    }
}
#endif

// Index distinct alignment columns and integer multiplicities (preserving separate gap & ambiguity codes 0..21).
int cladon_set_num_threads(int n) {
#ifdef _OPENMP
    if (n > 0) omp_set_num_threads(n);
    return omp_get_max_threads();
#else
    (void)n;
    return 1;
#endif
}

// Alphabet of sequences with these letter counts (A..Z, any case): 0 DNA, 1 RNA, 2 protein. X says nothing and is left out.
//
// The evidence for two ways of writing the letters is compared, on a sample of at most 200 of them, so that the answer depends on the
// composition and not on how much of it there is.
//   Nucleotides: bases with a uniform Dirichlet prior, one unit each. A letter for several bases stands for as many independent draws that
//   came out different, so it counts as one draw of each of its bases, and no kind can be more frequent than the chance that draws
//   differ. Letters are bases (weight 4), transitions, transversions, triplets or N (a sixteenth each); others are errors.
//   Protein: the twenty amino acids with a Dirichlet prior of a quarter of a unit each on average, centred on the frequencies of LG.
int cladon_detect_alphabet(const int64_t* letters) {
    static constexpr double LG[26] = {
        0.079066, 0.0, 0.012937, 0.053052, 0.071586, 0.042302, 0.057337, 0.022355, 0.062157, 0.0,
        0.064600, 0.099081, 0.022951, 0.041977, 0.0, 0.044040, 0.040767, 0.055941, 0.061197, 0.053287,
        0.0, 0.069147, 0.012066, 0.0, 0.034155, 0.0
    };
    double total = 0.0;
    for (int k = 0; k < 26; ++k) if (k != 'X' - 'A') total += (double)letters[k];
    if (!(total > 0.0)) return 2;
    const double share = std::min(1.0, 200.0 / total);
    auto n = [&](char c) { return share * (double)letters[c - 'A']; };
    total *= share;
    // Terms of a Dirichlet-multinomial: gain of k observations over a prior weight a; the total enters with the opposite sign.
    auto seen = [](double k, double a) { return k > 0.0 ? std::lgamma(a + k) - std::lgamma(a) : 0.0; };

    const double base[4] = {n('A'), n('C'), n('G'), n('T') + n('U')};
    const double bases = base[0] + base[1] + base[2] + base[3];
    double foreign = 0.0;
    for (const char* c = "EFIJLOPQZ"; *c; ++c) foreign += n(*c);
    const double nucleic = total - foreign;
    struct Kind { const char* letter; int set[4]; double orders; };
    static constexpr Kind KINDS[3] = {{"RY", {5, 10}, 2.0}, {"MSWK", {3, 6, 9, 12}, 2.0}, {"VHDB", {7, 11, 13, 14}, 6.0}};
    double draw[4], draws = 0.0, pi[4];
    std::copy(base, base + 4, draw);
    for (const Kind& kind : KINDS)
        for (int i = 0; kind.letter[i]; ++i)
            for (int b = 0; b < 4; ++b) if ((kind.set[i] >> b) & 1) draw[b] += n(kind.letter[i]);
    for (double k : draw) draws += k;
    for (int b = 0; b < 4; ++b) pi[b] = (draw[b] + 1.0) / (draws + 4.0);
    double as_bases = seen(bases, 4.0) + seen(n('N'), 0.0625) + seen(foreign, 0.01) - seen(total, 4.26) - foreign * std::log(9.0) - seen(draws, 4.0);
    for (double k : draw) as_bases += seen(k, 1.0);
    for (const Kind& kind : KINDS) {
        double count = 0.0, chance = 0.0;
        for (int i = 0; kind.letter[i]; ++i) {
            double p = kind.orders;
            for (int b = 0; b < 4; ++b) if ((kind.set[i] >> b) & 1) p *= pi[b];
            chance += p; count += n(kind.letter[i]);
        }
        if (!(count > 0.0)) continue;
        as_bases += seen(count, 0.0625) + count * std::log(kind.orders / chance);
        const double rate = count / nucleic, rest = nucleic - count;
        if (rate > chance) as_bases -= count * std::log(rate / chance) + (rest > 0.0 ? rest * std::log((1.0 - rate) / (1.0 - chance)) : 0.0);
    }

    double residues = 0.0, as_protein = 0.0;
    for (int k = 0; k < 26; ++k) if (LG[k] > 0.0) {
        const double x = share * (double)letters[k];
        residues += x;
        as_protein += seen(x, 5.0 * LG[k]);
    }
    const double others = std::max(0.0, total - residues);
    as_protein += seen(residues, 99.0) + seen(others, 0.1) - seen(total, 99.1) - seen(residues, 5.0) - others * std::log(5.0);
    return as_bases > as_protein ? (letters['U' - 'A'] > letters['T' - 'A'] ? 1 : 0) : 2;
}

// Ultra-fast O(1)-RAM C++ binary fread FASTA scanner & matrix filler for uncompressed regular local FASTA files.
// Returns 0 on clean equal-length FASTA (N >= 2, M > 0), -1 on unequal lengths, and -2 on fallback cases
// (non-regular/FIFO, gzipped, non-ASCII, CR-only, interior whitespace/control bytes, pre-header text, N < 2, or non-FASTA).
int cladon_fast_scan_fasta(const char* path, int* out_N, int* out_M, int* out_auto_alpha) {
    if (!path || !out_N || !out_M || !out_auto_alpha) return -2;
#if defined(__unix__) || defined(__APPLE__)
    struct stat st_buf{};
    if (stat(path, &st_buf) != 0 || !S_ISREG(st_buf.st_mode)) return -2;
#endif
    std::FILE* fp = std::fopen(path, "rb");
    if (!fp) return -2;
    unsigned char head[3]{};
    const size_t nh = std::fread(head, 1, 3, fp);
    if (nh >= 2 && head[0] == 0x1f && head[1] == 0x8b) { std::fclose(fp); return -2; }
    const long start_off = (nh == 3 && head[0] == 0xef && head[1] == 0xbb && head[2] == 0xbf) ? 3L : 0L;
    if (std::fseek(fp, start_off, SEEK_SET) != 0) { std::fclose(fp); return -2; }

    constexpr size_t BUFSZ = 1u << 22;
    std::vector<unsigned char> buf(BUFSZ);
    int64_t n_seqs = 0, cur_len = 0, common_len = -1;
    int64_t ch_cnt[26]{}; int64_t valid_chars = 0;
    bool in_hdr = false, at_bol = true, in_seq = false, seen_trailing_ws = false, prev_cr = false;

    while (const size_t nr = std::fread(buf.data(), 1, BUFSZ, fp)) {
        const unsigned char* p = buf.data();
        for (size_t i = 0; i < nr; ++i) {
            const unsigned char c = p[i];
            if (prev_cr && c != '\n') { std::fclose(fp); return -2; }
            prev_cr = (c == '\r');
            if (c >= 128) { std::fclose(fp); return -2; }
            if (in_hdr) {
                if (c == '\n') { in_hdr = false; at_bol = true; seen_trailing_ws = false; }
                continue;
            }
            if (at_bol) {
                if (c == ' ' || c == '\t' || c == '\r' || c == '\n') continue;
                if (c == '>') {
                    if (in_seq) {
                        if (common_len < 0) common_len = cur_len;
                        else if (cur_len != common_len) { std::fclose(fp); return -1; }
                    }
                    ++n_seqs;
                    cur_len = 0;
                    in_seq = true;
                    in_hdr = true;
                    at_bol = false;
                    seen_trailing_ws = false;
                    continue;
                }
                if (!in_seq) { std::fclose(fp); return -2; }
                at_bol = false;
                seen_trailing_ws = false;
            }
            if (c == '\n') { at_bol = true; seen_trailing_ws = false; continue; }
            if (c == '\r' || c == ' ' || c == '\t') { seen_trailing_ws = true; continue; }
            if (c < ' ' || seen_trailing_ws) { std::fclose(fp); return -2; }
            ++cur_len;
            const unsigned char up = (c >= 'a' && c <= 'z') ? (unsigned char)(c - 32) : c;
            if (up >= 'A' && up <= 'Z') ++valid_chars;
            if (up >= 'A' && up <= 'Z' && up != 'X') ++ch_cnt[up - 'A'];
        }
    }
    std::fclose(fp);
    if (prev_cr) return -2;
    if (in_seq) {
        if (common_len < 0) common_len = cur_len;
        else if (cur_len != common_len) return -1;
    }
    if (n_seqs < 2 || common_len <= 0 || valid_chars <= 0 || n_seqs > INT32_MAX || common_len > INT32_MAX) return -2;
    *out_N = (int)n_seqs;
    *out_M = (int)common_len;
    *out_auto_alpha = cladon_detect_alphabet(ch_cnt);
    return 0;
}

int cladon_fast_fill_fasta(
    const char* path, int N, int M, const uint8_t* lut256,
    uint8_t* out_aln, char* names_buf, int64_t names_cap, int64_t* name_offs
) {
    if (!path || !lut256 || !out_aln || !names_buf || !name_offs || N < 2 || M <= 0) return -2;
#if defined(__unix__) || defined(__APPLE__)
    struct stat st_buf{};
    if (stat(path, &st_buf) != 0 || !S_ISREG(st_buf.st_mode)) return -2;
#endif
    std::FILE* fp = std::fopen(path, "rb");
    if (!fp) return -2;
    unsigned char head[3]{};
    const size_t nh = std::fread(head, 1, 3, fp);
    const long start_off = (nh == 3 && head[0] == 0xef && head[1] == 0xbb && head[2] == 0xbf) ? 3L : 0L;
    if (std::fseek(fp, start_off, SEEK_SET) != 0) { std::fclose(fp); return -2; }

    constexpr size_t BUFSZ = 1u << 22;
    std::vector<unsigned char> buf(BUFSZ);
    int row = -1, col = 0;
    int64_t nm_pos = 0;
    bool in_hdr = false, hdr_leading_ws = false, hdr_done_id = false, at_bol = true, seen_trailing_ws = false;

    while (const size_t nr = std::fread(buf.data(), 1, BUFSZ, fp)) {
        const unsigned char* p = buf.data();
        for (size_t i = 0; i < nr; ++i) {
            const unsigned char c = p[i];
            if (in_hdr) {
                if (c == '\n') {
                    name_offs[row + 1] = nm_pos;
                    in_hdr = false;
                    at_bol = true;
                    seen_trailing_ws = false;
                } else if (!hdr_done_id) {
                    if (c <= ' ') {
                        if (!hdr_leading_ws) hdr_done_id = true;
                    } else {
                        hdr_leading_ws = false;
                        if (nm_pos >= names_cap) { std::fclose(fp); return -2; }
                        names_buf[nm_pos++] = (char)c;
                    }
                }
                continue;
            }
            if (at_bol) {
                if (c == ' ' || c == '\t' || c == '\r' || c == '\n') continue;
                if (c == '>') {
                    if (row >= 0 && col != M) { std::fclose(fp); return -2; }
                    ++row;
                    if (row >= N) { std::fclose(fp); return -2; }
                    name_offs[row] = nm_pos;
                    col = 0;
                    in_hdr = true;
                    hdr_leading_ws = true;
                    hdr_done_id = false;
                    at_bol = false;
                    seen_trailing_ws = false;
                    continue;
                }
                if (row < 0) { std::fclose(fp); return -2; }
                at_bol = false;
                seen_trailing_ws = false;
            }
            if (c == '\n') { at_bol = true; seen_trailing_ws = false; continue; }
            if (c == '\r' || c == ' ' || c == '\t') { seen_trailing_ws = true; continue; }
            if (c < ' ' || seen_trailing_ws || col >= M) { std::fclose(fp); return -2; }
            out_aln[(size_t)row * M + (size_t)(col++)] = lut256[c];
        }
    }
    if (in_hdr && row >= 0 && row < N) name_offs[row + 1] = nm_pos;
    std::fclose(fp);
    return (row == N - 1 && col == M) ? 0 : -2;
}

// Exact zero-allocation OpenMP row-count and column-total statistics over representative columns rep_idx[0..P).
int cladon_pattern_stats(
    int N, int M, const uint8_t* aln,
    int P, const int* rep_idx, const int* weights,
    int n_codes,
    int64_t* row_counts_out,   // [N * n_codes]
    int32_t* col_totals4_out   // [P * 4] or nullptr
) {
    if (N <= 0 || M <= 0 || P <= 0 || !aln || !rep_idx || !weights || n_codes <= 0 || !row_counts_out) return -1;
    std::memset(row_counts_out, 0, (size_t)N * n_codes * sizeof(int64_t));
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if ((size_t)N * P > 32768)
#endif
    for (int u = 0; u < N; ++u) {
        const uint8_t* row = aln + (size_t)u * M;
        int64_t* dst = row_counts_out + (size_t)u * n_codes;
        for (int c = 0; c < P; ++c) {
            const int st = row[rep_idx[c]];
            if (st < n_codes) dst[st] += weights[c];
        }
    }
    if (col_totals4_out) {
        std::memset(col_totals4_out, 0, (size_t)P * 4 * sizeof(int32_t));
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if ((size_t)N * P > 65536)
#endif
        for (int c = 0; c < P; ++c) {
            const int col = rep_idx[c];
            int32_t t0 = 0, t1 = 0, t2 = 0, t3 = 0;
            for (int u = 0; u < N; ++u) {
                const uint8_t v = aln[(size_t)u * M + col];
                t0 += (v == 0);
                t1 += (v == 1);
                t2 += (v == 2);
                t3 += (v == 3);
            }
            col_totals4_out[4 * c + 0] = t0;
            col_totals4_out[4 * c + 1] = t1;
            col_totals4_out[4 * c + 2] = t2;
            col_totals4_out[4 * c + 3] = t3;
        }
    }
    return 0;
}

// Weighted prefix-radix canonicalizer over `p_in` pre-grouped representative columns (`O(N * p_in)`),
// supporting virtual row permutation `row_order` + optional `comp_lut` AND 16-core parallel prefix buckets!
static int weighted_column_classes_rt(
    int last_state,
    int n, int m, const uint8_t* raw,
    const int* row_order, const uint8_t* comp_lut,
    int p_in, const int* rep_in, const int* weights_in,
    int* out_rep, int* out_weights
) {
    if (p_in <= 0) return 0;
    std::vector<int> idx(p_in), wbuf(p_in), scratch_idx(p_in), scratch_w(p_in);
    for (int k = 0; k < p_in; ++k) { idx[k] = rep_in[k]; wbuf[k] = weights_in[k]; }
    struct Prefix { int begin, end, row; };

    auto get_row_ptr = [&](int logical_row) -> const uint8_t* {
        const int phys = row_order ? row_order[logical_row] : logical_row;
        return raw + (size_t)phys * (size_t)m;
    };
    auto eval_state = [&](const uint8_t* r, int col) -> int {
        const uint8_t v = comp_lut ? comp_lut[r[col]] : r[col];
        return std::min<int>(last_state, v);
    };

    // Split top 2–3 levels serially to generate up to ~125 disjoint prefix buckets in exact descending canonical order,
    // then solve all buckets in parallel across OpenMP threads and concatenate in exact bucket order!
    std::vector<Prefix> buckets;
    {
        std::vector<Prefix> init_stack{{0, p_in, 0}};
        while (!init_stack.empty()) {
            auto [begin, end, row] = init_stack.back();
            init_stack.pop_back();
            while (end - begin > 1 && row < n && (row < 3 || buckets.size() + init_stack.size() < 32)) {
                const uint8_t* r = get_row_ptr(row);
                int next[32]{};
                for (int k = begin; k < end; ++k) ++next[eval_state(r, idx[k])];
                ++row;
                if (next[eval_state(r, idx[begin])] == end - begin) continue;
                int pos = end;
                for (int s = last_state; s >= 0; --s) if (next[s]) {
                    init_stack.push_back({pos - next[s], pos, row});
                    pos -= next[s];
                    next[s] = pos;
                }
                for (int k = begin; k < end; ++k) {
                    const int dst = next[eval_state(r, idx[k])]++;
                    scratch_idx[dst] = idx[k];
                    scratch_w[dst]   = wbuf[k];
                }
                std::copy(scratch_idx.begin() + begin, scratch_idx.begin() + end, idx.begin() + begin);
                std::copy(scratch_w.begin() + begin, scratch_w.begin() + end, wbuf.begin() + begin);
                end = begin;
            }
            if (begin < end) buckets.push_back({begin, end, row});
        }
    }

    const int nb = (int)buckets.size();
    std::vector<std::vector<std::pair<int, int>>> b_out(nb);
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 1) if ((size_t)n * p_in >= 262144 && nb > 1)
#endif
    for (int bi = 0; bi < nb; ++bi) {
        std::vector<Prefix> stack{buckets[bi]};
        auto& loc = b_out[bi];
        while (!stack.empty()) {
            auto [begin, end, row] = stack.back();
            stack.pop_back();
            while (end - begin > 1 && row < n) {
                const uint8_t* r = get_row_ptr(row);
                int next[32]{};
                for (int k = begin; k < end; ++k) ++next[eval_state(r, idx[k])];
                ++row;
                if (next[eval_state(r, idx[begin])] == end - begin) continue;
                int pos = end;
                for (int s = last_state; s >= 0; --s) if (next[s]) {
                    stack.push_back({pos - next[s], pos, row});
                    pos -= next[s];
                    next[s] = pos;
                }
                for (int k = begin; k < end; ++k) {
                    const int dst = next[eval_state(r, idx[k])]++;
                    scratch_idx[dst] = idx[k];
                    scratch_w[dst]   = wbuf[k];
                }
                std::copy(scratch_idx.begin() + begin, scratch_idx.begin() + end, idx.begin() + begin);
                std::copy(scratch_w.begin() + begin, scratch_w.begin() + end, wbuf.begin() + begin);
                end = begin;
            }
            if (begin < end) {
                int64_t w_sum = 0;
                for (int k = begin; k < end; ++k) w_sum += wbuf[k];
                loc.emplace_back(idx[begin], (int)w_sum);
            }
        }
    }

    int p_out = 0;
    for (int bi = 0; bi < nb; ++bi) {
        for (const auto& [r_col, w_col] : b_out[bi]) {
            out_rep[p_out] = r_col;
            out_weights[p_out] = w_col;
            ++p_out;
        }
    }
    return p_out;
}

// Gather-Order Parallel `weighted_column_classes_rt` + Wave-Pack-BEFORE-Permute (`12x` less DRAM traffic on 1.92B DNA!):
// 1. Evaluates canonical post-(order, rc) column_classes virtually without touching 1.92 GB `aln`.
// 2. Compacts `[N, M]` -> `[N, dst_row_bytes]` (`160 MB` for P=4,800!) sequentially in 256-row 16-thread waves.
// 3. Permutes rows by cycles on ONLY the tiny compacted `[N, dst_row_bytes]` matrix!
int64_t cladon_compact_and_pack(
    int N, int M, uint8_t* aln,
    const int* order, int rc,
    int S_dim, int has_iupac,
    int P_in, const int* rep_in, const int* weights_in,
    int* out_P, int* weights_out,
    int pack_dna4
) {
    if (N <= 0 || M <= 0 || !aln || !order || P_in <= 0 || !rep_in || !weights_in || !out_P || !weights_out) return -1;
    try {
        std::vector<uint8_t> listed(N, 0);
        for (int i = 0; i < N; ++i) {
            if (order[i] < 0 || order[i] >= N || listed[order[i]]) return -1;    // not a permutation
            listed[order[i]] = 1;
        }
        uint8_t comp_lut[256];
        for (int k = 0; k < 256; ++k) comp_lut[k] = (uint8_t)k;
        comp_lut[0] = 3; comp_lut[1] = 2; comp_lut[2] = 1; comp_lut[3] = 0;
        comp_lut[4] = 4; comp_lut[5] = 5;
        for (int m = 0; m < 16; ++m) {
            const int rm = ((m & 1) << 3) | ((m & 2) << 1) | ((m & 4) >> 1) | ((m & 8) >> 3);
            comp_lut[16 + m] = (uint8_t)(16 + rm);
        }
        const uint8_t* clut = rc ? comp_lut : nullptr;

        // 1. Canonical O(N * P_in) weighted_column_classes reading `aln[order[row] * M]` virtually (0 bytes of 1.92GB moved!)
        std::vector<int> rep_idx(P_in);
        const int last_st = (S_dim == 4) ? (has_iupac ? 31 : 4) : 20;
        const int P = weighted_column_classes_rt(last_st, N, M, aln, order, clut, P_in, rep_in, weights_in, rep_idx.data(), weights_out);
        *out_P = P;
        if (P <= 0) return -1;

        // 2. Sequential 16-thread wave compaction `[N, M]` -> `[N, dst_row_bytes]` (applying `comp_lut` during pack!)
        const size_t dst_row_bytes = (pack_dna4 == 2) ? (size_t)((P + 2) / 3)
                                   : (pack_dna4 == 1) ? (size_t)((P + 1) / 2)
                                   : (size_t)P;
        constexpr int WAVE = 512;
        std::vector<uint8_t> wave_buf((size_t)std::min(N, WAVE) * dst_row_bytes);
        const int* rep_p = rep_idx.data();
        const bool allow_iu = (has_iupac != 0);
        for (int u0 = 0; u0 < N; u0 += WAVE) {
            const int cnt = std::min(WAVE, N - u0);
#ifdef _OPENMP
            #pragma omp parallel for schedule(static) if ((size_t)cnt * P > 16384)
#endif
            for (int r = 0; r < cnt; ++r) {
                const uint8_t* src = aln + (size_t)(u0 + r) * M;
                uint8_t* dst = wave_buf.data() + (size_t)r * dst_row_bytes;
                auto rd = [&](int col) -> uint8_t { const uint8_t v = src[col]; return clut ? clut[v] : v; };
                if (pack_dna4 == 2) {
                    const int trip = P / 3;
                    for (int j = 0; j < trip; ++j) {
                        const uint8_t c0 = std::min<uint8_t>(4u, rd(rep_p[3 * j + 0]));
                        const uint8_t c1 = std::min<uint8_t>(4u, rd(rep_p[3 * j + 1]));
                        const uint8_t c2 = std::min<uint8_t>(4u, rd(rep_p[3 * j + 2]));
                        dst[j] = (uint8_t)(c0 + 5u * c1 + 25u * c2);
                    }
                    const int rem = P - 3 * trip;
                    if (rem > 0) {
                        const uint8_t c0 = std::min<uint8_t>(4u, rd(rep_p[3 * trip]));
                        const uint8_t c1 = (rem > 1) ? std::min<uint8_t>(4u, rd(rep_p[3 * trip + 1])) : 4u;
                        dst[trip] = (uint8_t)(c0 + 5u * c1 + 100u);
                    }
                } else if (pack_dna4 == 1) {
                    const int pairs = P / 2;
                    for (int j = 0; j < pairs; ++j) {
                        const uint8_t n0 = cladon::pathml::Data<4>::to_dna_nibble(rd(rep_p[2 * j]), allow_iu);
                        const uint8_t n1 = cladon::pathml::Data<4>::to_dna_nibble(rd(rep_p[2 * j + 1]), allow_iu);
                        dst[j] = (uint8_t)(n0 | (n1 << 4));
                    }
                    if (P & 1) {
                        const uint8_t n0 = cladon::pathml::Data<4>::to_dna_nibble(rd(rep_p[P - 1]), allow_iu);
                        dst[pairs] = (uint8_t)(n0 | 0xF0u);
                    }
                } else {
                    for (int c = 0; c < P; ++c) dst[c] = rd(rep_p[c]);
                }
            }
            std::memcpy(aln + (size_t)u0 * dst_row_bytes, wave_buf.data(), (size_t)cnt * dst_row_bytes);
        }

        // 3. Permute rows by `order` on ONLY the compacted `[N, dst_row_bytes]` matrix (`160 MB` vs `1,920 MB` = `12x` less DRAM!)
        std::vector<uint8_t> done(N, 0);
        std::vector<int> cyc_starts;
        for (int i = 0; i < N; ++i) {
            if (done[i] || order[i] == i) { done[i] = 1; continue; }
            cyc_starts.push_back(i);
            int cur = i;
            while (!done[cur]) { done[cur] = 1; cur = order[cur]; }
        }
        if (!cyc_starts.empty() && dst_row_bytes > 0) {
#ifdef _OPENMP
            const int max_t = std::max(1, omp_get_max_threads());
#else
            const int max_t = 1;
#endif
            const int n_stripes = std::min(max_t, std::max(1, (int)(dst_row_bytes / 64)));
#ifdef _OPENMP
            #pragma omp parallel for schedule(static) num_threads(n_stripes) if ((size_t)N * dst_row_bytes > 65536 && n_stripes > 1)
#endif
            for (int st = 0; st < n_stripes; ++st) {
                const size_t c0 = (size_t)st * dst_row_bytes / n_stripes;
                const size_t c1 = (size_t)(st + 1) * dst_row_bytes / n_stripes;
                const size_t slen = c1 - c0;
                std::vector<uint8_t> tmp(slen);
                for (int start : cyc_starts) {
                    std::memcpy(tmp.data(), aln + (size_t)start * dst_row_bytes + c0, slen);
                    int cur = start;
                    while (true) {
                        const int src_r = order[cur];
                        uint8_t* dst_p = aln + (size_t)cur * dst_row_bytes + c0;
                        if (src_r == start) {
                            std::memcpy(dst_p, tmp.data(), slen);
                            break;
                        }
                        std::memcpy(dst_p, aln + (size_t)src_r * dst_row_bytes + c0, slen);
                        cur = src_r;
                    }
                }
            }
        }
        return (int64_t)dst_row_bytes;
    } catch (...) {
        return -1;
    }
}

static bool read_copies(int N, int n_copies, const int* copy_of, std::vector<int>& of) {
    if (n_copies < 0 || n_copies > N || (n_copies > 0 && !copy_of)) return false;
    of.assign(copy_of, copy_of + n_copies);
    for (int k = 0; k < n_copies; ++k) if (of[k] < 0 || of[k] >= N || (k > 0 && of[k] <= of[k - 1])) return false;
    return true;
}

int cladon_infer_tree_quotient(
    int N, int M, int P_pat, int S_dim,
    uint8_t* pat_rows,
    const int* pat_weights,
    int is_packed_dna4,
    int has_iupac_in,
    int disposable_rows,
    int n_cand_models,
    const int* cand_extra_params,
    const double* cand_pi,
    const double* cand_ev,
    const double* cand_U,
    const double* cand_Uinv,
    const char* const* taxon_names,
    int collapse_polytomies,
    double min_support_collapse,
    const int* times,      // [N] how often every row occurs in the whole alignment
    int n_copies,          // rows N .. N + n_copies - 1 (named too) repeat rows copy_of[k], of sequences that occur more than once
    const int* copy_of
) {
    g_last_phylo = LastPhyloResult{};
    if (N < 3 || M <= 0 || P_pat <= 0 || (S_dim != 4 && S_dim != 20)) return 1;
    std::vector<int> of;
    if (!read_copies(N, n_copies, copy_of, of)) return 1;
    std::vector<std::string> names(taxon_names, taxon_names + N + n_copies);
    try {
        auto infer = [&](auto states) {
            return cladon::pathml::infer_ml_tree_quotient<decltype(states)::value>(
                N, M, P_pat, pat_rows, pat_weights, is_packed_dna4, has_iupac_in != 0,
                n_cand_models, cand_extra_params, cand_pi, cand_ev, cand_U, cand_Uinv,
                disposable_rows != 0, times, of
            );
        };
        const auto best = S_dim == 4 ? infer(std::integral_constant<int, 4>{}) : infer(std::integral_constant<int, 20>{});
        g_last_phylo.newick = best.tree.to_newick(names, collapse_polytomies != 0, min_support_collapse);
        g_last_phylo.loglik = best.ll;
        g_last_phylo.c_hac = 1.0;
        g_last_phylo.gamma_alpha = best.alpha;
        g_last_phylo.mu_indel = 0.0;
        g_last_phylo.n_nni = best.interchanges;
        g_last_phylo.n_spr = best.regrafts;
        g_last_phylo.best_model_idx = best.model;
        g_last_phylo.used_pathml = 1;
        g_last_phylo.used_R = 4;
        return 0;
#ifdef CLADON_CUDA
    } catch (const cladon::pathml::device::Unavailable&) {
        return 2;
#endif
    } catch (const std::exception&) {
        return 1;
    }
}

int cladon_column_classes(int n, int m, const uint8_t* raw, int* index, int* counts) {
    if (n <= 0 || m <= 0 || !raw || !index || !counts) return -1;
    try {
#ifdef _OPENMP
        const int max_t = std::max(1, omp_get_max_threads());
#else
        const int max_t = 1;
#endif
        if ((size_t)n * m >= 524288 && m >= 512 && max_t > 1) {
            const int n_chunks = std::min(max_t, m / 128);
            std::vector<std::vector<int>> c_idx(n_chunks), c_cnt(n_chunks);
#ifdef _OPENMP
            #pragma omp parallel for schedule(static) num_threads(n_chunks)
#endif
            for (int ci = 0; ci < n_chunks; ++ci) {
                const int c0 = (int)((size_t)ci * m / n_chunks);
                const int c1 = (int)((size_t)(ci + 1) * m / n_chunks);
                const int len = c1 - c0;
                auto& li = c_idx[ci];
                auto& lc = c_cnt[ci];
                li.resize(len);
                lc.resize(len);
                for (int k = 0; k < len; ++k) li[k] = c0 + k;
                struct Pref { int b, e, row; };
                std::vector<Pref> stk{{0, len, 0}};
                std::vector<int> sc(len);
                int lp = 0;
                while (!stk.empty()) {
                    auto [b, e, row] = stk.back();
                    stk.pop_back();
                    while (e - b > 1 && row < n) {
                        const uint8_t* r = raw + (size_t)row * (size_t)m;
                        int next[32]{};
                        for (int k = b; k < e; ++k) ++next[std::min<int>(31, r[li[k]])];
                        ++row;
                        if (next[std::min<int>(31, r[li[b]])] == e - b) continue;
                        int pos = e;
                        for (int s = 31; s >= 0; --s) if (next[s]) {
                            stk.push_back({pos - next[s], pos, row});
                            pos -= next[s];
                            next[s] = pos;
                        }
                        for (int k = b; k < e; ++k) sc[next[std::min<int>(31, r[li[k]])]++] = li[k];
                        std::copy(sc.begin() + b, sc.begin() + e, li.begin() + b);
                        e = b;
                    }
                    if (b < e) {
                        li[lp] = li[b];
                        lc[lp++] = e - b;
                    }
                }
                li.resize(lp);
                lc.resize(lp);
            }
            std::vector<int> m_rep, m_w;
            for (int ci = 0; ci < n_chunks; ++ci) {
                m_rep.insert(m_rep.end(), c_idx[ci].begin(), c_idx[ci].end());
                m_w.insert(m_w.end(), c_cnt[ci].begin(), c_cnt[ci].end());
            }
            return weighted_column_classes_rt(31, n, m, raw, nullptr, nullptr, (int)m_rep.size(), m_rep.data(), m_w.data(), index, counts);
        }
        return cladon::pathml::column_classes<31>(n, m, raw, index, counts);
    } catch (const std::exception&) {
        return -1;
    }
}
// Maximum-likelihood tree with branch supports. Nucleotide and protein alignments of every size take the same search
// (cladon_tree_search.hpp); the optional indel channel and the optional structure-aware 20-class mixture add likelihood channels to it
// (cladon_multichannel_pathml.hpp).
int cladon_infer_tree(
    int N, int M, int S_dim,
    const uint8_t* aln,
    const int* col_struct_cls,
    int n_cand_models,            // >= 1; the best is chosen by BIC
    const int* cand_extra_params, // [n_cand_models] extra free params for BIC (0 for LG/WAG/JTT/Q.pfam, 19 for +F)
    const double* cand_pi,        // [n_cand_models * S_dim]
    const double* cand_ev,        // [n_cand_models * S_dim]
    const double* cand_U,         // [n_cand_models * S_dim * S_dim]
    const double* cand_Uinv,      // [n_cand_models * S_dim * S_dim]
    const double* c20_pi, const double* c20_ev, const double* c20_U, const double* c20_Uinv,
    const char* const* taxon_names,
    int use_indel_model,
    int use_c20_model,
    int collapse_polytomies,
    double min_support_collapse,
    const int* times, int n_copies, const int* copy_of      // as for cladon_infer_tree_quotient
) {
    g_last_phylo = LastPhyloResult{};
    if (N < 3 || M <= 0) return 1;
    std::vector<int> of;
    if (!read_copies(N, n_copies, copy_of, of)) return 1;
    std::vector<std::string> names(taxon_names, taxon_names + N + n_copies);

    const bool has_c20_req = (use_c20_model && S_dim == 20 && c20_pi && col_struct_cls);
    cladon::pathml::IndelChannelData ind_ch;
    if (use_indel_model) ind_ch = cladon::pathml::extract_internal_indels(N, M, S_dim, aln, times);
    const bool use_mc = has_c20_req || (ind_ch.M_ind > 0);

    if (S_dim == 4 || S_dim == 20) try {
        cladon::pathml::InferredTree best;
        if (!use_mc) {
            auto infer = [&](auto states) {
                return cladon::pathml::infer_ml_tree<decltype(states)::value>(
                    N, M, aln, n_cand_models, cand_extra_params, cand_pi, cand_ev, cand_U, cand_Uinv, times, of);
            };
            best = (S_dim == 4) ? infer(std::integral_constant<int, 4>{}) : infer(std::integral_constant<int, 20>{});
        } else {
            cladon::pathml::MultiChannelConfig cfg;
            cfg.has_c20 = has_c20_req;
            cfg.col_struct_cls = col_struct_cls;
            cfg.c20_pi = c20_pi;
            cfg.c20_ev = c20_ev;
            cfg.c20_U = c20_U;
            cfg.c20_Uinv = c20_Uinv;
            cfg.indel = std::move(ind_ch);
            auto infer_mc = [&](auto states) {
                return cladon::pathml::infer_multichannel_ml_tree<decltype(states)::value>(
                    N, M, aln, n_cand_models, cand_extra_params, cand_pi, cand_ev, cand_U, cand_Uinv, cfg, of);
            };
            best = (S_dim == 4) ? infer_mc(std::integral_constant<int, 4>{}) : infer_mc(std::integral_constant<int, 20>{});
        }
        g_last_phylo.newick = best.tree.to_newick(names, collapse_polytomies != 0, min_support_collapse);
        g_last_phylo.loglik = best.ll;
        g_last_phylo.c_hac = 1.0;
        g_last_phylo.gamma_alpha = best.alpha;
        g_last_phylo.mu_indel = best.mu_indel;
        g_last_phylo.n_nni = best.interchanges;
        g_last_phylo.n_spr = best.regrafts;
        g_last_phylo.best_model_idx = best.model;
        g_last_phylo.used_c20 = best.used_c20;
        g_last_phylo.used_indel = best.used_indel;
        g_last_phylo.used_pathml = 1;
        g_last_phylo.used_R = 4;
        return 0;
#ifdef CLADON_CUDA
    } catch (const cladon::pathml::device::Unavailable&) {
        return 2;
#endif
    } catch (const std::exception&) {
        return 1;
    }
    return 1;
}


// Joint edge-proportional partitioned ML tree inference (also supports -t starting tree & -g constraints).
int cladon_infer_partitioned_tree(
    int N,
    int n_parts,
    const int* part_M,
    const int* part_S,
    const int64_t* part_aln_off,
    const uint8_t* part_aln,
    const int* part_n_cand,
    const int* part_cand_off,
    const int* cand_extra,
    const int64_t* cand_pi_off,
    const int64_t* cand_mat_off,
    const double* cand_pi,
    const double* cand_ev,
    const double* cand_U,
    const double* cand_Uinv,
    const int* part_fit_gtr,
    int has_init_edges,
    const int* init_u,
    const int* init_v,
    const double* init_bl,
    int n_constr,
    int n_words,
    const uint64_t* constr_mask,
    const uint64_t* constr_side,
    const char* const* taxon_names,
    int collapse_polytomies,
    double min_support_collapse,
    double* out_part_stats
) {
    g_last_phylo = LastPhyloResult{};
    if (N < 3 || n_parts < 1) return 1;
    std::vector<std::string> names(N);
    for (int i = 0; i < N; ++i) names[i] = taxon_names[i];

    try {
        bool all_dna = true;
        int concat_M = 0;
        std::vector<cladon::pathml::PartitionInputDesc> parts(n_parts);
        for (int p = 0; p < n_parts; ++p) {
            if (part_S[p] != 4) all_dna = false;
            concat_M += part_M[p];
            const int c0 = part_cand_off[p];
            parts[p].M = part_M[p];
            parts[p].S = part_S[p];
            parts[p].aln = part_aln + part_aln_off[p];
            parts[p].n_cand = part_n_cand[p];
            parts[p].fit_gtr = part_fit_gtr[p];
            parts[p].cand_extra = cand_extra + c0;
            parts[p].cand_pi_off = cand_pi_off + c0;
            parts[p].cand_mat_off = cand_mat_off + c0;
            parts[p].cand_pi = cand_pi;
            parts[p].cand_ev = cand_ev;
            parts[p].cand_U = cand_U;
            parts[p].cand_Uinv = cand_Uinv;
        }
        // All partitions side by side: parsimony screens moves, and builds the starting tree where none is given, on these.
        std::vector<uint8_t> concat_aln((size_t)N * (size_t)concat_M);
        for (int i = 0; i < N; ++i) {
            int col_off = 0;
            for (int p = 0; p < n_parts; ++p) {
                const int Mp = part_M[p];
                const uint8_t* src = part_aln + part_aln_off[p] + (size_t)i * Mp;
                uint8_t* dst = concat_aln.data() + (size_t)i * concat_M + col_off;
                if (all_dna || part_S[p] == 20) {
                    std::memcpy(dst, src, (size_t)Mp);
                } else {
                    // DNA partition inside mixed DNA+protein proxy: map bases 0..3 -> 0..3, IUPAC/gap -> 20
                    for (int c = 0; c < Mp; ++c) dst[c] = (src[c] < 4) ? src[c] : 20u;
                }
                col_off += Mp;
            }
        }

        UnrootedTree T_init;
        const UnrootedTree* T_init_ptr = nullptr;
        if (has_init_edges && init_u && init_v && init_bl) {
            T_init.init_star_or_empty(N);
            const int E = 2 * N - 3;
            T_init.edges.resize(E);
            for (int e = 0; e < E; ++e) {
                T_init.edges[e] = {init_u[e], init_v[e], std::clamp(init_bl[e], 1e-7, 10.0), 1.0};
            }
            T_init.rebuild_adj();
            T_init_ptr = &T_init;
        }

        cladon::pathml::ConstraintSet cset;
        cset.init(N, n_constr, n_words, constr_mask, constr_side);
        const cladon::pathml::ConstraintSet* cptr = cset.active() ? &cset : nullptr;

        const auto best = all_dna
            ? cladon::pathml::infer_partitioned_ml_tree_impl<4>(N, parts, concat_aln.data(), concat_M, T_init_ptr, cptr, true)
            : cladon::pathml::infer_partitioned_ml_tree_impl<20>(N, parts, concat_aln.data(), concat_M, T_init_ptr, cptr, true);

        const std::vector<uint8_t>* prot_ptr = best.protected_edges.empty() ? nullptr : &best.protected_edges;
        g_last_phylo.newick = best.tree.to_newick(names, collapse_polytomies != 0, min_support_collapse, prot_ptr);
        g_last_phylo.loglik = best.ll;
        g_last_phylo.c_hac = 1.0;
        g_last_phylo.gamma_alpha = best.alpha;
        g_last_phylo.mu_indel = 0.0;
        g_last_phylo.n_nni = best.interchanges;
        g_last_phylo.n_spr = best.regrafts;
        g_last_phylo.used_pathml = 1;
        g_last_phylo.used_R = 4;
        if (out_part_stats) {
            for (size_t k = 0; k < best.part_stats.size(); ++k) out_part_stats[k] = best.part_stats[k];
        }
        return 0;
#ifdef CLADON_CUDA
    } catch (const cladon::pathml::device::Unavailable&) {
        return 2;
#endif
    } catch (const std::exception&) {
        return 1;
    }
}


const char* cladon_phylo_get_newick(double* out_stats4, int* out_counts7) {
    if (out_stats4) {
        out_stats4[0] = g_last_phylo.loglik;
        out_stats4[1] = g_last_phylo.c_hac;
        out_stats4[2] = g_last_phylo.gamma_alpha;
        out_stats4[3] = g_last_phylo.mu_indel;
    }
    if (out_counts7) {
        out_counts7[0] = g_last_phylo.n_nni;
        out_counts7[1] = g_last_phylo.n_spr;
        out_counts7[2] = g_last_phylo.used_c20;
        out_counts7[3] = g_last_phylo.used_indel;
        out_counts7[4] = g_last_phylo.best_model_idx;
        out_counts7[5] = g_last_phylo.used_pathml;
        out_counts7[6] = g_last_phylo.used_R;
    }
    g_ret_str = g_last_phylo.newick;
    return g_ret_str.c_str();
}

#ifndef CLADON_CUDA

// Zero-PyTorch Native C++20 Multi-ISA CLADON-ESM35 CPU protein encoder (FFI exception-safe)
int cladon_esm35_init(const float* f32_blob, int64_t n_f32, const uint16_t* f16_blob, int64_t n_f16) {
    try {
        return cladon::esm35_cpu::init_weights(f32_blob, n_f32, f16_blob, n_f16);
    } catch (...) {
        return -99;
    }
}

int cladon_esm35_encode_batch(
    int N,
    const int64_t* offsets,
    const uint8_t* aa_flat,
    float* out_q3,
    float* out_h_f32,
    uint16_t* out_h_f16,
    float* out_qp,
    int precision_mode
) {
    try {
        return cladon::esm35_cpu::encode_batch(N, offsets, aa_flat, out_q3, out_h_f32, out_h_f16, out_qp, precision_mode);
    } catch (...) {
        return -99;
    }
}

int cladon_esm35_isa_level() {
    try {
        return cladon::esm35_cpu::detect_isa();
    } catch (...) {
        return 0;
    }
}

int cladon_cuda_driver_diag(int* out_status, int* out_sm_major, int* out_sm_minor) {
    const auto& api = cladon::cuda_drv::get_api(8);
    if (out_status) *out_status = api.diag_code;
    if (out_sm_major) *out_sm_major = api.sm_major;
    if (out_sm_minor) *out_sm_minor = api.sm_minor;
    return api.ok ? 1 : 0;
}

int cladon_esm35_cuda_available(const char* fatbin_path) {
    try {
        return cladon::esm35_cuda::cuda_available(fatbin_path);
    } catch (...) {
        return 0;
    }
}

int cladon_esm35_cuda_init(
    const char* fatbin_path,
    const float* f32_blob, int64_t n_f32,
    const uint16_t* f16_blob, int64_t n_f16
) {
    try {
        return cladon::esm35_cuda::init_weights(fatbin_path, f32_blob, n_f32, f16_blob, n_f16);
    } catch (...) {
        return -99;
    }
}

int cladon_esm35_cuda_encode_batch(
    int N, const int64_t* offsets, const uint8_t* aa_flat,
    float* out_q3, float* out_h_f32, uint16_t* out_h_f16, float* out_qp
) {
    try {
        return cladon::esm35_cuda::encode_batch(N, offsets, aa_flat, out_q3, out_h_f32, out_h_f16, out_qp);
    } catch (...) {
        return -99;
    }
}

int64_t cladon_esm35_cuda_vram_bytes() {
    try {
        return cladon::esm35_cuda::allocated_vram_bytes();
    } catch (...) {
        return 0;
    }
}

int cladon_msa_cuda_init(const char* fatbin_path) {
    try {
        return cladon::msa_cuda::init_module(fatbin_path);
    } catch (...) {
        return 0;
    }
}

int64_t cladon_msa_cuda_vram_bytes() {
    try {
        return cladon::msa_cuda::allocated_vram_bytes();
    } catch (...) {
        return 0;
    }
}

#endif

} // extern "C"
