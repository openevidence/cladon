#include <chrono>
#include "cladon_encoder.hpp"
#include "cladon_msa_core.hpp"
#include "cladon_phylo_core.hpp"
#include "cladon_tree_search.hpp"
#include "cladon_unified_msa.hpp"
#include "cladon_esm35_cpu.hpp"
#include "cladon_esm35_cuda_host.hpp"
#include <atomic>
#include <mutex>
#include <memory>
#include <cstring>
#include <functional>

using namespace cladon;

static std::mutex g_enc_mtx;
static CladonHybridEncoder g_encoder;
static std::string g_loaded_path;

static thread_local std::string g_ret_str;

struct LastMSAResult {
    int N = 0;
    int M = 0;
    std::vector<int32_t> aln_pos;
    std::vector<float> col_gamma;
    float em_delta1 = 0, em_eps1 = 0, em_delta2 = 0, em_eps2 = 0;
    float mean_beta_ka = 1.0f;
    float rejected_rearr_frac = 0.0f;
};
static thread_local LastMSAResult g_last_msa;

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

extern "C" {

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

    // When K == 1, |S_6^1| = 720 <= 1000 so enumerate the entire finite group S_6 exhaustively (R = 719, zero MC noise);
    // for K >= 2, |S_6^K| >= 518,400 so sample 999 non-identity tuples from the product lattice R = clamp(199 / K, 15, 199).
    const int R = (n_valid == 1) ? 719 : std::clamp(199 / n_valid, 15, 199);
    std::vector<std::vector<double>> tbl(n_pairs, std::vector<double>(R + 1, 0.0));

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
    const int n_tasks = (int)tasks.size();
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 1)
#endif
    for (int t = 0; t < n_tasks; ++t) {
        const auto& tk = tasks[t];
        tbl[tk.idx][tk.slot] = eval_pair_perm(tk.idx, all_s6[tk.perm_id]);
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
    int first_valid = -1;
    for (int idx = 0; idx < n_pairs; ++idx) {
        if (!valid_p[idx]) continue;
        if (first_valid < 0) first_valid = idx;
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

    const int N_MC = (n_valid == 1) ? R : 999;
    int exceed = 0;
    for (int g = 0; g < N_MC; ++g) {
        double sg = 0.0;
        if (n_valid == 1) {
            sg = tbl[first_valid][g + 1];
        } else {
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
        }
        if (sg >= s_obs - 1e-9) exceed++;
    }

    const double p_val = (double)(1 + exceed) / (double)(1 + N_MC);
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

// Index distinct alignment columns and integer multiplicities (preserving separate gap & ambiguity codes 0..21).
int cladon_column_classes(int n, int m, const uint8_t* raw, int* index, int* counts) {
    if (n <= 0 || m <= 0 || !raw || !index || !counts) return -1;
    try {
        return cladon::pathml::column_classes<21>(n, m, raw, index, counts);
    } catch (const std::exception&) {
        return -1;
    }
}
// Maximum-likelihood tree with branch supports. Nucleotide and protein alignments of every size take the same search
// (cladon_tree_search.hpp); the optional indel channel and the optional structure-aware 20-class mixture use the engine of
// cladon_phylo_core.hpp, which starts from distance trees.
int cladon_infer_tree(
    int N, int M, int S_dim,
    const uint8_t* aln,
    const double* col_gamma,
    const int* col_struct_cls,
    const double* dist_init,      // [N * N], for N = 2 and the optional models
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
    double min_support_collapse
) {
    g_last_phylo = LastPhyloResult{};
    std::vector<std::string> names(N);
    for (int i = 0; i < N; ++i) names[i] = taxon_names[i];

    if (N <= 2) {
        UnrootedTree T;
        T.init_star_or_empty(N);
        if (N == 2) {
            T.edges.push_back({0, 1, dist_init ? std::max(1e-5, dist_init[1]) : 0.1, 1.0});
            T.rebuild_adj();
        }
        g_last_phylo.newick = T.to_newick(names, false, 0.0);
        return 0;
    }

    const bool has_c20_req = (use_c20_model && S_dim == 20 && c20_pi && col_struct_cls);
    PhyloMLEngine eng;
    if (use_indel_model) eng.setup_patterns(N, M, S_dim, aln, col_gamma, nullptr, nullptr, true); // are there informative gaps?
    if (!has_c20_req && !eng.has_aux_indel && (S_dim == 4 || S_dim == 20)) try {
        eng = PhyloMLEngine{};
        auto infer = [&](auto states) {
            return cladon::pathml::infer_ml_tree<decltype(states)::value>(N, M, aln, n_cand_models, cand_extra_params, cand_pi, cand_ev, cand_U, cand_Uinv);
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
        return 2;  // allow the caller to use the CPU implementation instead
#endif
    } catch (const std::exception&) {
        return 1;
    }

    // 1. Initial Tree: exact BIONJ (N <= 1200) or recursive sqrt(N) Landmark-BIONJ (N > 1200)
    UnrootedTree T;
    if (dist_init && N <= 1200) {
        T = build_bionj(N, dist_init);
    } else {
        T = build_fast_large_tree(N, M, S_dim, aln, cand_pi);
    }

    // 2. Setup Felsenstein ML Engine (lean uint8 tips + FP32 internal CLVs for N > 2000!)
    FILE* stage_fp = nullptr;
    auto stage_t0 = std::chrono::steady_clock::now();
    auto stage_tprev = stage_t0;
    if (const char* slp = std::getenv("CLADON_STAGE_LOG"); slp && slp[0]) {
        stage_fp = std::fopen(slp, "w");
    }
    auto log_stage = [&](const char* name, double ll_val, int64_t c1 = 0, int64_t c2 = 0) {
        if (!stage_fp) return;
        auto now = std::chrono::steady_clock::now();
        double dt = std::chrono::duration<double>(now - stage_tprev).count();
        double el = std::chrono::duration<double>(now - stage_t0).count();
        std::fprintf(stage_fp, "STAGE\t%s\t%.4f\t%.4f\t%.6f\t%lld\t%lld\n", name, dt, el, ll_val, (long long)c1, (long long)c2);
        std::fflush(stage_fp);
        stage_tprev = now;
    };
    eng.stage_log_fp = stage_fp;
    eng.stage_t0 = stage_t0;
    auto load_cand = [&](int cid) {
        eng.model.S = S_dim;
        eng.model.pi.assign(cand_pi + (size_t)cid * S_dim, cand_pi + (size_t)(cid + 1) * S_dim);
        eng.model.evals.assign(cand_ev + (size_t)cid * S_dim, cand_ev + (size_t)(cid + 1) * S_dim);
        eng.model.U.assign(cand_U + (size_t)cid * S_dim * S_dim, cand_U + (size_t)(cid + 1) * S_dim * S_dim);
        eng.model.Uinv.assign(cand_Uinv + (size_t)cid * S_dim * S_dim, cand_Uinv + (size_t)(cid + 1) * S_dim * S_dim);
    };
    load_cand(0);

    bool large_n = (N > 2000);
    int best_cid = 0;
    double alpha_init = 1.0;
    std::vector<int> col_rate_cls;
    std::vector<double> cat8_rates;

    // 3a. For N > 1200, run 128-taxon backbone BIC model selection (and initial Gamma alpha estimate)
    //     BEFORE BME-SPR so spectral CTMC profile distances use the selected substitution model and alpha!
    if (N > 1200 && n_cand_models > 1 && !(use_c20_model && S_dim == 20 && c20_pi && col_struct_cls)) {
        int sub_n = 128;
        std::vector<uint8_t> sub_aln((size_t)sub_n * M);
        for (int i = 0; i < sub_n; ++i) {
            int src = (int)((int64_t)i * N / sub_n);
            std::memcpy(sub_aln.data() + (size_t)i * M, aln + (size_t)src * M, (size_t)M);
        }
        UnrootedTree T_sub = build_fast_large_tree(sub_n, M, S_dim, sub_aln.data(), cand_pi);
        PhyloMLEngine sub_eng;
        sub_eng.R = 4;
        PhyloMLEngine::make_gamma4_rates(1.0, sub_eng.cat_rates, sub_eng.cat_weights, 4);
        sub_eng.setup_patterns(sub_n, M, S_dim, sub_aln.data(), col_gamma, nullptr);
        sub_eng.has_aux_indel = false;
        sub_eng.alloc_clvs(T_sub);
        double best_bic = 1e300;
        double logM = std::log((double)std::max(2, M));
        for (int cid = 0; cid < n_cand_models; ++cid) {
            sub_eng.model.S = S_dim;
            sub_eng.model.pi.assign(cand_pi + (size_t)cid * S_dim, cand_pi + (size_t)(cid + 1) * S_dim);
            sub_eng.model.evals.assign(cand_ev + (size_t)cid * S_dim, cand_ev + (size_t)(cid + 1) * S_dim);
            sub_eng.model.U.assign(cand_U + (size_t)cid * S_dim * S_dim, cand_U + (size_t)(cid + 1) * S_dim * S_dim);
            sub_eng.model.Uinv.assign(cand_Uinv + (size_t)cid * S_dim * S_dim, cand_Uinv + (size_t)(cid + 1) * S_dim * S_dim);
            sub_eng.invalidate_all();
            double ll_c = sub_eng.edge_loglik(T_sub, 0, T_sub.edges[0].length);
            int k_ex = cand_extra_params ? cand_extra_params[cid] : 0;
            double bic = -2.0 * ll_c + (double)k_ex * logM;
            if (bic < best_bic) { best_bic = bic; best_cid = cid; }
        }
        load_cand(best_cid);
        sub_eng.model = eng.model;
        // Quick 4-step golden-section alpha estimate on the 128-taxon backbone for spectral distance inversion
        double a_lo = std::log(0.2), a_hi = std::log(6.0);
        constexpr double GR = 0.6180339887498949;
        auto eval_sa = [&](double la) -> double {
            PhyloMLEngine::make_gamma4_rates(std::exp(la), sub_eng.cat_rates, sub_eng.cat_weights, 4);
            sub_eng.invalidate_all();
            return sub_eng.edge_loglik(T_sub, 0, T_sub.edges[0].length);
        };
        double x1 = a_hi - GR * (a_hi - a_lo), x2 = a_lo + GR * (a_hi - a_lo);
        double f1 = eval_sa(x1), f2 = eval_sa(x2);
        for (int it = 0; it < 4; ++it) {
            if (f1 > f2) { a_hi = x2; x2 = x1; f2 = f1; x1 = a_hi - GR * (a_hi - a_lo); f1 = eval_sa(x1); }
            else         { a_lo = x1; x1 = x2; f1 = f2; x2 = a_lo + GR * (a_hi - a_lo); f2 = eval_sa(x2); }
        }
        alpha_init = std::exp(0.5 * (a_lo + a_hi));
        if (large_n) {
            // Polish backbone branches once and assign each site to 1 of 8 discrete Gamma-quantile rates (CAT8, R=1)
            PhyloMLEngine::make_gamma4_rates(alpha_init, sub_eng.cat_rates, sub_eng.cat_weights, 4);
            sub_eng.invalidate_all();
            for (int e = 0; e < (int)T_sub.edges.size(); ++e) sub_eng.optimize_branch(T_sub, e, 2);
            std::vector<double> r_hat;
            sub_eng.compute_col_post_mean_rates(T_sub, r_hat);
            std::vector<double> cat8_w;
            PhyloMLEngine::make_gamma4_rates(alpha_init, cat8_rates, cat8_w, 20);
            col_rate_cls.resize(M, 0);
            for (int c = 0; c < M; ++c) {
                int best_rc = 0;
                double best_d = std::fabs(std::log(std::max(r_hat[c], 1e-4)) - std::log(std::max(cat8_rates[0], 1e-4)));
                for (int rc = 1; rc < (int)cat8_rates.size(); ++rc) {
                    double d = std::fabs(std::log(std::max(r_hat[c], 1e-4)) - std::log(std::max(cat8_rates[rc], 1e-4)));
                    if (d < best_d) { best_d = d; best_rc = rc; }
                }
                col_rate_cls[c] = best_rc;
            }
        }
    }

    const bool use_cat8 = (large_n && !col_rate_cls.empty() && !has_c20_req);
    eng.setup_patterns(
        N, M, S_dim, aln, col_gamma,
        has_c20_req ? col_struct_cls : nullptr,
        use_cat8 ? col_rate_cls.data() : nullptr,
        use_indel_model != 0
    );
    eng.R = use_cat8 ? 1 : (large_n ? 2 : 4);
    eng.has_cat8 = use_cat8;
    if (use_cat8) eng.cat8_rates = cat8_rates;
    PhyloMLEngine::make_gamma4_rates(alpha_init, eng.cat_rates, eng.cat_weights, eng.R);

    if (use_c20_model && S_dim == 20 && c20_pi && col_struct_cls) {
        eng.has_c20 = true;
        eng.c20_models.resize(20);
        for (int s = 0; s < 20; ++s) {
            eng.c20_models[s].S = 20;
            eng.c20_models[s].pi.assign(c20_pi + s * 20, c20_pi + (s + 1) * 20);
            eng.c20_models[s].evals.assign(c20_ev + s * 20, c20_ev + (s + 1) * 20);
            eng.c20_models[s].U.assign(c20_U + s * 400, c20_U + (s + 1) * 400);
            eng.c20_models[s].Uinv.assign(c20_Uinv + s * 400, c20_Uinv + (s + 1) * 400);
        }
    }

    // 3b. For N > 1200, run BME-SPR now (before allocating full-tree ML CLVs to keep peak RAM minimal).
    if (N > 1200) {
        bme_refine_large_tree(T, M, S_dim, aln, &eng.model, 4, 10, alpha_init);
    }
    if (!eng.use_f32_clv && (size_t)(2 * N) * 2ULL * (size_t)eng.P * (size_t)eng.R * (size_t)S_dim * sizeof(double) > (2ULL << 30)) {
        eng.use_f32_clv = true;
    }
    eng.alloc_clvs(T);

    // 4. For N <= 1200, run BIC model selection on the start tree.
    if (N <= 1200 && n_cand_models > 1 && !eng.has_c20) {
        double best_bic = 1e300;
        double logM = std::log((double)std::max(2, M));
        for (int cid = 0; cid < n_cand_models; ++cid) {
            load_cand(cid);
            eng.invalidate_all();
            double ll_c = eng.edge_loglik(T, 0, T.edges[0].length);
            int k_ex = cand_extra_params ? cand_extra_params[cid] : 0;
            double bic = -2.0 * ll_c + (double)k_ex * logM;
            if (bic < best_bic) { best_bic = bic; best_cid = cid; }
        }
        load_cand(best_cid);
        eng.invalidate_all();
    }

    if (N > 128 && N <= 1200) {
        bme_refine_large_tree(T, M, S_dim, aln, &eng.model, (N > 1000) ? 4 : 2, 10, alpha_init);
        eng.invalidate_all();
    }
    if (N >= 16 && !large_n) {
        double ll_bionj = 0.0;
        for (int p = 0; p < 2; ++p) for (int e = 0; e < (int)T.edges.size(); ++e) ll_bionj = eng.optimize_branch(T, e, 2);
        int tb_nni = (eng.P <= 32768) ? 8 : 1;
        for (int r = 0; r < tb_nni; ++r) { double prev = ll_bionj; int sw = eng.nni_sweep(T, ll_bionj, false); if (sw == 0 || (ll_bionj - prev) <= std::max(1e-2, 1e-5 * std::fabs(ll_bionj))) break; }
        UnrootedTree T_mp = build_fitch_mp_tree(N, M, S_dim, aln);
        if ((int)T_mp.edges.size() == (int)T.edges.size()) {
            eng.invalidate_all();
            double ll_mp = 0.0;
            for (int p = 0; p < 2; ++p) for (int e = 0; e < (int)T_mp.edges.size(); ++e) ll_mp = eng.optimize_branch(T_mp, e, 2);
            for (int r = 0; r < tb_nni; ++r) { double prev = ll_mp; int sw = eng.nni_sweep(T_mp, ll_mp, false); if (sw == 0 || (ll_mp - prev) <= std::max(1e-2, 1e-5 * std::fabs(ll_mp))) break; }
            if (ll_mp > ll_bionj) T = std::move(T_mp);
            eng.invalidate_all();
        }
    }
    g_last_phylo.best_model_idx = best_cid;

    // 5. Initial branch polish + Gamma alpha & mu_indel ML optimization at EVERY N (removed N <= 500 gate!)
    double cur_ll = 0.0;
    int init_it = large_n ? 1 : 3;
    for (int e = 0; e < (int)T.edges.size(); ++e) cur_ll = eng.optimize_branch(T, e, init_it);

    double best_alpha = alpha_init;
    if (!use_cat8) {
        double a_lo = std::log(0.15), a_hi = std::log(8.0);
        constexpr double GR = 0.6180339887498949;
        auto eval_alpha = [&](double la) -> double {
            double a = std::exp(la);
            PhyloMLEngine::make_gamma4_rates(a, eng.cat_rates, eng.cat_weights, eng.R);
            eng.invalidate_all();
            return eng.edge_loglik(T, 0, T.edges[0].length);
        };
        double x1 = a_hi - GR * (a_hi - a_lo), x2 = a_lo + GR * (a_hi - a_lo);
        double f1 = eval_alpha(x1), f2 = eval_alpha(x2);
        int g_it = large_n ? 4 : 7;
        for (int it = 0; it < g_it; ++it) {
            if (f1 > f2) { a_hi = x2; x2 = x1; f2 = f1; x1 = a_hi - GR * (a_hi - a_lo); f1 = eval_alpha(x1); }
            else         { a_lo = x1; x1 = x2; f1 = f2; x2 = a_lo + GR * (a_hi - a_lo); f2 = eval_alpha(x2); }
        }
        best_alpha = std::exp(0.5 * (a_lo + a_hi));
        PhyloMLEngine::make_gamma4_rates(best_alpha, eng.cat_rates, eng.cat_weights, eng.R);
        eng.invalidate_all();
        cur_ll = eng.edge_loglik(T, 0, T.edges[0].length);
    }

    // Hobolth-Jensen (2005) exact spectral-integral EM for DNA/RNA GTR exchangeabilities
    if (S_dim == 4 && !eng.has_c20 && !eng.has_cat8) {
        eng.optimize_gtr_em(T, 4);
        cur_ll = eng.edge_loglik(T, 0, T.edges[0].length);
    }

    if (eng.has_aux_indel) {
        double m_lo = std::log(0.005), m_hi = std::log(0.80);
        constexpr double GR = 0.6180339887498949;
        auto eval_mu = [&](double lm) -> double {
            eng.mu_indel = std::exp(lm);
            std::fill(eng.ind_valid.begin(), eng.ind_valid.end(), 0);
            return eng.edge_loglik(T, 0, T.edges[0].length);
        };
        double x1 = m_hi - GR * (m_hi - m_lo), x2 = m_lo + GR * (m_hi - m_lo);
        double f1 = eval_mu(x1), f2 = eval_mu(x2);
        for (int it = 0; it < 6; ++it) {
            if (f1 > f2) { m_hi = x2; x2 = x1; f2 = f1; x1 = m_hi - GR * (m_hi - m_lo); f1 = eval_mu(x1); }
            else         { m_lo = x1; x1 = x2; f1 = f2; x2 = m_lo + GR * (m_hi - m_lo); f2 = eval_mu(x2); }
        }
        eng.mu_indel = std::exp(0.5 * (m_lo + m_hi));
        std::fill(eng.ind_valid.begin(), eng.ind_valid.end(), 0);
        cur_ll = eng.edge_loglik(T, 0, T.edges[0].length);
    }

    log_stage("starts_and_setup", cur_ll, N, M);
    // 6. Unified self-stopping ML NNI + O(1) zero-copy 2-hop SPR + self-widening lazy ML SPR
    int tot_nni = 0, tot_spr = 0;
    auto ll_tol = [&](double ll) -> double { return std::max(1e-3, 1e-7 * std::fabs(ll)); };
    bool cat_refreshed = false;
    auto run_nni_until_converged = [&](bool polish_first) {
        std::vector<uint8_t> dirty_e(T.edges.size(), 1);
        for (int r = 0; r < 64; ++r) {
            double prev_ll = cur_ll;
            int sw = eng.nni_sweep(T, cur_ll, polish_first && (r < 2), &dirty_e);
            tot_nni += sw;
            // On the named megascale CAT20 path (N > 2,000), refresh per-site rate classes on the full tree once NNI settles
            if (large_n && use_cat8 && !cat_refreshed && (r == 5 || sw == 0)) {
                cat_refreshed = true;
                std::vector<int> new_cls;
                eng.refresh_cat_rates_full_tree(T, cat8_rates, new_cls);
                std::fill(dirty_e.begin(), dirty_e.end(), 1);
                if ((int)new_cls.size() == M) {
                    eng.setup_patterns(
                        N, M, S_dim, aln, col_gamma,
                        (use_c20_model && S_dim == 20 && col_struct_cls) ? col_struct_cls : nullptr,
                        new_cls.data(),
                        use_indel_model != 0
                    );
                    eng.alloc_clvs(T);
                    cur_ll = eng.edge_loglik(T, 0, T.edges[0].length);
                    continue;
                }
            }
            if (sw == 0 || (cur_ll - prev_ll) <= ll_tol(cur_ll)) break;
        }
    };
    run_nni_until_converged(true);
    log_stage("initial_nni", cur_ll, tot_nni, 0);
    // Fast O(1) zero-copy 2-hop SPR sweep runs on EVERY size (both FP64 and named megascale FP32 CAT20!)
    {
        int spr2_cap = large_n ? 1000 : -1;
        for (int s = 0; s < (large_n ? 1 : 4); ++s) {
            double prev_ll = cur_ll;
            int mv = eng.spr2_sweep(T, cur_ll, spr2_cap);
            tot_spr += mv;
            if (mv == 0 || (cur_ll - prev_ll) <= std::max(1e-3, 1e-6 * std::fabs(cur_ll))) break;
            run_nni_until_converged(true);
        }
    }
    log_stage("spr2", cur_ll, tot_spr, 0);
    if (!large_n) {
        // Scale-invariant self-widening lazy ML-SPR starting at r=3 (beyond 2-hop SPR!),
        // widening r -> r+1 ONLY while the shell's gain exceeds max(1.0, 2e-5 * |LL|).
        int cur_rad = 3;
        int empty_shells = 0;
        const double spr_round_tol = std::max(1e-3, 1e-6 * std::fabs(cur_ll));
        for (;;) {
            double rad_start_ll = cur_ll;
            int rad_moves = 0;
            int64_t rad_evals = 0;
            std::vector<uint8_t> active((size_t)T.edges.size(), 1), next_active;
            for (int s = 0; s < 4; ++s) {
                double prev_ll = cur_ll;
                int min_r = (s == 0 && cur_rad > 3) ? cur_rad : 3;
                int mv = eng.spr_sweep(T, cur_ll, cur_rad, (s == 0) ? nullptr : &active, &next_active, min_r, &rad_evals);
                tot_spr += mv;
                rad_moves += mv;
                if (mv == 0 || (cur_ll - prev_ll) <= spr_round_tol) break;
                run_nni_until_converged(true);
                active.swap(next_active);
            }
            double rad_dll = cur_ll - rad_start_ll;
            if (stage_fp) { char rbuf[32]; std::snprintf(rbuf, sizeof(rbuf), "spr_r%d", cur_rad); log_stage(rbuf, cur_ll, rad_evals, rad_moves); }
            if (rad_moves == 0 || rad_dll <= std::max(1.0, 2e-5 * std::fabs(cur_ll))) {
                empty_shells++;
                if (empty_shells >= 2 || rad_evals > 4000) break;
            } else {
                empty_shells = 0;
            }
            cur_rad++;
        }
    }

    log_stage("spr_done", cur_ll, tot_spr, tot_nni);
    // Re-polish Gamma alpha after topology changes (skip redundant 2nd full pass on megascale N>2000)
    if (!large_n) {
        double lo = std::log(std::max(0.12, best_alpha * 0.4));
        double hi = std::log(std::min(12.0, best_alpha * 2.5));
        constexpr double GR = 0.6180339887498949;
        double best_a_mon = best_alpha, best_ll_mon = cur_ll;
        auto eval_a = [&](double la) -> double {
            PhyloMLEngine::make_gamma4_rates(std::exp(la), eng.cat_rates, eng.cat_weights, eng.R);
            eng.invalidate_all();
            double v = eng.edge_loglik(T, 0, T.edges[0].length);
            if (v > best_ll_mon) { best_ll_mon = v; best_a_mon = std::exp(la); }
            return v;
        };
        double x1 = hi - GR * (hi - lo), x2 = lo + GR * (hi - lo);
        double f1 = eval_a(x1), f2 = eval_a(x2);
        for (int it = 0; it < 5; ++it) {
            if (f1 > f2) { hi = x2; x2 = x1; f2 = f1; x1 = hi - GR * (hi - lo); f1 = eval_a(x1); }
            else         { lo = x1; x1 = x2; f1 = f2; x2 = lo + GR * (hi - lo); f2 = eval_a(x2); }
        }
        eval_a(0.5 * (lo + hi));
        best_alpha = best_a_mon;
        PhyloMLEngine::make_gamma4_rates(best_alpha, eng.cat_rates, eng.cat_weights, eng.R);
        eng.invalidate_all();
        if (S_dim == 4 && !eng.has_c20 && (tot_nni > 0 || tot_spr > 0)) {
            eng.optimize_gtr_em(T, 3);
        }
    }

    int fin_it = large_n ? 2 : 4;
    for (int e = 0; e < (int)T.edges.size(); ++e) cur_ll = eng.optimize_branch(T, e, fin_it);
    double c_hac = eng.compute_hac_and_supports(T);

    g_last_phylo.newick = T.to_newick(names, collapse_polytomies != 0, min_support_collapse);
    g_last_phylo.loglik = cur_ll;
    g_last_phylo.c_hac = c_hac;
    g_last_phylo.gamma_alpha = best_alpha;
    g_last_phylo.mu_indel = eng.mu_indel;
    g_last_phylo.n_nni = tot_nni;
    g_last_phylo.n_spr = tot_spr;
    g_last_phylo.used_c20 = eng.has_c20 ? 1 : 0;
    g_last_phylo.used_indel = eng.has_aux_indel ? 1 : 0;
    g_last_phylo.used_pathml = 0;
    g_last_phylo.used_R = eng.R;
    if (stage_fp) { log_stage("support_and_done", cur_ll, tot_nni, tot_spr); std::fclose(stage_fp); }
    return 0;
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

} // extern "C"
