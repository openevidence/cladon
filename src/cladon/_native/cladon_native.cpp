#include <chrono>
#include "cladon_encoder.hpp"
#include "cladon_msa_core.hpp"
#include "cladon_phylo_core.hpp"
#include "cladon_tree_search.hpp"
#include "cladon_plan7_kernel.hpp"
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

// Fast data-driven divergence bin selection by maximizing pre-KA diagonal expected log-odds on a strided
// subsample of residues (replaces the hand-drawn sketch-cosine -> t formula cleanly for any alphabet!).
static int select_divergence_bin_by_likelihood(
    int L1, int L2,
    const uint8_t* aa1, const uint8_t* aa2,
    const float* q3_1, const float* q3_2,
    int A_dim,
    const std::vector<std::vector<float>>& M_seq_tab,
    const std::vector<std::vector<float>>& M_3di_tab
) {
    int n_bins = (int)M_seq_tab.size();
    int Lmin = std::min(L1, L2);
    if (Lmin <= 0) return n_bins / 2;
    int step = std::max(1, Lmin / 64);
    int best_b = n_bins / 2;
    double best_ll = -1e30;
    for (int b = 0; b < n_bins; ++b) {
        const float* Mseq = M_seq_tab[b].data();
        const float* M3   = M_3di_tab.empty() ? nullptr : M_3di_tab[b].data();
        double ll = 0.0;
        for (int k = 0; k < Lmin; k += step) {
            int i = (int)((int64_t)k * L1 / Lmin);
            int j = (int)((int64_t)k * L2 / Lmin);
            if (aa1[i] < A_dim && aa2[j] < A_dim) {
                ll += std::log(std::max(Mseq[(size_t)aa1[i] * A_dim + aa2[j]], 1e-12f));
            }
            if (M3 && q3_1 && q3_2) {
                const float* q1 = q3_1 + (size_t)i * 20;
                const float* q2 = q3_2 + (size_t)j * 20;
                float d = 0.0f;
                for (int s = 0; s < 20; ++s) {
                    const float* mr = M3 + (size_t)s * 20;
                    float v = 0.0f;
                    for (int t = 0; t < 20; ++t) v += mr[t] * q2[t];
                    d += q1[s] * v;
                }
                ll += std::log(std::max(d, 1e-12f));
            }
        }
        if (ll > best_ll) { best_ll = ll; best_b = b; }
    }
    return best_b;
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
    #pragma omp parallel for schedule(dynamic)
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

int cladon_score_forward_block_null(
    int n_pairs,
    const int* u_ids, const int* v_ids,
    const int64_t* offsets,
    const uint8_t* aa_flat,
    const float* q3di_flat,
    const float* zperp_f32,
    const uint16_t* zperp_f16,
    const float* qpssm_flat,
    int A_dim,
    const double* pi_seq, const double* ev_seq, const double* U_seq, const double* Uinv_seq,
    const double* pi_3di, const double* ev_3di, const double* U_3di, const double* Uinv_3di,
    int D_emb,
    float rho_3di, float w_seq, float w_3di, float w_emb, float w_pssm,
    float d1, float e1, float d2, float e2,
    int mode,
    float* out_real,
    float* out_null,
    float* out_stats4
) {
    if (n_pairs <= 0) {
        if (out_stats4) { out_stats4[0] = 1.0f; out_stats4[1] = 0.0f; out_stats4[2] = 0.0f; out_stats4[3] = 0.0f; }
        return 0;
    }
    bool is_dna = (A_dim == 4);
    CTMCEigen m_seq, m_3di;
    m_seq.S = A_dim;
    m_seq.pi.assign(pi_seq, pi_seq + A_dim);
    m_seq.evals.assign(ev_seq, ev_seq + A_dim);
    m_seq.U.assign(U_seq, U_seq + A_dim * A_dim);
    m_seq.Uinv.assign(Uinv_seq, Uinv_seq + A_dim * A_dim);
    if (q3di_flat && pi_3di) {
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
    if (q3di_flat && pi_3di) {
        compute_M_ratio(m_3di, rho_3di * t_near, M_3di_n);
        compute_M_ratio(m_3di, rho_3di * t_far,  M_3di_f);
    }
    PairHMMParams prm{d1, e1, d2, e2};

    auto make_blocks = [](int L, int B, int* cuts) {
        for (int b = 0; b <= B; ++b) cuts[b] = (b * L) / B;
    };
    // Exclude sequences with < 5 canonical residues or homopolymers (every permutation is identical,
    // so pLM positional-encoding residuals must not create spurious permutation differences).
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

    // Helper for long pairs (Lu*Lv > 4M) using banded forward-backward without dense allocation
    auto score_long_perm = [&](int u, int v, const int* perm, int B) -> float {
        int64_t su = offsets[u], sv = offsets[v];
        int Lu = (int)(offsets[u + 1] - su), Lv = (int)(offsets[v + 1] - sv);
        int cuts[8];
        make_blocks(Lv, B, cuts);
        std::vector<uint8_t> aa2_p(Lv);
        std::vector<float> q3_2_p, qp_2_p, z32_2_p;
        std::vector<uint16_t> z16_2_p;
        if (q3di_flat) q3_2_p.resize((size_t)Lv * 20);
        if (qpssm_flat) qp_2_p.resize((size_t)Lv * 20);
        if (zperp_f32 && D_emb > 0) z32_2_p.resize((size_t)Lv * D_emb);
        if (zperp_f16 && D_emb > 0) z16_2_p.resize((size_t)Lv * D_emb);
        int dst = 0;
        for (int b = 0; b < B; ++b) {
            int pb = perm[b];
            for (int j = cuts[pb]; j < cuts[pb + 1]; ++j, ++dst) {
                aa2_p[dst] = aa_flat[sv + j];
                if (q3di_flat) std::memcpy(q3_2_p.data() + (size_t)dst * 20, q3di_flat + (size_t)(sv + j) * 20, 20 * sizeof(float));
                if (qpssm_flat) std::memcpy(qp_2_p.data() + (size_t)dst * 20, qpssm_flat + (size_t)(sv + j) * 20, 20 * sizeof(float));
                if (!z32_2_p.empty()) std::memcpy(z32_2_p.data() + (size_t)dst * D_emb, zperp_f32 + (size_t)(sv + j) * D_emb, (size_t)D_emb * sizeof(float));
                if (!z16_2_p.empty()) std::memcpy(z16_2_p.data() + (size_t)dst * D_emb, zperp_f16 + (size_t)(sv + j) * D_emb, (size_t)D_emb * sizeof(uint16_t));
            }
        }
        SparsePost spn = run_adaptive_pair_hmm(
            Lu, Lv, aa_flat + su, aa2_p.data(),
            q3di_flat ? (q3di_flat + (size_t)su * 20) : nullptr, q3di_flat ? q3_2_p.data() : nullptr,
            zperp_f32 ? (zperp_f32 + (size_t)su * D_emb) : nullptr, z32_2_p.empty() ? nullptr : z32_2_p.data(),
            zperp_f16 ? (zperp_f16 + (size_t)su * D_emb) : nullptr, z16_2_p.empty() ? nullptr : z16_2_p.data(),
            qpssm_flat ? (qpssm_flat + (size_t)su * 20) : nullptr, qpssm_flat ? qp_2_p.data() : nullptr,
            M_seq_n.data(), A_dim, M_3di_n.empty() ? nullptr : M_3di_n.data(), D_emb,
            w_seq, w_3di, w_emb, w_pssm, prm, 1e-2f, false, nullptr, nullptr, nullptr, nullptr, false
        );
        return spn.logZ;
    };

    if (mode == 1) {
        // 4 deterministic B=5 derangements (no fixed point, forward orientation preserved!)
        static constexpr int DER5[4][5] = {
            {2, 4, 0, 3, 1},
            {3, 0, 4, 1, 2},
            {4, 2, 0, 1, 3},
            {1, 3, 4, 0, 2},
        };
        static constexpr int ID5[5] = {0, 1, 2, 3, 4};
        #pragma omp parallel for schedule(dynamic)
        for (int idx = 0; idx < n_pairs; ++idx) {
            int u = u_ids[idx], v = v_ids[idx];
            int64_t su = offsets[u], sv = offsets[v];
            int Lu = (int)(offsets[u + 1] - su), Lv = (int)(offsets[v + 1] - sv);
            if (is_untestable(aa_flat + su, Lu) || is_untestable(aa_flat + sv, Lv)) {
                out_real[idx] = 0.0f;
                if (out_null) out_null[idx] = 0.0f;
                continue;
            }
            // Symmetric terminal trim for protein pLM features removes sharp <cls>/<eos> boundary spikes
            bool has_plm = (!is_dna && (q3di_flat || zperp_f32 || zperp_f16 || qpssm_flat));
            int tu = has_plm ? std::min(10, std::max(0, (Lu - 15) / 4)) : 0;
            int tv = has_plm ? std::min(10, std::max(0, (Lv - 15) / 4)) : 0;
            int64_t su_t = su + tu, sv_t = sv + tv;
            int Lu_t = Lu - 2 * tu, Lv_t = Lv - 2 * tv;
            if ((size_t)Lu_t * (size_t)Lv_t <= 4000000ULL) {
                SharedEdgeChannels sh;
                build_shared_edge_channels(
                    Lu_t, Lv_t,
                    zperp_f32 ? (zperp_f32 + (size_t)su_t * D_emb) : nullptr,
                    zperp_f32 ? (zperp_f32 + (size_t)sv_t * D_emb) : nullptr,
                    zperp_f16 ? (zperp_f16 + (size_t)su_t * D_emb) : nullptr,
                    zperp_f16 ? (zperp_f16 + (size_t)sv_t * D_emb) : nullptr,
                    qpssm_flat ? (qpssm_flat + (size_t)su_t * 20) : nullptr,
                    qpssm_flat ? (qpssm_flat + (size_t)sv_t * 20) : nullptr,
                    A_dim, D_emb, w_emb > 0.0f, w_pssm > 0.0f, false, sh
                );
                BandedScores Sn, Sf;
                compute_multichannel_scores_banded(
                    Lu_t, Lv_t, aa_flat + su_t, aa_flat + sv_t,
                    q3di_flat ? (q3di_flat + (size_t)su_t * 20) : nullptr,
                    q3di_flat ? (q3di_flat + (size_t)sv_t * 20) : nullptr,
                    nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                    M_seq_n.data(), A_dim, M_3di_n.empty() ? nullptr : M_3di_n.data(), D_emb,
                    w_seq, w_3di, w_emb, w_pssm, true, false, 0, 0, 0, Sn, &sh, false
                );
                compute_multichannel_scores_banded(
                    Lu_t, Lv_t, aa_flat + su_t, aa_flat + sv_t,
                    q3di_flat ? (q3di_flat + (size_t)su_t * 20) : nullptr,
                    q3di_flat ? (q3di_flat + (size_t)sv_t * 20) : nullptr,
                    nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                    M_seq_f.data(), A_dim, M_3di_f.empty() ? nullptr : M_3di_f.data(), D_emb,
                    w_seq, w_3di, w_emb, w_pssm, true, false, 0, 0, 0, Sf, &sh, false
                );
                if (has_plm) {
                    legendre_detrend_score_matrix(Sn.vals.data(), Lu_t, Lv_t, 3);
                    legendre_detrend_score_matrix(Sf.vals.data(), Lu_t, Lv_t, 3);
                }
                int cuts[6]; make_blocks(Lv_t, 5, cuts);
                auto eval_p = [&](const int* perm) -> float {
                    int bs[5], bl[5];
                    for (int b = 0; b < 5; ++b) { bs[b] = cuts[perm[b]]; bl[b] = cuts[perm[b] + 1] - cuts[perm[b]]; }
                    float ln = forward_logz_block_perm(Sn, bs, bl, 5, prm);
                    float lf = forward_logz_block_perm(Sf, bs, bl, 5, prm);
                    if (!std::isfinite(ln) && !std::isfinite(lf)) return 0.0f;
                    if (!std::isfinite(ln)) return lf;
                    if (!std::isfinite(lf)) return ln;
                    float res_lz = fast_logaddexp(ln, lf) - 0.69314718f;
                    return std::isfinite(res_lz) ? res_lz : 0.0f;
                };
                out_real[idx] = eval_p(ID5);
                if (out_null) {
                    double s = 0.0;
                    for (int d = 0; d < 4; ++d) s += (double)eval_p(DER5[d]);
                    out_null[idx] = (float)(0.25 * s);
                }
            } else {
                out_real[idx] = score_long_perm(u, v, ID5, 5);
                if (out_null) {
                    double s = 0.0;
                    for (int d = 0; d < 4; ++d) s += (double)score_long_perm(u, v, DER5[d], 5);
                    out_null[idx] = (float)(0.25 * s);
                }
            }
        }
        return 0;
    }

    // mode == 0: Exact sequential Phipson-Smyth forward block-permutation test for small N (1..7)
    // Generate all 119 non-identity permutations of {0, 1, 2, 3, 4} in deterministic shuffled order.
    std::vector<std::array<int, 5>> perms;
    perms.reserve(119);
    std::array<int, 5> p_cur = {0, 1, 2, 3, 4};
    while (std::next_permutation(p_cur.begin(), p_cur.end())) {
        perms.push_back(p_cur);
    }
    // Deterministic Fisher-Yates shuffle using splitmix64 with fixed constant seed (exact permutation invariance)
    uint64_t rng_st = 0x9e3779b97f4a7c15ULL;
    auto next_u64 = [&]() -> uint64_t {
        uint64_t z = (rng_st += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    };
    for (size_t i = perms.size() - 1; i > 0; --i) {
        size_t j = (size_t)(next_u64() % (i + 1));
        std::swap(perms[i], perms[j]);
    }

    // Precompute score matrices once for all full pairs (L1*L2 <= 4M)
    std::vector<bool> is_full_p(n_pairs, false);
    std::vector<bool> valid_p(n_pairs, false);
    std::vector<BandedScores> Sn_vec(n_pairs), Sf_vec(n_pairs);
    int n_valid = 0;
    for (int idx = 0; idx < n_pairs; ++idx) {
        int u = u_ids[idx], v = v_ids[idx];
        int Lu = (int)(offsets[u + 1] - offsets[u]), Lv = (int)(offsets[v + 1] - offsets[v]);
        if (is_untestable(aa_flat + offsets[u], Lu) || is_untestable(aa_flat + offsets[v], Lv)) continue;
        valid_p[idx] = true;
        n_valid++;
        bool has_plm = (!is_dna && (q3di_flat || zperp_f32 || zperp_f16 || qpssm_flat));
        int tu = has_plm ? std::min(10, std::max(0, (Lu - 15) / 4)) : 0;
        int tv = has_plm ? std::min(10, std::max(0, (Lv - 15) / 4)) : 0;
        int Lu_t = Lu - 2 * tu, Lv_t = Lv - 2 * tv;
        if ((size_t)Lu_t * (size_t)Lv_t <= 4000000ULL) {
            is_full_p[idx] = true;
            int64_t su_t = offsets[u] + tu, sv_t = offsets[v] + tv;
            SharedEdgeChannels sh;
            build_shared_edge_channels(
                Lu_t, Lv_t,
                zperp_f32 ? (zperp_f32 + (size_t)su_t * D_emb) : nullptr,
                zperp_f32 ? (zperp_f32 + (size_t)sv_t * D_emb) : nullptr,
                zperp_f16 ? (zperp_f16 + (size_t)su_t * D_emb) : nullptr,
                zperp_f16 ? (zperp_f16 + (size_t)sv_t * D_emb) : nullptr,
                qpssm_flat ? (qpssm_flat + (size_t)su_t * 20) : nullptr,
                qpssm_flat ? (qpssm_flat + (size_t)sv_t * 20) : nullptr,
                A_dim, D_emb, w_emb > 0.0f, w_pssm > 0.0f, false, sh
            );
            compute_multichannel_scores_banded(
                Lu_t, Lv_t, aa_flat + su_t, aa_flat + sv_t,
                q3di_flat ? (q3di_flat + (size_t)su_t * 20) : nullptr,
                q3di_flat ? (q3di_flat + (size_t)sv_t * 20) : nullptr,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                M_seq_n.data(), A_dim, M_3di_n.empty() ? nullptr : M_3di_n.data(), D_emb,
                w_seq, w_3di, w_emb, w_pssm, true, false, 0, 0, 0, Sn_vec[idx], &sh, false
            );
            compute_multichannel_scores_banded(
                Lu_t, Lv_t, aa_flat + su_t, aa_flat + sv_t,
                q3di_flat ? (q3di_flat + (size_t)su_t * 20) : nullptr,
                q3di_flat ? (q3di_flat + (size_t)sv_t * 20) : nullptr,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                M_seq_f.data(), A_dim, M_3di_f.empty() ? nullptr : M_3di_f.data(), D_emb,
                w_seq, w_3di, w_emb, w_pssm, true, false, 0, 0, 0, Sf_vec[idx], &sh, false
            );
            if (has_plm) {
                legendre_detrend_score_matrix(Sn_vec[idx].vals.data(), Lu_t, Lv_t, 3);
                legendre_detrend_score_matrix(Sf_vec[idx].vals.data(), Lu_t, Lv_t, 3);
            }
        }
    }
    if (n_valid == 0) {
        if (out_stats4) { out_stats4[0] = 1.0f; out_stats4[1] = 0.0f; out_stats4[2] = 0.0f; out_stats4[3] = 0.0f; }
        return 0;
    }

    auto eval_pair_perm = [&](int idx, const int* perm) -> float {
        if (!valid_p[idx]) return 0.0f;
        int u = u_ids[idx], v = v_ids[idx];
        if (is_full_p[idx]) {
            int cuts[6]; make_blocks(Sn_vec[idx].L2, 5, cuts);
            int bs[5], bl[5];
            for (int b = 0; b < 5; ++b) { bs[b] = cuts[perm[b]]; bl[b] = cuts[perm[b] + 1] - cuts[perm[b]]; }
            float ln = forward_logz_block_perm(Sn_vec[idx], bs, bl, 5, prm);
            float lf = forward_logz_block_perm(Sf_vec[idx], bs, bl, 5, prm);
            return fast_logaddexp(ln, lf) - 0.69314718f;
        }
        return score_long_perm(u, v, perm, 5);
    };

    static constexpr int ID5[5] = {0, 1, 2, 3, 4};
    double t_id = 0.0;
    for (int idx = 0; idx < n_pairs; ++idx) {
        float sc = eval_pair_perm(idx, ID5);
        out_real[idx] = sc;
        t_id += (double)sc;
    }

    // Evaluate permutations in parallel chunks of 16 so unrelated pairs stop after the very first chunk!
    std::vector<double> null_vals;
    null_vals.reserve(119);
    int n_ge = 0;
    int k_eval = 0;
    const int n_perms = (int)perms.size();
    bool any_long = false;
    for (int idx = 0; idx < n_pairs; ++idx) if (valid_p[idx] && !is_full_p[idx]) any_long = true;
    int chunk = any_long ? 4 : 16;
    int min_k = any_long ? 4 : 16;

    for (int st = 0; st < n_perms; st += chunk) {
        int en = std::min(n_perms, st + chunk);
        int cnt = en - st;
        std::vector<double> cvals(cnt, 0.0);
        #pragma omp parallel for schedule(dynamic) if (cnt >= 4)
        for (int ci = 0; ci < cnt; ++ci) {
            int pi_base = st + ci;
            double s = 0.0;
            for (int idx = 0; idx < n_pairs; ++idx) {
                int pi_use = (pi_base + idx * 37) % n_perms;
                s += (double)eval_pair_perm(idx, perms[pi_use].data());
            }
            cvals[ci] = s;
        }
        for (int ci = 0; ci < cnt; ++ci) {
            null_vals.push_back(cvals[ci]);
            if (cvals[ci] >= t_id - 1e-4) n_ge++;
            k_eval++;
        }
        // Since p_min = 1/120 < 0.01 and 2/120 = 0.0167 >= 0.01, a single n_ge >= 1 guarantees p >= 0.01!
        if (n_ge >= 1 && k_eval >= min_k) break;
    }

    double p_val = (double)(1 + n_ge) / (double)(1 + k_eval);
    double mu = 0.0;
    for (double v : null_vals) mu += v;
    mu /= std::max(1, k_eval);
    double var = 0.0;
    for (double v : null_vals) { double d = v - mu; var += d * d; }
    double sd = (k_eval > 1) ? std::sqrt(var / (double)(k_eval - 1)) : 0.0;
    double z_val = (sd < 1e-6) ? ((std::fabs(t_id - mu) < 1e-4) ? 0.0 : ((t_id > mu) ? 100.0 : -100.0))
                               : ((t_id - mu) / sd);
    if (out_stats4) {
        out_stats4[0] = (float)p_val;
        out_stats4[1] = (float)z_val;
        out_stats4[2] = (float)mu;
        out_stats4[3] = (float)sd;
    }
    return 0;
}

// Main unified CLADON v1.2.0 MSA entry point (64-bit offsets, FP16 mmap embeddings, lazy leaf profiles,
// checkpointed banded Pair-HMM, clamp-free self-stopping EM, likelihood-weighted divergence mixture, banded MEA!)
int cladon_run_msa(
    int N,
    const int64_t* offsets,
    const uint8_t* aa_flat,
    const float* q3di_flat,
    const float* zperp_f32,
    const uint16_t* zperp_f16,
    const float* qpssm_flat,
    const float* sketches, int sketch_dim,
    int n_edges,
    const int* edge_u,
    const int* edge_v,
    int A_dim,
    const double* pi_seq, const double* ev_seq, const double* U_seq, const double* Uinv_seq,
    const double* pi_3di, const double* ev_3di, const double* U_3di, const double* Uinv_3di,
    int D_emb,
    float rho_3di, float w_seq, float w_3di, float w_emb, float w_pssm,
    int n_consistency_rounds,
    int n_refine_rounds,
    int do_em_gaps,
    const int* hub_ids = nullptr,
    int n_hubs = 0
) {
    bool is_dna = (A_dim == 4);
    g_last_msa = LastMSAResult{};
    g_last_msa.N = N;
    if (N == 0) return 0;

    std::vector<int> lens(N);
    for (int u = 0; u < N; ++u) lens[u] = (int)(offsets[u + 1] - offsets[u]);

    if (N == 1) {
        g_last_msa.M = lens[0];
        g_last_msa.aln_pos.resize(lens[0]);
        std::iota(g_last_msa.aln_pos.begin(), g_last_msa.aln_pos.end(), 0);
        g_last_msa.col_gamma.assign(lens[0], 1.0f);
        return 0;
    }

    CTMCEigen m_seq, m_3di;
    m_seq.S = A_dim;
    m_seq.pi.assign(pi_seq, pi_seq + A_dim);
    m_seq.evals.assign(ev_seq, ev_seq + A_dim);
    m_seq.U.assign(U_seq, U_seq + A_dim * A_dim);
    m_seq.Uinv.assign(Uinv_seq, Uinv_seq + A_dim * A_dim);
    if (q3di_flat && pi_3di) {
        m_3di.S = 20;
        m_3di.pi.assign(pi_3di, pi_3di + 20);
        m_3di.evals.assign(ev_3di, ev_3di + 20);
        m_3di.U.assign(U_3di, U_3di + 400);
        m_3di.Uinv.assign(Uinv_3di, Uinv_3di + 400);
    }

    constexpr int T_BINS = 16;
    std::vector<std::vector<float>> M_seq_tab(T_BINS), M_3di_tab(T_BINS);
    for (int b = 0; b < T_BINS; ++b) {
        double t = 0.12 * std::pow(26.0, (double)b / (T_BINS - 1));
        compute_M_ratio(m_seq, t, M_seq_tab[b]);
        if (q3di_flat && pi_3di) compute_M_ratio(m_3di, rho_3di * t, M_3di_tab[b]);
    }
    auto t_to_bin = [&](double t) -> int {
        double x = std::log(std::clamp(t, 0.12, 3.12) / 0.12) / std::log(26.0);
        return std::clamp((int)std::llround(x * (T_BINS - 1)), 0, T_BINS - 1);
    };

    std::vector<std::pair<int,int>> edges(n_edges);
    std::vector<int> edge_tbin(n_edges);
    #pragma omp parallel for schedule(static) if (n_edges >= 64)
    for (int e = 0; e < n_edges; ++e) {
        int u = edge_u[e], v = edge_v[e];
        edges[e] = {u, v};
        int64_t su = offsets[u], sv = offsets[v];
        edge_tbin[e] = select_divergence_bin_by_likelihood(
            lens[u], lens[v], aa_flat + su, aa_flat + sv,
            q3di_flat ? (q3di_flat + (size_t)su * 20) : nullptr,
            q3di_flat ? (q3di_flat + (size_t)sv * 20) : nullptr,
            A_dim, M_seq_tab, M_3di_tab
        );
    }

    // Precompute k-mer diagonal envelopes once per long edge (L1*L2 > 4M)
    std::vector<uint8_t> edge_has_anc(n_edges, 0);
    std::vector<std::pair<int,int>> edge_anc(n_edges, {0, 0});
    #pragma omp parallel for schedule(dynamic) if (n_edges >= 16)
    for (int e = 0; e < n_edges; ++e) {
        int u = edges[e].first, v = edges[e].second;
        if ((size_t)lens[u] * (size_t)lens[v] > 4000000ULL) {
            edge_anc[e] = estimate_long_diag_envelope(aa_flat + offsets[u], lens[u], aa_flat + offsets[v], lens[v], A_dim, false);
            edge_has_anc[e] = 1;
        }
    }

    // Active multi-channel flags and fixed Karlin-Altschul weights.
    bool ch_active[4] = {
        w_seq > 0.0f,
        w_3di > 0.0f && q3di_flat != nullptr && !M_3di_tab.empty(),
        w_emb > 0.0f && D_emb > 0 && (zperp_f32 != nullptr || zperp_f16 != nullptr),
        w_pssm > 0.0f && qpssm_flat != nullptr && A_dim == 20
    };
    double w_cur[4] = {
        ch_active[0] ? (double)w_seq : 0.0,
        ch_active[1] ? (double)w_3di : 0.0,
        ch_active[2] ? (double)w_emb : 0.0,
        ch_active[3] ? (double)w_pssm : 0.0
    };

    // Step 1: Regularized self-stopping Empirical-Bayes Bi-Affine Gap EM
    PairHMMParams prm = default_pair_hmm_params(is_dna);
    std::vector<int> em_slot(n_edges, -1);
    std::vector<SharedEdgeChannels> em_shared;
    if (do_em_gaps && n_edges > 0) {
        int stride = std::max(1, n_edges / 32);
        std::vector<int> em_edges;
        for (int e = 0; e < n_edges; e += stride) {
            em_slot[e] = (int)em_edges.size();
            em_edges.push_back(e);
        }
        // Cache divergence-independent unshifted EBA and PSSM matrices across EM & Step 2 (capped at 256 MB)
        em_shared.resize(em_edges.size());
        std::vector<uint8_t> cache_em(em_edges.size(), 0);
        size_t cache_bytes = 0;
        constexpr size_t MAX_EM_CACHE_BYTES = 256ULL * 1024ULL * 1024ULL;
        size_t bytes_per_cell = (ch_active[2] ? sizeof(float) : 0) + (ch_active[3] ? sizeof(float) : 0);
        for (size_t idx = 0; idx < em_edges.size(); ++idx) {
            int e = em_edges[idx];
            size_t cells = (size_t)lens[edges[e].first] * (size_t)lens[edges[e].second];
            if (cells > 0 && cells <= 4000000ULL && bytes_per_cell > 0) {
                size_t need = cells * bytes_per_cell;
                if (cache_bytes + need <= MAX_EM_CACHE_BYTES) {
                    cache_em[idx] = 1;
                    cache_bytes += need;
                }
            } else if (cells > 4000000ULL && ch_active[2]) {
                size_t need = ((size_t)lens[edges[e].first] + (size_t)lens[edges[e].second]) * (size_t)(D_emb + 10) * sizeof(float);
                if (cache_bytes + need <= MAX_EM_CACHE_BYTES) {
                    cache_em[idx] = 1;
                    cache_bytes += need;
                }
            }
        }
        #pragma omp parallel for schedule(dynamic) if (em_edges.size() > 1)
        for (size_t idx = 0; idx < em_edges.size(); ++idx) {
            int e = em_edges[idx];
            int u = edges[e].first, v = edges[e].second;
            int Lu = lens[u], Lv = lens[v];
            if (cache_em[idx]) {
                int64_t su = offsets[u], sv = offsets[v];
                build_shared_edge_channels(
                    Lu, Lv,
                    zperp_f32 ? (zperp_f32 + (size_t)su * D_emb) : nullptr,
                    zperp_f32 ? (zperp_f32 + (size_t)sv * D_emb) : nullptr,
                    zperp_f16 ? (zperp_f16 + (size_t)su * D_emb) : nullptr,
                    zperp_f16 ? (zperp_f16 + (size_t)sv * D_emb) : nullptr,
                    qpssm_flat ? (qpssm_flat + (size_t)su * 20) : nullptr,
                    qpssm_flat ? (qpssm_flat + (size_t)sv * 20) : nullptr,
                    A_dim, D_emb, ch_active[2], ch_active[3], false, em_shared[idx]
                );
            }
        }

        int max_em = 3;
        for (int em_it = 0; em_it < max_em; ++em_it) {
            double mm = 0, mg1 = 0, g1g1 = 0, g1m = 0, mg2 = 0, g2g2 = 0, g2m = 0;
            #pragma omp parallel for schedule(dynamic) reduction(+:mm,mg1,g1g1,g1m,mg2,g2g2,g2m) if (em_edges.size() > 1)
            for (size_t idx = 0; idx < em_edges.size(); ++idx) {
                int e = em_edges[idx];
                int u = edges[e].first, v = edges[e].second;
                int Lu = lens[u], Lv = lens[v];
                if (Lu <= 0 || Lv <= 0) continue;
                int64_t su = offsets[u], sv = offsets[v];
                int tb = edge_tbin[e];
                PairEMCounts c;
                bool is_full_em = (cache_em[idx] != 0);
                run_adaptive_pair_hmm(
                    Lu, Lv, aa_flat + su, aa_flat + sv,
                    q3di_flat ? (q3di_flat + (size_t)su * 20) : nullptr,
                    q3di_flat ? (q3di_flat + (size_t)sv * 20) : nullptr,
                    zperp_f32 ? (zperp_f32 + (size_t)su * D_emb) : nullptr,
                    zperp_f32 ? (zperp_f32 + (size_t)sv * D_emb) : nullptr,
                    zperp_f16 ? (zperp_f16 + (size_t)su * D_emb) : nullptr,
                    zperp_f16 ? (zperp_f16 + (size_t)sv * D_emb) : nullptr,
                    qpssm_flat ? (qpssm_flat + (size_t)su * 20) : nullptr,
                    qpssm_flat ? (qpssm_flat + (size_t)sv * 20) : nullptr,
                    M_seq_tab[tb].data(), A_dim,
                    M_3di_tab.empty() ? nullptr : M_3di_tab[tb].data(), D_emb,
                    (float)w_cur[0], (float)w_cur[1], (float)w_cur[2], (float)w_cur[3],
                    prm, 1e-2f, false, &c, nullptr, nullptr,
                    is_full_em ? &em_shared[idx] : nullptr, false,
                    edge_has_anc[e] ? &edge_anc[e] : nullptr
                );
                mm += c.m_to_m; mg1 += c.m_to_g1; g1g1 += c.g1_to_g1; g1m += c.g1_to_m;
                mg2 += c.m_to_g2; g2g2 += c.g2_to_g2; g2m += c.g2_to_m;

            }
            // Weak Dirichlet/Beta empirical-Bayes prior (equivalent sample size = 50 transitions; NO per-alphabet hard box!)
            PairHMMParams p0 = default_pair_hmm_params(is_dna);
            constexpr double PRIOR_M = 50.0, PRIOR_G = 10.0;
            double tot_m = mm + mg1 + mg2 + PRIOR_M;
            float new_d1 = (float)std::clamp((0.5 * mg1 + PRIOR_M * p0.delta1) / tot_m, 1e-4, 0.20);
            float new_d2 = (float)std::clamp((0.5 * mg2 + PRIOR_M * p0.delta2) / tot_m, 1e-5, 0.08);
            float new_e1 = (float)std::clamp((g1g1 + PRIOR_G * p0.eps1) / (g1g1 + g1m + PRIOR_G), 0.10, 0.94);
            float new_e2 = (float)std::clamp((g2g2 + PRIOR_G * p0.eps2) / (g2g2 + g2m + PRIOR_G), 0.70, 0.99);
            new_e2 = std::max(new_e2, std::min(0.99f, new_e1 + 0.04f));
            float diff = std::max(std::fabs(new_d1 - prm.delta1), std::fabs(new_e1 - prm.eps1));
            prm.delta1 = new_d1; prm.delta2 = new_d2; prm.eps1 = new_e1; prm.eps2 = new_e2;

            if (diff < 1e-3f) break;
        }
    }
    g_last_msa.em_delta1 = prm.delta1; g_last_msa.em_eps1 = prm.eps1;
    g_last_msa.em_delta2 = prm.delta2; g_last_msa.em_eps2 = prm.eps2;

    const float ew0 = (float)w_cur[0], ew1 = (float)w_cur[1], ew2 = (float)w_cur[2], ew3 = (float)w_cur[3];

    // Step 2: Calibrated Log-Evidence Multi-Scale Pair-HMM Match Posteriors
    // Caches divergence-independent (s_emb, s_pssm) once per edge and weights {t_near, t_far} by exact logZ(t).
    std::vector<SparsePost> posts(n_edges);
    std::vector<float> edge_w(n_edges, 1.0f);
    double sum_beta = 0.0;
    double t_near_mi = 0.5, t_far_mi = 1.5;
    ctmc_mi_quadrature_nodes(A_dim, pi_seq, ev_seq, U_seq, Uinv_seq, t_near_mi, t_far_mi);
    const int tb_near = t_to_bin(t_near_mi);
    const int tb_far  = t_to_bin(t_far_mi);

    #pragma omp parallel for schedule(dynamic) reduction(+:sum_beta) if (n_edges > 1)
    for (int e = 0; e < n_edges; ++e) {
        int u = edges[e].first, v = edges[e].second;
        int Lu = lens[u], Lv = lens[v];
        if (Lu <= 0 || Lv <= 0) {
            posts[e] = SparsePost{Lu, Lv, std::vector<int>(Lu + 1, 0), {}, {}, 0.0f, 0.0f, 0.0f, 0.0f};
            edge_w[e] = 0.0f;
            continue;
        }
        int64_t su = offsets[u], sv = offsets[v];
        const bool is_full_e = ((size_t)Lu * (size_t)Lv <= 4000000ULL);
        SharedEdgeChannels local_sh;
        const SharedEdgeChannels* sh_ptr = nullptr;
        if (is_full_e) {
            if (em_slot[e] >= 0 && (!em_shared[em_slot[e]].s_emb.empty() || !em_shared[em_slot[e]].s_pssm.empty())) {
                sh_ptr = &em_shared[em_slot[e]];
            } else if (ch_active[2] || ch_active[3]) {
                build_shared_edge_channels(
                    Lu, Lv,
                    zperp_f32 ? (zperp_f32 + (size_t)su * D_emb) : nullptr,
                    zperp_f32 ? (zperp_f32 + (size_t)sv * D_emb) : nullptr,
                    zperp_f16 ? (zperp_f16 + (size_t)su * D_emb) : nullptr,
                    zperp_f16 ? (zperp_f16 + (size_t)sv * D_emb) : nullptr,
                    qpssm_flat ? (qpssm_flat + (size_t)su * 20) : nullptr,
                    qpssm_flat ? (qpssm_flat + (size_t)sv * 20) : nullptr,
                    A_dim, D_emb, ch_active[2], ch_active[3], false, local_sh
                );
                sh_ptr = &local_sh;
            }
        } else if (ch_active[2]) {
            if (em_slot[e] >= 0 && em_shared[em_slot[e]].has_tiled_sink) {
                sh_ptr = &em_shared[em_slot[e]];
            } else {
                build_shared_edge_channels(
                    Lu, Lv,
                    zperp_f32 ? (zperp_f32 + (size_t)su * D_emb) : nullptr,
                    zperp_f32 ? (zperp_f32 + (size_t)sv * D_emb) : nullptr,
                    zperp_f16 ? (zperp_f16 + (size_t)su * D_emb) : nullptr,
                    zperp_f16 ? (zperp_f16 + (size_t)sv * D_emb) : nullptr,
                    nullptr, nullptr,
                    A_dim, D_emb, true, false, false, local_sh
                );
                sh_ptr = &local_sh;
            }
        }
        auto eval_bin = [&](int tb, float& b_out) -> SparsePost {
            return run_adaptive_pair_hmm(
                Lu, Lv, aa_flat + su, aa_flat + sv,
                q3di_flat ? (q3di_flat + (size_t)su * 20) : nullptr,
                q3di_flat ? (q3di_flat + (size_t)sv * 20) : nullptr,
                zperp_f32 ? (zperp_f32 + (size_t)su * D_emb) : nullptr,
                zperp_f32 ? (zperp_f32 + (size_t)sv * D_emb) : nullptr,
                zperp_f16 ? (zperp_f16 + (size_t)su * D_emb) : nullptr,
                zperp_f16 ? (zperp_f16 + (size_t)sv * D_emb) : nullptr,
                qpssm_flat ? (qpssm_flat + (size_t)su * 20) : nullptr,
                qpssm_flat ? (qpssm_flat + (size_t)sv * 20) : nullptr,
                M_seq_tab[tb].data(), A_dim,
                M_3di_tab.empty() ? nullptr : M_3di_tab[tb].data(), D_emb,
                ew0, ew1, ew2, ew3, prm, 1e-3f, false, nullptr, &b_out, nullptr,
                sh_ptr, false, edge_has_anc[e] ? &edge_anc[e] : nullptr
            );
        };

        float b1 = 1.0f, b2 = 1.0f;
        SparsePost sp;
        if (is_full_e) {
            SparsePost sp1 = eval_bin(tb_near, b1);
            SparsePost sp2 = eval_bin(tb_far, b2);
            // Calibrated log-evidence mixture over divergence scales using KA-scaled Pair-HMM logZ(t_k).
            double diff_ll = std::clamp((double)(sp1.logZ - sp2.logZ), -16.0, 16.0);
            float w1 = (float)(1.0 / (1.0 + std::exp(-diff_ll)));
            float w2 = 1.0f - w1;
            sp.L1 = Lu; sp.L2 = Lv;
            sp.logZ = w1 * sp1.logZ + w2 * sp2.logZ;
            sp.mean_max_p = w1 * sp1.mean_max_p + w2 * sp2.mean_max_p;
            sp.exp_score_per_res = w1 * sp1.exp_score_per_res + w2 * sp2.exp_score_per_res;
            sp.row_ptr.resize(Lu + 1, 0);
            for (int i = 0; i < Lu; ++i) {
                int p1 = sp1.row_ptr[i], e1 = sp1.row_ptr[i + 1];
                int p2 = sp2.row_ptr[i], e2 = sp2.row_ptr[i + 1];
                while (p1 < e1 || p2 < e2) {
                    if (p1 < e1 && (p2 >= e2 || sp1.col_idx[p1] < sp2.col_idx[p2])) {
                        float val = w1 * sp1.vals[p1];
                        if (val >= 5e-4f) { sp.col_idx.push_back(sp1.col_idx[p1]); sp.vals.push_back(val); }
                        ++p1;
                    } else if (p2 < e2 && (p1 >= e1 || sp2.col_idx[p2] < sp1.col_idx[p1])) {
                        float val = w2 * sp2.vals[p2];
                        if (val >= 5e-4f) { sp.col_idx.push_back(sp2.col_idx[p2]); sp.vals.push_back(val); }
                        ++p2;
                    } else {
                        float val = w1 * sp1.vals[p1] + w2 * sp2.vals[p2];
                        if (val >= 5e-4f) { sp.col_idx.push_back(sp1.col_idx[p1]); sp.vals.push_back(val); }
                        ++p1; ++p2;
                    }
                }
                sp.row_ptr[i + 1] = (int)sp.col_idx.size();
            }
            sum_beta += w1 * b1 + w2 * b2;
        } else {
            sp = eval_bin(edge_tbin[e], b1);
            sum_beta += b1;
        }
        edge_w[e] = 0.25f + 0.75f * sp.mean_max_p;
        posts[e] = std::move(sp);
    }
    em_shared.clear(); em_shared.shrink_to_fit();
    g_last_msa.mean_beta_ka = (n_edges > 0) ? (float)(sum_beta / n_edges) : 1.0f;

    // Step 3: Sparse Consistency Diffusion
    for (int r = 0; r < n_consistency_rounds; ++r) {
        posts = run_sparse_consistency(N, edges, posts, edge_w, 1e-3f);
    }

    // Step 4: Lazy 2-Stage Huber -> Welsch Isotonic Seriation (only computed if a merge requires banding M1*M2 > 4M)
    SeriationResult ser;
    std::once_flag ser_once;
    std::atomic<bool> ser_computed{false};
    auto ensure_seriation = [&]() {
        std::call_once(ser_once, [&]() {
            ser = run_isotonic_seriation(N, lens, edges, posts, edge_w);
            g_last_msa.rejected_rearr_frac = (float)ser.rejected_weight_frac;
            ser_computed.store(true, std::memory_order_release);
        });
    };

    // Adjacency index of spanner edges + transposed posteriors
    std::vector<SparsePost> posts_T(n_edges);
    #pragma omp parallel for schedule(dynamic)
    for (int e = 0; e < n_edges; ++e) posts_T[e] = transpose_sparse(posts[e]);
    struct SeqNbr { int other; int eid; bool rev; float w; };
    std::vector<std::vector<SeqNbr>> seq_adj(N);
    for (int e = 0; e < n_edges; ++e) {
        seq_adj[edges[e].first].push_back({edges[e].second, e, false, edge_w[e]});
        seq_adj[edges[e].second].push_back({edges[e].first, e, true, edge_w[e]});
    }

    // Step 5: Canonical UPGMA Guide Tree (N <= 1000; larger N uses Plan-7 in Python; return -1 if called directly with N > 1000)
    struct MergeOp { int a, b; };
    std::vector<MergeOp> merges;
    merges.reserve(N - 1);
    std::vector<double> seq_weights(N, 1.0);

    if (N <= 1000) {
        std::vector<double> D((size_t)N * N, 1.0);
        for (int i = 0; i < N; ++i) D[(size_t)i * N + i] = 0.0;
        for (int i = 0; i < N; ++i) {
            const float* si = sketches + (size_t)i * sketch_dim;
            for (int j = i + 1; j < N; ++j) {
                const float* sj = sketches + (size_t)j * sketch_dim;
                double dot = 0.0, ni = 0.0, nj = 0.0;
                for (int d = 0; d < sketch_dim; ++d) { dot += si[d]*sj[d]; ni += si[d]*si[d]; nj += sj[d]*sj[d]; }
                double cs = (ni > 1e-12 && nj > 1e-12) ? std::clamp(dot / std::sqrt(ni * nj), 0.0, 1.0) : 0.0;
                D[(size_t)i * N + j] = D[(size_t)j * N + i] = 1.0 - cs;
            }
        }
        for (int e = 0; e < n_edges; ++e) {
            int u = edges[e].first, v = edges[e].second;
            double sim = std::clamp((double)posts[e].mean_max_p, 0.0, 0.999);
            D[(size_t)u * N + v] = D[(size_t)v * N + u] = 1.0 - sim;
        }
        int tot_nodes = 2 * N - 1;
        std::vector<int> active(N);
        std::iota(active.begin(), active.end(), 0);
        std::vector<int> cl_size(tot_nodes, 1), min_id(tot_nodes);
        std::vector<double> node_w(tot_nodes, 0.0);
        for (int i = 0; i < N; ++i) min_id[i] = i;

        std::vector<double> C_dist((size_t)tot_nodes * tot_nodes, 0.0);
        for (int i = 0; i < N; ++i)
            for (int j = 0; j < N; ++j) C_dist[(size_t)i * tot_nodes + j] = D[(size_t)i * N + j];

        for (int step = 0; step < N - 1; ++step) {
            int bi = 0, bj = 1;
            double best_d = 1e30;
            int na = (int)active.size();
            for (int ii = 0; ii < na; ++ii) {
                int ci = active[ii];
                for (int jj = ii + 1; jj < na; ++jj) {
                    int cj = active[jj];
                    double d = C_dist[(size_t)ci * tot_nodes + cj];
                    if (d < best_d || (d == best_d &&
                        std::make_pair(std::min(min_id[ci], min_id[cj]), std::max(min_id[ci], min_id[cj])) <
                        std::make_pair(std::min(min_id[active[bi]], min_id[active[bj]]), std::max(min_id[active[bi]], min_id[active[bj]])))) {
                        best_d = d; bi = ii; bj = jj;
                    }
                }
            }
            int ca = active[bi], cb = active[bj];
            if (min_id[ca] > min_id[cb]) std::swap(ca, cb);
            int nid = N + step;
            merges.push_back({ca, cb});
            cl_size[nid] = cl_size[ca] + cl_size[cb];
            min_id[nid] = std::min(min_id[ca], min_id[cb]);
            for (int kk = 0; kk < na; ++kk) {
                int ck = active[kk];
                if (ck == ca || ck == cb) continue;
                double nd = (C_dist[(size_t)ca * tot_nodes + ck] * cl_size[ca] +
                             C_dist[(size_t)cb * tot_nodes + ck] * cl_size[cb]) / cl_size[nid];
                C_dist[(size_t)nid * tot_nodes + ck] = C_dist[(size_t)ck * tot_nodes + nid] = nd;
            }
            int hi_i = std::max(bi, bj), lo_i = std::min(bi, bj);
            active.erase(active.begin() + hi_i);
            active.erase(active.begin() + lo_i);
            active.push_back(nid);
        }
    } else {
        return -1;
    }

    // Balanced guide-tree sequence weights at ALL N (prevents skewed clades from dominating merges!)
    {
        std::vector<double> node_w(2 * N - 1, 0.0);
        node_w[2 * N - 2] = 1.0;
        for (int step = N - 2; step >= 0; --step) {
            double w = 0.5 * node_w[N + step];
            node_w[merges[step].a] = w;
            node_w[merges[step].b] = w;
        }
        for (int i = 0; i < N; ++i) seq_weights[i] = std::sqrt(std::max(1e-4, node_w[i]));
    }

    // Step 6: Lazy-Leaf Progressive MEA + Banded Sparse DP
    // NEVER pre-allocates N leaf profiles in RAM and NEVER allocates prof_zp unless needed!
    struct Profile {
        std::vector<int> seqs;
        int M = 0;
        std::vector<int32_t> pos;     // [seqs.size() * M]
        std::vector<double> phi_bar;  // [M] (populated lazily only when banding M1*M2 > 4M)
        std::vector<float> prof_seq;  // [M * A_dim] (populated lazily only when fallback profile-score fires)
        std::vector<float> prof_3di;  // [M * 20]
    };

    auto ensure_profile_seq_stats = [&](Profile& P) {
        if ((int)P.prof_seq.size() == P.M * A_dim) return;
        int K = (int)P.seqs.size(), M = P.M;
        P.prof_seq.assign((size_t)M * A_dim, 0.0f);
        if (q3di_flat) P.prof_3di.assign((size_t)M * 20, 0.0f);
        for (int c = 0; c < M; ++c) {
            double wsum = 0.0;
            float* ps = P.prof_seq.data() + (size_t)c * A_dim;
            float* p3 = q3di_flat ? (P.prof_3di.data() + (size_t)c * 20) : nullptr;
            for (int k = 0; k < K; ++k) {
                int r = P.pos[(size_t)k * M + c];
                if (r < 0) continue;
                int u = P.seqs[k];
                double wu = seq_weights[u];
                wsum += wu;
                int64_t gpos = offsets[u] + r;
                uint8_t a = aa_flat[gpos];
                if (a < A_dim) ps[a] += (float)wu;
                if (p3) {
                    const float* q = q3di_flat + (size_t)gpos * 20;
                    for (int s = 0; s < 20; ++s) p3[s] += (float)wu * q[s];
                }
            }
            if (wsum > 1e-9) {
                float inv = (float)(1.0 / wsum);
                for (int a = 0; a < A_dim; ++a) ps[a] *= inv;
                if (p3) for (int s = 0; s < 20; ++s) p3[s] *= inv;
            }
        }
    };

    auto ensure_profile_phi = [&](Profile& P) {
        if ((int)P.phi_bar.size() == P.M) return;
        int M = P.M;
        ensure_seriation();
        int K = (int)P.seqs.size();
        P.phi_bar.assign(M, 0.0);
        for (int c = 0; c < M; ++c) {
            double wsum = 0.0, phisum = 0.0;
            for (int k = 0; k < K; ++k) {
                int r = P.pos[(size_t)k * M + c];
                if (r < 0) continue;
                int u = P.seqs[k];
                double wu = seq_weights[u];
                wsum += wu;
                phisum += wu * ser.phi[u][r];
            }
            P.phi_bar[c] = (wsum > 1e-9) ? (phisum / wsum) : ((c > 0) ? P.phi_bar[c - 1] : 0.0);
            if (c > 0 && P.phi_bar[c] < P.phi_bar[c - 1]) P.phi_bar[c] = P.phi_bar[c - 1];
        }
    };

    auto make_leaf_profile = [&](int u) -> Profile {
        Profile P;
        P.seqs = {u};
        P.M = lens[u];
        P.pos.resize(lens[u]);
        std::iota(P.pos.begin(), P.pos.end(), 0);
        return P;
    };

    // On-demand normalized column embedding profile (only allocated during merges with sparse cross-edges!)
    auto build_profile_emb = [&](const Profile& P) -> std::vector<float> {
        int K = (int)P.seqs.size(), M = P.M;
        std::vector<float> out((size_t)M * D_emb, 0.0f);
        if (D_emb <= 0 || (!zperp_f32 && !zperp_f16)) return out;
        std::vector<float> tmp(D_emb);
        for (int c = 0; c < M; ++c) {
            double wsum = 0.0;
            float* dst = out.data() + (size_t)c * D_emb;
            for (int k = 0; k < K; ++k) {
                int r = P.pos[(size_t)k * M + c];
                if (r < 0) continue;
                int u = P.seqs[k];
                double wu = seq_weights[u];
                wsum += wu;
                read_unit_emb_row(zperp_f32, zperp_f16, offsets[u] + r, D_emb, tmp.data());
                for (int d = 0; d < D_emb; ++d) dst[d] += (float)wu * tmp[d];
            }
            if (wsum > 1e-9) {
                float nrm = 0.0f;
                for (int d = 0; d < D_emb; ++d) nrm += dst[d] * dst[d];
                float inrm = 1.0f / std::sqrt(std::max(nrm, 1e-8f));
                for (int d = 0; d < D_emb; ++d) dst[d] *= inrm;
            }
        }
        return out;
    };

    auto align_two_profiles = [&](Profile& A, Profile& B, bool allow_band) -> Profile {
        std::vector<int> b_local_scratch(N, -1);
        int M1 = A.M, M2 = B.M;
        Profile out;
        out.seqs.reserve(A.seqs.size() + B.seqs.size());
        out.seqs.insert(out.seqs.end(), A.seqs.begin(), A.seqs.end());
        out.seqs.insert(out.seqs.end(), B.seqs.begin(), B.seqs.end());

        if (M1 == 0 || M2 == 0) {
            out.M = M1 + M2;
            out.pos.assign((size_t)out.seqs.size() * out.M, -1);
            if (M1 > 0) {
                for (size_t k = 0; k < A.seqs.size(); ++k)
                    std::memcpy(out.pos.data() + k * out.M, A.pos.data() + k * M1, (size_t)M1 * sizeof(int32_t));
            } else {
                for (size_t k = 0; k < B.seqs.size(); ++k)
                    std::memcpy(out.pos.data() + (A.seqs.size() + k) * out.M, B.pos.data() + k * M2, (size_t)M2 * sizeof(int32_t));
            }
            return out;
        }

        // Map B's member sequences using reusable O(1)-reset scratch
        for (size_t kb = 0; kb < B.seqs.size(); ++kb) b_local_scratch[B.seqs[kb]] = (int)kb;

        // Gather cross edges between A and B and total posterior weight
        struct CrossEdge { int ka, kb, eid; bool rev; double w; };
        std::vector<CrossEdge> xedges;
        double total_edge_w = 0.0;
        for (size_t ka = 0; ka < A.seqs.size(); ++ka) {
            int u = A.seqs[ka];
            double wu = seq_weights[u];
            for (const auto& nb : seq_adj[u]) {
                int kb = b_local_scratch[nb.other];
                if (kb < 0) continue;
                double w = wu * seq_weights[nb.other] * (double)nb.w;
                total_edge_w += w;
                xedges.push_back({(int)ka, kb, nb.eid, nb.rev, w});
            }
        }
        for (size_t kb = 0; kb < B.seqs.size(); ++kb) b_local_scratch[B.seqs[kb]] = -1;

        // Pre-index residue->column maps ONLY for sequences participating in cross-edges
        std::vector<std::vector<int>> col_of_A(A.seqs.size()), col_of_B(B.seqs.size());
        for (const auto& xe : xedges) {
            if (col_of_A[xe.ka].empty()) {
                int u = A.seqs[xe.ka];
                col_of_A[xe.ka].assign(lens[u], -1);
                for (int c = 0; c < M1; ++c) { int r = A.pos[(size_t)xe.ka * M1 + c]; if (r >= 0) col_of_A[xe.ka][r] = c; }
            }
            if (col_of_B[xe.kb].empty()) {
                int v = B.seqs[xe.kb];
                col_of_B[xe.kb].assign(lens[v], -1);
                for (int c = 0; c < M2; ++c) { int r = B.pos[(size_t)xe.kb * M2 + c]; if (r >= 0) col_of_B[xe.kb][r] = c; }
            }
        }

        // Scale-invariant evidence-weighted fusion between posterior evidence and profile-profile score:
        // coverage = total_edge_w / (sum_wA * sum_wB) is strictly dimensionless in [0, 1] at every N!
        double sum_wA = 0.0, sum_wB = 0.0;
        for (int u : A.seqs) sum_wA += seq_weights[u];
        for (int v : B.seqs) sum_wB += seq_weights[v];
        double denom_cov = std::min(sum_wA, sum_wB);
        double cov = (denom_cov > 1e-12) ? (total_edge_w / denom_cov) : 0.0;
        float alpha_post = (cov > 0.0) ? (float)std::min(1.0, cov / (cov + 0.01)) : 0.0f;
        bool need_prof_score = (cov < 0.01);
        std::vector<float> embA, embB;
        if (need_prof_score) {
            ensure_profile_seq_stats(A);
            ensure_profile_seq_stats(B);
            if (D_emb > 0 && (zperp_f32 || zperp_f16)) {
                embA = build_profile_emb(A);
                embB = build_profile_emb(B);
            }
        }

        const bool use_band = ((size_t)M1 * (size_t)M2 > 4000000ULL); (void)allow_band;
        if (use_band) {
            ensure_profile_phi(A);
            ensure_profile_phi(B);
        }
        double sigma_phi = (use_band && ser_computed.load(std::memory_order_acquire)) ? std::max(2.0, ser.mad_residual) : 8.0;
        double dj_mult = std::sqrt(2.0 * std::log((double)(M1 + M2)));
        int half_w = use_band ? (int)std::ceil(std::max(32.0, dj_mult * sigma_phi * 2.5)) : 0;

        const float* Mseq_mid = M_seq_tab[T_BINS / 2].data();
        const float* M3_mid   = M_3di_tab.empty() ? nullptr : M_3di_tab[T_BINS / 2].data();

        MEAAlignResult res;
        for (int attempt = 0; attempt < 16; ++attempt) {
            BandedScores C_band;
            C_band.L1 = M1; C_band.L2 = M2;
            C_band.jlo.resize(M1); C_band.jhi.resize(M1); C_band.row_off.assign(M1 + 1, 0);
            bool full = (!use_band || half_w * 2 >= std::min(M1, M2));
            C_band.is_full = full;
            if (full) {
                for (int m1 = 0; m1 < M1; ++m1) { C_band.jlo[m1] = 0; C_band.jhi[m1] = M2 - 1; }
            } else {
                int ptr = 0;
                for (int m1 = 0; m1 < M1; ++m1) {
                    double p1 = A.phi_bar[m1];
                    while (ptr + 1 < M2 && B.phi_bar[ptr] < p1) ++ptr;
                    C_band.jlo[m1] = std::max(0, ptr - half_w);
                    C_band.jhi[m1] = std::min(M2 - 1, ptr + half_w);
                }
                C_band.jlo[0] = 0; C_band.jhi[M1 - 1] = M2 - 1;
            }
            for (int m1 = 0; m1 < M1; ++m1) {
                C_band.row_off[m1 + 1] = C_band.row_off[m1] + (size_t)(C_band.jhi[m1] - C_band.jlo[m1] + 1);
            }
            C_band.vals.assign(C_band.row_off[M1], 0.0f);

            // Accumulate sparse posteriors directly into C_band (ZERO dense M1*M2 matrix!)
            if (total_edge_w > 1e-9 && alpha_post > 0.0f) {
                float norm = alpha_post / (float)total_edge_w;
                for (const auto& xe : xedges) {
                    const SparsePost& P = xe.rev ? posts_T[xe.eid] : posts[xe.eid];
                    const auto& cA = col_of_A[xe.ka];
                    const auto& cB = col_of_B[xe.kb];
                    float w = (float)xe.w * norm;
                    for (int i = 0; i < P.L1; ++i) {
                        int m1 = cA[i];
                        if (m1 < 0) continue;
                        int lo = C_band.jlo[m1], hi = C_band.jhi[m1];
                        float* crow = C_band.vals.data() + C_band.row_off[m1];
                        for (int p = P.row_ptr[i]; p < P.row_ptr[i + 1]; ++p) {
                            int m2 = cB[P.col_idx[p]];
                            if (m2 >= lo && m2 <= hi) crow[m2 - lo] += w * P.vals[p];
                        }
                    }
                }
            }

            // When cross-edge posterior evidence is sparse, compute true profile-profile match posteriors
            // via the exact same Karlin-Altschul + Bi-Affine Pair-HMM Forward-Backward engine (commensurate [0,1] posteriors!)
            if (need_prof_score) {
                BandedScores S_prof;
                S_prof.L1 = M1; S_prof.L2 = M2;
                S_prof.is_full = full;
                S_prof.jlo = C_band.jlo; S_prof.jhi = C_band.jhi; S_prof.row_off = C_band.row_off;
                S_prof.vals.assign(C_band.vals.size(), 0.0f);

                // Factored Bilinear Profile-Profile Scoring:
                // Precompute V_seq[m2, a] = (Mseq_mid * s2)[a] and V_3di[m2, a] = (M3_mid * q2)[a] ONCE (O(M2 * A^2)),
                // reducing O(M1 * M2 * A^2) -> O(M1 * M2 * A) and running full matrices through tiled msa_gemm_nt!
                std::vector<float> S1_c((size_t)M1 * A_dim, 0.0f), V2_seq((size_t)M2 * A_dim, 0.0f);
                for (size_t k = 0; k < S1_c.size(); ++k) { float v = A.prof_seq[k]; S1_c[k] = (v >= 1e-6f) ? v : 0.0f; }
                for (int m2 = 0; m2 < M2; ++m2) {
                    const float* s2 = B.prof_seq.data() + (size_t)m2 * A_dim;
                    float* v2 = V2_seq.data() + (size_t)m2 * A_dim;
                    for (int a = 0; a < A_dim; ++a) {
                        const float* mr = Mseq_mid + (size_t)a * A_dim;
                        float acc = 0.0f;
                        for (int b = 0; b < A_dim; ++b) acc += mr[b] * s2[b];
                        v2[a] = acc;
                    }
                }
                const bool use_p3 = (q3di_flat != nullptr && M3_mid != nullptr);
                std::vector<float> Q1_c, V2_3di;
                if (use_p3) {
                    Q1_c.assign((size_t)M1 * 20, 0.0f); V2_3di.assign((size_t)M2 * 20, 0.0f);
                    for (size_t k = 0; k < Q1_c.size(); ++k) { float v = A.prof_3di[k]; Q1_c[k] = (v >= 1e-6f) ? v : 0.0f; }
                    for (int m2 = 0; m2 < M2; ++m2) {
                        const float* q2 = B.prof_3di.data() + (size_t)m2 * 20;
                        float* v2 = V2_3di.data() + (size_t)m2 * 20;
                        for (int a = 0; a < 20; ++a) {
                            const float* mr = M3_mid + (size_t)a * 20;
                            float acc = 0.0f;
                            for (int b = 0; b < 20; ++b) acc += mr[b] * q2[b];
                            v2[a] = acc;
                        }
                    }
                }
                if (full) {
                    const size_t TOT = (size_t)M1 * M2;
                    static thread_local std::vector<float> p_tmp;
                    if (p_tmp.size() < TOT) p_tmp.resize(TOT);
                    msa_gemm_nt(S1_c.data(), V2_seq.data(), p_tmp.data(), M1, M2, A_dim);
                    float* __restrict sv = S_prof.vals.data();
                    const float* __restrict tv = p_tmp.data();
                    for (size_t k = 0; k < TOT; ++k) sv[k] = std::log(std::max(tv[k], 1e-6f));
                    if (use_p3) {
                        msa_gemm_nt(Q1_c.data(), V2_3di.data(), p_tmp.data(), M1, M2, 20);
                        for (size_t k = 0; k < TOT; ++k) sv[k] += std::log(std::max(tv[k], 1e-6f));
                    }
                    if (!embA.empty()) {
                        msa_gemm_nt(embA.data(), embB.data(), p_tmp.data(), M1, M2, D_emb);
                        #pragma omp simd
                        for (size_t k = 0; k < TOT; ++k) sv[k] += ew2 * tv[k];
                    }
                    trim_tl_vec(p_tmp);
                } else {
                    #pragma omp parallel for schedule(static) if (S_prof.vals.size() > 16384)
                    for (int m1 = 0; m1 < M1; ++m1) {
                        int lo = S_prof.jlo[m1], hi = S_prof.jhi[m1];
                        float* srow = S_prof.vals.data() + S_prof.row_off[m1];
                        const float* s1 = S1_c.data() + (size_t)m1 * A_dim;
                        const float* q1 = use_p3 ? (Q1_c.data() + (size_t)m1 * 20) : nullptr;
                        const float* z1 = embA.empty() ? nullptr : (embA.data() + (size_t)m1 * D_emb);
                        for (int m2 = lo; m2 <= hi; ++m2) {
                            const float* v2s = V2_seq.data() + (size_t)m2 * A_dim;
                            float d_seq = 0.0f;
                            #pragma omp simd reduction(+:d_seq)
                            for (int a = 0; a < A_dim; ++a) d_seq += s1[a] * v2s[a];
                            float sc = std::log(std::max(d_seq, 1e-6f));
                            if (q1) {
                                const float* v2q = V2_3di.data() + (size_t)m2 * 20;
                                float d3 = 0.0f;
                                #pragma omp simd reduction(+:d3)
                                for (int a = 0; a < 20; ++a) d3 += q1[a] * v2q[a];
                                sc += std::log(std::max(d3, 1e-6f));
                            }
                            if (z1) {
                                const float* z2 = embB.data() + (size_t)m2 * D_emb;
                                float dot = 0.0f;
                                #pragma omp simd reduction(+:dot)
                                for (int d = 0; d < D_emb; ++d) dot += z1[d] * z2[d];
                                sc += ew2 * dot;
                            }
                            srow[m2 - lo] = sc;
                        }
                    }
                }
                // Shift-invariant exponential-tilt centering (eliminates anisotropic cosine offset & beta_p clamp)
                std::vector<double> ka_samp;
                int si = std::max(1, M1 / 32), sj = std::max(1, M2 / 32);
                ka_samp.reserve(1024);
                for (int m1 = 0; m1 < M1; m1 += si) {
                    int lo = S_prof.jlo[m1], hi = S_prof.jhi[m1];
                    const float* srow = S_prof.vals.data() + S_prof.row_off[m1];
                    for (int m2 = lo; m2 <= hi; m2 += sj) {
                        float rel_diff = std::fabs((float)m1 / std::max(1, M1) - (float)m2 / std::max(1, M2));
                        if (rel_diff > 0.08f) ka_samp.push_back(srow[m2 - lo]);
                    }
                }
                float psi_p = (float)compute_psi0_from_sample(ka_samp);
                S_prof.beta_ka = 1.0f;
                for (float& v : S_prof.vals) v -= psi_p;

                // Exact Bi-Affine Viterbi (Gotoh) alignment on KA-calibrated profile log-odds using the
                // family's fitted EM transition log-probabilities (15x faster than 5-state Forward-Backward,
                // zero over-gapping on substitution-only or fragment profiles!).
                const float d1 = std::clamp(prm.delta1, 1e-5f, 0.24f);
                const float d2 = std::clamp(prm.delta2, 1e-6f, 0.12f);
                const float e1 = std::clamp(prm.eps1, 0.02f, 0.985f);
                const float e2 = std::clamp(prm.eps2, 0.50f, 0.995f);
                const float ld1 = std::log(d1), ld2 = std::log(d2);
                const float le1 = std::log(e1), l1me1 = std::log(1.0f - e1);
                const float le2 = std::log(e2), l1me2 = std::log(1.0f - e2);
                const float lmm = std::log(std::max(0.05f, 1.0f - 2.0f * (d1 + d2)));
                static constexpr float NINF = -1e28f;

                // Banded 5-state Viterbi over exact C_band geometry (O(M * W) RAM & time!)
                const size_t b_cells = S_prof.vals.size();
                static thread_local std::vector<uint16_t> tb_pack;
                if (tb_pack.size() < b_cells) tb_pack.resize(b_cells);
                std::vector<float> pM(M2 + 1, NINF), pI1(M2 + 1, NINF), pD1(M2 + 1, NINF), pI2(M2 + 1, NINF), pD2(M2 + 1, NINF);
                std::vector<float> cM(M2 + 1, NINF), cI1(M2 + 1, NINF), cD1(M2 + 1, NINF), cI2(M2 + 1, NINF), cD2(M2 + 1, NINF);
                pM[0] = 0.0f;
                for (int j = 1; j <= M2; ++j) { pD1[j] = ld1 + le1 * (j - 1); pD2[j] = ld2 + le2 * (j - 1); }

                for (int i = 1; i <= M1; ++i) {
                    int lo = S_prof.jlo[i - 1], hi = S_prof.jhi[i - 1];
                    int j_st = lo + 1, j_en = hi + 1;
                    // Clear active band slice + boundary sentinels
                    if (j_st > 0) { cM[j_st - 1] = cI1[j_st - 1] = cD1[j_st - 1] = cI2[j_st - 1] = cD2[j_st - 1] = NINF; }
                    if (lo == 0) { cM[0] = NINF; cI1[0] = ld1 + le1 * (i - 1); cI2[0] = ld2 + le2 * (i - 1); cD1[0] = cD2[0] = NINF; }
                    const float* srow = S_prof.vals.data() + S_prof.row_off[i - 1];
                    size_t roff = S_prof.row_off[i - 1];
                    for (int j = j_st; j <= j_en; ++j) {
                        size_t idx = roff + (size_t)(j - 1 - lo);
                        float v0 = pM[j - 1] + lmm; uint8_t st_m = 0;
                        float v1 = pI1[j - 1] + l1me1; if (v1 > v0) { v0 = v1; st_m = 1; }
                        float v2 = pD1[j - 1] + l1me1; if (v2 > v0) { v0 = v2; st_m = 2; }
                        float v3 = pI2[j - 1] + l1me2; if (v3 > v0) { v0 = v3; st_m = 3; }
                        float v4 = pD2[j - 1] + l1me2; if (v4 > v0) { v0 = v4; st_m = 4; }
                        cM[j] = v0 + srow[j - 1 - lo];
                        uint16_t pk = (uint16_t)st_m;
                        float im1 = pM[j] + ld1, ii1 = pI1[j] + le1;
                        if (im1 >= ii1) { cI1[j] = im1; } else { cI1[j] = ii1; pk |= (1u << 3); }
                        float im2 = pM[j] + ld2, ii2 = pI2[j] + le2;
                        if (im2 >= ii2) { cI2[j] = im2; } else { cI2[j] = ii2; pk |= (3u << 9); }
                        float dm1 = cM[j - 1] + ld1, dd1 = cD1[j - 1] + le1;
                        if (dm1 >= dd1) { cD1[j] = dm1; } else { cD1[j] = dd1; pk |= (2u << 6); }
                        float dm2 = cM[j - 1] + ld2, dd2 = cD2[j - 1] + le2;
                        if (dm2 >= dd2) { cD2[j] = dm2; } else { cD2[j] = dd2; pk |= (4u << 12); }
                        tb_pack[idx] = pk;
                    }
                    // Reset previous row's active band cells to NINF before swap so out-of-band reads stay NINF!
                    if (i > 1) {
                        int plo = S_prof.jlo[i - 2], phi = S_prof.jhi[i - 2];
                        for (int j = plo; j <= phi + 1; ++j) pM[j] = pI1[j] = pD1[j] = pI2[j] = pD2[j] = NINF;
                    } else {
                        std::fill(pM.begin(), pM.end(), NINF); std::fill(pD1.begin(), pD1.end(), NINF); std::fill(pD2.begin(), pD2.end(), NINF);
                    }
                    std::swap(pM, cM); std::swap(pI1, cI1); std::swap(pD1, cD1); std::swap(pI2, cI2); std::swap(pD2, cD2);
                }
                // Backtrack Viterbi match path and inject unit posterior mass (wp_prof * 1.0f) into C_band!
                int ci = M1, cj = M2;
                float best_end = pM[M2]; int cur_st = 0;
                if (pI1[M2] > best_end) { best_end = pI1[M2]; cur_st = 1; }
                if (pD1[M2] > best_end) { best_end = pD1[M2]; cur_st = 2; }
                if (pI2[M2] > best_end) { best_end = pI2[M2]; cur_st = 3; }
                if (pD2[M2] > best_end) { best_end = pD2[M2]; cur_st = 4; }
                float wp_prof = (1.0f - alpha_post);
                while (ci > 0 && cj > 0) {
                    int lo = S_prof.jlo[ci - 1], hi = S_prof.jhi[ci - 1];
                    if (cj - 1 < lo || cj - 1 > hi) {
                        if (cj - 1 > hi) cj--; else ci--;
                        continue;
                    }
                    size_t idx = S_prof.row_off[ci - 1] + (size_t)(cj - 1 - lo);
                    const uint16_t pk = tb_pack[idx];
                    if (cur_st == 0) {
                        C_band.vals[idx] += wp_prof;
                        cur_st = (int)(pk & 7u);
                        ci--; cj--;
                    } else if (cur_st == 1) {
                        cur_st = (int)((pk >> 3) & 7u); ci--;
                    } else if (cur_st == 2) {
                        cur_st = (int)((pk >> 6) & 7u); cj--;
                    } else if (cur_st == 3) {
                        cur_st = (int)((pk >> 9) & 7u); ci--;
                    } else {
                        cur_st = (int)((pk >> 12) & 7u); cj--;
                    }
                }
                trim_tl_vec(tb_pack);
            }

            res = mea_dp_align_banded(C_band);
            if (!use_band || full || !res.touched_band) break;
            // Double band width until path does not touch band boundary or falls back to full width!
            int max_m = std::max(M1, M2);
            if (half_w >= max_m / 2) {
                half_w = max_m;
            } else {
                half_w = std::min(max_m, half_w * 2);
            }
        }

        int M_out = (int)res.col_a.size();
        out.M = M_out;
        out.pos.assign((size_t)out.seqs.size() * M_out, -1);
        for (int c = 0; c < M_out; ++c) {
            int ca = res.col_a[c], cb = res.col_b[c];
            if (ca >= 0) {
                for (size_t k = 0; k < A.seqs.size(); ++k)
                    out.pos[(size_t)k * M_out + c] = A.pos[(size_t)k * M1 + ca];
            }
            if (cb >= 0) {
                for (size_t k = 0; k < B.seqs.size(); ++k)
                    out.pos[(size_t)(A.seqs.size() + k) * M_out + c] = B.pos[(size_t)k * M2 + cb];
            }
        }
        return out;
    };

    (void)hub_ids; (void)n_hubs;

    // Execute progressive MEA merges lazily: leaf profiles created ONLY on merge and freed immediately!
    std::vector<Profile> profs(2 * N - 1);
    for (int m = 0; m < (int)merges.size(); ++m) {
        int a = merges[m].a, b = merges[m].b;
        Profile pA = (a < N) ? make_leaf_profile(a) : std::move(profs[a]);
        Profile pB = (b < N) ? make_leaf_profile(b) : std::move(profs[b]);
        profs[N + m] = align_two_profiles(pA, pB, N > 256);
        if (a >= N) profs[a] = Profile{};
        if (b >= N) profs[b] = Profile{};
    }
    Profile root = std::move(profs[2 * N - 2]);

    auto eval_alignment_ea = [&](const Profile& P) -> double {
        std::vector<int> row_of(N, -1);
        for (int k = 0; k < (int)P.seqs.size(); ++k) row_of[P.seqs[k]] = k;
        std::vector<std::vector<int>> col_of(N);
        for (int u = 0; u < N; ++u) {
            col_of[u].assign(lens[u], -1);
            int ku = row_of[u];
            for (int c = 0; c < P.M; ++c) {
                int r = P.pos[(size_t)ku * P.M + c];
                if (r >= 0) col_of[u][r] = c;
            }
        }
        double score = 0.0;
        for (int e = 0; e < n_edges; ++e) {
            int u = edges[e].first, v = edges[e].second;
            double w = seq_weights[u] * seq_weights[v] * (double)edge_w[e];
            const auto& sp = posts[e];
            const auto& cu = col_of[u]; const auto& cv = col_of[v];
            for (int i = 0; i < sp.L1; ++i) {
                int ci = cu[i]; if (ci < 0) continue;
                for (int p = sp.row_ptr[i]; p < sp.row_ptr[i + 1]; ++p) {
                    if (cv[sp.col_idx[p]] == ci) score += w * (double)sp.vals[p];
                }
            }
        }
        return score;
    };

    auto extract_subprofile = [&](const Profile& full, const std::vector<uint8_t>& in_grp) -> Profile {
        Profile sub;
        std::vector<int> rows;
        for (size_t k = 0; k < full.seqs.size(); ++k) {
            if (in_grp[full.seqs[k]]) { sub.seqs.push_back(full.seqs[k]); rows.push_back((int)k); }
        }
        std::vector<int> keep_cols;
        keep_cols.reserve(full.M);
        for (int c = 0; c < full.M; ++c) {
            bool any = false;
            for (int r : rows) if (full.pos[(size_t)r * full.M + c] >= 0) { any = true; break; }
            if (any) keep_cols.push_back(c);
        }
        sub.M = (int)keep_cols.size();
        sub.pos.resize((size_t)rows.size() * sub.M);
        for (size_t kr = 0; kr < rows.size(); ++kr)
            for (int c = 0; c < sub.M; ++c)
                sub.pos[(size_t)kr * sub.M + c] = full.pos[(size_t)rows[kr] * full.M + keep_cols[c]];
        return sub;
    };

    if (n_refine_rounds > 0 && N >= 3 && N <= 512) {
        double cur_ea = eval_alignment_ea(root);
        std::vector<std::vector<int>> sub_leaves(2 * N - 1);
        for (int u = 0; u < N; ++u) sub_leaves[u] = {u};
        for (int m = 0; m < (int)merges.size(); ++m) {
            int nid = N + m;
            const auto& la = sub_leaves[merges[m].a]; const auto& lb = sub_leaves[merges[m].b];
            sub_leaves[nid].reserve(la.size() + lb.size());
            sub_leaves[nid].insert(sub_leaves[nid].end(), la.begin(), la.end());
            sub_leaves[nid].insert(sub_leaves[nid].end(), lb.begin(), lb.end());
        }
        std::vector<int> split_nodes;
        for (int nid = 0; nid < 2 * N - 2; ++nid) {
            if (!sub_leaves[nid].empty() && (int)sub_leaves[nid].size() < N) split_nodes.push_back(nid);
        }
        for (int r = 0; r < n_refine_rounds; ++r) {
            bool improved = false;
            int step = std::max(1, (int)split_nodes.size() / 160);
            std::vector<int> cand_nids;
            for (size_t idx = 0; idx < split_nodes.size(); idx += step) cand_nids.push_back(split_nodes[idx]);
            if ((size_t)root.M * (size_t)root.M > 4000000ULL) ensure_seriation();
            const int n_cuts = (int)cand_nids.size();
            const int max_ref_w = ((size_t)root.M * (size_t)N > 65536ULL) ? 1 : 8;
            // Precompute root residue->column index and per-edge EA once per accepted root state!
            std::vector<int> root_row_of(N, -1);
            std::vector<std::vector<int>> root_col_of(N);
            std::vector<double> root_edge_ea(n_edges, 0.0);
            auto rebuild_root_index = [&]() {
                for (int k = 0; k < (int)root.seqs.size(); ++k) root_row_of[root.seqs[k]] = k;
                for (int u = 0; u < N; ++u) {
                    root_col_of[u].assign(lens[u], -1);
                    const int ku = root_row_of[u];
                    const int* rpos = root.pos.data() + (size_t)ku * root.M;
                    for (int c = 0; c < root.M; ++c) if (rpos[c] >= 0) root_col_of[u][rpos[c]] = c;
                }
                double tot_s = 0.0;
                for (int e = 0; e < n_edges; ++e) {
                    const int u = edges[e].first, v = edges[e].second;
                    const double w = seq_weights[u] * seq_weights[v] * (double)edge_w[e];
                    const auto& sp = posts[e];
                    const auto& cu = root_col_of[u]; const auto& cv = root_col_of[v];
                    double es = 0.0;
                    for (int i = 0; i < sp.L1; ++i) {
                        const int ci = cu[i]; if (ci < 0) continue;
                        for (int p = sp.row_ptr[i]; p < sp.row_ptr[i + 1]; ++p) {
                            if (cv[sp.col_idx[p]] == ci) es += w * (double)sp.vals[p];
                        }
                    }
                    root_edge_ea[e] = es;
                    tot_s += es;
                }
                cur_ea = tot_s;
            };
            rebuild_root_index();

            int c_idx = 0;
            while (c_idx < n_cuts) {
                const int w_end = std::min(n_cuts, c_idx + max_ref_w);
                const int w_len = w_end - c_idx;
                std::vector<Profile> cands(w_len);
                std::vector<double> delta_eas(w_len, -1e30);
                #pragma omp parallel for schedule(dynamic, 1) if (w_len > 1)
                for (int wi = 0; wi < w_len; ++wi) {
                    int nid = cand_nids[c_idx + wi];
                    std::vector<uint8_t> in_A(N, 0), in_B(N, 1);
                    for (int u : sub_leaves[nid]) { in_A[u] = 1; in_B[u] = 0; }
                    Profile pA = extract_subprofile(root, in_A);
                    Profile pB = extract_subprofile(root, in_B);
                    Profile P = align_two_profiles(pA, pB, N > 256);

                    // Exact incremental cross-edge Delta-EA: within-A and within-B pairwise alignments are invariant!
                    std::vector<int> p_row_of(N, -1);
                    for (int k = 0; k < (int)P.seqs.size(); ++k) p_row_of[P.seqs[k]] = k;
                    std::vector<std::vector<int>> p_col_of(N);
                    double d_ea = 0.0;
                    for (int u : sub_leaves[nid]) {
                        for (const auto& nb : seq_adj[u]) {
                            const int v = nb.other;
                            if (in_A[v]) continue; // strictly cross-edges (A <-> B) visited once each!
                            const int e = nb.eid;
                            if (p_col_of[u].empty()) {
                                p_col_of[u].assign(lens[u], -1);
                                const int* rp = P.pos.data() + (size_t)p_row_of[u] * P.M;
                                for (int c = 0; c < P.M; ++c) if (rp[c] >= 0) p_col_of[u][rp[c]] = c;
                            }
                            if (p_col_of[v].empty()) {
                                p_col_of[v].assign(lens[v], -1);
                                const int* rp = P.pos.data() + (size_t)p_row_of[v] * P.M;
                                for (int c = 0; c < P.M; ++c) if (rp[c] >= 0) p_col_of[v][rp[c]] = c;
                            }
                            const int eu = edges[e].first, ev = edges[e].second;
                            const double w = seq_weights[eu] * seq_weights[ev] * (double)edge_w[e];
                            const auto& sp = posts[e];
                            const auto& cu = p_col_of[eu]; const auto& cv = p_col_of[ev];
                            double new_es = 0.0;
                            for (int i = 0; i < sp.L1; ++i) {
                                const int ci = cu[i]; if (ci < 0) continue;
                                for (int p = sp.row_ptr[i]; p < sp.row_ptr[i + 1]; ++p) {
                                    if (cv[sp.col_idx[p]] == ci) new_es += w * (double)sp.vals[p];
                                }
                            }
                            d_ea += (new_es - root_edge_ea[e]);
                        }
                    }
                    cands[wi] = std::move(P);
                    delta_eas[wi] = d_ea;
                }
                int win_wi = -1;
                for (int wi = 0; wi < w_len; ++wi) {
                    if (delta_eas[wi] > 1e-4) { win_wi = wi; break; }
                }
                if (win_wi >= 0) {
                    root = std::move(cands[win_wi]);
                    rebuild_root_index();
                    improved = true;
                    c_idx += win_wi + 1;
                } else {
                    c_idx = w_end;
                }
            }
            if (!improved) break;
        }
    }

    int M_final = root.M;
    g_last_msa.M = M_final;
    g_last_msa.aln_pos.assign((size_t)N * M_final, -1);
    for (size_t k = 0; k < root.seqs.size(); ++k) {
        int u = root.seqs[k];
        std::memcpy(g_last_msa.aln_pos.data() + (size_t)u * M_final,
                    root.pos.data() + k * M_final,
                    (size_t)M_final * sizeof(int32_t));
    }

    g_last_msa.col_gamma.assign(M_final, 0.0f);
    std::vector<std::vector<int>> col_of(N);
    for (int u = 0; u < N; ++u) {
        col_of[u].assign(lens[u], -1);
        for (int c = 0; c < M_final; ++c) {
            int r = g_last_msa.aln_pos[(size_t)u * M_final + c];
            if (r >= 0) col_of[u][r] = c;
        }
    }
    std::vector<double> col_num(M_final, 0.0), col_den(M_final, 0.0);
    for (int e = 0; e < n_edges; ++e) {
        int u = edges[e].first, v = edges[e].second;
        double w = (double)edge_w[e];
        const auto& sp = posts[e];
        for (int c = 0; c < M_final; ++c) {
            int ru = g_last_msa.aln_pos[(size_t)u * M_final + c];
            int rv = g_last_msa.aln_pos[(size_t)v * M_final + c];
            if (ru >= 0 && rv >= 0) {
                col_den[c] += w;
                int lo = sp.row_ptr[ru], hi = sp.row_ptr[ru + 1];
                auto it = std::lower_bound(sp.col_idx.begin() + lo, sp.col_idx.begin() + hi, rv);
                if (it != sp.col_idx.begin() + hi && *it == rv) {
                    col_num[c] += w * (double)sp.vals[(size_t)(it - sp.col_idx.begin())];
                }
            }
        }
    }
    for (int c = 0; c < M_final; ++c) {
        g_last_msa.col_gamma[c] = (col_den[c] > 1e-6) ? (float)std::clamp(col_num[c] / col_den[c], 0.0, 1.0) : 0.0f;
    }
    return 0;
}


int cladon_msa_get_dims(int* out_N, int* out_M, float* out_stats6) {
    *out_N = g_last_msa.N;
    *out_M = g_last_msa.M;
    if (out_stats6) {
        out_stats6[0] = g_last_msa.em_delta1;
        out_stats6[1] = g_last_msa.em_eps1;
        out_stats6[2] = g_last_msa.em_delta2;
        out_stats6[3] = g_last_msa.em_eps2;
        out_stats6[4] = g_last_msa.mean_beta_ka;
        out_stats6[5] = g_last_msa.rejected_rearr_frac;
    }
    return 0;
}

int cladon_msa_copy_result(int32_t* out_aln_pos, float* out_col_gamma) {
    if (out_aln_pos && !g_last_msa.aln_pos.empty())
        std::memcpy(out_aln_pos, g_last_msa.aln_pos.data(), g_last_msa.aln_pos.size() * sizeof(int32_t));
    if (out_col_gamma && !g_last_msa.col_gamma.empty())
        std::memcpy(out_col_gamma, g_last_msa.col_gamma.data(), g_last_msa.col_gamma.size() * sizeof(float));
    return 0;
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


// Universal 1-Nat Karlin-Altschul Null-Drift Time:
// Solves D_KL(pi x pi || P_t) = -sum_{a,b} pi_a pi_b ln(P_t(a->b)/pi_b) = 1.0 nat across all alphabets A >= 2
// (eliminating the alphabet-specific half-t_near DNA factor and A_dim == 4 branch).
static double ctmc_unit_nat_null_drift_time(
    int S, const double* pi, const double* evals, const double* U, const double* Uinv
) {
    if (S < 2 || S > 32) return 0.5;
    auto kl_null = [&](double t) -> double {
        double ex[32];
        for (int k = 0; k < S; ++k) ex[k] = std::exp(evals[k] * t);
        double kl01 = 0.0;
        for (int a = 0; a < S; ++a) {
            if (pi[a] <= 0.0) continue;
            for (int b = 0; b < S; ++b) {
                if (pi[b] <= 0.0) continue;
                double pab = 0.0;
                for (int k = 0; k < S; ++k) pab += U[a * S + k] * ex[k] * Uinv[k * S + b];
                pab = std::max(pab, 1e-15);
                kl01 += pi[a] * pi[b] * (-std::log(pab / pi[b]));
            }
        }
        return kl01;
    };
    // kl_null(t) decreases monotonically from +inf (t -> 0) to 0 (t -> +inf).
    double lo = 1e-5, hi = 4.0;
    while (kl_null(hi) > 1.0 && hi < 64.0) hi *= 2.0;
    for (int it = 0; it < 44; ++it) {
        double mid = 0.5 * (lo + hi);
        if (kl_null(mid) > 1.0) lo = mid; else hi = mid;
    }
    return 0.5 * (lo + hi);
}

int cladon_kernel_plan7_project(
    int N, const int64_t* offsets, const uint8_t* aa_flat,
    const float* q3di_flat, const float* zperp_f32, const uint16_t* zperp_f16, const float* qpssm_flat,
    int A_dim,
    const double* pi_seq, const double* ev_seq, const double* U_seq, const double* Uinv_seq,
    const double* pi_3di, const double* ev_3di, const double* U_3di, const double* Uinv_3di,
    int D_emb,
    float rho_3di, float w_seq, float w_3di, float w_emb, float w_pssm,
    int K_core, const int* core_ids, int M_B, const int* core_pos, const float* core_col_gamma,
    float em_d1, float em_e1, float em_d2, float em_e2,
    float match_occ_min,
    int n_groups, const int* seq_group, const float* group_core_w,
    int* out_col, int* out_M_m, int* out_match_cols, float* out_match_gamma, float* out_t_mid
) {
    if (N <= 0 || !offsets || !aa_flat || !pi_seq || !out_col) return -1;
    CTMCEigen m_seq, m_3di;
    m_seq.S = A_dim;
    m_seq.pi.assign(pi_seq, pi_seq + A_dim);
    m_seq.evals.assign(ev_seq, ev_seq + A_dim);
    m_seq.U.assign(U_seq, U_seq + A_dim * A_dim);
    m_seq.Uinv.assign(Uinv_seq, Uinv_seq + A_dim * A_dim);
    const double t_mid = ctmc_unit_nat_null_drift_time(A_dim, pi_seq, ev_seq, U_seq, Uinv_seq);
    std::vector<float> M_seq_mid, M_3di_mid;
    compute_M_ratio(m_seq, t_mid, M_seq_mid);
    const bool use_3di = (q3di_flat != nullptr && pi_3di != nullptr && w_3di > 0.0f);
    if (use_3di) {
        m_3di.S = 20;
        m_3di.pi.assign(pi_3di, pi_3di + 20);
        m_3di.evals.assign(ev_3di, ev_3di + 20);
        m_3di.U.assign(U_3di, U_3di + 400);
        m_3di.Uinv.assign(Uinv_3di, Uinv_3di + 400);
        compute_M_ratio(m_3di, rho_3di * t_mid, M_3di_mid);
    }
    std::vector<float> pi32(A_dim);
    for (int a = 0; a < A_dim; ++a) pi32[a] = (float)pi_seq[a];
    if (out_t_mid) *out_t_mid = (float)t_mid;
    return cladon::plan7::kernel_plan7_project_impl(
        N, offsets, aa_flat, q3di_flat, zperp_f32, zperp_f16, qpssm_flat,
        A_dim, D_emb, pi32.data(), M_seq_mid.data(), use_3di ? M_3di_mid.data() : nullptr,
        K_core, M_B, core_ids, core_pos, core_col_gamma,
        w_seq, w_3di, w_emb, w_pssm, em_d1, em_e1, em_d2, em_e2, match_occ_min,
        n_groups, seq_group, group_core_w,
        out_col, out_M_m, out_match_cols, out_match_gamma
    );
}

int cladon_bka_pack_all_buckets(
    int N, const int64_t* offsets, const uint8_t* aa_flat,
    const float* q3di_flat, const float* zperp_f32, const uint16_t* zperp_f16, const float* qpssm_flat,
    int A_dim,
    const double* pi_seq, const double* ev_seq, const double* U_seq, const double* Uinv_seq,
    const double* pi_3di, const double* ev_3di, const double* U_3di, const double* Uinv_3di,
    int D_emb,
    float rho_3di, float w_seq, float w_3di, float w_emb, float w_pssm,
    float em_d1, float em_e1, float em_d2, float em_e2,
    float t_mid_in, int M_in, int M_m, int* match_cols, int* out_col
) {
    if (N <= 0 || !offsets || !aa_flat || !pi_seq || !out_col) return -1;
    CTMCEigen m_seq, m_3di;
    m_seq.S = A_dim;
    m_seq.pi.assign(pi_seq, pi_seq + A_dim);
    m_seq.evals.assign(ev_seq, ev_seq + A_dim);
    m_seq.U.assign(U_seq, U_seq + A_dim * A_dim);
    m_seq.Uinv.assign(Uinv_seq, Uinv_seq + A_dim * A_dim);
    const double t_mid = (t_mid_in > 0.0f) ? (double)t_mid_in : ctmc_unit_nat_null_drift_time(A_dim, pi_seq, ev_seq, U_seq, Uinv_seq);
    std::vector<float> M_seq_mid, M_3di_mid;
    compute_M_ratio(m_seq, t_mid, M_seq_mid);
    const bool use_3di = (q3di_flat != nullptr && pi_3di != nullptr && w_3di > 0.0f);
    if (use_3di) {
        m_3di.S = 20;
        m_3di.pi.assign(pi_3di, pi_3di + 20);
        m_3di.evals.assign(ev_3di, ev_3di + 20);
        m_3di.U.assign(U_3di, U_3di + 400);
        m_3di.Uinv.assign(Uinv_3di, Uinv_3di + 400);
        compute_M_ratio(m_3di, rho_3di * t_mid, M_3di_mid);
    }
    std::vector<float> pi32(A_dim);
    for (int a = 0; a < A_dim; ++a) pi32[a] = (float)pi_seq[a];
    return cladon::plan7::bka_pack_all_buckets_impl(
        N, offsets, aa_flat, q3di_flat, zperp_f32, zperp_f16, qpssm_flat,
        A_dim, D_emb, pi32.data(), M_seq_mid.data(), use_3di ? M_3di_mid.data() : nullptr,
        w_seq, w_3di, w_emb, w_pssm, em_d1, em_e1, em_d2, em_e2,
        M_in, M_m, match_cols, out_col
    );
}

} // extern "C"
