#pragma once
// =================================================================================================
// Unified Scale-Free Recursive Multiple Sequence Alignment Engine (N = 2 .. 100,000+, all alphabets).
//
// Replaces the N <= 256 / N > 256 Plan-7 split and retires 8 open heuristic constant cliffs:
//   - Self-excluded cross-sequence homologous-residue submodular backbone (CELF lazy greedy, O(N) RAM)
//   - Complete all-pairs 8-lane SIMD 2-node MI-quadrature Pair-HMM + 50/50 witness consistency
//   - Length-balanced UPGMA + O(nnz log M) Sparse Fenwick colinear DP with Shannon channel-capacity
//     Bayes-AMA disconnected-component flush-packing + tree-cut refinement
//   - Two-Stage Generative Template-HMM placement (64-row checkpointed 8-lane SIMD, dense <= 4M cells
//     and 64-row tiled O(M + L) RAM > 4M cells) with exact 0-1 Bayes-AMA unaligned decoding
//   - Recursive alignment of inter-column insertion slots through the identical solver
// =================================================================================================
#include <atomic>
#include <mutex>
#include "cladon_phylo_core.hpp"
#include "cladon_pair_engine.hpp"
#include "cladon_rna_structure.hpp"
#include "cladon_msa_core.hpp"
#include "cladon_msa_cuda_host.hpp"
#include <queue>

namespace cladon {
namespace unified_msa {

using std::array;
using std::pair;
using std::vector;

struct Seg {
    int u;
    int from;
    int to;
    inline int len() const { return to - from; }
};

struct SubResult {
    vector<vector<int>> col; // col[seg_idx][0..len-1] in 0..M-1
    vector<float> gamma;     // [M] posterior column reliability in [0, 1]
    int M = 0;
};

// 64-row tiled O(M + L)-RAM occupancy-weighted Jacobi-Sinkhorn EBA for mega-templates (M * L > 4,000,000)
struct TiledWeightedSinkhornEBA {
    float w_evt = 1.0f;
    vector<float> rmu, rinv, cmu, cinv, alpha, beta, rmu2, rinv2, cmu2, cinv2;

    void init(const float* E1, int M1, const float* E2, int M2, int D, const double* wa) {
        rmu.assign(M1, 0.0f); rinv.assign(M1, 1.0f);
        cmu.assign(M2, 0.0f); cinv.assign(M2, 1.0f);
        alpha.assign(M1, 0.0f); beta.assign(M2, 0.0f);
        rmu2.assign(M1, 0.0f); rinv2.assign(M1, 1.0f);
        cmu2.assign(M2, 0.0f); cinv2.assign(M2, 1.0f);
        w_evt = 1.0f;
        if (M1 <= 0 || M2 <= 0 || D <= 0) return;

        constexpr int TR = 64;
        const size_t wide = ((size_t)M2 + 15) / 16 * 16;
        vector<float> tile((size_t)std::min(M1, TR) * wide);
        double W1 = 0.0;
        for (int i = 0; i < M1; ++i) W1 += wa ? std::max(wa[i], 1e-6) : 1.0;
        if (!(W1 > 0.0)) W1 = (double)M1;

        vector<double> csum(M2, 0.0), csq(M2, 0.0);
        for (int i0 = 0; i0 < M1; i0 += TR) {
            const int bh = std::min(TR, M1 - i0);
            pairs::products_nt(E1 + (size_t)i0 * D, bh, E2, M2, D, tile.data(), wide);
            for (int r = 0; r < bh; ++r) {
                const int i = i0 + r;
                const double wi = wa ? std::max(wa[i], 1e-6) : 1.0;
                const float* row = tile.data() + (size_t)r * wide;
                double rs = 0.0, r2 = 0.0;
                for (int j = 0; j < M2; ++j) {
                    const double v = (double)row[j];
                    rs += v; r2 += v * v;
                    csum[j] += wi * v; csq[j] += wi * v * v;
                }
                const double m = rs / (double)M2;
                rmu[i] = (float)m;
                rinv[i] = (float)(1.0 / std::sqrt(std::max(1e-6, r2 / (double)M2 - m * m)));
            }
        }
        for (int j = 0; j < M2; ++j) {
            const double m = csum[j] / W1;
            cmu[j] = (float)m;
            cinv[j] = (float)(1.0 / std::sqrt(std::max(1e-6, csq[j] / W1 - m * m)));
        }

        const double M_max = std::max({1.0, W1, (double)M2});
        const float log_mmax = (float)std::log(M_max);
        const double row_slack = std::max(0.0, W1 - (double)M2);
        const double col_slack = std::max(0.0, (double)M2 - W1);
        const float log_rslack = (row_slack > 1e-9) ? (float)std::log(row_slack) : -1e30f;
        const float log_cslack = (col_slack > 1e-9) ? (float)std::log(col_slack) : -1e30f;
        vector<float> cmax_v(M2, (col_slack > 1e-9) ? log_cslack : -1e30f);
        vector<double> col_acc(M2, (col_slack > 1e-9) ? 1.0 : 0.0);

        for (int i0 = 0; i0 < M1; i0 += TR) {
            const int bh = std::min(TR, M1 - i0);
            pairs::products_nt(E1 + (size_t)i0 * D, bh, E2, M2, D, tile.data(), wide);
            for (int r = 0; r < bh; ++r) {
                const int i = i0 + r;
                const double wi = wa ? std::max(wa[i], 1e-6) : 1.0;
                float* row = tile.data() + (size_t)r * wide;
                const float rm = rmu[i], ri = rinv[i];
                float rmx = (row_slack > 1e-9) ? log_rslack : -1e30f;
                for (int j = 0; j < M2; ++j) {
                    const float z1 = 0.5f * ((row[j] - rm) * ri + (row[j] - cmu[j]) * cinv[j]);
                    row[j] = z1;
                    if (z1 > rmx) rmx = z1;
                    const float cm = cmax_v[j];
                    if (z1 > cm) {
                        col_acc[j] = (cm > -1e29f) ? (col_acc[j] * std::exp((double)cm - (double)z1) + wi) : wi;
                        cmax_v[j] = z1;
                    } else {
                        col_acc[j] += wi * std::exp((double)z1 - (double)cm);
                    }
                }
                double racc = (row_slack > 1e-9) ? std::exp((double)log_rslack - (double)rmx) : 0.0;
                for (int j = 0; j < M2; ++j) racc += std::exp((double)row[j] - (double)rmx);
                alpha[i] = 0.5f * (rmx + (float)std::log(std::max(racc, 1e-30)) - log_mmax);
            }
        }
        for (int j = 0; j < M2; ++j) {
            beta[j] = 0.5f * (cmax_v[j] + (float)std::log(std::max(col_acc[j], 1e-30)) - log_mmax);
        }

        std::fill(csum.begin(), csum.end(), 0.0);
        std::fill(csq.begin(), csq.end(), 0.0);
        for (int i0 = 0; i0 < M1; i0 += TR) {
            const int bh = std::min(TR, M1 - i0);
            pairs::products_nt(E1 + (size_t)i0 * D, bh, E2, M2, D, tile.data(), wide);
            for (int r = 0; r < bh; ++r) {
                const int i = i0 + r;
                const double wi = wa ? std::max(wa[i], 1e-6) : 1.0;
                const float* row = tile.data() + (size_t)r * wide;
                const float rm = rmu[i], ri = rinv[i], ai = alpha[i];
                double rs = 0.0, r2 = 0.0;
                for (int j = 0; j < M2; ++j) {
                    const float z1 = 0.5f * ((row[j] - rm) * ri + (row[j] - cmu[j]) * cinv[j]);
                    const double u = (double)(z1 - (ai + beta[j]));
                    rs += u; r2 += u * u;
                    csum[j] += wi * u; csq[j] += wi * u * u;
                }
                const double m = rs / (double)M2;
                rmu2[i] = (float)m;
                rinv2[i] = (float)(1.0 / std::sqrt(std::max(1e-6, r2 / (double)M2 - m * m)));
            }
        }
        for (int j = 0; j < M2; ++j) {
            const double m = csum[j] / W1;
            cmu2[j] = (float)m;
            cinv2[j] = (float)(1.0 / std::sqrt(std::max(1e-6, csq[j] / W1 - m * m)));
        }

        if (M1 < 2 || M2 < 2) { w_evt = 1.0f; return; }
        const bool use_d3 = (M1 >= 3 && M2 >= 3);
        const int d1 = use_d3 ? (M1 - 2) : M1, d2 = use_d3 ? (M2 - 2) : M2;
        const double inv_d1 = 1.0 / (double)std::max(1, d1), inv_d2 = 1.0 / (double)std::max(1, d2);
        const float tau_r = std::sqrt(2.0f * std::log((float)std::max(2, d2)));
        const float tau_c = std::sqrt(2.0f * std::log((float)std::max(2, d1)));
        const float inv_rt3 = 0.5773502691896258f;
        vector<float> cmx(d2, -1e30f), prev2(M2), prev1(M2), cur(M2);
        double sum_er = 0.0;
        for (int i0 = 0; i0 < M1; i0 += TR) {
            const int bh = std::min(TR, M1 - i0);
            pairs::products_nt(E1 + (size_t)i0 * D, bh, E2, M2, D, tile.data(), wide);
            for (int r = 0; r < bh; ++r) {
                const int i = i0 + r;
                const float* row = tile.data() + (size_t)r * wide;
                const float rm = rmu[i], ri = rinv[i], ai = alpha[i], rm2 = rmu2[i], ri2 = rinv2[i];
                for (int j = 0; j < M2; ++j) {
                    const float z1 = 0.5f * ((row[j] - rm) * ri + (row[j] - cmu[j]) * cinv[j]);
                    const float u = z1 - (ai + beta[j]);
                    cur[j] = 0.5f * ((u - rm2) * ri2 + (u - cmu2[j]) * cinv2[j]);
                }
                if (use_d3) {
                    if (i >= 2) {
                        float rmx = -1e30f;
                        for (int j = 0; j < d2; ++j) {
                            const float v = (prev2[j] + prev1[j + 1] + cur[j + 2]) * inv_rt3;
                            if (v > rmx) rmx = v;
                            if (v > cmx[j]) cmx[j] = v;
                        }
                        if (rmx > tau_r) sum_er += (double)(rmx - tau_r);
                    }
                    prev2.swap(prev1); prev1.swap(cur);
                } else {
                    float rmx = -1e30f;
                    for (int j = 0; j < d2; ++j) {
                        const float v = cur[j];
                        if (v > rmx) rmx = v;
                        if (v > cmx[j]) cmx[j] = v;
                    }
                    if (rmx > tau_r) sum_er += (double)(rmx - tau_r);
                }
            }
        }
        double sum_ec = 0.0;
        for (int j = 0; j < d2; ++j) if (cmx[j] > tau_c) sum_ec += (double)(cmx[j] - tau_c);
        w_evt = (float)std::log1p(sum_er * inv_d1 + sum_ec * inv_d2);
    }

    inline void transform_tile(const float* raw_tile, size_t wide, int i0, int bh, int M2, float scale_we, float shift, float* out_tile) const {
        for (int r = 0; r < bh; ++r) {
            const int i = i0 + r;
            const float* src = raw_tile + (size_t)r * wide;
            float* dst = out_tile + (size_t)r * wide;
            const float rm = rmu[i], ri = rinv[i], ai = alpha[i], rm2 = rmu2[i], ri2 = rinv2[i];
#ifdef _OPENMP
            #pragma omp simd
#endif
            for (int j = 0; j < M2; ++j) {
                const float z1 = 0.5f * ((src[j] - rm) * ri + (src[j] - cmu[j]) * cinv[j]);
                const float u = z1 - (ai + beta[j]);
                const float z2 = 0.5f * ((u - rm2) * ri2 + (u - cmu2[j]) * cinv2[j]);
                dst[j] = scale_we * (z2 + shift);
            }
            for (size_t j = M2; j < wide; ++j) dst[j] = 0.0f;
        }
    }
};

struct UnifiedSolver {
    static constexpr int K_CORE = 32;

    int N = 0;
    const int64_t* offsets = nullptr;
    const uint8_t* aa_flat = nullptr;
    const float* q3_flat = nullptr;
    const float* z32_flat = nullptr;
    const uint16_t* z16_flat = nullptr;
    const float* qp_flat = nullptr;
    const float* top_sketches = nullptr;
    int top_sketch_dim = 0;

    int A_dim = 20;
    int D_emb = 0;
    float w_seq = 1.0f, w_3di = 1.0f, w_emb = 1.0f, w_pssm = 1.0f;
    int n_cons_rounds = 2;
    int n_ref_rounds = 2;
    int do_em_gaps = 1;
    bool is_rna = false;
    bool use_gpu_msa = false;
    double t_near_seq = 0.5, t_far_seq = 1.5;

    // Lazy thread-safe whole-corpus RNA McCaskill cache (only folded AFTER Pass-1 confirms n_hom_merges > 0 -> 0 overhead on nulls!):
    mutable std::mutex rna_fold_mtx;
    mutable vector<rna_struct::RnaSeqFold> rna_folds;
    void ensure_rna_folds() const {
        if (!is_rna || N < 2 || offsets[N] <= 0) return;
        std::lock_guard<std::mutex> lk(rna_fold_mtx);
        if (!rna_folds.empty()) return;
        vector<rna_struct::RnaSeqFold> tmp(N);
#ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic, 1)
#endif
        for (int u = 0; u < N; ++u) {
            const int Lu = (int)(offsets[u + 1] - offsets[u]);
            tmp[u] = rna_struct::fold_rna_mccaskill(aa_flat + offsets[u], Lu, 0.005f);
        }
        rna_folds.swap(tmp);
    }

    vector<float> M_seq[2];     // [0]=near, [1]=far, size A_dim * A_dim
    vector<float> log_M_seq[2];
    vector<float> M_3di[2];     // size 400 if protein
    vector<float> inv_pi_seq;   // size A_dim
    double H_seq = 1.38629436;  // Shannon entropy of pi_seq in nats
    double d_null = 0.42;       // Null KL drift D_KL(pi x pi || M_far) in nats
    float eps2_kl_floor = 0.90f;

    // Precomputed residue-level transformed channels across entire corpus (for fast GEMM in template placement)
    vector<float> d3_near, d3_far, dp_scaled;

    PairHMMParams fitted_prm{0.030f, 0.68f, 0.006f, 0.94f};
    float mean_beta_ka = 1.0f;
    float rejected_rearr_frac = 0.0f;

    static void compute_ctmc_M_ratio(const CTMCEigen& ctmc, double t, vector<float>& M_out) {
        const int S = ctmc.S;
        vector<double> P((size_t)S * S);
        ctmc.transition_P(t, P.data());
        M_out.resize((size_t)S * S);
        for (int i = 0; i < S; ++i) {
            for (int j = 0; j < S; ++j) {
                M_out[(size_t)i * S + j] = (float)(P[(size_t)i * S + j] / std::max(ctmc.pi[j], 1e-12));
            }
        }
    }

    void init_models(
        const double* pi_seq, const double* ev_seq, const double* U_seq, const double* Uinv_seq,
        const double* pi_3di, const double* ev_3di, const double* U_3di, const double* Uinv_3di,
        float rho_3di,
        void (*mi_nodes_fn)(int, const double*, const double*, const double*, const double*, double&, double&)
    ) {
        const bool is_dna = (A_dim == 4);
        fitted_prm = default_pair_hmm_params(is_dna);

        CTMCEigen m_seq, m_3di;
        m_seq.S = A_dim;
        m_seq.pi.assign(pi_seq, pi_seq + A_dim);
        m_seq.evals.assign(ev_seq, ev_seq + A_dim);
        m_seq.U.assign(U_seq, U_seq + A_dim * A_dim);
        m_seq.Uinv.assign(Uinv_seq, Uinv_seq + A_dim * A_dim);

        H_seq = 0.0;
        inv_pi_seq.resize(A_dim);
        for (int a = 0; a < A_dim; ++a) {
            if (pi_seq[a] > 1e-15) H_seq -= pi_seq[a] * std::log(pi_seq[a]);
            inv_pi_seq[a] = (float)(1.0 / std::max(pi_seq[a], 1e-12));
        }
        if (H_seq <= 1e-6) H_seq = std::log((double)std::max(2, A_dim));

        double t_near = 0.5, t_far = 1.5;
        mi_nodes_fn(A_dim, pi_seq, ev_seq, U_seq, Uinv_seq, t_near, t_far);
        t_near_seq = t_near;
        t_far_seq  = t_far;
        const double ts[2] = {t_near, t_far};
        for (int k = 0; k < 2; ++k) {
            compute_ctmc_M_ratio(m_seq, ts[k], M_seq[k]);
            log_M_seq[k].resize(M_seq[k].size());
            for (size_t i = 0; i < M_seq[k].size(); ++i) log_M_seq[k][i] = std::log(std::max(M_seq[k][i], 1e-6f));
        }

        if (!is_dna && q3_flat && pi_3di && w_3di > 0.0f) {
            m_3di.S = 20;
            m_3di.pi.assign(pi_3di, pi_3di + 20);
            m_3di.evals.assign(ev_3di, ev_3di + 20);
            m_3di.U.assign(U_3di, U_3di + 400);
            m_3di.Uinv.assign(Uinv_3di, Uinv_3di + 400);
            for (int k = 0; k < 2; ++k) compute_ctmc_M_ratio(m_3di, rho_3di * ts[k], M_3di[k]);
        }

        const int64_t tot = offsets[N];
        if (!is_dna && tot > 0) {
            if (q3_flat && !M_3di[0].empty() && w_3di > 0.0f) {
                d3_near.resize((size_t)tot * 20);
                d3_far.resize((size_t)tot * 20);
#ifdef _OPENMP
                #pragma omp parallel for schedule(static)
#endif
                for (int64_t r = 0; r < tot; ++r) {
                    const float* q = q3_flat + (size_t)r * 20;
                    float* dn = d3_near.data() + (size_t)r * 20;
                    float* df = d3_far.data() + (size_t)r * 20;
                    for (int s = 0; s < 20; ++s) {
                        float sn = 0.0f, sf = 0.0f;
                        const float* mn = M_3di[0].data() + s * 20;
                        const float* mf = M_3di[1].data() + s * 20;
                        for (int c = 0; c < 20; ++c) { sn += mn[c] * q[c]; sf += mf[c] * q[c]; }
                        dn[s] = sn; df[s] = sf;
                    }
                }
            }
            if (qp_flat && w_pssm > 0.0f) {
                dp_scaled.resize((size_t)tot * 20);
#ifdef _OPENMP
                #pragma omp parallel for schedule(static)
#endif
                for (int64_t r = 0; r < tot; ++r) {
                    const float* qp = qp_flat + (size_t)r * 20;
                    float* dp = dp_scaled.data() + (size_t)r * 20;
                    for (int s = 0; s < 20; ++s) dp[s] = qp[s] * INV_PI_LG[s];
                }
            }
        }
        d_null = 0.0;
        for (int a = 0; a < A_dim; ++a) {
            for (int b = 0; b < A_dim; ++b) {
                d_null      += m_seq.pi[a] * m_seq.pi[b] * (-(double)w_seq * (double)log_M_seq[1][(size_t)a * A_dim + b]);
            }
        }
        if (d_null > 1e-6) {
            eps2_kl_floor = (float)std::clamp(1.0 - 0.25 * d_null, 0.70, 0.99);
        }
        const PairHMMParams p0_init = default_pair_hmm_params(is_dna);
        const double jump_cap0 = (double)p0_init.delta2 / std::max(1e-8, (1.0 - (double)p0_init.eps2) * (1.0 - (double)p0_init.eps2));
        if (fitted_prm.eps2 < eps2_kl_floor) fitted_prm.eps2 = eps2_kl_floor;
        const double d2_subcrit = jump_cap0 * (1.0 - (double)fitted_prm.eps2) * (1.0 - (double)fitted_prm.eps2);
        if ((double)fitted_prm.delta2 > d2_subcrit) fitted_prm.delta2 = (float)std::max(1e-6, d2_subcrit);
    }

    // Build unit-norm sketches for an arbitrary list of segments
    int build_seg_sketches(const vector<Seg>& segs, int depth, vector<float>& sk_out, bool par) const {
        (void)par;
        const int n = (int)segs.size();
        if (depth == 0 && top_sketches && top_sketch_dim > 0) {
            const int D = top_sketch_dim;
            sk_out.resize((size_t)n * D);
#ifdef _OPENMP
            #pragma omp parallel for schedule(static) if (par && n >= 64)
#endif
            for (int i = 0; i < n; ++i) {
                const float* src = top_sketches + (size_t)segs[i].u * D;
                float* dst = sk_out.data() + (size_t)i * D;
                double nrm = 0.0;
                for (int d = 0; d < D; ++d) nrm += (double)src[d] * (double)src[d];
                const float inv = (nrm > 1e-16) ? (float)(1.0 / std::sqrt(nrm)) : 0.0f;
                for (int d = 0; d < D; ++d) dst[d] = src[d] * inv;
            }
            return D;
        }
        const bool use_emb = (D_emb > 0 && (z32_flat || z16_flat));
        const int D = use_emb ? D_emb : (A_dim + 3 * A_dim * A_dim);
        sk_out.assign((size_t)n * D, 0.0f);
#ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic, 4) if (par && n >= 32)
#endif
        for (int i = 0; i < n; ++i) {
            const int64_t g0 = offsets[segs[i].u] + segs[i].from;
            const int L = segs[i].len();
            float* dst = sk_out.data() + (size_t)i * D;
            if (L > 0) {
                if (use_emb) {
                    vector<float> tmp(D);
                    for (int r = 0; r < L; ++r) {
                        // Note: for >2B offsets, read directly from 64-bit pointer!
                        if (z32_flat) {
                            const float* p = z32_flat + (size_t)(g0 + r) * D;
                            double nr = 0.0; for (int d = 0; d < D; ++d) nr += (double)p[d] * p[d];
                            const float iv = (nr > 1e-16) ? (float)(1.0 / std::sqrt(nr)) : 0.0f;
                            for (int d = 0; d < D; ++d) dst[d] += p[d] * iv;
                        } else {
                            const uint16_t* p = z16_flat + (size_t)(g0 + r) * D;
                            double nr = 0.0;
                            for (int d = 0; d < D; ++d) { tmp[d] = msa_fp16_to_fp32(p[d]); nr += (double)tmp[d] * tmp[d]; }
                            const float iv = (nr > 1e-16) ? (float)(1.0 / std::sqrt(nr)) : 0.0f;
                            for (int d = 0; d < D; ++d) dst[d] += tmp[d] * iv;
                        }
                    }
                } else {
                    const uint8_t* s = aa_flat + g0;
                    for (int r = 0; r < L; ++r) if (s[r] < A_dim) dst[s[r]] += 1.0f;
                    const int lags[3] = {1, 2, 4};
                    for (int li = 0; li < 3; ++li) {
                        const int lg = lags[li];
                        float* base = dst + A_dim + li * A_dim * A_dim;
                        for (int r = 0; r + lg < L; ++r) {
                            if (s[r] < A_dim && s[r + lg] < A_dim) base[s[r] * A_dim + s[r + lg]] += 1.0f;
                        }
                    }
                }
                double nrm = 0.0;
                for (int d = 0; d < D; ++d) nrm += (double)dst[d] * (double)dst[d];
                const float inv = (nrm > 1e-16) ? (float)(1.0 / std::sqrt(nrm)) : 0.0f;
                for (int d = 0; d < D; ++d) dst[d] *= inv;
            }
        }
        return D;
    }

    // CELF Lazy Submodular Greedy Backbone Selection on Self-Excluded Homologous-Residue Coverage (O(N) RAM!)
    vector<int> select_backbone(const vector<Seg>& segs, const float* sk_unit, int D_sk, int K_cap, bool par) const {
        (void)par;
        const int n = (int)segs.size();
        if (K_cap >= n) {
            vector<int> all(n);
            std::iota(all.begin(), all.end(), 0);
            return all;
        }
        const int m_ref = std::min(n, 4096);
        vector<int> ref_ids(m_ref);
        for (int r = 0; r < m_ref; ++r) {
            ref_ids[r] = (m_ref == n || m_ref <= 1) ? r : (int)(((int64_t)r * (n - 1)) / (m_ref - 1));
        }

        auto dot_sk = [&](int a, int b) -> double {
            return std::max(0.0, (double)pairs::dot_f32(sk_unit + (size_t)a * D_sk, sk_unit + (size_t)b * D_sk, D_sk));
        };

        vector<double> ref_wt(m_ref, 1.0);
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if (par && m_ref >= 128)
#endif
        for (int r = 0; r < m_ref; ++r) {
            const int i = ref_ids[r];
            const double inv_li = 1.0 / std::max(1, segs[i].len());
            double d = 0.0;
            for (int s = 0; s < m_ref; ++s) {
                const int k = ref_ids[s];
                if (k == i) continue;
                const double c = dot_sk(i, k) * (double)std::min(segs[i].len(), segs[k].len()) * inv_li;
                const double c2 = c * c;
                d += c2 * c2;
            }
            ref_wt[r] = 1.0 / std::max(1.0, d);
        }

        vector<float> have(m_ref, 0.0f);
        vector<uint8_t> chosen(n, 0);

        auto eval_gain = [&](int j) -> double {
            const int Lj = segs[j].len();
            if (Lj <= 0) return -1.0;
            double g = 0.0;
            for (int r = 0; r < m_ref; ++r) {
                const int i = ref_ids[r];
                if (i == j) continue;
                const float cov = (float)(dot_sk(i, j) * (double)std::min(segs[i].len(), Lj));
                if (cov > have[r]) g += ref_wt[r] * (double)(cov - have[r]);
            }
            return g;
        };

        vector<double> init_g(n, -1.0);
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if (par && n >= 128)
#endif
        for (int j = 0; j < n; ++j) init_g[j] = eval_gain(j);

        struct Node {
            double ub;
            int len;
            int id;
            int stamp;
            bool operator<(const Node& o) const {
                if (ub != o.ub) return ub < o.ub;
                if (len != o.len) return len < o.len;
                return id > o.id; // smallest canonical index wins ties
            }
        };
        std::priority_queue<Node> pq;
        for (int j = 0; j < n; ++j) pq.push({init_g[j], segs[j].len(), j, 0});

        int picked_cnt = 0;
        while (picked_cnt < K_cap && !pq.empty()) {
            Node top = pq.top();
            pq.pop();
            if (chosen[top.id]) continue;
            if (top.stamp == picked_cnt) {
                chosen[top.id] = 1;
                ++picked_cnt;
                const int Lj = segs[top.id].len();
                for (int r = 0; r < m_ref; ++r) {
                    const int i = ref_ids[r];
                    if (i == top.id) {
                        continue;
                    } else {
                        const float cov = (float)(dot_sk(i, top.id) * (double)std::min(segs[i].len(), Lj));
                        if (cov > have[r]) have[r] = cov;
                    }
                }
            } else {
                top.ub = eval_gain(top.id);
                top.stamp = picked_cnt;
                pq.push(top);
            }
        }

        vector<int> out;
        out.reserve(K_cap);
        for (int i = 0; i < n; ++i) if (chosen[i]) out.push_back(i);
        return out;
    }

    // Fit bi-affine Pair-HMM gap parameters by score-cached empirical-Bayes EM on representative backbone pairs
    void fit_em_gaps_on_backbone(const vector<Seg>& bs, const float* bs_sk, int D_sk) {
        const int K = (int)bs.size();
        if (!do_em_gaps || K < 2) return;

        vector<pair<int, int>> cand_edges;
        for (int i = 0; i < K; ++i) {
            if (bs[i].len() <= 0) continue;
            int best_j = -1;
            double best_s = -1.0;
            const float* si = bs_sk + (size_t)i * D_sk;
            for (int j = 0; j < K; ++j) if (j != i && bs[j].len() > 0) {
                const float d = pairs::dot_f32(si, bs_sk + (size_t)j * D_sk, D_sk);
                if ((double)d > best_s) { best_s = (double)d; best_j = j; }
            }
            if (best_j >= 0) cand_edges.push_back({std::min(i, best_j), std::max(i, best_j)});
        }
        std::sort(cand_edges.begin(), cand_edges.end());
        cand_edges.erase(std::unique(cand_edges.begin(), cand_edges.end()), cand_edges.end());

        vector<pair<int, int>> valid_edges;
        for (auto [u, v] : cand_edges) {
            const int Lu = bs[u].len(), Lv = bs[v].len();
            if (Lu > 0 && Lv > 0 && (size_t)Lu * (size_t)Lv <= 4000000ULL) valid_edges.push_back({u, v});
        }
        if (valid_edges.empty()) return;

        const int stride = std::max(1, (int)valid_edges.size() / 32);
        vector<pair<int, int>> em_edges;
        for (size_t i = 0; i < valid_edges.size(); i += stride) em_edges.push_back(valid_edges[i]);

        const bool is_dna = (A_dim == 4);
        const bool want_emb = (!is_dna && w_emb > 0.0f && D_emb > 0 && (z32_flat || z16_flat));
        const bool want_3di = (!is_dna && w_3di > 0.0f && !d3_near.empty());
        const bool want_pssm = (!is_dna && w_pssm > 0.0f && !dp_scaled.empty());
        if (use_gpu_msa) {
            PairHMMParams gpu_prm = default_pair_hmm_params(is_dna);
            if (cladon::msa_cuda::try_fit_em_gaps_gpu(
                    K, bs, em_edges, offsets, aa_flat,
                    want_3di ? q3_flat : nullptr,
                    want_3di ? d3_near.data() : nullptr,
                    want_3di ? d3_far.data() : nullptr,
                    z32_flat, z16_flat,
                    want_pssm ? qp_flat : nullptr,
                    want_pssm ? dp_scaled.data() : nullptr,
                    log_M_seq[0].data(), log_M_seq[1].data(),
                    A_dim, D_emb, w_seq, w_3di, w_emb, w_pssm,
                    want_emb, want_3di, want_pssm,
                    eps2_kl_floor, default_pair_hmm_params(is_dna), gpu_prm, use_gpu_msa)) {
                fitted_prm = gpu_prm;
                return;
            }
        }

        vector<SharedEdgeChannels> sh_cache(em_edges.size());
        vector<int> sc_cache(em_edges.size(), 0);
        size_t total_em_cells = 0;
        for (auto [u, v] : em_edges) total_em_cells += (size_t)bs[u].len() * (size_t)bs[v].len();
        const bool cache_sh = ((want_emb || want_pssm) && total_em_cells <= 32000000ULL);

#ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic, 1)
#endif
        for (size_t idx = 0; idx < em_edges.size(); ++idx) {
            const Seg& sa = bs[em_edges[idx].first];
            const Seg& sb = bs[em_edges[idx].second];
            const int Lu = sa.len(), Lv = sb.len();
            const int64_t gu = offsets[sa.u] + sa.from, gv = offsets[sb.u] + sb.from;
            double ll0 = 0.0, ll1 = 0.0;
            const int Lm = std::min(Lu, Lv), step_e = std::max(1, Lm / 32);
            for (int q = 0; q < Lm; q += step_e) {
                const int iu = (int)((int64_t)q * Lu / Lm), iv = (int)((int64_t)q * Lv / Lm);
                const uint8_t au = aa_flat[gu + iu], av = aa_flat[gv + iv];
                if (au < A_dim && av < A_dim) {
                    ll0 += log_M_seq[0][(size_t)au * A_dim + av];
                    ll1 += log_M_seq[1][(size_t)au * A_dim + av];
                }
            }
            if (ll1 > ll0) sc_cache[idx] = 1;
            if (cache_sh) {
                build_shared_edge_channels(
                    Lu, Lv,
                    z32_flat ? (z32_flat + (size_t)gu * D_emb) : nullptr,
                    z32_flat ? (z32_flat + (size_t)gv * D_emb) : nullptr,
                    z16_flat ? (z16_flat + (size_t)gu * D_emb) : nullptr,
                    z16_flat ? (z16_flat + (size_t)gv * D_emb) : nullptr,
                    qp_flat ? (qp_flat + (size_t)gu * 20) : nullptr,
                    qp_flat ? (qp_flat + (size_t)gv * 20) : nullptr,
                    A_dim, D_emb, want_emb, want_pssm, false, sh_cache[idx]
                );
            }
        }

        PairHMMParams prm = default_pair_hmm_params(is_dna);
        for (int it = 0; it < 3; ++it) {
            vector<PairEMCounts> edge_c(em_edges.size());
            vector<double> edge_w(em_edges.size(), 0.0);
#ifdef _OPENMP
            #pragma omp parallel for schedule(dynamic, 1)
#endif
            for (size_t idx = 0; idx < em_edges.size(); ++idx) {
                const Seg& sa = bs[em_edges[idx].first];
                const Seg& sb = bs[em_edges[idx].second];
                const int Lu = sa.len(), Lv = sb.len();
                const int64_t gu = offsets[sa.u] + sa.from, gv = offsets[sb.u] + sb.from;
                const int sc_em = sc_cache[idx];
                PairEMCounts c;
                const SparsePost sp_em = run_adaptive_pair_hmm(
                    Lu, Lv, aa_flat + gu, aa_flat + gv,
                    q3_flat ? (q3_flat + (size_t)gu * 20) : nullptr,
                    q3_flat ? (q3_flat + (size_t)gv * 20) : nullptr,
                    z32_flat ? (z32_flat + (size_t)gu * D_emb) : nullptr,
                    z32_flat ? (z32_flat + (size_t)gv * D_emb) : nullptr,
                    z16_flat ? (z16_flat + (size_t)gu * D_emb) : nullptr,
                    z16_flat ? (z16_flat + (size_t)gv * D_emb) : nullptr,
                    qp_flat ? (qp_flat + (size_t)gu * 20) : nullptr,
                    qp_flat ? (qp_flat + (size_t)gv * 20) : nullptr,
                    M_seq[sc_em].data(), A_dim,
                    M_3di[sc_em].empty() ? nullptr : M_3di[sc_em].data(), D_emb,
                    w_seq, w_3di, w_emb, w_pssm,
                    prm, 1e-2f, false, &c, nullptr, nullptr,
                    cache_sh ? &sh_cache[idx] : nullptr, false
                );
                const double r_hom = std::clamp((double)sp_em.mean_max_p * (double)Lu / (double)std::max({1, Lu, Lv}), 0.0, 1.0);
                const double r2 = r_hom * r_hom;
                edge_c[idx] = c;
                edge_w[idx] = r2 * r2;
            }
            double mm = 0, mg1 = 0, g1g1 = 0, g1m = 0, mg2 = 0, g2g2 = 0, g2m = 0;
            for (size_t idx = 0; idx < em_edges.size(); ++idx) {
                const double w_em = edge_w[idx];
                const PairEMCounts& c = edge_c[idx];
                mm += w_em * c.m_to_m; mg1 += w_em * c.m_to_g1; g1g1 += w_em * c.g1_to_g1; g1m += w_em * c.g1_to_m;
                mg2 += w_em * c.m_to_g2; g2g2 += w_em * c.g2_to_g2; g2m += w_em * c.g2_to_m;
            }
            const PairHMMParams p0 = default_pair_hmm_params(is_dna);
            constexpr double PRIOR_M = 50.0, PRIOR_G = 10.0;
            const double tot_m = mm + mg1 + mg2 + PRIOR_M;
            float nd1 = (float)std::clamp((0.5 * mg1 + PRIOR_M * p0.delta1) / tot_m, 1e-4, 0.20);
            float nd2 = (float)std::clamp((0.5 * mg2 + PRIOR_M * p0.delta2) / tot_m, 1e-5, 0.08);
            float ne1 = (float)std::clamp((g1g1 + PRIOR_G * p0.eps1) / (g1g1 + g1m + PRIOR_G), 0.10, 0.94);
            float ne2 = (float)std::clamp((g2g2 + PRIOR_G * p0.eps2) / (g2g2 + g2m + PRIOR_G), 0.70, 0.99);
            ne2 = std::max({ne2, eps2_kl_floor, std::min(0.99f, ne1 + 0.04f)});
            const double jump_cap = (double)p0.delta2 / std::max(1e-8, (1.0 - (double)p0.eps2) * (1.0 - (double)p0.eps2));
            const float d2_cap = (float)std::max(1e-6, jump_cap * (1.0 - (double)ne2) * (1.0 - (double)ne2));
            if (nd2 > d2_cap) nd2 = d2_cap;
            const float diff = std::max(std::fabs(nd1 - prm.delta1), std::fabs(ne1 - prm.eps1));
            prm = {nd1, ne1, nd2, ne2};
            if (diff < 1e-3f) break;
        }
        fitted_prm = prm;
    }

    // Evaluate 2-node MI-quadrature Pair-HMM posterior between two segments (> 128M adaptive-banded fallback)
    void eval_pair(const Seg& sa, const Seg& sb, pairs::Sparse& out, float& beta_out) const {
        const int Lu = sa.len(), Lv = sb.len();
        out.rows = Lu; out.cols = Lv;
        out.start.assign(Lu + 1, 0); out.col.clear(); out.p.clear();
        out.alone_x.assign(std::max(0, Lu), 1.0f);
        out.alone_y.assign(std::max(0, Lv), 1.0f);
        beta_out = 1.0f;
        if (Lu <= 0 || Lv <= 0) return;

        const int64_t gu = offsets[sa.u] + sa.from;
        const int64_t gv = offsets[sb.u] + sb.from;
        const bool is_full = ((size_t)Lu * (size_t)Lv <= 4000000ULL);

        SharedEdgeChannels sh;
        const SharedEdgeChannels* sh_ptr = nullptr;
        const bool want_emb = (A_dim != 4 && w_emb > 0.0f && D_emb > 0 && (z32_flat || z16_flat));
        const bool want_pssm = (A_dim != 4 && w_pssm > 0.0f && qp_flat != nullptr);
        if (is_full && (want_emb || want_pssm)) {
            build_shared_edge_channels(
                Lu, Lv,
                z32_flat ? (z32_flat + (size_t)gu * D_emb) : nullptr,
                z32_flat ? (z32_flat + (size_t)gv * D_emb) : nullptr,
                z16_flat ? (z16_flat + (size_t)gu * D_emb) : nullptr,
                z16_flat ? (z16_flat + (size_t)gv * D_emb) : nullptr,
                qp_flat ? (qp_flat + (size_t)gu * 20) : nullptr,
                qp_flat ? (qp_flat + (size_t)gv * 20) : nullptr,
                A_dim, D_emb, want_emb, want_pssm, false, sh
            );
            sh_ptr = &sh;
        }

        auto run_scale = [&](int sc, float& b_k) -> SparsePost {
            return run_adaptive_pair_hmm(
                Lu, Lv, aa_flat + gu, aa_flat + gv,
                q3_flat ? (q3_flat + (size_t)gu * 20) : nullptr,
                q3_flat ? (q3_flat + (size_t)gv * 20) : nullptr,
                z32_flat ? (z32_flat + (size_t)gu * D_emb) : nullptr,
                z32_flat ? (z32_flat + (size_t)gv * D_emb) : nullptr,
                z16_flat ? (z16_flat + (size_t)gu * D_emb) : nullptr,
                z16_flat ? (z16_flat + (size_t)gv * D_emb) : nullptr,
                qp_flat ? (qp_flat + (size_t)gu * 20) : nullptr,
                qp_flat ? (qp_flat + (size_t)gv * 20) : nullptr,
                M_seq[sc].data(), A_dim,
                M_3di[sc].empty() ? nullptr : M_3di[sc].data(), D_emb,
                w_seq, w_3di, w_emb, w_pssm,
                fitted_prm, 1e-3f, false, nullptr, &b_k, nullptr,
                sh_ptr, false, nullptr
            );
        };

        float b0 = 1.0f, b1 = 1.0f;
        if (is_full) {
            SparsePost sp0 = run_scale(0, b0);
            SparsePost sp1 = run_scale(1, b1);
            const double diff = std::clamp((double)(sp0.logZ - sp1.logZ), -16.0, 16.0);
            const float w0 = (float)(1.0 / (1.0 + std::exp(-diff))), w1 = 1.0f - w0;
            beta_out = w0 * b0 + w1 * b1;
            out.log_z = (double)w0 * sp0.logZ + (double)w1 * sp1.logZ;
            out.mean_max_p = w0 * sp0.mean_max_p + w1 * sp1.mean_max_p;
            out.exp_score_per_res = w0 * sp0.exp_score_per_res + w1 * sp1.exp_score_per_res;
            vector<double> csum(Lv, 0.0);
            for (int i = 0; i < Lu; ++i) {
                double rsum = 0.0;
                int p0 = sp0.row_ptr[i], e0 = sp0.row_ptr[i + 1];
                int p1 = sp1.row_ptr[i], e1 = sp1.row_ptr[i + 1];
                while (p0 < e0 || p1 < e1) {
                    int c = 0; float val = 0.0f;
                    if (p0 < e0 && (p1 >= e1 || sp0.col_idx[p0] < sp1.col_idx[p1])) {
                        c = sp0.col_idx[p0]; val = w0 * sp0.vals[p0++];
                    } else if (p1 < e1 && (p0 >= e0 || sp1.col_idx[p1] < sp0.col_idx[p0])) {
                        c = sp1.col_idx[p1]; val = w1 * sp1.vals[p1++];
                    } else {
                        c = sp0.col_idx[p0]; val = w0 * sp0.vals[p0++] + w1 * sp1.vals[p1++];
                    }
                    rsum += (double)val;
                    csum[c] += (double)val;
                    if (val >= 5e-4f) { out.col.push_back(c); out.p.push_back(val); }
                }
                out.alone_x[i] = (float)std::clamp(1.0 - rsum, 0.0, 1.0);
                out.start[i + 1] = (int)out.col.size();
            }
            for (int j = 0; j < Lv; ++j) out.alone_y[j] = (float)std::clamp(1.0 - csum[j], 0.0, 1.0);
        } else {
            int sc_pick = 0;
            {
                double ll0 = 0.0, ll1 = 0.0;
                const int Lm = std::min(Lu, Lv), step_e = std::max(1, Lm / 64);
                for (int q = 0; q < Lm; q += step_e) {
                    const int iu = (int)((int64_t)q * Lu / Lm), iv = (int)((int64_t)q * Lv / Lm);
                    const uint8_t au = aa_flat[gu + iu], av = aa_flat[gv + iv];
                    if (au < A_dim && av < A_dim) {
                        ll0 += log_M_seq[0][(size_t)au * A_dim + av];
                        ll1 += log_M_seq[1][(size_t)au * A_dim + av];
                    }
                }
                if (ll1 > ll0) sc_pick = 1;
            }
            SparsePost sp0 = run_scale(sc_pick, b0);
            beta_out = b0;
            out.log_z = sp0.logZ;
            out.mean_max_p = sp0.mean_max_p;
            out.exp_score_per_res = sp0.exp_score_per_res;
            out.start = std::move(sp0.row_ptr);
            out.col = std::move(sp0.col_idx);
            out.p = std::move(sp0.vals);
            vector<double> csum(Lv, 0.0);
            for (int i = 0; i < Lu; ++i) {
                double rsum = 0.0;
                for (int q = out.start[i]; q < out.start[i + 1]; ++q) {
                    rsum += (double)out.p[q];
                    csum[out.col[q]] += (double)out.p[q];
                }
                out.alone_x[i] = (float)std::clamp(1.0 - rsum, 0.0, 1.0);
            }
            for (int j = 0; j < Lv; ++j) out.alone_y[j] = (float)std::clamp(1.0 - csum[j], 0.0, 1.0);
        }
    }

    static pairs::Sparse transpose_pair(const pairs::Sparse& P) {
        pairs::Sparse T;
        T.rows = P.cols; T.cols = P.rows;
        T.log_z = P.log_z; T.mean_max_p = P.mean_max_p; T.exp_score_per_res = P.exp_score_per_res;
        T.alone_x = P.alone_y; T.alone_y = P.alone_x;
        T.start.assign(P.cols + 1, 0);
        T.col.resize(P.col.size());
        T.p.resize(P.p.size());
        for (int c : P.col) ++T.start[c + 1];
        for (int j = 0; j < P.cols; ++j) T.start[j + 1] += T.start[j];
        vector<int> at(T.start.begin(), T.start.end() - 1);
        for (int i = 0; i < P.rows; ++i) {
            for (int k = P.start[i]; k < P.start[i + 1]; ++k) {
                const int q = at[P.col[k]]++;
                T.col[q] = i;
                T.p[q] = P.p[k];
            }
        }
        return T;
    }

    static double pair_expected_matches(const pairs::Sparse& P, pairs::FenwickMax& fw, vector<pairs::SparseEntry>& buf, vector<array<int, 2>>& path) {
        buf.clear();
        buf.reserve(P.p.size());
        for (int i = 0; i < P.rows; ++i) {
            for (int k = P.start[i + 1] - 1; k >= P.start[i]; --k) {
                if (P.p[k] > 0.0f) buf.push_back({i, P.col[k], P.p[k]});
            }
        }
        return fw.solve(P.rows, P.cols, buf, false, path);
    }

    // Scale-invariant 50/50 direct + probabilistic-union witness consistency with private-domain damping
    static void run_witness_consistency(int K, const vector<Seg>& bs, vector<pairs::Sparse>& P, const vector<float>& acc, const vector<float>& w, bool par) {
        (void)par;
        if (K < 3) return;
        auto pidx = [](int x, int y) -> int { return y * (y - 1) / 2 + x; };
        const int E = (int)P.size();
        vector<pairs::Sparse> PT(E);
#ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic, 4) if (par)
#endif
        for (int e = 0; e < E; ++e) PT[e] = transpose_pair(P[e]);

        auto get_rows = [&](int x, int y) -> const pairs::Sparse& {
            return (x < y) ? P[pidx(x, y)] : PT[pidx(y, x)];
        };
        auto partner_prob = [&](int u, int z, int i) -> float {
            const pairs::Sparse& g = (u < z) ? P[pidx(u, z)] : P[pidx(z, u)];
            const float al = (u < z) ? g.alone_x[i] : g.alone_y[i];
            return 1.0f - al;
        };

        vector<pairs::Sparse> N_out(E);
#ifdef _OPENMP
        #pragma omp parallel if (par)
#endif
        {
            vector<float> row_acc, py, sy, wpi(K);
            vector<int> seen;
#ifdef _OPENMP
            #pragma omp for schedule(dynamic, 1)
#endif
            for (int e = 0; e < E; ++e) {
                int y = (int)((1.0 + std::sqrt(1.0 + 8.0 * e)) * 0.5);
                if (y * (y - 1) / 2 > e) --y;
                const int x = e - y * (y - 1) / 2;

                const pairs::Sparse& D = P[e];
                pairs::Sparse& R = N_out[e];
                R.rows = D.rows; R.cols = D.cols;
                R.log_z = D.log_z; R.mean_max_p = D.mean_max_p; R.exp_score_per_res = D.exp_score_per_res;
                R.start.assign(D.rows + 1, 0);
                R.alone_x.assign(D.rows, 1.0f);
                R.alone_y.assign(D.cols, 1.0f);
                R.col.clear(); R.p.clear();
                if (D.rows <= 0 || D.cols <= 0) continue;

                row_acc.assign(D.cols, 0.0f);
                vector<double> csum(D.cols, 0.0);
                vector<float> wz(K, 0.0f);
                double w_tot = 0.0, w_cov = 0.0;
                const float min_xy = (float)std::max(1, std::min(D.rows, D.cols));
                for (int z = 0; z < K; ++z) if (z != x && z != y) {
                    const float axz = acc[(z < x) ? pidx(z, x) : pidx(x, z)];
                    const float ayz = acc[(z < y) ? pidx(z, y) : pidx(y, z)];
                    wz[z] = w[z] * axz * ayz;
                    w_tot += (double)wz[z];
                    w_cov += (double)wz[z] * (double)std::min(1.0f, (float)bs[z].len() / min_xy);
                }
                const float cd = (float)(K - 1) / (float)(2 * K - 3);
                const float c_eff = (w_tot > 1e-12) ? (float)((double)cd + (1.0 - (double)cd) * (w_cov / w_tot)) : cd;
                const float cz = (w_tot > 1e-12) ? (float)((1.0 - (double)cd) / w_tot) : 0.0f;

                py.assign((size_t)D.cols * K, 0.0f);
                sy.assign(D.cols, 0.0f);
                if (cz > 0.0f) {
                    for (int z = 0; z < K; ++z) if (z != x && z != y && wz[z] > 0.0f) {
                        const float wzz = cz * wz[z];
                        for (int j = 0; j < D.cols; ++j) {
                            const float pj = partner_prob(y, z, j);
                            py[(size_t)j * K + z] = pj;
                            sy[j] += wzz * pj;
                        }
                    }
                }

                for (int i = 0; i < D.rows; ++i) {
                    seen.clear();
                    auto put = [&](int j, float v) {
                        if (row_acc[j] == 0.0f) seen.push_back(j);
                        row_acc[j] += v;
                    };
                    for (int q = D.start[i]; q < D.start[i + 1]; ++q) put(D.col[q], cd * D.p[q]);
                    if (cz > 0.0f) {
                        for (int z = 0; z < K; ++z) if (z != x && z != y && wz[z] > 0.0f) {
                            const pairs::Sparse& A = get_rows(x, z);
                            const pairs::Sparse& B = get_rows(z, y);
                            const float c = cz * wz[z];
                            for (int q = A.start[i]; q < A.start[i + 1]; ++q) if (A.p[q] >= 0.03162278f) {
                                const float v = c * A.p[q];
                                const int m = A.col[q];
                                for (int r = B.start[m]; r < B.start[m + 1]; ++r) if (B.p[r] >= 0.03162278f) {
                                    put(B.col[r], v * B.p[r]);
                                }
                            }
                        }
                    }
                    std::sort(seen.begin(), seen.end());
                    float sxi = 0.0f;
                    if (cz > 0.0f && !seen.empty()) {
                        for (int z = 0; z < K; ++z) {
                            const float v = (z != x && z != y) ? (cz * wz[z] * partner_prob(x, z, i)) : 0.0f;
                            wpi[z] = v;
                            sxi += v;
                        }
                    }
                    double rsum = 0.0;
                    for (int j : seen) {
                        float val = row_acc[j];
                        row_acc[j] = 0.0f;
                        if (cz > 0.0f) {
                            if (val <= 5e-4f * cd) continue;
                            const float* pyj = py.data() + (size_t)j * K;
                            float dot = 0.0f;
                            for (int z = 0; z < K; ++z) dot += wpi[z] * pyj[z];
                            val /= std::max(c_eff, cd + sxi + sy[j] - dot);
                        }
                        val = std::min(val, 1.0f);
                        rsum += (double)val;
                        csum[j] += (double)val;
                        if (val > 1e-3f) {
                            R.col.push_back(j);
                            R.p.push_back(val);
                        }
                    }
                    R.alone_x[i] = std::max(D.alone_x[i] * cd, (float)std::clamp(1.0 - rsum, 0.0, 1.0));
                    R.start[i + 1] = (int)R.col.size();
                }
                for (int j = 0; j < D.cols; ++j) {
                    R.alone_y[j] = std::max(D.alone_y[j] * cd, (float)std::clamp(1.0 - csum[j], 0.0, 1.0));
                }
            }
        }
        P.swap(N_out);
    }

    SubResult solve_core(const vector<Seg>& bs, vector<pairs::Sparse>& P, vector<float>& w, int depth, bool par, int& n_hom_merges_out) {
        (void)par;
        const int K = (int)bs.size();
        SubResult res;
        n_hom_merges_out = 0;
        if (K == 0) return res;
        if (K == 1) {
            res.M = bs[0].len();
            res.col.resize(1);
            res.col[0].resize(res.M);
            std::iota(res.col[0].begin(), res.col[0].end(), 0);
            res.gamma.assign(res.M, 1.0f);
            n_hom_merges_out = 1;
            return res;
        }

        auto pidx = [](int x, int y) { return y * (y - 1) / 2 + x; };
        const int E = K * (K - 1) / 2;
        P.resize(E);
        vector<float> acc(E, 0.0f), beta_vec(E, 1.0f);

        const bool is_dna = (A_dim == 4);
        const bool has_emb = (!is_dna && w_emb > 0.0f && D_emb > 0 && (z32_flat || z16_flat));
        const bool has_3di = (!is_dna && w_3di > 0.0f && !d3_near.empty());
        const bool has_pssm = (!is_dna && w_pssm > 0.0f && !dp_scaled.empty());

        vector<int64_t> bs_eoff(K + 1, 0);
        vector<float> bs_emb;
        if (has_emb) {
            for (int k = 0; k < K; ++k) bs_eoff[k + 1] = bs_eoff[k] + bs[k].len();
            bs_emb.resize((size_t)bs_eoff[K] * D_emb);
#ifdef _OPENMP
            #pragma omp parallel for schedule(static) if (par)
#endif
            for (int k = 0; k < K; ++k) {
                const int64_t g0 = offsets[bs[k].u] + bs[k].from;
                const int Lk = bs[k].len();
                for (int r = 0; r < Lk; ++r) {
                    float* dst = bs_emb.data() + (size_t)(bs_eoff[k] + r) * D_emb;
                    if (z32_flat) {
                        const float* p = z32_flat + (size_t)(g0 + r) * D_emb;
                        double nr = 0.0; for (int d = 0; d < D_emb; ++d) nr += (double)p[d] * p[d];
                        const float iv = (nr > 1e-16) ? (float)(1.0 / std::sqrt(nr)) : 0.0f;
                        for (int d = 0; d < D_emb; ++d) dst[d] = p[d] * iv;
                    } else {
                        const uint16_t* p = z16_flat + (size_t)(g0 + r) * D_emb;
                        double nr = 0.0;
                        for (int d = 0; d < D_emb; ++d) { dst[d] = msa_fp16_to_fp32(p[d]); nr += (double)dst[d] * dst[d]; }
                        const float iv = (nr > 1e-16) ? (float)(1.0 / std::sqrt(nr)) : 0.0f;
                        for (int d = 0; d < D_emb; ++d) dst[d] *= iv;
                    }
                }
            }
        }

        const pairs::Gaps gaps{
            std::clamp((double)fitted_prm.delta1, 1e-5, 0.24),
            std::clamp((double)fitted_prm.delta2, 1e-6, 0.12),
            std::clamp((double)fitted_prm.eps1, 0.02, 0.985),
            std::clamp((double)fitted_prm.eps2, 0.50, 0.995)
        };

        double total_mega_cells = 0.0;
        for (int e = 0; e < E; ++e) {
            int y = (int)((1.0 + std::sqrt(1.0 + 8.0 * e)) * 0.5);
            if (y * (y - 1) / 2 > e) --y;
            const int x = e - y * (y - 1) / 2;
            const double cells_e = (double)bs[x].len() * (double)bs[y].len();
            if (cells_e > 4000000.0) total_mega_cells += cells_e;
        }

        vector<uint8_t> done_gpu(E, 0);
        if (use_gpu_msa) {
            cladon::msa_cuda::try_solve_core_pairs_gpu(
                K, bs, offsets, aa_flat,
                has_3di ? q3_flat : nullptr,
                has_3di ? d3_near.data() : nullptr,
                has_3di ? d3_far.data() : nullptr,
                has_pssm ? qp_flat : nullptr,
                has_pssm ? dp_scaled.data() : nullptr,
                has_emb ? bs_emb.data() : nullptr,
                bs_eoff, log_M_seq[0].data(), log_M_seq[1].data(),
                A_dim, D_emb, w_seq, w_3di, w_emb, w_pssm,
                has_emb, has_3di, has_pssm, gaps,
                P, beta_vec, done_gpu, use_gpu_msa
            );
        }

#ifdef _OPENMP
        #pragma omp parallel if (par)
#endif
        {
            pairs::Work pwork;
            pairs::FenwickMax fw;
            vector<pairs::SparseEntry> buf;
            vector<array<int, 2>> path;
            vector<float> C_dense, G_tmp, S_n, S_f, E_mat;
            vector<pair<int, float>> row_vec;
            pairs::Sparse sp0, sp1;

#ifdef _OPENMP
            #pragma omp for schedule(dynamic, 1)
#endif
            for (int e = 0; e < E; ++e) {
                int y = (int)((1.0 + std::sqrt(1.0 + 8.0 * e)) * 0.5);
                if (y * (y - 1) / 2 > e) --y;
                const int x = e - y * (y - 1) / 2;
                const int Lu = bs[x].len(), Lv = bs[y].len();
                if (done_gpu[e]) {
                    const int mn = std::max(1, std::min(Lu, Lv));
                    acc[e] = (float)(pair_expected_matches(P[e], fw, buf, path) / (double)mn);
                    continue;
                }
                if ((size_t)Lu * (size_t)Lv > 128000000ULL || ((size_t)Lu * (size_t)Lv > 4000000ULL && total_mega_cells > 512000000.0) || Lu <= 0 || Lv <= 0) {
                    float b_e = 1.0f;
                    eval_pair(bs[x], bs[y], P[e], b_e);
                    beta_vec[e] = b_e;
                    const int mn = std::max(1, std::min(Lu, Lv));
                    acc[e] = (float)(pair_expected_matches(P[e], fw, buf, path) / (double)mn);
                    continue;
                }
                float b0 = 1.0f, b1 = 1.0f;
                if ((size_t)Lu * (size_t)Lv > 4000000ULL) {
                    const int64_t gu = offsets[bs[x].u] + bs[x].from;
                    const int64_t gv = offsets[bs[y].u] + bs[y].from;
                    const uint8_t* aau = aa_flat + gu;
                    const uint8_t* aav = aa_flat + gv;
                    const bool ident_bg = (Lu >= 6 && Lv >= 6);
                    const bool need_ka = ident_bg && (has_emb || has_3di || has_pssm);
                    TiledWeightedSinkhornEBA tsink;
                    const float* eu_ptr = has_emb ? (bs_emb.data() + (size_t)bs_eoff[x] * D_emb) : nullptr;
                    const float* ev_ptr = has_emb ? (bs_emb.data() + (size_t)bs_eoff[y] * D_emb) : nullptr;
                    if (has_emb && ident_bg) tsink.init(eu_ptr, Lu, ev_ptr, Lv, D_emb, nullptr);
                    const float we_t = w_emb * tsink.w_evt;

                    const bool use_emb_tile = (has_emb && ident_bg && Lu >= 6 && Lv >= 6);
                    auto eval_pair_tile_raw = [&](int sc, int i0, int bh, float* dst, size_t wstride) {
                        if (use_emb_tile) {
                            pairs::products_nt(eu_ptr + (size_t)i0 * D_emb, bh, ev_ptr, Lv, D_emb, G_tmp.data(), wstride);
                            tsink.transform_tile(G_tmp.data(), wstride, i0, bh, Lv, we_t, -0.5f, dst);
                        } else {
                            for (int r = 0; r < bh; ++r) {
                                std::memset(dst + (size_t)r * wstride, 0, wstride * sizeof(float));
                            }
                        }
                        if (w_seq > 0.0f) {
                            for (int r = 0; r < bh; ++r) {
                                float* sr = dst + (size_t)r * wstride;
                                const uint8_t a = aau[i0 + r];
                                if (a < A_dim) {
                                    const float* mr = log_M_seq[sc].data() + (size_t)a * A_dim;
                                    for (int j = 0; j < Lv; ++j) {
                                        const uint8_t b = aav[j];
                                        if (b < A_dim) sr[j] += w_seq * mr[b];
                                    }
                                }
                            }
                        }
                        if (has_pssm) {
                            pairs::products_nt(qp_flat + (size_t)(gu + i0) * 20, bh, dp_scaled.data() + (size_t)gv * 20, Lv, 20, G_tmp.data(), wstride);
                            pairs::add_w_log(dst, G_tmp.data(), (size_t)bh * wstride, w_pssm, 1e-12f);
                        }
                        if (has_3di) {
                            const auto& d3s = (sc == 0) ? d3_near : d3_far;
                            pairs::products_nt(q3_flat + (size_t)(gu + i0) * 20, bh, d3s.data() + (size_t)gv * 20, Lv, 20, G_tmp.data(), wstride);
                            pairs::add_w_log(dst, G_tmp.data(), (size_t)bh * wstride, w_3di, 1e-12f);
                        }
                    };

                    const size_t w_pad = ((size_t)Lv + 15) / 16 * 16;
                    G_tmp.resize(65 * w_pad);
                    vector<float> raw_s(65 * w_pad);
                    float betas[2] = {1.0f, 1.0f};
                    for (int sc = 0; sc < 2; ++sc) {
                        if (need_ka) {
                            const int st1 = std::max(1, Lu / 32), st2 = std::max(1, Lv / 32);
                            vector<double> ka_samp;
                            ka_samp.reserve(1024);
                            for (int i = 0; i < Lu; i += st1) {
                                eval_pair_tile_raw(sc, i, 1, raw_s.data(), w_pad);
                                for (int j = 0; j < Lv; j += st2) {
                                    if (std::fabs((double)i / std::max(1, Lu) - (double)j / std::max(1, Lv)) <= std::max(0.08, 4.0 / (double)std::max(1, std::min(Lu, Lv)))) continue;
                                    ka_samp.push_back((double)raw_s[j]);
                                }
                            }
                            betas[sc] = solve_ka_beta_from_sample(ka_samp);
                        }
                        const float b_sc = betas[sc];
                        if (Lu >= Lv) {
                            pairs::sum_alignments_tiled(
                                Lu, Lv,
                                [&](int i0, int bh, float* e_out, float* l_out, size_t wstr) {
                                    eval_pair_tile_raw(sc, i0, bh, e_out, wstr);
                                    if (l_out) {
                                        for (int r = 0; r < bh; ++r) {
                                            const float* src = e_out + (size_t)r * wstr;
                                            float* lr = l_out + (size_t)r * wstr;
                                            for (int j = 0; j < Lv; ++j) lr[j] = b_sc * src[j];
                                            for (size_t j = Lv; j < wstr; ++j) lr[j] = 0.0f;
                                        }
                                    }
                                    pairs::scale_exp_rows(e_out, e_out, bh, Lv, wstr, b_sc);
                                },
                                gaps, 5e-4f, (sc == 0 ? sp0 : sp1), pwork
                            );
                        } else {
                            // Canonical A >= B orientation on tiled >4M pairs: evaluate on (Lv, Lu) and transpose Sparse!
                            const size_t w_pad_u = ((size_t)Lu + 15) / 16 * 16;
                            vector<float> G_tmp_T(65 * w_pad_u);
                            auto eval_pair_tile_raw_T = [&](int j0, int bh, float* dst, size_t wstride) {
                                if (use_emb_tile) {
                                    pairs::products_nt(ev_ptr + (size_t)j0 * D_emb, bh, eu_ptr, Lu, D_emb, G_tmp_T.data(), wstride);
                                    for (int r = 0; r < bh; ++r) {
                                        const int j = j0 + r;
                                        const float* gr = G_tmp_T.data() + (size_t)r * wstride;
                                        float* dr = dst + (size_t)r * wstride;
                                        for (int i = 0; i < Lu; ++i) {
                                            const float z1 = 0.5f * ((gr[i] - tsink.rmu[i]) * tsink.rinv[i] + (gr[i] - tsink.cmu[j]) * tsink.cinv[j]);
                                            const float u = z1 - (tsink.alpha[i] + tsink.beta[j]);
                                            const float z2 = 0.5f * ((u - tsink.rmu2[i]) * tsink.rinv2[i] + (u - tsink.cmu2[j]) * tsink.cinv2[j]);
                                            dr[i] = we_t * (z2 - 0.5f);
                                        }
                                        for (size_t i = Lu; i < wstride; ++i) dr[i] = 0.0f;
                                    }
                                } else {
                                    for (int r = 0; r < bh; ++r) std::memset(dst + (size_t)r * wstride, 0, wstride * sizeof(float));
                                }
                                if (w_seq > 0.0f) {
                                    for (int r = 0; r < bh; ++r) {
                                        float* sr = dst + (size_t)r * wstride;
                                        const uint8_t b = aav[j0 + r];
                                        if (b < A_dim) {
                                            for (int i = 0; i < Lu; ++i) {
                                                const uint8_t a = aau[i];
                                                if (a < A_dim) sr[i] += w_seq * log_M_seq[sc][(size_t)a * A_dim + b];
                                            }
                                        }
                                    }
                                }
                                if (has_pssm) {
                                    pairs::products_nt(dp_scaled.data() + (size_t)(gv + j0) * 20, bh, qp_flat + (size_t)gu * 20, Lu, 20, G_tmp_T.data(), wstride);
                                    pairs::add_w_log(dst, G_tmp_T.data(), (size_t)bh * wstride, w_pssm, 1e-12f);
                                }
                                if (has_3di) {
                                    const auto& d3s = (sc == 0) ? d3_near : d3_far;
                                    pairs::products_nt(d3s.data() + (size_t)(gv + j0) * 20, bh, q3_flat + (size_t)gu * 20, Lu, 20, G_tmp_T.data(), wstride);
                                    pairs::add_w_log(dst, G_tmp_T.data(), (size_t)bh * wstride, w_3di, 1e-12f);
                                }
                            };
                            pairs::Sparse sp_T;
                            pairs::sum_alignments_tiled(
                                Lv, Lu,
                                [&](int j0, int bh, float* e_out, float* l_out, size_t wstr) {
                                    eval_pair_tile_raw_T(j0, bh, e_out, wstr);
                                    if (l_out) {
                                        for (int r = 0; r < bh; ++r) {
                                            const float* src = e_out + (size_t)r * wstr;
                                            float* lr = l_out + (size_t)r * wstr;
                                            for (int i = 0; i < Lu; ++i) lr[i] = b_sc * src[i];
                                            for (size_t i = Lu; i < wstr; ++i) lr[i] = 0.0f;
                                        }
                                    }
                                    pairs::scale_exp_rows(e_out, e_out, bh, Lu, wstr, b_sc);
                                },
                                gaps, 5e-4f, sp_T, pwork
                            );
                            pairs::transpose_sparse_inplace(sp_T, (sc == 0 ? sp0 : sp1));
                        }
                    }
                    b0 = betas[0];
                    b1 = betas[1];
                } else {
                    const int64_t gx = offsets[bs[x].u] + bs[x].from, gy = offsets[bs[y].u] + bs[y].from;
                    const uint8_t* aax = aa_flat + gx;
                    const uint8_t* aay = aa_flat + gy;
                    const size_t wide = ((size_t)Lv + 15) / 16 * 16;

                    S_n.assign((size_t)Lu * wide, 0.0f);
                    const bool ident_bg = (Lu >= 6 && Lv >= 6);
                    const bool need_ka = ident_bg && (has_emb || has_3di || has_pssm);
                    if (has_emb && ident_bg) {
                        C_dense.resize((size_t)Lu * Lv);
                        pairs::products_nt(bs_emb.data() + (size_t)bs_eoff[x] * D_emb, Lu, bs_emb.data() + (size_t)bs_eoff[y] * D_emb, Lv, D_emb, C_dense.data(), (size_t)Lv);
                        const float we_f = w_emb * sym_jacobi_sinkhorn1_eba(C_dense.data(), Lu, Lv);
                        for (int i = 0; i < Lu; ++i) {
                            const float* cr = C_dense.data() + (size_t)i * Lv;
                            float* sr = S_n.data() + (size_t)i * wide;
#ifdef _OPENMP
                            #pragma omp simd
#endif
                            for (int j = 0; j < Lv; ++j) sr[j] = we_f * (cr[j] - 0.5f);
                        }
                    }
                    if (has_pssm) {
                        G_tmp.resize((size_t)Lu * wide);
                        pairs::products_nt(qp_flat + (size_t)gx * 20, Lu, dp_scaled.data() + (size_t)gy * 20, Lv, 20, G_tmp.data(), wide);
                        pairs::add_w_log(S_n.data(), G_tmp.data(), (size_t)Lu * wide, w_pssm, 1e-12f);
                    }
                    S_f = S_n;
                    if (w_seq > 0.0f) {
                        const float* lmn = log_M_seq[0].data();
                        const float* lmf = log_M_seq[1].data();
                        for (int i = 0; i < Lu; ++i) {
                            const uint8_t ax = aax[i];
                            if (ax >= A_dim) continue;
                            const float* rn = lmn + (size_t)ax * A_dim;
                            const float* rf = lmf + (size_t)ax * A_dim;
                            float* sn = S_n.data() + (size_t)i * wide;
                            float* sf = S_f.data() + (size_t)i * wide;
                            for (int j = 0; j < Lv; ++j) {
                                const uint8_t ay = aay[j];
                                if (ay < A_dim) { sn[j] += w_seq * rn[ay]; sf[j] += w_seq * rf[ay]; }
                            }
                        }
                    }
                    if (has_3di) {
                        G_tmp.resize((size_t)Lu * wide);
                        pairs::products_nt(q3_flat + (size_t)gx * 20, Lu, d3_near.data() + (size_t)gy * 20, Lv, 20, G_tmp.data(), wide);
                        pairs::add_w_log(S_n.data(), G_tmp.data(), (size_t)Lu * wide, w_3di, 1e-12f);
                        pairs::products_nt(q3_flat + (size_t)gx * 20, Lu, d3_far.data() + (size_t)gy * 20, Lv, 20, G_tmp.data(), wide);
                        pairs::add_w_log(S_f.data(), G_tmp.data(), (size_t)Lu * wide, w_3di, 1e-12f);
                    }

                    E_mat.resize((size_t)Lu * wide);
                    auto eval_one = [&](const vector<float>& S_mat, pairs::Sparse& sp_k) -> float {
                        float beta = 1.0f;
                        if (need_ka) {
                            const int st1 = std::max(1, Lu / 32), st2 = std::max(1, Lv / 32);
                            vector<double> ka_samp;
                            ka_samp.reserve(1024);
                            for (int i = 0; i < Lu; i += st1) {
                                for (int j = 0; j < Lv; j += st2) {
                                    if (std::fabs((double)i / std::max(1, Lu) - (double)j / std::max(1, Lv)) <= std::max(0.08, 4.0 / (double)std::max(1, std::min(Lu, Lv)))) continue;
                                    ka_samp.push_back((double)S_mat[(size_t)i * wide + j]);
                                }
                            }
                            beta = solve_ka_beta_from_sample(ka_samp);
                        }
                        pairs::scale_exp_rows(S_mat.data(), E_mat.data(), Lu, Lv, wide, beta);
                        pairs::sum_alignments(Lu, Lv, E_mat.data(), wide, gaps, 5e-4f, sp_k, pwork, S_mat.data(), wide, beta);
                        return beta;
                    };

                    b0 = eval_one(S_n, sp0);
                    b1 = eval_one(S_f, sp1);
                }

                const double diff = std::clamp(sp0.log_z - sp1.log_z, -16.0, 16.0);
                const float w0 = (float)(1.0 / (1.0 + std::exp(-diff))), w1 = 1.0f - w0;
                beta_vec[e] = w0 * b0 + w1 * b1;

                pairs::Sparse& out = P[e];
                out.rows = Lu; out.cols = Lv;
                out.log_z = (double)w0 * sp0.log_z + (double)w1 * sp1.log_z;
                out.mean_max_p = w0 * sp0.mean_max_p + w1 * sp1.mean_max_p;
                out.exp_score_per_res = w0 * sp0.exp_score_per_res + w1 * sp1.exp_score_per_res;
                out.start.assign(Lu + 1, 0);
                out.col.clear(); out.p.clear();
                out.alone_x.resize(Lu);
                out.alone_y.resize(Lv);
                for (int i = 0; i < Lu; ++i) out.alone_x[i] = w0 * sp0.alone_x[i] + w1 * sp1.alone_x[i];
                for (int j = 0; j < Lv; ++j) out.alone_y[j] = w0 * sp0.alone_y[j] + w1 * sp1.alone_y[j];

                for (int i = 0; i < Lu; ++i) {
                    row_vec.clear();
                    float rtot = 0.0f;
                    int p0 = sp0.start[i], e0 = sp0.start[i + 1];
                    int p1 = sp1.start[i], e1_i = sp1.start[i + 1];
                    while (p0 < e0 || p1 < e1_i) {
                        int c = 0; float val = 0.0f;
                        if (p0 < e0 && (p1 >= e1_i || sp0.col[p0] < sp1.col[p1])) {
                            c = sp0.col[p0]; val = w0 * sp0.p[p0++];
                        } else if (p1 < e1_i && (p0 >= e0 || sp1.col[p1] < sp0.col[p0])) {
                            c = sp1.col[p1]; val = w1 * sp1.p[p1++];
                        } else {
                            c = sp0.col[p0]; val = w0 * sp0.p[p0++] + w1 * sp1.p[p1++];
                        }
                        if (val >= 5e-4f) { row_vec.push_back({c, val}); rtot += val; }
                    }
                    if (row_vec.size() > 16) {
                        std::sort(row_vec.begin(), row_vec.end(), [](const auto& a, const auto& b){ return a.second > b.second; });
                        float acc_m = 0.0f; size_t keep = 0;
                        const float tgt = rtot * 0.999f;
                        while (keep < row_vec.size() && (acc_m < tgt || keep < 4)) { acc_m += row_vec[keep].second; ++keep; }
                        row_vec.resize(keep);
                        std::sort(row_vec.begin(), row_vec.end(), [](const auto& a, const auto& b){ return a.first < b.first; });
                    }
                    for (const auto& kv : row_vec) { out.col.push_back(kv.first); out.p.push_back(kv.second); }
                    out.start[i + 1] = (int)out.col.size();
                }

                const int mn = std::max(1, std::min(Lu, Lv));
                acc[e] = (float)(pair_expected_matches(out, fw, buf, path) / (double)mn);
            }
        }
        if (depth == 0 && E > 0) { double bs_tot = 0.0; for (float bv : beta_vec) bs_tot += (double)bv; mean_beta_ka = (float)(bs_tot / (double)E); }

        w.assign(K, 1.0f);
        if (K >= 3) {
            double w_sum = 0.0;
            for (int x = 0; x < K; ++x) {
                double s = 1.0;
                for (int y = 0; y < K; ++y) if (y != x) {
                    const double a = (double)acc[(x < y) ? pidx(x, y) : pidx(y, x)];
                    const double a2 = a * a;
                    s += a2 * a2;
                }
                w[x] = (float)(1.0 / s);
                w_sum += w[x];
            }
            const float norm = (float)((double)K / std::max(1e-12, w_sum));
            for (float& wx : w) wx *= norm;
        }

        vector<pairs::Sparse> P_init_sc;
        if (is_rna && K >= 2) P_init_sc = P;
        const int c_rounds = n_cons_rounds;
        for (int r = 0; r < c_rounds; ++r) run_witness_consistency(K, bs, P, acc, w, par);

        vector<pairs::Sparse> PT(E);
        vector<float> acc_post(E, 0.0f);
#ifdef _OPENMP
        #pragma omp parallel if (par)
#endif
        {
            pairs::FenwickMax fw_p;
            vector<pairs::SparseEntry> buf_p;
            vector<array<int, 2>> path_p;
#ifdef _OPENMP
            #pragma omp for schedule(dynamic, 4)
#endif
            for (int e = 0; e < E; ++e) {
                PT[e] = transpose_pair(P[e]);
                const int mn = std::max(1, std::min(P[e].rows, P[e].cols));
                acc_post[e] = (float)std::clamp(pair_expected_matches(P[e], fw_p, buf_p, path_p) / (double)mn, 0.0, 1.0);
            }
        }

        vector<float> pw(E);
        for (int e = 0; e < E; ++e) pw[e] = std::max(acc[e] * acc[e], 1e-8f);

        vector<array<int, 2>> tree_kids;
        vector<vector<int>> tree_leaves(K);
        for (int i = 0; i < K; ++i) tree_leaves[i] = {i};
        {
            vector<vector<double>> sim_mat(K, vector<double>(K, 0.0));
            for (int y = 0; y < K; ++y) {
                for (int x = 0; x < y; ++x) {
                    const double lo = (double)std::min(bs[x].len(), bs[y].len());
                    const double hi = (double)std::max(bs[x].len(), bs[y].len());
                    const double qbal = (lo + hi > 0.0) ? std::sqrt(std::sqrt(2.0 * lo / (lo + hi))) : 0.0;
                    sim_mat[x][y] = sim_mat[y][x] = (double)acc[pidx(x, y)] * qbal;
                }
            }
            vector<int> nid(K), sz(K, 1), live(K);
            std::iota(nid.begin(), nid.end(), 0);
            std::iota(live.begin(), live.end(), 0);
            while (live.size() > 1) {
                int bi = 0, bj = 1;
                double best_s = -1.0;
                for (size_t i = 0; i < live.size(); ++i) {
                    for (size_t j = i + 1; j < live.size(); ++j) {
                        if (sim_mat[live[i]][live[j]] > best_s) {
                            best_s = sim_mat[live[i]][live[j]];
                            bi = (int)i; bj = (int)j;
                        }
                    }
                }
                const int x = live[bi], y = live[bj];
                tree_kids.push_back({nid[x], nid[y]});
                auto lv = tree_leaves[nid[x]];
                lv.insert(lv.end(), tree_leaves[nid[y]].begin(), tree_leaves[nid[y]].end());
                std::sort(lv.begin(), lv.end());
                tree_leaves.push_back(std::move(lv));
                nid[x] = (int)tree_leaves.size() - 1;
                for (int z : live) if (z != x && z != y) {
                    sim_mat[x][z] = sim_mat[z][x] = (sim_mat[x][z] * sz[x] + sim_mat[y][z] * sz[y]) / (double)(sz[x] + sz[y]);
                }
                sz[x] += sz[y];
                live.erase(live.begin() + bj);
            }
        }

        vector<vector<int>> col(K);
        vector<int> node_M(2 * K, 0);
        for (int u = 0; u < K; ++u) {
            col[u].resize(bs[u].len());
            std::iota(col[u].begin(), col[u].end(), 0);
            node_M[u] = bs[u].len();
        }
        int cur_M = bs[0].len();

        pairs::FenwickMax fw;
        vector<int> ma, mb;
        vector<vector<pair<int, int>>> who_A, who_B;
        vector<float> row_m, row_ama;
        vector<int> touched;
        vector<pairs::SparseEntry> match_entries, ama_entries;
        vector<array<int, 2>> path;

        auto pack_cols = [&](const vector<int>& G, vector<int>& mp, int cap) -> int {
            mp.assign(cap, 0);
            for (int u : G) for (int c : col[u]) mp[c] = 1;
            int k = 0;
            for (int& x : mp) x = x ? k++ : -1;
            return k;
        };

        auto join_groups = [&](const vector<int>& A, const vector<int>& B, int sa, int sb, bool apart) -> double {
            const int MA = pack_cols(A, ma, sa);
            const int MB = pack_cols(B, mb, sb);
            if (MA == 0 || MB == 0) {
                if (apart) {
                    for (int u : A) for (int& c : col[u]) c = ma[c];
                    for (int u : B) for (int& c : col[u]) c = MA + mb[c];
                    cur_M = MA + MB;
                }
                return 0.0;
            }

            who_A.assign(MA, {});
            for (int a : A) {
                for (int i = 0; i < (int)col[a].size(); ++i) who_A[ma[col[a][i]]].push_back({a, i});
            }
            who_B.assign(MB, {});
            for (int b : B) {
                for (int j = 0; j < (int)col[b].size(); ++j) who_B[mb[col[b][j]]].push_back({b, j});
            }
            row_m.assign(MB, 0.0f);
            row_ama.assign(MB, 0.0f);
            match_entries.clear();
            ama_entries.clear();
            vector<float> match_ama;

            double w_pairs_sum = 0.0;
            for (int a : A) for (int b : B) {
                const int e = (a < b) ? pidx(a, b) : pidx(b, a);
                w_pairs_sum += (double)w[a] * (double)w[b] * (double)pw[e];
            }
            const double denom = std::max(1e-12, w_pairs_sum);

            double held = 0.0;
            vector<int> shared_cb_of_ca;
            if (!apart) {
                shared_cb_of_ca.assign(MA, -1);
                for (int c = 0; c < sa; ++c) if (ma[c] >= 0 && mb[c] >= 0) shared_cb_of_ca[ma[c]] = mb[c];
            }

            for (int ca = 0; ca < MA; ++ca) {
                touched.clear();
                for (auto [a, i] : who_A[ca]) {
                    const float la = (float)std::max(1, bs[a].len());
                    for (int b : B) {
                        const float lb = (float)std::max(1, bs[b].len());
                        const float ob_a = 1.0f - std::min(1.0f, lb / la);
                        const float ob_b = 1.0f - std::min(1.0f, la / lb);
                        const bool fwd = (a < b);
                        const int e = fwd ? pidx(a, b) : pidx(b, a);
                        const float wab = w[a] * w[b] * pw[e];
                        const pairs::Sparse& Q = fwd ? P[e] : PT[e];
                        const float ga_eff = std::max(0.0f, Q.alone_x[i] - ob_a);
                        const auto& col_b = col[b];
                        for (int k = Q.start[i]; k < Q.start[i + 1]; ++k) {
                            const int j = Q.col[k];
                            const int cb = mb[col_b[j]];
                            if (row_m[cb] == 0.0f) touched.push_back(cb);
                            const float pij = Q.p[k];
                            const float gb_eff = std::max(0.0f, Q.alone_y[j] - ob_b);
                            row_m[cb] += wab * pij;
                            row_ama[cb] += wab * (2.0f * pij - ga_eff - gb_eff);
                        }
                    }
                }
                if (touched.empty()) continue;
                std::sort(touched.begin(), touched.end(), std::greater<int>());
                const int h_cb = (!apart) ? shared_cb_of_ca[ca] : -1;
                for (int cb : touched) {
                    const float vm = row_m[cb];
                    const float va = row_ama[cb];
                    row_m[cb] = 0.0f;
                    row_ama[cb] = 0.0f;
                    if (!apart && cb == h_cb) held += (double)vm;
                    if (vm > 0.0f) {
                        match_entries.push_back({ca, cb, vm});
                        match_ama.push_back(va);
                    }
                    if (va > 0.0f) ama_entries.push_back({ca, cb, va});
                }
            }

            const double H_ama = std::min(H_seq, 2.0);
            const double area_global = std::max(1.0, (double)MA * (double)MB * (double)std::max(1, E));
            const double tau_global = std::log(area_global / 0.01) / H_ama;
            const double ama_pos = fw.solve(MA, MB, ama_entries, false, path) / denom;
            if (!(ama_pos > tau_global)) {
                if (apart) {
                    for (int u : A) for (int& c : col[u]) c = ma[c];
                    for (int u : B) for (int& c : col[u]) c = mb[c];
                    cur_M = std::max(MA, MB);
                }
                return 0.0;
            }
            if (apart) ++n_hom_merges_out;

            vector<array<int, 2>> raw_path;
            double got = fw.solve(MA, MB, match_entries, false, raw_path);
            if (!raw_path.empty()) {
                auto lookup_idx = [&](int ca, int cb) -> size_t {
                    size_t lo = 0, hi = match_entries.size();
                    while (lo < hi) {
                        const size_t mid = lo + (hi - lo) / 2;
                        const auto& e = match_entries[mid];
                        if (e.i < ca || (e.i == ca && e.j > cb)) lo = mid + 1;
                        else hi = mid;
                    }
                    return lo;
                };
                const int R_sz = (int)raw_path.size();
                vector<double> cell_vm(R_sz, 0.0), cell_s0(R_sz, 0.0), cell_s1(R_sz, 0.0);
                const float* lmn = log_M_seq[0].data();
                const float* lmf = log_M_seq[1].data();
                for (int q = 0; q < R_sz; ++q) {
                    const int ca = raw_path[q][0], cb = raw_path[q][1];
                    const size_t idx = lookup_idx(ca, cb);
                    if (idx < match_entries.size() && match_entries[idx].i == ca && match_entries[idx].j == cb) {
                        cell_vm[q] = (double)match_entries[idx].w;
                    }
                    double w_occ = 0.0, sum_s0 = 0.0, sum_s1 = 0.0;
                    const bool use_3di_v = (!d3_near.empty() && q3_flat != nullptr && w_3di > 0.0f);
                    const bool use_pss_v = (!dp_scaled.empty() && qp_flat != nullptr && w_pssm > 0.0f);
                    const double b_ka_c = (use_3di_v || use_pss_v) ? std::clamp((double)mean_beta_ka, 0.15, 1.0) : 1.0;
                    for (auto [a, ia] : who_A[ca]) {
                        const int64_t ga_pos = offsets[bs[a].u] + bs[a].from + ia;
                        const uint8_t ax = aa_flat[ga_pos];
                        if (ax >= A_dim) continue;
                        const float* rn = lmn + (size_t)ax * A_dim;
                        const float* rf = lmf + (size_t)ax * A_dim;
                        const float* q3a = use_3di_v ? (q3_flat + (size_t)ga_pos * 20) : nullptr;
                        const float* qpa = use_pss_v ? (qp_flat + (size_t)ga_pos * 20) : nullptr;
                        for (auto [b, jb] : who_B[cb]) {
                            const int64_t gb_pos = offsets[bs[b].u] + bs[b].from + jb;
                            const uint8_t ay = aa_flat[gb_pos];
                            if (ay >= A_dim) continue;
                            const int e = (a < b) ? pidx(a, b) : pidx(b, a);
                            const double wab = (double)w[a] * (double)w[b] * (double)pw[e];
                            double s0_ab = (double)w_seq * (double)rn[ay];
                            double s1_ab = (double)w_seq * (double)rf[ay];
                            if (use_3di_v) {
                                const float g3n = pairs::dot_f32(q3a, d3_near.data() + (size_t)gb_pos * 20, 20);
                                const float g3f = pairs::dot_f32(q3a, d3_far.data() + (size_t)gb_pos * 20, 20);
                                s0_ab += (double)w_3di * std::log(std::max((double)g3n, 1e-6));
                                s1_ab += (double)w_3di * std::log(std::max((double)g3f, 1e-6));
                            }
                            if (use_pss_v) {
                                const float gp = pairs::dot_f32(qpa, dp_scaled.data() + (size_t)gb_pos * 20, 20);
                                const double lp = (double)w_pssm * std::log(std::max((double)gp, 1e-6));
                                s0_ab += lp;
                                s1_ab += lp;
                            }
                            w_occ += wab;
                            sum_s0 += wab * (b_ka_c * s0_ab);
                            sum_s1 += wab * (b_ka_c * s1_ab);
                        }
                    }
                    if (w_occ > 1e-12) {
                        cell_s0[q] = sum_s0 / w_occ;
                        cell_s1[q] = sum_s1 / w_occ;
                    }
                }

                auto gap_log_pen = [&](int len_g) -> double {
                    if (len_g <= 0) return 0.0;
                    const double p1 = std::log(gaps.open1) + (double)(len_g - 1) * std::log(gaps.more1) + std::log(1.0 - gaps.more1);
                    const double p2 = std::log(gaps.open2) + (double)(len_g - 1) * std::log(gaps.more2) + std::log(1.0 - gaps.more2);
                    return std::max(p1, p2);
                };
                const double lmm_step = std::log(std::max(0.05, 1.0 - 2.0 * ((double)gaps.open1 + (double)gaps.open2)));
                auto step_log_pen = [&](int q) -> double {
                    const int gi = raw_path[q][0] - raw_path[q - 1][0] - 1;
                    const int gj = raw_path[q][1] - raw_path[q - 1][1] - 1;
                    if (gi == 0 && gj == 0) return lmm_step;
                    const int sk = std::min(gi, gj), df = std::abs(gi - gj);
                    return -(double)sk * H_seq + ((df > 0) ? gap_log_pen(df) : lmm_step);
                };

                // Waterman-Eggert zero-reset 1D Ville supermartingale excursion blocks (zero gap>4 or 40.0 constants!)
                struct VBlk { int r0, r1, r_lpeak, r_rpeak; double peak_ka, vm; int cols; };
                vector<VBlk> blks;
                double k0 = 0.0, k1 = 0.0, cur_peak = 0.0, cur_vm = 0.0;
                int b0 = 0, cur_rpeak = 0, cur_cols = 0;
                for (int q = 0; q < R_sz; ++q) {
                    const double sp = (q > b0) ? step_log_pen(q) : 0.0;
                    k0 = std::max(0.0, ((q > b0) ? (k0 + sp) : 0.0) + cell_s0[q]);
                    k1 = std::max(0.0, ((q > b0) ? (k1 + sp) : 0.0) + cell_s1[q]);
                    const double mk = std::max(k0, k1);
                    if (mk >= cur_peak && mk > 0.0) {
                        cur_peak = mk;
                        cur_rpeak = q;
                    }
                    cur_vm += cell_vm[q];
                    if (q > b0) cur_cols += std::max(raw_path[q][0] - raw_path[q - 1][0] - 1, raw_path[q][1] - raw_path[q - 1][1] - 1);
                    ++cur_cols;
                    if (mk <= 0.0 || q + 1 == R_sz) {
                        const int b1 = q + 1;
                        int rp = (cur_peak > 0.0) ? cur_rpeak : (b1 - 1);
                        int lp = b0;
                        if (cur_peak > 0.0) {
                            double bk0 = 0.0, bk1 = 0.0, bpeak = 0.0;
                            for (int rq = rp; rq >= b0; --rq) {
                                const double bsp = (rq < rp) ? step_log_pen(rq + 1) : 0.0;
                                bk0 = std::max(0.0, ((rq < rp) ? (bk0 + bsp) : 0.0) + cell_s0[rq]);
                                bk1 = std::max(0.0, ((rq < rp) ? (bk1 + bsp) : 0.0) + cell_s1[rq]);
                                const double bmk = std::max(bk0, bk1);
                                if (bmk >= bpeak && bmk > 0.0) {
                                    bpeak = bmk;
                                    lp = rq;
                                }
                            }
                        }
                        if (lp > rp) { lp = b0; rp = b1 - 1; }
                        blks.push_back({b0, b1, lp, rp, cur_peak, cur_vm, cur_cols});
                        b0 = b1;
                        k0 = 0.0; k1 = 0.0; cur_peak = 0.0; cur_vm = 0.0; cur_cols = 0; cur_rpeak = b0;
                    }
                }

                if (blks.size() > 1) {
                    const double tau_ville_1d = std::log(std::max(1.0, (double)R_sz * (double)std::max(1, E)) / 0.01);
                    vector<char> keep_b(blks.size(), 1);
                    size_t bi = 0;
                    while (bi < blks.size()) {
                        if (blks[bi].peak_ka > tau_ville_1d) { ++bi; continue; }
                        size_t bj = bi;
                        double span_vm = 0.0;
                        while (bj < blks.size() && blks[bj].peak_ka <= tau_ville_1d) {
                            span_vm += blks[bj].vm;
                            ++bj;
                        }
                        int pi = -1, pj = -1;
                        for (int l = (int)bi - 1; l >= 0; --l) if (keep_b[l]) {
                            pi = raw_path[blks[l].r_rpeak][0];
                            pj = raw_path[blks[l].r_rpeak][1];
                            break;
                        }
                        if (pi >= 0 && bj < blks.size()) {
                            const int ni = raw_path[blks[bj].r_lpeak][0], nj = raw_path[blks[bj].r_lpeak][1];
                            const int dI = ni - pi - 1, dJ = nj - pj - 1;
                            const int cols_without = std::max(dI, dJ);
                            int cols_with = 0, ci = pi, cj = pj;
                            const int r_span_beg = [&]() {
                                for (int l = (int)bi - 1; l >= 0; --l) if (keep_b[l]) return blks[l].r_rpeak + 1;
                                return blks[bi].r0;
                            }();
                            const int r_span_end = blks[bj].r_lpeak;
                            for (int q = r_span_beg; q < r_span_end; ++q) {
                                cols_with += std::max(raw_path[q][0] - ci - 1, raw_path[q][1] - cj - 1) + 1;
                                ci = raw_path[q][0];
                                cj = raw_path[q][1];
                            }
                            cols_with += std::max(ni - ci - 1, nj - cj - 1);
                            const double area_e = std::max(1.0, (double)dI * (double)dJ * (double)std::max(1, E));
                            const double tau_cols = std::log(area_e) / H_ama;
                            double sk0 = 0.0, sk1 = 0.0, span_peak = 0.0;
                            const int r_beg = blks[bi].r0, r_end = blks[bj - 1].r1;
                            for (int q = r_beg; q < r_end; ++q) {
                                const double sp = (q > r_beg) ? step_log_pen(q) : 0.0;
                                sk0 = std::max(0.0, ((q > r_beg) ? (sk0 + sp) : 0.0) + cell_s0[q]);
                                sk1 = std::max(0.0, ((q > r_beg) ? (sk1 + sp) : 0.0) + cell_s1[q]);
                                const double mk = std::max(sk0, sk1);
                                if (mk > span_peak) span_peak = mk;
                            }
                            if ((double)(cols_with - cols_without) > tau_cols && span_peak <= tau_ville_1d) {
                                for (size_t bk = bi; bk < bj; ++bk) keep_b[bk] = 0;
                                got -= span_vm;
                            }
                        }
                        bi = bj;
                    }
                    // Prune any isolated interior detour anchor `m` between two kept anchors `l < m < r` whose local excursion
                    // `peak_ka` does not overcome the excess bi-affine diagonal-shift log-penalty `gap(l->m) + gap(m->r) - gap(l->r)`!
                    bool pruned_detour = true;
                    while (pruned_detour) {
                        pruned_detour = false;
                        vector<size_t> kept_idx;
                        for (size_t bk = 0; bk < blks.size(); ++bk) if (keep_b[bk]) kept_idx.push_back(bk);
                        if (kept_idx.size() < 3) break;
                        for (size_t ki = 1; ki + 1 < kept_idx.size(); ++ki) {
                            const size_t bl = kept_idx[ki - 1], bm = kept_idx[ki], br = kept_idx[ki + 1];
                            // Only check isolated blocks separated by already-excised spans on at least one side
                            if (bm == bl + 1 && br == bm + 1) continue;
                            const int li = raw_path[blks[bl].r_rpeak][0], lj = raw_path[blks[bl].r_rpeak][1];
                            const int mi0 = raw_path[blks[bm].r_lpeak][0], mj0 = raw_path[blks[bm].r_lpeak][1];
                            const int mi1 = raw_path[blks[bm].r_rpeak][0], mj1 = raw_path[blks[bm].r_rpeak][1];
                            const int ri = raw_path[blks[br].r_lpeak][0], rj = raw_path[blks[br].r_lpeak][1];
                            const int dI_tot = ri - li - 1, dJ_tot = rj - lj - 1;
                            const int dI_1 = mi0 - li - 1, dJ_1 = mj0 - lj - 1;
                            const int dI_2 = ri - mi1 - 1, dJ_2 = rj - mj1 - 1;
                            const int cols_without_m = std::max(dI_tot, dJ_tot);
                            const int cols_with_m = std::max(dI_1, dJ_1) + std::max(mi1 - mi0, mj1 - mj0) + 1 + std::max(dI_2, dJ_2);
                            if (cols_with_m > cols_without_m) {
                                const double excess_indel_lp = gap_log_pen(std::abs(dI_1 - dJ_1))
                                                             + gap_log_pen(std::abs(dI_2 - dJ_2))
                                                             - gap_log_pen(std::abs(dI_tot - dJ_tot));
                                if (blks[bm].peak_ka + excess_indel_lp <= tau_ville_1d) {
                                    keep_b[bm] = 0;
                                    got -= blks[bm].vm;
                                    pruned_detour = true;
                                    break;
                                }
                            }
                        }
                    }
                    vector<array<int, 2>> filtered;
                    for (size_t bk = 0; bk < blks.size(); ++bk) if (keep_b[bk]) {
                        const int q_beg = (bk > 0 && !keep_b[bk - 1]) ? blks[bk].r_lpeak : blks[bk].r0;
                        const int q_end = (bk + 1 < blks.size() && !keep_b[bk + 1]) ? (blks[bk].r_rpeak + 1) : blks[bk].r1;
                        for (int q = q_beg; q < q_end; ++q) {
                            filtered.push_back(raw_path[q]);
                        }
                        for (int q = blks[bk].r0; q < q_beg; ++q) got -= cell_vm[q];
                        for (int q = q_end; q < blks[bk].r1; ++q) got -= cell_vm[q];
                    }
                    raw_path.swap(filtered);
                }
            }
            if (!apart && got <= held * (1.0 + 1e-5)) return 0.0;

            path.clear();
            auto fill_box_jg = [&](int pi, int pj, int ti, int tj) {
                const int m = std::min(ti - 1 - pi, tj - 1 - pj);
                for (int d = m; d >= 1; --d) path.push_back({ti - d, tj - d});
            };
            int prev_i = -1, prev_j = -1;
            for (auto [ri, rj] : raw_path) {
                fill_box_jg(prev_i, prev_j, ri, rj);
                path.push_back({ri, rj});
                prev_i = ri; prev_j = rj;
            }
            fill_box_jg(prev_i, prev_j, MA, MB);

            vector<int> na(MA), nb(MB);
            int ia = 0, ib = 0, k = 0;
            auto upto = [&](int ti, int tj) {
                while (ia < ti) na[ia++] = k++;
                while (ib < tj) nb[ib++] = k++;
            };
            for (auto [pi, pj] : path) {
                upto(pi, pj);
                na[ia++] = k;
                nb[ib++] = k++;
            }
            upto(MA, MB);
            for (int u : A) for (int& c : col[u]) c = na[ma[c]];
            for (int u : B) for (int& c : col[u]) c = nb[mb[c]];
            cur_M = k;
            return apart ? got : (got - held);
        };

        double total_ea = 0.0;
        vector<uint8_t> node_hom(2 * K, 0);
        for (size_t k = 0; k < tree_kids.size(); ++k) {
            const auto [a, b] = tree_kids[k];
            const int before_hom = n_hom_merges_out;
            total_ea += join_groups(tree_leaves[a], tree_leaves[b], node_M[a], node_M[b], true);
            node_M[K + (int)k] = cur_M;
            if (n_hom_merges_out > before_hom) {
                node_hom[a] = 1;
                node_hom[b] = 1;
            }
        }

        if (n_hom_merges_out > 0 && K > 2 && n_ref_rounds > 0) {
            const int max_passes = std::max(n_ref_rounds, 4);
            for (int r = 0; r < max_passes; ++r) {
                double gain = 0.0;
                for (int v = 2 * K - 3; v >= 0; --v) {
                    if (!node_hom[v]) continue;
                    const auto& A = tree_leaves[v];
                    vector<uint8_t> in_A(K, 0);
                    for (int u : A) in_A[u] = 1;
                    vector<int> C;
                    C.reserve(K - A.size());
                    for (int u = 0; u < K; ++u) if (!in_A[u]) C.push_back(u);
                    if (!A.empty() && !C.empty()) gain += join_groups(A, C, cur_M, cur_M, false);
                }
                total_ea += gain;
                if (gain <= 1e-4 * std::max(1.0, total_ea)) break;
            }
        }


        // Strictly RNA-gated Pass-2: Pairwise PMcomp + Leave-One-Out 16-State Helix-CTMC Profile-HMM Refinement.
        // Protein and DNA alignments skip this block identically (`is_rna == false`).
        if (is_rna && n_hom_merges_out > 0 && K >= 2 && cur_M > 0 && !P_init_sc.empty()) {
            ensure_rna_folds();
            if (!rna_folds.empty()) {
                vector<rna_struct::RnaSeqFold> seg_rna_folds(K);
                vector<double> seg_pi((size_t)K * A_dim, 0.25);
                for (int k = 0; k < K; ++k) {
                    seg_rna_folds[k] = rna_struct::slice_rna_fold(rna_folds[bs[k].u], bs[k].from, bs[k].to);
                    const uint8_t* aak = aa_flat + offsets[bs[k].u] + bs[k].from;
                    double cnt = 0.0, h[4] = {0.0, 0.0, 0.0, 0.0};
                    for (int i = 0; i < bs[k].len(); ++i) if (aak[i] < 4) { h[aak[i]] += 1.0; cnt += 1.0; }
                    if (cnt > 0.0) for (int b = 0; b < 4; ++b) seg_pi[(size_t)k * A_dim + b] = h[b] / cnt;
                }
                double mean_pi[4] = {0.0, 0.0, 0.0, 0.0};
                for (int k = 0; k < K; ++k) for (int a = 0; a < 4; ++a) mean_pi[a] += seg_pi[(size_t)k * A_dim + a] / (double)K;
                double H2_col = 0.0;
                for (int a = 0; a < 4; ++a) H2_col += mean_pi[a] * mean_pi[a];
                H2_col = std::max(0.25, -std::log(std::max(1e-9, H2_col)));

                for (int loo_it = 0; loo_it < 2; ++loo_it) {
                    const auto col_p1 = col;
                    const int cur_M_p1 = cur_M;
                    const int n_hom_p1 = n_hom_merges_out;
                    const auto P_p1 = P;
                    const double total_ea_p1 = total_ea;

                    // Determine current connected components from Pass-1 columns
                    vector<int> uf(K);
                    std::iota(uf.begin(), uf.end(), 0);
                    auto uf_find = [&](int x) { while (uf[x] != x) { uf[x] = uf[uf[x]]; x = uf[x]; } return x; };
                    auto uf_unite = [&](int a, int b) { a = uf_find(a); b = uf_find(b); if (a != b) uf[b] = a; };
                    vector<int> col_first(cur_M, -1);
                    for (int u = 0; u < K; ++u) {
                        for (int c : col[u]) {
                            if (c >= 0 && c < cur_M) {
                                if (col_first[c] < 0) col_first[c] = u;
                                else uf_unite(col_first[c], u);
                            }
                        }
                    }
                    vector<int> comp_id(K);
                    vector<vector<int>> comps(K);
                    for (int u = 0; u < K; ++u) { comp_id[u] = uf_find(u); comps[comp_id[u]].push_back(u); }

                    vector<pairs::Sparse> P_cand = P_init_sc;
                    bool any_updated = false;

                    // 1. Pairwise PMcomp base-pair log-odds refinement on intra-component + KA-bridge pairs
                    {
                        vector<int> g_edges;
                        pairs::FenwickMax fw_br;
                        vector<pairs::SparseEntry> buf_br;
                        vector<array<int, 2>> path_br;
                        for (int y_e = 0; y_e < K; ++y_e) {
                            for (int x_e = 0; x_e < y_e; ++x_e) {
                                const int e_id = pidx(x_e, y_e);
                                if (comp_id[x_e] == comp_id[y_e]) {
                                    g_edges.push_back(e_id);
                                } else {
                                    const auto& Qc = P_cand[e_id];
                                    const float la_c = (float)std::max(1, Qc.rows), lb_c = (float)std::max(1, Qc.cols);
                                    const float oba_c = 1.0f - std::min(1.0f, lb_c / la_c), obb_c = 1.0f - std::min(1.0f, la_c / lb_c);
                                    buf_br.clear();
                                    for (int ii = 0; ii < Qc.rows; ++ii) {
                                        const float ga_c = std::max(0.0f, Qc.alone_x[ii] - oba_c);
                                        for (int kk = Qc.start[ii]; kk < Qc.start[ii + 1]; ++kk) {
                                            const int jj = Qc.col[kk];
                                            const float va_c = 2.0f * Qc.p[kk] - ga_c - std::max(0.0f, Qc.alone_y[jj] - obb_c);
                                            if (va_c > 0.0f) buf_br.push_back({ii, jj, va_c});
                                        }
                                    }
                                    const double tau_br = std::log(std::max(2.0, (double)Qc.rows * (double)Qc.cols * (double)std::max(1, E))) / H2_col;
                                    if (fw_br.solve(Qc.rows, Qc.cols, buf_br, false, path_br) > tau_br) g_edges.push_back(e_id);
                                }
                            }
                        }
                        if (!g_edges.empty()) {
                            std::atomic<bool> pm_hit{false};
#ifdef _OPENMP
                            #pragma omp parallel if (par && g_edges.size() >= 4)
#endif
                            {
                                pairs::Work pwork_r;
                                pairs::Sparse sp0_r, sp1_r;
                                vector<float> S_nr, S_fr, E_mr;
#ifdef _OPENMP
                                #pragma omp for schedule(dynamic, 1)
#endif
                                for (int ei = 0; ei < (int)g_edges.size(); ++ei) {
                                    const int e = g_edges[ei];
                                    int y = (int)((1.0 + std::sqrt(1.0 + 8.0 * e)) * 0.5);
                                    if (y * (y - 1) / 2 > e) --y;
                                    const int x = e - y * (y - 1) / 2;
                                    pairs::Sparse& Q = P_cand[e];
                                    const int Lx = Q.rows, Ly = Q.cols;
                                    const auto& fx = seg_rna_folds[x];
                                    const auto& fy = seg_rna_folds[y];
                                    if (Lx < 6 || Ly < 6 || fx.arcs.empty() || fy.arcs.empty() || (int64_t)Lx * (int64_t)Ly > 4000000LL) continue;

                                    const float l_pair = (float)std::log(1.0 / rna_struct::rna_null_pair_prob_ab(&seg_pi[(size_t)x * A_dim], &seg_pi[(size_t)y * A_dim]));
                                    const size_t wide_r = ((size_t)Ly + 15) / 16 * 16;
                                    S_nr.assign((size_t)Lx * wide_r, 0.0f);
                                    S_fr.assign((size_t)Lx * wide_r, 0.0f);
                                    const uint8_t* aax = aa_flat + offsets[bs[x].u] + bs[x].from;
                                    const uint8_t* aay = aa_flat + offsets[bs[y].u] + bs[y].from;
                                    const float* lmn = log_M_seq[0].data();
                                    const float* lmf = log_M_seq[1].data();
                                    bool any_arc_hit = false;
                                    for (int i = 0; i < Lx; ++i) {
                                        const uint8_t ax = aax[i];
                                        float* sn = S_nr.data() + (size_t)i * wide_r;
                                        float* sf = S_fr.data() + (size_t)i * wide_r;
                                        if (ax < A_dim) {
                                            const float* rn = lmn + (size_t)ax * A_dim;
                                            const float* rf = lmf + (size_t)ax * A_dim;
                                            for (int j = 0; j < Ly; ++j) {
                                                const uint8_t ay = aay[j];
                                                if (ay < A_dim) { sn[j] = w_seq * rn[ay]; sf[j] = w_seq * rf[ay]; }
                                            }
                                        }
                                        if (fx.p_left[i] + fx.p_right[i] >= 0.01f) {
                                            for (int ax_i = fx.arc_off[i]; ax_i < fx.arc_off[i + 1]; ++ax_i) {
                                                const int ip = fx.arcs[ax_i].partner;
                                                const float b_x = fx.arcs[ax_i].p;
                                                const bool open_5 = (ip > i);
                                                for (int q = Q.start[ip]; q < Q.start[ip + 1]; ++q) {
                                                    const int jp = Q.col[q];
                                                    const float bxp0 = b_x * Q.p[q];
                                                    if (bxp0 < 1e-4f) continue;
                                                    for (int ay_i = fy.arc_off[jp]; ay_i < fy.arc_off[jp + 1]; ++ay_i) {
                                                        const int j = fy.arcs[ay_i].partner;
                                                        if ((jp > j) != open_5) continue;
                                                        if (fy.p_left[j] + fy.p_right[j] < 0.01f) continue;
                                                        const float bonus = bxp0 * fy.arcs[ay_i].p * l_pair;
                                                        sn[j] += bonus; sf[j] += bonus;
                                                        any_arc_hit = true;
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    if (!any_arc_hit) continue;
                                    E_mr.resize((size_t)Lx * wide_r);
                                    pairs::scale_exp_rows(S_nr.data(), E_mr.data(), Lx, Ly, wide_r, 1.0f);
                                    pairs::sum_alignments(Lx, Ly, E_mr.data(), wide_r, gaps, 5e-4f, sp0_r, pwork_r, S_nr.data(), wide_r, 1.0f);
                                    pairs::scale_exp_rows(S_fr.data(), E_mr.data(), Lx, Ly, wide_r, 1.0f);
                                    pairs::sum_alignments(Lx, Ly, E_mr.data(), wide_r, gaps, 5e-4f, sp1_r, pwork_r, S_fr.data(), wide_r, 1.0f);
                                    const double df_r = std::clamp(sp0_r.log_z - sp1_r.log_z, -16.0, 16.0);
                                    const float w0_r = (float)(1.0 / (1.0 + std::exp(-df_r))), w1_r = 1.0f - w0_r;
                                    pairs::Sparse R_dp;
                                    R_dp.rows = Lx; R_dp.cols = Ly;
                                    R_dp.log_z = (double)w0_r * sp0_r.log_z + (double)w1_r * sp1_r.log_z;
                                    R_dp.mean_max_p = w0_r * sp0_r.mean_max_p + w1_r * sp1_r.mean_max_p;
                                    R_dp.exp_score_per_res = w0_r * sp0_r.exp_score_per_res + w1_r * sp1_r.exp_score_per_res;
                                    R_dp.start.assign(Lx + 1, 0);
                                    R_dp.alone_x.resize(Lx); R_dp.alone_y.resize(Ly);
                                    for (int i = 0; i < Lx; ++i) R_dp.alone_x[i] = w0_r * sp0_r.alone_x[i] + w1_r * sp1_r.alone_x[i];
                                    for (int j = 0; j < Ly; ++j) R_dp.alone_y[j] = w0_r * sp0_r.alone_y[j] + w1_r * sp1_r.alone_y[j];
                                    for (int i = 0; i < Lx; ++i) {
                                        int p0 = sp0_r.start[i], e0 = sp0_r.start[i + 1], p1 = sp1_r.start[i], e1_i = sp1_r.start[i + 1];
                                        while (p0 < e0 || p1 < e1_i) {
                                            int c = 0; float val = 0.0f;
                                            if (p0 < e0 && (p1 >= e1_i || sp0_r.col[p0] < sp1_r.col[p1])) { c = sp0_r.col[p0]; val = w0_r * sp0_r.p[p0++]; }
                                            else if (p1 < e1_i && (p0 >= e0 || sp1_r.col[p1] < sp0_r.col[p0])) { c = sp1_r.col[p1]; val = w1_r * sp1_r.p[p1++]; }
                                            else { c = sp0_r.col[p0]; val = w0_r * sp0_r.p[p0++] + w1_r * sp1_r.p[p1++]; }
                                            if (val >= 5e-4f) { R_dp.col.push_back(c); R_dp.p.push_back(val); }
                                        }
                                        R_dp.start[i + 1] = (int)R_dp.col.size();
                                    }
                                    Q = std::move(R_dp);
                                    pm_hit.store(true, std::memory_order_relaxed);
                                }
                            }
                            if (pm_hit.load(std::memory_order_relaxed)) any_updated = true;
                        }
                    }

                    // 2. Leave-One-Out 16-state Helix-CTMC Profile-HMM posterior projection on components of size >= 3
                    const double o1_r = std::clamp((double)fitted_prm.delta1, 1e-5, 0.24);
                    const double o2_r = std::clamp((double)fitted_prm.delta2, 1e-6, 0.12);
                    const double e1_r = std::clamp((double)fitted_prm.eps1, 0.02, 0.985);
                    const double e2_r = std::clamp((double)fitted_prm.eps2, 0.50, 0.995);
                    const double op_r = o1_r + o2_r;
                    const double l1_r = o1_r / (1.0 - e1_r), l2_r = o2_r / (1.0 - e2_r);
                    const double stay_r = (l1_r * e1_r + l2_r * e2_r) / std::max(1e-12, l1_r + l2_r);
                    const double q_del_r = op_r / std::max(1e-9, 1.0 - stay_r + op_r);
                    const double none_r = 1.0 - op_r;

                    for (int root_c = 0; root_c < K; ++root_c) {
                        const auto& G = comps[root_c];
                        if ((int)G.size() < 3) continue;
                        vector<int> used_c(cur_M, -1);
                        int M_G = 0;
                        for (int u : G) for (int c : col[u]) if (c >= 0 && c < cur_M && used_c[c] < 0) used_c[c] = 0;
                        for (int c = 0; c < cur_M; ++c) if (used_c[c] == 0) used_c[c] = M_G++;
                        if (M_G <= 0) continue;

                        vector<int64_t> at_g((size_t)K * M_G, -1);
                        for (int u : G) {
                            const int64_t g0 = offsets[bs[u].u] + bs[u].from;
                            for (int i = 0; i < bs[u].len(); ++i) {
                                const int mg = used_c[col[u][i]];
                                if (mg >= 0) at_g[(size_t)u * M_G + mg] = g0 + i;
                            }
                        }

                        vector<vector<pair<int, float>>> col_hits_per_u(G.size());
                        vector<pairs::Sparse> tpl_post(G.size());
                        vector<vector<int>> u_m_to_mg(G.size());
#ifdef _OPENMP
                        #pragma omp parallel if (par && G.size() >= 4)
#endif
                        {
                            pairs::Work pwork_t;
                            pairs::Sparse sp0, sp1;
                            vector<double> cm0, cm1;
#ifdef _OPENMP
                            #pragma omp for schedule(dynamic, 1)
#endif
                            for (int gi = 0; gi < (int)G.size(); ++gi) {
                                const int u = G[gi];
                                const int Lu = bs[u].len();
                                if (Lu <= 0 || (int64_t)M_G * (int64_t)Lu > 4000000LL) continue;
                                vector<int> m_to_mg;
                                m_to_mg.reserve(M_G);
                                for (int mg = 0; mg < M_G; ++mg) {
                                    int cnt = 0;
                                    for (int v : G) if (v != u && at_g[(size_t)v * M_G + mg] >= 0) { cnt = 1; break; }
                                    if (cnt) m_to_mg.push_back(mg);
                                }
                                const int Mu = (int)m_to_mg.size();
                                if (Mu <= 0) continue;
                                u_m_to_mg[gi] = m_to_mg;

                                double w_tot = 0.0;
                                for (int v : G) if (v != u) w_tot += (double)w[v];
                                if (w_tot <= 0.0) continue;

                                pairs::TemplateSteps ts;
                                ts.e1 = e1_r; ts.e2 = e2_r;
                                ts.mm.resize(Mu + 1); ts.md.resize(Mu + 1); ts.dm.resize(Mu + 1); ts.dd.resize(Mu + 1);
                                ts.i1.assign(Mu + 1, o1_r); ts.i2.assign(Mu + 1, o2_r);
                                vector<double> mm_c(Mu, 0.0), md_c(Mu, 0.0), dm_c(Mu, 0.0), dd_c(Mu, 0.0);
                                vector<float> Q_seq_n((size_t)Mu * A_dim, 1.0f), Q_seq_f((size_t)Mu * A_dim, 1.0f);
                                const uint8_t* aa_q = aa_flat + offsets[bs[u].u] + bs[u].from;
                                vector<double> q_pi(A_dim, 0.25);
                                double q_cnt = 0.0;
                                vector<double> h_q(A_dim, 0.0);
                                for (int j = 0; j < Lu; ++j) if (aa_q[j] < A_dim) { h_q[aa_q[j]] += 1.0; q_cnt += 1.0; }
                                if (q_cnt > 0.0) for (int b = 0; b < A_dim; ++b) q_pi[b] = h_q[b] / q_cnt;

                                for (int v : G) {
                                    if (v == u) continue;
                                    const double wv = (double)w[v] / w_tot;
                                    bool on = true;
                                    for (int m = 0; m < Mu; ++m) {
                                        const bool now_on = (at_g[(size_t)v * M_G + m_to_mg[m]] >= 0);
                                        (on ? (now_on ? mm_c : md_c) : (now_on ? dm_c : dd_c))[m] += wv;
                                        on = now_on;
                                    }
                                }
                                for (int m = 0; m < Mu; ++m) {
                                    const double won = mm_c[m] + md_c[m], woff = dm_c[m] + dd_c[m];
                                    const double p11 = (won > 1e-12) ? (mm_c[m] / won) : 0.0;
                                    const double keep_m = p11 * (1.0 - op_r);
                                    const double enter_m = ((1.0 - op_r) * dm_c[m] + (1.0 - stay_r) * q_del_r * mm_c[m]) / std::max(1e-12, woff + q_del_r * won);
                                    ts.mm[m] = none_r * keep_m;  ts.md[m] = none_r * (1.0 - keep_m);
                                    ts.dm[m] = none_r * enter_m; ts.dd[m] = none_r * (1.0 - enter_m);

                                    float freq[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                                    double om = 0.0;
                                    for (int v : G) {
                                        if (v == u) continue;
                                        const int64_t gr = at_g[(size_t)v * M_G + m_to_mg[m]];
                                        if (gr >= 0) {
                                            const double wv = (double)w[v] / w_tot;
                                            om += wv;
                                            const uint8_t ch = aa_flat[gr];
                                            if (ch < 4) freq[ch] += (float)wv;
                                        }
                                    }
                                    if (om > 0.0) {
                                        const float inv_o = (float)(1.0 / om);
                                        for (int a = 0; a < 4; ++a) freq[a] *= inv_o;
                                        float* qsn = Q_seq_n.data() + (size_t)m * A_dim;
                                        float* qsf = Q_seq_f.data() + (size_t)m * A_dim;
                                        double zn = 0.0, zf = 0.0;
                                        for (int b_ch = 0; b_ch < 4; ++b_ch) {
                                            float sn = 0.0f, sf = 0.0f;
                                            for (int a_ch = 0; a_ch < 4; ++a_ch) {
                                                sn += freq[a_ch] * M_seq[0][a_ch * 4 + b_ch];
                                                sf += freq[a_ch] * M_seq[1][a_ch * 4 + b_ch];
                                            }
                                            qsn[b_ch] = std::pow(std::max(sn, 1e-6f), w_seq);
                                            qsf[b_ch] = std::pow(std::max(sf, 1e-6f), w_seq);
                                            zn += q_pi[b_ch] * (double)qsn[b_ch];
                                            zf += q_pi[b_ch] * (double)qsf[b_ch];
                                        }
                                        if (q_cnt > 0.0) {
                                            const float izn = (zn > 1e-12) ? (float)(1.0 / zn) : 1.0f;
                                            const float izf = (zf > 1e-12) ? (float)(1.0 / zf) : 1.0f;
                                            for (int b_ch = 0; b_ch < 4; ++b_ch) { qsn[b_ch] *= izn; qsf[b_ch] *= izf; }
                                        }
                                    }
                                }
                                ts.mm[Mu] = ts.dm[Mu] = none_r * (1.0 - op_r);
                                ts.md[Mu] = ts.dd[Mu] = none_r * op_r;

                                auto run_lut = [&](const float* E_lut, pairs::Sparse& sp_o, vector<double>& cm_o) {
                                    auto eval_s = [&](int c0, int c1, float* buf, size_t wide) {
                                        for (int c = c0; c < c1; ++c) {
                                            const float* lr = E_lut + (size_t)c * A_dim;
                                            float* dst = buf + (size_t)(c - c0) * wide;
                                            dst[0] = 0.0f;
                                            for (int j = 0; j < Lu; ++j) dst[j + 1] = (aa_q[j] < 4) ? lr[aa_q[j]] : 1.0f;
                                            if (wide > (size_t)Lu + 1) std::memset(dst + Lu + 1, 0, (wide - Lu - 1) * sizeof(float));
                                        }
                                    };
                                    pairs::sum_template(Mu, Lu, eval_s, ts, 1e-3f, sp_o, cm_o, pwork_t);
                                };
                                run_lut(Q_seq_n.data(), sp0, cm0);
                                run_lut(Q_seq_f.data(), sp1, cm1);

                                // 16-state Helix-CTMC consensus RNA covariance-model pass
                                vector<rna_struct::RnaSeqFold> g_folds;
                                vector<vector<int>> g_cols;
                                vector<float> g_w;
                                vector<int> g_u, g_from;
                                g_folds.reserve(G.size()); g_cols.reserve(G.size()); g_w.reserve(G.size());
                                g_u.reserve(G.size()); g_from.reserve(G.size());
                                for (int v : G) {
                                    if (v == u) continue;
                                    g_folds.push_back(seg_rna_folds[v]);
                                    vector<int> cv(bs[v].len(), -1);
                                    const int64_t g0_v = offsets[bs[v].u] + bs[v].from;
                                    for (int m_i = 0; m_i < Mu; ++m_i) {
                                        const int64_t gr_v = at_g[(size_t)v * M_G + m_to_mg[m_i]];
                                        if (gr_v >= 0) {
                                            const int ri = (int)(gr_v - g0_v);
                                            if (ri >= 0 && ri < bs[v].len()) cv[ri] = m_i;
                                        }
                                    }
                                    g_cols.push_back(std::move(cv));
                                    g_w.push_back(w[v]);
                                    g_u.push_back(bs[v].u);
                                    g_from.push_back(bs[v].from);
                                }
                                rna_struct::ConsensusRnaTemplate cm_loo;
                                cm_loo.build((int)g_folds.size(), Mu, g_folds, g_cols, g_w, aa_flat, offsets, g_u, g_from);
                                bool any_bp = false;
                                for (int m = 0; m < Mu; ++m) if (cm_loo.best_partner[m] >= 0) { any_bp = true; break; }
                                if (any_bp) {
                                    rna_struct::RnaHelixCTMC hctmc;
                                    hctmc.init(q_pi.data(), t_near_seq, t_far_seq);
                                    const auto& fq_u = seg_rna_folds[u];
                                    const double inv_Lu = 1.0 / (double)std::max(1, Lu);
                                    const double df1 = std::clamp(sp0.log_z - sp1.log_z, -16.0, 16.0);
                                    const float w0_1 = (float)(1.0 / (1.0 + std::exp(-df1))), w1_1 = 1.0f - w0_1;
                                    vector<int> p1_off(Mu + 1, 0), p1_col;
                                    vector<float> p1_val;
                                    for (int m = 0; m < Mu; ++m) {
                                        int a0 = sp0.start[m], b0_e = sp0.start[m + 1], a1 = sp1.start[m], b1_e = sp1.start[m + 1];
                                        while (a0 < b0_e || a1 < b1_e) {
                                            int j = 0; float val = 0.0f;
                                            if (a0 < b0_e && (a1 >= b1_e || sp0.col[a0] < sp1.col[a1])) { j = sp0.col[a0]; val = w0_1 * sp0.p[a0++]; }
                                            else if (a1 < b1_e && (a0 >= b0_e || sp1.col[a1] < sp0.col[a0])) { j = sp1.col[a1]; val = w1_1 * sp1.p[a1++]; }
                                            else { j = sp0.col[a0]; val = w0_1 * sp0.p[a0++] + w1_1 * sp1.p[a1++]; }
                                            if (val >= 1e-3f) { p1_col.push_back(j); p1_val.push_back(val); }
                                        }
                                        p1_off[m + 1] = (int)p1_col.size();
                                    }
                                    const size_t wide_cm = ((size_t)Lu + 15) / 16 * 16;
                                    vector<float> E_cm((size_t)Mu * wide_cm, 1.0f);
                                    auto run_cm_loo = [&](int ti, const float* E_lut, pairs::Sparse& sp_out, vector<double>& cm_out) {
                                        for (int m = 0; m < Mu; ++m) {
                                            float* er = E_cm.data() + (size_t)m * wide_cm;
                                            const float* lr = E_lut + (size_t)m * A_dim;
                                            const int mp = cm_loo.best_partner[m];
                                            if (mp < 0) {
                                                for (int j = 0; j < Lu; ++j) er[j] = (aa_q[j] < 4) ? lr[aa_q[j]] : 1.0f;
                                            } else {
                                                const float pc = 0.5f * cm_loo.best_weight[m];
                                                const bool open_5 = (mp > m);
                                                const double mu_sp = (double)cm_loo.mean_span[m];
                                                const double tau_sp = std::max(1.0, (double)cm_loo.tau_span[m]);
                                                const double mu_pp = (double)cm_loo.mean_ppos[m];
                                                const double tau_pp = std::max(1e-3, tau_sp * inv_Lu);
                                                const float* df16 = cm_loo.dinuc_freq.data() + (size_t)m * 16;
                                                float full_odds[16];
                                                for (int cd = 0; cd < 16; ++cd) {
                                                    double so = 0.0;
                                                    for (int ab = 0; ab < 16; ++ab) so += (double)df16[ab] * (double)hctmc.M_pair[ti][ab * 16 + cd];
                                                    full_odds[cd] = (float)std::max(1e-8, so);
                                                }
                                                const int s0 = p1_off[mp], s1 = p1_off[mp + 1];
                                                for (int j = 0; j < Lu; ++j) {
                                                    const uint8_t cb = aa_q[j];
                                                    const float e_unp = (cb < 4) ? lr[cb] : 1.0f;
                                                    if (cb >= 4) { er[j] = 1.0f; continue; }
                                                    double p_seq = 0.0, r_seq = 0.0;
                                                    for (int k = s0; k < s1; ++k) {
                                                        const int jp = p1_col[k];
                                                        if (open_5 ? (jp < j + 4) : (jp > j - 4)) continue;
                                                        const uint8_t db = aa_q[jp];
                                                        if (db >= 4) continue;
                                                        p_seq += (double)p1_val[k];
                                                        r_seq += (double)p1_val[k] * (double)full_odds[4 * cb + db];
                                                    }
                                                    double p_rem = std::max(0.0, 1.0 - p_seq);
                                                    double p_fld = 0.0, r_fld = 0.0;
                                                    if (p_rem > 1e-4 && !fq_u.arcs.empty()) {
                                                        for (int aq = fq_u.arc_off[j]; aq < fq_u.arc_off[j + 1]; ++aq) {
                                                            const int jp = fq_u.arcs[aq].partner;
                                                            if (open_5 ? (jp < j + 4) : (jp > j - 4)) continue;
                                                            const uint8_t db = aa_q[jp];
                                                            if (db >= 4) continue;
                                                            const double g_geom = std::exp(
                                                                -std::fabs((double)std::abs(jp - j) - mu_sp) / tau_sp
                                                                -std::fabs((double)jp * inv_Lu - mu_pp) / tau_pp
                                                            );
                                                            const double wf = (double)fq_u.arcs[aq].p * g_geom;
                                                            p_fld += wf;
                                                            r_fld += wf * (double)full_odds[4 * cb + db];
                                                        }
                                                        if (p_fld > p_rem) {
                                                            const double sc = p_rem / p_fld;
                                                            p_fld = p_rem; r_fld *= sc;
                                                        }
                                                    }
                                                    const double p_del = std::max(0.0, 1.0 - p_seq - p_fld);
                                                    const double r_tot = std::max(1e-6, p_del * (double)e_unp + r_seq + r_fld);
                                                    er[j] = (float)(std::pow((double)std::max(1e-6f, e_unp), 1.0 - (double)pc) * std::pow(r_tot, (double)pc));
                                                }
                                            }
                                        }
                                        auto eval_s = [&](int c0, int c1, float* buf_s, size_t wide) {
                                            for (int c = c0; c < c1; ++c) {
                                                float* dst = buf_s + (size_t)(c - c0) * wide;
                                                dst[0] = 0.0f;
                                                std::memcpy(dst + 1, E_cm.data() + (size_t)c * wide_cm, (size_t)Lu * sizeof(float));
                                                if (wide > (size_t)Lu + 1) std::memset(dst + Lu + 1, 0, (wide - Lu - 1) * sizeof(float));
                                            }
                                        };
                                        pairs::sum_template(Mu, Lu, eval_s, ts, 1e-3f, sp_out, cm_out, pwork_t);
                                    };
                                    run_cm_loo(0, Q_seq_n.data(), sp0, cm0);
                                    run_cm_loo(1, Q_seq_f.data(), sp1, cm1);
                                }

                                // Blend near/far template posteriors into tpl_post[gi]
                                const double diff_l = std::clamp(sp0.log_z - sp1.log_z, -16.0, 16.0);
                                const float w0_l = (float)(1.0 / (1.0 + std::exp(-diff_l))), w1_l = 1.0f - w0_l;
                                pairs::Sparse& tp = tpl_post[gi];
                                tp.rows = Mu; tp.cols = Lu;
                                tp.start.assign(Mu + 1, 0);
                                for (int m = 0; m < Mu; ++m) {
                                    int a0 = sp0.start[m], b0_e = sp0.start[m + 1], a1 = sp1.start[m], b1_e = sp1.start[m + 1];
                                    while (a0 < b0_e || a1 < b1_e) {
                                        int j = 0; float val = 0.0f;
                                        if (a0 < b0_e && (a1 >= b1_e || sp0.col[a0] < sp1.col[a1])) { j = sp0.col[a0]; val = w0_l * sp0.p[a0++]; }
                                        else if (a1 < b1_e && (a0 >= b0_e || sp1.col[a1] < sp0.col[a0])) { j = sp1.col[a1]; val = w1_l * sp1.p[a1++]; }
                                        else { j = sp0.col[a0]; val = w0_l * sp0.p[a0++] + w1_l * sp1.p[a1++]; }
                                        if (val >= 1e-3f) { tp.col.push_back(j); tp.p.push_back(val); }
                                    }
                                    tp.start[m + 1] = (int)tp.col.size();
                                }
                            }
                        }

                        // Project LOO template posteriors into pairwise P_prof(x_i ~ y_j) = sum_mg P(mg~x_i) P(mg~y_j) & blend 50/50
                        struct Hit { int u; int pos; float p; };
                        vector<vector<Hit>> col_hits(M_G);
                        for (int gi = 0; gi < (int)G.size(); ++gi) {
                            const int u = G[gi];
                            const auto& tp = tpl_post[gi];
                            const auto& m2mg = u_m_to_mg[gi];
                            for (int m = 0; m < tp.rows; ++m) {
                                const int mg = m2mg[m];
                                for (int k = tp.start[m]; k < tp.start[m + 1]; ++k) {
                                    col_hits[mg].push_back({u, tp.col[k], tp.p[k]});
                                }
                            }
                        }
                        for (int mg = 0; mg < M_G; ++mg) {
                            std::sort(col_hits[mg].begin(), col_hits[mg].end(), [](const Hit& a, const Hit& b) {
                                if (a.p != b.p) return a.p > b.p;
                                if (a.u != b.u) return a.u < b.u;
                                return a.pos < b.pos;
                            });
                        }
                        vector<vector<array<int, 2>>> pair_pos(E);
                        vector<vector<float>> pair_val(E);
                        for (int mg = 0; mg < M_G; ++mg) {
                            const auto& ch = col_hits[mg];
                            const int sz = (int)ch.size();
                            for (int i = 0; i < sz; ++i) {
                                for (int j = i + 1; j < sz; ++j) {
                                    const float prod = ch[i].p * ch[j].p;
                                    if (prod < 5e-4f) break;
                                    if (ch[i].u == ch[j].u) continue;
                                    int x = ch[i].u, y = ch[j].u, px = ch[i].pos, py = ch[j].pos;
                                    if (x > y) { std::swap(x, y); std::swap(px, py); }
                                    const int e = pidx(x, y);
                                    pair_pos[e].push_back({px, py});
                                    pair_val[e].push_back(prod);
                                }
                            }
                        }
                        for (int xi = 0; xi < (int)G.size(); ++xi) {
                            for (int yi = xi + 1; yi < (int)G.size(); ++yi) {
                                int x = G[xi], y = G[yi];
                                if (x > y) std::swap(x, y);
                                const int e = pidx(x, y);
                                if (pair_pos[e].empty()) continue;
                                pairs::Sparse& Q = P_cand[e];
                                const int Lx = Q.rows, Ly = Q.cols;
                                vector<vector<pair<int, float>>> row_m(Lx);
                                for (int i = 0; i < Lx; ++i) {
                                    for (int k = Q.start[i]; k < Q.start[i + 1]; ++k) row_m[i].push_back({Q.col[k], 0.5f * Q.p[k]});
                                }
                                for (size_t k = 0; k < pair_pos[e].size(); ++k) {
                                    row_m[pair_pos[e][k][0]].push_back({pair_pos[e][k][1], 0.5f * pair_val[e][k]});
                                }
                                pairs::Sparse R_b;
                                R_b.rows = Lx; R_b.cols = Ly;
                                R_b.log_z = Q.log_z; R_b.mean_max_p = Q.mean_max_p; R_b.exp_score_per_res = Q.exp_score_per_res;
                                R_b.start.assign(Lx + 1, 0);
                                R_b.alone_x.assign(Lx, 1.0f); R_b.alone_y.assign(Ly, 1.0f);
                                for (int i = 0; i < Lx; ++i) {
                                    auto& rw = row_m[i];
                                    std::sort(rw.begin(), rw.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
                                    double rsum = 0.0;
                                    size_t dst_i = 0;
                                    for (size_t k = 0; k < rw.size(); ) {
                                        int c = rw[k].first; float s = 0.0f;
                                        while (k < rw.size() && rw[k].first == c) s += rw[k++].second;
                                        if (s >= 5e-4f) { rw[dst_i++] = {c, s}; rsum += s; }
                                    }
                                    rw.resize(dst_i);
                                    const float sc = (rsum > 1.0) ? (float)(1.0 / rsum) : 1.0f;
                                    for (auto& [c, s] : rw) {
                                        s *= sc;
                                        R_b.col.push_back(c); R_b.p.push_back(s);
                                        R_b.alone_x[i] -= s; R_b.alone_y[c] -= s;
                                    }
                                    R_b.alone_x[i] = std::max(0.0f, R_b.alone_x[i]);
                                    R_b.start[i + 1] = (int)R_b.col.size();
                                }
                                for (int j = 0; j < Ly; ++j) R_b.alone_y[j] = std::max(0.0f, R_b.alone_y[j]);
                                Q = std::move(R_b);
                                any_updated = true;
                            }
                        }
                    }

                    if (!any_updated) break;
                    // Run witness consistency on P_cand and re-solve progressive tree + refinement
                    for (int r = 0; r < c_rounds; ++r) run_witness_consistency(K, bs, P_cand, acc, w, par);
                    P.swap(P_cand);
                    for (int u = 0; u < K; ++u) {
                        col[u].resize(bs[u].len());
                        std::iota(col[u].begin(), col[u].end(), 0);
                        node_M[u] = bs[u].len();
                    }
                    cur_M = 0;
                    n_hom_merges_out = 0;
                    total_ea = 0.0;
                    std::fill(node_hom.begin(), node_hom.end(), 0);
                    for (size_t k = 0; k < tree_kids.size(); ++k) {
                        const auto [a, b] = tree_kids[k];
                        const int before_hom = n_hom_merges_out;
                        total_ea += join_groups(tree_leaves[a], tree_leaves[b], node_M[a], node_M[b], true);
                        node_M[K + (int)k] = cur_M;
                        if (n_hom_merges_out > before_hom) { node_hom[a] = 1; node_hom[b] = 1; }
                    }
                    if (n_hom_merges_out > 0 && K > 2 && n_ref_rounds > 0) {
                        const int max_passes = std::max(n_ref_rounds, 4);
                        for (int r = 0; r < max_passes; ++r) {
                            double gain = 0.0;
                            for (int v = 2 * K - 3; v >= 0; --v) {
                                if (!node_hom[v]) continue;
                                const auto& A = tree_leaves[v];
                                vector<uint8_t> in_A(K, 0);
                                for (int u : A) in_A[u] = 1;
                                vector<int> C_sub;
                                C_sub.reserve(K - A.size());
                                for (int u = 0; u < K; ++u) if (!in_A[u]) C_sub.push_back(u);
                                if (!A.empty() && !C_sub.empty()) gain += join_groups(A, C_sub, cur_M, cur_M, false);
                            }
                            total_ea += gain;
                            if (gain <= 1e-4 * std::max(1.0, total_ea)) break;
                        }
                    }
                    // Roll back cleanly if Pass-2 did not maintain homologous merges
                    if (n_hom_merges_out < n_hom_p1 || cur_M <= 0) {
                        P = P_p1;
                        col = col_p1;
                        cur_M = cur_M_p1;
                        n_hom_merges_out = n_hom_p1;
                        total_ea = total_ea_p1;
                        break;
                    }
                }
            }
        }

        res.M = cur_M;
        res.col = std::move(col);
        res.gamma.assign(cur_M, 0.0f);
        if (n_hom_merges_out > 0 && cur_M > 0) {
            vector<double> c_num(cur_M, 0.0), c_den(cur_M, 0.0);
            for (int e = 0; e < E; ++e) {
                int y = (int)((1.0 + std::sqrt(1.0 + 8.0 * e)) * 0.5);
                if (y * (y - 1) / 2 > e) --y;
                const int x = e - y * (y - 1) / 2;
                const double we = (double)w[x] * (double)w[y] * (double)pw[e];
                const pairs::Sparse& Q = P[e];
                for (int i = 0; i < Q.rows; ++i) {
                    const int cx = res.col[x][i];
                    c_den[cx] += we;
                    for (int k = Q.start[i]; k < Q.start[i + 1]; ++k) {
                        const int cy = res.col[y][Q.col[k]];
                        if (cy == cx) c_num[cx] += 2.0 * we * (double)Q.p[k];
                    }
                }
                for (int j = 0; j < Q.cols; ++j) c_den[res.col[y][j]] += we;
            }
            for (int c = 0; c < cur_M; ++c) {
                res.gamma[c] = (c_den[c] > 1e-9) ? (float)std::clamp(c_num[c] / c_den[c], 0.0, 1.0) : 0.0f;
            }
        }
        return res;
    }

    // Two-Stage Generative Template-HMM Placement + Exact 0-1 Bayes-AMA Unaligned Decoding
    void place_onto_template(
        const vector<Seg>& segs,
        const vector<int>& bb,
        const vector<Seg>& bs,
        const SubResult& C,
        const vector<float>& core_w,
        const float* sk_unit,
        int D_sk,
        const vector<int>& rest,
        vector<vector<int>>& place,
        bool par
    ) const {
        (void)par;
        const int K = (int)bs.size(), M = C.M;
        if (M <= 0 || rest.empty()) return;

        vector<int64_t> at((size_t)K * M, -1);
        vector<vector<int>> who(M);
        for (int k = 0; k < K; ++k) {
            const int64_t g0 = offsets[bs[k].u] + bs[k].from;
            for (size_t i = 0; i < C.col[k].size(); ++i) {
                const int m = C.col[k][i];
                if (m >= 0 && m < M) {
                    at[(size_t)k * M + m] = g0 + (int64_t)i;
                    who[m].push_back(k);
                }
            }
        }

        const bool is_dna = (A_dim == 4);
        const bool has_emb = (!is_dna && w_emb > 0.0f && D_emb > 0 && (z32_flat || z16_flat));
        const bool has_3di = (!is_dna && w_3di > 0.0f && !d3_near.empty());
        const bool has_pssm = (!is_dna && w_pssm > 0.0f && !dp_scaled.empty());

        const double o1 = std::clamp((double)fitted_prm.delta1, 1e-5, 0.24);
        const double o2 = std::clamp((double)fitted_prm.delta2, 1e-6, 0.12);
        const double e1 = std::clamp((double)fitted_prm.eps1, 0.02, 0.985);
        const double e2 = std::clamp((double)fitted_prm.eps2, 0.50, 0.995);
        const double op = o1 + o2;
        const double l1 = o1 / (1.0 - e1), l2 = o2 / (1.0 - e2);
        const double stay = (l1 * e1 + l2 * e2) / std::max(1e-12, l1 + l2);
        const double q_del = op / std::max(1e-9, 1.0 - stay + op);

        vector<float> bs_emb_offsets;
        vector<int64_t> bs_eoff(K + 1, 0);
        if (has_emb) {
            for (int k = 0; k < K; ++k) bs_eoff[k + 1] = bs_eoff[k] + bs[k].len();
            bs_emb_offsets.resize((size_t)bs_eoff[K] * D_emb);
#ifdef _OPENMP
            #pragma omp parallel for schedule(static) if (par)
#endif
            for (int k = 0; k < K; ++k) {
                const int64_t g0 = offsets[bs[k].u] + bs[k].from;
                const int Lk = bs[k].len();
                for (int r = 0; r < Lk; ++r) {
                    float* dst = bs_emb_offsets.data() + (size_t)(bs_eoff[k] + r) * D_emb;
                    if (z32_flat) {
                        const float* p = z32_flat + (size_t)(g0 + r) * D_emb;
                        double nr = 0.0; for (int d = 0; d < D_emb; ++d) nr += (double)p[d] * p[d];
                        const float iv = (nr > 1e-16) ? (float)(1.0 / std::sqrt(nr)) : 0.0f;
                        for (int d = 0; d < D_emb; ++d) dst[d] = p[d] * iv;
                    } else {
                        const uint16_t* p = z16_flat + (size_t)(g0 + r) * D_emb;
                        double nr = 0.0;
                        for (int d = 0; d < D_emb; ++d) { dst[d] = msa_fp16_to_fp32(p[d]); nr += (double)dst[d] * dst[d]; }
                        const float iv = (nr > 1e-16) ? (float)(1.0 / std::sqrt(nr)) : 0.0f;
                        for (int d = 0; d < D_emb; ++d) dst[d] *= iv;
                    }
                }
            }
        }
        vector<int64_t> at_local;
        if (has_emb) {
            at_local.assign((size_t)K * M, -1);
            for (int k = 0; k < K; ++k) {
                for (size_t i = 0; i < C.col[k].size(); ++i) {
                    const int m = C.col[k][i];
                    if (m >= 0 && m < M) at_local[(size_t)k * M + m] = bs_eoff[k] + (int64_t)i;
                }
            }
        }

        vector<uint8_t> done_gpu_q(rest.size(), 0);
        if (use_gpu_msa) {
            cladon::msa_cuda::try_place_onto_template_gpu(
                segs, bb, bs, K, M, who, at, at_local, bs_eoff,
                has_emb ? bs_emb_offsets.data() : nullptr,
                core_w, sk_unit, D_sk, rest, offsets, aa_flat,
                has_3di ? q3_flat : nullptr, z32_flat, z16_flat,
                has_pssm ? qp_flat : nullptr,
                has_3di ? d3_near.data() : nullptr,
                has_3di ? d3_far.data() : nullptr,
                has_pssm ? dp_scaled.data() : nullptr,
                M_seq[0].data(), M_seq[1].data(),
                A_dim, D_emb, w_seq, w_3di, w_emb, w_pssm,
                has_emb, has_3di, has_pssm,
                o1, o2, e1, e2, op, stay, q_del,
                place, done_gpu_q, par, use_gpu_msa
            );
        }

#ifdef _OPENMP
        #pragma omp parallel if (par)
#endif
        {
            pairs::Work pwork;
            pairs::FenwickMax fw;
            vector<double> v(K), occ(M), mm(M + 1), md(M + 1), dm(M + 1), dd(M + 1), cm0, cm1;
            vector<float> Z_tpl, E_qry, Q_seq_n, Q_seq_f, Q3_n, Q3_f, QP_tpl;
            vector<float> C_dense, G_tmp, S_near_d, S_far_d, raw_tile, eba_tile;
            pairs::TemplateSteps ts;
            ts.e1 = e1; ts.e2 = e2;
            ts.mm.resize(M + 1); ts.md.resize(M + 1); ts.dm.resize(M + 1); ts.dd.resize(M + 1);
            ts.i1.assign(M + 1, o1); ts.i2.assign(M + 1, o2);
            vector<pairs::SparseEntry> ama_entries;
            vector<array<int, 2>> path;

#ifdef _OPENMP
            #pragma omp for schedule(dynamic, 1)
#endif
            for (int ri = 0; ri < (int)rest.size(); ++ri) {
                if (done_gpu_q[ri]) continue;
                const int seg_id = rest[ri];
                const Seg& a = segs[seg_id];
                const int L = a.len();
                place[seg_id].assign(L, -1);
                if (L <= 0) continue;

                const int64_t ga0 = offsets[a.u] + a.from;
                const uint8_t* aa_q = aa_flat + ga0;
                const float* sa_sk = sk_unit + (size_t)seg_id * D_sk;

                double v_sum = 0.0;
                for (int k = 0; k < K; ++k) {
                    const float dot = pairs::dot_f32(sa_sk, sk_unit + (size_t)bb[k] * D_sk, D_sk);
                    const double s_pos = std::max((double)dot, 1e-3);
                    const double s2 = s_pos * s_pos, s4 = s2 * s2;
                    v[k] = (double)core_w[k] * (s4 * s4); // similarity^8
                    v_sum += v[k];
                }
                const double inv_v = (v_sum > 0.0) ? (1.0 / v_sum) : (1.0 / std::max(1, K));
                for (int k = 0; k < K; ++k) v[k] = (v_sum > 0.0) ? (v[k] * inv_v) : inv_v;

                // Pool column features weighted by v[k]
                std::fill(occ.begin(), occ.end(), 0.0);
                Q_seq_n.assign((size_t)M * A_dim, 0.0f);
                Q_seq_f.assign((size_t)M * A_dim, 0.0f);
                if (has_emb) Z_tpl.assign((size_t)M * D_emb, 0.0f);
                if (has_3di) { Q3_n.assign((size_t)M * 20, 0.0f); Q3_f.assign((size_t)M * 20, 0.0f); }
                if (has_pssm) QP_tpl.assign((size_t)M * 20, 0.0f);

                vector<float> freq(A_dim);
                for (int m = 0; m < M; ++m) {
                    std::fill(freq.begin(), freq.end(), 0.0f);
                    float* zm = has_emb ? (Z_tpl.data() + (size_t)m * D_emb) : nullptr;
                    float* q3nm = has_3di ? (Q3_n.data() + (size_t)m * 20) : nullptr;
                    float* q3fm = has_3di ? (Q3_f.data() + (size_t)m * 20) : nullptr;
                    float* qpm = has_pssm ? (QP_tpl.data() + (size_t)m * 20) : nullptr;

                    double om = 0.0;
                    for (int k : who[m]) {
                        const int64_t gr = at[(size_t)k * M + m];
                        const float vk = (float)v[k];
                        om += v[k];
                        const uint8_t ch = aa_flat[gr];
                        if (ch < A_dim) freq[ch] += vk;
                        if (zm) {
                            const float* qe = bs_emb_offsets.data() + (size_t)at_local[(size_t)k * M + m] * D_emb;
#ifdef _OPENMP
                            #pragma omp simd
#endif
                            for (int d = 0; d < D_emb; ++d) zm[d] += vk * qe[d];
                        }
                        if (q3nm) {
                            const float* dn = d3_near.data() + (size_t)gr * 20;
                            const float* df = d3_far.data() + (size_t)gr * 20;
                            for (int s = 0; s < 20; ++s) { q3nm[s] += vk * dn[s]; q3fm[s] += vk * df[s]; }
                        }
                        if (qpm) {
                            const float* dp = dp_scaled.data() + (size_t)gr * 20;
                            for (int s = 0; s < 20; ++s) qpm[s] += vk * dp[s];
                        }
                    }
                    occ[m] = om;
                    const float inv_o = (float)(1.0 / std::max(om, 1e-20));
                    for (int a_ch = 0; a_ch < A_dim; ++a_ch) freq[a_ch] *= inv_o;
                    // Expected sequence log-odds against query letter b: log(sum_a freq[a] * M_seq[a, b])
                    float* qsn = Q_seq_n.data() + (size_t)m * A_dim;
                    float* qsf = Q_seq_f.data() + (size_t)m * A_dim;
                    for (int b_ch = 0; b_ch < A_dim; ++b_ch) {
                        float sn = 0.0f, sf = 0.0f;
                        for (int a_ch = 0; a_ch < A_dim; ++a_ch) {
                            sn += freq[a_ch] * M_seq[0][a_ch * A_dim + b_ch];
                            sf += freq[a_ch] * M_seq[1][a_ch * A_dim + b_ch];
                        }
                        qsn[b_ch] = (om > 0.0) ? (w_seq * std::log(std::max(sn, 1e-6f))) : 0.0f;
                        qsf[b_ch] = (om > 0.0) ? (w_seq * std::log(std::max(sf, 1e-6f))) : 0.0f;
                    }
                    if (zm) {
                        double nr = 0.0;
                        for (int d = 0; d < D_emb; ++d) nr += (double)zm[d] * zm[d];
                        const float h = (float)(1.0 / std::sqrt(std::max(nr, 1e-20)));
                        for (int d = 0; d < D_emb; ++d) zm[d] *= h;
                    }
                    if (q3nm) {
                        for (int s = 0; s < 20; ++s) { q3nm[s] *= inv_o; q3fm[s] *= inv_o; }
                    }
                    if (qpm) {
                        for (int s = 0; s < 20; ++s) qpm[s] *= inv_o;
                    }
                }

                // Build two-stage unshrunk Template-HMM transitions (K1)
                std::fill(mm.begin(), mm.end(), 0.0);
                std::fill(md.begin(), md.end(), 0.0);
                std::fill(dm.begin(), dm.end(), 0.0);
                std::fill(dd.begin(), dd.end(), 0.0);
                for (int k = 0; k < K; ++k) {
                    bool on = true;
                    for (int m = 0; m < M; ++m) {
                        const bool now_on = (at[(size_t)k * M + m] >= 0);
                        (on ? (now_on ? mm : md) : (now_on ? dm : dd))[m] += v[k];
                        on = now_on;
                    }
                }
                const double none = 1.0 - o1 - o2;
                for (int m = 0; m < M; ++m) {
                    const double won = mm[m] + md[m], woff = dm[m] + dd[m];
                    const double p11 = (won > 1e-12) ? (mm[m] / won) : 0.0;
                    const double keep_m = p11 * (1.0 - op);
                    const double enter_m = ((1.0 - op) * dm[m] + (1.0 - stay) * q_del * mm[m]) / std::max(1e-12, woff + q_del * won);
                    ts.mm[m] = none * keep_m; ts.md[m] = none * (1.0 - keep_m);
                    ts.dm[m] = none * enter_m; ts.dd[m] = none * (1.0 - enter_m);
                }
                ts.mm[M] = ts.dm[M] = none * (1.0 - op);
                ts.md[M] = ts.dd[M] = none * op;

                if (has_emb) {
                    E_qry.resize((size_t)L * D_emb);
                    for (int j = 0; j < L; ++j) {
                        float* dst = E_qry.data() + (size_t)j * D_emb;
                        if (z32_flat) {
                            const float* p = z32_flat + (size_t)(ga0 + j) * D_emb;
                            double nr = 0.0; for (int d = 0; d < D_emb; ++d) nr += (double)p[d] * p[d];
                            const float iv = (nr > 1e-16) ? (float)(1.0 / std::sqrt(nr)) : 0.0f;
                            for (int d = 0; d < D_emb; ++d) dst[d] = p[d] * iv;
                        } else {
                            const uint16_t* p = z16_flat + (size_t)(ga0 + j) * D_emb;
                            double nr = 0.0;
                            for (int d = 0; d < D_emb; ++d) { dst[d] = msa_fp16_to_fp32(p[d]); nr += (double)dst[d] * dst[d]; }
                            const float iv = (nr > 1e-16) ? (float)(1.0 / std::sqrt(nr)) : 0.0f;
                            for (int d = 0; d < D_emb; ++d) dst[d] *= iv;
                        }
                    }
                }

                const bool is_full = ((size_t)M * (size_t)L <= 4000000ULL);
                pairs::Sparse sp0, sp1;

                if (is_full) {
                    const size_t wide_l = ((size_t)L + 15) / 16 * 16;
                    S_near_d.assign((size_t)M * wide_l, 0.0f);
                    const bool ident_tpl_bg = (M >= 6 && L >= 6);
                    const bool need_tpl_ka = ident_tpl_bg && (has_emb || has_3di || has_pssm);
                    if (has_emb && ident_tpl_bg) {
                        C_dense.resize((size_t)M * L);
                        pairs::products_nt(Z_tpl.data(), M, E_qry.data(), L, D_emb, C_dense.data(), (size_t)L);
                        const float we_f = w_emb * sym_jacobi_sinkhorn1_eba(C_dense.data(), M, L, occ.data(), nullptr);
                        for (int m = 0; m < M; ++m) {
                            const float* cr = C_dense.data() + (size_t)m * L;
                            float* sr = S_near_d.data() + (size_t)m * wide_l;
#ifdef _OPENMP
                            #pragma omp simd
#endif
                            for (int j = 0; j < L; ++j) sr[j] = we_f * (cr[j] - 0.5f);
                        }
                    }
                    if (has_pssm) {
                        G_tmp.resize((size_t)M * wide_l);
                        pairs::products_nt(QP_tpl.data(), M, qp_flat + (size_t)ga0 * 20, L, 20, G_tmp.data(), wide_l);
                        pairs::add_w_log(S_near_d.data(), G_tmp.data(), (size_t)M * wide_l, w_pssm, 1e-6f);
                    }
                    // Copy shared (emb + pssm) into S_far_d before adding scale-specific (seq + 3di)
                    S_far_d = S_near_d;
                    if (w_seq > 0.0f) {
                        for (int m = 0; m < M; ++m) {
                            const float* qn = Q_seq_n.data() + (size_t)m * A_dim;
                            const float* qf = Q_seq_f.data() + (size_t)m * A_dim;
                            float* sn = S_near_d.data() + (size_t)m * wide_l;
                            float* sf = S_far_d.data() + (size_t)m * wide_l;
                            for (int j = 0; j < L; ++j) {
                                const uint8_t b_ch = aa_q[j];
                                if (b_ch < A_dim) { sn[j] += qn[b_ch]; sf[j] += qf[b_ch]; }
                            }
                        }
                    }
                    if (has_3di) {
                        G_tmp.resize((size_t)M * wide_l);
                        pairs::products_nt(Q3_n.data(), M, q3_flat + (size_t)ga0 * 20, L, 20, G_tmp.data(), wide_l);
                        pairs::add_w_log(S_near_d.data(), G_tmp.data(), (size_t)M * wide_l, w_3di, 1e-6f);
                        pairs::products_nt(Q3_f.data(), M, q3_flat + (size_t)ga0 * 20, L, 20, G_tmp.data(), wide_l);
                        pairs::add_w_log(S_far_d.data(), G_tmp.data(), (size_t)M * wide_l, w_3di, 1e-6f);
                    }

                    auto run_dense_scale = [&](vector<float>& S_mat, pairs::Sparse& sp_out, vector<double>& cm_out) {
                        float beta = 1.0f;
                        if (need_tpl_ka) {
                            const int st1 = std::max(1, M / 64), st2 = std::max(1, L / 64);
                            vector<double> ka_samp;
                            ka_samp.reserve(4096);
                            for (int m = 0; m < M; m += st1) {
                                for (int j = 0; j < L; j += st2) {
                                    if (std::fabs((double)m / std::max(1, M) - (double)j / std::max(1, L)) <= std::max(0.08, 4.0 / (double)std::max(1, std::min(M, L)))) continue;
                                    ka_samp.push_back((double)S_mat[(size_t)m * wide_l + j]);
                                }
                            }
                            beta = solve_ka_beta_from_sample(ka_samp);
                        }
                        pairs::scale_exp_rows(S_mat.data(), S_mat.data(), M, L, wide_l, beta);
                        auto eval_s = [&](int c0, int c1, float* buf, size_t wide) {
                            for (int c = c0; c < c1; ++c) {
                                float* dst = buf + (size_t)(c - c0) * wide;
                                dst[0] = 0.0f;
                                std::memcpy(dst + 1, S_mat.data() + (size_t)c * wide_l, (size_t)L * sizeof(float));
                                if (wide > (size_t)L + 1) std::memset(dst + L + 1, 0, (wide - L - 1) * sizeof(float));
                            }
                        };
                        pairs::sum_template(M, L, eval_s, ts, 1e-3f, sp_out, cm_out, pwork);
                    };

                    run_dense_scale(S_near_d, sp0, cm0);
                    run_dense_scale(S_far_d, sp1, cm1);
                } else {
                    // Tiled O(M + L)-RAM path for M * L > 4,000,000 (zero 32M-cell cap!)
                    const bool use_tiled_emb = (has_emb && M >= 6 && L >= 6);
                    TiledWeightedSinkhornEBA tiled_eba;
                    float we_tiled = 0.0f;
                    if (use_tiled_emb) {
                        tiled_eba.init(Z_tpl.data(), M, E_qry.data(), L, D_emb, occ.data());
                        we_tiled = w_emb * tiled_eba.w_evt;
                    }
                    const size_t wide_l = ((size_t)L + 15) / 16 * 16;
                    auto run_tiled_scale = [&](int sc_k, pairs::Sparse& sp_out, vector<double>& cm_out) {
                        const float* Q_seq_k = (sc_k == 0) ? Q_seq_n.data() : Q_seq_f.data();
                        const float* Q3_k = has_3di ? ((sc_k == 0) ? Q3_n.data() : Q3_f.data()) : nullptr;

                        float beta = 1.0f;
                        if ((M >= 6 && L >= 6) && (has_emb || has_3di || has_pssm)) {
                        const int st1 = std::max(1, M / 64), st2 = std::max(1, L / 64);
                        vector<double> ka_samp;
                        ka_samp.reserve(4096);
                        for (int m = 0; m < M; m += st1) {
                            const float* qsm = Q_seq_k + (size_t)m * A_dim;
                            for (int j = 0; j < L; j += st2) {
                                if (std::fabs((double)m / std::max(1, M) - (double)j / std::max(1, L)) <= std::max(0.08, 4.0 / (double)std::max(1, std::min(M, L)))) continue;
                                float sc = (w_seq > 0.0f && aa_q[j] < A_dim) ? qsm[aa_q[j]] : 0.0f;
                                if (use_tiled_emb) {
                                    float dot = 0.0f;
                                    const float* zm = Z_tpl.data() + (size_t)m * D_emb;
                                    const float* ej = E_qry.data() + (size_t)j * D_emb;
                                    for (int d = 0; d < D_emb; ++d) dot += zm[d] * ej[d];
                                    const float z1 = 0.5f * ((dot - tiled_eba.rmu[m]) * tiled_eba.rinv[m] + (dot - tiled_eba.cmu[j]) * tiled_eba.cinv[j]);
                                    const float u = z1 - (tiled_eba.alpha[m] + tiled_eba.beta[j]);
                                    const float z2 = 0.5f * ((u - tiled_eba.rmu2[m]) * tiled_eba.rinv2[m] + (u - tiled_eba.cmu2[j]) * tiled_eba.cinv2[j]);
                                    sc += we_tiled * (z2 - 0.5f);
                                }
                                if (Q3_k) {
                                    float d3 = 0.0f;
                                    const float* q3m = Q3_k + (size_t)m * 20;
                                    const float* q3j = q3_flat + (size_t)(ga0 + j) * 20;
                                    for (int s = 0; s < 20; ++s) d3 += q3m[s] * q3j[s];
                                    sc += w_3di * std::log(std::max(d3, 1e-6f));
                                }
                                if (has_pssm) {
                                    float dp = 0.0f;
                                    const float* qpm = QP_tpl.data() + (size_t)m * 20;
                                    const float* qpj = qp_flat + (size_t)(ga0 + j) * 20;
                                    for (int s = 0; s < 20; ++s) dp += qpm[s] * qpj[s];
                                    sc += w_pssm * std::log(std::max(dp, 1e-6f));
                                }
                                ka_samp.push_back((double)sc);
                            }
                        }
                        beta = solve_ka_beta_from_sample(ka_samp);
                        }

                        auto eval_s = [&](int c0, int c1, float* buf, size_t wide) {
                            const int bh = c1 - c0;
                            raw_tile.assign((size_t)bh * wide_l, 0.0f);
                            if (use_tiled_emb) {
                                eba_tile.resize((size_t)bh * wide_l);
                                pairs::products_nt(Z_tpl.data() + (size_t)c0 * D_emb, bh, E_qry.data(), L, D_emb, eba_tile.data(), wide_l);
                                tiled_eba.transform_tile(eba_tile.data(), wide_l, c0, bh, L, we_tiled, -0.5f, raw_tile.data());
                            }
                            if (Q3_k) {
                                eba_tile.resize((size_t)bh * wide_l);
                                pairs::products_nt(Q3_k + (size_t)c0 * 20, bh, q3_flat + (size_t)ga0 * 20, L, 20, eba_tile.data(), wide_l);
                                pairs::add_w_log(raw_tile.data(), eba_tile.data(), (size_t)bh * wide_l, w_3di, 1e-6f);
                            }
                            if (has_pssm) {
                                eba_tile.resize((size_t)bh * wide_l);
                                pairs::products_nt(QP_tpl.data() + (size_t)c0 * 20, bh, qp_flat + (size_t)ga0 * 20, L, 20, eba_tile.data(), wide_l);
                                pairs::add_w_log(raw_tile.data(), eba_tile.data(), (size_t)bh * wide_l, w_pssm, 1e-6f);
                            }
                            if (w_seq > 0.0f) {
                                for (int r = 0; r < bh; ++r) {
                                    float* sr = raw_tile.data() + (size_t)r * wide_l;
                                    const float* qsm = Q_seq_k + (size_t)(c0 + r) * A_dim;
                                    for (int j = 0; j < L; ++j) if (aa_q[j] < A_dim) sr[j] += qsm[aa_q[j]];
                                }
                            }
                            pairs::scale_exp_rows(raw_tile.data(), raw_tile.data(), bh, L, wide_l, beta);
                            for (int r = 0; r < bh; ++r) {
                                const float* sr = raw_tile.data() + (size_t)r * wide_l;
                                float* dst = buf + (size_t)r * wide;
                                dst[0] = 0.0f;
                                std::memcpy(dst + 1, sr, (size_t)L * sizeof(float));
                                if (wide > (size_t)L + 1) std::memset(dst + L + 1, 0, (wide - L - 1) * sizeof(float));
                            }
                        };
                        pairs::sum_template(M, L, eval_s, ts, 1e-3f, sp_out, cm_out, pwork);
                    };

                    run_tiled_scale(0, sp0, cm0);
                    run_tiled_scale(1, sp1, cm1);
                }

                // Mix 2 MI-quadrature posteriors by exact log-evidence and decode by 0-1 Bayes-AMA (K3):
                // W(m, j) = P(m ~ j) - P(ins_j) > 0
                const double diff = std::clamp(sp0.log_z - sp1.log_z, -16.0, 16.0);
                const float w0 = (float)(1.0 / (1.0 + std::exp(-diff))), w1 = 1.0f - w0;
                vector<float> p_ins(L);
                for (int j = 0; j < L; ++j) {
                    const double cm = (double)w0 * cm0[j] + (double)w1 * cm1[j];
                    p_ins[j] = (float)std::max(0.0, 1.0 - cm);
                }

                ama_entries.clear();
                vector<pair<int, float>> row_tmp;
                for (int m = 0; m < M; ++m) {
                    row_tmp.clear();
                    int p0 = sp0.start[m], e0 = sp0.start[m + 1];
                    int p1 = sp1.start[m], e1_i = sp1.start[m + 1];
                    while (p0 < e0 || p1 < e1_i) {
                        int j = 0; float val = 0.0f;
                        if (p0 < e0 && (p1 >= e1_i || sp0.col[p0] < sp1.col[p1])) {
                            j = sp0.col[p0]; val = w0 * sp0.p[p0++];
                        } else if (p1 < e1_i && (p0 >= e0 || sp1.col[p1] < sp0.col[p0])) {
                            j = sp1.col[p1]; val = w1 * sp1.p[p1++];
                        } else {
                            j = sp0.col[p0]; val = w0 * sp0.p[p0++] + w1 * sp1.p[p1++];
                        }
                        const float w_ama = val - p_ins[j];
                        if (w_ama > 0.0f) row_tmp.push_back({j, w_ama});
                    }
                    // Push in descending j order for FenwickMax::solve
                    for (int k = (int)row_tmp.size() - 1; k >= 0; --k) {
                        ama_entries.push_back({m, row_tmp[k].first, row_tmp[k].second});
                    }
                }

                fw.solve(M, L, ama_entries, false, path);
                auto& out_p = place[seg_id];
                for (auto [m, j] : path) out_p[j] = m;
            }
        }
    }

    // Full-Corpus All-N Dual 16-State Helix-CTMC Covariance-Model Re-Alignment with Corpus-Consensus Transitions:
    void refine_full_corpus_cm_template(
        const vector<Seg>& segs,
        const vector<int>& bb,
        int M,
        const vector<float>& core_w,
        const float* sk_unit,
        int D_sk,
        const vector<int>& rest,
        vector<vector<int>>& place,
        bool par
    ) const {
        (void)par;
        const int n = (int)segs.size(), K = (int)bb.size();
        if (!is_rna || M <= 0 || K <= 0 || rest.empty()) return;
        ensure_rna_folds();
        if (rna_folds.empty()) return;

        vector<int> medoid_of(n, 0);
        for (int k = 0; k < K; ++k) medoid_of[bb[k]] = k;
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if (par && rest.size() >= 64)
#endif
        for (int ri = 0; ri < (int)rest.size(); ++ri) {
            const int u = rest[ri];
            const float* su = sk_unit + (size_t)u * D_sk;
            int best_k = 0; float best_d = -2.0f;
            for (int k = 0; k < K; ++k) {
                const float d = pairs::dot_f32(su, sk_unit + (size_t)bb[k] * D_sk, D_sk);
                if (d > best_d) { best_d = d; best_k = k; }
            }
            medoid_of[u] = best_k;
        }

        vector<double> cell_sz(K, 0.0);
        vector<double> c_occ((size_t)K * M, 0.0);
        vector<float>  c_freq((size_t)K * M * A_dim, 0.0f);
        vector<double> c_mm((size_t)K * M, 0.0), c_md((size_t)K * M, 0.0), c_dm((size_t)K * M, 0.0), c_dd((size_t)K * M, 0.0);
        vector<uint8_t> has_col(M, 0);

        for (int u = 0; u < n; ++u) {
            const auto& pl = place[u];
            const int Lu = segs[u].len();
            bool any_p = false;
            for (int j = 0; j < Lu; ++j) if (pl[j] >= 0 && pl[j] < M) { any_p = true; break; }
            if (!any_p) continue;

            const int k = medoid_of[u];
            cell_sz[k] += 1.0;
            const int64_t g0 = offsets[segs[u].u] + segs[u].from;
            std::fill(has_col.begin(), has_col.end(), 0);
            for (int j = 0; j < Lu; ++j) {
                const int m = pl[j];
                if (m >= 0 && m < M) {
                    has_col[m] = 1;
                    c_occ[(size_t)k * M + m] += 1.0;
                    const uint8_t ch = aa_flat[g0 + j];
                    if (ch < A_dim) c_freq[((size_t)k * M + m) * A_dim + ch] += 1.0f;
                }
            }
            bool on = true;
            for (int m = 0; m < M; ++m) {
                const bool now_on = (has_col[m] != 0);
                (on ? (now_on ? c_mm : c_md) : (now_on ? c_dm : c_dd))[(size_t)k * M + m] += 1.0;
                on = now_on;
            }
        }

        double cw_sum = 0.0;
        for (int k = 0; k < K; ++k) {
            if (cell_sz[k] <= 0.0) continue;
            cw_sum += (double)core_w[k];
            const double inv_sz = 1.0 / cell_sz[k];
            for (int m = 0; m < M; ++m) {
                c_occ[(size_t)k * M + m] *= inv_sz;
                c_mm[(size_t)k * M + m]  *= inv_sz;
                c_md[(size_t)k * M + m]  *= inv_sz;
                c_dm[(size_t)k * M + m]  *= inv_sz;
                c_dd[(size_t)k * M + m]  *= inv_sz;
                for (int a = 0; a < A_dim; ++a) c_freq[((size_t)k * M + m) * A_dim + a] *= (float)inv_sz;
            }
        }

        vector<rna_struct::RnaSeqFold> placed_folds;
        vector<vector<int>> placed_cols;
        vector<float> placed_w;
        vector<int> placed_u, placed_from;
        placed_folds.reserve(n); placed_cols.reserve(n); placed_w.reserve(n);
        placed_u.reserve(n); placed_from.reserve(n);
        for (int u = 0; u < n; ++u) {
            bool any_p = false;
            for (int c : place[u]) if (c >= 0 && c < M) { any_p = true; break; }
            if (!any_p) continue;
            placed_folds.push_back(rna_struct::slice_rna_fold(rna_folds[segs[u].u], segs[u].from, segs[u].to));
            placed_cols.push_back(place[u]);
            const int k = medoid_of[u];
            placed_w.push_back((float)(core_w[k] / std::max(1.0, cell_sz[k])));
            placed_u.push_back(segs[u].u);
            placed_from.push_back(segs[u].from);
        }
        rna_struct::ConsensusRnaTemplate rna_cm_all;
        rna_cm_all.build((int)placed_folds.size(), M, placed_folds, placed_cols, placed_w, aa_flat, offsets, placed_u, placed_from);
        bool any_cm_bp = false;
        for (int m = 0; m < M; ++m) if (rna_cm_all.best_partner[m] >= 0) { any_cm_bp = true; break; }

        const double o1 = std::clamp((double)fitted_prm.delta1, 1e-5, 0.24);
        const double o2 = std::clamp((double)fitted_prm.delta2, 1e-6, 0.12);
        const double e1 = std::clamp((double)fitted_prm.eps1, 0.02, 0.985);
        const double e2 = std::clamp((double)fitted_prm.eps2, 0.50, 0.995);
        const double op = o1 + o2;
        const double l1 = o1 / (1.0 - e1), l2 = o2 / (1.0 - e2);
        const double stay = (l1 * e1 + l2 * e2) / std::max(1e-12, l1 + l2);
        const double q_del = op / std::max(1e-9, 1.0 - stay + op);
        const double none = 1.0 - op;

        // Precompute corpus-consensus GSC-weighted TemplateSteps (breaks 1/K backbone column-split lock across Voronoi cells!):
        pairs::TemplateSteps ts_global;
        ts_global.e1 = e1; ts_global.e2 = e2;
        ts_global.mm.resize(M + 1); ts_global.md.resize(M + 1); ts_global.dm.resize(M + 1); ts_global.dd.resize(M + 1);
        ts_global.i1.assign(M + 1, o1); ts_global.i2.assign(M + 1, o2);
        for (int m = 0; m < M; ++m) {
            double mm_m = 0.0, md_m = 0.0, dm_m = 0.0, dd_m = 0.0;
            for (int k = 0; k < K; ++k) {
                if (cell_sz[k] <= 0.0) continue;
                const double wt_k = (cw_sum > 0.0) ? ((double)core_w[k] / cw_sum) : (1.0 / std::max(1, K));
                mm_m += wt_k * c_mm[(size_t)k * M + m];
                md_m += wt_k * c_md[(size_t)k * M + m];
                dm_m += wt_k * c_dm[(size_t)k * M + m];
                dd_m += wt_k * c_dd[(size_t)k * M + m];
            }
            const double won = mm_m + md_m, woff = dm_m + dd_m;
            const double p11 = (won > 1e-12) ? (mm_m / won) : 0.0;
            const double keep_m = p11 * (1.0 - op);
            const double enter_m = ((1.0 - op) * dm_m + (1.0 - stay) * q_del * mm_m) / std::max(1e-12, woff + q_del * won);
            ts_global.mm[m] = none * keep_m;  ts_global.md[m] = none * (1.0 - keep_m);
            ts_global.dm[m] = none * enter_m; ts_global.dd[m] = none * (1.0 - enter_m);
        }
        ts_global.mm[M] = ts_global.dm[M] = none * (1.0 - op);
        ts_global.md[M] = ts_global.dd[M] = none * op;

#ifdef _OPENMP
        #pragma omp parallel if (par)
#endif
        {
            pairs::Work pwork;
            pairs::FenwickMax fw;
            pairs::Sparse sp0, sp1;
            vector<double> v(K), occ(M), cm0, cm1;
            vector<float> Q_seq_n, Q_seq_f, E_cm;
            vector<pairs::SparseEntry> ama_entries, sub_ents;
            vector<array<int, 2>> path, sub_path;

#ifdef _OPENMP
            #pragma omp for schedule(dynamic, 1)
#endif
            for (int seg_id = 0; seg_id < n; ++seg_id) {
                const Seg& a = segs[seg_id];
                const int L = a.len();
                if (L <= 0 || (int64_t)M * (int64_t)L > 4000000LL) continue;

                const int64_t ga0 = offsets[a.u] + a.from;
                const uint8_t* aa_q = aa_flat + ga0;
                const float* sa_sk = sk_unit + (size_t)seg_id * D_sk;

                double v_sum = 0.0;
                for (int k = 0; k < K; ++k) {
                    if (cell_sz[k] <= 0.0) { v[k] = 0.0; continue; }
                    const float dot = pairs::dot_f32(sa_sk, sk_unit + (size_t)bb[k] * D_sk, D_sk);
                    const double s_pos = std::max((double)dot, 1e-3);
                    const double s2 = s_pos * s_pos, s4 = s2 * s2;
                    v[k] = (double)core_w[k] * (s4 * s4);
                    v_sum += v[k];
                }
                if (!(v_sum > 0.0)) continue;
                for (int k = 0; k < K; ++k) v[k] /= v_sum;

                Q_seq_n.assign((size_t)M * A_dim, 1.0f);
                Q_seq_f.assign((size_t)M * A_dim, 1.0f);
                double q_pi[4] = {0.25, 0.25, 0.25, 0.25}, q_cnt = 0.0, h_q[4] = {0.0, 0.0, 0.0, 0.0};
                for (int j = 0; j < L; ++j) if (aa_q[j] < 4) { h_q[aa_q[j]] += 1.0; q_cnt += 1.0; }
                if (q_cnt > 0.0) for (int b = 0; b < 4; ++b) q_pi[b] = h_q[b] / q_cnt;

                float freq[4];
                for (int m = 0; m < M; ++m) {
                    freq[0] = freq[1] = freq[2] = freq[3] = 0.0f;
                    double om = 0.0;
                    for (int k = 0; k < K; ++k) {
                        const double vk = v[k];
                        if (vk <= 0.0) continue;
                        om += vk * c_occ[(size_t)k * M + m];
                        const float* fk = c_freq.data() + ((size_t)k * M + m) * A_dim;
                        for (int ch = 0; ch < 4; ++ch) freq[ch] += (float)vk * fk[ch];
                    }
                    occ[m] = om;
                    const float inv_o = (float)(1.0 / std::max(om, 1e-20));
                    for (int ch = 0; ch < 4; ++ch) freq[ch] *= inv_o;
                    float* qsn = Q_seq_n.data() + (size_t)m * A_dim;
                    float* qsf = Q_seq_f.data() + (size_t)m * A_dim;
                    if (om > 0.0) {
                        double zn = 0.0, zf = 0.0;
                        for (int b_ch = 0; b_ch < 4; ++b_ch) {
                            float sn = 0.0f, sf = 0.0f;
                            for (int a_ch = 0; a_ch < 4; ++a_ch) {
                                sn += freq[a_ch] * M_seq[0][a_ch * 4 + b_ch];
                                sf += freq[a_ch] * M_seq[1][a_ch * 4 + b_ch];
                            }
                            qsn[b_ch] = std::pow(std::max(sn, 1e-6f), w_seq);
                            qsf[b_ch] = std::pow(std::max(sf, 1e-6f), w_seq);
                            zn += q_pi[b_ch] * (double)qsn[b_ch];
                            zf += q_pi[b_ch] * (double)qsf[b_ch];
                        }
                        if (q_cnt > 0.0) {
                            const float izn = (zn > 1e-12) ? (float)(1.0 / zn) : 1.0f;
                            const float izf = (zf > 1e-12) ? (float)(1.0 / zf) : 1.0f;
                            for (int b_ch = 0; b_ch < 4; ++b_ch) { qsn[b_ch] *= izn; qsf[b_ch] *= izf; }
                        }
                    }
                }

                auto run_lut = [&](const float* E_lut, pairs::Sparse& sp_o, vector<double>& cm_o) {
                    auto eval_s = [&](int c0, int c1, float* buf, size_t wide) {
                        for (int c = c0; c < c1; ++c) {
                            const float* lr = E_lut + (size_t)c * A_dim;
                            float* dst = buf + (size_t)(c - c0) * wide;
                            dst[0] = 0.0f;
                            for (int j = 0; j < L; ++j) dst[j + 1] = (aa_q[j] < 4) ? lr[aa_q[j]] : 1.0f;
                            if (wide > (size_t)L + 1) std::memset(dst + L + 1, 0, (wide - L - 1) * sizeof(float));
                        }
                    };
                    pairs::sum_template(M, L, eval_s, ts_global, 1e-3f, sp_o, cm_o, pwork);
                };
                run_lut(Q_seq_n.data(), sp0, cm0);
                run_lut(Q_seq_f.data(), sp1, cm1);

                if (any_cm_bp) {
                    rna_struct::RnaHelixCTMC hctmc;
                    hctmc.init(q_pi, t_near_seq, t_far_seq);
                    const auto fq = rna_struct::slice_rna_fold(rna_folds[a.u], a.from, a.to);
                    const double inv_L = 1.0 / (double)std::max(1, L);
                    const double df1 = std::clamp(sp0.log_z - sp1.log_z, -16.0, 16.0);
                    const float w0_1 = (float)(1.0 / (1.0 + std::exp(-df1))), w1_1 = 1.0f - w0_1;
                    vector<int> p1_off(M + 1, 0), p1_col;
                    vector<float> p1_val;
                    p1_col.reserve(sp0.col.size() + sp1.col.size());
                    p1_val.reserve(sp0.col.size() + sp1.col.size());
                    for (int m = 0; m < M; ++m) {
                        int a0 = sp0.start[m], b0_e = sp0.start[m + 1], a1 = sp1.start[m], b1_e = sp1.start[m + 1];
                        while (a0 < b0_e || a1 < b1_e) {
                            int j = 0; float val = 0.0f;
                            if (a0 < b0_e && (a1 >= b1_e || sp0.col[a0] < sp1.col[a1])) { j = sp0.col[a0]; val = w0_1 * sp0.p[a0++]; }
                            else if (a1 < b1_e && (a0 >= b0_e || sp1.col[a1] < sp0.col[a0])) { j = sp1.col[a1]; val = w1_1 * sp1.p[a1++]; }
                            else { j = sp0.col[a0]; val = w0_1 * sp0.p[a0++] + w1_1 * sp1.p[a1++]; }
                            if (val >= 1e-3f) { p1_col.push_back(j); p1_val.push_back(val); }
                        }
                        p1_off[m + 1] = (int)p1_col.size();
                    }

                    const size_t wide_cm = ((size_t)L + 15) / 16 * 16;
                    E_cm.resize((size_t)M * wide_cm);
                    auto run_cm = [&](int ti, const float* E_lut, pairs::Sparse& sp_o, vector<double>& cm_o) {
                        for (int m = 0; m < M; ++m) {
                            float* er = E_cm.data() + (size_t)m * wide_cm;
                            const float* lr = E_lut + (size_t)m * A_dim;
                            const int mp = rna_cm_all.best_partner[m];
                            if (mp < 0) {
                                for (int j = 0; j < L; ++j) er[j] = (aa_q[j] < 4) ? lr[aa_q[j]] : 1.0f;
                            } else {
                                const float pc = 0.5f * rna_cm_all.best_weight[m];
                                const bool open_5 = (mp > m);
                                const double mu_sp = (double)rna_cm_all.mean_span[m];
                                const double tau_sp = std::max(1.0, (double)rna_cm_all.tau_span[m]);
                                const double mu_pp = (double)rna_cm_all.mean_ppos[m];
                                const double tau_pp = std::max(1e-3, tau_sp * inv_L);
                                const float* df16 = rna_cm_all.dinuc_freq.data() + (size_t)m * 16;
                                float full_odds[16];
                                for (int cd = 0; cd < 16; ++cd) {
                                    double so = 0.0;
                                    for (int ab = 0; ab < 16; ++ab) so += (double)df16[ab] * (double)hctmc.M_pair[ti][ab * 16 + cd];
                                    full_odds[cd] = (float)std::max(1e-8, so);
                                }
                                const int s0 = p1_off[mp], s1 = p1_off[mp + 1];
                                for (int j = 0; j < L; ++j) {
                                    const uint8_t cb = aa_q[j];
                                    const float e_unp = (cb < 4) ? lr[cb] : 1.0f;
                                    if (cb >= 4) { er[j] = 1.0f; continue; }
                                    double p_seq = 0.0, r_seq = 0.0;
                                    for (int k = s0; k < s1; ++k) {
                                        const int jp = p1_col[k];
                                        if (open_5 ? (jp < j + 4) : (jp > j - 4)) continue;
                                        const uint8_t db = aa_q[jp];
                                        if (db >= 4) continue;
                                        p_seq += (double)p1_val[k];
                                        r_seq += (double)p1_val[k] * (double)full_odds[4 * cb + db];
                                    }
                                    double p_rem = std::max(0.0, 1.0 - p_seq);
                                    double p_fld = 0.0, r_fld = 0.0;
                                    if (p_rem > 1e-4 && !fq.arcs.empty()) {
                                        for (int aq = fq.arc_off[j]; aq < fq.arc_off[j + 1]; ++aq) {
                                            const int jp = fq.arcs[aq].partner;
                                            if (open_5 ? (jp < j + 4) : (jp > j - 4)) continue;
                                            const uint8_t db = aa_q[jp];
                                            if (db >= 4) continue;
                                            const double g_geom = std::exp(
                                                -std::fabs((double)std::abs(jp - j) - mu_sp) / tau_sp
                                                -std::fabs((double)jp * inv_L - mu_pp) / tau_pp
                                            );
                                            const double wf = (double)fq.arcs[aq].p * g_geom;
                                            p_fld += wf;
                                            r_fld += wf * (double)full_odds[4 * cb + db];
                                        }
                                        if (p_fld > p_rem) {
                                            const double sc = p_rem / p_fld;
                                            p_fld = p_rem; r_fld *= sc;
                                        }
                                    }
                                    const double p_del = std::max(0.0, 1.0 - p_seq - p_fld);
                                    const double r_tot = std::max(1e-6, p_del * (double)e_unp + r_seq + r_fld);
                                    er[j] = (float)(std::pow((double)std::max(1e-6f, e_unp), 1.0 - (double)pc) * std::pow(r_tot, (double)pc));
                                }
                            }
                        }
                        auto eval_s = [&](int c0, int c1, float* buf, size_t wide) {
                            for (int c = c0; c < c1; ++c) {
                                float* dst = buf + (size_t)(c - c0) * wide;
                                dst[0] = 0.0f;
                                std::memcpy(dst + 1, E_cm.data() + (size_t)c * wide_cm, (size_t)L * sizeof(float));
                                if (wide > (size_t)L + 1) std::memset(dst + L + 1, 0, (wide - L - 1) * sizeof(float));
                            }
                        };
                        pairs::sum_template(M, L, eval_s, ts_global, 1e-3f, sp_o, cm_o, pwork);
                    };
                    run_cm(0, Q_seq_n.data(), sp0, cm0);
                    run_cm(1, Q_seq_f.data(), sp1, cm1);
                }

                const double diff = std::clamp(sp0.log_z - sp1.log_z, -16.0, 16.0);
                const float w0 = (float)(1.0 / (1.0 + std::exp(-diff))), w1 = 1.0f - w0;
                vector<float> p_ins(L);
                for (int j = 0; j < L; ++j) p_ins[j] = (float)std::max(0.0, 1.0 - ((double)w0 * cm0[j] + (double)w1 * cm1[j]));

                ama_entries.clear();
                vector<int> pos_off(M + 1, 0), pos_col;
                vector<float> pos_val;
                pos_col.reserve(sp0.col.size() + sp1.col.size());
                pos_val.reserve(sp0.col.size() + sp1.col.size());
                for (int m = 0; m < M; ++m) {
                    vector<pair<int, float>> row_t;
                    int p0 = sp0.start[m], e0 = sp0.start[m + 1], p1 = sp1.start[m], e1_i = sp1.start[m + 1];
                    while (p0 < e0 || p1 < e1_i) {
                        int j = 0; float val = 0.0f;
                        if (p0 < e0 && (p1 >= e1_i || sp0.col[p0] < sp1.col[p1])) { j = sp0.col[p0]; val = w0 * sp0.p[p0++]; }
                        else if (p1 < e1_i && (p0 >= e0 || sp1.col[p1] < sp0.col[p0])) { j = sp1.col[p1]; val = w1 * sp1.p[p1++]; }
                        else { j = sp0.col[p0]; val = w0 * sp0.p[p0++] + w1 * sp1.p[p1++]; }
                        if (val > 0.0f) { pos_col.push_back(j); pos_val.push_back(val); }
                        const float w_ama = val - p_ins[j];
                        if (w_ama > 0.0f) row_t.push_back({j, w_ama});
                    }
                    pos_off[m + 1] = (int)pos_col.size();
                    for (int k = (int)row_t.size() - 1; k >= 0; --k) ama_entries.push_back({m, row_t[k].first, row_t[k].second});
                }

                fw.solve(M, L, ama_entries, false, path);
                if (path.empty()) continue;

                auto& out_p = place[seg_id];
                out_p.assign(L, -1);
                for (auto [m, j] : path) out_p[j] = m;

                if (path.size() >= 2) {
                    for (size_t a_i = 0; a_i + 1 < path.size(); ++a_i) {
                        const int mL = path[a_i][0], jL = path[a_i][1];
                        const int mR = path[a_i + 1][0], jR = path[a_i + 1][1];
                        const int dm_i = mR - mL - 1, dj_i = jR - jL - 1;
                        if (dm_i <= 0 || dj_i <= 0) continue;
                        sub_ents.clear();
                        for (int m = mL + 1; m < mR; ++m) {
                            for (int k = pos_off[m + 1] - 1; k >= pos_off[m]; --k) {
                                const int j = pos_col[k];
                                if (j <= jL) break;
                                if (j < jR) sub_ents.push_back({m - mL - 1, j - jL - 1, pos_val[k]});
                            }
                        }
                        if (!sub_ents.empty()) {
                            fw.solve(dm_i, dj_i, sub_ents, false, sub_path);
                            for (auto [sm, sj] : sub_path) out_p[jL + 1 + sj] = mL + 1 + sm;
                        }
                    }
                }
            }
        }
    }

    static SubResult flush_pack_segments(const vector<Seg>& segs) {
        SubResult R;
        const int n = (int)segs.size();
        R.col.resize(n);
        int max_l = 0;
        for (int i = 0; i < n; ++i) {
            const int L = segs[i].len();
            if (L > max_l) max_l = L;
            R.col[i].resize(L);
            std::iota(R.col[i].begin(), R.col[i].end(), 0);
        }
        R.M = max_l;
        R.gamma.assign(max_l, (n == 1) ? 1.0f : 0.0f);
        return R;
    }

    // Unified recursive solver across all scales (depth = 0 .. max_depth)
    SubResult solve_family(const vector<Seg>& segs, int depth, bool par) {
        (void)par;
        const int n = (int)segs.size();
        SubResult R;
        if (n == 0) return R;
        if (n == 1) return flush_pack_segments(segs);

        int n_ge2 = 0, max_l = 0;
        for (const auto& s : segs) {
            if (s.len() > max_l) max_l = s.len();
            if (s.len() >= 2) ++n_ge2;
        }
        if (max_l <= 1 || n_ge2 < 2 || depth >= 8) {
            return flush_pack_segments(segs);
        }

        vector<float> sk_unit;
        const int D_sk = build_seg_sketches(segs, depth, sk_unit, par);
        const vector<int> bb = select_backbone(segs, sk_unit.data(), D_sk, K_CORE, par);
        const int K = (int)bb.size();
        if (K <= 1) return flush_pack_segments(segs);

        vector<Seg> bs(K);
        for (int k = 0; k < K; ++k) bs[k] = segs[bb[k]];

        if (depth == 0 && do_em_gaps) {
            vector<float> bs_sk((size_t)K * D_sk);
            for (int k = 0; k < K; ++k) {
                std::memcpy(bs_sk.data() + (size_t)k * D_sk, sk_unit.data() + (size_t)bb[k] * D_sk, (size_t)D_sk * sizeof(float));
            }
            fit_em_gaps_on_backbone(bs, bs_sk.data(), D_sk);
        }

        vector<pairs::Sparse> P_core;
        vector<float> core_w;
        int n_hom_merges = 0;
        SubResult C = solve_core(bs, P_core, core_w, depth, par, n_hom_merges);

        if (K == n) return C;
        if (n_hom_merges == 0) return flush_pack_segments(segs);

        vector<uint8_t> in_bb(n, 0);
        for (int u : bb) in_bb[u] = 1;
        vector<int> rest;
        rest.reserve(n - K);
        for (int u = 0; u < n; ++u) if (!in_bb[u]) rest.push_back(u);

        vector<vector<int>> place(n);
        for (int k = 0; k < K; ++k) place[bb[k]] = C.col[k];

        place_onto_template(segs, bb, bs, C, core_w, sk_unit.data(), D_sk, rest, place, par);

        int64_t total_rest_placed = 0;
        for (int u : rest) for (int c : place[u]) if (c >= 0) ++total_rest_placed;
        if (total_rest_placed == 0) {
            int max_all = C.M;
            for (int u : rest) if (segs[u].len() > max_all) max_all = segs[u].len();
            R.M = max_all;
            R.gamma.assign(R.M, 0.0f);
            for (int c = 0; c < C.M; ++c) R.gamma[c] = C.gamma[c];
            R.col.resize(n);
            for (int u = 0; u < n; ++u) {
                if (in_bb[u]) {
                    R.col[u] = place[u];
                } else {
                    R.col[u].resize(segs[u].len());
                    std::iota(R.col[u].begin(), R.col[u].end(), 0);
                }
            }
            return R;
        }

        if (depth == 0 && is_rna) {
            for (int rp = 0; rp < 2; ++rp) {
                refine_full_corpus_cm_template(segs, bb, C.M, core_w, sk_unit.data(), D_sk, rest, place, par);
            }
        }

        {
            vector<int> g_occ(C.M, 0);
            for (int u = 0; u < n; ++u) for (int c : place[u]) if (c >= 0) ++g_occ[c];
            vector<int> cmap(C.M, -1);
            vector<float> new_gamma;
            new_gamma.reserve(C.M);
            int m_kept = 0;
            for (int c = 0; c < C.M; ++c) {
                if (g_occ[c] >= 2) {
                    cmap[c] = m_kept++;
                    new_gamma.push_back(C.gamma[c]);
                }
            }
            if (m_kept > 0 && m_kept < C.M) {
                for (int u = 0; u < n; ++u) {
                    for (int& c : place[u]) if (c >= 0) c = cmap[c];
                }
                C.M = m_kept;
                C.gamma.swap(new_gamma);
            }
        }

        vector<vector<Seg>> slots(C.M + 1);
        vector<vector<array<int, 2>>> whose(C.M + 1);
        for (int u = 0; u < n; ++u) {
            const auto& pl = place[u];
            const int L = segs[u].len();
            int cur_slot = 0, i = 0;
            while (i < L) {
                if (pl[i] >= 0) {
                    cur_slot = pl[i] + 1;
                    ++i;
                } else {
                    const int j0 = i;
                    while (i < L && pl[i] < 0) ++i;
                    slots[cur_slot].push_back({segs[u].u, segs[u].from + j0, segs[u].from + i});
                    whose[cur_slot].push_back({u, j0});
                }
            }
        }

        vector<SubResult> slot_res(C.M + 1);
        vector<int> small_slots, big_slots;
        for (int s = 0; s <= C.M; ++s) {
            if (slots[s].empty()) continue;
            if ((int)slots[s].size() < 64) small_slots.push_back(s);
            else big_slots.push_back(s);
        }

#ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic, 1) if (par && small_slots.size() > 1)
#endif
        for (int idx = 0; idx < (int)small_slots.size(); ++idx) {
            const int s = small_slots[idx];
            slot_res[s] = solve_family(slots[s], depth + 1, false);
        }
        for (int s : big_slots) {
            slot_res[s] = solve_family(slots[s], depth + 1, par);
        }

        vector<int> slot_off(C.M + 1, 0), tpl_col(C.M, 0);
        int cur_col = 0;
        for (int s = 0; s <= C.M; ++s) {
            slot_off[s] = cur_col;
            cur_col += slot_res[s].M;
            if (s < C.M) tpl_col[s] = cur_col++;
        }

        R.M = cur_col;
        R.gamma.assign(R.M, 0.0f);
        for (int s = 0; s <= C.M; ++s) {
            for (int c = 0; c < slot_res[s].M; ++c) R.gamma[slot_off[s] + c] = slot_res[s].gamma[c];
            if (s < C.M) R.gamma[tpl_col[s]] = C.gamma[s];
        }

        R.col.resize(n);
        for (int u = 0; u < n; ++u) {
            R.col[u].assign(segs[u].len(), -1);
            for (int i = 0; i < segs[u].len(); ++i) {
                if (place[u][i] >= 0) R.col[u][i] = tpl_col[place[u][i]];
            }
        }
        for (int s = 0; s <= C.M; ++s) {
            for (size_t k = 0; k < slots[s].size(); ++k) {
                const auto [u, j0] = whose[s][k];
                const auto& sc = slot_res[s].col[k];
                for (size_t r = 0; r < sc.size(); ++r) {
                    R.col[u][j0 + (int)r] = slot_off[s] + sc[r];
                }
            }
        }
        return R;
    }

    int run(int32_t* out_col, float* out_gamma, float* out_stats6) {
        if (N <= 0) {
            if (out_stats6) std::memset(out_stats6, 0, 6 * sizeof(float));
            return 0;
        }
        vector<Seg> top_segs;
        top_segs.reserve(N);
        vector<int> non_empty_u;
        non_empty_u.reserve(N);
        for (int u = 0; u < N; ++u) {
            const int Lu = (int)(offsets[u + 1] - offsets[u]);
            if (Lu > 0) {
                top_segs.push_back({u, 0, Lu});
                non_empty_u.push_back(u);
            }
        }

        SubResult R = solve_family(top_segs, 0, true);
        for (size_t i = 0; i < non_empty_u.size(); ++i) {
            const int u = non_empty_u[i];
            const int64_t g0 = offsets[u];
            const auto& cu = R.col[i];
            for (size_t r = 0; r < cu.size(); ++r) out_col[g0 + (int64_t)r] = cu[r];
        }
        if (out_gamma && R.M > 0) {
            std::memcpy(out_gamma, R.gamma.data(), (size_t)R.M * sizeof(float));
        }
        if (out_stats6) {
            out_stats6[0] = fitted_prm.delta1;
            out_stats6[1] = fitted_prm.eps1;
            out_stats6[2] = fitted_prm.delta2;
            out_stats6[3] = fitted_prm.eps2;
            out_stats6[4] = mean_beta_ka;
            out_stats6[5] = rejected_rearr_frac;
        }
        return R.M;
    }
};

} // namespace unified_msa
} // namespace cladon
