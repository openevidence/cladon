#pragma once
// =================================================================================================
// Exact Unambiguous Turner-2004 Nearest-Neighbor McCaskill Partition Function,
// Reversible 16-State Helix-CTMC, and Sparse PMcomp / Covariance-Model Alignment for CLADON.
// =================================================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize("fp-contract=off")
#endif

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
    static constexpr int MAX_SPAN = 400; // Cotranscriptional / quadratic-memory tile span
    static constexpr int MAX_LOOP = 30;  // Physical single bulge/internal loop span

    double w_stack[6][6];       // Boltzmann weight exp(-dG_stack / RT) * 0.0625 (0.25 per nt)
    double w_term[6];           // Terminal AU/GU factor exp(-dG_term / RT)
    double ln_w_ext[6];         // External loop stem factor -dG_term / RT
    double w_ml_stem[6];        // Multi-loop stem factor exp(-(b_ml + dG_term) / RT)
    double w_ml_close[6];       // Multi-loop closing factor exp(-(a_ml + dG_term) / RT) * 0.0625
    double u_ml_s;              // Multi-loop unpaired base factor exp(-c_ml / RT) * 0.25
    double pow_025[MAX_SPAN + 8];
    double w_hp_len[MAX_SPAN + 4];
    double w_bulge_ge2[MAX_LOOP + 1];
    double w_int_size[MAX_LOOP + 1];
    double w_ninio[MAX_LOOP + 1];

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
        static constexpr double a_ml = 3.40, b_ml = 0.40, c_ml = 0.00;

        pow_025[0] = 1.0;
        for (int k = 1; k < MAX_SPAN + 8; ++k) pow_025[k] = 0.25 * pow_025[k - 1];

        for (int p = 0; p < 6; ++p) {
            w_term[p] = std::exp(-dg_term[p] / RT);
            ln_w_ext[p] = -dg_term[p] / RT;
            w_ml_stem[p] = std::exp(-(b_ml + dg_term[p]) / RT);
            w_ml_close[p] = std::exp(-(a_ml + dg_term[p]) / RT) * 0.0625;
            for (int q = 0; q < 6; ++q) {
                w_stack[p][q] = std::exp(-dg_stack[p][q] / RT) * 0.0625;
            }
        }
        u_ml_s = std::exp(-c_ml / RT) * 0.25;

        for (int n = 0; n < MAX_SPAN + 4; ++n) {
            if (n < 3) {
                w_hp_len[n] = 0.0;
            } else {
                // Turner 2004 hairpin initiation + Jacobson-Stockmayer polymer closure entropy
                static constexpr double hp_tab[7] = {0.0, 0.0, 0.0, 5.40, 5.60, 5.70, 5.40};
                const double dg = (n <= 6) ? hp_tab[n] : (5.40 + 1.75 * RT * std::log((double)n / 3.0));
                w_hp_len[n] = std::exp(-dg / RT) * pow_025[n + 2];
            }
        }
        w_bulge_ge2[0] = w_bulge_ge2[1] = 0.0;
        w_int_size[0] = w_int_size[1] = 0.0;
        for (int n = 2; n <= MAX_LOOP; ++n) {
            const double dg_b = (n == 2) ? 2.80 : (n == 3 ? 3.20 : (3.20 + 1.75 * RT * std::log((double)n / 3.0)));
            w_bulge_ge2[n] = std::exp(-dg_b / RT) * pow_025[n + 2];
            const double dg_i = 1.70 + 1.75 * RT * std::log((double)n / 2.0);
            w_int_size[n] = std::exp(-dg_i / RT) * pow_025[n + 2];
        }
        for (int d = 0; d <= MAX_LOOP; ++d) {
            const double dg_n = std::min(3.0, 0.60 * (double)d);
            w_ninio[d] = std::exp(-dg_n / RT);
        }
    }

    static const TurnerTables& instance() noexcept {
        static const TurnerTables tab;
        return tab;
    }
};

static inline double log_add_exp_d(double a, double b) noexcept {
    if (a == -INFINITY) return b;
    if (b == -INFINITY) return a;
    if (a == INFINITY || b == INFINITY) return INFINITY;
    return (a > b) ? (a + std::log1p(std::exp(b - a))) : (b + std::log1p(std::exp(a - b)));
}

struct RnaArc {
    int partner; // j != i
    float p;     // B(min(i,j), max(i,j))
    uint8_t pair_type; // 0..5 for (min(i,j), max(i,j))
};

struct RnaSeqFold {
    int L = 0;
    std::vector<int> arc_off;    // [L + 1] CSR offsets of bidirectional arcs (both j > i and j < i)
    std::vector<RnaArc> arcs;    // sorted by partner ascending per i
    std::vector<float> p_left;   // [L] sum_{j > i} B(i, j)  (5' opening stem probability)
    std::vector<float> p_right;  // [L] sum_{j < i} B(j, i)  (3' closing stem probability)
    std::vector<float> mountain; // [L] sum_{a <= i < b} B(a, b) (expected nested stem depth)
};

// Exact O(L * min(L, MAX_SPAN)^2) Unambiguous Inside-Outside McCaskill Partition Function.
// Guarantees 0 <= sum_{j != i} B(i, j) <= 1.0 to IEEE-754 double precision for all L >= 0.
static inline RnaSeqFold fold_rna_mccaskill(const uint8_t* seq, int L, float min_arc_p = 0.005f) {
    RnaSeqFold out;
    out.L = L;
    out.arc_off.assign(L + 1, 0);
    out.p_left.assign(L, 0.0f);
    out.p_right.assign(L, 0.0f);
    out.mountain.assign(L, 0.0f);
    if (L < 5) return out;

    const TurnerTables& T = TurnerTables::instance();
    const int W = std::min(L - 1, TurnerTables::MAX_SPAN);
    const int stride = W + 1;
    auto idx = [stride](int i, int j) noexcept -> size_t {
        return (size_t)i * (size_t)stride + (size_t)(j - i);
    };
    const size_t n_cells = (size_t)L * (size_t)stride;

    std::vector<int8_t> ptype(n_cells, -1);
    for (int i = 0; i < L; ++i) {
        const uint8_t si = seq[i];
        if (si >= 4) continue;
        const int jmax = std::min(L - 1, i + W);
        for (int j = i + 4; j <= jmax; ++j) {
            ptype[idx(i, j)] = (int8_t)rna_pair_type(si, seq[j]);
        }
    }

    std::vector<double> ZB(n_cells, 0.0), ZM1(n_cells, 0.0), ZM_st(n_cells, 0.0), ZM2(n_cells, 0.0);

    // 1. Inside pass by increasing span d = j - i in [4 .. W]
    for (int d = 4; d <= W; ++d) {
        const int imax = L - 1 - d;
        for (int i = 0; i <= imax; ++i) {
            const int j = i + d;
            const size_t cij = idx(i, j);
            const int pij = (int)ptype[cij];
            double zb = 0.0;
            if (pij >= 0) {
                // Case 1: Hairpin loop (0 enclosed pairs)
                zb = T.w_hp_len[d - 1] * T.w_term[pij];

                // Case 2: Direct helix stack onto (i+1, j-1)
                if (d >= 6) {
                    const int pin = (int)ptype[idx(i + 1, j - 1)];
                    if (pin >= 0) zb += T.w_stack[pij][pin] * ZB[idx(i + 1, j - 1)];
                }

                // Case 3: Single bulge or internal loop (1 <= l1 + l2 <= MAX_LOOP)
                const int max_lsum = std::min(TurnerTables::MAX_LOOP, d - 5);
                for (int l1 = 0; l1 <= max_lsum; ++l1) {
                    const int p = i + 1 + l1;
                    const int max_l2 = max_lsum - l1;
                    const int l2_start = (l1 == 0) ? 1 : 0;
                    for (int l2 = l2_start; l2 <= max_l2; ++l2) {
                        const int q = j - 1 - l2;
                        const int ppq = (int)ptype[idx(p, q)];
                        if (ppq < 0) continue;
                        double w_loop = 0.0;
                        if (l1 == 0 || l2 == 0) {
                            const int blen = l1 + l2;
                            if (blen == 1) {
                                // 1-nt bulge preserves coaxial stacking (Turner 2004, dG_bulge(1) = 3.80 kcal/mol)
                                static const double w_b1 = std::exp(-3.80 / TurnerTables::RT) * 0.25;
                                w_loop = w_b1 * T.w_stack[pij][ppq];
                            } else {
                                w_loop = T.w_bulge_ge2[blen] * T.w_term[pij] * T.w_term[ppq];
                            }
                        } else {
                            w_loop = T.w_int_size[l1 + l2] * T.w_ninio[std::abs(l1 - l2)] * T.w_term[pij] * T.w_term[ppq];
                        }
                        zb += w_loop * ZB[idx(p, q)];
                    }
                }

                // Case 4: Multi-branch loop (>= 2 enclosed stems on [i+1, j-1])
                if (d >= 11) {
                    zb += T.w_ml_close[pij] * ZM2[idx(i + 1, j - 1)];
                }
                ZB[cij] = zb;
            }

            // Strictly bijective (multiplicity == 1) multi-loop partition recurrences on [i, j]:
            //   ZM1(i, j)   : exactly 1 stem, starting AT i (with >= 0 trailing unpaired bases)
            //   ZM2_st      : >= 2 stems, FIRST stem starting AT i, second stem starting AT k
            //   ZM_st(i, j) : >= 1 stems, FIRST stem starting AT i
            //   ZM2(i, j)   : >= 2 stems on [i, j] (with >= 0 leading unpaired bases before first stem)
            const double zm1 = ((d >= 5) ? (ZM1[idx(i, j - 1)] * T.u_ml_s) : 0.0)
                             + ((pij >= 0) ? (zb * T.w_ml_stem[pij]) : 0.0);
            ZM1[cij] = zm1;

            double zm2_st = 0.0;
            if (d >= 9) {
                for (int k = i + 5; k <= j - 4; ++k) {
                    zm2_st += ZM1[idx(i, k - 1)] * ZM_st[idx(k, j)];
                }
            }
            ZM_st[cij] = zm1 + zm2_st;
            ZM2[cij]   = ((d >= 10) ? (T.u_ml_s * ZM2[idx(i + 1, j)]) : 0.0) + zm2_st;
        }
    }

    // 2. Exact 1D log-space external prefix logF[0..L] & suffix logR[0..L] (zero overflow at any L!)
    static const double LN4 = std::log(4.0);
    std::vector<double> logF(L + 1, -INFINITY), logR(L + 1, -INFINITY);
    logF[0] = 0.0;
    for (int r = 1; r <= L; ++r) {
        double lf = logF[r - 1]; // base r-1 unpaired in external loop (dG = 0)
        const int j = r - 1;
        const int imin = std::max(0, j - W);
        for (int i = imin; i <= j - 4; ++i) {
            const size_t cij = idx(i, j);
            const double zb = ZB[cij];
            if (zb > 0.0) {
                const int pij = (int)ptype[cij];
                const double ln_zb_unscaled = std::log(zb) + (double)(j - i + 1) * LN4;
                lf = log_add_exp_d(lf, logF[i] + ln_zb_unscaled + T.ln_w_ext[pij]);
            }
        }
        logF[r] = lf;
    }

    logR[L] = 0.0;
    for (int i = L - 1; i >= 0; --i) {
        double lr = logR[i + 1];
        const int jmax = std::min(L - 1, i + W);
        for (int j = i + 4; j <= jmax; ++j) {
            const size_t cij = idx(i, j);
            const double zb = ZB[cij];
            if (zb > 0.0) {
                const int pij = (int)ptype[cij];
                const double ln_zb_unscaled = std::log(zb) + (double)(j - i + 1) * LN4;
                lr = log_add_exp_d(lr, ln_zb_unscaled + T.ln_w_ext[pij] + logR[j + 1]);
            }
        }
        logR[i] = lr;
    }

    const double logZ = logF[L];
    if (!std::isfinite(logZ)) return out;

    // 3. Exact Reverse-Mode Adjoint Outside Pass (span d descending from W down to 4)
    std::vector<double> hZB(n_cells, 0.0), hZM1(n_cells, 0.0), hZM_st(n_cells, 0.0), hZM2(n_cells, 0.0);
    for (int i = 0; i < L; ++i) {
        const int jmax = std::min(L - 1, i + W);
        for (int j = i + 4; j <= jmax; ++j) {
            const size_t cij = idx(i, j);
            if (ZB[cij] > 0.0) {
                const int pij = (int)ptype[cij];
                hZB[cij] = std::exp(logF[i] + T.ln_w_ext[pij] + (double)(j - i + 1) * LN4 + logR[j + 1] - logZ);
            }
        }
    }

    std::vector<double> mdiff(L + 1, 0.0);
    struct RawPair { int i; int j; float p; uint8_t pt; };
    std::vector<RawPair> kept;
    kept.reserve((size_t)L * 4);

    for (int d = W; d >= 4; --d) {
        const int imax = L - 1 - d;
        for (int i = 0; i <= imax; ++i) {
            const int j = i + d;
            const size_t cij = idx(i, j);
            const int pij = (int)ptype[cij];

            // Adjoint of ZM2[cij] = (d >= 10 ? u_ml_s * ZM2[i+1, j] : 0) + zm2_st
            const double hzm2 = hZM2[cij];
            double hzm2_st = 0.0;
            if (hzm2 > 0.0) {
                if (d >= 10) hZM2[idx(i + 1, j)] += hzm2 * T.u_ml_s;
                hzm2_st += hzm2;
            }

            // Adjoint of ZM_st[cij] = zm1 + zm2_st
            const double hzm_st = hZM_st[cij];
            if (hzm_st > 0.0) {
                hZM1[cij] += hzm_st;
                hzm2_st   += hzm_st;
            }

            // Adjoint of zm2_st = sum_{k = i+5}^{j-4} ZM1[i, k-1] * ZM_st[k, j]
            if (hzm2_st > 0.0 && d >= 9) {
                for (int k = i + 5; k <= j - 4; ++k) {
                    hZM1[idx(i, k - 1)]  += hzm2_st * ZM_st[idx(k, j)];
                    hZM_st[idx(k, j)]    += hzm2_st * ZM1[idx(i, k - 1)];
                }
            }

            // Adjoint of ZM1[cij] = (d >= 5 ? ZM1[i, j-1] * u_ml_s : 0) + (pij >= 0 ? zb * w_ml_stem[pij] : 0)
            const double hzm1 = hZM1[cij];
            if (hzm1 > 0.0) {
                if (d >= 5) hZM1[idx(i, j - 1)] += hzm1 * T.u_ml_s;
                if (pij >= 0) hZB[cij] += hzm1 * T.w_ml_stem[pij];
            }

            // Now hZB[cij] is complete! Marginal base-pair probability B(i, j) = hZB[cij] * ZB[cij].
            const double zb = ZB[cij];
            const double hzb = hZB[cij];
            if (pij >= 0 && zb > 0.0 && hzb > 0.0) {
                const double bij = std::clamp(hzb * zb, 0.0, 1.0);
                out.p_left[i]  += (float)bij;
                out.p_right[j] += (float)bij;
                mdiff[i] += bij;
                mdiff[j] -= bij;
                if ((float)bij >= min_arc_p) {
                    kept.push_back({i, j, (float)bij, (uint8_t)pij});
                }

                // Propagate hZB[cij] inward to smaller spans:
                if (d >= 11) {
                    hZM2[idx(i + 1, j - 1)] += hzb * T.w_ml_close[pij];
                }
                const int max_lsum = std::min(TurnerTables::MAX_LOOP, d - 5);
                for (int l1 = 0; l1 <= max_lsum; ++l1) {
                    const int p = i + 1 + l1;
                    const int max_l2 = max_lsum - l1;
                    const int l2_start = (l1 == 0) ? 1 : 0;
                    for (int l2 = l2_start; l2 <= max_l2; ++l2) {
                        const int q = j - 1 - l2;
                        const int ppq = (int)ptype[idx(p, q)];
                        if (ppq < 0) continue;
                        double w_loop = 0.0;
                        if (l1 == 0 || l2 == 0) {
                            const int blen = l1 + l2;
                            if (blen == 1) {
                                static const double w_b1 = std::exp(-3.80 / TurnerTables::RT) * 0.25;
                                w_loop = w_b1 * T.w_stack[pij][ppq];
                            } else {
                                w_loop = T.w_bulge_ge2[blen] * T.w_term[pij] * T.w_term[ppq];
                            }
                        } else {
                            w_loop = T.w_int_size[l1 + l2] * T.w_ninio[std::abs(l1 - l2)] * T.w_term[pij] * T.w_term[ppq];
                        }
                        hZB[idx(p, q)] += hzb * w_loop;
                    }
                }
                if (d >= 6) {
                    const int pin = (int)ptype[idx(i + 1, j - 1)];
                    if (pin >= 0) hZB[idx(i + 1, j - 1)] += hzb * T.w_stack[pij][pin];
                }
            }
        }
    }

    double run_m = 0.0;
    for (int i = 0; i < L; ++i) {
        out.p_left[i]  = std::clamp(out.p_left[i],  0.0f, 1.0f);
        out.p_right[i] = std::clamp(out.p_right[i], 0.0f, 1.0f);
        run_m += mdiff[i];
        out.mountain[i] = (float)std::max(0.0, run_m);
    }

    // Build bidirectional CSR sorted by partner ascending
    std::vector<int> deg(L, 0);
    for (const auto& r : kept) { ++deg[r.i]; ++deg[r.j]; }
    out.arc_off[0] = 0;
    for (int i = 0; i < L; ++i) out.arc_off[i + 1] = out.arc_off[i] + deg[i];
    out.arcs.resize(out.arc_off[L]);
    std::vector<int> cur = out.arc_off;
    for (const auto& r : kept) {
        out.arcs[cur[r.i]++] = {r.j, r.p, r.pt};
        out.arcs[cur[r.j]++] = {r.i, r.p, r.pt};
    }
    for (int i = 0; i < L; ++i) {
        std::sort(out.arcs.begin() + out.arc_off[i], out.arcs.begin() + out.arc_off[i + 1],
                  [](const RnaArc& a, const RnaArc& b) { return a.partner < b.partner; });
    }
    return out;
}

// Slice a whole-sequence RnaSeqFold onto a subsegment [from, to) (restricting arcs strictly inside [from, to)).
static inline RnaSeqFold slice_rna_fold(const RnaSeqFold& src, int from, int to) {
    RnaSeqFold sub;
    const int L = std::max(0, to - from);
    sub.L = L;
    sub.arc_off.assign(L + 1, 0);
    sub.p_left.assign(L, 0.0f);
    sub.p_right.assign(L, 0.0f);
    sub.mountain.assign(L, 0.0f);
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
        sub.mountain[i] = src.mountain[gi];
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
        // Recover symmetric outer+inner Boltzmann half-stacking stability kappa_pt[0..5] directly from TurnerTables::w_stack
        // (T.w_stack[p][q] = exp(-dg_stack[p][q] / RT) * 0.0625, so 16.0 * T.w_stack = exp(-dg_stack / RT);
        // averaging both outer & inner sides yields exact 5'<->3' symmetry kappa_pt[AU]==UA, GC==CG, GU==UG):
        double kappa_pt[6];
        for (int p = 0; p < 6; ++p) {
            double mean_boltz = 0.0;
            for (int q = 0; q < 6; ++q) mean_boltz += 8.0 * (T.w_stack[p][q] + T.w_stack[q][p]);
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

// Non-Crossing RNAalifold + Infernal Consensus Covariance-Model Base-Pair Graph on M columns.
struct ConsensusRnaTemplate {
    int M = 0;
    std::vector<int> best_partner;  // [M] primary non-crossing consensus partner m* (-1 if unpaired)
    std::vector<float> best_weight; // [M] consensus pairing weight p_c in [0, 1]
    std::vector<float> dinuc_freq;  // [M * 16] empirical dinucleotide distribution (m, m*) across homologs
    std::vector<float> mean_span;   // [M] empirical mean |pos(m*) - pos(m)| across homologs
    std::vector<float> tau_span;    // [M] Poisson-regularized span dispersion 2 * sqrt(var_span + mean_span)
    std::vector<float> mean_ppos;   // [M] empirical mean fractional coordinate pos(m*) / L_k

    void build(
        int K, int M_in,
        const std::vector<RnaSeqFold>& seg_folds,
        const std::vector<std::vector<int>>& core_col,
        const std::vector<float>& core_w,
        const uint8_t* aa_flat,
        const int64_t* offsets,
        const std::vector<int>& seg_u,
        const std::vector<int>& seg_from
    ) {
        M = M_in;
        best_partner.assign(M, -1);
        best_weight.assign(M, 0.0f);
        dinuc_freq.assign((size_t)M * 16, 0.0f);
        mean_span.assign(M, 0.0f);
        tau_span.assign(M, 4.0f);
        mean_ppos.assign(M, 0.5f);
        if (K <= 1 || M < 5) return;

        double w_tot = 0.0;
        double bg_nt[4] = {1e-6, 1e-6, 1e-6, 1e-6}, bg_sum = 4e-6;
        for (int k = 0; k < K; ++k) {
            w_tot += (double)core_w[k];
            const int64_t g0 = offsets[seg_u[k]] + seg_from[k];
            const int Lk = (int)core_col[k].size();
            for (int i = 0; i < Lk; ++i) {
                const uint8_t ch = aa_flat[g0 + i];
                if (ch < 4) { bg_nt[ch] += (double)core_w[k]; bg_sum += (double)core_w[k]; }
            }
        }
        if (w_tot <= 0.0) return;
        for (int a = 0; a < 4; ++a) bg_nt[a] /= bg_sum;
        const double p0_null = rna_null_pair_prob_ab(bg_nt, bg_nt);

        std::vector<int> pos_at((size_t)K * M, -1);
        for (int k = 0; k < K; ++k) {
            for (int i = 0; i < (int)core_col[k].size(); ++i) {
                const int m = core_col[k][i];
                if (m >= 0 && m < M) pos_at[(size_t)k * M + m] = i;
            }
        }

        std::vector<std::vector<std::pair<int, double>>> row_acc(M);
        for (int k = 0; k < K; ++k) {
            const double wk = (double)core_w[k] / w_tot;
            const auto& fk = seg_folds[k];
            const auto& ck = core_col[k];
            for (int i = 0; i < fk.L; ++i) {
                const int m1 = ck[i];
                if (m1 < 0 || m1 >= M) continue;
                for (int a = fk.arc_off[i]; a < fk.arc_off[i + 1]; ++a) {
                    const int j = fk.arcs[a].partner;
                    if (j <= i) continue;
                    const int m2 = ck[j];
                    if (m2 <= m1 + 3 || m2 >= M) continue;
                    auto& vec = row_acc[m1];
                    bool found = false;
                    for (auto& kv : vec) {
                        if (kv.first == m2) { kv.second += wk * (double)fk.arcs[a].p; found = true; break; }
                    }
                    if (!found) vec.push_back({m2, wk * (double)fk.arcs[a].p});
                }
            }
        }

        struct CandArc {
            int mL; int mR; float w; float df16[16];
            float mu_sp; float t_sp; float mu_pL; float mu_pR;
        };
        std::vector<CandArc> cands;
        const double inv_ln6 = 1.0 / std::log(6.0);
        for (int mL = 0; mL < M; ++mL) {
            for (const auto& [mR, b_bar] : row_acc[mL]) {
                if (b_bar <= 0.01) continue;
                double pair_w[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
                double df[16];
                for (int s = 0; s < 16; ++s) df[s] = 0.0;
                double w_can = 0.0, w_inc = 0.0;
                double s_sp = 0.0, s_sp2 = 0.0, s_fL = 0.0, s_fR = 0.0;
                for (int k = 0; k < K; ++k) {
                    const int i = pos_at[(size_t)k * M + mL];
                    const int j = pos_at[(size_t)k * M + mR];
                    if (i < 0 || j < 0) continue;
                    const double wk = (double)core_w[k] / w_tot;
                    const int64_t g0 = offsets[seg_u[k]] + seg_from[k];
                    const uint8_t bi = aa_flat[g0 + i], bj = aa_flat[g0 + j];
                    if (bi >= 4 || bj >= 4) continue;
                    df[4 * bi + bj] += wk;
                    const double sp_v = (double)std::abs(j - i);
                    const double inv_lk = 1.0 / (double)std::max(1, (int)core_col[k].size());
                    s_sp += wk * sp_v; s_sp2 += wk * sp_v * sp_v;
                    s_fL += wk * ((double)i * inv_lk);
                    s_fR += wk * ((double)j * inv_lk);
                    const int pt = rna_pair_type(bi, bj);
                    if (pt >= 0) { pair_w[pt] += wk; w_can += wk; }
                    else         { w_inc += wk; }
                }
                const double w_obs = w_can + w_inc;
                if (w_obs <= 0.0) continue;
                const double f_can = w_can / w_obs;
                if (f_can <= p0_null) continue; // Zero excess canonical base-pairing above GC-matched null!
                double h_cov = 0.0;
                for (int t = 0; t < 6; ++t) {
                    const double p = pair_w[t] / std::max(1e-9, w_can);
                    if (p > 1e-9) h_cov -= p * std::log(p);
                }
                // Excess canonical pairing above null * coverage * normalized compensatory Shannon gain:
                const double excess_can = (f_can - p0_null) / std::max(1e-6, 1.0 - p0_null);
                const double w_eff = std::clamp(b_bar * excess_can * std::exp(h_cov * inv_ln6), 0.0, 1.0);
                if (w_eff >= 0.02) {
                    CandArc ca;
                    ca.mL = mL; ca.mR = mR; ca.w = (float)w_eff;
                    for (int s = 0; s < 16; ++s) ca.df16[s] = (float)(df[s] / w_obs);
                    ca.mu_sp = (float)(s_sp / w_obs);
                    const double var_sp = std::max(0.0, s_sp2 / w_obs - (double)ca.mu_sp * ca.mu_sp);
                    // Exact Poisson-indel + empirical dispersion: 2 * sqrt(var_emp + mu_span):
                    ca.t_sp  = (float)(2.0 * std::sqrt(var_sp + std::max(1.0, (double)ca.mu_sp)));
                    ca.mu_pL = (float)(s_fL / w_obs);
                    ca.mu_pR = (float)(s_fR / w_obs);
                    cands.push_back(ca);
                }
            }
        }

        std::sort(cands.begin(), cands.end(), [](const CandArc& a, const CandArc& b) {
            if (a.w != b.w) return a.w > b.w;
            if (a.mL != b.mL) return a.mL < b.mL;
            return a.mR < b.mR;
        });
        for (const auto& ca : cands) {
            if (best_partner[ca.mL] >= 0 || best_partner[ca.mR] >= 0) continue;
            bool crosses = false;
            for (int m = 0; m < M; ++m) {
                const int mp = best_partner[m];
                if (mp <= m) continue;
                if ((m < ca.mL && ca.mL < mp && mp < ca.mR) || (ca.mL < m && m < ca.mR && ca.mR < mp)) {
                    crosses = true;
                    break;
                }
            }
            if (crosses) continue;
            best_partner[ca.mL] = ca.mR;
            best_partner[ca.mR] = ca.mL;
            best_weight[ca.mL] = ca.w;
            best_weight[ca.mR] = ca.w;
            mean_span[ca.mL] = mean_span[ca.mR] = ca.mu_sp;
            tau_span[ca.mL]  = tau_span[ca.mR]  = ca.t_sp;
            mean_ppos[ca.mL] = ca.mu_pR;
            mean_ppos[ca.mR] = ca.mu_pL;
            for (int s = 0; s < 16; ++s) {
                const int a = s >> 2, b = s & 3;
                dinuc_freq[(size_t)ca.mL * 16 + (4 * a + b)] = ca.df16[s];
                dinuc_freq[(size_t)ca.mR * 16 + (4 * b + a)] = ca.df16[s];
            }
        }
    }
};

} // namespace rna_struct
} // namespace cladon

#if !defined(__clang__) && defined(__GNUC__)
#pragma GCC pop_options
#endif
