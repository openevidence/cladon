#pragma once
// =================================================================================================
// RNA covariance alignment for sequences of any length: base-pair matching between two sequences (PMcomp), covariance-model
// templates built from an alignment (16-state helix CTMC), and the consensus secondary structure.
//
// Every dynamic program runs on the 64 x 64 tile engine inside windows that follow the current alignment and widen until no
// posterior mass touches their border, so time and memory grow with L, not with L^2, and nothing is skipped above a size.
// =================================================================================================
#include "cladon_rna_structure.hpp"
#include "cladon_tile_engine.hpp"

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
namespace rna_struct {

// Largest posterior mass that may run through the border of an alignment window before the window is doubled (the tolerance of the
// adaptive band in cladon_msa_core.hpp), and the first margin around the current path, in blocks of 64.
static constexpr double BORDER_MASS = 1e-3;
static constexpr int FIRST_MARGIN = 4;

struct AlignWork {
    tiles::Work tile;
    std::vector<float> acc;
    std::vector<int> touched;
};

// Runs solve(windows) -> border mass, doubling the margin around the path until the border is clean or the windows are the full matrix.
template<class Solve> static inline void solve_in_windows(const tiles::Path& path, int& margin, Solve&& solve) {
    while (solve(path.windows(margin)) > BORDER_MASS) margin *= 2;
}

// exp(w log M[a][b_j]) for every base a and position j of one sequence; 1 where a or b_j is unknown.
struct BaseRows {
    int L = 0;
    std::vector<float> v;
    void init(const uint8_t* b, int len, const float* log_M, float w, bool by_column) {
        L = len;
        v.assign((size_t)5 * L, 1.0f);
        float e[4][4];
        for (int a = 0; a < 4; ++a) for (int c = 0; c < 4; ++c) e[a][c] = std::exp(w * (by_column ? log_M[c * 4 + a] : log_M[a * 4 + c]));
        for (int a = 0; a < 4; ++a) for (int j = 0; j < L; ++j) if (b[j] < 4) v[(size_t)a * L + j] = e[a][b[j]];
    }
    const float* row(uint8_t a) const { return v.data() + (size_t)std::min<int>(a, 4) * L; }
};

// Posterior of two sequences under sequence + base-pair log-odds (PMcomp): cell (i, j) gains
//   log(1 / p_null) * sum_{i', j'} B_x(i, i') Q(i', j') B_y(j, j'),   i' and j' on the same side of i and j,
// where Q is the current posterior. Near and far substitution scales are mixed by their evidence. Returns false, and leaves Q alone,
// when the two structures share no pair.
static inline bool pair_match_posterior(
    const uint8_t* x, const uint8_t* y, const RnaSeqFold& fx, const RnaSeqFold& fy, const float* log_M_near, const float* log_M_far, float w_seq, float l_pair,
    const pairs::Gaps& gaps, pairs::Sparse& Q, AlignWork& w
) {
    const int Lx = Q.rows, Ly = Q.cols;
    const bool turn = Lx < Ly; // rows are the longer sequence, so that exchanging x and y gives the same bits
    struct Gain { int row, col; float f; };
    std::vector<Gain> gain;
    w.acc.assign(Ly, 0.0f);
    for (int i = 0; i < Lx; ++i) {
        if (fx.p_left[i] + fx.p_right[i] < 0.01f) continue;
        w.touched.clear();
        for (int a = fx.arc_off[i]; a < fx.arc_off[i + 1]; ++a) {
            const int ip = fx.arcs[a].partner;
            for (int q = Q.start[ip]; q < Q.start[ip + 1]; ++q) {
                const int jp = Q.col[q];
                const float bp = fx.arcs[a].p * Q.p[q];
                if (bp < 1e-4f) continue;
                for (int c = fy.arc_off[jp]; c < fy.arc_off[jp + 1]; ++c) {
                    const int j = fy.arcs[c].partner;
                    if ((jp > j) != (ip > i) || fy.p_left[j] + fy.p_right[j] < 0.01f) continue;
                    if (w.acc[j] == 0.0f) w.touched.push_back(j);
                    w.acc[j] += bp * fy.arcs[c].p * l_pair;
                }
            }
        }
        for (int j : w.touched) { gain.push_back(turn ? Gain{j, i, std::exp(w.acc[j])} : Gain{i, j, std::exp(w.acc[j])}); w.acc[j] = 0.0f; }
    }
    if (gain.empty()) return false;
    std::sort(gain.begin(), gain.end(), [](const Gain& a, const Gain& b) { return (a.row != b.row) ? (a.row < b.row) : (a.col < b.col); });

    const int A = std::max(Lx, Ly), B = std::min(Lx, Ly);
    const uint8_t *const ra = turn ? y : x, *const rb = turn ? x : y;
    std::vector<int> at(A + 1, 0);
    for (const Gain& g : gain) ++at[g.row + 1];
    for (int i = 0; i < A; ++i) at[i + 1] += at[i];
    tiles::Path path(A, B);
    for (int i = 0; i < Lx; ++i) for (int q = Q.start[i]; q < Q.start[i + 1]; ++q) path.add(turn ? Q.col[q] : i, turn ? i : Q.col[q]);

    pairs::Sparse sp[2];
    int margin = FIRST_MARGIN;
    for (int sc = 0; sc < 2; ++sc) {
        BaseRows base;
        base.init(rb, B, sc == 0 ? log_M_near : log_M_far, w_seq, turn);
        auto emit = [&](int i0, int bh, int j0, int n, float* out, size_t wide) {
            for (int r = 0; r < bh; ++r) {
                float* const row = out + (size_t)r * wide;
                std::memcpy(row, base.row(ra[i0 + r]) + j0, (size_t)n * sizeof(float));
                const Gain *g = gain.data() + at[i0 + r], *const ge = gain.data() + at[i0 + r + 1];
                g = std::lower_bound(g, ge, j0, [](const Gain& a, int j) { return a.col < j; });
                for (; g < ge && g->col < j0 + n; ++g) row[g->col - j0] *= g->f;
            }
        };
        solve_in_windows(path, margin, [&](const tiles::Windows& win) { return tiles::sum_pair(A, B, emit, gaps, win, 5e-4f, sp[sc], w.tile); });
    }
    const bool e0 = sp[0].col.empty() || !std::isfinite(sp[0].log_z);
    const bool e1 = sp[1].col.empty() || !std::isfinite(sp[1].log_z);
    if (e0 && e1) return false;
    pairs::Sparse mix;
    if (e0) {
        mix = std::move(sp[1]);
    } else if (e1) {
        mix = std::move(sp[0]);
    } else {
        const double df = std::clamp(sp[0].log_z - sp[1].log_z, -16.0, 16.0);
        const float w0 = (float)(1.0 / (1.0 + std::exp(-df)));
        mix = pairs::mix_sparse(sp[0], sp[1], w0, 5e-4f);
    }
    if (turn) pairs::transpose_sparse_inplace(mix, Q); else Q = std::move(mix);
    return true;
}

// Set of nested (non-crossing) pairs over M columns with O(log M) crossing queries: a pair (l, r) crosses the set exactly when a column
// strictly between l and r has its partner outside [l, r].
struct NestedPairs {
    int n = 1;
    std::vector<int> partner, lo, hi; // lo / hi: smallest / largest partner under each node of the tree
    explicit NestedPairs(int M) : partner(M, -1) {
        while (n < M) n *= 2;
        lo.assign((size_t)2 * n, std::numeric_limits<int>::max());
        hi.assign((size_t)2 * n, -1);
    }
    bool fits(int l, int r) const {
        if (partner[l] >= 0 || partner[r] >= 0) return false;
        for (int a = l + 1 + n, b = r + n; a < b; a >>= 1, b >>= 1) {
            if (a & 1) { if (lo[a] < l || hi[a] > r) return false; ++a; }
            if (b & 1) { --b; if (lo[b] < l || hi[b] > r) return false; }
        }
        return true;
    }
    void add(int l, int r) {
        partner[l] = r; partner[r] = l;
        for (auto [c, p] : {std::pair<int, int>{l, r}, std::pair<int, int>{r, l}}) for (int k = c + n; k > 0; k >>= 1) { lo[k] = std::min(lo[k], p); hi[k] = std::max(hi[k], p); }
    }
};

// Consensus base pairs of a covariance-model template with M columns.
struct ConsensusRnaTemplate {
    int M = 0;
    std::vector<int> best_partner;  // [M] nested consensus partner (-1 if unpaired)
    std::vector<float> best_weight; // [M] consensus pairing weight in [0, 1]
    std::vector<float> dinuc_freq;  // [M * 16] distribution of the bases (column, partner) over the family
    std::vector<float> mean_span;   // [M] mean |pos(partner) - pos(column)|
    std::vector<float> tau_span;    // [M] span dispersion 2 * sqrt(var_span + mean_span)
    std::vector<float> mean_ppos;   // [M] mean fractional coordinate pos(partner) / L
    bool any() const { for (int p : best_partner) if (p >= 0) return true; return false; }
    // The same template on a subset of its columns (`kept` ascending, `index` its inverse) that holds every paired column.
    ConsensusRnaTemplate on_columns(const std::vector<int>& kept, const std::vector<int>& index) const {
        ConsensusRnaTemplate t;
        t.M = (int)kept.size();
        for (int m : kept) {
            const int p = best_partner[m] >= 0 ? index[best_partner[m]] : -1;
            t.best_partner.push_back(p);
            t.best_weight.push_back(best_weight[m]);
            t.dinuc_freq.insert(t.dinuc_freq.end(), dinuc_freq.begin() + (std::ptrdiff_t)m * 16, dinuc_freq.begin() + (std::ptrdiff_t)m * 16 + 16);
            t.mean_span.push_back(mean_span[m]);
            t.tau_span.push_back(tau_span[m]);
            t.mean_ppos.push_back(mean_ppos[m]);
        }
        return t;
    }
};

struct FamilyMember {
    const uint8_t* seq;
    int L;
    const RnaSeqFold* fold;
    const int* col; // [L] alignment column or -1
    double w;
};

// Nested base pairs of an alignment, and the probability that a column pairs with its partner.
struct ConsensusStructure {
    std::vector<int> partner; // [M], -1 if unpaired
    std::vector<float> prob;  // [M]
    double expected_f1 = 0.0;
};

// Base-pair evidence of an alignment: for every pair of columns that some fold supports, sums over the sequences, so that a template
// can also be built with any one sequence left out. Large families are summed in a fixed number of parts, whatever the thread count.
struct FamilyPairs {
    static constexpr double MIN_MEAN = 0.01; // mean pair probability below which a column pair is not evaluated
    struct Sum { double b = 0.0, b2 = 0.0, f[16] = {}, span = 0.0, span2 = 0.0, pos_l = 0.0, pos_r = 0.0; };
    struct Pair { int l, r; double b; };

    int K = 0, M = 0;
    std::vector<FamilyMember> who;
    std::vector<Pair> pairs; // candidates in ascending (l, r)
    std::vector<int> row_at; // [M + 1] candidates by left column
    std::vector<Sum> sums;
    double w_all = 0.0, w2_all = 0.0, base_w[4] = {0.0, 0.0, 0.0, 0.0};

    FamilyPairs(std::vector<FamilyMember> members, int columns) : K((int)members.size()), M(columns), who(std::move(members)) {
        double w_top = 0.0;
        for (const FamilyMember& f : who) {
            w_all += f.w; w2_all += f.w * f.w; w_top = std::max(w_top, f.w);
            for (int i = 0; i < f.L; ++i) if (f.seq[i] < 4) base_w[f.seq[i]] += f.w;
        }
        const int parts = (K < 64) ? 1 : 16;
        std::vector<std::vector<Pair>> found(parts);
#ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic, 1) if (parts > 1 && !omp_in_parallel())
#endif
        for (int p = 0; p < parts; ++p) found[p] = collect((int)((int64_t)K * p / parts), (int)((int64_t)K * (p + 1) / parts));
        for (int p = 1; p < parts; ++p) merge(found[0], found[p]);
        const double least = MIN_MEAN * (w_all - (K > 1 ? w_top : 0.0)); // a pair below cannot reach MIN_MEAN whichever sequence is left out
        for (const Pair& p : found[0]) if (p.b > least) pairs.push_back(p);
        row_at.assign(std::max(0, M) + 1, 0);
        for (const Pair& p : pairs) ++row_at[p.l + 1];
        for (int m = 0; m < M; ++m) row_at[m + 1] += row_at[m];

        std::vector<std::vector<Sum>> part(parts);
#ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic, 1) if (parts > 1 && !omp_in_parallel())
#endif
        for (int p = 0; p < parts; ++p) {
            part[p].resize(pairs.size());
            std::vector<int> pos(M);
            for (int k = (int)((int64_t)K * p / parts); k < (int)((int64_t)K * (p + 1) / parts); ++k) add(who[k], pos, part[p]);
        }
        sums = std::move(part[0]);
        for (int p = 1; p < parts; ++p) for (size_t c = 0; c < sums.size(); ++c) {
            Sum &a = sums[c]; const Sum& b = part[p][c];
            a.b += b.b; a.b2 += b.b2; a.span += b.span; a.span2 += b.span2; a.pos_l += b.pos_l; a.pos_r += b.pos_r;
            for (int s = 0; s < 16; ++s) a.f[s] += b.f[s];
        }
    }

    // Nested consensus pairs of all sequences but `skip` (-1: of all), greedily by weight.
    ConsensusRnaTemplate choose(int skip) const {
        ConsensusRnaTemplate t;
        t.M = M;
        t.best_partner.assign(M, -1);
        t.best_weight.assign(M, 0.0f);
        t.dinuc_freq.assign((size_t)M * 16, 0.0f);
        t.mean_span.assign(M, 0.0f);
        t.tau_span.assign(M, 4.0f);
        t.mean_ppos.assign(M, 0.5f);
        if (K - (skip >= 0 ? 1 : 0) <= 1 || M < 5) return t;
        std::vector<Sum> own;
        if (skip >= 0) { own.resize(pairs.size()); std::vector<int> pos(M); add(who[skip], pos, own); }
        NestedPairs set(M);
        for (const Scored& q : scored(skip, own)) {
            if (q.w < 0.02) break;
            const int l = pairs[q.c].l, r = pairs[q.c].r;
            if (!set.fits(l, r)) continue;
            set.add(l, r);
            Sum s = sums[q.c];
            if (skip >= 0) take(s, own[q.c]);
            double obs = 0.0;
            for (double f : s.f) obs += f;
            const double span = s.span / obs;
            t.best_partner[l] = r; t.best_partner[r] = l;
            t.best_weight[l] = t.best_weight[r] = (float)q.w;
            t.mean_span[l] = t.mean_span[r] = (float)span;
            t.tau_span[l] = t.tau_span[r] = (float)(2.0 * std::sqrt(std::max(0.0, s.span2 / obs - span * span) + std::max(1.0, span)));
            t.mean_ppos[l] = (float)(s.pos_r / obs); t.mean_ppos[r] = (float)(s.pos_l / obs);
            for (int x = 0; x < 16; ++x) { t.dinuc_freq[(size_t)l * 16 + x] = (float)(s.f[x] / obs); t.dinuc_freq[(size_t)r * 16 + 4 * (x & 3) + (x >> 2)] = (float)(s.f[x] / obs); }
        }
        return t;
    }

    // The nested structure with the largest expected F1 score, 2 E[true pairs called] / (E[true pairs] + pairs called). Taken in order of
    // probability, a pair raises it exactly while its probability exceeds half the value reached, so there is no threshold to set.
    ConsensusStructure structure() const {
        ConsensusStructure t;
        t.partner.assign(M, -1);
        t.prob.assign(M, 0.0f);
        if (M < 5) return t;
        std::vector<Scored> all = scored(-1, {});
        const double w_cross = w_all * w_all - w2_all;
        if (K >= 2 && w_cross > 1e-12) {
            // Exact independent-sequence null calibration via unbiased cross-sequence co-pairing:
            // For independent/row-shuffled sequences of length M with mean pairing mass B_bar = sum(s.b)/w_all,
            // expected cross-sequence overlap across all valid slots n_slots = (M-4)*(M-3)/2 is E_null = B_bar^2 / n_slots <= 0.5.
            double b_bar = 0.0, s_cross = 0.0;
            for (const Sum& s : sums) b_bar += s.b / w_all;
            const double n_slots = std::max(1.0, 0.5 * (double)(M - 4) * (double)(M - 3));
            const double e_null = (b_bar * b_bar) / n_slots;
            const double k_eff = (w_all * w_all) / std::max(1e-12, w2_all);
            const double bg_sum = std::max(1e-9, base_w[0] + base_w[1] + base_w[2] + base_w[3]);
            const double bg[4] = {base_w[0] / bg_sum, base_w[1] / bg_sum, base_w[2] / bg_sum, base_w[3] / bg_sum};
            const double p_null = rna_null_pair_prob_ab(bg, bg);

            std::vector<Scored> cal;
            cal.reserve(all.size());
            for (const Scored& q : all) {
                const Sum& s = sums[q.c];
                const double cross = std::max(0.0, (s.b * s.b - s.b2) / w_cross);
                if (!(cross > 0.0)) continue;
                s_cross += cross;
                // One-sided binomial excess over independent-column canonical rate p_null (scaled by k_eff):
                double obs = 0.0, can = 0.0;
                for (int x = 0; x < 16; ++x) {
                    obs += s.f[x];
                    if (rna_pair_type((uint8_t)(x >> 2), (uint8_t)(x & 3)) >= 0) can += s.f[x];
                }
                const double n_obs = (w_all > 0.0) ? (obs / w_all) * k_eff : 0.0;
                const double p_hat = (obs > 0.0) ? (can / obs) : 0.0;
                // Per-pair cross-sequence posterior: geometric mean co-pairing shrunk by chance slot density.
                const double p_slot = std::sqrt(e_null / n_slots);
                const double p_co = std::max(0.0, std::sqrt(cross) - p_slot) / std::max(1e-6, 1.0 - p_slot);
                // When k_eff >= 3, also discount chance canonical fluctuations via empirical Bayes shrinkage over sqrt(p_null*(1-p_null)/n_obs):
                const double se_can = std::sqrt(p_null * (1.0 - p_null) / std::max(1.0, n_obs));
                const double z_can = (p_hat - p_null) / std::max(1e-6, se_can);
                const double can_conf = (k_eff >= 3.0) ? (1.0 / (1.0 + std::exp(-(z_can - 2.0)))) : 1.0;
                const double pw = std::min(q.w, p_co * can_conf);
                if (pw > 0.0) cal.push_back({q.c, pw});
            }
            // Family-level structural conservation check against independent-folding null:
            // Two independent folds overlap by E_null <= 0.5 with Poisson SD ~ sqrt(2 * max(0.5, E_null) / (k_eff*(k_eff-1))).
            // Require family-wide cross-sequence co-pairing to exceed independent-sequence null by >= 4 SD (and > 1.5x E_null).
            const double null_sd = std::sqrt(2.0 * std::max(0.5, e_null) / std::max(1.0, k_eff * (k_eff - 1.0)));
            const double null_gate = std::max(1.5 * e_null, e_null + 4.0 * null_sd);
            if (s_cross <= null_gate) return t;
            all = std::move(cal);
            std::sort(all.begin(), all.end(), [](const Scored& a, const Scored& b) { return (a.w != b.w) ? (a.w > b.w) : (a.c < b.c); });
        }
        double expected = 0.0, hit = 0.0;
        for (const Scored& q : all) expected += q.w;
        if (!(expected > 0.0)) return t;
        NestedPairs set(M);
        int called = 0;
        for (const Scored& q : all) {
            if (q.w <= 0.5 * std::max(t.expected_f1, (K >= 2 ? 0.5 : 0.0))) break;
            const int l = pairs[q.c].l, r = pairs[q.c].r;
            if (!set.fits(l, r)) continue;
            set.add(l, r);
            hit += q.w; ++called;
            t.expected_f1 = 2.0 * hit / (expected + (double)called);
            t.partner[l] = r; t.partner[r] = l;
            t.prob[l] = t.prob[r] = (float)q.w;
        }
        return t;
    }

    // What all sequences but k say about the base pairs of sequence k. A column pair that carries weight w among them is w / chance times as
    // likely as a random one, chance = (mean pairing of a column) / (number of columns). `shared` and `asked` add up how much of what the
    // others pair is also paired in k: their ratio over the family is the agreement that PairPrior needs.
    PairPrior prior(int k, double& shared, double& asked) const {
        const FamilyMember& f = who[k];
        PairPrior h;
        h.at.assign(f.L + 1, 0);
        std::vector<Sum> own(pairs.size());
        std::vector<int> pos(M);
        add(f, pos, own);
        const std::vector<Scored> all = scored(k, own);
        double total = 0.0;
        for (const Scored& q : all) total += 2.0 * q.w;
        if (!(total > 0.0)) return h;
        const double chance = total / ((double)M * (double)M);
        std::vector<std::pair<std::pair<int, int>, float>> list;
        double same = 0.0, seen = 0.0;
        for (const Scored& q : all) {
            asked += f.w * q.w;
            shared += q.w * own[q.c].b;
            const int i = pos[pairs[q.c].l], j = pos[pairs[q.c].r];
            if (i >= 0 && j >= 0 && f.seq[i] < 4 && f.seq[j] < 4) {
                Sum s = sums[q.c];
                take(s, own[q.c]);
                double obs = 0.0;
                for (double v : s.f) obs += v;
                if (obs > 0.0) { same += q.w * s.f[4 * f.seq[i] + f.seq[j]] / obs; seen += q.w; }
            }
            if (i >= 0 && j >= 0 && q.w > chance) list.push_back({{j, i}, (float)(q.w / chance)});
        }
        std::sort(list.begin(), list.end());
        for (const auto& [ji, r] : list) { ++h.at[ji.first + 1]; h.i.push_back(ji.second); h.ratio.push_back(r); }
        for (int j = 0; j < f.L; ++j) h.at[j + 1] += h.at[j];
        h.fresh = (float)(1.0 - ((seen > 0.0) ? same / seen : 0.0));
        return h;
    }

private:
    struct Scored { int c; double w; };

    // Weight of every column pair: mean pair probability * excess of canonical bases over chance * exp(entropy of the pair types / log 6).
    std::vector<Scored> scored(int skip, const std::vector<Sum>& own) const {
        double w = w_all, bg[4], bg_sum = 0.0;
        for (int a = 0; a < 4; ++a) bg[a] = base_w[a] + 1e-6;
        if (skip >= 0) {
            const FamilyMember& f = who[skip];
            w -= f.w;
            for (int i = 0; i < f.L; ++i) if (f.seq[i] < 4) bg[f.seq[i]] -= f.w;
        }
        for (double& b : bg) { b = std::max(b, 1e-6); bg_sum += b; }
        for (double& b : bg) b /= bg_sum;
        std::vector<Scored> out;
        if (!(w > 0.0)) return out;
        const double p_null = rna_null_pair_prob_ab(bg, bg), inv_ln6 = 1.0 / std::log(6.0);
        for (size_t c = 0; c < pairs.size(); ++c) {
            Sum s = sums[c];
            if (skip >= 0) take(s, own[c]);
            if (s.b <= MIN_MEAN * w) continue;
            double obs = 0.0, can = 0.0, type[6] = {}, h = 0.0;
            for (int x = 0; x < 16; ++x) {
                obs += s.f[x];
                const int pt = rna_pair_type((uint8_t)(x >> 2), (uint8_t)(x & 3));
                if (pt >= 0) { type[pt] = s.f[x]; can += s.f[x]; }
            }
            if (obs <= 0.0 || can / obs <= p_null) continue;
            for (double p : type) if (p > 1e-9 * can) h -= (p / can) * std::log(p / can);
            const double excess = (can / obs - p_null) / std::max(1e-6, 1.0 - p_null);
            const double cov_boost = 1.0 + excess * (std::exp(h * inv_ln6) - 1.0);
            out.push_back({(int)c, std::clamp((s.b / w) * excess * cov_boost, 0.0, 1.0)});
        }
        std::sort(out.begin(), out.end(), [](const Scored& a, const Scored& b) { return (a.w != b.w) ? (a.w > b.w) : (a.c < b.c); });
        return out;
    }

    // Leaves one sequence out; what is left of a sum that was all its own is rounding noise.
    static void take(Sum& s, const Sum& o) {
        auto minus = [](double& a, double b) { const double d = a - b; a = (d > 1e-9 * a) ? d : 0.0; };
        minus(s.b, o.b); minus(s.b2, o.b2); minus(s.span, o.span); minus(s.span2, o.span2); minus(s.pos_l, o.pos_l); minus(s.pos_r, o.pos_r);
        for (int x = 0; x < 16; ++x) minus(s.f[x], o.f[x]);
    }

    static void merge(std::vector<Pair>& a, const std::vector<Pair>& b) {
        std::vector<Pair> m;
        m.reserve(a.size() + b.size());
        for (size_t i = 0, j = 0; i < a.size() || j < b.size();) {
            const bool ai = i < a.size(), bj = j < b.size();
            if (ai && bj && a[i].l == b[j].l && a[i].r == b[j].r) { m.push_back({a[i].l, a[i].r, a[i].b + b[j].b}); ++i; ++j; }
            else if (!bj || (ai && (a[i].l != b[j].l ? a[i].l < b[j].l : a[i].r < b[j].r))) m.push_back(a[i++]);
            else m.push_back(b[j++]);
        }
        a.swap(m);
    }

    // Weighted pair probabilities of sequences k0 .. k1 - 1 per column pair.
    std::vector<Pair> collect(int k0, int k1) const {
        std::vector<Pair> all, run;
        auto fold_in = [&] {
            std::stable_sort(run.begin(), run.end(), [](const Pair& a, const Pair& b) { return (a.l != b.l) ? (a.l < b.l) : (a.r < b.r); });
            size_t n = 0;
            for (const Pair& p : run) { if (n > 0 && run[n - 1].l == p.l && run[n - 1].r == p.r) run[n - 1].b += p.b; else run[n++] = p; }
            run.resize(n);
            merge(all, run);
            run.clear();
        };
        for (int k = k0; k < k1; ++k) {
            const FamilyMember& f = who[k];
            for (int i = 0; i < f.L; ++i) for (int a = f.fold->arc_off[i]; a < f.fold->arc_off[i + 1]; ++a) {
                const int j = f.fold->arcs[a].partner;
                if (j <= i) continue;
                const int l = f.col[i], r = f.col[j];
                if (l >= 0 && r < M && r > l + 3) run.push_back({l, r, f.w * (double)f.fold->arcs[a].p});
            }
            if (run.size() > (1u << 21)) fold_in();
        }
        fold_in();
        return all;
    }

    // Adds one sequence to the sums of every candidate. `pos` is scratch.
    void add(const FamilyMember& f, std::vector<int>& pos, std::vector<Sum>& to) const {
        std::fill(pos.begin(), pos.end(), -1);
        for (int i = 0; i < f.L; ++i) if (f.col[i] >= 0 && f.col[i] < M) pos[f.col[i]] = i;
        const double per = 1.0 / (double)std::max(1, f.L);
        for (int i = 0; i < f.L; ++i) {
            const int l = f.col[i];
            if (l < 0 || l >= M) continue;
            for (int a = f.fold->arc_off[i]; a < f.fold->arc_off[i + 1]; ++a) {
                const int j = f.fold->arcs[a].partner, r = (j > i) ? f.col[j] : -1;
                if (r <= l + 3 || r >= M) continue;
                const auto e = pairs.begin() + row_at[l + 1];
                const auto p = std::lower_bound(pairs.begin() + row_at[l], e, r, [](const Pair& x, int c) { return x.r < c; });
                if (p != e && p->r == r) { const double wp = f.w * (double)f.fold->arcs[a].p; Sum& s_to = to[(size_t)(p - pairs.begin())]; s_to.b += wp; s_to.b2 += wp * wp; }
            }
            if (f.seq[i] >= 4) continue;
            for (int c = row_at[l]; c < row_at[l + 1]; ++c) {
                const int j = pos[pairs[c].r];
                if (j < 0 || f.seq[j] >= 4) continue;
                Sum& s = to[c];
                const double span = (double)(j - i);
                s.f[4 * f.seq[i] + f.seq[j]] += f.w;
                s.span += f.w * span; s.span2 += f.w * span * span;
                s.pos_l += f.w * i * per; s.pos_r += f.w * j * per;
            }
        }
    }
};

// Every member folded again with what the others pair at the aligned columns.
static inline std::vector<RnaSeqFold> fold_with_family(const FamilyPairs& family, bool par) {
    (void)par;
    std::vector<PairPrior> prior(family.K);
    std::vector<double> shared(family.K, 0.0), asked(family.K, 0.0);
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 1) if (par)
#endif
    for (int k = 0; k < family.K; ++k) prior[k] = family.prior(k, shared[k], asked[k]);
    double s = 0.0, a = 0.0;
    for (int k = 0; k < family.K; ++k) { s += shared[k]; a += asked[k]; }
    std::vector<RnaSeqFold> fold(family.K);
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 1) if (par)
#endif
    for (int k = 0; k < family.K; ++k) {
        prior[k].agree = (a > 0.0) ? (float)std::min(1.0, s / a) : 0.0f;
        fold[k] = fold_rna_mccaskill(family.who[k].seq, family.who[k].L, 0.005f, &prior[k]);
    }
    return fold;
}

// Consensus secondary structure of a finished alignment: col[offsets[u] + i] is the column of residue i of sequence u. Sequences carry
// position-based weights (Henikoff & Henikoff 1994). `folds` may be empty; the sequences are folded then.
static inline ConsensusStructure consensus_structure(int N, const int64_t* offsets, const uint8_t* seqs, const int32_t* col, int M, const std::vector<RnaSeqFold>& folds) {
    std::vector<RnaSeqFold> own;
    if (folds.empty()) {
        own.resize(N);
#ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic, 1)
#endif
        for (int u = 0; u < N; ++u) own[u] = fold_rna_mccaskill(seqs + offsets[u], (int)(offsets[u + 1] - offsets[u]));
    }
    std::vector<int> count((size_t)M * 5, 0), kinds(M, 0);
    for (int64_t g = offsets[0]; g < offsets[N]; ++g) if (count[(size_t)col[g] * 5 + std::min<int>(seqs[g], 4)]++ == 0) ++kinds[col[g]];
    std::vector<FamilyMember> who;
    for (int u = 0; u < N; ++u) {
        double w = 0.0;
        for (int64_t g = offsets[u]; g < offsets[u + 1]; ++g) w += 1.0 / ((double)kinds[col[g]] * (double)count[(size_t)col[g] * 5 + std::min<int>(seqs[g], 4)]);
        if (w > 0.0) who.push_back({seqs + offsets[u], (int)(offsets[u + 1] - offsets[u]), folds.empty() ? &own[u] : &folds[u], col + offsets[u], w});
    }
    return FamilyPairs(std::move(who), M).structure();
}

// Weights of a query against the columns of a covariance-model template. An unpaired column m scores the query base alone. A paired
// column scores it together with the base at its partner: e(m, j) = u^(1 - c) (p_del u + sum_j' P(j') R(b_j, b_j'))^c, with u the unpaired
// weight, c half the pairing weight, R the helix CTMC odds, and P(j') the position of the partner column, taken from the first-pass
// posterior and, for what that leaves open, from the query's own fold.
struct TemplateScore {
    const uint8_t* q;
    int L;
    const RnaSeqFold& fold;
    const float* unpaired;                 // [M * 4]
    const ConsensusRnaTemplate& cm;
    const std::vector<int>&at, &pos;       // first-pass posterior by column: at[m] .. at[m + 1] into pos / prob, ascending positions
    const std::vector<float>& prob;
    std::vector<float> odds;               // [M * 16] helix odds of (query base, partner base) averaged over the column's base pairs
    std::vector<int> step_at;              // [M + 1] ranges of `step`
    struct Step { int from; float open; double seq[4]; float value[4]; }; // from this position on: 1 - sum P, sum P R, weight without fold
    std::vector<Step> step;

    TemplateScore(const uint8_t* query, int len, const RnaSeqFold& f, const float* lut, const ConsensusRnaTemplate& c, const float* M_pair, const std::vector<int>& a, const std::vector<int>& p, const std::vector<float>& v)
        : q(query), L(len), fold(f), unpaired(lut), cm(c), at(a), pos(p), prob(v), odds((size_t)c.M * 16, 1.0f), step_at(c.M + 1, 0) {
        std::vector<int> known;
        for (int m = 0; m < cm.M; ++m) {
            const int mp = cm.best_partner[m];
            if (mp >= 0) {
                const float* const f16 = cm.dinuc_freq.data() + (size_t)m * 16;
                float* const o = odds.data() + (size_t)m * 16;
                for (int cd = 0; cd < 16; ++cd) {
                    double s = 0.0;
                    for (int ab = 0; ab < 16; ++ab) s += (double)f16[ab] * (double)M_pair[ab * 16 + cd];
                    o[cd] = (float)std::max(1e-8, s);
                }
                // The partner must lie at least four bases away on its side, so the sum changes only where a partner position enters or leaves.
                known.clear();
                for (int k = at[mp]; k < at[mp + 1]; ++k) if (q[pos[k]] < 4) known.push_back(k);
                const bool opens = mp > m;
                for (size_t n = 0; n <= known.size(); ++n) {
                    Step s;
                    s.from = (n == 0) ? 0 : std::max(0, opens ? pos[known[n - 1]] - 3 : pos[known[n - 1]] + 4);
                    double sum = 0.0;
                    s.seq[0] = s.seq[1] = s.seq[2] = s.seq[3] = 0.0;
                    for (size_t k = opens ? n : 0; k < (opens ? known.size() : n); ++k) {
                        const double pk = prob[known[k]];
                        sum += pk;
                        for (int b = 0; b < 4; ++b) s.seq[b] += pk * (double)o[4 * b + q[pos[known[k]]]];
                    }
                    s.open = (float)std::max(0.0, 1.0 - sum);
                    for (int b = 0; b < 4; ++b) s.value[b] = blend(m, b, s.open, s.seq[b]);
                    step.push_back(s);
                }
            }
            step_at[m + 1] = (int)step.size();
        }
    }
    float blend(int m, int b, double left, double r) const { // left: partner deleted; r: sum over partner positions
        const double u = unpaired[(size_t)m * 4 + b], c = 0.5 * (double)cm.best_weight[m];
        return (float)(std::pow(std::max(1e-6, u), 1.0 - c) * std::pow(std::max(1e-6, left * u + r), c));
    }
    void row(int m, int j0, int n, float* out) const {
        const float* const u = unpaired + (size_t)m * 4;
        const int mp = cm.best_partner[m], end = j0 + n;
        if (mp < 0) {
            const float v[5] = {u[0], u[1], u[2], u[3], 1.0f};
            for (int j = j0; j < end; ++j) out[j - j0] = v[std::min<int>(q[j], 4)];
            return;
        }
        const Step *s = step.data() + step_at[m], *const se = step.data() + step_at[m + 1];
        const float* const o = odds.data() + (size_t)m * 16;
        const bool opens = mp > m;
        const double mu = cm.mean_span[m], tau = std::max(1.0, (double)cm.tau_span[m]), mu_pos = cm.mean_ppos[m], inv_L = 1.0 / (double)std::max(1, L), tau_pos = std::max(1e-3, tau * inv_L);
        for (int j = j0; j < end;) {
            while (s + 1 < se && s[1].from <= j) ++s;
            const int stop = (s + 1 < se) ? std::min(end, s[1].from) : end;
            const float v[5] = {s->value[0], s->value[1], s->value[2], s->value[3], 1.0f};
            for (int t = j; t < stop; ++t) out[t - j0] = v[std::min<int>(q[t], 4)];
            if (s->open > 1e-4f) for (; j < stop; ++j) {
                const uint8_t b = q[j];
                if (b >= 4) continue;
                double pf = 0.0, rf = 0.0;
                for (int a = fold.arc_off[j]; a < fold.arc_off[j + 1]; ++a) {
                    const int jp = fold.arcs[a].partner;
                    if (opens ? (jp < j + 4) : (jp > j - 4)) continue;
                    const double x = std::fabs((double)std::abs(jp - j) - mu) / tau + std::fabs((double)jp * inv_L - mu_pos) / tau_pos;
                    if (x > 32.0) continue; // below 2^-46: nothing a float can hold
                    const double p = (double)fold.arcs[a].p * std::exp(-x);
                    pf += p;
                    rf += p * (double)o[4 * b + q[jp]];
                }
                if (pf <= 0.0) continue;
                if (pf > (double)s->open) { rf *= (double)s->open / pf; pf = s->open; }
                out[j - j0] = blend(m, b, std::max(0.0, (double)s->open - pf), s->seq[b] + rf);
            }
            j = stop;
        }
    }
};

struct TemplatePosterior { pairs::Sparse near, far; std::vector<double> near_mass, far_mass; float w_near = 0.5f; };

// Posterior of a query against a template (match weights `lut` per column and base, transitions `ts`), first by sequence alone, then, when the
// template has base pairs, with the paired columns scored as pairs.
static inline void template_posterior(
    const uint8_t* q, int L, const RnaSeqFold& fold, const float* lut_near, const float* lut_far, const pairs::TemplateSteps& ts, const ConsensusRnaTemplate& cm, const double* q_pi, double t_near, double t_far,
    const tiles::Path& path, AlignWork& w, TemplatePosterior& out
) {
    const int M = cm.M;
    const float* const lut[2] = {lut_near, lut_far};
    pairs::Sparse* const sp[2] = {&out.near, &out.far};
    std::vector<double>* const mass[2] = {&out.near_mass, &out.far_mass};
    int margin = FIRST_MARGIN;
    auto weigh = [&] { out.w_near = (float)(1.0 / (1.0 + std::exp(-std::clamp(out.near.log_z - out.far.log_z, -16.0, 16.0)))); };
    for (int sc = 0; sc < 2; ++sc) {
        const float* const t = lut[sc];
        auto emit = [&](int c0, int bh, int j0, int n, float* dst, size_t wide) {
            for (int r = 0; r < bh; ++r) {
                const float* const u = t + (size_t)(c0 + r) * 4;
                const float v[5] = {u[0], u[1], u[2], u[3], 1.0f};
                float* const o = dst + (size_t)r * wide;
                for (int j = 0; j < n; ++j) o[j] = v[std::min<int>(q[j0 + j], 4)];
            }
        };
        solve_in_windows(path, margin, [&](const tiles::Windows& win) { return tiles::sum_template(M, L, emit, ts, win, 1e-3f, *sp[sc], *mass[sc], w.tile); });
    }
    weigh();
    if (!cm.any()) return;
    const pairs::Sparse first = pairs::mix_sparse(out.near, out.far, out.w_near, 1e-3f);
    RnaHelixCTMC helix;
    helix.init(q_pi, t_near, t_far);
    for (int sc = 0; sc < 2; ++sc) {
        const TemplateScore score(q, L, fold, lut[sc], cm, helix.M_pair[sc], first.start, first.col, first.p);
        auto emit = [&](int c0, int bh, int j0, int n, float* dst, size_t wide) { for (int r = 0; r < bh; ++r) score.row(c0 + r, j0, n, dst + (size_t)r * wide); };
        solve_in_windows(path, margin, [&](const tiles::Windows& win) { return tiles::sum_template(M, L, emit, ts, win, 1e-3f, *sp[sc], *mass[sc], w.tile); });
    }
    weigh();
}

} // namespace rna_struct
} // namespace cladon

#if defined(__clang__)
#pragma clang diagnostic pop
#pragma STDC FP_CONTRACT DEFAULT
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#pragma GCC pop_options
#endif
