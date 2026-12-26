#pragma once
// =================================================================================================
// Branch supports from resampled site likelihoods.
//
// A bootstrap asks which splits return when the tree is inferred again from resampled sites (RELL). Here every subtree answers for
// itself: on each resampled alignment it picks the best among its present place and the places that come closest to it, each with
// refitted lengths. The branches between its present place and a better one are lost on that alignment. The support of a branch is the
// share of resampled alignments on which no subtree crosses it. A tie counts as crossing. So does a resampled alignment on which the branch
// would have no length, because the arrangements around it tie there: with k changes on a branch that is a share of about exp(-k).
//
// Comparing the inferred tree with its neighbours at the branch alone would not do: the better the search, the more trees it has
// compared, and the clearer the winner beats its neighbours, even on random sequences. Equally good trees are then found elsewhere.
// =================================================================================================
#include "cladon_ratio_engine.hpp"

#include <bitset>
#include <map>
#include <variant>

namespace cladon {
namespace pathml {

// How often every site pattern occurs in each resampled alignment, for a window of patterns.
// Pure OpenMP-free AVX2 (zero-FMA) 8-row x [bp0..bp1) micro-kernel:
// Keeping `#pragma omp parallel for` OUTSIDE `CLADON_WIDE` prevents GCC from outlining `_omp_fn` without `target("avx2,popcnt")`!
template<int NCOLS, bool ACCUMULATE>
CLADON_INLINE void resample_panel_8x16_impl(
    const float* __restrict X, int ldX, const float* __restrict T_full, float* __restrict Y,
    int k0, int rk, int bp0, int bp1, int width
) {
    if (rk == 8) {
        const float* x0 = X + (size_t)(k0 + 0) * ldX;
        const float* x1 = X + (size_t)(k0 + 1) * ldX;
        const float* x2 = X + (size_t)(k0 + 2) * ldX;
        const float* x3 = X + (size_t)(k0 + 3) * ldX;
        const float* x4 = X + (size_t)(k0 + 4) * ldX;
        const float* x5 = X + (size_t)(k0 + 5) * ldX;
        const float* x6 = X + (size_t)(k0 + 6) * ldX;
        const float* x7 = X + (size_t)(k0 + 7) * ldX;
        int bv = bp0;
        for (; bv + 1 < bp1; bv += 2) {
            Floats a00{}, a01{}, a10{}, a11{}, a20{}, a21{}, a30{}, a31{}, a40{}, a41{}, a50{}, a51{}, a60{}, a61{}, a70{}, a71{};
            if constexpr (ACCUMULATE) {
                std::memcpy(&a00, Y+(size_t)(k0+0)*NCOLS+bv*8, 32); std::memcpy(&a01, Y+(size_t)(k0+0)*NCOLS+(bv+1)*8, 32);
                std::memcpy(&a10, Y+(size_t)(k0+1)*NCOLS+bv*8, 32); std::memcpy(&a11, Y+(size_t)(k0+1)*NCOLS+(bv+1)*8, 32);
                std::memcpy(&a20, Y+(size_t)(k0+2)*NCOLS+bv*8, 32); std::memcpy(&a21, Y+(size_t)(k0+2)*NCOLS+(bv+1)*8, 32);
                std::memcpy(&a30, Y+(size_t)(k0+3)*NCOLS+bv*8, 32); std::memcpy(&a31, Y+(size_t)(k0+3)*NCOLS+(bv+1)*8, 32);
                std::memcpy(&a40, Y+(size_t)(k0+4)*NCOLS+bv*8, 32); std::memcpy(&a41, Y+(size_t)(k0+4)*NCOLS+(bv+1)*8, 32);
                std::memcpy(&a50, Y+(size_t)(k0+5)*NCOLS+bv*8, 32); std::memcpy(&a51, Y+(size_t)(k0+5)*NCOLS+(bv+1)*8, 32);
                std::memcpy(&a60, Y+(size_t)(k0+6)*NCOLS+bv*8, 32); std::memcpy(&a61, Y+(size_t)(k0+6)*NCOLS+(bv+1)*8, 32);
                std::memcpy(&a70, Y+(size_t)(k0+7)*NCOLS+bv*8, 32); std::memcpy(&a71, Y+(size_t)(k0+7)*NCOLS+(bv+1)*8, 32);
            }
            for (int c = 0; c < width; ++c) {
                const float* tp = T_full + (size_t)c * NCOLS + bv * 8;
                Floats t0, t1;
                std::memcpy(&t0, tp, 32);
                std::memcpy(&t1, tp + 8, 32);
                const float v0 = x0[c], v1 = x1[c], v2 = x2[c], v3 = x3[c], v4 = x4[c], v5 = x5[c], v6 = x6[c], v7 = x7[c];
                a00 += t0 * v0; a01 += t1 * v0;
                a10 += t0 * v1; a11 += t1 * v1;
                a20 += t0 * v2; a21 += t1 * v2;
                a30 += t0 * v3; a31 += t1 * v3;
                a40 += t0 * v4; a41 += t1 * v4;
                a50 += t0 * v5; a51 += t1 * v5;
                a60 += t0 * v6; a61 += t1 * v6;
                a70 += t0 * v7; a71 += t1 * v7;
            }
            std::memcpy(Y+(size_t)(k0+0)*NCOLS+bv*8, &a00, 32); std::memcpy(Y+(size_t)(k0+0)*NCOLS+(bv+1)*8, &a01, 32);
            std::memcpy(Y+(size_t)(k0+1)*NCOLS+bv*8, &a10, 32); std::memcpy(Y+(size_t)(k0+1)*NCOLS+(bv+1)*8, &a11, 32);
            std::memcpy(Y+(size_t)(k0+2)*NCOLS+bv*8, &a20, 32); std::memcpy(Y+(size_t)(k0+2)*NCOLS+(bv+1)*8, &a21, 32);
            std::memcpy(Y+(size_t)(k0+3)*NCOLS+bv*8, &a30, 32); std::memcpy(Y+(size_t)(k0+3)*NCOLS+(bv+1)*8, &a31, 32);
            std::memcpy(Y+(size_t)(k0+4)*NCOLS+bv*8, &a40, 32); std::memcpy(Y+(size_t)(k0+4)*NCOLS+(bv+1)*8, &a41, 32);
            std::memcpy(Y+(size_t)(k0+5)*NCOLS+bv*8, &a50, 32); std::memcpy(Y+(size_t)(k0+5)*NCOLS+(bv+1)*8, &a51, 32);
            std::memcpy(Y+(size_t)(k0+6)*NCOLS+bv*8, &a60, 32); std::memcpy(Y+(size_t)(k0+6)*NCOLS+(bv+1)*8, &a61, 32);
            std::memcpy(Y+(size_t)(k0+7)*NCOLS+bv*8, &a70, 32); std::memcpy(Y+(size_t)(k0+7)*NCOLS+(bv+1)*8, &a71, 32);
        }
        if (bv < bp1) {
            Floats a0{}, a1{}, a2{}, a3{}, a4{}, a5{}, a6{}, a7{};
            if constexpr (ACCUMULATE) {
                std::memcpy(&a0, Y+(size_t)(k0+0)*NCOLS+bv*8, 32); std::memcpy(&a1, Y+(size_t)(k0+1)*NCOLS+bv*8, 32);
                std::memcpy(&a2, Y+(size_t)(k0+2)*NCOLS+bv*8, 32); std::memcpy(&a3, Y+(size_t)(k0+3)*NCOLS+bv*8, 32);
                std::memcpy(&a4, Y+(size_t)(k0+4)*NCOLS+bv*8, 32); std::memcpy(&a5, Y+(size_t)(k0+5)*NCOLS+bv*8, 32);
                std::memcpy(&a6, Y+(size_t)(k0+6)*NCOLS+bv*8, 32); std::memcpy(&a7, Y+(size_t)(k0+7)*NCOLS+bv*8, 32);
            }
            for (int c = 0; c < width; ++c) {
                const float* tp = T_full + (size_t)c * NCOLS + bv * 8;
                Floats t0; std::memcpy(&t0, tp, 32);
                a0 += t0 * x0[c]; a1 += t0 * x1[c]; a2 += t0 * x2[c]; a3 += t0 * x3[c];
                a4 += t0 * x4[c]; a5 += t0 * x5[c]; a6 += t0 * x6[c]; a7 += t0 * x7[c];
            }
            std::memcpy(Y+(size_t)(k0+0)*NCOLS+bv*8, &a0, 32); std::memcpy(Y+(size_t)(k0+1)*NCOLS+bv*8, &a1, 32);
            std::memcpy(Y+(size_t)(k0+2)*NCOLS+bv*8, &a2, 32); std::memcpy(Y+(size_t)(k0+3)*NCOLS+bv*8, &a3, 32);
            std::memcpy(Y+(size_t)(k0+4)*NCOLS+bv*8, &a4, 32); std::memcpy(Y+(size_t)(k0+5)*NCOLS+bv*8, &a5, 32);
            std::memcpy(Y+(size_t)(k0+6)*NCOLS+bv*8, &a6, 32); std::memcpy(Y+(size_t)(k0+7)*NCOLS+bv*8, &a7, 32);
        }
    } else {
        const int b0 = bp0 * 8, b1 = bp1 * 8;
        for (int r = 0; r < rk; ++r) {
            const float* xr = X + (size_t)(k0 + r) * ldX;
            float* yr = Y + (size_t)(k0 + r) * NCOLS;
            if constexpr (!ACCUMULATE) std::fill(yr + b0, yr + b1, 0.0f);
            for (int c = 0; c < width; ++c) {
                const float xv = xr[c];
                const float* tr = T_full + (size_t)c * NCOLS;
                for (int b = b0; b < b1; ++b) yr[b] += tr[b] * xv;
            }
        }
    }
}
template<int NCOLS, bool ACCUMULATE>
CLADON_WIDE __attribute__((noinline)) void resample_panel_8x16_wide(
    const float* X, int ldX, const float* T_full, float* Y, int k0, int rk, int bp0, int bp1, int width
) {
    resample_panel_8x16_impl<NCOLS, ACCUMULATE>(X, ldX, T_full, Y, k0, rk, bp0, bp1, width);
}
template<int NCOLS, bool ACCUMULATE>
__attribute__((noinline)) void resample_panel_8x16_base(
    const float* X, int ldX, const float* T_full, float* Y, int k0, int rk, int bp0, int bp1, int width
) {
    resample_panel_8x16_impl<NCOLS, ACCUMULATE>(X, ldX, T_full, Y, k0, rk, bp0, bp1, width);
}
template<int NCOLS, bool ACCUMULATE>
inline void resample_gemm_full(const float* X, int ldX, const float* T_full, float* Y, int rows, int width) {
    static_assert(NCOLS % 8 == 0, "NCOLS must be multiple of 8");
    constexpr int NV = NCOLS / 8;
    constexpr int BV_STEP = 8;
    const int n_kblocks = (rows + 7) / 8;
    const int n_bpanels = (NV + BV_STEP - 1) / BV_STEP;
    const int tot_work  = n_kblocks * n_bpanels;
    const auto fn = wide_cpu() ? resample_panel_8x16_wide<NCOLS, ACCUMULATE> : resample_panel_8x16_base<NCOLS, ACCUMULATE>;
    #pragma omp parallel for schedule(static)
    for (int wid = 0; wid < tot_work; ++wid) {
        const int k0 = (wid / n_bpanels) * 8;
        const int bp0 = (wid % n_bpanels) * BV_STEP;
        const int bp1 = std::min(NV, bp0 + BV_STEP);
        const int rk = std::min(8, rows - k0);
        fn(X, ldX, T_full, Y, k0, rk, bp0, bp1, width);
    }
}

struct Resampling {
    AlignedArray<float> fcounts;
    static constexpr int DRAWS = SUPPORT_DRAWS;
    static constexpr int EXACT = 65536;      // sites up to which counts are multinomial; longer alignments use Poisson counts
    static constexpr int WINDOW = 32768;     // patterns held at a time once counts are independent
    const vector<int>& weight;
    int patterns, window;
    int64_t sites = 0;
    std::variant<vector<uint8_t>, vector<uint16_t>, vector<float>> counts;   // [pattern in the window][draw]
    vector<double> keep;                     // alias table for multinomial draws
    vector<int> other;
    vector<uint64_t> state;

    explicit Resampling(const vector<int>& w) : weight(w), patterns((int)w.size()), window(patterns), state(DRAWS) {
        for (int x : w) sites += x;
        if (sites > EXACT) window = std::min(patterns, WINDOW);
        const size_t size = (size_t)window * DRAWS;
#ifndef CLADON_CUDA
        fcounts.size(size);
        // Preserve active variant type (Count quantization) with zero duplicate CPU buffer allocation.
        if (sites <= UINT8_MAX) counts.emplace<0>(0);
        else if (sites <= UINT16_MAX) counts.emplace<1>(0);
        else counts.emplace<2>(0);
#else
        if (sites <= UINT8_MAX) counts.emplace<0>(size);
        else if (sites <= UINT16_MAX) counts.emplace<1>(size);
        else counts.emplace<2>(size);
#endif
        restart();
        if (sites > EXACT) return;
        keep.resize(patterns);
        other.resize(patterns);
        vector<int> low, high;
        for (int c = 0; c < patterns; ++c) {
            keep[c] = (double)w[c] / (double)sites * patterns;
            other[c] = c;
            (keep[c] < 1.0 ? low : high).push_back(c);
        }
        while (!low.empty() && !high.empty()) {
            const int a = low.back(), b = high.back();
            low.pop_back(); high.pop_back();
            other[a] = b;
            keep[b] = keep[b] + keep[a] - 1.0;
            (keep[b] < 1.0 ? low : high).push_back(b);
        }
        for (int c : low) keep[c] = 1.0;
        for (int c : high) keep[c] = 1.0;
    }
    // CLADON_SUPPORT_SEED selects another independent set of random numbers.
    void restart() {
        const char* s = std::getenv("CLADON_SUPPORT_SEED");
        const uint64_t seed = 0x9E3779B97F4A7C15ULL ^ (s ? std::strtoull(s, nullptr, 10) * 0xBF58476D1CE4E5B9ULL : 0);
        for (int b = 0; b < DRAWS; ++b) state[b] = seed ^ ((uint64_t)(b + 1) * 0xD1B54A32D192ED03ULL);
    }
    static uint64_t next(uint64_t& x) {
        uint64_t z = (x += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    static double uniform(uint64_t& x) { return (double)(next(x) >> 11) * (1.0 / 9007199254740992.0); }

    // Draws the counts of patterns [from, from + size).
    void load(int from, int size) {
        std::visit([&](auto& table) {
            using Count = typename std::decay_t<decltype(table)>::value_type;
            #pragma omp parallel
            {
                vector<float> row(size);
                #pragma omp for schedule(static)
                for (int b = 0; b < DRAWS; ++b) {
                    uint64_t& x = state[b];
                    if (sites <= EXACT) {
                        std::fill(row.begin(), row.end(), 0.0f);
                        for (int64_t j = 0; j < sites; ++j) {
                            const int c = (int)(next(x) % (uint64_t)patterns);
                            row[uniform(x) < keep[c] ? c : other[c]] += 1.0f;
                        }
                    } else {
                        for (int c = 0; c < size; ++c) {
                            const double mean = weight[from + c];
                            if (mean < 30.0) {
                                const double stop = std::exp(-mean);
                                double product = 1.0;
                                int k = 0;
                                do { ++k; product *= std::max(1e-16, uniform(x)); } while (product > stop);
                                row[c] = (float)(k - 1);
                            } else {
                                const double u = std::max(1e-16, uniform(x)), v = uniform(x);
                                row[c] = (float)std::max(0.0, std::round(mean + std::sqrt(mean) * std::sqrt(-2.0 * std::log(u)) * std::cos(6.283185307179586 * v)));
                            }
                        }
                    }
                    float* fc = fcounts.get();
                    if (fc) {
                        for (int c = 0; c < size; ++c) fc[(size_t)c * DRAWS + b] = (float)(Count)row[c];
                    } else {
                        for (int c = 0; c < size; ++c) table[(size_t)c * DRAWS + b] = (Count)row[c];
                    }
                }
            }
        }, counts);
    }

    // sum[draw] += counts * x over the window's patterns
    template<class Count> CLADON_INLINE void add_impl(const Count* line, const float* x, int size, float* sum) {
        for (int c = 0; c < size; ++c, line += DRAWS)
            for (int b = 0; b < DRAWS; ++b) sum[b] += (float)line[b] * x[c];
    }
    template<class Count> CLADON_WIDE void add_wide(const Count* line, const float* x, int size, float* sum) { add_impl(line, x, size, sum); }
    void add(const float* x, int size, float* sum) const {
        if (const float* fc = fcounts.get()) {
            if (wide_cpu()) add_wide(fc, x, size, sum); else add_impl(fc, x, size, sum);
            return;
        }
        std::visit([&](const auto& table) { if (wide_cpu()) add_wide(table.data(), x, size, sum); else add_impl(table.data(), x, size, sum); }, counts);
    }
};

// Damped Newton steps to the best lengths of a rearranged tree.
template<int D> struct Ascent {
    using Point = array<double, D>;
    Point next{}, best{}, step{};
    double value = -INFINITY, share = 1.0, promise = 0.0;
    bool open = true;                        // could another step still raise the value by more than the tolerance?
    // Takes value and derivatives at `next`; returns `open`.
    void init(const Point& x, double min_t) { for (int i = 0; i < D; ++i) next[i] = best[i] = std::clamp(x[i], min_t, 10.0); }
    bool update(Info<D>& v, double tol, double min_t) { return open = advance(v, tol, min_t); }

  private:
    bool advance(Info<D>& v, double tol, double min_t) {
        if (std::isnan(v.ll) || (std::isinf(v.ll) && v.ll > 0.0)) throw std::runtime_error("Ascent: non-finite likelihood");
        if (!(v.ll > -INFINITY)) {
            if (!(value > -INFINITY)) return false;
            share *= 0.5;
            if (share * promise <= tol) return false;
            for (int i = 0; i < D; ++i) next[i] = std::max(min_t, best[i] + share * step[i]);
            return true;
        }
        if (v.ll > value) {
            const double rise = v.ll - value;
            value = v.ll;
            best = next;
            const auto [gain, x] = v.advance(next, min_t);
            if (gain <= tol || rise <= tol) return false;
            for (int i = 0; i < D; ++i) step[i] = x[i] - best[i];
            next = x;
            share = 1.0;
            promise = gain;
            return true;
        }
        share *= 0.5;
        if (share * promise <= tol) return false;
        for (int i = 0; i < D; ++i) next[i] = std::max(min_t, best[i] + share * step[i]);
        return true;
    }
};

// Fills in the support of every branch of t, the tree the engine is set to (with current posterior rates). ll: its log likelihood;
// places: pairs of a subtree and another edge it might hang from, in ascending subtree order.
template<int S> void branch_supports(RatioEngine<S>& engine, Tree& t, double ll, const vector<array<int, 2>>& places) {
    using Votes = std::bitset<Resampling::DRAWS>;
    constexpr size_t GROUP = size_t(1) << 25;              // values held at a time; affects memory only
    const double tol = std::max(1e-4, resolution(ll));     // log likelihoods closer than this are equal
    const Graph& g = engine.g;
    const int P = engine.data.p;
    const double min_t = min_branch_len(engine.data.m);
    auto len = [&](int d) { return std::max(min_t, t.edges[d / 2].length); };
    vector<Votes> lost(g.E);
    Resampling draw(engine.data.weight);
    const bool whole = draw.window == P;
    if (whole) draw.load(0, P);
    auto resampled = [&](const vector<float>& x) {         // rows of site values -> their sums over every resampled alignment
        const int rows = (int)(x.size() / P);
        vector<float> sum((size_t)rows * Resampling::DRAWS, 0.0f);
        if (rows == 0) return sum;
        if (!whole) draw.restart();
        for (int c = 0; c < P; c += draw.window) {
            const int width = std::min(draw.window, P - c);
            if (!whole) draw.load(c, width);
#ifdef CLADON_CUDA
            std::visit([&](const auto& table) { engine.gpu.resampled(table, x, sum, P, Resampling::DRAWS, c, width); }, draw.counts);
#else
            if (c == 0) resample_gemm_full<Resampling::DRAWS, false>(x.data(), P, draw.fcounts.get(), sum.data(), rows, width);
            else        resample_gemm_full<Resampling::DRAWS, true>(x.data() + c, P, draw.fcounts.get(), sum.data(), rows, width);
#endif
        }
        return sum;
    };

    // Branches that would have no length: the likelihood falls as soon as they get one.
    vector<int> inner;
    vector<uint8_t> zero_len(g.E, 0);
    for (int e = 0; e < g.E; ++e) if (g.src[2 * e] >= g.n && g.src[2 * e + 1] >= g.n) inner.push_back(e);
    for (size_t from = 0, size; from < inner.size(); from += size) {
        size = std::min(inner.size() - from, std::max<size_t>(1, GROUP / (P + Resampling::DRAWS)));
        const vector<int> edges(inner.begin() + from, inner.begin() + from + size);
        vector<float> x(size * P);
        engine.slopes_at_zero(edges, x.data());
        for (size_t k = 0; k < size; ++k) {
            double orig_slope = 0.0;
            const float* row = x.data() + k * P;
            for (int c = 0; c < P; ++c) orig_slope += (double)engine.data.weight[c] * (double)row[c];
            zero_len[edges[k]] = !(orig_slope > 0.0);
        }
        const auto sum = resampled(x);
        for (size_t k = 0; k < size; ++k) for (int b = 0; b < Resampling::DRAWS; ++b) lost[edges[k]][b] = !(sum[k * Resampling::DRAWS + b] > 0.0f);
    }

    size_t next = 0;
    while (next < places.size()) {                         // about as many places at a time as the tree has directed edges
        engine.clear();
        while (next < places.size() && engine.move.size() < 2 * (size_t)g.E) {
            const int d = places[next][0];
            const auto [a, b] = g.child[d ^ 1];
            vector<Route> route;
            for (; next < places.size() && places[next][0] == d; ++next) route.emplace_back(g, d, places[next][1]);
            std::sort(route.begin(), route.end(), [](const Route& x, const Route& y) { return std::tie(x.side, x.through, x.z) < std::tie(y.side, y.through, y.z); });
            for (const Route& q : route) engine.add_move(q, {len(d), 0.5 * len(q.z), 0.5 * len(q.z)}, len(a) + len(b));
        }

        // The best lengths of every rearranged tree: the moved branch, the two halves of the target and the edge that closes the gap,
        // which is fitted once for a subtree.
        const int n = (int)engine.move.size();
        vector<Ascent<3>> move(n);
        vector<Ascent<1>> gap((size_t)2 * g.E);
        vector<uint8_t> gap_init((size_t)2 * g.E, 0);
        typename RatioEngine<S>::Pass p;
        p.move.reserve(n);
        for (int k = 0; k < n; ++k) {
            const auto& c = engine.move[k];
            move[k].init({c.t[0], c.t[1], c.t[2]}, min_t);
            if (!gap_init[c.d]) { gap[c.d].init({c.gap}, min_t); gap_init[c.d] = 1; }
            p.move.push_back(k);
        }
        while (!p.move.empty()) {
            p.gap.clear();
            for (int i : p.move) {
                auto& c = engine.move[i];
                for (int k = 0; k < 3; ++k) c.t[k] = (float)move[i].next[k];
                c.gap = (float)gap[c.d].next[0];
                if (gap[c.d].open && (p.gap.empty() || p.gap.back() != c.d)) p.gap.push_back(c.d);
            }
            engine.run(p);
            for (size_t k = 0; k < p.gap.size(); ++k) gap[p.gap[k]].update(p.g[k], tol, min_t);
            vector<int> more;
            for (size_t k = 0; k < p.move.size(); ++k) if (move[p.move[k]].update(p.m[k], tol, min_t)) more.push_back(p.move[k]);
            p.move.swap(more);
        }
        for (int i = 0; i < n; ++i) {
            auto bad_val = [](double v) { return std::isnan(v) || (std::isinf(v) && v > 0.0); };
            if (bad_val(move[i].value) || bad_val(gap[engine.move[i].d].value))
                throw std::runtime_error("branch_supports: rival ascent did not produce finite likelihood");
            for (int k = 0; k < 3; ++k) engine.move[i].t[k] = (float)move[i].best[k];
            engine.move[i].gap = (float)gap[engine.move[i].d].best[0];
        }

        // Every subtree picks its best place on every resampled alignment; the branches on the way there are lost.
        for (int from = 0, to; from < n; from = to) {
            vector<int> first;                             // of every subtree
            for (to = from; to < n && (to == from || (size_t)(to - from) * (P + Resampling::DRAWS) < GROUP || engine.move[to].d == engine.move[to - 1].d); ++to)
                if (to == from || engine.move[to].d != engine.move[to - 1].d) first.push_back(to);
            const int subtrees = (int)first.size();
            first.push_back(to);
            p = {};
            for (int k = from; k < to; ++k) p.move.push_back(k);
            vector<float> x((size_t)(to - from) * P);
            engine.sites(p, x.data());
            const auto sum = resampled(x);
            #pragma omp parallel
            {
                vector<Votes> own(g.E);
                #pragma omp for schedule(dynamic, 16) nowait
                for (int s = 0; s < subtrees; ++s) {
                    array<float, Resampling::DRAWS> top{};         // staying at home scores 0
                    auto at = [&](int k) { return sum.data() + (size_t)(k - from) * Resampling::DRAWS; };
                    for (int k = first[s]; k < first[s + 1]; ++k) for (int b = 0; b < Resampling::DRAWS; ++b) top[b] = std::max(top[b], at(k)[b]);
                    for (int k = first[s]; k < first[s + 1]; ++k) {
                        Votes away;
                        for (int b = 0; b < Resampling::DRAWS; ++b) away[b] = at(k)[b] >= top[b] - (float)tol;      // a tie is no support
                        if (away.none()) continue;
                        const auto& c = engine.move[k];
                        for (int i = 1; i <= c.len; ++i) own[engine.steps[c.path + i][0] / 2] |= away;
                    }
                }
                #pragma omp critical
                for (int e = 0; e < g.E; ++e) lost[e] |= own[e];
            }
        }
    }
    for (auto& e : t.edges) e.support = 1.0;
    for (int e : inner) t.edges[e].support = zero_len[e] ? 0.0 : 1.0 - (double)lost[e].count() / Resampling::DRAWS;
    engine.clear();
}

} // namespace pathml
} // namespace cladon
