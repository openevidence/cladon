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
#include "cladon_tree_engine.hpp"

#include <bitset>

namespace cladon {
namespace pathml {

// 1,112 is the least even panel size attaining the existing worst-case
// Bernoulli standard error target of 0.015. It is not a stopping budget.
inline constexpr int DRAWS = 1112;

// Used by the topology fingerprint in tree fusion, not for resampling.
inline uint64_t scramble(uint64_t x) {
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

// Inverse binomial CDF at a quadrature ordinate. Reflect the larger side
// to work on the short tail. The ratio of successive masses is exact in
// real arithmetic. If the first mass would underflow, normalize around
// the mode instead; neither path approximates the distribution by a normal.
struct Binomial {
    int w, total;
    bool reverse;
    double odds, log_zero;

    Binomial(int weight, int sum) : w(std::min(weight, sum - weight)), total(sum), reverse(weight > w),
        odds(total > w ? (double)w / (total - w) : 0.0), log_zero(total > 0 ? std::log1p(-(double)w / total) : 0.0) {}

    int quantile(int n, double u, vector<double>& masses) const {
        if (!w || !n) return reverse ? n : 0;
        if (reverse) u = 1.0 - u;
        auto below = [&](double x) { return reverse ? x <= u : x < u; };
        const double first = n * log_zero;
        int k = 0;
        if (first >= std::log(std::numeric_limits<double>::min())) {
            double mass = std::exp(first), sum = mass;
            while (k < n && below(sum)) {
                mass *= odds * (n - k) / (k + 1);
                sum += mass;
                ++k;
            }
        } else {
            const int mode = (int)((uint64_t(n) + 1) * w / total);
            double sum = 1.0, mass = 1.0;
            masses.clear();
            masses.push_back(1.0);
            k = mode;
            while (k > 0) {
                mass *= k / (odds * (n - k + 1));
                if (sum + mass == sum) break;
                sum += mass;
                masses.push_back(mass);
                --k;
            }
            std::reverse(masses.begin(), masses.end());
            mass = 1.0;
            for (int j = mode; j < n; ++j) {
                mass *= odds * (n - j) / (j + 1);
                if (sum + mass == sum) break;
                sum += mass;
                masses.push_back(mass);
            }
            u *= sum;
            double acc = 0.0;
            for (double x : masses) {
                acc += x;
                if (!below(acc)) break;
                ++k;
            }
        }
        return reverse ? n - k : k;
    }
};

// The square roots of distinct square-free integers > 1, together with
// one, are rationally independent. Thus b^2 times this vector, modulo one,
// is equidistributed by Weyl's criterion. Replacing each marginal by its
// stratum midpoint preserves that limit and balances rare counts. Store
// fractional turns in unsigned fixed point: wraparound implements mod 1.
inline vector<uint64_t> rotations(size_t dimensions) {
    vector<bool> free(2 * dimensions + 2, true);
    for (size_t i = 2; i * i < free.size(); ++i)
        for (size_t j = i * i; j < free.size(); j += i * i) free[j] = false;
    vector<uint64_t> alpha;
    alpha.reserve(dimensions);
    for (size_t i = 2; i < free.size() && alpha.size() < dimensions; ++i) if (free[i]) {
        const double x = std::sqrt((double)i);
        alpha.push_back((uint64_t)((x - std::floor(x)) * 0x1p64));
    }
    require(alpha.size() == dimensions, "too few square-free coordinates");
    return alpha;
}

// Y[k][b] += sum over sites c of X[k][c] * count(c, b), for all rows k and draws b. row_of(c) gives the counts of site c. The sums run over the sites
// in order, so they do not depend on how the work is cut.
template<class X> CLADON_INLINE void add_counts_impl(const float* x, size_t stride, const float* count, int sites, float* y, size_t width, int rows) {
    using F = typename X::F;
    constexpr int N = sizeof(F) / 4, R = N == 16 ? 12 : 6;                      // rows held in registers together, two vectors each
    auto load = [](const float* p) __attribute__((always_inline)) { F v; std::memcpy(&v, p, sizeof v); return v; };
    int k = 0;
    auto block = [&]<int B>(std::integral_constant<int, B>) __attribute__((always_inline)) {
        for (; k + B <= rows; k += B) {
            F s[B][2];
            for (int i = 0; i < B; ++i) { s[i][0] = load(y + (k + i) * width); s[i][1] = load(y + (k + i) * width + N); }
            for (int c = 0; c < sites; ++c) {
                const F p = load(count + (size_t)c * 2 * N), q = load(count + (size_t)c * 2 * N + N);
                for (int i = 0; i < B; ++i) { const F v = F{} + x[(k + i) * stride + c]; s[i][0] = X::fused(v, p, s[i][0]); s[i][1] = X::fused(v, q, s[i][1]); }
            }
            for (int i = 0; i < B; ++i) { std::memcpy(y + (k + i) * width, &s[i][0], sizeof(F)); std::memcpy(y + (k + i) * width + N, &s[i][1], sizeof(F)); }
        }
    };
    block(std::integral_constant<int, R>{});
    block(std::integral_constant<int, 1>{});
}
CLADON_ZMM void add_counts_zmm(const float* x, size_t stride, const float* count, int sites, float* y, size_t width, int rows) { add_counts_impl<Zmm>(x, stride, count, sites, y, width, rows); }
CLADON_YMM void add_counts_ymm(const float* x, size_t stride, const float* count, int sites, float* y, size_t width, int rows) { add_counts_impl<Ymm>(x, stride, count, sites, y, width, rows); }
static inline void add_counts_base(const float* x, size_t stride, const float* count, int sites, float* y, size_t width, int rows) { add_counts_impl<Plain>(x, stride, count, sites, y, width, rows); }

// Stream the multinomial Rosenblatt transform in canonical pattern order.
// Conditional on n unassigned sites, a pattern of weight w receives a
// Binomial(n, w / remaining weight) count, and the last takes the remainder.
// Every resampled alignment therefore has exactly the original length.
struct Resampling {
    static constexpr int WINDOW = 32768;
    static constexpr size_t GROUP = size_t(1) << 22, WIDTH = (DRAWS + 31) / 32 * 32;
    const vector<int>& weight;
    const int patterns, window, sites;
    const vector<uint64_t> alpha;
    int from = -1, total = 0;
    size_t offset = 0, strata = DRAWS;
    vector<int> remaining, place;
    Array<uint8_t> rare;
    Array<int> frequent;      // exact counts through INT_MAX; cast only in the likelihood sum

    // Across all rows the sum of the counts is known before a panel is
    // generated: every draw has exactly `sites` observations. Encode k as
    // k zero bits and a one. Align each row to a word so rows can be written
    // in parallel without atomics. The total padding is at most 63 bits/row.
    vector<uint64_t> words;
    vector<size_t> row;
    bool complete = false;
    size_t transcript(size_t room) {
        if (window == patterns) return room;  // hold(0) already persists
        const uint64_t payload = (uint64_t(sites) + patterns) * DRAWS;
        const uint64_t capacity = (payload + uint64_t(patterns) * 63) / 64;
        const uint64_t bytes = capacity * sizeof(uint64_t) + (uint64_t(patterns) + 1) * sizeof(size_t);
        const uint64_t charge = (bytes + sizeof(float) - 1) / sizeof(float);
        if (charge + GROUP > room) return room;
        words.resize((size_t)capacity);
        row.resize((size_t)patterns + 1);
        return room - (size_t)charge;
    }
    void record(int first, int size) {
        const int end = first + size;
        auto visit = [&](int c, auto fn) {
            const int k = place[c];
            if (k >= 0) fn(rare.data() + (size_t)k * WIDTH);
            else fn(frequent.data() + (size_t)~k * WIDTH);
        };
#ifdef _OPENMP
        #pragma omp parallel for schedule(static)
#endif
        for (int c = first; c < end; ++c) visit(c, [&](const auto* p) {
            row[c + 1] = (std::accumulate(p, p + DRAWS, size_t(0)) + DRAWS + 63) / 64;
        });
        for (int c = first; c < end; ++c) row[c + 1] += row[c];
        require(row[end] <= words.size(), "support transcript exceeds draw total");
#ifdef _OPENMP
        #pragma omp parallel for schedule(static)
#endif
        for (int c = first; c < end; ++c) visit(c, [&](const auto* p) {
            uint64_t* w = words.data() + row[c];
            std::fill_n(w, row[c + 1] - row[c], 0);
            size_t start = 0;
            for (int i = 0; i < DRAWS; ++i) {
                start += p[i];
                w[start / 64] |= uint64_t(1) << (start % 64);
                ++start;
            }
        });
        complete = end == patterns;
    }
    void replay(int first, int size) {
        int bytes = 0;
        for (int c = first; c < first + size; ++c) bytes += place[c] >= 0;
        rare.resize((size_t)bytes * WIDTH);
        frequent.resize((size_t)(size - bytes) * WIDTH);
#ifdef _OPENMP
        #pragma omp parallel for schedule(static)
#endif
        for (int c = first; c < first + size; ++c) {
            auto unpack = [&](auto* p) {
                size_t start = 0;
                for (size_t j = row[c]; j < row[c + 1]; ++j) {
                    for (uint64_t x = words[j]; x; x &= x - 1) {
                        const size_t bit = (j - row[c]) * 64 + std::countr_zero(x);
                        *p++ = (int)(bit - start);
                        start = bit + 1;
                    }
                }
            };
            const int k = place[c];
            if (k >= 0) unpack(rare.data() + (size_t)k * WIDTH);
            else unpack(frequent.data() + (size_t)~k * WIDTH);
        }
    }

    static int sum_sites_checked(const vector<int>& w) {
        int64_t total_sites = 0;
        for (int v : w) {
            require(v >= 0, "negative site multiplicity");
            total_sites += (int64_t)v;
            require(total_sites <= (int64_t)std::numeric_limits<int>::max(), "alignment exceeds native 32-bit site count range");
        }
        return (int)total_sites;
    }

    explicit Resampling(const vector<int>& w) : weight(w), patterns((int)w.size()), window(std::min(patterns, WINDOW)),
        sites(sum_sites_checked(w)), alpha(rotations(w.size())), remaining(DRAWS), place(patterns) {}

    void panel(size_t k, size_t panels) {
        offset = k * DRAWS;
        strata = panels * DRAWS;
        from = -1;
        complete = false;
    }

    void hold(int first) {
        if (first == from) return;
        if (first == 0) {
            total = sites;
            std::fill(remaining.begin(), remaining.end(), sites);
        } else require(first == from + window, "nonconsecutive integration windows");
        from = first;
        const int size = std::min(window, patterns - first);
        rare.clear(); frequent.clear();
        if (complete) { replay(first, size); return; }
        rare.reserve((size_t)size * WIDTH);
        constexpr int TILE = 256;                     // scratch storage only
        const int depth = std::min(size, TILE);
        vector<double> u((size_t)depth * DRAWS);
        vector<int> table((size_t)depth * DRAWS);
        vector<Binomial> laws;
        for (int start = 0; start < size; start += TILE) {
            const int count = std::min(TILE, size - start);
            laws.clear();
            for (int c = 0; c < count; ++c) {
                const int w = weight[first + start + c];
                laws.emplace_back(w, total);
                total -= w;
            }
#ifdef _OPENMP
            #pragma omp parallel
#endif
            {
                // The leading bits partition a turn into as many bins as
                // the next power of two above the rule size. Resolve the
                // order within each bin exactly, breaking ties by index.
                using Point = std::pair<uint64_t, size_t>;
                const int bits = std::bit_width(strata - 1);
                const size_t bins = size_t(1) << bits;
                vector<Point> order(strata);
                vector<uint64_t> turn(strata);
                vector<size_t> begin(bins + 1);
#ifdef _OPENMP
                #pragma omp for schedule(static)
#endif
                for (int c = 0; c < count; ++c) {
                    const uint64_t a = alpha[first + start + c];
                    const uint64_t idx = (uint64_t)(first + start + c) + 1;
                    const uint64_t g1 = idx * 0xC13FA9A902A6328FULL, g2 = idx * 0x91E10DA5C79E7B1DULL;
                    std::fill(begin.begin(), begin.end(), 0);
                    for (size_t b = 0; b < strata; ++b) {
                        const uint64_t t = b + 1;
                        turn[b] = ((g2 * t + a) * t + g1) * t;
                        ++begin[turn[b] >> (64 - bits)];
                    }
                    std::partial_sum(begin.begin(), begin.end(), begin.begin());
                    for (size_t b = 0; b < strata; ++b) order[--begin[turn[b] >> (64 - bits)]] = {turn[b], b};
                    for (size_t j = 0; j < bins; ++j) {
                        if (begin[j + 1] - begin[j] > 1) std::sort(order.begin() + begin[j], order.begin() + begin[j + 1]);
                    }
                    for (size_t i = 0; i < strata; ++i) {
                        const size_t b = order[i].second - offset;
                        if (b < DRAWS) u[(size_t)c * DRAWS + b] = (i + 0.5) / strata;
                    }
                }
                vector<double> masses;
#ifdef _OPENMP
                #pragma omp for schedule(static)
#endif
                for (int b = 0; b < DRAWS; ++b) {
                    int n = remaining[b];
                    for (int c = 0; c < count; ++c) {
                        const size_t k = (size_t)c * DRAWS + b;
                        table[k] = laws[c].quantile(n, u[k], masses);
                        n -= table[k];
                    }
                    remaining[b] = n;
                }
            }
            for (int c = 0; c < count; ++c) {
                const int* row = table.data() + (size_t)c * DRAWS;
                auto store = [&](auto& out) {
                    const size_t i = out.size();
                    out.resize(i + WIDTH);
                    std::copy_n(row, DRAWS, out.data() + i);
                    return (int)(i / WIDTH);
                };
                place[first + start + c] = *std::max_element(row, row + DRAWS) <= 255 ? store(rare) : ~store(frequent);
            }
        }
        if (!words.empty()) record(first, size);
    }
    // Sums of every row of site values over every resampled alignment, [row][WIDTH].
    void sum(const float* x, int rows, AlignedArray<float>& y) {
        append(x, rows, y, 0, patterns);
    }
    // x contains the next contiguous interval [begin,begin+width) of
    // every row. Exactly one FMA chain runs through all its intervals.
    void append(const float* x, int rows, AlignedArray<float>& y, int begin, int width) {
        constexpr int DEPTH = 256;
        y.size((size_t)rows * WIDTH + 1);
        if (patterns == 0 || rows <= 0) {
            std::fill_n(y.get(), (size_t)std::max(rows, 0) * WIDTH, 0.0f);
            return;
        }
        const int lanes = zmm_cpu() ? 32 : 16, panels = WIDTH / lanes;
        const auto run = CLADON_PICK(add_counts);
        const int end = begin + width;
        for (int first = begin, size; first < end; first += size) {
            const int at = (first / window) * window;
            hold(at);
            size = std::min(end - first, window - (first - at));
#ifdef _OPENMP
            #pragma omp parallel
#endif
            {
                vector<float> pack((size_t)DEPTH * lanes);
#ifdef _OPENMP
                #pragma omp for schedule(static)
#endif
                for (int p = 0; p < panels; ++p) {
                    if (first == 0) for (int k = 0; k < rows; ++k) std::fill_n(y.get() + (size_t)k * WIDTH + p * lanes, lanes, 0.0f);
                    for (int c0 = 0; c0 < size; c0 += DEPTH) {
                        const int sites = std::min(DEPTH, size - c0);
                        for (int c = 0; c < sites; ++c) {
                            const int k = place[first + c0 + c];
                            float* o = pack.data() + (size_t)c * lanes;
                            if (k >= 0) { const uint8_t* t = rare.data() + (size_t)k * WIDTH + p * lanes; for (int j = 0; j < lanes; ++j) o[j] = (float)t[j]; }
                            else std::copy_n(frequent.data() + (size_t)~k * WIDTH + p * lanes, lanes, o);
                        }
                        run(x + (first - begin) + c0, width, pack.data(), sites, y.get() + p * lanes, WIDTH, rows);
                    }
                }
            }
        }
    }
};

// Damped Newton steps to the best continuous lengths of a rearranged tree (zero 2% grid snapping, Fix 5).
template<int D> struct Ascent {
    using Point = array<double, D>;
    Point next{}, best{}, step{}, safe{};
    double value = -INFINITY, share = 1.0, promise = 0.0;
    bool open = true;
    void init(const Point& x, double min_t) { for (int i = 0; i < D; ++i) next[i] = best[i] = std::clamp(x[i], min_t, 10.0); }
    bool update(Info<D>& v, double tol, double min_t) {
        if (std::isnan(v.ll) || (std::isinf(v.ll) && v.ll > 0.0)) throw std::runtime_error("Ascent: non-finite likelihood");
        if (v.ll > value) {
            const double rise = v.ll - value;
            value = v.ll;
            best = next;
            const auto [gain, x] = v.advance(next, min_t, safe);
            if (gain <= tol || rise <= tol) return open = false;
            for (int i = 0; i < D; ++i) step[i] = x[i] - best[i];
            share = 1.0;
            promise = gain;
            return open = go(min_t);
        }
        if (!(value > -INFINITY)) return open = false;
        for (int i = 0; i < D; ++i) step[i] = share == 1.0 && best[i] + step[i] <= min_t && step[i] < 0.0 ? safe[i] - best[i] : 0.5 * step[i];
        share *= 0.5;
        return open = share * promise > tol && go(min_t);
    }

  private:
    bool go(double min_t) {
        bool other = false;
        for (int i = 0; i < D; ++i) {
            const double c = std::clamp(best[i] + step[i], min_t, 10.0);
            next[i] = c;
            other |= (float)c != (float)best[i];
        }
        return other;
    }
};

// Site rows and bootstrap rows need not coexist in equal numbers. The site
// table can occupy what would otherwise be a full tree of draw masks on
// every worker. Draws still stream in cache panels, and each row still runs
// through every pattern in order. Sizes affect memory and traversal only.
template<int S> inline size_t site_tile(const TreeEngine<S>& engine, size_t released) {
#ifdef CLADON_CUDA
    (void)engine; (void)released;
    return Resampling::GROUP; // keep the existing device slab
#else
    const size_t masks = (size_t)engine.g.E * sizeof(std::bitset<DRAWS>) * workers();
    // For a cut carrying m <= M floats per rate, a shared wave uses
    // max(RATES, min(workers, floor(cache / m))) such messages. Private
    // messages fit the cache or run on one worker. Bound every cut at once.
    const size_t M = engine.input.size() * TreeEngine<S>::MSG;
    const size_t live = std::max(RATES * M, std::min(workers() * M, engine.reusable()));
    const size_t old = released / sizeof(float);
    return std::max(Resampling::GROUP + masks / sizeof(float), old - std::min(old, live));
#endif
}

// One panel of the support integral. Every subtree sees the same site
// multiplicities, so ties and losses on overlapping paths stay coupled.
template<int S> void support_panel(TreeEngine<S>& engine, const Tree& t, double ll,
                                   const vector<array<int, 2>>& places, const vector<int>& inner,
                                   Resampling& resampled, vector<size_t>& left, vector<size_t>& right, size_t released = 0) {
    using Votes = std::bitset<DRAWS>;
    using Pass = typename TreeEngine<S>::Pass;
    constexpr size_t GROUP = Resampling::GROUP, WIDTH = Resampling::WIDTH;          // values held at a time; affects memory only
    const double tol = std::max(1e-4, resolution(ll));     // log likelihoods closer than this are equal
    const Graph& g = engine.g;
    const size_t P = engine.data.p;
    const double min_t = min_branch_len(engine.data.m);
    auto len = [&](int d) { return std::max(min_t, t.edges[d / 2].length); };
    vector<Votes> lost(g.E);
    engine.release_scratch();
    AlignedArray<float> x, sum;

    // Branches that would have no length: the likelihood falls as soon as they get one.
    vector<uint8_t> bare(g.E, 0);
    const size_t room = resampled.transcript(site_tile(engine, released));
    // When the whole count matrix persists, a single tile is shared
    // by each complete site row and its concurrent row of draw sums.
    // The rest of the released space can still carry extra site rows.
#ifdef CLADON_CUDA
    const size_t sites = room;
#else
    const bool resident = resampled.window == resampled.patterns;
    const size_t sites = resident ? room - GROUP * WIDTH / (P + WIDTH) : room;
#endif
    const size_t full = std::max<size_t>(1, sites / std::max<size_t>(1, P));
    // There are two ways to bound the site table. Keep whole rows if
    // they fit. Otherwise hold the draw rows and the corresponding
    // transition bank, and stream canonical pattern windows through them.
    auto frontier = [&](size_t arms) {
#ifdef CLADON_CUDA
        (void)arms;
        return full;
#else
        if (resident) return full;
        const size_t rows = GROUP / WIDTH;
        const size_t available = arms ? engine.reusable() / (arms * TreeEngine<S>::M * RATES) : rows;
        return std::max(full, std::min(rows, available));
#endif
    };
    auto depth = [&](size_t rows, size_t arms) {
        if (full == frontier(arms)) return (int)P;
        return (int)std::min(P, std::max<size_t>(1, room / rows));
    };
    for (size_t from = 0, size; from < inner.size(); from += size) {
        size = std::min(inner.size() - from, frontier(0));
        const vector<int> edges(inner.begin() + from, inner.begin() + from + size);
        const int stride = depth(size, 0);
        vector<double> slope(size);
        x.size(size * stride);
        engine.slopes_at_zero(edges, x.get(), stride, [&](int first, int width) {
            for (size_t k = 0; k < size; ++k) for (int c = 0; c < width; ++c)
                slope[k] += (double)engine.data.weight[first + c] * (double)x.get()[k * width + c];
            if ((size_t)stride < P) resampled.append(x.get(), (int)size, sum, first, width);
        });
        for (size_t start = 0; start < size; start += GROUP / WIDTH) {
            const int rows = (int)std::min(size - start, GROUP / WIDTH);
#ifdef CLADON_CUDA
            engine.gpu.run_resample_sum(resampled, x.get() + start * P, rows, DRAWS, sum);
#else
            if ((size_t)stride == P) resampled.sum(x.get() + start * P, rows, sum);
#endif
            for (size_t k = start; k < start + rows; ++k) {
                bare[edges[k]] = !(slope[k] > 0.0);
                for (int b = 0; b < DRAWS; ++b) lost[edges[k]][b] = !(sum.get()[(k - start) * WIDTH + b] > 0.0f);
            }
        }
    }

    // Fitting a neighbor needs one five-parameter state and a sum, not
    // a site row or a row of bootstrap draws. Fit all live neighbors in
    // one frontier per Newton step, sharing a single traversal of the
    // observed tree. Each edge has two rivals, so even the first frontier
    // has fewer candidates than edges. Only the output uses site tiles.
    engine.clear();
    for (int e : inner) if (!bare[e]) {
        const auto a = g.child[2 * e], b = g.child[2 * e + 1];
        for (int j = 0; j < 2; ++j)
            engine.swap.push_back({e, j, {(float)len(a[0]), (float)len(a[1]), (float)len(b[0]), (float)len(b[1]), (float)min_t}});
    }
    const size_t rivals = engine.swap.size();
    {
        Array<Ascent<5>> fit(rivals);
        Pass pending;
        pending.swap.resize(rivals);
        std::iota(pending.swap.begin(), pending.swap.end(), 0);
        for (size_t i = 0; i < rivals; ++i) {
            const auto& c = engine.swap[i];
            fit[i].init({c.t[0], c.t[1], c.t[2], c.t[3], min_t}, min_t);
        }
        while (!pending.swap.empty()) {
            for (int i : pending.swap) std::copy_n(fit[i].next.begin(), 5, engine.swap[i].t);
            engine.run(pending, false);
            size_t keep = 0;
            for (size_t k = 0; k < pending.swap.size(); ++k) {
                const int i = pending.swap[k];
                if (fit[i].update(pending.s[k], tol, min_t)) pending.swap[keep++] = i;
            }
            pending.swap.resize(keep);
        }
        for (size_t i = 0; i < rivals; ++i) std::copy_n(fit[i].best.begin(), 5, engine.swap[i].t);
    }
    for (size_t from = 0, size; from < rivals; from += size) {
        size = std::min(rivals - from, frontier(5));
        Pass batch;
        batch.swap.resize(size);
        std::iota(batch.swap.begin(), batch.swap.end(), (int)from);
        const int stride = depth(size, 5);
        x.size(size * stride);
        engine.sites(batch, x.get(), stride, [&](int first, int width) {
            if ((size_t)stride < P) resampled.append(x.get(), (int)size, sum, first, width);
        });
        for (size_t start = 0; start < size; start += GROUP / WIDTH) {
            const int rows = (int)std::min(size - start, GROUP / WIDTH);
#ifdef CLADON_CUDA
            engine.gpu.run_resample_sum(resampled, x.get() + start * P, rows, DRAWS, sum);
#else
            if ((size_t)stride == P) resampled.sum(x.get() + start * P, rows, sum);
#endif
            for (int i = 0; i < rows; ++i) {
                const int e = engine.swap[from + start + i].e;
                const float* row = sum.get() + (size_t)i * WIDTH;
                for (int b = 0; b < DRAWS; ++b) if (row[b] >= -(float)tol) lost[e][b] = true;
            }
        }
    }

    size_t next = 0;
    while (next < places.size()) {                         // a few times as many places at a time as the tree has directed edges
        size_t last = next;
        while (last < places.size() && (last - next < 8 * (size_t)g.E || places[last][0] == places[last - 1][0])) ++last;
        engine.clear();
        engine.list((int)(last - next), [&, next](int k) { return places[next + k]; });
        next = last;

        // The best lengths of every rearranged tree: the moved branch, the two halves of the target and the edge that closes the gap,
        // which is fitted once for a subtree. New places enter as others are done, so that every pass over the alignment is worth it.
        const int n = (int)engine.move.size();
        Array<Ascent<3>> move(n);
        Array<Ascent<1>> gap((size_t)2 * g.E);
        Pass fresh, p;
        int entered = 0;
        while (entered < n || !p.move.empty()) {
            fresh.move.clear(); fresh.gap.clear(); p.gap.clear();
            while (entered < n && (p.move.size() + fresh.move.size() < 2 * (size_t)g.E || engine.move[entered].d == engine.move[entered - 1].d)) {
                const auto& c = engine.move[entered];
                const double half = std::max(min_t, 0.5 * len(c.z));
                move[entered].init({len(c.d), half, half}, min_t);
                if (fresh.gap.empty() || fresh.gap.back() != c.d) { gap[c.d].init({len(c.a) + len(c.b)}, min_t); fresh.gap.push_back(c.d); }
                fresh.move.push_back(entered++);
            }
            for (int i : p.move) {
                auto& c = engine.move[i];
                for (int k = 0; k < 3; ++k) c.t[k] = (float)move[i].next[k];
                c.gap = (float)gap[c.d].next[0];
                if (gap[c.d].open && (p.gap.empty() || p.gap.back() != c.d)) p.gap.push_back(c.d);
            }
            engine.run(fresh, p);
            vector<int> more;
            for (Pass* y : {&p, &fresh}) {
                for (size_t k = 0; k < y->gap.size(); ++k) gap[y->gap[k]].update(y->g[k], tol, min_t);
                for (size_t k = 0; k < y->move.size(); ++k) if (move[y->move[k]].update(y->m[k], tol, min_t)) more.push_back(y->move[k]);
            }
            p.move.swap(more);
        }
        for (int i = 0; i < n; ++i) {
            auto& c = engine.move[i];
            for (int k = 0; k < 3; ++k) c.t[k] = (float)move[i].best[k];
            c.gap = (float)gap[c.d].best[0];
        }

        // Every subtree picks its best place on every resampled alignment; the branches on the way there are lost.
        // A site table and a draw table have different leading dimensions.
        // Score each site table once, then stream its smaller batches of
        // draws, never splitting the places of one detached subtree.
        for (int i = 0, j; i < n; i = j) {
            for (j = i; j < n && (i == j || (frontier(4) == full ? (size_t)(j - i) * P < sites : (size_t)(j - i) < frontier(4)) || engine.move[j].d == engine.move[j - 1].d); ++j) {}
            Pass batch;
            for (int k = i; k < j; ++k) batch.move.push_back(k);
            const int stride = depth(j - i, 4);
            x.size((size_t)(j - i) * stride);
            engine.sites(batch, x.get(), stride, [&](int first, int width) {
                if ((size_t)stride < P) resampled.append(x.get(), j - i, sum, first, width);
            });
            for (int from = i, to; from < j; from = to) {
                vector<int> first;                             // of every subtree
                for (to = from; to < j && ((size_t)stride < P || to == from || (size_t)(to - from) * WIDTH < GROUP || engine.move[to].d == engine.move[to - 1].d); ++to)
                    if (to == from || engine.move[to].d != engine.move[to - 1].d) first.push_back(to);
                const int subtrees = (int)first.size();
                first.push_back(to);
#ifdef CLADON_CUDA
                engine.gpu.run_resample_sum(resampled, x.get() + (size_t)(from - i) * P, to - from, DRAWS, sum);
#else
                if ((size_t)stride == P) resampled.sum(x.get() + (size_t)(from - i) * P, to - from, sum);
#endif
                // A row of votes belongs to just one placement, not to an entire
                // tree. Accumulate the rows once, after the independent maxima.
                vector<Votes> away(to - from);
#ifdef _OPENMP
                #pragma omp parallel for schedule(dynamic, 16)
#endif
                for (int s = 0; s < subtrees; ++s) {
                    array<float, DRAWS> top{};
                    auto at = [&](int k) { return sum.get() + (size_t)(k - from) * WIDTH; };
                    for (int k = first[s]; k < first[s + 1]; ++k) for (int b = 0; b < DRAWS; ++b) top[b] = std::max(top[b], at(k)[b]);
                    for (int k = first[s]; k < first[s + 1]; ++k) {
                        Votes& vote = away[k - from];
                        for (int b = 0; b < DRAWS; ++b) vote[b] = at(k)[b] >= top[b] - (float)tol;
                    }
                }
                for (int k = from; k < to; ++k) {
                    const Votes& vote = away[k - from];
                    if (vote.none()) continue;
                    const auto& c = engine.move[k];
                    for (int z = 1; z <= c.len; ++z) lost[engine.steps[c.path + z][0] / 2] |= vote;
                }
            }
        }
    }
    const Votes lower = ~Votes{} >> (DRAWS / 2);
    for (int e : inner) {
        const size_t lo = bare[e] ? DRAWS / 2 : (lost[e] & lower).count();
        const size_t hi = bare[e] ? DRAWS / 2 : (lost[e] & ~lower).count();
        left[e] += lo;
        right[e] += hi;
    }
    engine.clear();
}

// Compare the two half-panel rules. Half their discrepancy estimates
// the integration error at full resolution; refine the common rule until
// the RMS over internal edges reaches the precision used to screen rivals.
// This is a numerical convergence diagnostic, not a confidence interval.
template<int S> void branch_supports(TreeEngine<S>& engine, Tree& t, double ll, const vector<array<int, 2>>& places, size_t released = 0) {
    const Graph& g = engine.g;
    vector<int> inner;
    for (int e = 0; e < g.E; ++e) if (g.src[2 * e] >= g.n && g.src[2 * e + 1] >= g.n) inner.push_back(e);
    for (auto& e : t.edges) e.support = 1.0;
    if (inner.empty()) return;
    Resampling resampled(engine.data.weight);
    for (size_t panels = 1;; panels *= 2) {
        require(panels <= std::numeric_limits<size_t>::max() / (2 * DRAWS), "branch support integration panels overflow");
        vector<size_t> left(g.E), right(g.E);
        for (size_t k = 0; k < panels; ++k) {
            resampled.panel(k, panels);
#ifdef CLADON_CUDA
            engine.gpu.cached_resamp_ptr = nullptr;
#endif
            support_panel(engine, t, ll, places, inner, resampled, left, right, released);
        }
        double discrepancy = 0.0;
        const double total = (double)panels * DRAWS;
        for (int e : inner) {
            const double delta = ((double)left[e] - (double)right[e]) / total;
            discrepancy += delta * delta;
        }
        if (4.0 * DRAWS * discrepancy <= (double)inner.size()) {
            for (int e : inner) t.edges[e].support = 1.0 - (double)(left[e] + right[e]) / total;
            return;
        }
    }
}

} // namespace pathml
} // namespace cladon
