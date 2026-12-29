#pragma once
// =================================================================================================
// Bit-parallel Fitch parsimony over the informative sites; sites of one rate class are neighbours.
// =================================================================================================
#include "cladon_tree_engine.hpp"

namespace cladon {
namespace pathml {

typedef uint64_t Bits4 __attribute__((vector_size(32), aligned(32)));
typedef uint64_t Bits8 __attribute__((vector_size(64), aligned(64)));
struct Half { using B = Bits4; };            // what the processor handles at once
struct Full { using B = Bits8; };

// Vector population counts are an optional x86 instruction independent of AVX-512F.
#if CLADON_X86
#define CLADON_POPCNT __attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,avx2,fma,popcnt,avx512vpopcntdq"))) static
#else
#define CLADON_POPCNT static
#endif
struct Packed : Full {};
inline bool packed_cpu() {
#if CLADON_X86
    static const bool enabled = zmm_cpu() && __builtin_cpu_supports("avx512vpopcntdq");
    return enabled;
#else
    return false;
#endif
}

// Sets of possible states at many sites. Few states: one bit per site for every state, 64 sites in each of eight lanes.
template<int S> struct Planes {
    static constexpr int SITES = 512, GROUP = 64;              // of a word; sites that must be of one rate class
    struct alignas(64) Lanes { uint64_t v[8]; };
    using Word = array<Lanes, S>;
    static void put(Word& w, int site, int state) { for (int s = 0; s < S; ++s) if (state == s || state >= S) w[s].v[site / 64] |= uint64_t(1) << (site % 64); }
    static int observed(const Word& w) {
        int n = 0;
        for (int l = 0; l < 8; ++l) { uint64_t all = ~uint64_t(0); for (int s = 0; s < S; ++s) all &= w[s].v[l]; n += std::popcount(~all); }
        return n;
    }
    template<class X> struct Kernel {
        using B = typename X::B;
        static constexpr int N = sizeof(B) / 8, H = 8 / N;
        CLADON_INLINE const B& at(const Lanes& x, int h) { return reinterpret_cast<const B*>(x.v)[h]; }
        CLADON_INLINE B& at(Lanes& x, int h) { return reinterpret_cast<B*>(x.v)[h]; }
        CLADON_INLINE void count(B& x) {                       // sites set in every lane
            if constexpr (std::is_same_v<X, Packed>) {
                for (int i = 0; i < N; ++i) x[i] = std::popcount((uint64_t)x[i]);
                return;
            }
            x -= (x >> 1) & 0x5555555555555555ULL;
            x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
            x = (x + (x >> 4)) & 0x0f0f0f0f0f0f0f0fULL;
            x += x >> 8; x += x >> 16; x += x >> 32;
            x &= 0x7fULL;
        }
        CLADON_INLINE int total(const B* x, int from, int to) { const uint64_t* v = reinterpret_cast<const uint64_t*>(x); uint64_t s = 0; for (int j = from; j < to; ++j) s += v[j]; return (int)s; }
        CLADON_INLINE void merge(Word* o, const Word* x, const Word* y, int width) {
            for (int k = 0; k < width; ++k) for (int h = 0; h < H; ++h) {
                B ok{};
                for (int s = 0; s < S; ++s) ok |= at(x[k][s], h) & at(y[k][s], h);
                for (int s = 0; s < S; ++s) { const B p = at(x[k][s], h), q = at(y[k][s], h); at(o[k][s], h) = (p & q) | ((p | q) & ~ok); }
            }
        }
        CLADON_INLINE int insertion(const Word* x, const Word* left, const Word* right, int width) {
            B sum[H]{};
            for (int k = 0; k < width; ++k) for (int h = 0; h < H; ++h) {
                B any{}, exact{}, broad{};
                for (int s = 0; s < S; ++s) {
                    const B a = at(left[k][s], h), b = at(right[k][s], h), row = at(x[k][s], h);
                    any |= a & b; exact |= a & b & row; broad |= (a | b) & row;
                }
                B loss = ~(exact | (~any & broad));
                count(loss); sum[h] += loss;
            }
            return total(sum, 0, 8);
        }
        CLADON_INLINE int conflicts(const Word* x, const Word* y, int width) {
            B sum[H]{};
            for (int k = 0; k < width; ++k) for (int h = 0; h < H; ++h) {
                B ok{};
                for (int s = 0; s < S; ++s) ok |= at(x[k][s], h) & at(y[k][s], h);
                ok = ~ok;
                count(ok);
                sum[h] += ok;
            }
            return total(sum, 0, 8);
        }
        CLADON_INLINE void unite(Word* o, const Word* x, const Word* y, int width) {
            for (int k = 0; k < width; ++k) for (int h = 0; h < H; ++h)
                for (int s = 0; s < S; ++s) at(o[k][s], h) = at(x[k][s], h) | at(y[k][s], h);
        }
        CLADON_INLINE void match(Lanes* o, const Word* x, const Word* y, int width) {    // sites where x and y agree
            for (int k = 0; k < width; ++k) for (int h = 0; h < H; ++h) {
                B ok{};
                for (int s = 0; s < S; ++s) ok |= at(x[k][s], h) & at(y[k][s], h);
                at(o[k], h) = ok;
            }
        }
        template<bool Changing = false> CLADON_INLINE void reach(const Word* x, const Word* edge, const Word* above, const Word* original, const Lanes* home, int width, int classes, const int* from, Lanes* tmp, int* saved, int* lost) {
            B *more = reinterpret_cast<B*>(tmp), *less = more + width * H;
            for (int k = 0; k < width; ++k) for (int h = 0; h < H; ++h) {
                B can{}, altered{};
                for (int s = 0; s < S; ++s) {
                    can |= at(x[k][s], h) & at(edge[k][s], h);
                    if constexpr (Changing) altered |= at(above[k][s], h) ^ at(original[k][s], h);
                }
                if constexpr (Changing) can |= at(home[k], h) & altered;
                B p = can & ~at(home[k], h), q = at(home[k], h) & ~can;
                count(p); count(q);
                more[k * H + h] = p; less[k * H + h] = q;
            }
            for (int r = 0; r < classes; ++r) { saved[r] = total(more, from[r], from[r + 1]); lost[r] = total(less, from[r], from[r + 1]); }
        }
        // This incoming set is the original one. Every deeper joint set is then unchanged too.
        CLADON_INLINE void score(const Word* x, const Word* edge, const Lanes* home, int width, int classes, const int* from, Lanes* tmp, int* gain, int* diff) {
            B *more = reinterpret_cast<B*>(tmp), *less = more + width * H;
            for (int k = 0; k < width; ++k) for (int h = 0; h < H; ++h) {
                B now{};
                for (int s = 0; s < S; ++s) now |= at(x[k][s], h) & at(edge[k][s], h);
                B changed = now ^ at(home[k], h), better = now & changed;
                count(changed); count(better);
                more[k * H + h] = better; less[k * H + h] = changed;
            }
            for (int r = 0; r < classes; ++r) { diff[r] = total(less, from[r], from[r + 1]); gain[r] = 2 * total(more, from[r], from[r + 1]) - diff[r]; }
        }
        // Moves on to the edge behind which `behind` lies: out = sets of everything on its near side; what x would save there, by class.
        CLADON_INLINE void cross(Word* out, const Word* x, const Word* above, const Word* next, const Word* behind, const Lanes* home, int width, int classes, const int* from, Lanes* tmp, int* gain, int* diff) {
            B *more = reinterpret_cast<B*>(tmp), *less = more + width * H;
            for (int k = 0; k < width; ++k) for (int h = 0; h < H; ++h) {
                B both{};
                for (int s = 0; s < S; ++s) both |= at(above[k][s], h) & at(next[k][s], h);
                B ok{}, match{}, broad{};
                for (int s = 0; s < S; ++s) {
                    const B p = at(above[k][s], h), q = at(next[k][s], h), v = (p & q) | ((p | q) & ~both), w = at(behind[k][s], h), u = at(x[k][s], h);
                    at(out[k][s], h) = v;
                    ok |= v & w;
                    match |= u & v & w;
                    broad |= u & (v | w);
                }
                const B now = match | (~ok & broad);
                B changed = now ^ at(home[k], h), better = now & changed;
                count(changed); count(better);
                more[k * H + h] = better; less[k * H + h] = changed;
            }
            for (int r = 0; r < classes; ++r) { diff[r] = total(less, from[r], from[r + 1]); gain[r] = 2 * total(more, from[r], from[r + 1]) - diff[r]; }
        }
    };
};

// One guard bit above each site's S state bits. Adding the state-bit
// mask sets that guard iff a state was present, without a carry to the
// next site. On proteins this fits three positions in each uint64_t.
template<int S> struct Masks {
    static constexpr int STEP = S + 1, DIGITS = 64 / STEP;
    static_assert(DIGITS > 0);
    static constexpr int SITES = 8 * DIGITS, GROUP = SITES;
    static constexpr uint64_t ANY = (uint64_t(1) << S) - 1;
    static constexpr uint64_t ONES = [] {
        uint64_t val = 0;
        for (int i = 0; i < DIGITS; ++i) val |= uint64_t(1) << (i * STEP);
        return val;
    }();
    static constexpr uint64_t USED = ONES * ANY, FLAG = ONES << S;
    struct alignas(64) Lanes { uint64_t v[8]; };
    using Word = Lanes;
    static void put(Word& w, int site, int state) {
        const uint64_t x = state < S ? uint64_t(1) << state : ANY;
        w.v[site / DIGITS] |= x << ((site % DIGITS) * STEP);
    }
    static int observed(const Word& w) {
        int n = 0;
        for (uint64_t x : w.v) n += std::popcount((((~x) & USED) + USED) & FLAG);
        return n;
    }

    template<class X> struct Kernel {
        using M = typename X::B;
        static constexpr int N = sizeof(M) / 8, H = 8 / N;
        CLADON_INLINE const M& at(const Lanes& x, int h) { return reinterpret_cast<const M*>(x.v)[h]; }
        CLADON_INLINE M& at(Lanes& x, int h) { return reinterpret_cast<M*>(x.v)[h]; }
        CLADON_INLINE int total(const M& x) { uint64_t s = 0; for (int j = 0; j < N; ++j) s += x[j]; return (int)s; }
        CLADON_INLINE M present(const M& x) { return (x + USED) & FLAG; }
        CLADON_INLINE M join(const M& p, const M& q) {
            const M both = p & q, guard = present(both);
            const M nonempty = guard - (guard >> S);
            return both | ((p | q) & ~nonempty);
        }
        CLADON_INLINE M count(const M& p_in) {
            M p = p_in;
            if constexpr (std::is_same_v<X, Packed>) {
                for (int i = 0; i < N; ++i) p[i] = std::popcount((uint64_t)p[i]);
                return p;
            } else {
                M out{};
                for (int i = 0; i < DIGITS; ++i) out += (p >> (i * STEP + S)) & 1;
                return out;
            }
        }
        CLADON_INLINE void merge(Word* o, const Word* x, const Word* y, int width) {
            for (int k = 0; k < width; ++k) for (int h = 0; h < H; ++h) at(o[k], h) = join(at(x[k], h), at(y[k], h));
        }
        CLADON_INLINE int insertion(const Word* x, const Word* left, const Word* right, int width) {
            M missing{};
            for (int k = 0; k < width; ++k) for (int h = 0; h < H; ++h)
                missing += count(present(at(x[k], h) & join(at(left[k], h), at(right[k], h))) ^ FLAG);
            return total(missing);
        }
        CLADON_INLINE int conflicts(const Word* x, const Word* y, int width) {
            M n{};
            for (int k = 0; k < width; ++k) for (int h = 0; h < H; ++h) n += count(present(at(x[k], h) & at(y[k], h)) ^ FLAG);
            return total(n);
        }
        CLADON_INLINE void unite(Word* o, const Word* x, const Word* y, int width) {
            for (int k = 0; k < width; ++k) for (int h = 0; h < H; ++h) at(o[k], h) = at(x[k], h) | at(y[k], h);
        }
        CLADON_INLINE void match(Lanes* o, const Word* x, const Word* y, int width) {
            for (int k = 0; k < width; ++k) for (int h = 0; h < H; ++h) at(o[k], h) = present(at(x[k], h) & at(y[k], h));
        }
        template<bool Changing = false> CLADON_INLINE void reach(const Word* x, const Word* edge, const Word* above, const Word* original, const Lanes* home, int, int classes, const int* from, Lanes*, int* saved, int* lost) {
            for (int r = 0; r < classes; ++r) {
                M p{}, q{};
                for (int k = from[r]; k < from[r + 1]; ++k) for (int h = 0; h < H; ++h) {
                    M can = present(at(x[k], h) & at(edge[k], h));
                    if constexpr (Changing) can |= at(home[k], h) & present(at(above[k], h) ^ at(original[k], h));
                    p += count(can & ~at(home[k], h));
                    q += count(at(home[k], h) & ~can);
                }
                saved[r] = total(p); lost[r] = total(q);
            }
        }
        CLADON_INLINE void score(const Word* x, const Word* edge, const Lanes* home, int, int classes, const int* from, Lanes*, int* gain, int* diff) {
            for (int r = 0; r < classes; ++r) {
                M p{}, q{};
                for (int k = from[r]; k < from[r + 1]; ++k) for (int h = 0; h < H; ++h) {
                    const M now = present(at(x[k], h) & at(edge[k], h)), changed = now ^ at(home[k], h);
                    q += count(changed); p += count(now & changed);
                }
                diff[r] = total(q); gain[r] = (int)(2LL * total(p) - diff[r]);
            }
        }
        CLADON_INLINE void cross(Word* out, const Word* x, const Word* above, const Word* next, const Word* behind, const Lanes* home, int, int classes, const int* from, Lanes*, int* gain, int* diff) {
            for (int r = 0; r < classes; ++r) {
                M p{}, q{};
                for (int k = from[r]; k < from[r + 1]; ++k) for (int h = 0; h < H; ++h) {
                    const M v = join(at(above[k], h), at(next[k], h));
                    at(out[k], h) = v;
                    const M now = present(at(x[k], h) & join(v, at(behind[k], h))), changed = now ^ at(home[k], h);
                    q += count(changed); p += count(now & changed);
                }
                diff[r] = total(q); gain[r] = (int)(2LL * total(p) - diff[r]);
            }
        }
    };
};

template<int S> struct Fitch {
    using Sets = std::conditional_t<S <= 4, Planes<S>, Masks<S>>;
    using Word = typename Sets::Word;
    using Lanes = typename Sets::Lanes;
    const Data<S>& a;
    int n, width = 0;                                 // words that hold all sites
    Graph g;
    vector<int> informative;                          // patterns, repeated as often as they occur
    vector<uint8_t> group;                            // rate class of each of them in the present order
    int classes = 1;
    array<int, RATES + 1> from{};                     // where every class starts, in groups of sites
    AlignedArray<Word> leaves;
    WorkSpace local;
    WorkSpace& scratch;
    Word *f = nullptr, *profile = nullptr;
    vector<int> taxa;                                 // taxa behind every directed edge
    vector<const Word*> msg;

    // Root at edge zero. Each entered internal vertex owns the two edges
    // below it; a depth-first subtree occupies [first[edge], end).
    struct Region { int edge, end; array<int, 2> below; };
    vector<int> first;
    vector<Region> regions;
    Word* at(int k, int field) const { return profile + (3 * (size_t)k + field) * width; }
    void catalogue() {
        first.assign(2 * g.E, -1);
        regions.clear(); regions.reserve(g.n - 2);
        vector<int> stack{0, 1};
        while (!stack.empty()) {
            const int d = stack.back(); stack.pop_back();
            if (g.src[d] < n) continue;
            first[d] = (int)regions.size();
            regions.push_back({d, first[d] + taxa[d] - 1, g.child[d]});
            for (int z : g.child[d]) stack.push_back(z);
        }
    }

    // A search restricted to changed placements needs neither the scores of
    // unchanged edges nor their states in the upper bound for that region.
    vector<int> many;
    void select_edges(const uint8_t* keep) {
        many.assign(regions.size(), 0);
        for (int k = (int)regions.size(); k-- > 0;) {
            Word* out = at(k, 0);
            auto include = [&](const Word* w, int count) {
                if (many[k] == 0) std::memcpy(out, w, width * sizeof(Word));
                else for (int j = 0; j < width; ++j) {
                    if constexpr (S <= 4) for (int i = 0; i < S; ++i) for (int l = 0; l < 8; ++l) out[j][i].v[l] |= w[j][i].v[l];
                    else for (int l = 0; l < 8; ++l) out[j].v[l] |= w[j].v[l];
                }
                many[k] += count;
            };
            for (int i = 0; i < 2; ++i) {
                const int z = regions[k].below[i], p = first[z];
                if (keep[z]) include(at(k, i + 1), 1);
                if (p >= 0 && many[p]) include(at(p, 0), many[p]);
            }
        }
    }

    explicit Fitch(const Data<S>& a0, WorkSpace* pool = nullptr) : a(a0), n(a.n), scratch(pool ? *pool : local) {
        for (int s = 0; s < a.p; ++s) {
            array<int, S> c{}; uint32_t common = Data<S>::full;
            for (int i = 0; i < n; ++i) {
                uint32_t m = a.get(i, s); common &= m;
                if (m != Data<S>::full && std::has_single_bit(m)) ++c[std::countr_zero(m)];
            }
            if (common) continue;
            if (std::count_if(c.begin(), c.end(), [](int x) { return x >= 2; }) < 2) continue;
            for (int k = 0; k < a.weight[s]; ++k) informative.push_back(s);
        }
        msg.resize(2 * (2 * n - 3));
        arrange(nullptr);
    }

    // The next sweep begins with arrange(), which reconstructs these
    // tables from the observations and current rate assignments. Pass
    // their actual byte count to the next user of the same memory.
    size_t release() {
        const size_t space = leaves.room * sizeof(Word) + scratch.bytes.room;
        leaves.clear(); scratch.clear();
        f = profile = nullptr;
        many.clear(); regions.clear(); first.clear(); width = 0;
        return space;
    }

    // Brings the sites of every rate class together. modal: class of every pattern (none: all alike).
    void arrange(const uint8_t* modal) {
        constexpr int GROUP = Sets::GROUP, SITES = Sets::SITES;
        const int used = (int)informative.size();
        vector<uint8_t> now(used, 0);
        if (modal) for (int j = 0; j < used; ++j) now[j] = modal[informative[j]];
        if (width && now == group && classes == (modal ? RATES : 1)) return;
        group = std::move(now);
        classes = modal ? RATES : 1;
        array<int, RATES> count{}, next;
        for (uint8_t r : group) ++count[r];
        from = {};
        for (int r = 0; r < RATES; ++r) { from[r + 1] = from[r] + (count[r] + GROUP - 1) / GROUP; next[r] = from[r] * GROUP; }
        width = std::max(1, (from[RATES] * GROUP + SITES - 1) / SITES);
        vector<int> at((size_t)width * SITES, -1);    // pattern at every place
        for (int j = 0; j < used; ++j) at[next[group[j]]++] = informative[j];
        leaves.size((size_t)n * width);
#ifdef _OPENMP
        #pragma omp parallel for schedule(static)
#endif
        for (int i = 0; i < n; ++i) {
            const uint8_t* row = a.obs.data() + (size_t)i * a.p;
            Word* o = leaves.get() + (size_t)i * width;
            std::memset((void*)o, 0, sizeof(Word) * width);
            for (int k = 0; k < width; ++k) for (int j = 0; j < SITES; ++j) { const int c = at[(size_t)k * SITES + j]; Sets::put(o[k], j, c < 0 ? S : row[c]); }
        }
    }

    template<class X> CLADON_INLINE void both_ways_impl(Fitch& q) {
        // A terminal direction refers to its row in leaves; each of the
        // n - 2 internal vertices has exactly three other directions.
        // Three messages, one regional union and two child joins for
        // every internal vertex. No separate observed-state directions.
        const size_t inside = (size_t)(q.n - 2) * q.width;
        q.f = q.scratch.template begin<Word>(6 * inside);
        q.profile = q.f + 3 * inside;
        Word* next = q.f;
        for (int d : q.g.order) {
            const int u = q.g.src[d];
            if (u < q.n) { q.msg[d] = q.leaves.get() + (size_t)u * q.width; continue; }
            const auto [x, y] = q.g.child[d];
            Word* o = next; next += q.width;
            Sets::template Kernel<X>::merge(o, q.msg[x], q.msg[y], q.width);
            q.msg[d] = o;
        }
    }
    template<class X> CLADON_INLINE int length_impl(const Fitch& q) {
        int sum = Sets::template Kernel<X>::conflicts(q.msg[0], q.msg[1], q.width);
        for (int k = 0; k <= q.g.E; ++k) {
            const int d = q.g.order[k];
            if (q.g.src[d] >= q.n) sum += Sets::template Kernel<X>::conflicts(q.msg[q.g.child[d][0]], q.msg[q.g.child[d][1]], q.width);
        }
        return sum;
    }
    template<class X> CLADON_INLINE void seen_impl(Fitch& q) {
        using K = typename Sets::template Kernel<X>;
        // Each edge has the Fitch set of a hypothetical join there. Store the
        // sitewise union over all such sets in each descendant region. Wherever
        // a state is absent from the union, no candidate in it can use it.
        for (int k = (int)q.regions.size(); k-- > 0;) {
            const auto below = q.regions[k].below;
            for (int i = 0; i < 2; ++i) {
                const int z = below[i];
                K::merge(q.at(k, i + 1), q.msg[z], q.msg[z ^ 1], q.width);
            }
            Word* both = q.at(k, 0);
            K::unite(both, q.at(k, 1), q.at(k, 2), q.width);
            for (int z : below) if (q.first[z] >= 0) K::unite(both, both, q.at(q.first[z], 0), q.width);
        }
    }
    template<class X> CLADON_INLINE void merge_impl(Word* o, const Word* x, const Word* y, int width) { Sets::template Kernel<X>::merge(o, x, y, width); }
    template<class X> CLADON_INLINE int conflicts_impl(const Word* x, const Word* y, int width) { return Sets::template Kernel<X>::conflicts(x, y, width); }
#define CLADON_THREE(NAME, RESULT, PARAMS, ARGS) \
    CLADON_ZMM RESULT NAME##_zmm PARAMS { return NAME##_impl<Full> ARGS; } \
    CLADON_YMM RESULT NAME##_ymm PARAMS { return NAME##_impl<Half> ARGS; } \
    static RESULT NAME##_base PARAMS { return NAME##_impl<Half> ARGS; } \
    static RESULT NAME PARAMS { return zmm_cpu() ? NAME##_zmm ARGS : ymm_cpu() ? NAME##_ymm ARGS : NAME##_base ARGS; }
    CLADON_THREE(merge, void, (Word* o, const Word* x, const Word* y, int width), (o, x, y, width))
    CLADON_THREE(conflicts, int, (const Word* x, const Word* y, int width), (x, y, width))
    CLADON_THREE(both_ways, void, (Fitch& q), (q))
    CLADON_THREE(length, int, (const Fitch& q), (q))
    CLADON_THREE(seen, void, (Fitch& q), (q))
#undef CLADON_THREE

    void refresh(const Tree& t) { g.reset(t); both_ways(*this); }
    int length() const { return length(*this); }
    // Count the descendants and form the regional midpoint unions.
    void survey() {
        taxa.assign(2 * g.E, 1);
        for (int d : g.order) if (g.src[d] >= n) taxa[d] = taxa[g.child[d][0]] + taxa[g.child[d][1]];
        catalogue();
        seen(*this);
    }
};

template<int S> struct ParsimonyKernels {
    using Sets = typename Fitch<S>::Sets;
    using Word = typename Fitch<S>::Word;
    using Lanes = typename Fitch<S>::Lanes;
    struct Hit { int z, from; int gain[RATES], diff[RATES]; };  // changes saved on edge z, and sites whose cost differs, by class; the edge before z
    struct Arena {
        struct Item { int y, level; const Word* above; };
        vector<Item> stack;
        const uint8_t *wanted = nullptr, *touched = nullptr;
        std::deque<AlignedArray<Word>> level;                 // state sets of everything outside the current subtree, by depth
        AlignedArray<Lanes> home, tmp;                        // sites without a change on the moved branch today
        Word* at(int k, int width) { while ((int)level.size() <= k) level.emplace_back(); level[k].size(width); return level[k].get(); }
    };

    // What regrafting subtree d can gain at best on any edge of some part of the tree: sites that may be saved and sites that must be lost,
    // by class.
    struct Bound { int saved[RATES], lost[RATES]; };

    // Calls emit for every edge outside subtree d, except in parts of the tree that skip(y, bound) turns down: the edges behind y. bound()
    // is computed on demand from the attainable midpoint states in that region.
    template<class X, class Skip, class Emit>
    CLADON_INLINE void scan_impl(const Fitch<S>& f, int d, Arena& mem, Skip& skip, Emit& emit) {
        using K = typename Sets::template Kernel<X>;
        const Graph& g = f.g;
        const auto [a, b] = g.child[d ^ 1];
        const Word* x = f.msg[d];
        const int W = f.width, classes = f.classes;
        mem.home.size(W); mem.tmp.size(2 * W);
        Lanes *home = mem.home.get(), *tmp = mem.tmp.get();
        K::match(home, x, f.msg[d ^ 1], W);
        mem.stack.clear();
        // Both sides of the junction, depth first. An item is an edge to look behind, with the state sets of everything on its near
        // side. One child is finished with its whole subtree before the other starts, so each needs one buffer per depth.
        for (int side = 0; side < 2; ++side) mem.stack.push_back({side ? a : b, 0, f.msg[side ? b : a]});
        while (!mem.stack.empty()) {
            const auto item = mem.stack.back();
            const int y = item.y, depth = item.level;
            const Word* const above = item.above;
            mem.stack.pop_back();
            if (g.src[y] < g.n || (mem.wanted && !mem.touched[y])) continue;
            // No further message can change after the arriving set is restored:
            // every remaining join has exactly the same two operands. Walk that
            // region directly, retaining the same candidate and pruning rules.
            const int first = f.first[y];
            if (first >= 0 && !std::memcmp(above, f.msg[y ^ 1], (size_t)(S <= 4 ? W : f.from[classes]) * sizeof(Word))) {
                const int end = f.regions[first].end;
                for (int k = first; k < end;) {
                    const auto& a = f.regions[k];
                    if (mem.wanted && !f.many[k]) { k = a.end; continue; }
                    const Word* edge = f.at(k, 0);
                    const auto limit = [&]() __attribute__((always_inline)) {
                        Bound best{};
                        K::reach(x, edge, nullptr, nullptr, home, W, classes, f.from.data(), tmp, best.saved, best.lost);
                        return best;
                    };
                    if ((!mem.wanted || f.many[k] > 1) && skip(a.edge, limit)) { k = a.end; continue; }
                    for (int j = 0; j < 2; ++j) {
                        if (mem.wanted && !mem.wanted[a.below[j]]) continue;
                        Hit hit{a.below[j], a.edge, {}, {}};
                        K::score(x, f.at(k, j + 1), home, W, classes, f.from.data(), tmp, hit.gain, hit.diff);
                        emit(hit);
                    }
                    ++k;
                }
                continue;
            }
            // At a mismatching site, removal saves one change. Every optimum
            // after removal extends to an optimum of the original tree by
            // paying at most one change to restore d. Hence a new match must
            // already occur in the original midpoint union. At matching sites
            // count a loss only when the incoming state set is unchanged.
            if (first >= 0) {
                const auto bound = [&]() __attribute__((always_inline)) {
                    Bound most{};
                    K::template reach<true>(x, f.at(first, 0), above, f.msg[y ^ 1], home, W, classes, f.from.data(), tmp, most.saved, most.lost);
                    return most;
                };
                if (skip(y, bound)) continue;
            }
            const auto kids = g.child[y];
            for (int i = 0; i < 2; ++i) {
                const int z = kids[i];
                if (mem.wanted && !mem.wanted[z] && !mem.touched[z]) continue;
                Word* out = mem.at(2 * depth + i, W);
                if (mem.wanted && !mem.wanted[z]) K::merge(out, above, f.msg[kids[1 - i]], W);
                else {
                    Hit hit{z, y, {}, {}};
                    K::cross(out, x, above, f.msg[kids[1 - i]], f.msg[z], home, W, classes, f.from.data(), tmp, hit.gain, hit.diff);
                    emit(hit);
                }
                if (g.src[z] >= g.n) mem.stack.push_back({z, depth + 1, out});
            }
        }
    }
    template<class Skip, class Emit> CLADON_POPCNT void scan_packed(const Fitch<S>& f, int d, Arena& mem, Skip& skip, Emit& emit) { scan_impl<Packed>(f, d, mem, skip, emit); }
    template<class Skip, class Emit> CLADON_ZMM void scan_zmm(const Fitch<S>& f, int d, Arena& mem, Skip& skip, Emit& emit) { scan_impl<Full>(f, d, mem, skip, emit); }
    template<class Skip, class Emit> CLADON_YMM void scan_ymm(const Fitch<S>& f, int d, Arena& mem, Skip& skip, Emit& emit) { scan_impl<Half>(f, d, mem, skip, emit); }
    template<class Skip, class Emit> static void scan(const Fitch<S>& f, int d, Arena& mem, Skip&& skip, Emit&& emit) {
        if (packed_cpu()) scan_packed(f, d, mem, skip, emit); else if (zmm_cpu()) scan_zmm(f, d, mem, skip, emit); else if (ymm_cpu()) scan_ymm(f, d, mem, skip, emit); else scan_impl<Half>(f, d, mem, skip, emit);
    }

    // Edge that costs least at insertion. On ties choose the lower edge id.
    struct Place { int cost, edge; };
    // A depth-first sequence of edges is stable under insertion: one edge
    // becomes three consecutive edges. Keep intervals of that sequence
    // in one cache line of edge ids each. Their midpoint unions give exact
    // lower bounds; every edge in an admissible interval is scored.
    struct Growth {
        static constexpr int capacity = alignof(Word) / sizeof(int);
        // After splitting, each group has at least capacity/2 entries;
        // at most the initial group can have fewer. Preallocate its unions.
        struct Group { array<int, capacity> edges; int size = 0, least = 0; bool dirty = false; };
        const int width;
        const vector<Word*>& direction;
        AlignedArray<Word> joined;
        vector<int> which, todo;
        vector<uint8_t> right;
        vector<Group> groups;
        AlignedArray<Word> tree;
        Growth(int n, int w, const vector<Word*>& d) : width(w), direction(d), joined(w), which(2 * n - 3), right(2 * n - 3), groups(1),
            tree((size_t)(1 + (2 * n - 3) / (capacity / 2)) * w) {
            // Root at tip zero. If the first endpoint of e is nearer the
            // root, e becomes (e, pendant, new); otherwise reverse it.
            right[0] = 1;
            groups[0].edges = {0, 1, 2}; groups[0].size = 3; touch(0);
        }
        const Word* entry(int e) {
            Fitch<S>::merge(joined.get(), direction[2 * e], direction[2 * e + 1], width);
            return joined.get();
        }
        Word* cover(int i) const { return tree.get() + (size_t)i * width; }
        void touch(int e) {
            const int i = which[e];
            if (!groups[i].dirty) { groups[i].dirty = true; todo.push_back(i); }
        }
        void split(int e, int f, int h) {
            const int i = which[e], n = groups[i].size + 2;
            array<int, capacity + 2> row;
            int k = 0;
            for (int j = 0; j < n - 2; ++j) {
                int u = groups[i].edges[j];
                if (u == e) {
                    row[k++] = right[e] ? e : f;
                    row[k++] = h;
                    u = right[e] ? f : e;
                }
                row[k++] = u;
            }
            right[f] = right[e]; right[h] = 1;
            auto assign = [&](int dst, int from, int to) {
                auto& r = groups[dst]; r.size = to - from;
                std::copy(row.begin() + from, row.begin() + to, r.edges.begin());
                for (int j = from; j < to; ++j) which[row[j]] = dst;
                touch(row[from]);
            };
            if (n <= capacity) assign(i, 0, n);
            else {
                assign(i, 0, n / 2);
                groups.emplace_back();
                assign((int)groups.size() - 1, n / 2, n);
            }
        }
        void rebuild() {
            const size_t bytes = width * sizeof(Word);
            for (int i : todo) {
                auto& v = groups[i]; v.dirty = false;
                unsigned char* p = reinterpret_cast<unsigned char*>(cover(i));
                v.least = v.edges[0]; std::memcpy(p, entry(v.least), bytes);
                for (int j = 1; j < v.size; ++j) {
                    v.least = std::min(v.least, v.edges[j]);
                    const auto* row = reinterpret_cast<const unsigned char*>(entry(v.edges[j]));
                    for (size_t k = 0; k < bytes; ++k) p[k] |= row[k];
                }
            }
            todo.clear();
        }
        static bool ahead(Place a, Place b) { return a.cost != b.cost ? a.cost < b.cost : a.edge < b.edge; }
        vector<int> cost;
        template<class X> CLADON_INLINE Place nearest_range(Growth& q, const Word* x, int first, int last, int seed) {
            using K = typename Sets::template Kernel<X>;
            if (seed < 0) {
                Place pick{std::numeric_limits<int>::max(), std::numeric_limits<int>::max()};
                for (int i = first; i < last; ++i) {
                    q.cost[i] = K::conflicts(q.cover(i), x, q.width);
                    if (ahead({q.cost[i], i}, pick)) pick = {q.cost[i], i};
                }
                return pick;
            }
            Place best{std::numeric_limits<int>::max(), std::numeric_limits<int>::max()};
            auto refine = [&](int i) __attribute__((always_inline)) {
                const auto& v = q.groups[i];
                if (!ahead({q.cost[i], v.least}, best)) return;
                for (int j = 0; j < v.size; ++j) {
                    const int z = v.edges[j];
                    const Place p{K::insertion(x, q.direction[2 * z], q.direction[2 * z + 1], q.width), z};
                    if (ahead(p, best)) best = p;
                }
            };
            refine(seed);
            for (int i = first; i < last; ++i) if (i != seed) refine(i);
            return best;
        }
        CLADON_POPCNT Place choose_packed(Growth& q, const Word* x, int a, int b, int s) { return nearest_range<Packed>(q, x, a, b, s); }
        CLADON_ZMM Place choose_zmm(Growth& q, const Word* x, int a, int b, int s) { return nearest_range<Full>(q, x, a, b, s); }
        CLADON_YMM Place choose_ymm(Growth& q, const Word* x, int a, int b, int s) { return nearest_range<Half>(q, x, a, b, s); }
        static Place choose_base(Growth& q, const Word* x, int a, int b, int s) { return nearest_range<Half>(q, x, a, b, s); }
        Place nearest(const Word* x, [[maybe_unused]] int count) {
            rebuild(); cost.resize(groups.size());
            Place best{std::numeric_limits<int>::max(), std::numeric_limits<int>::max()}, seed = best;
            const auto run = packed_cpu() ? choose_packed : zmm_cpu() ? choose_zmm : ymm_cpu() ? choose_ymm : choose_base;
#ifdef _OPENMP
            #pragma omp parallel if ((size_t)count * width * S > 32768)
#endif
            {
                const size_t id = worker();
#ifdef _OPENMP
                const size_t nt = omp_get_num_threads();
#else
                const size_t nt = 1;
#endif
                const int begin = (int)(id * groups.size() / nt), end = (int)((id + 1) * groups.size() / nt);
                const auto s = run(*this, x, begin, end, -1);
#ifdef _OPENMP
                #pragma omp critical
#endif
                if (ahead(s, seed)) seed = s;
#ifdef _OPENMP
                #pragma omp barrier
#endif
                const auto p = run(*this, x, begin, end, seed.edge);
#ifdef _OPENMP
                #pragma omp critical
#endif
                if (ahead(p, best)) best = p;
            }
            return best;
        }
    };
};

#undef CLADON_POPCNT

} // namespace pathml
} // namespace cladon
