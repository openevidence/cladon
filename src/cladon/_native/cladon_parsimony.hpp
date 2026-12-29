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
    template<class X, bool Local = false> struct Kernel {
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

    // A digit contains the symbols observed at this site, plus one
    // symbol for the remaining alphabet if not all states were seen.
    // Unobserved states always occur together, even after a Fitch join.
    struct Digit {
        uint64_t low, top;
        int shift;
        size_t start;
        static Digit make(int size, size_t first) {
            const int bits = std::min(S, 64 / size);
            uint64_t unit = 0;
            for (int i = 0; i < size; ++i) unit |= uint64_t{1} << (i * bits);
            const uint64_t top = unit << (bits - 1);
            return {top - unit, top, bits - 1, first};
        }
    };

    // A full query state set matches every possible state. Its cost,
    // the cost at home and the optimistic bound all coincide exactly.
    // Keep maximal runs of words containing at least one constraint.
    struct Regions {
        struct Range { int begin, end; };
        vector<Range> spans;
        const Digit* digit = nullptr;
        array<int, RATES + 1> link{};
        bool live(const Word& w, int k) const {
            const auto mask = digit ? digit[k].low | digit[k].top : USED;
            for (auto u : w.v) if (u != mask) return true;
            return false;
        }
        void collect(const Word* x, int n, const int* by_class) {
            spans.clear();
            for (int r = 0; r < n; ++r) {
                int k = by_class[r], hi = by_class[r + 1];
                while (k < hi) {
                    while (k < hi && !live(x[k], k)) ++k;
                    const int lo = k;
                    while (k < hi && live(x[k], k)) ++k;
                    if (k != lo) spans.push_back({lo, k});
                }
                link[r + 1] = (int)spans.size();
            }
        }
        bool same(const Word* a, const Word* b) const {
            for (const auto& [i, j] : spans)
                if (std::memcmp(a + i, b + i, (size_t)(j - i) * sizeof(Word))) return false;
            return true;
        }
    };
    template<class X, bool Local = false> struct Kernel {
        using M = typename X::B;
        static constexpr int N = sizeof(M) / 8, H = 8 / N;
        CLADON_INLINE const M& at(const Lanes& x, int h) { return reinterpret_cast<const M*>(x.v)[h]; }
        CLADON_INLINE M& at(Lanes& x, int h) { return reinterpret_cast<M*>(x.v)[h]; }
        CLADON_INLINE int total(const M& x) { uint64_t s = 0; for (int j = 0; j < N; ++j) s += x[j]; return (int)s; }
        // The high state bit doubles as the carry bit for the lower
        // bits. No carry can reach the next digit.
        CLADON_INLINE M present(const M& x, const Digit* digit, int k) {
            if constexpr (Local) {
                const auto& d = digit[k];
                return (x | ((x & d.low) + d.low)) & d.top;
            }
            return (x + USED) & FLAG;
        }
        CLADON_INLINE M join(const M& p, const M& q, const Digit* digit, int k) {
            const M both = p & q, guard = present(both, digit, k);
            M nonempty = guard - (guard >> (Local ? digit[k].shift : S));
            if constexpr (Local) nonempty |= guard;
            return both | ((p | q) & ~nonempty);
        }
        CLADON_INLINE M count(const M& p_in) {
            M p = p_in;
            if constexpr (Local || std::is_same_v<X, Packed>) {
                for (int i = 0; i < N; ++i) p[i] = std::popcount((uint64_t)p[i]);
                return p;
            } else {
                M out{};
                for (int i = 0; i < DIGITS; ++i) out += (p >> (i * STEP + S)) & 1;
                return out;
            }
        }
        CLADON_INLINE void merge(Word* o, const Word* x, const Word* y, int width, const Digit* digits = nullptr) {
            for (int k = 0; k < width; ++k) for (int h = 0; h < H; ++h) at(o[k], h) = join(at(x[k], h), at(y[k], h), digits, k);
        }
        CLADON_INLINE int insertion(const Word* x, const Word* left, const Word* right, int width) {
            M missing{};
            for (int k = 0; k < width; ++k) for (int h = 0; h < H; ++h)
                missing += count(present(at(x[k], h) & join(at(left[k], h), at(right[k], h), nullptr, k), nullptr, k) ^ FLAG);
            return total(missing);
        }
        CLADON_INLINE int conflicts(const Word* x, const Word* y, int width, const Digit* digits = nullptr) {
            M n{};
            for (int k = 0; k < width; ++k) for (int h = 0; h < H; ++h) n += count(present(at(x[k], h) & at(y[k], h), digits, k) ^ (Local ? digits[k].top : FLAG));
            return total(n);
        }
        CLADON_INLINE void unite(Word* o, const Word* x, const Word* y, int width) {
            for (int k = 0; k < width; ++k) for (int h = 0; h < H; ++h) at(o[k], h) = at(x[k], h) | at(y[k], h);
        }
        CLADON_INLINE void match(Lanes* o, const Word* x, const Word* y, int width, const Digit* digits = nullptr) {
            for (int k = 0; k < width; ++k) for (int h = 0; h < H; ++h) at(o[k], h) = present(at(x[k], h) & at(y[k], h), digits, k);
        }
        template<bool Changing = false> CLADON_INLINE void reach(const Word* x, const Word* edge, const Word* above, const Word* original, const Lanes* home, int, int classes, const Regions* spans, Lanes*, int* saved, int* lost) {
            for (int r = 0; r < classes; ++r) {
                M p{}, q{};
                for (int m = spans->link[r]; m < spans->link[r + 1]; ++m)
                    for (int k = spans->spans[m].begin; k < spans->spans[m].end; ++k) for (int h = 0; h < H; ++h) {
                    M can = present(at(x[k], h) & at(edge[k], h), spans->digit, k);
                    if constexpr (Changing) can |= at(home[k], h) & present(at(above[k], h) ^ at(original[k], h), spans->digit, k);
                    p += count(can & ~at(home[k], h));
                    q += count(at(home[k], h) & ~can);
                }
                saved[r] = total(p); lost[r] = total(q);
            }
        }
        CLADON_INLINE void score(const Word* x, const Word* edge, const Lanes* home, int, int classes, const Regions* spans, Lanes*, int* gain, int* diff,const Word* other=nullptr) {
            for (int r = 0; r < classes; ++r) {
                M p{}, q{};
                for (int m = spans->link[r]; m < spans->link[r + 1]; ++m)
                    for (int k = spans->spans[m].begin; k < spans->spans[m].end; ++k) for (int h = 0; h < H; ++h) {
                    M value = at(edge[k], h);
                    if constexpr (Local) value = join(value, at(other[k], h), spans->digit, k);
                    else if (other) value |= at(other[k], h);
                    const M now = present(at(x[k], h) & value, spans->digit, k), changed = now ^ at(home[k], h);
                    q += count(changed); p += count(now & changed);
                }
                diff[r] = total(q); gain[r] = (int)(2LL * total(p) - diff[r]);
            }
        }
        CLADON_INLINE void cross(Word* out, const Word* x, const Word* above, const Word* next, const Word* behind, const Lanes* home, int, int classes, const Regions* spans, Lanes*, int* gain, int* diff) {
            for (int r = 0; r < classes; ++r) {
                M p{}, q{};
                for (int m = spans->link[r]; m < spans->link[r + 1]; ++m)
                    for (int k = spans->spans[m].begin; k < spans->spans[m].end; ++k) for (int h = 0; h < H; ++h) {
                    const M v = join(at(above[k], h), at(next[k], h), spans->digit, k);
                    at(out[k], h) = v;
                    const M now = present(at(x[k], h) & join(v, at(behind[k], h), spans->digit, k), spans->digit, k), changed = now ^ at(home[k], h);
                    q += count(changed); p += count(now & changed);
                }
                diff[r] = total(q); gain[r] = (int)(2LL * total(p) - diff[r]);
            }
        }
        // Both candidate midpoints depend on precisely the same five
        // external words. Form them in one pass, retaining an outgoing
        // message only where an internal vertex still consumes it.
        template<class Hit>
        CLADON_INLINE void siblings(Word* left, Word* right, const Word* x, const Word* above,
                                   const Word* a, const Word* b, const Lanes* home,
                                   int classes, const Regions* spans, Hit& l, Hit& r) {
            for (int t = 0; t < classes; ++t) {
                M lp{}, lq{}, rp{}, rq{};
                for (int m = spans->link[t]; m < spans->link[t + 1]; ++m)
                    for (int k = spans->spans[m].begin; k < spans->spans[m].end; ++k) for (int h = 0; h < H; ++h) {
                    const M z = at(x[k], h), old = at(home[k], h), v = at(above[k], h);
                    const M av = at(a[k], h), bv = at(b[k], h);
                    const M u = join(v, bv, spans->digit, k), w = join(v, av, spans->digit, k);
                    if (left) at(left[k], h) = u;
                    if (right) at(right[k], h) = w;
                    const M lm = present(z & join(u, av, spans->digit, k), spans->digit, k),
                            rm = present(z & join(w, bv, spans->digit, k), spans->digit, k);
                    lq += count(lm ^ old); lp += count(lm & ~old);
                    rq += count(rm ^ old); rp += count(rm & ~old);
                }
                l.diff[t] = total(lq); l.gain[t] = (int)(2LL * total(lp) - l.diff[t]);
                r.diff[t] = total(rq); r.gain[t] = (int)(2LL * total(rp) - r.diff[t]);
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
    size_t cache = std::numeric_limits<size_t>::max();
    bool compact() const {
        // Leaves, then three directions, two midpoints and one
        // regional union per internal vertex in the dense layout.
        const size_t rows = n + 6 * (size_t)(n - 2);
        return S > 4 && (promoted() || rows * width > cache / sizeof(Word));
    }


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

    // For a wide protein alignment one row per internal vertex is the
    // common reference. In a 64-byte word replace only the lanes which
    // differ from it. Both directions may change; the entire lane is stored.
    struct alignas(16) Codes { uint16_t v[8]; };
    struct Ribbon {
        // A difference with one or two set bits is its two endpoint
        // indices. Any larger difference follows in the literal stream.
        static constexpr unsigned LITERAL = 1u << 12;
        struct Span { size_t ref; const uint16_t* small; const uint64_t* full; };
        AlignedArray<Codes> codes;
        Array<const uint64_t*> extra;
        Array<Span> where;
        AlignedArray<uint8_t> mask;
        template<class T> struct Stream {
            std::deque<AlignedArray<T>> tape;
            size_t available=0, allocation=0;
            void clear() { tape.clear(); allocation=available=0; }
            T* row(size_t n, size_t rows) {
                if (available < n) {
                    available = std::max(n, rows);
                    tape.emplace_back(available);
                    allocation += available;
                }
                const auto& pool = tape.back();
                return pool.get() + pool.room - available;
            }
        };
        // Streams belong to disjoint jobs, never to the thread which
        // happened to run them. Their row order and sizes are reproducible.
        struct Tape {
            Stream<uint64_t> raw;
            Stream<uint16_t> patch;
        };
        std::deque<Tape> tapes;
        size_t width = 0, reserve = 0;
        void discard() {
            Array<Span>().swap(where); mask.clear(); tapes.clear();
            Array<const uint64_t*>().swap(extra); codes.clear(); width = 0;
        }
        size_t bytes() const {
            size_t total = 0;
            for (const auto& tape : tapes)
                total += tape.raw.allocation * sizeof(uint64_t) + tape.patch.allocation * sizeof(uint16_t);
            return total + mask.room + where.capacity() * sizeof(Span)
                + extra.capacity() * sizeof(const uint64_t*) + codes.room * sizeof(Codes);
        }
        void init(int w, size_t rows, size_t count, size_t jobs = 1) {
            static_assert(S == 20 && Sets::DIGITS == 3);
            discard(); width = w; where.resize(rows); mask.size(rows * w);
            extra.resize(count); codes.size(count * width);
            tapes.resize(jobs); reserve = (rows + jobs - 1) / jobs;
        }
#if CLADON_X86
        CLADON_ZMM void decode(Word* row, size_t w, const uint8_t* tag, const uint16_t* src, const uint64_t* full) {
            const __m512i one = _mm512_set1_epi64(1), lo = _mm512_set1_epi64(63);
            const __m512i lit = _mm512_set1_epi64(LITERAL);
            for (size_t i=0; i<w; ++i) {
                const unsigned mask = tag[i], n = std::popcount(mask);
                if (!mask) continue;
                const auto packed = _mm_maskz_loadu_epi16((1u << n) - 1u, src);
                src += n;
                const __m512i z = _mm512_maskz_expand_epi64(mask, _mm512_cvtepu16_epi64(packed));
                const auto more = _mm512_cmpeq_epi64_mask(z, lit);
                const auto a = _mm512_sllv_epi64(one, _mm512_and_si512(z, lo));
                const auto b = _mm512_sllv_epi64(one, _mm512_srli_epi64(z, 6));
                const auto d = _mm512_mask_expandloadu_epi64(_mm512_or_si512(a,b), more, full);
                full += std::popcount((unsigned)more);
                const __m512i v = _mm512_load_si512(row+i);
                _mm512_store_si512(row+i, _mm512_mask_xor_epi64(v, mask, v, d));
            }
        }
#endif
        // A lane consists of three nonempty masks. Adding 1 to a
        // full mask gives just its guard bit (state S). Then subtracting
        // one from each field borrows nowhere, and clears its only
        // bit iff each field was a power of two.
        void write_core(size_t k, const Word* src, int slot = 0) {
            auto& raw = tapes[slot].raw;
            auto* next = raw.row(8 * width, reserve);
            extra[k] = next;
            auto* dst = codes.get() + k * width;
            for (size_t i = 0; i < width; ++i) for (int h = 0; h < 8; ++h) {
                const uint64_t x = src[i].v[h];
                const uint64_t y = x + (((x + Sets::ONES) & Sets::FLAG) >> S);
                if (y & (y - Sets::ONES)) {
                    dst[i].v[h] = 1u << 15;
                    *next++ = x;
                } else {
                    dst[i].v[h] = (uint16_t)(std::countr_zero(y)
                        | (std::countr_zero(y >> Sets::STEP) << 5)
                        | (std::countr_zero(y >> (2 * Sets::STEP)) << 10));
                }
            }
            raw.available -= next - extra[k];
        }
        const Word* read_core(size_t k, Word* out) const {
            return Fitch<S>::template restore<false, true>(codes.get() + k * width, out, (int)width, extra[k]);
        }
        void write(size_t k, const Word* row, const Word* base, size_t ref, int slot = 0) {
            auto& [raw, patch] = tapes[slot];
            auto* small = patch.row(8 * width, reserve);
            auto* full = raw.row(8 * width, reserve);
            where[k] = {ref,small,full};
            uint8_t* tag = mask.get() + k*width;
            for (size_t i=0; i<width; ++i) {
                unsigned bits = 0;
                for (int j=0; j<8; ++j) {
                    const uint64_t delta = row[i].v[j] ^ base[i].v[j];
                    if (!delta) continue;
                    bits |= 1u << j;
                    const auto rest = delta & (delta-1);
                    if (!(rest & (rest-1))) {
                        const unsigned low = std::countr_zero(delta), high = 63 - std::countl_zero(delta);
                        *small++ = (uint16_t)(low | (high << 6));
                    } else {
                        *small++ = LITERAL;
                        *full++ = delta;
                    }
                }
                tag[i] = (uint8_t)bits;
            }
            patch.available -= small - where[k].small;
            raw.available -= full - where[k].full;
        }
        const Word* read(size_t k, Word* row) const {
            auto [ref, src, full] = where[k];
            read_core(ref, row);
            const uint8_t* tag = mask.get() + k*width;
#if CLADON_X86
            if (zmm_cpu()) { decode(row, width, tag, src, full); return row; }
#endif
            for (size_t i=0; i<width; ++i) for (unsigned bits=tag[i]; bits; bits&=bits-1) {
                const unsigned v = *src++;
                const uint64_t d = v==LITERAL ? *full++ : (uint64_t{1} << (v & 63)) | (uint64_t{1} << (v >> 6));
                row[i].v[std::countr_zero(bits)] ^= d;
            }
            return row;
        }
    };
    Ribbon fixed_rows;
    vector<int> column;
    vector<uint8_t> changed;
    // A single edge changes at most one state per column. Across a
    // tree, both the subtotals and the final sum can grow as n * m.
    using Length = int64_t;
    Length tree_cost = 0;
    void discard_ribbons(){fixed_rows.discard();}
    void fill_tip(int u,Word* out) const {
        constexpr int B=Sets::SITES;
        std::memset((void*)out,0,sizeof(Word)*width);
        for(int i=0;i<width;++i)for(int j=0;j<B;++j){
            const int c=column[(size_t)i*B+j];Sets::put(out[i],j,c<0?S:a.code(u,c));
        }
    }
    // Three five-bit leaf codes per lane. State S occupies the guard
    // bit and represents an unknown: subtract one there to restore the
    // full set, or drop that bit when only observations are wanted.
    AlignedArray<Codes> terminal;
    void pack_tips(){
        static_assert(S==20 && Sets::DIGITS==3);
        if(terminal.get())return;
        terminal.size((size_t)n*width);
#ifdef _OPENMP
        #pragma omp parallel for schedule(static)
#endif
        for(int i=0;i<n;++i){
            Codes* dest=terminal.get()+(size_t)i*width;
            auto state=[&](int j){const int c=column[j];return c<0?S:(int)a.code(i,c);};
            for(int k=0;k<width;++k)for(int h=0;h<8;++h){
                const int j=(k*8+h)*3;
                dest[k].v[h]=(uint16_t)(state(j)|(state(j+1)<<5)|(state(j+2)<<10));
            }
        }
    }
#if CLADON_X86
    template<bool Observed, bool Escapes> CLADON_ZMM void unpack(const Codes* src, Word* out, int w, const uint64_t* other) {
        const __m512i one = _mm512_set1_epi64(1), mask = _mm512_set1_epi64(31);
        const __m512i high = _mm512_set1_epi64(1ULL << (2 * Sets::STEP)), mid = _mm512_set1_epi64(1ULL << Sets::STEP);
        const __m512i flag = _mm512_set1_epi64(Sets::FLAG);
        for (int k = 0; k < w; ++k) {
            const __m512i a = _mm512_cvtepu16_epi64(_mm_load_si128((const __m128i*)(src + k)));
            const __m512i m = _mm512_or_si512(_mm512_sllv_epi64(one, _mm512_and_si512(a, mask)),
                _mm512_or_si512(_mm512_sllv_epi64(mid, _mm512_and_si512(_mm512_srli_epi64(a, 5), mask)),
                                _mm512_sllv_epi64(high, _mm512_srli_epi64(a, 10))));
            __m512i v = Observed ? _mm512_andnot_si512(flag, m) : _mm512_sub_epi64(m, _mm512_srli_epi64(_mm512_and_si512(flag, m), S));
            if constexpr (Escapes) {
                const auto bits = _mm512_movepi64_mask(_mm512_slli_epi64(a, 48));
                v = _mm512_mask_expandloadu_epi64(v, bits, other);
                other += std::popcount((unsigned)bits);
            }
            _mm512_store_si512(out + k, v);
        }
    }
#endif
    template<bool Observed, bool Escapes> static const Word* restore(const Codes* src, Word* out, int w, const uint64_t* other) {
#if CLADON_X86
        if (zmm_cpu()) { unpack<Observed, Escapes>(src, out, w, other); return out; }
#endif
        for (int k = 0; k < w; ++k) for (int h = 0; h < 8; ++h) {
            const unsigned u = src[k].v[h];
            if constexpr (Escapes) if (u >> 15) { out[k].v[h] = *other++; continue; }
            const auto m = (uint64_t{1} << (u & 31)) | (uint64_t{1} << (((u >> 5) & 31) + Sets::STEP)) | (uint64_t{1} << ((u >> 10) + 2 * Sets::STEP));
            out[k].v[h] = Observed ? m & Sets::USED : m - ((m & Sets::FLAG) >> S);
        }
        return out;
    }
    template<bool Observed> const Word* leaf(int v, Word* out) const {
        return restore<Observed, false>(terminal.get() + (size_t)v * width, out, width, nullptr);
    }
    const Word* incoming(int d,Word* out) const {
        return g.src[d]<n?leaf<false>(g.src[d],out):fixed_rows.read(d,out);
    }
    // Subdividing an edge preserves each minimum extension of a site.
    // A new vertex must copy one of the two ends; either choice works.
    // Its possible states are therefore the union of the optimum sets
    // at both ends. Unknown tips copy their parent, adding no state.
    const Word* endpoint(int d,Word* tmp) const {
        return g.src[d]<n?leaf<true>(g.src[d],tmp):core(d,tmp);
    }
    Word* envelope(int k) const { return profile+(size_t)k*width; }
    Word* partial(int d) const { return f+(size_t)first[d]*width; }
    const Word* core(int d, Word* out) const { return fixed_rows.read_core(first[d], out); }
    const Word* inside(int d,Word* temp) const {
        int v=g.src[d];if(v>=n)return partial(d);
        return leaf<false>(v,temp);
    }
    // Each subtree is one contiguous interval. Removing its root gives
    // two disjoint jobs. Split the largest remaining job until the team
    // is occupied; the removed ancestors form a topological order.
    vector<int> spine;
    vector<std::pair<int, int>> forest;
    void divide() {
        spine.clear(); forest.clear();
        auto add = [&](int d) {
            const int k = first[d];
            if (k < 0) return;
            forest.emplace_back(regions[k].end - k, k);
            std::push_heap(forest.begin(), forest.end());
        };
        add(0); add(1);
        while (!forest.empty() && (int)forest.size() < workers() && forest.front().first > 1) {
            std::pop_heap(forest.begin(), forest.end());
            const int k = forest.back().second;
            forest.pop_back(); spine.push_back(k);
            for (int d : regions[k].below) add(d);
        }
    }
    template<bool Inward, class Visit> void traverse(const Visit& visit) const {
        if constexpr (!Inward) for (int k : spine) visit(k, 0);
#ifdef _OPENMP
        #pragma omp parallel for schedule(static)
#endif
        for (int j = 0; j < (int)forest.size(); ++j) {
            const auto [size, first] = forest[j];
            for (int i = 0; i < size; ++i)
                visit(first + (Inward ? size - i - 1 : i), j + 1);
        }
        if constexpr (Inward) for (auto it = spine.rbegin(); it != spine.rend(); ++it) visit(*it, 0);
    }
    void inward() {
        discard_ribbons(); leaves.clear(); pack_tips();
        const size_t cells = (size_t)(n - 2) * width;
        if (scratch.bytes.room > Direct<Word>::aligned_bytes(cells)) scratch.clear();
        // Each slot holds an inward row, then an outward row, and
        // only after that traversal is complete a regional union.
        f = profile = scratch.template begin<Word>(cells);
        taxa.assign(2 * g.E, 1);
        for (int d : g.order) if (g.src[d] >= n) taxa[d] = taxa[g.child[d][0]] + taxa[g.child[d][1]];
        catalogue(); divide();
        vector<Length> cost(forest.size() + 1, 0);
        AlignedArray<Word> tmp(cost.size() * 2 * width);
        traverse<true>([&](int k, int slot) {
            const auto& r = regions[k];
            Word* t = tmp.get() + (size_t)slot * 2 * width;
            const auto* a = inside(r.below[0], t);
            const auto* b = inside(r.below[1], t + width);
            merge(partial(r.edge), a, b, width);
            cost[slot] += conflicts(a, b, width);
        });
        const auto* a = inside(0, tmp.get());
        const auto* b = inside(1, tmp.get() + width);
        const Length root = conflicts(a, b, width);
        tree_cost = std::accumulate(cost.begin(), cost.end(), root);
        changed.assign(g.E, 0); changed[0] = root != 0;
    }
    // The globally optimal states at a three-way vertex are those
    // present in all three incoming sets, else any two, else any one.
    // This is a reference for encoding; no subset assumption is needed.
    void centre(Word* out,const Word* a,const Word* b,const Word* c) const {
        auto nonempty=[](uint64_t x){const auto u=(x+Sets::USED)&Sets::FLAG;return u-(u>>S);};
        for(int i=0;i<width;++i)for(int j=0;j<8;++j){
            const auto v=a[i].v[j],w=b[i].v[j],z=c[i].v[j];
            const auto three=v&w&z,two=(v&w)|((v|w)&z);
            out[i].v[j]=three|(two&~nonempty(three))|((v|w|z)&~nonempty(two));
        }
    }
    void outward() {
        const size_t count = forest.size() + 1;
        fixed_rows.init(width, 2 * (size_t)g.E, n - 2, count);
        const size_t bytes = (size_t)width * sizeof(Word);
        AlignedArray<Word> tmp(count * 5 * width);
        // At the root exchange the inward messages. Thereafter the
        // parent consumes both child rows before replacing them with
        // its outgoing messages. The inward row towards the parent can
        // always be re-formed from the unmodified children below.
        for (int d : {0, 1}) {
            Word* save = tmp.get() + d * (size_t)width;
            const Word* src = inside(d, save);
            if (src != save) std::memcpy(save, src, bytes);
        }
        for (int d : {0, 1}) if (first[d] >= 0)
            std::memcpy(partial(d), tmp.get() + (1 - d) * (size_t)width, bytes);
        traverse<false>([&](int k, int slot) {
            const auto& r = regions[k];
            Word* l = tmp.get() + (size_t)slot * 5 * width;
            Word *hi = l + 2 * width, *left = hi + width;
            Word* side[2] = {left, left + width};
            const Word* above = partial(r.edge);
            const Word* below[2] = {inside(r.below[0], l), inside(r.below[1], l + width)};
            centre(hi, below[0], below[1], above);
            fixed_rows.write_core(k, hi, slot);
            merge(left, below[0], below[1], width);
            fixed_rows.write(r.edge, left, hi, k, slot);
            for (int i = 0; i < 2; ++i) {
                const int d = r.below[i];
                merge(side[i], above, below[1 - i], width);
                changed[d / 2] = conflicts(below[i], side[i], width) != 0;
                fixed_rows.write(d ^ 1, side[i], hi, k, slot);
            }
            for (int i = 0; i < 2; ++i) if (first[r.below[i]] >= 0)
                std::memcpy(partial(r.below[i]), side[i], bytes);
        });
    }
    void summarize(const uint8_t* keep){
        many.assign(regions.size(),0);
        AlignedArray<Word> local((forest.size() + 1) * 3 * width);
        traverse<true>([&](int k, int slot) {
            Word* temp = local.get() + (size_t)slot * 3 * width;
            const Word* use[5];int size=0,both=0;
            for(int i=0;i<2;++i){
                const int z=regions[k].below[i],p=first[z];
                // With every edge eligible, a child region already
                // includes the state set at its root.
                if(!keep||keep[z]){
                    if(keep||p<0)use[size++]=endpoint(z,temp+(size_t)i*width);
                    ++both;++many[k];
                }
                if(p>=0&&many[p]){use[size++]=envelope(p);many[k]+=many[p];}
            }
            if(both)use[size++]=core(regions[k].edge,temp+2*width);
            Word* dest=envelope(k);
            if(size){
                std::memcpy(dest,use[0],(size_t)width*sizeof(Word));
                for(int j=1;j<size;++j){
                    const Word* row=use[j];
                    for(int t=0;t<width;++t)for(int h=0;h<8;++h)dest[t].v[h]|=row[t].v[h];
                }
            }
        });
    }

    // Wide alignments may be narrow in their individual alphabets.
    // Retain these messages directly only if they fit in the space
    // required by the ribbon even before its variable-length escapes.
    using Digit = typename Masks<S>::Digit;
    vector<Digit> local_words;
    vector<uint32_t> alphabet;
    bool promoted() const { return !local_words.empty(); }
    void promote() {
        if (promoted()) return;
        constexpr int lanes = 8, maximum = 64 / 3; // at least two distinct states and a spare
        using Bins = array<array<int, maximum + 1>, RATES>;
        const auto slots = [&](int c) {
            return 64 / std::min(S, std::popcount(alphabet[c]) + 1);
        };
        Bins count{};
        array<array<size_t, maximum + 1>, RATES> next{};
        for (size_t j = 0; j < informative.size(); ++j) ++count[group[j]][slots(informative[j])];
        size_t total = 0;
        for (int r = 0; r < classes; ++r) for (int z = 1; z <= maximum; ++z)
            total += ((size_t)count[r][z] + lanes * z - 1) / (lanes * z);
        const size_t nodes = n - 2;
        const size_t fixed = (nodes * sizeof(Word) + (nodes + n) * sizeof(Codes) + 2 * (2 * nodes + 1)) * width;
        const size_t stride = (n + 4 * nodes + 1) * sizeof(Word) + sizeof(Digit);
        if (!total || total > fixed / stride) return;
        terminal.clear();
        local_words.reserve(total);
        size_t pos = 0;
        for (int r = 0; r < classes; ++r) {
            from[r] = (int)local_words.size();
            for (int z = 1; z <= maximum; ++z) {
                next[r][z] = pos;
                for (size_t j = 0; j < (size_t)count[r][z]; j += lanes * z) {
                    local_words.push_back(Digit::make(z, pos));
                    pos += lanes * z;
                }
            }
        }
        width = from[classes] = (int)local_words.size();
        column.assign(pos, -1);
        for (size_t j = 0; j < informative.size(); ++j) {
            const int c = informative[j];
            column[next[group[j]][slots(c)]++] = c;
        }
        leaves.size((size_t)n * width);
#ifdef _OPENMP
        #pragma omp parallel for schedule(static)
#endif
        for (int i = 0; i < n; ++i) {
            Word* leaf = leaves.get() + (size_t)i * width;
            for (int k = 0; k < width; ++k) {
                const auto& word = local_words[k];
                const int bits = word.shift + 1, size = 64 / bits;
                const uint32_t any = (uint32_t{1} << bits) - 1;
                size_t j = word.start;
                for (auto& lane : leaf[k].v) {
                    uint64_t v = 0;
                    for (int z = 0; z < size; ++z) {
                        const int c = column[j++];
                        uint64_t value = any;
                        if (c >= 0) {
                            const int residue = a.code(i, c);
                            if (residue < S) {
                                const unsigned lower = alphabet[c] & ((1u << residue) - 1);
                                value = 1u << std::popcount(lower);
                            }
                        }
                        v |= value << (bits * z);
                    }
                    lane = v;
                }
            }
        }
    }
    template<class X> CLADON_INLINE void local_messages_impl(Fitch& q) {
        using K = typename Sets::template Kernel<X, true>;
        const int w = q.width;
        const Digit* bins = q.local_words.data();
        const size_t inside = (size_t)(q.n - 2) * w;
        q.f = q.scratch.template begin<Word>(4 * inside);
        q.profile = q.f + 3 * inside;
        Word* next = q.f;
        q.taxa.assign(2 * q.g.E, 1);
        q.tree_cost = 0;
        int i = 0;
        for (int d : q.g.order) {
            const int u = q.g.src[d];
            if (u < q.n) q.msg[d] = q.leaves.get() + (size_t)u * w;
            else {
                const auto [x, y] = q.g.child[d];
                K::merge(next, q.msg[x], q.msg[y], w, bins);
                if (i <= q.g.E) q.tree_cost += K::conflicts(q.msg[x], q.msg[y], w, bins);
                q.taxa[d] = q.taxa[x] + q.taxa[y];
                q.msg[d] = next; next += w;
            }
            ++i;
        }
        q.changed.assign(q.g.E, 0);
        for (int e = 0; e < q.g.E; ++e) {
            const int cost = K::conflicts(q.msg[2 * e], q.msg[2 * e + 1], w, bins);
            if (!e) q.tree_cost += cost;
            q.changed[e] = cost != 0;
        }
        q.catalogue();
    }
    template<class X> CLADON_INLINE void local_bounds_impl(Fitch& q, const uint8_t* keep) {
        using K = typename Sets::template Kernel<X, true>;
        q.many.assign(q.regions.size(), 0);
        AlignedArray<Word> tmp(q.width);
        const auto* bins = q.local_words.data();
        for (int i = (int)q.regions.size(); i-- > 0;) {
            auto* row = q.envelope(i);
            for (int z : q.regions[i].below) {
                if (!keep || keep[z]) {
                    K::merge(q.many[i] ? tmp.get() : row, q.msg[z], q.msg[z ^ 1], q.width, bins);
                    if (q.many[i]) K::unite(row, row, tmp.get(), q.width);
                    ++q.many[i];
                }
                const int child = q.first[z];
                if (child >= 0 && q.many[child]) {
                    if (q.many[i]) K::unite(row, row, q.envelope(child), q.width);
                    else std::memcpy(row, q.envelope(child), (size_t)q.width * sizeof(Word));
                    q.many[i] += q.many[child];
                }
            }
        }
    }

    // A search restricted to changed placements needs neither the scores of
    // unchanged edges nor their states in the upper bound for that region.
    vector<int> many;
    void select_edges(const uint8_t* keep) {
        if constexpr (S > 4) if (promoted()) { local_bounds(*this, keep); return; }
        if constexpr(S>4)if(compact()){summarize(keep);return;}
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

    explicit Fitch(const Data<S>& a0, WorkSpace* pool = nullptr, size_t capacity = std::numeric_limits<size_t>::max())
        : a(a0), n(a.n), scratch(pool ? *pool : local), cache(capacity) {
        if constexpr (S > 4) alphabet.resize(a.p);
        for (int s = 0; s < a.p; ++s) {
            array<int, S> c{}; uint32_t common = Data<S>::full;
            for (int i = 0; i < n; ++i) {
                uint32_t m = a.get(i, s); common &= m;
                if (m != Data<S>::full && std::has_single_bit(m)) ++c[std::countr_zero(m)];
            }
            if (common) continue;
            if (std::count_if(c.begin(), c.end(), [](int x) { return x >= 2; }) < 2) continue;
            if constexpr (S > 4) for (int j = 0; j < S; ++j) if (c[j]) alphabet[s] |= 1u << j;
            for (int k = 0; k < a.weight[s]; ++k) informative.push_back(s);
        }
        // Radix order by the terminal occupancy vector. This changes
        // only which integer Fitch counts occupy one physical word.
        // Rate packing below is a stable partition of this order.
        if constexpr (std::is_same_v<Sets, Masks<S>>) {
            vector<int> holes;
            for (int v = 0; v < n; ++v) {
                holes.clear();
                size_t kept = 0;
                for (int k : informative) {
                    if (a.code(v, k) >= S) holes.push_back(k);
                    else informative[kept++] = k;
                }
                std::copy(holes.begin(), holes.end(), informative.begin() + kept);
            }
        }
        msg.resize(2 * (2 * n - 3));
        arrange(nullptr);
    }

    // The next sweep begins with arrange(), which reconstructs these
    // tables from the observations and current rate assignments. Pass
    // their actual byte count to the next user of the same memory.
    size_t retired = 0;
    size_t release() {
        const size_t space=leaves.room*sizeof(Word)+scratch.bytes.room+fixed_rows.bytes()+terminal.room*sizeof(Codes);
        discard_ribbons();terminal.clear();local_words.clear();
        leaves.clear(); scratch.clear();
        f = profile = nullptr;
        many.clear(); regions.clear(); first.clear(); width = 0;
        // A likelihood pass may already have reused the scratch area.
        // These capacities are successive, never additive.
        const size_t room = std::max(space, retired);
        retired = 0;
        return room;
    }

    // Brings the sites of every rate class together. modal: class of every pattern (none: all alike).
    void arrange(const uint8_t* modal) {
        retired = 0;
        constexpr int GROUP = Sets::GROUP, SITES = Sets::SITES;
        const int used = (int)informative.size();
        vector<uint8_t> now(used, 0);
        if (modal) for (int j = 0; j < used; ++j) now[j] = modal[informative[j]];
        if (!promoted() && width && now == group && classes == (modal ? RATES : 1)) return;
        local_words.clear();
        terminal.clear();
        group = std::move(now);
        classes = modal ? RATES : 1;
        array<int, RATES> count{}, next;
        for (uint8_t r : group) ++count[r];
        from = {};
        for (int r = 0; r < RATES; ++r) { from[r + 1] = from[r] + (count[r] + GROUP - 1) / GROUP; next[r] = from[r] * GROUP; }
        width = std::max(1, (from[RATES] * GROUP + SITES - 1) / SITES);
        column.assign((size_t)width * SITES, -1);    // pattern at every place
        for (int j = 0; j < used; ++j) column[next[group[j]]++] = informative[j];
        // Growth and inward() acquire the packed terminals on first use,
        // after the previous phase has surrendered its working set.
        if constexpr (S > 4) if (compact()) { leaves.clear(); return; }
        leaves.size((size_t)n * width);
#ifdef _OPENMP
        #pragma omp parallel for schedule(static)
#endif
        for(int i=0;i<n;++i)fill_tip(i,leaves.get()+(size_t)i*width);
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
    template<class X> CLADON_INLINE Length length_impl(const Fitch& q) {
        Length sum = Sets::template Kernel<X>::conflicts(q.msg[0], q.msg[1], q.width);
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
    CLADON_THREE(length, Length, (const Fitch& q), (q))
    CLADON_THREE(seen, void, (Fitch& q), (q))
    CLADON_THREE(local_messages, void, (Fitch& q), (q))
    CLADON_THREE(local_bounds, void, (Fitch& q, const uint8_t* keep), (q, keep))
#undef CLADON_THREE

    void refresh(const Tree& t) {
        g.reset(t);
        if constexpr (S > 4) if (compact()) {
            promote();
            if (promoted()) local_messages(*this);
            else inward();
            return;
        }
        both_ways(*this);
    }
    Length length() const { return compact()?tree_cost:length(*this); }
    // Count the descendants and form the regional midpoint unions.
    void survey() {
        if constexpr (S > 4) if (promoted()) { local_bounds(*this, nullptr); return; }
        if constexpr(S>4)if(compact()){if(fixed_rows.where.empty())outward();summarize(nullptr);return;}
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
        typename Masks<S>::Regions material;
        const uint8_t *wanted = nullptr, *touched = nullptr;
        std::deque<AlignedArray<Word>> level;                 // state sets of everything outside the current subtree, by depth
        AlignedArray<Word> block;
        AlignedArray<Lanes> home, tmp;                        // sites without a change on the moved branch today
        Word* at(int k, int width) { while ((int)level.size() <= k) level.emplace_back(); level[k].size(width); return level[k].get(); }
    };

    // What regrafting subtree d can gain at best on any edge of some part of the tree: sites that may be saved and sites that must be lost,
    // by class.
    struct Bound { int saved[RATES], lost[RATES]; };

    // Calls emit for every edge outside subtree d, except in parts of the tree that skip(y, bound) turns down: the edges behind y. bound()
    // is computed on demand from the attainable midpoint states in that region.
    template<class X, bool Small, bool Local = false, class Skip, class Emit>
    CLADON_INLINE void walk(const Fitch<S>& f, int d, Arena& mem, Skip& skip, Emit& emit) {
        using K = typename Sets::template Kernel<X, Local>;
        const Graph& g = f.g;
        const auto [a, b] = g.child[d ^ 1];
        const int W = f.width, classes = f.classes;
        if constexpr (Small) mem.block.size((size_t)W*7);
        auto message=[&](int id,int slot) __attribute__((always_inline)) -> const Word* {
            if constexpr (Small) return f.incoming(id,mem.block.get()+(size_t)slot*W);
            else return f.msg[id];
        };
        auto region=[&](int id) __attribute__((always_inline)) -> const Word* {
            if constexpr (Small || Local) return f.envelope(id);
            else return f.at(id,0);
        };
        const Word* x=message(d,0);
        mem.home.size(W); mem.tmp.size(2 * W);
        Lanes *home = mem.home.get(), *tmp = mem.tmp.get();
        if constexpr (Local) K::match(home, x, message(d^1,3), W, f.local_words.data());
        else K::match(home, x, message(d^1,3), W);
        const auto support = [&]() {
            if constexpr (std::is_same_v<Sets, Masks<S>>) {
                mem.material.digit = Local ? f.local_words.data() : nullptr;
                mem.material.collect(x, classes, f.from.data());
                return &mem.material;
            } else return f.from.data();
        }();
        auto restored = [&](const Word* a, const Word* b) {
            if constexpr (std::is_same_v<Sets, Masks<S>>) return support->same(a, b);
            else return !std::memcmp(a, b, (size_t)W * sizeof(Word));
        };
        auto propagate = [&](Word* out, const Word* a, const Word* b) __attribute__((always_inline)) {
            if constexpr (std::is_same_v<Sets, Masks<S>>) {
                for (const auto& [i, j] : support->spans)
                    K::merge(out + i, a + i, b + i, j - i, Local ? support->digit + i : nullptr);
            } else K::merge(out, a, b, W);
        };

        mem.stack.clear();
        // Both sides of the junction, depth first. An item is an edge to look behind, with the state sets of everything on its near
        // side. One child is finished with its whole subtree before the other starts, so each needs one buffer per depth.
        for (int side = 0; side < 2; ++side) mem.stack.push_back({side ? a : b, 0, message(side?b:a,side+1)});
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
            const Word* original=first<0?nullptr:message(y^1,3);
            if (first >= 0 && restored(above, original)) {
                const int end = f.regions[first].end;
                for (int k = first; k < end;) {
                    const auto& a = f.regions[k];
                    if (mem.wanted && !f.many[k]) { k = a.end; continue; }
                    const auto limit = [&]() __attribute__((always_inline)) {
                        Bound best{};
                        K::reach(x, region(k), nullptr, nullptr, home, W, classes, support, tmp, best.saved, best.lost);
                        return best;
                    };
                    if ((!mem.wanted || f.many[k] > 1) && skip(a.edge, limit)) { k = a.end; continue; }
                    const Word* root = nullptr;
                    for (int j = 0; j < 2; ++j) {
                        if (mem.wanted && !mem.wanted[a.below[j]]) continue;
                        Hit hit{a.below[j], a.edge, {}, {}};
                        if constexpr(Small){
                            const Word* b=f.endpoint(a.below[j],mem.block.get()+4*(size_t)W);
                            if (!root) root = f.core(a.edge,mem.block.get()+3*(size_t)W);
                            K::score(x,root,home,W,classes,support,tmp,hit.gain,hit.diff,b);
                        } else if constexpr (Local) {
                            const int z = a.below[j];
                            K::score(x, f.msg[z], home, W, classes, support, tmp, hit.gain, hit.diff, f.msg[z ^ 1]);
                        } else K::score(x,f.at(k,j+1),home,W,classes,support,tmp,hit.gain,hit.diff);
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
                    K::template reach<true>(x, region(first), above, original, home, W, classes, support, tmp, most.saved, most.lost);
                    return most;
                };
                if (skip(y, bound)) continue;
            }
            const auto kids = g.child[y];
            const Word* around[2]={message(kids[0],5),message(kids[1],6)};
            if constexpr (std::is_same_v<Sets, Masks<S>>) {
                if (!mem.wanted || (mem.wanted[kids[0]] && mem.wanted[kids[1]])) {
                    Word* out[2]{};
                    for (int i = 0; i < 2; ++i)
                        if (g.src[kids[i]] >= g.n) out[i] = mem.at(2 * depth + i, W);
                    Hit l{kids[0], y, {}, {}}, r{kids[1], y, {}, {}};
                    K::siblings(out[0], out[1], x, above, around[0], around[1],
                                home, classes, support, l, r);
                    emit(l);
                    if (g.src[kids[0]] >= g.n) mem.stack.push_back({kids[0], depth + 1, out[0]});
                    emit(r);
                    if (g.src[kids[1]] >= g.n) mem.stack.push_back({kids[1], depth + 1, out[1]});
                    continue;
                }
            }
            for (int i = 0; i < 2; ++i) {
                const int z = kids[i];
                if (mem.wanted && !mem.wanted[z] && !mem.touched[z]) continue;
                Word* out = mem.at(2 * depth + i, W);
                if (mem.wanted && !mem.wanted[z]) propagate(out, above, around[1-i]);
                else {
                    Hit hit{z, y, {}, {}};
                    K::cross(out, x, above, around[1-i], around[i], home, W, classes, support, tmp, hit.gain, hit.diff);
                    emit(hit);
                }
                if (g.src[z] >= g.n) mem.stack.push_back({z, depth + 1, out});
            }
        }
    }
    template<class X, class Skip, class Emit>
    CLADON_INLINE void scan_impl(const Fitch<S>& f,int d,Arena& mem,Skip& skip,Emit& emit){
        if constexpr (S > 4) if (f.promoted()) { walk<X, false, true>(f, d, mem, skip, emit); return; }
        if constexpr(S>4)if(f.compact()){walk<X,true>(f,d,mem,skip,emit);return;}
        walk<X,false>(f,d,mem,skip,emit);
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
        // One more directory compresses a contiguous run of edge-group
        // summaries into another summary with exactly the same meaning.
        // Stop when the directory itself is cache resident. Its size affects
        // how we traverse candidates, never their costs or the winner.
        struct Directory {
            vector<int> parent{0}, pending;
            vector<Group> page;
            AlignedArray<Word> data;
            explicit Directory(size_t n) : page(1), data(n) {
                page[0].edges[0] = 0;
                page[0].size = 1;
            }
            void touch_page(int i) {
                if (!page[i].dirty) { page[i].dirty = true; pending.push_back(i); }
            }
        };
        std::deque<Directory> directory;
        const Group& group(int level, int i) const {
            return level ? directory[level - 1].page[i] : groups[i];
        }
        const Word* summary(int level, int i) const {
            return level ? directory[level - 1].data.get() + (size_t)i * width : cover(i);
        }
        void divided(int i, int next) {
            for (auto& d : directory) {
                const int k = d.parent[i];
                d.parent.push_back(k);
                array<int, capacity + 1> row;
                int n = 0;
                const auto& p = d.page[k];
                for (int j = 0; j < p.size; ++j) {
                    row[n++] = p.edges[j];
                    if (row[n - 1] == i) row[n++] = next;
                }
                auto assign = [&](int v, int a, int b) {
                    auto& y = d.page[v];
                    y.size = b - a;
                    std::copy(row.begin() + a, row.begin() + b, y.edges.begin());
                    for (int t = a; t < b; ++t) d.parent[row[t]] = v;
                    d.touch_page(v);
                };
                if (n <= capacity) { assign(k, 0, n); break; }
                assign(k, 0, n / 2);
                d.page.emplace_back();
                i = k; next = (int)d.page.size() - 1;
                assign(next, n / 2, n);
            }
        }
        Growth(int n, int w, const vector<Word*>& d, size_t cache = std::numeric_limits<size_t>::max()) : width(w), direction(d), joined(w), which(2 * n - 3), right(2 * n - 3), groups(1),
            tree((size_t)(1 + (2 * n - 3) / (capacity / 2)) * w) {
            size_t pages = 1 + size_t(2 * n - 3) / (capacity / 2);
            while (pages > 1 && pages > cache / sizeof(Word) / w) {
                pages = 1 + pages / (capacity / 2);
                directory.emplace_back(pages * w);
            }
            // Root at tip zero. If the first endpoint of e is nearer the
            // root, e becomes (e, pendant, new); otherwise reverse it.
            right[0] = 1;
            groups[0].edges = {0, 1, 2}; groups[0].size = 3; touch(0);
        }
        // Hide a maximal independent set of internal vertices and all
        // directions into leaves. A hidden vertex's other two inputs
        // are either materialized or terminal. Reaching a tip can
        // require one extra level. Merge supports out == first input:
        // a subtree of height h therefore needs only h+1 rows.
        static constexpr int rows_per_end = 3;
        const int* source = nullptr;
        const array<int, 3>* arcs = nullptr;
        const Fitch<S>* states = nullptr;
        AlignedArray<Word> temporary;
        void defer(const int* src, const array<int, 3>* outgoing, const Fitch<S>& f) {
            source = src; arcs = outgoing; states = &f;
            temporary.size((size_t)workers() * 2 * rows_per_end * width);
        }
        template<int Rows = rows_per_end>
        const Word* get(int d, Word* temp) const {
            if (direction[d]) return direction[d];
            if constexpr (S > 4) {
                const int u = source[d];
                if (u < states->n) return states->template leaf<false>(u, temp);
                if constexpr (Rows > 1) {
                    const Word* a = nullptr;
                    for (int x : arcs[u]) if (x != d) {
                        if (!a) a = get<Rows - 1>(x ^ 1, temp);
                        else {
                            const auto* b = get<Rows - 1>(x ^ 1, temp + width);
                            Fitch<S>::merge(temp, a, b, width);
                            return temp;
                        }
                    }
                }
            }
            throw std::logic_error("missing parsimony message");
        }
        void join(Word* out, int a, int b) const {
            Word* temp = temporary.get();
            const auto* x = get(a, temp);
            const auto* y = get(b, temp ? temp + rows_per_end * (size_t)width : nullptr);
            Fitch<S>::merge(out, x, y, width);
        }
        const Word* entry(int e) {
            join(joined.get(), 2 * e, 2 * e + 1);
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
                divided(i, (int)groups.size() - 1);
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
                if (!directory.empty()) directory.front().touch_page(directory.front().parent[i]);
            }
            todo.clear();
            for (int h = 0; h < (int)directory.size(); ++h) {
                auto& d = directory[h];
                for (int k : d.pending) {
                    auto& v = d.page[k]; v.dirty = false;
                    auto* p = reinterpret_cast<unsigned char*>(d.data.get() + (size_t)k * width);
                    const int a = v.edges[0];
                    v.least = group(h, a).least;
                    std::memcpy(p, summary(h, a), bytes);
                    for (int j = 1; j < v.size; ++j) {
                        const int i = v.edges[j];
                        v.least = std::min(v.least, group(h, i).least);
                        const auto* row = reinterpret_cast<const unsigned char*>(summary(h, i));
                        for (size_t t = 0; t < bytes; ++t) p[t] |= row[t];
                    }
                    if (h + 1 < (int)directory.size()) {
                        auto& above = directory[h + 1];
                        above.touch_page(above.parent[k]);
                    }
                }
                d.pending.clear();
            }
        }
        static bool ahead(Place a, Place b) { return a.cost != b.cost ? a.cost < b.cost : a.edge < b.edge; }
        vector<int> cost;
        template<class X, bool Flat> CLADON_INLINE Place nearest_range(Growth& q, const Word* x, int first, int last, int seed) {
            using K = typename Sets::template Kernel<X>;
            const int level = Flat ? 0 : (int)q.directory.size();
            if (seed < 0) {
                Place pick{std::numeric_limits<int>::max(), std::numeric_limits<int>::max()};
                for (int i = first; i < last; ++i) {
                    q.cost[i] = K::conflicts(q.summary(level, i), x, q.width);
                    if (ahead({q.cost[i], i}, pick)) pick = {q.cost[i], i};
                }
                return pick;
            }
            Place best{std::numeric_limits<int>::max(), std::numeric_limits<int>::max()};
            Word* buffer = Flat ? nullptr : q.temporary.get();
            if (buffer) buffer += (size_t)worker() * 2 * rows_per_end * q.width;
            Word* extra = buffer ? buffer + rows_per_end * (size_t)q.width : nullptr;
            auto refine = [&](int i, int lower) __attribute__((always_inline)) {
                const auto& v = q.groups[i];
                if (!ahead({lower, v.least}, best)) return;
                for (int j = 0; j < v.size; ++j) {
                    const int z = v.edges[j];
                    const auto* left = Flat ? q.direction[2 * z] : q.get(2 * z, buffer);
                    const auto* right = Flat ? q.direction[2 * z + 1] : q.get(2 * z + 1, extra);
                    const Place p{K::insertion(x, left, right, q.width), z};
                    if (ahead(p, best)) best = p;
                }
            };
            // The best bound may not be attainable by a single edge.
            // Descend greedily once to obtain a real incumbent.
            int chosen = seed, minimum = q.cost[seed];
            for (int h = level; h > 0; --h) {
                const auto& page = q.group(h, chosen);
                Place pick{std::numeric_limits<int>::max(), std::numeric_limits<int>::max()};
                for (int j = 0; j < page.size; ++j) {
                    const int i = page.edges[j];
                    const Place candidate{K::conflicts(x, q.summary(h - 1, i), q.width), i};
                    if (ahead(candidate, pick)) pick = candidate;
                }
                chosen = pick.edge; minimum = pick.cost;
            }
            refine(chosen, minimum);
            if (!level) {
                for (int i = first; i < last; ++i) if (i != chosen) refine(i, q.cost[i]);
                return best;
            }
            // Every split leaves at least two children. A directory over
            // int edge ids cannot be deeper than the number of bits in one.
            struct Cursor { const Group* page; int index; };
            array<Cursor, std::numeric_limits<unsigned>::digits> stack;
            for (int i = first; i < last; ++i) {
                const auto& root = q.group(level, i);
                if (!ahead({q.cost[i], root.least}, best)) continue;
                int h = level;
                stack[h] = {&root, 0};
                while (h <= level) {
                    auto& top = stack[h];
                    if (top.index == top.page->size) { ++h; continue; }
                    const int j = top.page->edges[top.index++];
                    const int bound = K::conflicts(x, q.summary(h - 1, j), q.width);
                    if (h == 1) { if (j != chosen) refine(j, bound); continue; }
                    const auto& child = q.group(h - 1, j);
                    if (ahead({bound, child.least}, best)) stack[--h] = {&child, 0};
                }
            }
            return best;
        }
        template<bool Flat> CLADON_POPCNT Place choose_packed(Growth& q, const Word* x, int a, int b, int s) { return nearest_range<Packed, Flat>(q, x, a, b, s); }
        template<bool Flat> CLADON_ZMM Place choose_zmm(Growth& q, const Word* x, int a, int b, int s) { return nearest_range<Full, Flat>(q, x, a, b, s); }
        template<bool Flat> CLADON_YMM Place choose_ymm(Growth& q, const Word* x, int a, int b, int s) { return nearest_range<Half, Flat>(q, x, a, b, s); }
        template<bool Flat> static Place choose_base(Growth& q, const Word* x, int a, int b, int s) { return nearest_range<Half, Flat>(q, x, a, b, s); }
        Place nearest(const Word* x, [[maybe_unused]] int count) {
            (void)count;
            rebuild();
            const size_t roots = directory.empty() ? groups.size() : directory.back().page.size();
            cost.resize(roots);
            Place best{std::numeric_limits<int>::max(), std::numeric_limits<int>::max()}, seed = best;
            // The flat in-cache representation has neither a parent lookup
            // nor an absent side. Specialize once, outside the scoring loop.
            const bool direct = directory.empty() && !temporary.get();
            using Run = Place (*)(Growth&, const Word*, int, int, int);
            const auto run = direct
                ? (packed_cpu() ? static_cast<Run>(choose_packed<true>) : zmm_cpu() ? static_cast<Run>(choose_zmm<true>) : ymm_cpu() ? static_cast<Run>(choose_ymm<true>) : static_cast<Run>(choose_base<true>))
                : (packed_cpu() ? static_cast<Run>(choose_packed<false>) : zmm_cpu() ? static_cast<Run>(choose_zmm<false>) : ymm_cpu() ? static_cast<Run>(choose_ymm<false>) : static_cast<Run>(choose_base<false>));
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
                const int begin = (int)(id * roots / nt), end = (int)((id + 1) * roots / nt);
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
