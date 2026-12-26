#pragma once
// =================================================================================================
// Maximum-likelihood tree search.
//
// Start: stepwise addition and subtree moves under parsimony, branch lengths from the changes on each branch.
// Moves: the two interchanges across every internal edge (five free lengths), and pruned subtrees regrafted elsewhere (moved
// branch, both halves of the target edge, and the edge that closes the gap), nominated by rate-aware parsimony at any distance.
// All candidates are profiled together on the single-precision engine and remembered with their best lengths. Every set of moves that
// do not touch each other is applied at once and kept only if the refitted likelihood rises. Between full rounds only places next to a
// change, or next to a move that had to wait, are looked at anew, and remembered ones once the tree has gained more than they fell short
// by; a climb ends when a full round at fitted branch lengths finds nothing.
// Branches without length: the data leave three arrangements equally likely; the most probable one is taken, given the shape of the rest.
// Local optima: moves that would win on resampled sites disturb the tree where the data leave it open; after climbing back, the better
// version of every part that differs is kept.
//
// One proportion decides when something is not worth doing yet: a step that would change the value it refines by less than a tenth.
// =================================================================================================
#include "cladon_branch_support.hpp"
#include "cladon_tree_fusion.hpp"

namespace cladon {
namespace pathml {

inline constexpr double TENTH = 0.1;
inline double single_resolution(double ll) { return (double)std::numeric_limits<float>::epsilon() * std::max(1.0, std::abs(ll)); }

// -------------------------------------------------------------------------------------------------
// Rearrangements of a tree
// -------------------------------------------------------------------------------------------------
// Prune subtree d and regraft it on edge z. An interchange is the shortest such move; it also sets a fifth length.
struct Rearrangement {
    int d, z;
    double stem, near, far, gap;   // moved branch; the target edge towards and away from the old place; the edge that closes the gap
    double gain;
    int fifth = -1;
    double t5 = 0.0;
    void apply(const Graph& g, const Tree& from, Tree& to, double min_t) const {
        g.regraft(from, to, d, z);
        const auto [a, b] = g.child[d ^ 1];
        auto put = [&](int e, double t) { to.edges[e / 2].length = std::max(min_t, t); };
        put(d, stem); put(b, near); put(z, far); put(a, gap);
        if (fifth >= 0) put(fifth, t5);
    }
};

// Takes moves in the given order while their six local vertices are free and the target lies outside the moved subtree in the tree
// as edited so far.
template<class Move, class Apply>
vector<int> compatible(const Graph& g, const Tree& t, const vector<Move>& moves, Apply&& apply) {
    vector<uint8_t> busy(g.V_cnt, 0), seen(g.V_cnt, 0);
    vector<int> take, stack, mark;
    Tree u = t;
    for (int i = 0; i < (int)moves.size(); ++i) {
        const int d = moves[i].d, z = moves[i].z;
        const auto [a, b] = g.child[d ^ 1];
        const array<int, 6> six = {g.src[d ^ 1], g.src[d], g.src[a], g.src[b], g.src[z], g.src[z ^ 1]};
        if (std::any_of(six.begin(), six.end(), [&](int x) { return busy[x]; })) continue;
        bool inside = false;
        stack.assign(1, six[1]);
        mark.assign({six[0], six[1]});
        seen[six[0]] = seen[six[1]] = 1;
        while (!stack.empty() && !inside) {
            const int x = stack.back(); stack.pop_back();
            inside = x == six[4] || x == six[5];
            for (int k = 0; k < 3; ++k) {
                const int y = u.adj_node[3 * x + k];
                if (y >= 0 && !seen[y]) { seen[y] = 1; mark.push_back(y); stack.push_back(y); }
            }
        }
        for (int x : mark) seen[x] = 0;
        if (inside) continue;
        apply(moves[i], u);
        u.rebuild_adj();
        for (int x : six) busy[x] = 1;
        take.push_back(i);
    }
    return take;
}

// -------------------------------------------------------------------------------------------------
// Bit-parallel parsimony kernels
// -------------------------------------------------------------------------------------------------
template<int S> struct ParsimonyKernels {
    using Word = typename Fitch<S>::Word;
    using Classes = vector<array<uint64_t, RATES>>;           // sites of every rate class
    struct Hit { int z, from; int gain[RATES], diff[RATES]; };  // changes saved on edge z, and sites whose cost differs, by class; the edge before z
    struct Arena {
        struct Item { int y, level; const Word* above; };
        vector<Item> stack;
        vector<vector<Word>> level;                           // state sets of everything outside the current subtree, by depth
        vector<uint64_t> home;                                // sites without a change on the moved branch today
        Word* at(int k, int width) { while ((int)level.size() <= k) level.emplace_back(width); return level[k].data(); }
    };

    // What regrafting subtree d can gain at best on any edge of some part of the tree: sites that may be saved and sites that must be lost,
    // by class.
    struct Bound { int saved[RATES], lost[RATES]; };

    // Calls emit for every edge outside subtree d, except in parts of the tree that skip(y, bound) turns down: the edges behind y. bound()
    // is computed on demand. It holds because the state set of an edge has only states from the near side of the part or from the taxa in it.
    template<class Skip, class Emit>
    CLADON_INLINE void scan_impl(const Fitch<S>& f, const Classes& site, int classes, int d, Arena& mem, Skip& skip, Emit& emit) {
        const Graph& g = f.g;
        const auto [a, b] = g.child[d ^ 1];
        const Word *x = f.msg[d], *here = f.msg[d ^ 1];
        const int W = f.width;
        mem.home.assign(W, 0);
        for (int k = 0; k < W; ++k) for (int s = 0; s < S; ++s) mem.home[k] |= x[k][s] & here[k][s];
        mem.stack.clear();
        // Both sides of the junction, depth first. An item is an edge to look behind, with the state sets of everything on its near
        // side. One child is finished with its whole subtree before the other starts, so each needs one buffer per depth.
        for (int side = 0; side < 2; ++side) mem.stack.push_back({side ? a : b, 0, f.msg[side ? b : a]});
        while (!mem.stack.empty()) {
            const auto [y, depth, above] = mem.stack.back();
            mem.stack.pop_back();
            if (g.src[y] < g.n) continue;
            const Word* inside = &f.found[(size_t)y * W];
            const auto bound = [&]() __attribute__((always_inline)) {
                Bound most{};
                for (int k = 0; k < W; ++k) {
                    uint64_t reach = 0;
                    for (int s = 0; s < S; ++s) reach |= x[k][s] & (above[k][s] | inside[k][s]);
                    const uint64_t saved = reach & ~mem.home[k], lost = mem.home[k] & ~reach;
                    for (int r = 0; r < classes; ++r) { most.saved[r] += std::popcount(saved & site[k][r]); most.lost[r] += std::popcount(lost & site[k][r]); }
                }
                return most;
            };
            if (skip(y, bound)) continue;
            const auto in = g.child[y];
            for (int i = 0; i < 2; ++i) {
                const int z = in[i];
                const Word *next = f.msg[in[1 - i]], *behind = f.msg[z];
                Word* out = mem.at(2 * depth + i, W);
                Hit h{z, y, {}, {}};
                for (int k = 0; k < W; ++k) {
                    uint64_t both = 0;
                    for (int s = 0; s < S; ++s) both |= above[k][s] & next[k][s];
                    uint64_t ok = 0, match = 0, broad = 0;
                    for (int s = 0; s < S; ++s) {
                        const uint64_t p = above[k][s], q = next[k][s], v = (p & q) | ((p | q) & ~both), w = behind[k][s], u = x[k][s];
                        out[k][s] = v;
                        ok |= v & w;
                        match |= u & v & w;
                        broad |= u & (v | w);
                    }
                    const uint64_t now = match | (~ok & broad), changed = now ^ mem.home[k];
                    if (!changed) continue;
                    for (int r = 0; r < classes; ++r) {
                        const uint64_t c = changed & site[k][r];
                        const int m = std::popcount(c);
                        h.diff[r] += m;
                        h.gain[r] += 2 * std::popcount(now & c) - m;
                    }
                }
                emit(h);
                if (g.src[z] >= g.n) mem.stack.push_back({z, depth + 1, out});
            }
        }
    }
    template<class Skip, class Emit> CLADON_WIDE void scan_wide(const Fitch<S>& f, const Classes& site, int classes, int d, Arena& mem, Skip& skip, Emit& emit) { scan_impl(f, site, classes, d, mem, skip, emit); }
    template<class Skip, class Emit> static void scan(const Fitch<S>& f, const Classes& site, int classes, int d, Arena& mem, Skip&& skip, Emit&& emit) {
        if (wide_cpu()) scan_wide(f, site, classes, d, mem, skip, emit); else scan_impl(f, site, classes, d, mem, skip, emit);
    }

    // Edge in [from, to) that x costs least on; ties go to the lower number.
    struct Place { int cost, edge; };
    CLADON_INLINE Place cheapest_impl(const Word* mid, const Word* x, int from, int to, int width) {
        Place best{std::numeric_limits<int>::max(), from};
        for (int e = from; e < to; ++e) {
            int cost = 0;
            for (int k = 0; k < width; ++k) {
                const Word& m = mid[(size_t)e * width + k];
                uint64_t ok = 0;
                for (int s = 0; s < S; ++s) ok |= m[s] & x[k][s];
                cost += std::popcount(~ok);
            }
            if (cost < best.cost) best = {cost, e};
        }
        return best;
    }
    CLADON_WIDE Place cheapest_wide(const Word* mid, const Word* x, int from, int to, int width) { return cheapest_impl(mid, x, from, to, width); }
    static Place cheapest(const Word* mid, const Word* x, int from, int to, int width) {
        return wide_cpu() ? cheapest_wide(mid, x, from, to, width) : cheapest_impl(mid, x, from, to, width);
    }
};

// -------------------------------------------------------------------------------------------------
// Search
// -------------------------------------------------------------------------------------------------
// What a round looks at: rearrangements next to a change; remembered ones that may have become worthwhile; all there are.
enum class Scope { CHANGES, DUE, ALL };

template<int S> struct TreeSearch {
    using Kernels = ParsimonyKernels<S>;
    using Word = typename Fitch<S>::Word;
    using Pass = typename RatioEngine<S>::Pass;
    const Data<S>& data;
    Fitch<S> fitch;
    RatioEngine<S> engine;
    vector<uint8_t> warm;          // vertices next to a change or a waiting move
    int interchanges = 0, regrafts = 0;

    template<int D> struct Item {
        array<double, D> t{}, best{};                  // lengths to try next; the best yet
        double gain = -INFINITY, seen = NAN;           // what the best ones gain; log likelihood of the tree at that time (NaN: not looked at)
    };
    struct Offer {                                     // a place that a subtree might move to
        int z;
        array<double, RATES + 1> key;                  // changes saved in the nested sets of slowest classes, optimistic total
        Item<3> fit;                                   // the moved branch, the near and the far part of the target
    };
    struct Memory {                                    // kept from round to round
        vector<vector<Offer>> offers;                  // the best places for every subtree
        vector<Item<1>> gap;                           // the edge that closes the gap which a subtree would leave
        vector<array<Item<5>, 2>> swaps;               // the interchanges around every edge
    } known;

    explicit TreeSearch(const Data<S>& d) : data(d), fitch(d), engine(d), warm(2 * d.n - 2, 1) {
        const int E = 2 * d.n - 3;
        known.offers.resize(2 * E);
        known.gap.resize(2 * E);
        known.swaps.resize(E);
    }

    bool near(const Graph& g, int d) const { return warm[g.src[d]] || warm[g.src[d ^ 1]]; }
    template<class Move> void mark(const Graph& g, const Move& q) {
        const auto [a, b] = g.child[q.d ^ 1];
        for (int x : {g.src[q.d ^ 1], g.src[q.d], g.src[a], g.src[b], g.src[q.z], g.src[q.z ^ 1]}) warm[x] = 1;
    }
    template<class Move> void heat(const Graph& g, const vector<Move>& moves) {
        warm.assign(g.V_cnt, 0);
        for (const Move& q : moves) mark(g, q);
    }
    // Only subtrees with a change on their branch can gain by moving.
    bool movable(const Graph& g, int d) const { return g.src[d ^ 1] >= g.n && Fitch<S>::disjoint(fitch.msg[d], fitch.msg[d ^ 1], fitch.width) > 0; }

    // ---------------------------------------------------------------------------------------------
    // Start tree
    // ---------------------------------------------------------------------------------------------
    // Stepwise addition: the most complete sequences first, each on the branch where it costs fewest extra changes. The state sets
    // of both directions of every branch are kept current; an update stops where a set no longer changes.
    Tree grow() const {
        const int n = data.n, E = 2 * n - 3, width = fitch.width;
        const size_t bytes = (size_t)width * sizeof(Word);
        auto leaf = [&](int u) { return fitch.leaves.data() + (size_t)u * width; };
        vector<int> observed(n, 0), order(n), src(2 * E);
        for (int u = 0; u < n; ++u)
            for (int k = 0; k < width; ++k) {
                uint64_t missing = ~uint64_t(0);
                for (int s = 0; s < S; ++s) missing &= leaf(u)[k][s];
                observed[u] += std::popcount(~missing);
            }
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return observed[a] > observed[b]; });

        vector<Word> set((size_t)2 * E * width), mid((size_t)E * width), fresh(width);
        vector<array<int, 3>> leaving(2 * n - 2, {-1, -1, -1});
        auto at = [&](int d) { return set.data() + (size_t)d * width; };
        auto join = [&](int out, int x, int y) { Fitch<S>::merge(at(out), at(x), at(y), width); };
        auto combine = [&](int e) { Fitch<S>::merge(mid.data() + (size_t)e * width, at(2 * e), at(2 * e + 1), width); };
        for (int k = 0; k < 3; ++k) {
            src[2 * k] = order[k]; src[2 * k + 1] = n;
            leaving[order[k]][0] = 2 * k; leaving[n][k] = 2 * k + 1;
            std::memcpy(at(2 * k), leaf(order[k]), bytes);
        }
        for (int k = 0; k < 3; ++k) { join(2 * k + 1, 2 * ((k + 1) % 3), 2 * ((k + 2) % 3)); combine(k); }

        vector<int> todo;
        for (int i = 3; i < n; ++i) {
            const int x = order[i], count = 2 * i - 3, c = n + i - 2;
            typename Kernels::Place best{std::numeric_limits<int>::max(), 0};
            #pragma omp parallel if ((size_t)count * width * S > 65536)
            {
                typename Kernels::Place own{std::numeric_limits<int>::max(), 0};
                #pragma omp for schedule(static) nowait
                for (int part = 0; part < count; part += 256) {
                    const auto p = Kernels::cheapest(mid.data(), leaf(x), part, std::min(count, part + 256), width);
                    if (p.cost < own.cost) own = p;
                }
                #pragma omp critical
                if (own.cost < best.cost || (own.cost == best.cost && own.edge < best.edge)) best = own;
            }
            // edge e = (u, v) becomes (u, c); f = (c, v); h = (c, x)
            const int e = best.edge, f = count, h = count + 1, v = src[2 * e + 1];
            src[2 * e + 1] = src[2 * f] = src[2 * h] = c;
            src[2 * f + 1] = v; src[2 * h + 1] = x;
            for (int& d : leaving[v]) if (d == 2 * e + 1) d = 2 * f + 1;
            leaving[c] = {2 * e + 1, 2 * f, 2 * h};
            leaving[x][0] = 2 * h + 1;
            std::memcpy(at(2 * f + 1), at(2 * e + 1), bytes);
            std::memcpy(at(2 * h + 1), leaf(x), bytes);
            join(2 * e + 1, 2 * f + 1, 2 * h + 1);
            join(2 * f, 2 * e, 2 * h + 1);
            join(2 * h, 2 * e, 2 * f + 1);
            combine(e); combine(f); combine(h);
            todo.assign({2 * e + 1, 2 * f});
            while (!todo.empty()) {
                const int d = todo.back(); todo.pop_back();
                const int end = src[d ^ 1];
                if (end < n) continue;
                int out[2], k = 0;
                for (int q : leaving[end]) if (q != (d ^ 1)) out[k++] = q;
                for (int j = 0; j < 2; ++j) {
                    Fitch<S>::merge(fresh.data(), at(d), at(out[1 - j] ^ 1), width);
                    if (std::memcmp(fresh.data(), at(out[j]), bytes) == 0) continue;
                    std::memcpy(at(out[j]), fresh.data(), bytes);
                    combine(out[j] / 2);
                    todo.push_back(out[j]);
                }
            }
        }
        Tree t;
        t.N = n;
        for (int e = 0; e < E; ++e) t.edges.push_back({src[2 * e], src[2 * e + 1], 0.0, 1.0});
        t.adj_node.assign((size_t)(2 * n - 2) * 3, -1);
        t.adj_edge.assign((size_t)(2 * n - 2) * 3, -1);
        t.rebuild_adj();
        return t;
    }

    // Subtree moves while the parsimony length falls: full round, then only next to changes, until a full round finds nothing.
    void shorten(Tree& t) {
        struct Best { int d = -1, z = -1, gain = 0; };
        const typename Kernels::Classes one(fitch.width, array<uint64_t, RATES>{~uint64_t(0)});
        int length = fitch.refresh(t);
        bool everywhere = true;
        while (true) {
            const Graph g = fitch.g;
            fitch.survey();
            vector<Best> best(2 * g.E);
            #pragma omp parallel
            {
                typename Kernels::Arena mem;
                #pragma omp for schedule(dynamic, 1)
                for (int d = 0; d < 2 * g.E; ++d) {
                    if ((!everywhere && !near(g, d)) || !movable(g, d)) continue;
                    auto hopeless = [&](int, auto&& bound) { const auto b = bound(); return b.saved[0] - b.lost[0] < std::max(1, best[d].gain); };
                    Kernels::scan(fitch, one, 1, d, mem, hopeless, [&](const typename Kernels::Hit& h) {
                        if (h.gain[0] > best[d].gain || (h.gain[0] == best[d].gain && h.gain[0] > 0 && h.z < best[d].z)) best[d] = {d, h.z, h.gain[0]};
                    });
                }
            }
            std::erase_if(best, [](const Best& x) { return x.d < 0; });
            std::sort(best.begin(), best.end(), [](const Best& a, const Best& b) { return a.gain != b.gain ? a.gain > b.gain : a.d < b.d; });
            heat(g, best);
            auto apply = [&](const Best& q, Tree& u) { g.regraft(t, u, q.d, q.z); };
            const auto take = compatible(g, t, best, apply);
            bool shorter = false;
            for (int n = (int)take.size(); n > 0 && !shorter; n /= 2) {
                Tree u = t;
                for (int i = 0; i < n; ++i) apply(best[take[i]], u);
                u.rebuild_adj();
                const int now = fitch.refresh(u);
                if (now < length) { length = now; t = std::move(u); shorter = true; }
            }
            if (!shorter) { fitch.refresh(t); if (everywhere) return; }
            everywhere = !shorter;
        }
    }

    // Branch lengths from the share of sites that change on a branch among those observed on both of its sides.
    void measure(Tree& t) {
        const Graph g(t);
        vector<int> change(g.E, 0), seen(g.E, 0);
        #pragma omp parallel
        {
            vector<uint32_t> set(2 * g.E);
            vector<uint8_t> any(2 * g.E);
            vector<int> c(g.E, 0), b(g.E, 0);
            #pragma omp for schedule(static)
            for (int i = 0; i < data.p; ++i) {
                for (int d : g.order) {
                    const int x = g.src[d];
                    if (x < g.n) { set[d] = data.get(x, i); any[d] = set[d] != Data<S>::full; continue; }
                    const auto [p, q] = g.child[d];
                    const uint32_t both = set[p] & set[q];
                    set[d] = both ? both : (set[p] | set[q]);
                    any[d] = any[p] | any[q];
                }
                for (int e = 0; e < g.E; ++e) {
                    c[e] += data.weight[i] * !(set[2 * e] & set[2 * e + 1]);
                    b[e] += data.weight[i] * (any[2 * e] && any[2 * e + 1]);
                }
            }
            #pragma omp critical
            for (int e = 0; e < g.E; ++e) { change[e] += c[e]; seen[e] += b[e]; }
        }
        const double min_t = min_branch_len(data.m);
        for (int e = 0; e < g.E; ++e) t.edges[e].length = std::max(min_t, -std::log1p(-(change[e] + 0.5) / (seen[e] + 1.0)));
    }

    // ---------------------------------------------------------------------------------------------
    // Candidates
    // ---------------------------------------------------------------------------------------------
    // What the changes saved and lost by a regraft say about its likelihood. A change saved at a site of rate class r is worth
    // log(P_same / P_other) on the moved branch.
    struct Forecast {
        Rates worth;
        double most, steep;
        Forecast(const Model<S>& m, double length, int offered) {
            double other = 1.0;
            for (double a : m.pi) other -= a * a;
            other = std::max(1e-12, other);
            for (int r = 0; r < RATES; ++r) {
                const double x = std::max(1e-300, length * m.rate[r] / other);
                worth[r] = std::log1p(1.0 / std::max(1e-300, (1.0 - other) * std::expm1(x)));
            }
            most = std::sqrt(2.0 * std::log((double)offered));        // standard errors by which the best of so many places may be lucky
            steep = most * *std::max_element(worth.begin(), worth.end()) / 2.0;
        }
        double gain(const int* saved) const { double x = 0.0; for (int r = 0; r < RATES; ++r) x += worth[r] * saved[r]; return x; }
        double square(const int* differ) const { double x = 0.0; for (int r = 0; r < RATES; ++r) x += worth[r] * worth[r] * differ[r]; return x; }
        // Treat the union test as simultaneous upper bounds on savings and
        // lower bounds on losses. With U,V the gain and second moment at
        // that corner, a gain decrease d allows the second moment to grow
        // by at most max(worth)*d. Maximize U-d+z sqrt(V+max(worth)*d).
        struct Ceiling {
            int prefix[RATES];
            double score;
            bool below(const vector<Offer>& front) const {
                if (score < 0.0 && *std::max_element(prefix, prefix + RATES) <= 0) return true;
                for (const auto& v : front) if (score < v.key[RATES]) {
                    bool dominates = true;
                    for (int i = 0; i < RATES; ++i) dominates &= prefix[i] <= v.key[i];
                    if (dominates) return true;
                }
                return false;
            }
        };
        Ceiling ceiling(const typename Kernels::Bound& b, double z, int sites) const {
            int net[RATES], differ[RATES], prefix = 0;
            Ceiling c;
            for (int r = 0; r < RATES; ++r) {
                net[r] = b.saved[r] - b.lost[r];
                differ[r] = b.saved[r] + b.lost[r];
                c.prefix[r] = prefix += net[r];
            }
            const double W = *std::max_element(worth.begin(), worth.end());
            const double U = gain(net), V = square(differ);
            const double sd = std::sqrt(V);
            c.score = U + (sd >= z * W / 2 ? z * sd : z * z * W / 4 + V / W);
            // Keep near-ties on the full scan; use a scale for the *absolute*
            // error, since the gain can be arbitrarily close to cancellation.
            c.score += std::sqrt(std::numeric_limits<double>::epsilon()) * (1 + z) * std::max(W, 1.0) * sites;
            return c;
        }
        // True if no edge in a part of the tree can save changes in the slowest classes or be better within `most` standard errors. The
        // forecast grows with every site saved and, once its error is large enough, falls with every site lost, so the most sites that
        // can be saved against the fewest that must be lost decide.
        bool hopeless(const typename Kernels::Bound& b) const {
            int net[RATES], differ[RATES], saved = 0;
            for (int r = 0; r < RATES; ++r) {
                net[r] = b.saved[r] - b.lost[r];
                differ[r] = b.saved[r] + b.lost[r];
                if ((saved += net[r]) > 0) return false;
            }
            const double sd = std::sqrt(square(differ));
            return sd >= steep && gain(net) + most * sd < 0.0;
        }
    };
    // For subtree d of fitch's tree. It is offered every edge outside but the two it hangs from now, and its present place.
    Forecast forecast(const Tree& t, const Model<S>& m, int d) const {
        const auto [a, b] = fitch.g.child[d ^ 1];
        return {m, t.edges[d / 2].length, 2 * (fitch.taxa[a] + fitch.taxa[b]) - 3};
    }
    typename Kernels::Classes classes_of_sites() const {
        typename Kernels::Classes site(fitch.width, array<uint64_t, RATES>{});
        for (int j = 0; j < fitch.used; ++j) site[j / 64][engine.modal[fitch.sites[j]]] |= uint64_t(1) << (j % 64);
        return site;
    }

    // Brings the remembered places up to date. For every subtree they are the Pareto front, over all places on offer, of the changes saved in
    // the nested sets of slowest classes and of an optimistic total: the forecast plus sqrt(2 log m) standard errors, the expected maximum
    // of the noise over the m places. Next to a change means that the subtree or the place is.
    void nominate(const Tree& t, const Model<S>& m, Scope scope) {
        fitch.refresh(t);
        fitch.survey();
        const Graph& g = fitch.g;
        const auto site = classes_of_sites();
        vector<uint8_t> touched(2 * g.E, 0);                                 // is there a change behind this edge?
        for (int d : g.order) if (g.src[d] >= g.n) for (int c : g.child[d]) touched[d] |= touched[c] || near(g, c);
        for (int e = 0; e < g.E; ++e) {
            if (g.src[2 * e] < g.n || g.src[2 * e + 1] < g.n) continue;
            const auto a = g.child[2 * e], b = g.child[2 * e + 1];
            if (near(g, 2 * e) || near(g, a[0]) || near(g, a[1]) || near(g, b[0]) || near(g, b[1])) known.swaps[e] = {};
        }
        #pragma omp parallel
        {
            typename Kernels::Arena mem;
            vector<Offer> before;
            #pragma omp for schedule(dynamic, 1)
            for (int d = 0; d < 2 * g.E; ++d) {
                auto& best = known.offers[d];
                const bool all = scope == Scope::ALL || near(g, d);
                before.clear();
                if (near(g, d)) { best.clear(); known.gap[d] = {}; }
                else if (all) before.swap(best);
                else std::erase_if(best, [&](const Offer& x) { return near(g, x.z); });
                if (!movable(g, d)) continue;
                const Forecast f = forecast(t, m, d);
                auto skip = [&](int y, auto&& bound) {
                    if (!all && !touched[y]) return true;
                    const auto b = bound();
                    return f.hopeless(b) || f.ceiling(b, f.most, data.m).below(best);
                };
                Kernels::scan(fitch, site, RATES, d, mem, skip, [&](const typename Kernels::Hit& h) {
                    if (!all && !near(g, h.z)) return;
                    array<double, RATES + 1> key;
                    int saved = 0;
                    for (int r = 0; r < RATES; ++r) key[r] = saved += h.gain[r];
                    const double sum = f.gain(h.gain);
                    key[RATES] = sum + f.most * std::sqrt(std::max(0.0, f.square(h.diff) - sum * sum / data.m));
                    bool keep = *std::max_element(key.begin(), key.end()) > 0.0;                // staying where it is scores 0
                    for (size_t i = 0; keep && i < best.size();) {
                        bool better = false, worse = false;
                        for (int j = 0; j <= RATES; ++j) { better |= key[j] > best[i].key[j]; worse |= key[j] < best[i].key[j]; }
                        if (!better && (worse || best[i].z < h.z)) keep = false;
                        else if (worse) ++i;
                        else { best[i] = best.back(); best.pop_back(); }
                    }
                    if (keep) best.push_back({h.z, key, {}});
                });
                for (Offer& y : best) for (const Offer& x : before) if (x.z == y.z) y.fit = x.fit;
            }
        }
    }

    // For every subtree, keep rival places whose forecast deficit is within the derived resample-extremum
    // bound sqrt(2 ln DRAWS) (~3.745 SEs for 1,112 draws — places capable of winning at least one resample),
    // ordered by deficit and bounded by a per-subtree O(N) memory/work safety cap (64 by default).
    static constexpr size_t MAX_PLACES = 64;
    vector<array<int, 2>> near_places(const Tree& t, const Model<S>& m) {
        fitch.refresh(t);
        fitch.survey();
        const Graph& g = fitch.g;
        const auto site = classes_of_sites();
        const double z_cut = std::sqrt(2.0 * std::log((double)Resampling::DRAWS));
        const size_t cap = MAX_PLACES;
        using Place = std::pair<double, int>;          // deficit, edge
        vector<vector<int>> chosen(2 * g.E);
        #pragma omp parallel
        {
            typename Kernels::Arena mem;
            vector<Place> pool;
            #pragma omp for schedule(dynamic, 1)
            for (int d = 0; d < 2 * g.E; ++d) {
                if (g.src[d ^ 1] < g.n) continue;
                const Forecast f = forecast(t, m, d);
                const double cut = std::min(f.most, z_cut);
                pool.clear();
                auto skip = [&](int, auto&& bound) {
                    const double z = pool.size() == cap ? std::min(cut, std::max(0.0, pool.front().first)) : cut;
                    const auto b = bound();
                    return f.hopeless(b) || f.ceiling(b, z, data.m).score < 0.0;
                };
                Kernels::scan(fitch, site, RATES, d, mem, skip, [&](const typename Kernels::Hit& h) {
                    const double sum = f.gain(h.gain), sd = std::sqrt(std::max(0.0, f.square(h.diff) - sum * sum / data.m));
                    if (sum + cut * sd >= 0.0) {
                        const Place p(sd > 0.0 ? -sum / sd : 0.0, h.z);
                        if (pool.size() == cap) {
                            if (!(p < pool.front())) return;
                            std::pop_heap(pool.begin(), pool.end());
                            pool.pop_back();
                        }
                        pool.push_back(p);
                        std::push_heap(pool.begin(), pool.end());
                    }
                });
                const size_t keep = std::min(cap, pool.size());
                const auto end = pool.begin() + keep;
                std::partial_sort(pool.begin(), end, pool.end());
                chosen[d].reserve(keep);
                for (auto it = pool.begin(); it != end; ++it) chosen[d].push_back(it->second);
            }
        }
        vector<array<int, 2>> out;
        for (int d = 0; d < 2 * g.E; ++d) for (int z : chosen[d]) out.push_back({d, z});
        return out;
    }

    // Candidate k of the engine's lists (interchanges first) as a change to the tree the engine is set to.
    Rearrangement candidate(int k, double gain) const {
        if (k >= (int)engine.swap.size()) {
            const auto& c = engine.move[k - engine.swap.size()];
            return {c.d, c.z, c.t[0], c.t[1], c.t[2], c.gap, gain};
        }
        const auto& c = engine.swap[k];
        const auto a = engine.g.child[2 * c.e], b = engine.g.child[2 * c.e + 1];
        const int j = c.which;
        return {a[0], b[j], c.t[0], c.t[4], c.t[2 + j], c.t[1], gain, b[1 - j], c.t[3 - j]};
    }
    static void sort_by_gain(vector<Rearrangement>& q) {
        std::sort(q.begin(), q.end(), [](const Rearrangement& a, const Rearrangement& b) { return a.gain != b.gain ? a.gain > b.gain : std::tie(a.d, a.z) < std::tie(b.d, b.z); });
    }

    // Records the value at x.t and takes a Newton step; returns the improvement still expected (0 when it is not worth another pass).
    template<int D> double advance(Item<D>& x, Info<D>& v, double also, double tol) const {
        if (std::isnan(v.ll) || (std::isinf(v.ll) && v.ll > 0.0)) throw std::runtime_error("TreeSearch::advance: non-finite candidate likelihood");
        if (!(v.ll > -INFINITY)) return 0.0;
        if (v.ll <= x.gain) return 0.0;
        x.gain = v.ll;
        x.best = x.t;
        const auto [step_gain, next] = v.advance(x.t, min_branch_len(data.m));
        const double expected = step_gain + also;
        if (expected <= std::max(tol, TENTH * std::abs(x.gain))) return 0.0;
        x.t = next;
        return expected;
    }

    // Fills the engine's lists with the remembered candidates that are wanted, at their best lengths. Returns where those are kept.
    struct Listed { vector<Item<5>*> swap; vector<Item<3>*> move; };
    template<class Wanted> Listed enlist(Wanted&& wanted) {
        const Graph& g = engine.g;
        Listed out;
        engine.clear();
        for (int e = 0; e < g.E; ++e)
            for (int j = 0; j < 2; ++j) {
                auto& x = known.swaps[e][j];
                if (g.src[2 * e] < g.n || g.src[2 * e + 1] < g.n || !wanted(x)) continue;
                engine.swap.push_back({e, j, {}});
                for (int k = 0; k < 5; ++k) engine.swap.back().t[k] = (float)x.best[k];
                out.swap.push_back(&x);
            }
        vector<std::pair<Route, Item<3>*>> route;
        for (int d = 0; d < 2 * g.E; ++d)
            for (Offer& y : known.offers[d]) {
                if (!wanted(y.fit)) continue;
                Route r(g, d, y.z);
                if (r.z != y.z) { y.z = r.z; std::swap(y.fit.best[1], y.fit.best[2]); }  // a change on the way has turned it round
                if (r.through.size() > 1) route.emplace_back(std::move(r), &y.fit);      // the rest are interchanges
            }
        std::sort(route.begin(), route.end(), [](const auto& x, const auto& y) {
            const Route &a = x.first, &b = y.first;
            return std::tie(a.d, a.side, a.through, a.z) < std::tie(b.d, b.side, b.through, b.z);
        });
        for (const auto& [q, x] : route) { engine.add_move(q, x->best, known.gap[q.d].best[0]); out.move.push_back(x); }
        return out;
    }

    // Profiles the candidates of a round for the tree the engine is set to; returns those that raise its log likelihood ll, best first.
    // A remembered candidate is due when the tree has gained more since it was measured than it fell short by then.
    vector<Rearrangement> profile(const Tree& t, const Model<S>& m, double ll, Scope scope) {
        const double tol = single_resolution(ll);
        if (scope != Scope::DUE) nominate(t, m, scope);
        const auto [swap, move] = enlist([&](const auto& x) {
            return scope == Scope::CHANGES ? std::isnan(x.seen) : scope == Scope::DUE ? x.gain + (ll - x.seen) > tol : x.seen != ll;
        });
        const Graph& g = engine.g;
        auto& gap = known.gap;
        const double min_t = min_branch_len(data.m);
        auto len = [&](int d) { return std::max(min_t, t.edges[d / 2].length); };
        auto begin = [&](auto& x, const auto& lengths) { x.t = std::isfinite(x.gain) ? x.best : lengths; x.gain = -INFINITY; x.seen = ll; };
        Pass p;
        for (int i = 0; i < (int)swap.size(); ++i) {
            const int e = engine.swap[i].e;
            const auto a = g.child[2 * e], b = g.child[2 * e + 1];
            begin(*swap[i], array<double, 5>{len(a[0]), len(a[1]), len(b[0]), len(b[1]), len(2 * e)});
            p.swap.push_back(i);
        }
        for (int i = 0; i < (int)move.size(); ++i) {
            const auto& c = engine.move[i];
            begin(*move[i], array<double, 3>{len(c.d), 0.5 * len(c.z), 0.5 * len(c.z)});
            if (i == 0 || engine.move[i - 1].d != c.d) begin(gap[c.d], array<double, 1>{len(c.a) + len(c.b)});
            p.move.push_back(i);
        }

        vector<double> gap_at_best(move.size(), 0.0);
        while (!p.move.empty() || !p.swap.empty()) {
            p.gap.clear();
            for (int i : p.move) {
                auto& c = engine.move[i];
                for (int k = 0; k < 3; ++k) c.t[k] = (float)move[i]->t[k];
                c.gap = (float)gap[c.d].t[0];
                if (p.gap.empty() || p.gap.back() != c.d) p.gap.push_back(c.d);
            }
            for (int i : p.swap) for (int k = 0; k < 5; ++k) engine.swap[i].t[k] = (float)swap[i]->t[k];
            engine.run(p);

            // What the round has found (the best target of every subtree, every interchange) and what another pass would add to it.
            vector<double> top(2 * g.E, 0.0), hope(2 * g.E, 0.0), gap_step(2 * g.E, 0.0);
            double found = 0.0, more = 0.0;
            vector<int> moves, swaps;
            for (size_t k = 0; k < p.gap.size(); ++k) gap_step[p.gap[k]] = advance<1>(gap[p.gap[k]], p.g[k], 0.0, tol);
            for (size_t k = 0; k < p.move.size(); ++k) {
                const int i = p.move[k], d = engine.move[i].d;
                const double before = move[i]->gain, expected = advance<3>(*move[i], p.m[k], gap_step[d], tol);
                if (move[i]->gain > before) gap_at_best[i] = engine.move[i].gap;
                if (expected > 0.0) { moves.push_back(i); hope[d] = std::max(hope[d], move[i]->gain + expected); }
            }
            for (size_t k = 0; k < p.swap.size(); ++k) {
                const int i = p.swap[k];
                const double expected = advance<5>(*swap[i], p.s[k], 0.0, tol);
                if (expected > 0.0) { swaps.push_back(i); more += std::max(0.0, swap[i]->gain + expected) - std::max(0.0, swap[i]->gain); }
            }
            for (size_t i = 0; i < move.size(); ++i) top[engine.move[i].d] = std::max(top[engine.move[i].d], move[i]->gain);
            for (int d = 0; d < 2 * g.E; ++d) { found += top[d]; more += std::max(0.0, hope[d] - top[d]); }
            for (const auto* x : swap) found += std::max(0.0, x->gain);
            p.move = std::move(moves);
            p.swap = std::move(swaps);
            if (more <= std::max(tol, TENTH * found)) break;
        }

        for (size_t i = 0; i < swap.size(); ++i) for (int k = 0; k < 5; ++k) engine.swap[i].t[k] = (float)swap[i]->best[k];
        for (size_t i = 0; i < move.size(); ++i) {
            for (int k = 0; k < 3; ++k) engine.move[i].t[k] = (float)move[i]->best[k];
            engine.move[i].gap = (float)gap_at_best[i];
        }
        vector<Rearrangement> ready;
        for (size_t i = 0; i < swap.size(); ++i) if (swap[i]->gain > tol) ready.push_back(candidate((int)i, swap[i]->gain));
        for (size_t i = 0; i < move.size(); ++i) if (move[i]->gain > tol) ready.push_back(candidate((int)(swap.size() + i), move[i]->gain));
        sort_by_gain(ready);
        return ready;
    }

    // ---------------------------------------------------------------------------------------------
    // Rounds
    // ---------------------------------------------------------------------------------------------
    // Branch lengths and rate shape; with `all` everything that is free, which for nucleotides includes the exchangeabilities.
    double fit(Tree& t, Model<S>& m, double stop, bool all = false) {
        const bool exchange = all && S == 4;
        return fit_parameters<S>([&](const Tree& a, const Model<S>& b, Stats<S>& z) { return engine.eval(a, b, z, exchange); }, t, m, stop, exchange, min_branch_len(data.m));
    }

    // Applies all compatible moves and refits; halves the set while the likelihood does not rise. Returns false when nothing was kept.
    bool round(Tree& t, Model<S>& m, Scope scope) {
        engine.set(t, m);
        const double ll = engine.posterior();
        const auto ready = profile(t, m, ll, scope);
        const Graph g = engine.g;
        heat(g, ready);
        auto apply = [&](const Rearrangement& q, Tree& u) { q.apply(g, t, u, min_branch_len(data.m)); };
        const auto take = compatible(g, t, ready, apply);
        for (int n = (int)take.size(); n > 0; n /= 2) {
            Tree u = t;
            Model<S> w = m;
            double hope = 0.0;
            for (int i = 0; i < n; ++i) { apply(ready[take[i]], u); hope += ready[take[i]].gain; }
            u.rebuild_adj();
            const double value = fit(u, w, std::max(single_resolution(ll), TENTH * hope));
            if (value <= ll + single_resolution(ll)) continue;
            for (int i = 0; i < n; ++i) ++(ready[take[i]].fifth >= 0 ? interchanges : regrafts);
            t = std::move(u);
            m = w;
            return true;
        }
        return false;
    }

    // How strongly a tree favours clades of few taxa: the exponent c in P(tree) ~ product over inner branches of size^-c, where size is the
    // number of taxa on the smaller side. (0: all trees are equally likely; about 1: pure birth; negative: ladders.) Fitted to the branches
    // that have length, by which of its three arrangements each of them realises, under Jeffreys' prior, which keeps it finite.
    static double shape(const Graph& g, const Tree& t, const vector<int>& size, double min_t) {
        vector<array<double, 3>> x;                    // log sizes of the three arrangements; the first is that of the tree
        for (int e = 0; e < g.E; ++e) {
            if (g.src[2 * e] < g.n || g.src[2 * e + 1] < g.n || bare(t, e, min_t)) continue;
            const auto [a, b] = g.child[2 * e];
            const auto [c, d] = g.child[2 * e + 1];
            x.push_back({});
            for (int k = 0; k < 3; ++k) {
                const int with = size[a] + size[k == 0 ? b : k == 1 ? c : d];
                x.back()[k] = std::log((double)std::min(with, g.n - with));
            }
        }
        auto score = [&](double c) {                   // derivative of the penalised log likelihood
            double sum = 0.0, square = 0.0, cube = 0.0;
            for (const auto& v : x) {
                const auto [low, high] = std::minmax({v[0], v[1], v[2]});
                double w[3], all = 0.0, mean = 0.0;
                for (int k = 0; k < 3; ++k) all += w[k] = std::exp(-c * (v[k] - (c > 0.0 ? low : high)));
                for (int k = 0; k < 3; ++k) mean += (w[k] /= all) * v[k];
                sum += mean - v[0];
                for (int k = 0; k < 3; ++k) { const double y = v[k] - mean; square += w[k] * y * y; cube += w[k] * y * y * y; }
            }
            return square > 0.0 ? sum - 0.5 * cube / square : 0.0;
        };
        double low = 0.0, high = 0.0;
        for (double step = 1.0; score(low) < 0.0; step *= 2.0) low -= step;
        for (double step = 1.0; score(high) > 0.0; step *= 2.0) high += step;
        for (int it = 0; it < 100 && high - low > 1e-6; ++it) { const double c = 0.5 * (low + high); (score(c) > 0.0 ? low : high) = c; }
        return 0.5 * (low + high);
    }
    static bool bare(const Tree& t, int e, double min_t) { return t.edges[e].length <= 2.0 * min_t; }

    // An inner branch without length leaves its three arrangements equally likely. This keeps the most probable ones: the length is
    // integrated out under an exponential prior with the mean of all inner branches, which gives rate / (rate - slope) for a likelihood that
    // changes by `slope` at length zero, and the arrangements are weighted by the shape that the rest of the tree has. Swaps are kept only
    // while they raise the total over the tree, so this ends.
    void settle(Tree& t, const Model<S>& m) {
        warm.assign(2 * data.n - 2, 0);
        Tree u = t;
        double before = -INFINITY, bend = NAN;
        while (true) {
            engine.set(u, m);
            engine.posterior();
            engine.clear();
            const Graph g = engine.g;
            auto len = [&](int d) { return u.edges[d / 2].length; };
            Pass p;
            double mean = 0.0;
            int inner = 0;
            for (int e = 0; e < g.E; ++e) {
                if (g.src[2 * e] < g.n || g.src[2 * e + 1] < g.n) continue;
                mean += len(2 * e);
                ++inner;
                if (!bare(u, e, min_branch_len(data.m))) continue;
                const auto a = g.child[2 * e], b = g.child[2 * e + 1];
                for (int j = 0; j < 3; ++j) {
                    p.swap.push_back((int)engine.swap.size());
                    engine.swap.push_back({e, j, {(float)len(a[0]), (float)len(a[1]), (float)len(b[0]), (float)len(b[1]), (float)len(2 * e)}});
                }
            }
            if (p.swap.empty()) return;
            engine.run(p);
            mean /= inner;
            vector<int> size(2 * g.E, 1);              // taxa behind every directed edge
            for (int d : g.order) if (g.src[d] >= g.n) size[d] = size[g.child[d][0]] + size[g.child[d][1]];
            if (std::isnan(bend)) bend = shape(g, u, size, min_branch_len(data.m));
            double sum = 0.0;
            vector<Rearrangement> better;
            for (size_t k = 0; k < p.swap.size(); k += 3) {
                const int e = engine.swap[p.swap[k]].e;
                const auto [a, b] = g.child[2 * e];
                const auto [c, d] = g.child[2 * e + 1];
                bool wants_length = false;
                double value[3];                       // the last one as it is now
                for (int j = 0; j < 3; ++j) {
                    if (!(p.s[k + j].ll > -INFINITY)) { wants_length = true; break; }
                    const double denom = 1.0 - mean * p.s[k + j].g[4];
                    if (!(denom > 0.0)) { wants_length = true; break; }
                    const int with = size[a] + size[j == 0 ? c : j == 1 ? d : b];
                    value[j] = -std::log(denom) - bend * std::log((double)std::min(with, g.n - with));
                }
                if (wants_length) continue;            // positive slope >= rate wants real length; leave to climb
                const int j = value[1] > value[0] ? 1 : 0;
                sum += value[2];
                if (value[j] - value[2] > 1e-6) better.push_back(candidate((int)k + j, value[j] - value[2]));
            }
            if (!(sum > before)) return;
            before = sum;
            t = u;
            if (better.empty()) return;
            sort_by_gain(better);
            auto apply = [&](const Rearrangement& q, Tree& v) { q.apply(g, t, v, min_branch_len(data.m)); };
            for (int i : compatible(g, t, better, apply)) { apply(better[i], u); mark(g, better[i]); }
            u.rebuild_adj();
        }
    }

    Tree start() {
        Tree t = grow();
        shorten(t);
        measure(t);
        return t;
    }

    // Climbs until no move anywhere raises the likelihood of the fully fitted tree. Every accepted round raises it by more than its
    // resolution, so this ends. The cheapest comes first: what is next to a change, a full fit, what is due, what else there is.
    void climb(Tree& t, Model<S>& m) {
        Scope scope = Scope::CHANGES;                  // at first everything counts as changed
        bool fitted = false;
        while (true) {
            if (round(t, m, scope)) { scope = Scope::CHANGES; fitted = false; }
            else if (!fitted) {
                engine.set(t, m);
                fit(t, m, single_resolution(engine.posterior()), true);
                settle(t, m);
                scope = Scope::CHANGES;
                fitted = true;
            }
            else if (scope == Scope::CHANGES) scope = Scope::DUE;
            else if (scope == Scope::DUE) scope = Scope::ALL;
            else return;
        }
    }

    // ---------------------------------------------------------------------------------------------
    // Leaving local optima
    // ---------------------------------------------------------------------------------------------
    // Keeps the better version of every part in which t and other differ, and climbs around the changes. Returns what the likelihood gains.
    // A foreign version pays for lengths that were fitted to other surroundings. Valued inside either tree the two versions pay about the
    // same, so half the difference of the two values is the gain.
    double fuse(Tree& t, Model<S>& m, const Tree& other, const Model<S>& its) {
        const Differences<S> parts(t, other, min_branch_len(data.m));
        vector<typename RatioEngine<S>::Patch> patch[2];
        for (const auto& p : parts.part) for (int k = 0; k < 2; ++k) patch[k].push_back(p.patch[k]);
        engine.set(other, its);
        engine.posterior();
        const auto back = engine.gains(patch[0]);
        engine.set(t, m);
        const double ll = engine.posterior(), tol = single_resolution(ll);
        auto gain = engine.gains(patch[1]);
        vector<int> better;
        for (int k = 0; k < (int)gain.size(); ++k) if ((gain[k] = 0.5 * (gain[k] - back[k])) > tol) better.push_back(k);
        std::sort(better.begin(), better.end(), [&](int a, int b) { return gain[a] != gain[b] ? gain[a] > gain[b] : a < b; });
        for (int n = (int)better.size(); n > 0; n /= 2) {
            Tree u = t;
            Model<S> w = m;
            double hope = 0.0;
            for (int i = 0; i < n; ++i) { parts.replace(better[i], other, u); hope += gain[better[i]]; }
            u.rebuild_adj();
            if (fit(u, w, std::max(tol, TENTH * hope)) <= ll + tol) continue;
            warm.assign(2 * data.n - 2, 0);
            for (int i = 0; i < n; ++i) for (int v : parts.part[better[i]].vertex[0]) warm[v] = 1;
            t = std::move(u);
            m = w;
            while (round(t, m, Scope::CHANGES)) {}
            engine.set(t, m);
            return engine.posterior() - ll;
        }
        return 0.0;
    }

    static constexpr int BATCH = 8;                    // draws prepared together
    // What every candidate in the engine's lists would gain on BATCH resampled alignments, numbered from `first`.
    // Uses O(P) Walker alias (sites <= 65,536) or O(P) Poisson draws (sites > 65,536) seeded by CLADON_SUPPORT_SEED.
    vector<float> resampled_gains(int first) {
        const int P = data.p, swaps = (int)engine.swap.size(), K = swaps + (int)engine.move.size();
        vector<float> count((size_t)P * BATCH, 0.0f), won((size_t)K * BATCH, 0.0f);
        const char* s_env = std::getenv("CLADON_SUPPORT_SEED");
        const uint64_t seed_mix = s_env ? std::strtoull(s_env, nullptr, 10) * 0xBF58476D1CE4E5B9ULL : 0ULL;
        const int64_t total_sites = data.m;
        vector<double> keep;
        vector<int> other;
        if (total_sites <= Resampling::EXACT) {
            keep.resize(P); other.resize(P);
            vector<int> low, high;
            for (int c = 0; c < P; ++c) {
                keep[c] = (double)data.weight[c] / (double)total_sites * P;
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
        for (int b = 0; b < BATCH; ++b) {
            uint64_t x = scramble((uint64_t)(first + b)) ^ seed_mix;
            if (total_sites <= Resampling::EXACT) {
                for (int64_t j = 0; j < total_sites; ++j) {
                    const int c = (int)(Resampling::next(x) % (uint64_t)P);
                    const int pick = Resampling::uniform(x) < keep[c] ? c : other[c];
                    count[(size_t)pick * BATCH + b] += 1.0f;
                }
            } else {
                for (int c = 0; c < P; ++c) {
                    const double mean = data.weight[c];
                    if (mean < 30.0) {
                        const double stop = std::exp(-mean);
                        double prod = 1.0; int k = 0;
                        do { ++k; prod *= std::max(1e-16, Resampling::uniform(x)); } while (prod > stop);
                        count[(size_t)c * BATCH + b] = (float)(k - 1);
                    } else {
                        const double u = std::max(1e-16, Resampling::uniform(x)), v = Resampling::uniform(x);
                        count[(size_t)c * BATCH + b] = (float)std::max(0.0, std::round(mean + std::sqrt(mean) * std::sqrt(-2.0 * std::log(u)) * std::cos(6.283185307179586 * v)));
                    }
                }
            }
        }
        const int group = (int)std::min<size_t>(2 * engine.g.E, std::max<size_t>(1, (size_t(1) << 25) / P));      // affects memory only
        for (int from = 0; from < K; from += group) {
            const int size = std::min(group, K - from);
            Pass p;
            for (int k = from; k < from + size; ++k) (k < swaps ? p.swap : p.move).push_back(k < swaps ? k : k - swaps);
            vector<float> x((size_t)size * P);
            engine.sites(p, x.data());
            resample_gemm_full<BATCH, false>(x.data(), P, count.data(), won.data() + (size_t)from * BATCH, size, P);
        }
        return won;
    }

    // The moves worth another look at an optimum are those the data cannot reject, because they would win on a resampled alignment. A draw
    // resamples the sites, applies every compatible move that wins there, climbs back on the real data around the changes, and keeps the
    // better version of each part in which the outcome differs from the tree. Ends with the first draw that adds less than a tenth of what
    // the draws have added. Returns whether the tree is better.
    bool escape(Tree& t, Model<S>& m) {
        const Tree base = t;
        const Model<S> start = m;
        const Memory first = known;                    // at base; known itself goes with t
        engine.set(t, m);
        const double tol = single_resolution(engine.posterior());
        const Graph g = engine.g;
        enlist([](const auto&) { return true; });
        const auto moves = engine.move;
        const auto swaps = engine.swap;
        const auto steps = engine.steps;
        const int depth = engine.depth;
        vector<Rearrangement> all;
        for (int k = 0; k < (int)(swaps.size() + moves.size()); ++k) all.push_back(candidate(k, 0.0));
        auto apply = [&](const Rearrangement& q, Tree& u) { q.apply(g, base, u, min_branch_len(data.m)); };
        vector<float> won;
        double total = 0.0;
        for (int draw = 0;; ++draw) {
            if (draw % BATCH == 0) {
                engine.move = moves; engine.swap = swaps; engine.steps = steps; engine.depth = depth;
                engine.set(base, start);
                engine.posterior();
                won = resampled_gains(draw);
            }
            vector<Rearrangement> winner, taken;
            for (size_t k = 0; k < all.size(); ++k)
                if (const float gain = won[k * BATCH + draw % BATCH]; gain > 0.0f) { winner.push_back(all[k]); winner.back().gain = gain; }
            sort_by_gain(winner);
            Tree u = base;
            for (int i : compatible(g, base, winner, apply)) { apply(winner[i], u); taken.push_back(winner[i]); }
            u.rebuild_adj();
            heat(g, taken);
            Model<S> w = m;
            fit(u, w, -TENTH);
            Memory own = std::move(known);
            known = first;
            while (round(u, w, Scope::CHANGES)) {}
            known = std::move(own);
            const double gain = fuse(t, m, u, w);
            total += gain;
            if (gain <= std::max(tol, TENTH * total)) return total > 0.0;
        }
    }

    void run(Tree& t, Model<S>& m) {
        climb(t, m);
        if (escape(t, m)) climb(t, m);
    }
};

struct InferredTree {
    Tree tree;                 // with branch supports
    double ll = 0.0, alpha = 1.0;
    int model = 0, interchanges = 0, regrafts = 0;
};

// Maximum-likelihood tree of an alignment (N >= 3) under the best of the candidate models. free_parameters: what each candidate adds
// to the first; pi, evals, U, Uinv: their stationary frequencies and eigendecompositions, one after the other.
template<int S>
InferredTree infer_ml_tree(int N, int M, const uint8_t* aln, int candidates, const int* free_parameters,
                           const double* pi, const double* evals, const double* U, const double* Uinv) {
    const Data<S> data(N, M, aln);
    auto candidate = [&](int k, double alpha) {
        CTMCEigen e;
        e.S = S;
        e.pi.assign(pi + (size_t)k * S, pi + (size_t)(k + 1) * S);
        e.evals.assign(evals + (size_t)k * S, evals + (size_t)(k + 1) * S);
        e.U.assign(U + (size_t)k * S * S, U + (size_t)(k + 1) * S * S);
        e.Uinv.assign(Uinv + (size_t)k * S * S, Uinv + (size_t)(k + 1) * S * S);
        Model<S> m;
        m.init_from_cladon_eigen(e, alpha);
        return m;
    };
    InferredTree out;
    Model<S> model = candidate(0, 1.0);
    if constexpr (S == 4) {    // observed base frequencies, with half a count each
        model.pi.fill(0.5);
        for (int u = 0; u < data.n; ++u)
            for (int p = 0; p < data.p; ++p) {
                const uint32_t state = data.get(u, p);
                if (state != Data<S>::full) model.pi[std::countr_zero(state)] += data.weight[p];
            }
        const double sum = std::accumulate(model.pi.begin(), model.pi.end(), 0.0);
        for (double& x : model.pi) x /= sum;
        model.rebuild();
    }
    TreeSearch<S> search(data);
    out.tree = search.start();
    search.fit(out.tree, model, -TENTH, true);
    if (candidates > 1) {      // Bayesian information criterion at the fitted branch lengths and rate shape
        double least = INFINITY;
        for (int k = 0; k < candidates; ++k) {
            search.engine.set(out.tree, candidate(k, model.alpha));
            const double value = search.engine.posterior();
            const double bic = -2.0 * value + (free_parameters ? free_parameters[k] : 0) * std::log((double)std::max(2, M));
            if (bic < least) { least = bic; out.model = k; }
        }
        model = candidate(out.model, model.alpha);
    }
    search.run(out.tree, model);
    out.interchanges = search.interchanges;
    out.regrafts = search.regrafts;
    out.ll = log_likelihood(data, out.tree, model);
    out.alpha = model.alpha;
    search.engine.set(out.tree, model);
    search.engine.posterior();
    branch_supports(search.engine, out.tree, out.ll, search.near_places(out.tree, model));
    return out;
}

} // namespace pathml
} // namespace cladon
