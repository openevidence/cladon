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
// Local optima: moves with positive expected opportunity disturb the tree where the data leave it open; after climbing back, the better
// version of every part that differs is kept.
//
// One proportion decides when something is not worth doing yet: a step that would change the value it refines by less than a tenth.
// =================================================================================================
#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif
#include "cladon_branch_support.hpp"
#include "cladon_parsimony.hpp"
#include "cladon_tree_fusion.hpp"
#include <memory>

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
template<class Move>
vector<int> compatible(const Graph& g, const Tree& t, const vector<Move>& moves) {
    vector<uint8_t> busy(g.V_cnt, 0), seen(g.V_cnt, 0);
    vector<int> take, stack, mark;
    vector<int> adj(t.adj_node);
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
                const int y = adj[3 * x + k];
                if (y >= 0 && !seen[y]) { seen[y] = 1; mark.push_back(y); stack.push_back(y); }
            }
        }
        for (int x : mark) seen[x] = 0;
        if (inside) continue;
        // Only reachability after previous moves matters. No endpoint of
        // these edges has been edited before, so each original half-edge
        // slot is still available even when the target touches a or b.
        auto point = [&](int x, int edge, int neighbour) {
            for (int k = 0; k < 3; ++k) if (t.adj_edge[3 * x + k] == edge / 2) {
                adj[3 * x + k] = neighbour;
                return;
            }
            throw std::logic_error("regraft edge missing from adjacency");
        };
        const int v = g.src[d ^ 1];
        point(g.src[a], a, g.src[b]);
        point(g.src[b], b, g.src[a]);
        point(v, a, g.src[z]);
        point(v, b, g.src[z ^ 1]);
        point(g.src[z], z, v);
        point(g.src[z ^ 1], z, v);
        for (int x : six) busy[x] = 1;
        take.push_back(i);
    }
    return take;
}

// -------------------------------------------------------------------------------------------------
// Search
// -------------------------------------------------------------------------------------------------
// What a round looks at: rearrangements next to a change; remembered ones that may have become worthwhile; all there are.
enum class Scope { CHANGES, DUE, ALL };


// Exact four-gamete topological constraint checker (-g) for unified PathML NNI + SPR + protected polytomy collapse.
struct ConstraintSet {
    int n_constr = 0;
    int n_words = 0;
    int n_taxa = 0;
    vector<uint64_t> mask; // [n_constr * n_words]
    vector<uint64_t> side; // [n_constr * n_words]

    bool active() const { return n_constr > 0 && n_words > 0; }

    void init(int N, int nc, int nw, const uint64_t* m_ptr, const uint64_t* s_ptr) {
        n_taxa = N; n_constr = nc; n_words = nw;
        if (nc > 0 && nw > 0 && m_ptr && s_ptr) {
            mask.assign(m_ptr, m_ptr + (size_t)nc * nw);
            side.assign(s_ptr, s_ptr + (size_t)nc * nw);
        } else {
            n_constr = 0; n_words = 0;
            mask.clear(); side.clear();
        }
    }

    // Compute exact leaf bitsets for every directed edge z of Graph g (size 2*g.E * n_words).
    void compute_clades(const Graph& g, vector<uint64_t>& clade) const {
        clade.assign((size_t)(2 * g.E) * n_words, 0ULL);
        for (int z : g.order) {
            uint64_t* dst = clade.data() + (size_t)z * n_words;
            const int u = g.src[z];
            if (u < g.n) {
                dst[u >> 6] |= (1ULL << (u & 63));
            } else {
                const auto ch = g.child[z];
                const uint64_t* c0 = clade.data() + (size_t)ch[0] * n_words;
                const uint64_t* c1 = clade.data() + (size_t)ch[1] * n_words;
                for (int w = 0; w < n_words; ++w) dst[w] = c0[w] | c1[w];
            }
        }
    }

    bool split_compatible(const uint64_t* sp) const {
        for (int k = 0; k < n_constr; ++k) {
            const uint64_t* mk = mask.data() + (size_t)k * n_words;
            const uint64_t* sd = side.data() + (size_t)k * n_words;
            bool a1 = false, a2 = false, b1 = false, b2 = false;
            for (int w = 0; w < n_words; ++w) {
                const uint64_t m = mk[w];
                const uint64_t c1 = sd[w] & m;
                const uint64_t c2 = (~sd[w]) & m;
                const uint64_t s1 = sp[w] & m;
                const uint64_t s2 = (~sp[w]) & m;
                if (s1 & c1) a1 = true;
                if (s1 & c2) a2 = true;
                if (s2 & c1) b1 = true;
                if (s2 & c2) b2 = true;
            }
            if (a1 && a2 && b1 && b2) return false;
        }
        return true;
    }

    bool edge_displays_constraint(const uint64_t* sp) const {
        for (int k = 0; k < n_constr; ++k) {
            const uint64_t* mk = mask.data() + (size_t)k * n_words;
            const uint64_t* sd = side.data() + (size_t)k * n_words;
            bool eq_s = true, eq_c = true;
            for (int w = 0; w < n_words; ++w) {
                const uint64_t m = mk[w];
                const uint64_t s = sp[w] & m;
                if (s != (sd[w] & m)) eq_s = false;
                if (s != ((~sd[w]) & m)) eq_c = false;
            }
            if (eq_s || eq_c) return true;
        }
        return false;
    }

    // Verify full tree satisfies compatibility AND displays every single constraint split!
    bool tree_satisfies(const Tree& t) const {
        if (!active()) return true;
        Graph g(t);
        vector<uint64_t> clade;
        compute_clades(g, clade);
        vector<uint8_t> displayed((size_t)n_constr, 0);
        for (int e = 0; e < g.E; ++e) {
            const uint64_t* sp = clade.data() + (size_t)(2 * e) * n_words;
            if (!split_compatible(sp)) return false;
            for (int k = 0; k < n_constr; ++k) {
                if (displayed[k]) continue;
                const uint64_t* mk = mask.data() + (size_t)k * n_words;
                const uint64_t* sd = side.data() + (size_t)k * n_words;
                bool eq_s = true, eq_c = true;
                for (int w = 0; w < n_words; ++w) {
                    const uint64_t m = mk[w];
                    const uint64_t s = sp[w] & m;
                    if (s != (sd[w] & m)) eq_s = false;
                    if (s != ((~sd[w]) & m)) eq_c = false;
                }
                if (eq_s || eq_c) displayed[k] = 1;
            }
        }
        for (int k = 0; k < n_constr; ++k) if (!displayed[k]) return false;
        return true;
    }

    // Exact path-edge check for single SPR move (prune directed subtree d, regraft onto directed edge z).
    bool allows_spr(const Graph& g, const vector<uint64_t>& clade, int d, int z) const {
        if (!active()) return true;
        // Find unique path in g from vertex u0 = g.src[d^1] to directed edge z (excluding edge d/2)
        const int u0 = g.src[d ^ 1];
        const int target_e = z / 2;
        const int skip_e = d / 2;
        vector<int> par_v(g.V_cnt, -1), par_de(g.V_cnt, -1);
        vector<int> q; q.reserve(64);
        q.push_back(u0); par_v[u0] = u0;
        int hit_v = -1;
        for (size_t qi = 0; qi < q.size() && hit_v < 0; ++qi) {
            const int u = q[qi];
            for (int k = 0; k < 3; ++k) {
                const int de = g.leaving[u][k];
                if (de < 0) continue;
                const int e = de / 2;
                if (e == skip_e) continue;
                const int v = g.src[de ^ 1];
                if (par_v[v] != -1) continue;
                par_v[v] = u; par_de[v] = de;
                if (e == target_e) { hit_v = v; break; }
                q.push_back(v);
            }
        }
        if (hit_v < 0) return false;
        const uint64_t* S_sub = clade.data() + (size_t)d * n_words;
        vector<uint64_t> nsp((size_t)n_words);
        // Walk path edges from hit_v back to u0 (skip target_e itself since regraft splits target_e into two edges)
        int cur = par_v[hit_v];
        while (cur != u0 && cur >= 0) {
            const int de = par_de[cur]; // directed from par -> cur (away from u0/d toward target)
            const uint64_t* old_toward_d = clade.data() + (size_t)(de ^ 1) * n_words;
            for (int w = 0; w < n_words; ++w) nsp[w] = old_toward_d[w] ^ S_sub[w];
            if (!split_compatible(nsp.data())) return false;
            if (edge_displays_constraint(old_toward_d) && !edge_displays_constraint(nsp.data())) return false;
            cur = par_v[cur];
        }
        // Also check the two new splits created on target_e around the regraft point!
        const uint64_t* z_side0 = clade.data() + (size_t)z * n_words;
        const uint64_t* z_side1 = clade.data() + (size_t)(z ^ 1) * n_words;
        // One side of target_e contains u0 (so loses S_sub), the other gains S_sub!
        bool z0_has_S = false;
        for (int w = 0; w < n_words; ++w) if (z_side0[w] & S_sub[w]) { z0_has_S = true; break; }
        const uint64_t* away = z0_has_S ? z_side1 : z_side0;
        for (int w = 0; w < n_words; ++w) nsp[w] = away[w] | S_sub[w];
        return split_compatible(nsp.data());
    }

    vector<uint8_t> protected_edges(const Tree& t) const {
        vector<uint8_t> prot(t.edges.size(), 0);
        if (!active()) return prot;
        Graph g(t);
        vector<uint64_t> clade;
        compute_clades(g, clade);
        for (int e = 0; e < g.E; ++e) {
            if (edge_displays_constraint(clade.data() + (size_t)(2 * e) * n_words)) prot[e] = 1;
        }
        return prot;
    }
};

template<int S, class Engine = TreeEngine<S>> struct TreeSearch {
    using Kernels = ParsimonyKernels<S>;
    using Word = typename Fitch<S>::Word;
    using Pass = typename Engine::Pass;
    const Data<S>& data;
    Engine engine;
    // The parsimony scan produces candidate indices, never borrowed
    // message rows. Fitting can reuse that storage after the scan.
    Fitch<S> fitch;
    vector<uint8_t> warm;          // vertices next to a change or a waiting move
    int interchanges = 0, regrafts = 0;
    const ConstraintSet* constraints = nullptr;

    template<int D> struct Fit {
        array<float, D> best{};                        // the best lengths yet
        float gain = -INFINITY;                        // what they gain
        double seen = NAN;                             // log likelihood of the tree at that time (NaN: not looked at)
    };
    struct Offer {                                     // a place that a subtree might move to
        int z;
        array<int, RATES> saved;                       // changes saved in the nested sets of slowest classes
        float hope;                                    // optimistic forecast of the gain
        Fit<3> fit;                                    // the moved branch, the near and the far part of the target
    };
    struct Memory {                                    // kept from round to round
        vector<int> first;                             // of every subtree among the offers
        Array<Offer> offers;                           // the best places for every subtree
        vector<Fit<1>> gap;                            // the edge that closes the gap which a subtree would leave
        vector<array<Fit<5>, 2>> swaps;                // the interchanges around every edge
    } known;

    template<class... Args>
    explicit TreeSearch(const Data<S>& d, Args&&... args) : data(d), engine(d, std::forward<Args>(args)...), fitch(d, &engine.scratch, engine.survey_bytes()), warm(2 * d.n - 2, 1) {
        const int E = 2 * d.n - 3;
        known.first.assign(2 * E + 1, 0);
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
    // A parsimony sweep needs only the assignment of rate classes,
    // not the likelihood engine's reordered alignment or work arenas.
    // For out-of-cache surveys release them first; restore exactly
    // the same site permutation when the sweep returns.
    void begin_survey() {
        if (!fitch.compact()) return;
        engine.release_scratch();
        Array<uint8_t>().swap(engine.tips);
    }
    void end_survey() {
        if (!engine.tips.empty()) return;
        const size_t released = fitch.release();
        engine.allocate_tips();
        // Only the excess is available to the next likelihood site table.
        fitch.retired = released - std::min(released, engine.tips.capacity());
        engine.place_sites();
    }

    // Only subtrees with a change on their branch can gain by moving.
    bool movable(const Graph& g, int d) const { return g.src[d ^ 1] >= g.n && (fitch.compact() ? fitch.changed[d/2] : Fitch<S>::conflicts(fitch.msg[d], fitch.msg[d ^ 1], fitch.width)>0); }

    // ---------------------------------------------------------------------------------------------
    // Start tree
    // ---------------------------------------------------------------------------------------------
    // Stepwise addition: the most complete sequences first, each on the branch where it costs fewest extra changes. The state sets
    // of both directions of every branch are kept current; an update stops where a set no longer changes.
    Tree grow() {
        if (fitch.compact()) fitch.pack_tips();
        const int n = data.n, E = 2 * n - 3, width = fitch.width;
        const size_t bytes = (size_t)width * sizeof(Word);
        const bool lazy = fitch.compact();
        const size_t vertices = n - 2;
        // The k internal vertices form a tree. If h are hidden, at
        // least max(h,k-h) edges cross to visible vertices (k>1).
        // Of the 2(k-1) internal directions, the hidden sources need
        // no rows. Recycle their slots on each split.
        const size_t rows = lazy ? (n > 3 ? 3 * vertices / 2 - 2 : 0) : 3 * vertices;
        AlignedArray<Word> set(rows * width), fresh(width), query(lazy ? width : 0);
        size_t used = 0;
        vector<Word*> spare, direction(2 * E);
        vector<uint8_t> hidden(2 * n - 2, 0);
        auto take = [&]() {
            if (!spare.empty()) {
                Word* p = spare.back(); spare.pop_back();
                return p;
            }
            require(used < rows, "too many live parsimony rows");
            return set.get() + used++ * width;
        };
        auto leaf = [&](int u) { return lazy ? nullptr : fitch.leaves.get() + (size_t)u * width; };
        auto tip = [&](int u) -> const Word* {
            if (lazy) return fitch.template leaf<false>(u, query.get());
            return leaf(u);
        };
        vector<int64_t> observed(n, 0);
        vector<int> order(n), src(2 * E);
        const uint8_t* const lsh = fitch.lshift_ptr();
        for (int u = 0; u < n; ++u) {
            const auto* w = tip(u);
            for (int k = 0; k < width; ++k) observed[u] += Fitch<S>::Sets::observed(w[k], lsh ? lsh + 8 * (size_t)k : nullptr);
        }
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return observed[a] > observed[b]; });
        vector<array<int, 3>> leaving(2 * n - 2, {-1, -1, -1});
        typename Kernels::Growth index(n, width, direction, engine.reusable() * sizeof(float), fitch.lshift_ptr());
        if (lazy) index.defer(src.data(), leaving.data(), fitch);
        auto materialize = [&](int d) {
            const int u = src[d];
            if (direction[d] || u < n || (lazy && (hidden[u] || src[d ^ 1] < n))) return;
            int a = -1;
            for (int e : leaving[u]) if (e != d) {
                if (a < 0) a = e ^ 1;
                else {
                    direction[d] = take();
                    index.join(direction[d], a, e ^ 1);
                }
            }
        };
        // Removing an edge can expose its visible endpoint. Hide it
        // if all its new neighbors are visible. No vertex ever becomes
        // visible again; only these endpoints need examination.
        auto expose = [&](int u) {
            if (u < n || hidden[u]) return;
            for (int d : leaving[u]) if (hidden[src[d ^ 1]]) return;
            hidden[u] = 1;
            for (int d : leaving[u]) if (direction[d]) {
                spare.push_back(direction[d]); direction[d] = nullptr;
            }
        };
        hidden[n] = lazy;
        for (int k = 0; k < 3; ++k) {
            src[2 * k] = order[k]; src[2 * k + 1] = n;
            leaving[order[k]][0] = 2 * k; leaving[n][k] = 2 * k + 1;
            direction[2 * k] = leaf(order[k]);
        }
        for (int k = 0; k < 3; ++k) materialize(2 * k + 1);
        vector<int> todo;
        for (int i = 3; i < n; ++i) {
            const int x = order[i], count = 2 * i - 3, c = n + i - 2;
            const auto best = index.nearest(tip(x), count);
            // Edge e = (u, v) becomes (u, c); f = (c, v); h = (c, x).
            const int e = best.edge, f = count, h = count + 1;
            const int u = src[2 * e], v = src[2 * e + 1];
            src[2 * e + 1] = src[2 * f] = src[2 * h] = c;
            src[2 * f + 1] = v; src[2 * h + 1] = x;
            for (int& d : leaving[v]) if (d == 2 * e + 1) d = 2 * f + 1;
            leaving[c] = {2 * e + 1, 2 * f, 2 * h};
            leaving[x][0] = 2 * h + 1;
            direction[2 * f + 1] = direction[2 * e + 1]; direction[2 * e + 1] = nullptr;
            direction[2 * h + 1] = leaf(x);
            if (lazy) { expose(c); expose(u); expose(v); }
            for (int d : {2 * e, 2 * f + 1, 2 * e + 1, 2 * f, 2 * h}) materialize(d);
            index.split(e, f, h);
            todo.assign({2 * e + 1, 2 * f});
            while (!todo.empty()) {
                const int d = todo.back(); todo.pop_back();
                const int end = src[d ^ 1];
                if (end < n) continue;
                int out[2], k = 0;
                for (int q : leaving[end]) if (q != (d ^ 1)) out[k++] = q;
                for (int j = 0; j < 2; ++j) {
                    // Through a hidden vertex take one more step. A
                    // visible neighbor still stops on an equal message.
                    if (auto* row = direction[out[j]]) {
                        index.join(fresh.get(), d, out[1 - j] ^ 1);
                        if (std::memcmp(fresh.get(), row, bytes) == 0) continue;
                        std::memcpy(row, fresh.get(), bytes);
                    }
                    index.touch(out[j] / 2);
                    if (src[out[j] ^ 1] >= n) todo.push_back(out[j]);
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
        fitch.refresh(t);
        auto length = fitch.length();
        bool everywhere = true;
        while (true) {
            const Graph g = fitch.g;
            fitch.survey();
            vector<Best> best(2 * g.E);
#ifdef _OPENMP
            #pragma omp parallel
#endif
            {
                typename Kernels::Arena mem;
#ifdef _OPENMP
                #pragma omp for schedule(dynamic, 1)
#endif
                for (int d = 0; d < 2 * g.E; ++d) {
                    if ((!everywhere && !near(g, d)) || !movable(g, d)) continue;
                    auto hopeless = [&](int, auto&& bound) { const auto b = bound(); return b.saved[0] - b.lost[0] < std::max(1, best[d].gain); };
                    Kernels::scan(fitch, d, mem, hopeless, [&](const typename Kernels::Hit& h) {
                        if (h.gain[0] > best[d].gain || (h.gain[0] == best[d].gain && h.gain[0] > 0 && h.z < best[d].z)) best[d] = {d, h.z, h.gain[0]};
                    });
                }
            }
            std::erase_if(best, [](const Best& x) { return x.d < 0; });
            std::sort(best.begin(), best.end(), [](const Best& a, const Best& b) { return a.gain != b.gain ? a.gain > b.gain : a.d < b.d; });
            heat(g, best);
            auto apply = [&](const Best& q, Tree& u) { g.regraft(t, u, q.d, q.z); };
            const auto take = compatible(g, t, best);
            bool shorter = false;
            for (int n = (int)take.size(); n > 0 && !shorter; n /= 2) {
                Tree u = t;
                for (int i = 0; i < n; ++i) apply(best[take[i]], u);
                u.rebuild_adj();
                fitch.refresh(u);
                const auto now = fitch.length();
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
#ifdef _OPENMP
        #pragma omp parallel
#endif
        {
            vector<uint32_t> set(2 * g.E);
            vector<uint8_t> any(2 * g.E);
            vector<int> c(g.E, 0), b(g.E, 0);
#ifdef _OPENMP
            #pragma omp for schedule(static)
#endif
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
#ifdef _OPENMP
            #pragma omp critical
#endif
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
            bool below(const Array<Offer>& front) const {
                if (score < 0.0 && *std::max_element(prefix, prefix + RATES) <= 0) return true;
                for (const auto& v : front) if (static_cast<float>(score) < v.hope) {
                    bool dominates = true;
                    for (int i = 0; i < RATES; ++i) dominates &= prefix[i] <= v.saved[i];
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
    // Brings the remembered places up to date. For every subtree they are the Pareto front, over all places on offer, of the changes saved in
    // the nested sets of slowest classes and of an optimistic total: the forecast plus sqrt(2 log m) standard errors, the expected maximum
    // of the noise over the m places. Next to a change means that the subtree or the place is.
    void nominate(const Tree& t, const Model<S>& m, Scope scope) {
        fitch.arrange(engine.modal.data());
        begin_survey();
        fitch.refresh(t);
        fitch.survey();
        const Graph& g = fitch.g;
        vector<uint8_t> touched(2 * g.E, 0);                                 // is there a change behind this edge?
        for (int d : g.order) if (g.src[d] >= g.n) for (int c : g.child[d]) touched[d] |= touched[c] || near(g, c);
        for (int e = 0; e < g.E; ++e) {
            if (g.src[2 * e] < g.n || g.src[2 * e + 1] < g.n) continue;
            const auto a = g.child[2 * e], b = g.child[2 * e + 1];
            if (near(g, 2 * e) || near(g, a[0]) || near(g, a[1]) || near(g, b[0]) || near(g, b[1])) known.swaps[e] = {};
        }
        const vector<int> first = std::move(known.first);
        const Array<Offer> before = std::move(known.offers);
        vector<Array<Offer>> own(workers());
        vector<uint8_t> eligible;
        if (scope != Scope::ALL) {
            eligible.resize(2 * g.E);
            for (int z = 0; z < 2 * g.E; ++z) eligible[z] = near(g, z);
        }
        vector<array<int, 3>> where(2 * g.E);                                // whose list, from, how many
        // A changed subtree needs all targets. The others need only changed
        // targets. Their outputs are disjoint, so reuse the region-union rows
        // between the two passes and keep each list in its original order.
        auto gather = [&](bool all) {
#ifdef _OPENMP
            #pragma omp parallel
#endif
            {
                typename Kernels::Arena mem;
                mem.wanted = all ? nullptr : eligible.data();
                mem.touched = touched.data();
                Array<Offer> best;
                auto& mine = own[worker()];
#ifdef _OPENMP
                #pragma omp for schedule(dynamic, 1)
#endif
                for (int d = 0; d < 2 * g.E; ++d) {
                    if ((scope == Scope::ALL || eligible[d]) != all) continue;
                    const auto from = before.begin() + first[d], to = before.begin() + first[d + 1];
                    best.clear();
                    if (near(g, d)) known.gap[d] = {};
                    else if (!all) std::copy_if(from, to, std::back_inserter(best), [&](const Offer& x) { return !near(g, x.z); });
                    if (movable(g, d)) {
                        const Forecast f = forecast(t, m, d);
                        auto skip = [&](int y, auto&& bound) {
                            if (!all && !touched[y]) return true;
                            const auto b = bound();
                            return f.hopeless(b) || f.ceiling(b, f.most, data.m).below(best);
                        };
                        Kernels::scan(fitch, d, mem, skip, [&](const typename Kernels::Hit& h) {
                            if (!all && !near(g, h.z)) return;
                            Offer x{h.z, {}, 0.0f, {}};
                            int saved = 0;
                            for (int r = 0; r < RATES; ++r) x.saved[r] = saved += h.gain[r];
                            const double sum = f.gain(h.gain);
                            x.hope = (float)(sum + f.most * std::sqrt(std::max(0.0, f.square(h.diff) - sum * sum / data.m)));
                            bool keep = x.hope > 0.0f || *std::max_element(x.saved.begin(), x.saved.end()) > 0;      // staying where it is scores 0
                            for (size_t i = 0; keep && i < best.size();) {
                                bool better = x.hope > best[i].hope, worse = x.hope < best[i].hope;
                                for (int j = 0; j < RATES; ++j) { better |= x.saved[j] > best[i].saved[j]; worse |= x.saved[j] < best[i].saved[j]; }
                                if (!better && (worse || best[i].z < h.z)) keep = false;
                                else if (worse) ++i;
                                else { best[i] = best.back(); best.pop_back(); }
                            }
                            if (keep) best.push_back(x);
                        });
                        if (all && !near(g, d)) for (Offer& y : best) for (auto x = from; x != to; ++x) if (x->z == y.z) y.fit = x->fit;
                    }
                    where[d] = {worker(), (int)mine.size(), (int)best.size()};
                    mine.insert(mine.end(), best.begin(), best.end());
                }
            }
        };
        gather(true);
        if (scope != Scope::ALL) {
            fitch.select_edges(eligible.data());
            gather(false);
        }
        fitch.discard_ribbons();
        end_survey();
        known.first.assign(2 * g.E + 1, 0);
        for (int d = 0; d < 2 * g.E; ++d) known.first[d + 1] = known.first[d] + where[d][2];
        known.offers.resize(known.first.back());
        for (int d = 0; d < 2 * g.E; ++d) std::copy_n(own[where[d][0]].begin() + where[d][1], where[d][2], known.offers.begin() + known.first[d]);
    }

    // A rival's forecast deficit z is in bootstrap standard errors. Give it the
    // one-sided normal likelihood ratio exp(-max(0,z)^2/2) against no deficit,
    // with weight one at home. For the normalized weights p the effective
    // number of positions is the squared sum of their amplitudes sqrt(p):
    // the size of a uniform choice with the same Renyi entropy of order 1/2.
    // Retain the ordered prefix until its typical bin is narrower than the
    // resolution of a binary split probability. Unlike a rank cutoff, this
    // preserves more alternatives when a few concentrated modes dominate.
    struct Frontier {
        using Place = std::pair<double, int>;       // deficit, directed edge
        vector<Place> pool;
        const double resolution = 0.5 / std::sqrt((double)DRAWS);
        double cut = 0.0;
        bool full = false;                          // as many places as can be used are as good as home already

        static double amplitude(double z) { return z <= 0.0 ? 1.0 : std::exp(-0.25 * z * z); }
        void clear(double z) { pool.clear(); cut = z; full = false; }
        void offer(double z, int edge) {
            if (z > cut) return;
            pool.emplace_back(z, edge);
            std::push_heap(pool.begin(), pool.end());
            // Including home, k amplitudes in [a,1] have effective size at
            // least 4ak/(1+a)^2 (Kantorovich). If the prefix already fails
            // this bound, even unseen better placements cannot rescue it.
            // Eligibility z <= sqrt(2 log B) implies a >= 1/sqrt(B), so the
            // work set per subtree stays bounded independent of tree size.
            while (!pool.empty()) {
                const double a = amplitude(pool.front().first);
                if (4.0 * a * (pool.size() + 1) * resolution <= (1.0 + a) * (1.0 + a)) break;
                cut = std::max(0.0, pool.front().first);
                full = cut == 0.0;
                std::pop_heap(pool.begin(), pool.end());
                pool.pop_back();
            }
        }
        void collect(vector<int>& chosen) {
            std::sort_heap(pool.begin(), pool.end());
            double total = 1.0, square = 1.0;
            for (const auto& [z, edge] : pool) {
                const double a = amplitude(z);
                total += a; square += a * a;
                // Adding a no-larger amplitude increases the effective size.
                if (total * total * resolution > square) break;
                chosen.push_back(edge);
            }
        }
    };

    vector<array<int, 2>> near_places(const Tree& t, const Model<S>& m) {
        fitch.arrange(engine.modal.data());
        begin_survey();
        fitch.refresh(t);
        fitch.survey();
        const Graph& g = fitch.g;
        const double z_cut = std::sqrt(2.0 * std::log((double)DRAWS));
        vector<vector<int>> chosen(2 * g.E);
#ifdef _OPENMP
        #pragma omp parallel
#endif
        {
            typename Kernels::Arena mem;
            Frontier frontier;
#ifdef _OPENMP
            #pragma omp for schedule(dynamic, 1)
#endif
            for (int d = 0; d < 2 * g.E; ++d) {
                if (g.src[d ^ 1] < g.n) continue;
                const Forecast f = forecast(t, m, d);
                frontier.clear(std::min(f.most, z_cut));
                auto skip = [&](int, auto&& bound) {
                    const auto b = bound();
                    // Nothing saved anywhere in there: at best as good as home, like the places at hand. Where sequences hardly differ,
                    // that is nearly every part of the tree.
                    if (frontier.full && std::all_of(b.saved, b.saved + RATES, [](int x) { return x == 0; })) return true;
                    return f.hopeless(b) || f.ceiling(b, frontier.cut, data.m).score < 0.0;
                };
                Kernels::scan(fitch, d, mem, skip, [&](const typename Kernels::Hit& h) {
                    const double sum = f.gain(h.gain), sd = std::sqrt(std::max(0.0, f.square(h.diff) - sum * sum / data.m));
                    if (sum >= 0.0) frontier.offer(sd > 0.0 ? -sum / sd : 0.0, h.z);
                    else if (sd > 0.0) frontier.offer(-sum / sd, h.z);
                });
                frontier.collect(chosen[d]);
            }
        }
        end_survey();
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

    // A candidate while it is being fitted: the lengths to try, and what is best yet.
    template<int D> struct Trial {
        Fit<D>* fit;
        array<double, D> t;
        double gap = 0.0;                              // length of the gap at the best lengths
        // Records the value at t and takes a Newton step; returns the improvement still expected (0 when it is not worth another pass).
        double advance(Info<D>& v, double also, double tol, double min_t) {
            if (std::isnan(v.ll) || (std::isinf(v.ll) && v.ll > 0.0)) throw std::runtime_error("TreeSearch: non-finite candidate likelihood");
            if (!((float)v.ll > fit->gain)) return 0.0;
            fit->gain = (float)v.ll;
            for (int i = 0; i < D; ++i) fit->best[i] = (float)t[i];
            array<double, D> safe;
            const auto [gain, next] = v.advance(t, min_t, safe);
            if (gain + also <= std::max(tol, TENTH * std::abs(v.ll))) return 0.0;
            t = next;
            return gain + also;
        }
    };
    // Fills the engine's lists with the remembered candidates that are wanted, at their best lengths. Returns where those are kept.
    struct Listed { Array<Fit<5>*> swap; Array<Fit<3>*> move; };
    template<class Wanted> Listed enlist(Wanted&& wanted) {
        const Graph& g = engine.g;
        Listed out;
        engine.clear();
        for (int e = 0; e < g.E; ++e) for (int j = 0; j < 2; ++j) {
            auto& x = known.swaps[e][j];
            if (g.src[2 * e] < g.n || g.src[2 * e + 1] < g.n || !wanted(x)) continue;
            engine.swap.push_back({e, j, {}});
            std::copy_n(x.best.begin(), 5, engine.swap.back().t);
            out.swap.push_back(&x);
        }
        Array<array<int, 2>> which;                    // subtree, offer
        for (int d = 0; d < 2 * g.E; ++d) for (int k = known.first[d]; k < known.first[d + 1]; ++k) if (wanted(known.offers[k].fit)) which.push_back({d, k});
        const auto of = engine.list((int)which.size(), [&](int k) { return array{which[k][0], known.offers[which[k][1]].z}; });
        out.move.reserve(of.size());
        for (size_t i = 0; i < of.size(); ++i) {
            Offer& y = known.offers[which[of[i]][1]];
            auto& c = engine.move[i];
            if (y.z != c.z) { y.z = c.z; std::swap(y.fit.best[1], y.fit.best[2]); }      // a change on the way has turned it round
            std::copy_n(y.fit.best.begin(), 3, c.t);
            c.gap = known.gap[c.d].best[0];
            out.move.push_back(&y.fit);
        }
        return out;
    }

    // Profiles the candidates of a round for the tree the engine is set to; returns those that raise its log likelihood ll, best first.
    // A remembered candidate is due when the tree has gained more since it was measured than it fell short by then.
    vector<Rearrangement> profile(const Tree& t, const Model<S>& m, double ll, Scope scope) {
        const double tol = single_resolution(ll), min_t = min_branch_len(data.m);
        if (scope != Scope::DUE) nominate(t, m, scope);
        const auto listed = enlist([&](const auto& x) {
            return scope == Scope::CHANGES ? std::isnan(x.seen) : scope == Scope::DUE ? x.gain + (ll - x.seen) > tol : x.seen != ll;
        });
        const Graph& g = engine.g;
        auto len = [&](int d) { return std::max(min_t, t.edges[d / 2].length); };
        // Starts at the lengths that were best before, or at the present ones; returns whether it is the latter.
        auto begin = [&](auto& x, auto* fit, const auto& lengths) {
            const bool now = !std::isfinite(fit->gain);
            x.fit = fit;
            if (now) x.t = lengths; else std::copy(fit->best.begin(), fit->best.end(), x.t.begin());
            fit->gain = -INFINITY;
            fit->seen = ll;
            return now;
        };
        Array<Trial<5>> swap(listed.swap.size());
        Array<Trial<3>> move(listed.move.size());
        Array<Trial<1>> gap(2 * g.E);
        Pass now, later;                               // now: those that start at the present lengths
        for (int i = 0; i < (int)swap.size(); ++i) {
            const int e = engine.swap[i].e;
            const auto a = g.child[2 * e], b = g.child[2 * e + 1];
            (begin(swap[i], listed.swap[i], array<double, 5>{len(a[0]), len(a[1]), len(b[0]), len(b[1]), len(2 * e)}) ? now : later).swap.push_back(i);
        }
        for (int i = 0, to; i < (int)move.size(); i = to) {                                    // a subtree with all its places
            const int d = engine.move[i].d;
            bool all = begin(gap[d], &known.gap[d], array<double, 1>{len(engine.move[i].a) + len(engine.move[i].b)});
            for (to = i; to < (int)move.size() && engine.move[to].d == d; ++to) {
                const double half = std::max(min_t, 0.5 * len(engine.move[to].z));
                all &= begin(move[to], listed.move[to], array<double, 3>{len(d), half, half});
            }
            for (int k = i; k < to; ++k) (all ? now : later).move.push_back(k);
        }

        auto enter = [&](Pass& x, bool grid) {         // the lengths to try
            auto put = [&](double& t, float& o) { (void)grid; o = (float)t; };
            x.gap.clear();
            for (int i : x.move) {
                auto& c = engine.move[i];
                for (int k = 0; k < 3; ++k) put(move[i].t[k], c.t[k]);
                put(gap[c.d].t[0], c.gap);
                if (x.gap.empty() || x.gap.back() != c.d) x.gap.push_back(c.d);
            }
            for (int i : x.swap) for (int k = 0; k < 5; ++k) put(swap[i].t[k], engine.swap[i].t[k]);
        };
        while (!now.move.empty() || !now.swap.empty() || !later.move.empty() || !later.swap.empty()) {
            enter(now, false); enter(later, true);
            engine.run(now, later);
            // What the round has found (the best target of every subtree, every interchange) and what another pass would add to it.
            vector<double> top(2 * g.E, 0.0), hope(2 * g.E, 0.0), gap_step(2 * g.E, 0.0);
            double found = 0.0, more = 0.0;
            Pass next;
            for (Pass* x : {&now, &later}) {
                for (size_t k = 0; k < x->gap.size(); ++k) gap_step[x->gap[k]] = gap[x->gap[k]].advance(x->g[k], 0.0, tol, min_t);
                for (size_t k = 0; k < x->move.size(); ++k) {
                    const int i = x->move[k], d = engine.move[i].d;
                    const float before = move[i].fit->gain;
                    const double expected = move[i].advance(x->m[k], gap_step[d], tol, min_t);
                    if (move[i].fit->gain > before) move[i].gap = engine.move[i].gap;
                    if (expected > 0.0) { next.move.push_back(i); hope[d] = std::max(hope[d], move[i].fit->gain + expected); }
                }
                for (size_t k = 0; k < x->swap.size(); ++k) {
                    const int i = x->swap[k];
                    const double expected = swap[i].advance(x->s[k], 0.0, tol, min_t);
                    if (expected > 0.0) { next.swap.push_back(i); more += std::max(0.0, swap[i].fit->gain + expected) - std::max(0.0, (double)swap[i].fit->gain); }
                }
            }
            for (size_t i = 0; i < move.size(); ++i) top[engine.move[i].d] = std::max(top[engine.move[i].d], (double)move[i].fit->gain);
            for (int d = 0; d < 2 * g.E; ++d) { found += top[d]; more += std::max(0.0, hope[d] - top[d]); }
            for (const auto& x : swap) found += std::max(0.0, (double)x.fit->gain);
            std::sort(next.move.begin(), next.move.end());
            std::sort(next.swap.begin(), next.swap.end());
            now.move.clear(); now.swap.clear();
            later.move.swap(next.move); later.swap.swap(next.swap);
            if (more <= std::max(tol, TENTH * found)) break;
        }

        vector<Rearrangement> ready;
        for (int i = 0; i < (int)swap.size(); ++i) {
            std::copy_n(swap[i].fit->best.begin(), 5, engine.swap[i].t);
            if (swap[i].fit->gain > tol) ready.push_back(candidate(i, swap[i].fit->gain));
        }
        for (int i = 0; i < (int)move.size(); ++i) {
            std::copy_n(move[i].fit->best.begin(), 3, engine.move[i].t);
            engine.move[i].gap = (float)move[i].gap;
            if (move[i].fit->gain > tol) ready.push_back(candidate((int)swap.size() + i, move[i].fit->gain));
        }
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

    // The moves that keep every split of the constraint tree.
    vector<Rearrangement> allowed(const Graph& g, vector<Rearrangement> moves) const {
        if (!constraints || !constraints->active() || moves.empty()) return moves;
        vector<uint64_t> clade;
        constraints->compute_clades(g, clade);
        std::erase_if(moves, [&](const Rearrangement& q) { return !constraints->allows_spr(g, clade, q.d, q.z); });
        return moves;
    }

    // Applies all compatible moves and refits; halves the set while the likelihood does not rise. Returns false when nothing was kept.
    bool round(Tree& t, Model<S>& m, Scope scope) {
        engine.set(t, m);
        const double ll = engine.posterior();
        const Graph g = engine.g;
        const auto ready = allowed(g, profile(t, m, ll, scope));
        heat(g, ready);
        auto apply = [&](const Rearrangement& q, Tree& u) { q.apply(g, t, u, min_branch_len(data.m)); };
        const auto take = compatible(g, t, ready);
        for (int n = (int)take.size(); n > 0; n /= 2) {
            Tree u = t;
            Model<S> w = m;
            double hope = 0.0;
            for (int i = 0; i < n; ++i) { apply(ready[take[i]], u); hope += ready[take[i]].gain; }
            u.rebuild_adj();
            if (constraints && !constraints->tree_satisfies(u)) continue;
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
            engine.run(p, true);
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
            better = allowed(g, std::move(better));
            if (better.empty()) return;
            sort_by_gain(better);
            auto apply = [&](const Rearrangement& q, Tree& v) { q.apply(g, t, v, min_branch_len(data.m)); };
            Tree u_next = u;
            for (int i : compatible(g, t, better)) { apply(better[i], u_next); mark(g, better[i]); }
            u_next.rebuild_adj();
            if (constraints && !constraints->tree_satisfies(u_next)) return;
            u = std::move(u_next);
        }
    }

    Tree start() {
        fitch.arrange(nullptr);
        begin_survey();
        Tree t = grow();
        shorten(t);
        measure(t);
        end_survey();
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
        vector<typename TreeEngine<S>::Patch> patch[2];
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
            if (constraints && !constraints->tree_satisfies(u)) continue;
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

    // A move incurs its observed likelihood loss on the way out of a local
    // optimum. Ask whether the expected surplus on resamples that favor it
    // can cover that loss. For gain L, this is E[L] + E[L | L > 0],
    // evaluated with a normal approximation using the exact multinomial
    // mean and variance of the site deltas. This ranks proposals only:
    // acceptance and fusion are still fits on the observed alignment.
    vector<Rearrangement> opportunities(double tol) {
        const int P = engine.total_p(), swaps = (int)engine.swap.size(), K = swaps + (int)engine.move.size();
        const auto& all_w = engine.total_weights();
        const int total_M = engine.total_m();
        const size_t room = site_tile(engine, fitch.release());
        size_t limit = std::max<size_t>(1, room / std::max(1, P));
#ifndef CLADON_CUDA
        limit = std::max(limit, engine.reusable() / (5 * TreeEngine<S>::M * RATES));
#endif
        const int group = (int)std::min<size_t>({(size_t)K, 2 * (size_t)engine.g.E, limit});
        int step = P;
#ifndef CLADON_CUDA
        step = (int)std::min<size_t>(P, std::max<size_t>(1, room / std::max(1, group)));
#endif
        AlignedArray<float> x((size_t)group * step);
        vector<double> score(K);
        for (int from = 0; from < K; from += group) {
            const int size = std::min(group, K - from);
            Pass p;
            for (int k = from; k < from + size; ++k) (k < swaps ? p.swap : p.move).push_back(k < swaps ? k : k - swaps);
            vector<array<double, 2>> moments(size);
            engine.sites(p, x.get(), step, [&](int first, int width) {
#ifdef _OPENMP
                #pragma omp parallel for schedule(static)
#endif
                for (int k = 0; k < size; ++k) {
                    auto& [mean, second] = moments[k];
                    for (int c = 0; c < width; ++c) {
                        const double v = x.get()[(size_t)k * width + c], w = all_w[first + c];
                        mean += v * w; second += v * v * w;
                    }
                }
            });
#ifdef _OPENMP
            #pragma omp parallel for schedule(static)
#endif
            for (int k = 0; k < size; ++k) {
                const auto [mean, second] = moments[k];
                const double sigma = std::sqrt(std::max(0.0, second - mean * mean / total_M));
                // For z = mean/sigma <= -1 the normal excess over zero is
                // below sigma/|z| (Mills' bound), never enough to pay the
                // loss. This also avoids dividing two vanishing tails.
                if (!(mean > -sigma)) continue;
                if (sigma == 0.0) { score[from + k] = 2.0 * mean; continue; }
                const double z = mean / sigma;
                const double p = 0.5 * std::erfc(-z / std::sqrt(2.0));
                const double excess = mean * p + sigma * std::exp(-0.5 * z * z) / std::sqrt(2.0 * std::acos(-1.0));
                score[from + k] = mean + excess / p;
            }
        }
        vector<Rearrangement> winner;
        for (int k = 0; k < K; ++k) if (score[k] > tol) winner.push_back(candidate(k, score[k]));
        sort_by_gain(winner);
        return winner;
    }

    // Perturb disconnected parts together, climb on the real data, and
    // fuse only the parts whose refitted likelihood improves. If that pays
    // for another pass, try the next compatible set from the same optimum.
    bool escape(Tree& t, Model<S>& m) {
        const Tree base = t;
        const Memory first = known;
        engine.set(t, m);
        const double tol = single_resolution(engine.posterior());
        const Graph g = engine.g;
        enlist([](const auto&) { return true; });
        auto winner = allowed(g, opportunities(tol));
        auto apply = [&](const Rearrangement& q, Tree& u) { q.apply(g, base, u, min_branch_len(data.m)); };
        double total = 0.0;
        while (!winner.empty()) {
            Tree u = base;
            vector<Rearrangement> taken;
            for (int i : compatible(g, base, winner)) {
                apply(winner[i], u);
                taken.push_back(winner[i]);
                winner[i].gain = 0.0;
            }
            if (taken.empty()) break;
            std::erase_if(winner, [](const auto& q) { return q.gain == 0.0; });
            u.rebuild_adj();
            if (constraints && !constraints->tree_satisfies(u)) continue;
            heat(g, taken);
            Model<S> w = m;
            fit(u, w, -TENTH);
            Memory own = std::move(known);
            known = first;
            while (round(u, w, Scope::CHANGES)) {}
            known = std::move(own);
            const double gain = fuse(t, m, u, w);
            total += gain;
            if (gain <= std::max(tol, TENTH * total)) break;
        }
        return total > 0.0;
    }

    void run(Tree& t, Model<S>& m) {
        climb(t, m);
        if (escape(t, m)) climb(t, m);
    }
};

struct InferredTree {
    Tree tree;                 // with branch supports
    double ll = 0.0, alpha = 1.0, mu_indel = 0.0;
    int model = 0, interchanges = 0, regrafts = 0, used_c20 = 0, used_indel = 0;
};

// Identical sequences. A tree is searched over distinct sequences only: a copy joined at length zero multiplies no likelihood by anything but
// one, so it can change neither the best tree nor the value of any. What copies do add is an edge, the stem that sets them apart from the
// rest, and it needs a support like any other. One copy each (row n + k repeats row of[k]) makes that edge an inner one.
inline Tree with_copies(const Tree& t, const vector<int>& of, double length) {
    const int n = t.N, more = (int)of.size();
    Tree out;
    out.N = n + more;
    auto moved = [&](int v) { return v < n ? v : v + more; };
    for (const auto& e : t.edges) out.edges.push_back({moved(e.u), moved(e.v), e.length, 1.0});
    for (int k = 0; k < more; ++k) {
        const int joint = 2 * n - 2 + more + k;
        auto& stem = out.edges[t.adj_edge[3 * (size_t)of[k]]];
        (stem.u == of[k] ? stem.u : stem.v) = joint;
        out.edges.push_back({joint, of[k], length, 1.0});
        out.edges.push_back({joint, n + k, length, 1.0});
    }
    out.rebuild_adj();
    return out;
}

// Gives back the memory of rows that nothing reads any more.
template<int S> void discard_rows(const Data<S>& data) {
#if defined(__linux__) && !defined(CLADON_CUDA) && !defined(__SANITIZE_ADDRESS__)
#if defined(__has_feature)
#if __has_feature(address_sanitizer)
#define CLADON_KEEP_ROWS 1
#endif
#endif
#else
#define CLADON_KEEP_ROWS 1
#endif
#ifndef CLADON_KEEP_ROWS
    if (!data.rows) return;
    const long pg = sysconf(_SC_PAGESIZE);
    if (pg <= 0) return;
    const uintptr_t p0 = ((uintptr_t)data.rows + (uintptr_t)pg - 1u) & ~((uintptr_t)pg - 1u);
    const uintptr_t p1 = ((uintptr_t)data.rows + (size_t)data.n * data.row_bytes) & ~((uintptr_t)pg - 1u);
    if (p1 > p0) (void)madvise(reinterpret_cast<void*>(p0), (size_t)(p1 - p0), MADV_DONTNEED);
#else
    (void)data;
#endif
#undef CLADON_KEEP_ROWS
}

// Branch supports of a finished tree.
template<int S, class Search>
void add_supports(Search& search, Tree& t, const Model<S>& m, double ll, bool disposable_rows = false) {
    search.engine.set(t, m);
    search.engine.posterior();
    search.known = {};
    const auto places = search.near_places(t, m);
    const size_t space = search.fitch.release();
    if (disposable_rows) discard_rows(search.data);
    branch_supports(search.engine, t, ll, places, space);
}
// The same for the tree with a copy of every sequence that has any; `all` holds the rows of the copies too.
template<int S, class Search>
void add_supports_with_copies(Search& search, Tree& t, const Model<S>& m, double ll, const vector<int>& of, bool disposable_rows = false) {
    const size_t before = t.edges.size();
    t = with_copies(t, of, min_branch_len(search.data.m));
    add_supports<S>(search, t, m, ll, disposable_rows);
    for (size_t e = before; e < t.edges.size(); ++e) t.edges[e].length = 0.0;
}

// Maximum-likelihood tree of an alignment (N >= 3) under the best of the candidate models. free_parameters: what each candidate adds
// to the first; pi, evals, U, Uinv: their stationary frequencies and eigendecompositions, one after the other. times: how often every row
// occurs in the alignment (null: once), which counts for the base frequencies. all, of: the alignment with a copy of row of[k] as row n + k,
// where sequences occur more than once.
template<int S>
InferredTree infer_ml_tree_on_data(const Data<S>& data, int M, int candidates, const int* free_parameters,
                                   const double* pi, const double* evals, const double* U, const double* Uinv,
                                   bool disposable_rows = false, const int* times = nullptr, const Data<S>* all = nullptr, const vector<int>& of = {}) {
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
                if (std::has_single_bit(state)) model.pi[std::countr_zero(state)] += (double)data.weight[p] * (times ? times[u] : 1);
            }
        const double sum = std::accumulate(model.pi.begin(), model.pi.end(), 0.0);
        for (double& x : model.pi) x /= sum;
        model.rebuild();
    }
    auto search = std::make_unique<TreeSearch<S>>(data);
    out.tree = search->start();
    search->fit(out.tree, model, -TENTH, true);
    if (candidates > 1) {      // Bayesian information criterion at the fitted branch lengths and rate shape
        double least = INFINITY;
        for (int k = 0; k < candidates; ++k) {
            search->engine.set(out.tree, candidate(k, model.alpha));
            const double value = search->engine.posterior();
            const double bic = -2.0 * value + (free_parameters ? free_parameters[k] : 0) * std::log((double)std::max(2, M));
            if (bic < least) { least = bic; out.model = k; }
        }
        model = candidate(out.model, model.alpha);
    }
    search->run(out.tree, model);
    out.interchanges = search->interchanges;
    out.regrafts = search->regrafts;
    out.ll = log_likelihood(data, out.tree, model);
    out.alpha = model.alpha;
    if (of.empty()) {
        add_supports<S>(*search, out.tree, model, out.ll, disposable_rows);
    } else {
        search.reset();
        TreeSearch<S> with(*all);
        add_supports_with_copies<S>(with, out.tree, model, out.ll, of, disposable_rows);
    }
    return out;
}

// Rows N .. N + of.size() - 1 of the alignment repeat rows of[k].
template<int S>
InferredTree infer_ml_tree(int N, int M, const uint8_t* aln, int candidates, const int* free_parameters,
                           const double* pi, const double* evals, const double* U, const double* Uinv,
                           const int* times = nullptr, const vector<int>& of = {}) {
    const Data<S> data(N, M, aln);
    std::unique_ptr<const Data<S>> all;
    if (!of.empty()) all = std::make_unique<const Data<S>>(N + (int)of.size(), M, aln);
    return infer_ml_tree_on_data<S>(data, M, candidates, free_parameters, pi, evals, U, Uinv, false, times, all.get(), of);
}

template<int S>
InferredTree infer_ml_tree_quotient(int N, int M, int P_pat, const uint8_t* pat_rows, const int* pat_weights,
                                    int pack_mode, bool has_iupac,
                                    int candidates, const int* free_parameters,
                                    const double* pi, const double* evals, const double* U, const double* Uinv,
                                    bool disposable_rows = false, const int* times = nullptr, const vector<int>& of = {}) {
    const Data<S> data(N, M, P_pat, pat_rows, pat_weights, pack_mode, has_iupac);
    std::unique_ptr<const Data<S>> all;
    if (!of.empty()) all = std::make_unique<const Data<S>>(N + (int)of.size(), M, P_pat, pat_rows, pat_weights, pack_mode, has_iupac);
    return infer_ml_tree_on_data<S>(data, M, candidates, free_parameters, pi, evals, U, Uinv, disposable_rows, times, all.get(), of);
}

} // namespace pathml
} // namespace cladon
