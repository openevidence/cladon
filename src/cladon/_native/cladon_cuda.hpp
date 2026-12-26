#pragma once
// CUDA execution of independent site/placement pairs. The model, search,
// branch fits and ordered reductions are those of the host likelihood engine.
#include <algorithm>
#include <cstddef>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

#ifndef __CUDACC__
#include <array>

namespace cladon::pattern {
// Equal words on the tips below an oriented edge give equal messages on it.
// A direction stores either one column per site (implicit identity) or a
// membership vector followed by the first original site of each class.
struct Partition {
    int size = 0;
    std::uint64_t at = ~std::uint64_t(0);
    bool direct(int sites) const { return size == sites; }
};

// Bucket on one child, then refine by the other. A final linear scan makes
// the numbering independent of the bucket order and of child orientation.
struct Refine {
    static int bins(int sites) {
        // A leaf uses byte symbols; an internal edge uses site indices.
        return std::max(sites, 1 + int(std::numeric_limits<std::uint8_t>::max()));
    }
    std::vector<int> first, next, stamp, label, repr, roots, group;
    explicit Refine(int sites) : first(bins(sites), -1), next(sites), stamp(bins(sites), -1),
                                  label(bins(sites)), repr(sites), group(sites) {
        roots.reserve(sites);
    }
    template<class L, class R> int combine(int p, const L* a, const R* b) {
        roots.clear();
        for (int j = p - 1; j >= 0; --j) {
            const int i = a[j];
            next[j] = first[i];
            first[i] = j;
            if (next[j] < 0) roots.push_back(i);
        }
        int count = 0;
        for (int i : roots) {
            for (int j = first[i]; j >= 0; j = next[j]) {
                const int k = b[j];
                if (stamp[k] != i) {
                    stamp[k] = i;
                    label[k] = j;
                    ++count;
                }
                group[j] = label[k];
            }
        }
        for (int i : roots) first[i] = -1;
        for (int j = 0; j < p; ++j) stamp[b[j]] = -1;
        if (count < p) {
            int r = 0;
            for (int j = 0; j < p; ++j) {
                if (group[j] == j) {
                    repr[r] = j;
                    group[j] = r++;
                } else {
                    group[j] = group[group[j]];
                }
            }
            if (r != count) throw std::logic_error("site partition lost a class");
        }
        return count;
    }
};

struct Basis {
    std::vector<Partition> part, prior;
    std::vector<int> map, previous;
    std::vector<std::array<int, 2>> inputs;
    std::vector<int> source;
    const std::uint8_t* panel = nullptr;
    int width = 0, offset = 0, step = 0;

    // The solver owns a fixed immutable Data. Reuse across topologies
    // concerns only the partition, never branch lengths or fitted messages.
    template<int S, int W, class Graph>
    void build(const Graph& g, const std::uint8_t* obs, int stride, int start, int p) {
        if (p <= 0 || start < 0 || stride - start < p) throw std::logic_error("invalid pattern interval");
        const bool reuse = panel == obs && step == stride && start == offset && p == width && part.size() == g.src.size();
        panel = obs;
        step = stride;
        offset = start;
        width = p;
        prior.swap(part);
        previous.swap(map);
        part.assign(g.src.size(), {});
        map.clear();
        std::vector<std::uint8_t> same(g.src.size());
        Refine r(p);
        for (int d : g.order) {
            if (g.src[d] < g.n) {
                same[d] = reuse && source[d] == g.src[d];
                continue;
            }
            if (g.src[d ^ 1] < g.n) continue;
            const auto [i, j] = g.child[d];
            const int a = g.src[i], b = g.src[j];
            auto& row = part[d];
            const Partition before = reuse ? prior[d] : Partition{};
            // A parent can only have more classes than either child, so
            // saving space here is impossible if a child used direct sites.
            if (part[i].direct(p) || part[j].direct(p)) {
                row.size = p;
                same[d] = before.direct(p);
                continue;
            }
            if (before.size && same[i] && same[j] &&
                ((inputs[d][0] == i && inputs[d][1] == j) || (inputs[d][0] == j && inputs[d][1] == i))) {
                row.size = before.size;
                if (row.size < p) {
                    row.at = map.size();
                    const auto from = previous.begin() + before.at;
                    map.insert(map.end(), from, from + p + row.size);
                }
                same[d] = true;
                continue;
            }
            int u;
            if (a < g.n) {
                const auto* left = obs + (size_t)a * stride + start;
                if (b < g.n) u = r.combine(p, left, obs + (size_t)b * stride + start);
                else u = r.combine(p, left, map.data() + part[j].at);
            } else {
                const auto* left = map.data() + part[i].at;
                if (b < g.n) u = r.combine(p, left, obs + (size_t)b * stride + start);
                else u = r.combine(p, left, map.data() + part[j].at);
            }
            // Charge both the membership map and the representative sites.
            auto slots = [](int k) { return size_t(1 + (k - 1) / W) * W * 4 * (S + 1); };
            if (slots(u) * sizeof(float) + (size_t(p) + u) * sizeof(int) >= slots(p) * sizeof(float)) u = p;
            row.size = u;
            same[d] = (before.size == u);
            if (u < p) {
                row.at = map.size();
                if (same[d]) same[d] = std::equal(r.group.begin(), r.group.begin() + p, previous.begin() + before.at);
                map.insert(map.end(), r.group.begin(), r.group.begin() + p);
                map.insert(map.end(), r.repr.begin(), r.repr.begin() + u);
            }
        }
        inputs = g.child;
        source = g.src;
    }
};
} // namespace cladon::pattern
#endif

namespace cladon::pathml::device {

inline constexpr int THREADS = 128;

// Absence of compatible hardware or space is distinct from a failed fit.
struct Unavailable : std::runtime_error { using std::runtime_error::runtime_error; };
struct NoMemory : Unavailable { using Unavailable::Unavailable; };

size_t available_bytes();

void* pin(size_t bytes);
void unpin(void* p) noexcept;
void* allocate(size_t bytes);
void release(void* p) noexcept;
void upload(void* to, const void* from, size_t bytes);
void download(void* to, const void* from, size_t bytes);

// One device reservation at a time. Slices never own storage and may
// not grow: a layout error is a logic fault, not a reason to retry on CPU.
struct Storage {
    std::byte* ptr = nullptr;
    Storage() = default;
    Storage(const Storage&) = delete;
    Storage& operator=(const Storage&) = delete;
    size_t bytes = 0;
    void discard() {
        release(ptr);
        ptr = nullptr;
        bytes = 0;
    }
    ~Storage() { discard(); }
};
template<class T> struct Buffer {
    T* ptr = nullptr;
    size_t capacity = 0;
    T* reserve(size_t n) const {
        if (n > capacity) throw std::logic_error("tree workspace overrun");
        return ptr;
    }
    T* copy(const T* src, size_t n) const {
        if (n) upload(reserve(n), src, n * sizeof(T));
        return ptr;
    }
};
struct Layout {
    std::byte* base;
    size_t bytes = 0;
    template<class T> void add(Buffer<T>& dst, size_t n) {
        bytes = (bytes + alignof(T) - 1) / alignof(T) * alignof(T);
        if (base) dst = {reinterpret_cast<T*>(base + bytes), n};
        bytes += n * sizeof(T);
    }
};

struct Arc {
    int a, b, source, slot, length, pitch;
    std::uint64_t position, labels;
};
struct Step { int edge, side; };
struct Placement { int d, z, path, depth, gap_id; float t[3], gap; };
struct Exchange { int edge, dir[4], perm[4]; float t[5]; };

template<int S> struct Model {
    static constexpr int MS = S * (S + 1);
    float pi[S], exit[S], rates[4], min_lam, lambda[S], U[MS], inv[MS], Q[MS];
};
template<int S> struct View {
    int n, e, p, pitch, stride;
    const Arc* arcs;
    const int* labels;
    const uint8_t* tips;
    const float *transitions, *posterior;
    const Model<S>* model;
    float *message, *terminals;
};

template<int S> void root(View<S>, const int*, int*, float*);
template<int S> void terminal_columns(View<S>);
template<int S> void slopes(View<S>, const int*, bool, double*, size_t, double*, bool);
template<int S> void sweep(View<S>, const int* order, int count);
template<int S> void moves(View<S>, int count, const Placement*, const Step*, float* out, float* gaps);
template<int S> void swaps(View<S>, int count, const Exchange*, float* out, bool scores);

template<class Count> void resample(const Count*, const float*, float*, int, int, int, int, int);

template<int D> void gradients(int, int, int, const int*, const float*, float*, double*, double*, bool);

#ifndef __CUDACC__
template<class T> struct Pinned {
    T* ptr = nullptr;
    size_t space = 0;
    Pinned() = default;
    Pinned(const Pinned&) = delete;
    Pinned& operator=(const Pinned&) = delete;
    ~Pinned() { unpin(ptr); }
    void resize(size_t n) {
        if (n <= space) return;
        unpin(ptr);
        ptr = nullptr;
        space = 0;
        ptr = static_cast<T*>(pin(n * sizeof(T)));
        space = n;
    }
    T* data() const { return ptr; }
};

template<int S> struct Backend {
    View<S> v{};
    Buffer<Model<S>> parameters;
    Buffer<Arc> arcs;
    Buffer<int> order, keys;
    Buffer<uint8_t> states;
    Buffer<float> matrix, prob, messages, terminal, output;
    Buffer<Step> path;
    Buffer<Placement> placements;
    Buffer<Exchange> exchanges;
    std::vector<int> level;
    bool structure = false, ready = false;

    // Limit a packed host transfer, not a fit, in units of floats. A
    // single longer row or path is always accommodated in its entirety.
    static constexpr size_t buffer = size_t(1) << 24;
    size_t transfer = 0;
    int blocks = 0, offset = -1;
    Storage storage;
    size_t grid = 0, classes = 0, indices = 0;
    bool paged = false;
    Buffer<double> slope_part, slope_sum;
    Buffer<float> rate_prob, sampled;

    // The n terminal directions entering the tree have only S+1 possible
    // inputs. The n other terminal messages are never inputs to a parent.
    // An unrooted binary tree has n-3 remaining, internal, edges.
    static size_t retained(int n) {
        if (n < 3) throw std::logic_error("tree plan requires at least three tips");
        return size_t(n - 3) * 2;
    }

    // Count (base == nullptr) or lay out (base != nullptr) the very same
    // spans. Bounds on the launch grids also bound E * pitch. T only sets
    // the size of a transfer: one proposal, route and draw row fit at T=0.
    template<class Q> size_t layout(const Q& q, size_t B, size_t T, std::byte* base = nullptr) {
        const size_t E = 2 * (size_t)q.data.n - 3, pitch = B * Q::W;
        Layout store{base};
        store.add(parameters, 1);
        store.add(arcs, 2 * E);
        store.add(order, retained(q.data.n));
        store.add(inward, E);
        store.add(matrix, 4 * E * Model<S>::MS);
        store.add(states, pitch * q.data.n);
        store.add(counts, pitch);
        store.add(terminal, (size_t)4 * q.data.n * (S + 1) * (S + 1));
        store.add(keys, indices);
        store.add(messages, 4 * (classes ? classes : retained(q.data.n) * pitch) * (S + 1));
        store.add(prob, 4 * pitch);

        // Fitting, evaluating proposals, and resampling are disjoint
        // phases. Only the fit totals must survive the next root pass.
        Layout fit = store, score = store, draw = store;
        const size_t fields = E * 4 * (S == 4 ? S * S : 2);
        fit.add(slope_sum, fields);
        Layout root = fit;
        root.add(exponents, 4 * pitch);
        root.add(rate_prob, 4 * pitch);
        fit.add(slope_part, B * (S == 4 ? S * S : 2));

        // One likelihood plus at most five derivatives. Closing an
        // interchange needs five first and 15 second moments per row.
        constexpr size_t D = 5, stats = D + D * (D + 1) / 2;
        const size_t rows = std::max<size_t>(1, T / pitch);
        const size_t k = std::max<size_t>(1, T / ((D + 1) * pitch));
        score.add(output, std::max(T, (D + 1) * pitch));
        // Inputs to a placement/exchange and the closing statistics
        // never coexist. The output survives both in the same stream.
        Layout exchange = score, move = score;
        score.add(ratios, k * pitch);
        score.add(totals, k * stats);
        score.add(partial, k * stats * B);
        exchange.add(exchanges, rows);
        move.add(placements, rows);
        move.add(path, std::max(E + 1, T * sizeof(float) / sizeof(Step)));

        const size_t n = std::max<size_t>(Q::draws, T);
        // The table has len by draws entries; input and output share
        // the row count. Independent square capacities overcount them.
        const size_t length = std::min(size_t(q.data.p), n / Q::draws);
        draw.add(sampled, std::min(n, length * (n / Q::draws)));
        draw.add(votes, n);
        draw.add(sample, length * Q::draws * sizeof(float));
        // Sum successive 16-site blocks of a row in the specified order.
        // Only complete, independent rows are divided over launches, using
        // the same storage as placement scoring and resampling.
        const size_t bytes = std::max({fit.bytes, root.bytes, score.bytes, exchange.bytes, move.bytes, draw.bytes});
        if (base) {
            Layout workspace = store;
            workspace.add(slope_sum, fields);
            workspace.add(slope_part, (bytes - workspace.bytes) / sizeof(double));
        }
        return bytes;
    }


    template<class Q> void check_extent(const Q& q) {
        constexpr size_t W = Q::W, limit = std::numeric_limits<int>::max();
        static_assert(W == 16 && sizeof(typename Q::Weights) == 4 * W * sizeof(float));
        const size_t E = 2 * (size_t)q.data.n - 3;
        if (E > limit / 4 / (S == 4 ? S * S : 2)) throw Unavailable("tree grid exceeds index range");
        grid = std::min(limit / W / (S + 1), limit / 8 / E);
        if (layout(q, 1, 0) > available_bytes()) throw Unavailable("one tree block does not fit");
        blocks = q.blocks();
    }

    // Allocate for the ordinary transfer demand of a whole visit. A
    // smaller matrix changes the visit count, never the throughput of
    // the unrelated bootstrap workload.
    template<class Q> size_t demand(const Q& q, size_t count) const {
        const size_t width = count * Q::W, E = 2 * (size_t)q.data.n - 3;
        return std::min(buffer, std::max({2 * E * width, 2 * E * Q::draws, width * Q::draws}));
    }
    template<class Q> bool reserve(const Q& q, size_t count) {
        blocks = (int)count;
        const size_t want = demand(q, count);
        transfer = want;
        const size_t bytes = layout(q, count, transfer);
        if (bytes > storage.bytes && storage.ptr) storage.discard();
        const size_t room = storage.ptr ? storage.bytes : available_bytes();
        if (bytes > room) return false;
        if (!storage.ptr) {
            try {
                storage.ptr = static_cast<std::byte*>(allocate(bytes));
                storage.bytes = bytes;
            } catch (const NoMemory&) {
                return false;
            }
        }
        layout(q, count, transfer, storage.ptr);
        return true;
    }

    // The device representation survives all parameter changes. On a
    // topology change only the inputs to changed partitions need work.
    ::cladon::pattern::Basis code;
    template<class Q> void arrange(const Q& q) {
        if (paged) return;
        const size_t count = q.blocks(), K = retained(q.data.n);
        offset = -1;
        classes = indices = 0;
        if (count <= grid) {
            const size_t first = size_t(Q::W)*4*(S+1);
            classes = K * Q::W;
            const size_t lower = K * std::min((count-1)*first, size_t(q.data.p)+1);
            const size_t room = storage.bytes + available_bytes();
            if (layout(q,count,demand(q,count)) + lower * sizeof(int) <= room) {
                code.template build<S,Q::W>(q.g,q.data.obs.data(),q.data.p,0,q.data.p);
                classes = 0;
                for (const auto& row : code.part) if (row.size) classes += (size_t)(1+(row.size-1)/Q::W)*Q::W;
                indices = code.map.size();
                if (reserve(q,count)) return;
            }
        }
        // Compression cannot support the full tree. Try distinct balanced
        // direct pages in order of increasing visits. End with one physical
        // block (or the full panel when shorter), not a single draw cell.
        code = {};
        classes = indices = 0;
        storage.discard();
        static_assert(THREADS % Q::W == 0);
        const size_t floor = std::min({count,grid,size_t(THREADS / Q::W)});
        for (size_t visits = 1 + (count - 1) / grid;;) {
            const size_t width = std::max(floor, 1 + (count - 1) / visits);
            if (reserve(q,width)) break;
            if (width == floor) throw NoMemory("one full tree launch cannot be allocated");
            visits = 1 + (count - 1) / (width - 1);
        }
        paged = true;
    }
    template<class Q> void prepare(const Q& q, int start) {
        if (ready && offset == start) return;
        const bool change = !ready;
        if (!structure) {
            if (start) throw std::logic_error("tree layout changed inside pass");
            arrange(q);
        }
        if (start != offset) {
            const int width = std::min(blocks * Q::W, q.data.p - start);
            const size_t pitch = (1 + (width - 1) / Q::W) * Q::W;
            v.tips = states.copy(q.tips.data() + (size_t)q.data.n * start, pitch * q.data.n);
            counts.copy(q.data.weight.data() + start, width);
        }
        offset = start;
        const int E = q.g.E;
        v.stride = q.data.p;
        v.p = std::min(v.stride - start, blocks * Q::W);
        v.pitch = (1 + (v.p - 1) / Q::W) * Q::W;
        if (!structure) {
            v.n = q.data.n;
            v.e = E;
            const int width = blocks * Q::W;
            size_t kept = 0, next = 0;
            v.labels = keys.copy(code.map.data(), code.map.size());
            std::vector<Arc> records(2 * E);
            std::vector<int> height(2 * E), visit(retained(v.n));
            level.assign(1, 0);
            for (int d : q.order) {
                const auto [a, b] = q.g.child[d];
                const int u = q.g.src[d];
                auto& row = records[d];
                row = {a, b, u, q.slot[d / 2], 0, 0, 0, ~std::uint64_t(0)};
                if (u < v.n || q.g.src[d ^ 1] < v.n) continue;
                height[d] = std::max(height[a], height[b]);
                ++kept;
                row.length = paged ? width : code.part[d].size;
                if (row.length <= 0) throw std::logic_error("empty interior direction");
                if (!paged) row.labels = code.part[d].at;
                row.pitch = (1 + (row.length - 1) / Q::W) * Q::W;
                row.position = next;
                next += (size_t)4 * (S + 1) * row.pitch;
                ++height[d];
                if ((int)level.size() <= height[d]) level.resize(height[d] + 1);
                ++level[height[d]];
            }
            if (kept != visit.size() || next != messages.capacity) throw std::logic_error("inconsistent interior edges");
            for (size_t i = 1; i < level.size(); ++i) level[i] += level[i - 1];
            auto cursor = level;
            for (int d : q.order) if (records[d].length) visit[cursor[height[d] - 1]++] = d;
            v.arcs = arcs.copy(records.data(), records.size());
            order.copy(visit.data(), visit.size());
            inward.copy(q.order.data(), E);
            structure = true;
        }
        if (change) {
            Model<S> m;
            std::copy_n(q.pi, S, m.pi);
            std::copy_n(q.exit, S, m.exit);
            std::copy_n(q.rate, 4, m.rates);
            m.min_lam = q.min_lam;
            for (int i = 0; i < S; ++i) m.lambda[i] = q.lam[i / 8][i % 8];
            std::copy_n(q.U.data(), m.MS, m.U);
            std::copy_n(q.Ui.data(), m.MS, m.inv);
            std::copy_n(q.Q.data(), m.MS, m.Q);
            v.model = parameters.copy(&m, 1);
            v.transitions = matrix.copy(q.P.data(), q.P.size());
            v.terminals = terminal.reserve((size_t)4 * v.n * (S + 1) * (S + 1));
            terminal_columns(v);
        }
        v.message = messages.ptr;
        for (size_t i = 1; i < level.size(); ++i) sweep(v, order.ptr + level[i - 1], level[i] - level[i - 1]);
        ready = true;
    }

    Buffer<float> votes;
    Buffer<uint8_t> sample;
    template<class Count> void resampled(const std::vector<Count>& table, const std::vector<float>& x, std::vector<float>& dst,
                                         int p, int draws, int from, int size) {
        const int rows = (int)(x.size() / p);
        if (!rows) return;
        static_assert(sizeof(Count) <= sizeof(float));
        const size_t cells = votes.capacity;
        if (cells < (size_t)draws) throw std::logic_error("missing space for draw row");
        // Bound all three rectangles. Each host row is contiguous after
        // packing, and its next window starts with the previous exact sum.
        for (int i = 0; i < size;) {
            const int len = std::min(size - i, (int)(cells / draws));
            sample.copy(reinterpret_cast<const uint8_t*>(table.data() + (size_t)i * draws), (size_t)len * draws * sizeof(Count));
            const int start = from + i;
            const int batch = (int)(cells / std::max(len, draws));
            for (int k = 0; k < rows;) {
                const int n = std::min(rows - k, batch);
                const float* input = x.data() + (size_t)k * p + start;
                if (len != p) {
                    likelihood.resize((size_t)n * len);
                    for (int j = 0; j < n; ++j)
                        std::copy_n(input + (size_t)j * p, len, likelihood.data() + (size_t)j * len);
                    input = likelihood.data();
                }
                sampled.copy(input, (size_t)n * len);
                float* y = dst.data() + (size_t)k * draws;
                const size_t count = (size_t)n * draws;
                if (start) votes.copy(y, count);
                else votes.reserve(count);
                resample(reinterpret_cast<const Count*>(sample.ptr), sampled.ptr, votes.ptr, n, draws, len, start, len);
                download(y, votes.ptr, count * sizeof(float));
                k += n;
            }
            i += len;
        }
    }

    Buffer<int> inward, counts, exponents;
    Buffer<double> partial, totals;
    std::vector<float> likelihood;
    std::vector<int> shift;
    std::vector<double> sums;

    template<class Q> double posterior(Q& q, bool stats = false, bool joint = false) {
        double ll = 0.0;
        for (int block = 0; block < q.blocks(); block += blocks) {
            prepare(q, block * Q::W);
            const size_t n = (size_t)4 * v.p;
            exponents.reserve(n);
            rate_prob.reserve(n);
            root(v, inward.ptr, exponents.ptr, rate_prob.ptr);
            likelihood.resize(n);
            shift.resize(n);
            download(shift.data(), exponents.ptr, n * sizeof(int));
            download(likelihood.data(), rate_prob.ptr, n * sizeof(float));
            for (int c = 0; c < v.pitch / Q::W; ++c) {
                typename Q::I power[4][Q::H]{};
                auto* post = q.weight.get()[block + c].v;
                for (int r = 0; r < 4; ++r) {
                    const int index = r * v.p + c * Q::W;
                    const int size = std::min(v.p - c * Q::W, Q::W);
                    std::memcpy(power[r], shift.data() + index, size * sizeof(int));
                    std::memset(post + r * Q::H, 0, Q::W * sizeof(float));
                    std::memcpy(post + r * Q::H, likelihood.data() + index, size * sizeof(float));
                }
                ll += Q::finish_rates(q, (block + c) * Q::W, post, q.modal.data(), power);
            }
            v.posterior = prob.copy(reinterpret_cast<const float*>(q.weight.get() + block), (size_t)4 * v.pitch);
            if (stats) {
                const size_t cells = (size_t)v.e * 4 * (joint ? S * S : 2);
                slope_part.reserve((size_t)(joint ? S * S : 2) * (v.pitch / Q::W));
                slope_sum.reserve(cells);
                slopes(v, counts.ptr, joint, slope_part.ptr, slope_part.capacity, slope_sum.ptr, offset != 0);
                if (offset + v.p == v.stride) {
                    sums.resize(cells);
                    download(sums.data(), slope_sum.ptr, cells * sizeof(double));
                }
            }
        }
        return ll;
    }

    // Match the original reduction exactly, including the host logarithm.
    Buffer<float> ratios;
    Pinned<float> host;
    std::vector<double> gradient;
    template<int D, class Q, class Result> void close(const Q& q, const float* values, size_t n, Result* dst) {
        if (!n) return;
        constexpr int fields = D + D * (D + 1) / 2;
        const size_t size = n * v.p, stats = n * fields;
        gradient.resize(stats);
        totals.reserve(stats);
        if (offset) {
            for (size_t k = 0; k < n; ++k) {
                double* z = gradient.data() + k * fields;
                const Result& y = dst[k];
                for (int i = 0; i < D; ++i) *z++ = y.g[i];
                for (int i = 0; i < D; ++i) for (int j = 0; j <= i; ++j) *z++ = y.h[i][j];
            }
            upload(totals.ptr, gradient.data(), stats * sizeof(double));
        }
        gradients<D>(v.pitch, v.p, (int)n, counts.ptr, values,
                     ratios.reserve(size), partial.reserve(stats * (v.pitch / Q::W)), totals.ptr, offset != 0);
        host.resize(size);
        download(host.data(), ratios.ptr, size * sizeof(float));
        download(gradient.data(), totals.ptr, stats * sizeof(double));
#ifdef _OPENMP
        #pragma omp parallel for schedule(static)
#endif
        for (size_t k = 0; k < n; ++k) {
            Result& y = dst[k];
            const float* x = host.data() + k * v.p;
            const double* z = gradient.data() + k * fields;
            double ll = offset ? y.ll : 0.0;
            for (int start = 0; start < v.p; start += Q::W) {
                double sum = 0.0;
                const int stop = std::min(start + Q::W, v.p);
                for (int j = start; j < stop; ++j) {
                    const double r = x[j];
                    if (!(r > 0.0)) {
                        sum = std::isnan(r) ? std::numeric_limits<double>::quiet_NaN() : -INFINITY;
                        break;
                    }
                    sum += q.data.weight[offset + j] * std::log(r);
                }
                ll += sum;
            }
            y.ll = ll;
            for (int i = 0; i < D; ++i) y.g[i] = *z++;
            for (int i = 0; i < D; ++i) for (int j = 0; j <= i; ++j) y.h[i][j] = *z++;
        }
    }
    void logs(size_t n, float* dst) {
        host.resize(n * v.p);
        download(host.data(), output.ptr, n * v.p * sizeof(float));
#ifdef _OPENMP
        #pragma omp parallel for schedule(static)
#endif
        for (size_t k = 0; k < n; ++k) site_logs(v.p, host.data() + k * v.p, dst + k * v.stride + offset);
    }
    static void site_logs(int n, const float* src, float* dst) {
        const float tiny = std::numeric_limits<float>::min();
        for (int j = 0; j < n; ++j) {
            const float x = src[j];
            dst[j] = std::isfinite(x) ? std::log(x > tiny ? x : tiny) : std::numeric_limits<float>::quiet_NaN();
        }
    }
    template<class Q> void run(const Q& q, typename Q::Pass& p, float* rows) {
        for (int block = 0; block < q.blocks(); block += blocks) {
            prepare(q, block * Q::W);
            v.posterior = prob.copy(reinterpret_cast<const float*>(q.weight.get() + block), (size_t)4 * v.pitch);
            evaluate(q, p, rows);
        }
    }
    template<class Q> void evaluate(const Q& q, typename Q::Pass& p, float* rows) {
        const size_t pitch = v.pitch;
        const size_t span = (size_t)blocks * Q::W;
        const size_t chunk = std::max<size_t>(1, transfer / ((rows ? 1 : 6) * span));
        std::vector<Exchange> x;
        for (size_t from = 0; from < p.swap.size(); from += chunk) {
            const size_t n = std::min(chunk, p.swap.size() - from);
            x.resize(n);
            for (size_t j = 0; j < n; ++j) {
                const auto& s = q.swap[p.swap[from + j]];
                const auto a = q.g.child[2 * s.e], b = q.g.child[2 * s.e + 1];
                const int d[] = {a[0], a[1], b[0], b[1]};
                x[j].edge = 2 * s.e;
                for (int i = 0; i < 4; ++i) {
                    x[j].dir[i] = d[i];
                    x[j].perm[i] = Q::PAIRS[s.which][i];
                    x[j].t[i] = s.t[i];
                }
                x[j].t[4] = s.t[4];
            }
            const size_t stride = pitch * (rows ? 1 : 6);
            output.reserve(n * stride);
            swaps(v, (int)n, exchanges.copy(x.data(), n), output.ptr, !rows);
            if (rows) logs(n, rows + from * v.stride);
            else close<5>(q, output.ptr, n, p.s.data() + from);
        }
        if (p.move.empty()) return;
        std::vector<Placement> y;
        std::vector<Step> step;
        size_t next_gap = 0;
        float length = 0.0f;
        for (size_t from = 0; from < p.move.size();) {
            const size_t limit = std::min(chunk, p.move.size() - from);
            size_t n = 0, steps = 0;
            while (n < limit) {
                const size_t size = (size_t)q.move[p.move[from + n]].len + 1;
                if (n && steps + size > path.capacity) break;
                steps += size;
                ++n;
            }
            const size_t first_gap = next_gap;
            y.resize(n);
            step.clear();
            step.reserve(steps);
            for (size_t j = 0; j < n; ++j) {
                const auto& m = q.move[p.move[from + j]];
                if (!m.share) length = m.gap;
                int gap_id = -1;
                if (next_gap < p.gap.size() && p.gap[next_gap] == m.d) gap_id = (int)(next_gap++ - first_gap);
                if ((size_t)m.len + 1 + step.size() > (size_t)std::numeric_limits<int>::max())
                    throw Unavailable("path tile exceeds index range");
                y[j] = {m.d, m.z, (int)step.size(), m.len, gap_id, {m.t[0], m.t[1], m.t[2]}, length};
                for (int i = 0; i <= m.len; ++i) {
                    const auto b = q.steps[m.path + i];
                    step.push_back({b[0], b[1]});
                }
            }
            const size_t stride = pitch * (rows ? 1 : 4), gaps = next_gap - first_gap;
            const size_t total = n * stride + 2 * gaps * pitch;
            output.reserve(total);
            moves(v, (int)n, placements.copy(y.data(), n), path.copy(step.data(), step.size()),
                  output.ptr, rows ? nullptr : output.ptr + n * stride);
            if (rows) logs(n, rows + (p.swap.size() + from) * v.stride);
            else {
                close<3>(q, output.ptr, n, p.m.data() + from);
                if (gaps) close<1>(q, output.ptr + n * stride, gaps, p.g.data() + first_gap);
            }
            from += n;
        }
    }
};
#endif
} // namespace cladon::pathml::device
