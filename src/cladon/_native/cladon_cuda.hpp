#pragma once
// Optional CUDA backend for CLADON's TreeEngine<S>.
// Uses explicit IEEE-754 __fmaf_rn (under --fmad=false --ftz=false --prec-div=true --prec-sqrt=true),
// exact 9-term log_of, exact 5-op subnormal split, and 4-step half-warp binary-tree reduction matching
// CPU Plain == AVX2 == AVX-512 bit-for-bit across DNA (S=4) and Protein (S=20).

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <cstring>
#include <vector>

namespace cladon {
namespace pathml {
namespace device {

struct Unavailable : std::runtime_error { using std::runtime_error::runtime_error; };

void* allocate(size_t bytes);
void release(void* p) noexcept;
void copy_to_device(void* dst, const void* src, size_t bytes);
void copy_to_host(void* dst, const void* src, size_t bytes);
void zero_device(void* dst, size_t bytes);
void sync();
void check(int code);
size_t free_memory();

template<class T> struct Buffer {
    T* data = nullptr;
    size_t capacity = 0;

    Buffer() = default;
    ~Buffer() { release(data); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    Buffer(Buffer&& o) noexcept : data(o.data), capacity(o.capacity) { o.data = nullptr; o.capacity = 0; }
    Buffer& operator=(Buffer&& o) noexcept {
        if (this != &o) { release(data); data = o.data; capacity = o.capacity; o.data = nullptr; o.capacity = 0; }
        return *this;
    }
    T* reserve(size_t n) {
        if (n > capacity) {
            if (n > std::numeric_limits<size_t>::max() / sizeof(T)) throw Unavailable("device allocation size overflow");
            // Growing a buffer has never preserved its previous contents.
            // Return the obsolete allocation before reserving its replacement.
            clear();
            data = static_cast<T*>(allocate(n * sizeof(T)));
            capacity = n;
        }
        return data;
    }
    T* copy(const T* src, size_t n) {
        T* dst = reserve(n);
        if (n) copy_to_device(dst, src, n * sizeof(T));
        return dst;
    }
    T* copy(const std::vector<T>& v) { return copy(v.data(), v.size()); }
    void zero(size_t n) {
        T* dst = reserve(n);
        if (n) zero_device(dst, n * sizeof(T));
    }
    void clear() noexcept { release(data); data = nullptr; capacity = 0; }
};

struct CuAt { int node; float off; };
struct CuInput { int tip, f0, f1, branch; };

struct CuMove {
    int d_pos, a_pos, b_pos, z_pos;
    int way00_pos, far0_pos, far1_pos, way11_pos;
    int first_br, path_off, len, share, gap_idx, out_idx;
    float t0, t1, t2;
    uint8_t fresh;
    CuAt at[16]; // [slot 0..3][rate 0..3]
};

struct CuSwap {
    int e_pos, e_branch, which, out_idx;
    int in_pos[4];
    uint8_t fresh;
    CuAt at[20]; // [arm 0..4][rate 0..3]
};

struct CuGroup { int from, to; };

struct CuEdge {
    int tip;       // >=0 if tip edge, else -1
    int own_pos;   // pos[order[i]], or -1 when i==E-1 && place[E].tip >= 0
    int in0, in1;  // pos[child[order[i]][0..1]] when tip < 0
    int bey_tip;   // place[E].tip when i==E-1 && place[E].tip >= 0, else -1
    int bey0, bey1;// pos[child[order[i]^1][0..1]] when bey_tip < 0
    CuAt at[4];    // branch[r * E + i] for tip derivative D
};

template<int S> struct LaunchCtx {
    int n_taxa, n_blocks, b0, span, pitch, E, n_inputs, table_nodes;
    const uint8_t* tips;         // [n_blocks * n_taxa * 16]
    const float* count;          // [n_blocks * 16]
    const float* post;           // [n_blocks * 4 * 16]
    const uint8_t* mask;         // [n_blocks]
    const float* table;          // [table_nodes * 3 * M]
    const float* P;              // [4 * E * M]
    const float* flux;           // [5 * M]
    const float* leave;          // [5 * S]
    const float* pi;             // [S]
    const float* rate;           // [4]
    const CuInput* input;        // [n_inputs]
    float* msg_f;                // [n_inputs * S * pitch]
    int root_down;               // >=0 during whole() down pass when place[E].tip >= 0 (CPU-preserving root gap!)
    int32_t* msg_e;              // [n_inputs * pitch]
};

template<int S> void launch_sweep_level(const LaunchCtx<S>& ctx, int r, const int* level_nodes, int count, bool ignore_mask = false);

template<int S, bool FIRST, bool SLOPES>
void launch_regrafts(
    const LaunchCtx<S>& ctx, int r,
    const CuGroup* groups, int n_groups,
    const CuMove* moves, const int* way_br, const int* way_side,
    float* ref_f, int32_t* ref_e, int max_depth,
    float* site_out, float* gap_out
);

template<int S, bool FIRST, bool SLOPES>
void launch_interchanges(
    const LaunchCtx<S>& ctx, int r,
    const CuGroup* groups, int n_groups,
    const CuSwap* swaps,
    float* site_out
);

template<int D>
void launch_close_blocks(const float* site_vals, const float* count_at_b0, int span, int n_cands, float* sums_out);

void launch_logs(float* site_vals, int pitch, int n_cands);

template<int S>
void launch_root_like(const LaunchCtx<S>& ctx, int r, const CuEdge& root_e, float* like_out, int32_t* shift_out);

template<int S>
void launch_down_eval(const LaunchCtx<S>& ctx, int r, const CuEdge* edges, int E, float* slope_out, float* joint_out);

template<int S>
void launch_bare(const LaunchCtx<S>& ctx, int r, const int* e_pos, const int* in_pos4, int n_edges, float* site_out);

void launch_bare_finish(const float* site_in, int pitch, int n_edges, float* out_vals);

void launch_resample_sum(
    const float* x, int P, int first, int size, int rows,
    const int* place, const uint8_t* rare, const int* freq,
    int width, int draws, bool accumulate, float* y
);

void launch_reduce_close_f64(const float* sums, int span, int n_cands, int n_fields, double* out);

void launch_reduce_whole_f64(const float* in, int span, int E, int stride, int r, int acc_span, double* out);

// Host-side CUDA manager owned by TreeEngine<S>.
template<int S> struct Device {
    static constexpr int W = 16, RATES = 4, L = S + 1, M = (S * L + 15) / 16 * 16;

    Buffer<uint8_t> d_tips, d_mask;
    Buffer<float> d_count, d_post, d_table, d_P, d_flux, d_leave, d_pi, d_rate;
    Buffer<CuInput> d_input;
    Buffer<int> d_level_nodes;
    std::vector<int> level_off;

    Buffer<float> d_msg_f, d_ref_f, d_site, d_gap_site, d_sums;
    Buffer<int32_t> d_msg_e, d_ref_e;
    Buffer<CuGroup> dbmg[2], dbsg[2];
    Buffer<CuMove> dbm[2];
    Buffer<CuSwap> dbs[2];
    Buffer<int> dbwbr[2], dbwside[2];
    Buffer<CuEdge> d_edges;
    Buffer<float> d_like, d_slope, d_joint, d_bare_out, d_rx, d_ry;
    Buffer<int> d_rfreq;
    Buffer<double> d_sums_f64, d_slope_f64, d_joint_f64;
    Buffer<int32_t> d_shift;
    Buffer<int> d_bare_ep, d_bare_in4, d_rplace;
    Buffer<uint8_t> d_rrare;
    const void* cached_resamp_ptr = nullptr;
    int cached_resamp_from = -1;

    const void* uploaded_owner = nullptr;
    uint64_t uploaded_sites_ver = 0;
    uint64_t uploaded_tree_ver = 0;
    uint64_t uploaded_post_ver = 0;
    uint64_t uploaded_table_ver = 0;
    int uploaded_n_inputs = 0;

    // Sweep cache: when all 4 rates fit in VRAM for (b0, span), reuse swept messages across Newton iterations & sites()!
    uint64_t swept_tree_ver = 0, swept_sites_ver = 0, swept_post_ver = 0;
    int swept_b0 = -1, swept_span = -1, swept_root = -1;
    unsigned swept_mask = 0;
    bool cache_all_rates = false;

    void clear_scratch() noexcept {
        d_msg_f.clear(); d_msg_e.clear();
        d_ref_f.clear(); d_ref_e.clear();
        d_site.clear(); d_gap_site.clear(); d_sums.clear();
        d_slope.clear(); d_joint.clear(); d_bare_out.clear();
        d_sums_f64.clear(); d_slope_f64.clear(); d_joint_f64.clear();
        d_rx.clear(); d_ry.clear(); d_rfreq.clear(); d_rrare.clear(); d_rplace.clear();
        uploaded_owner = nullptr;
        cached_resamp_ptr = nullptr; cached_resamp_from = -1;
        swept_b0 = -1; swept_span = -1; swept_root = -1; swept_mask = 0; cache_all_rates = false;
    }

    template<class Engine>
    void sync_static(const Engine& q) {
        if (uploaded_owner != (const void*)&q) {
            uploaded_owner = (const void*)&q;
            uploaded_sites_ver = 0;
            uploaded_post_ver = 0;
            uploaded_tree_ver = 0;
            uploaded_table_ver = 0;
            swept_b0 = -1; swept_span = -1; swept_root = -1; swept_mask = 0; cache_all_rates = false;
        }
        if (uploaded_sites_ver != q.sites_ver) {
            if constexpr (S == 4) {
                const size_t total = (size_t)q.blocks() * q.data.n * W;
                d_tips.reserve(total);
                std::vector<uint8_t> row_buf((size_t)q.data.n * W);
                for (int b = 0; b < q.blocks(); ++b) {
                    const uint8_t* src = q.tips.data() + (size_t)b * q.data.n * 8;
                    for (int v = 0; v < q.data.n; ++v) {
                        uint64_t pk; std::memcpy(&pk, src + (size_t)v * 8, sizeof(pk));
                        if (!q.data.has_iupac) {
                            for (int j = 0; j < W; ++j) row_buf[(size_t)v * W + j] = (uint8_t)((pk >> (4 * j)) & 15u);
                        } else {
                            constexpr uint8_t lut[16] = {4, 0, 1, 19, 2, 21, 22, 23, 3, 25, 26, 27, 28, 29, 30, 4};
                            for (int j = 0; j < W; ++j) row_buf[(size_t)v * W + j] = lut[(pk >> (4 * j)) & 15u];
                        }
                    }
                    copy_to_device(d_tips.data + (size_t)b * q.data.n * W, row_buf.data(), row_buf.size());
                }
            } else {
                d_tips.copy(q.tips.data(), q.tips.size());
            }
            d_count.copy(q.count.data(), q.count.size());
            uploaded_sites_ver = q.sites_ver;
        }
        if (uploaded_post_ver != q.post_ver) {
            d_post.copy(q.weight.get(), (size_t)q.blocks() * RATES * W);
            d_mask.copy(q.mask);
            uploaded_post_ver = q.post_ver;
        }
        if (uploaded_tree_ver != q.tree_ver) {
            const int nin = (int)q.input.size();
            std::vector<CuInput> h_in(nin);
            std::vector<int> dep(nin, 0);
            int max_dep = 0;
            for (int k = 0; k < nin; ++k) {
                const auto& v = q.input[k];
                h_in[k] = {v.tip, v.from[0], v.from[1], v.branch};
                if (v.tip < 0) {
                    dep[k] = 1 + std::max(dep[v.from[0]], dep[v.from[1]]);
                    if (dep[k] > max_dep) max_dep = dep[k];
                }
            }
            std::vector<int> cnt(max_dep + 1, 0);
            for (int d : dep) ++cnt[d];
            level_off.assign(max_dep + 2, 0);
            for (int d = 0; d <= max_dep; ++d) level_off[d + 1] = level_off[d] + cnt[d];
            std::vector<int> h_nodes(nin), cur(level_off.begin(), level_off.begin() + max_dep + 1);
            for (int k = 0; k < nin; ++k) h_nodes[cur[dep[k]]++] = k;
            d_input.copy(h_in);
            d_level_nodes.copy(h_nodes);
            d_P.copy(q.P.get(), (size_t)q.g.E * RATES * M);
            d_flux.copy(q.flux.get(), (size_t)(RATES + 1) * M);
            d_leave.copy(q.leave, (size_t)(RATES + 1) * S);
            d_pi.copy(q.pi, S);
            d_rate.copy(q.rate, RATES);
            uploaded_n_inputs = nin;
            uploaded_tree_ver = q.tree_ver;
        }
        // Upload exponential table whenever model reset or new node was materialized
        if (uploaded_table_ver != q.table.version || d_table.capacity < (size_t)q.table.nodes * 3 * M) {
            d_table.copy(q.table.table.get(), (size_t)q.table.nodes * 3 * M);
            uploaded_table_ver = q.table.version;
        }
    }

    template<class Engine>
    int choose_span(const Engine& q, size_t site_floats_per_block, size_t ref_floats_per_block, size_t sum_floats_per_block) {
        const int nb = q.blocks();
        const size_t msg_per_block = (size_t)q.input.size() * (size_t)(S + 1) * W * sizeof(float);
        const size_t per_block = msg_per_block + (site_floats_per_block + ref_floats_per_block + sum_floats_per_block) * sizeof(float);
        const size_t avail = free_memory();
        const size_t existing = (d_msg_f.capacity + d_msg_e.capacity + d_ref_f.capacity + d_ref_e.capacity +
                                 d_site.capacity + d_gap_site.capacity + d_sums.capacity) * sizeof(float);
        const size_t budget = std::max<size_t>(avail * 6 / 10 + existing * 8 / 10, 64ULL << 20);
        int span = (per_block == 0) ? nb : (int)std::min<size_t>((size_t)nb, budget / per_block);
        if (span < 1) {
            clear_scratch();
            const size_t avail2 = free_memory();
            if (per_block > avail2 * 85 / 100) throw Unavailable("CUDA VRAM insufficient for single site block");
            span = 1;
        }
        return span;
    }

    template<class Engine>
    LaunchCtx<S> make_ctx(const Engine& q, int b0, int span, int r_slot = 0, int root_down = -1) const {
        const size_t pitch = (size_t)span * W;
        const size_t msg_f_stride = (size_t)q.input.size() * S * pitch;
        const size_t msg_e_stride = (size_t)q.input.size() * pitch;
        return LaunchCtx<S>{
            q.data.n, q.blocks(), b0, span, (int)pitch, q.g.E, (int)q.input.size(), q.table.nodes,
            d_tips.data, d_count.data, d_post.data, d_mask.data,
            d_table.data, d_P.data, d_flux.data, d_leave.data, d_pi.data, d_rate.data,
            d_input.data, d_msg_f.data + (size_t)r_slot * msg_f_stride, root_down, d_msg_e.data + (size_t)r_slot * msg_e_stride
        };
    }

    // CUDA admits at most 2^16 - 1 blocks in y. Split independent rows, never
    // sites, rates or reduction trees. Both CUDA host interfaces use this path.
    template<class Launch>
    static void grid_rows(int rows, Launch launch) {
        constexpr int limit = std::numeric_limits<std::uint16_t>::max();
        for (int first = 0; first < rows;) {
            const int count = std::min(limit, rows - first);
            launch((size_t)first, count);
            first += count;
        }
    }

    // Nodes and candidate groups hold absolute indices, so only the list of
    // work items advances. Every level finishes before its dependents begin.
    void sweep(const LaunchCtx<S>& ctx, int r, bool ignore_mask) const {
        for (size_t lv = 0; lv + 1 < level_off.size(); ++lv) {
            grid_rows(level_off[lv + 1] - level_off[lv], [&](size_t first, int count) {
                launch_sweep_level<S>(ctx, r, d_level_nodes.data + level_off[lv] + first, count, ignore_mask);
            });
        }
    }

    template<bool FIRST, bool SLOPES>
    static void interchanges(const LaunchCtx<S>& ctx, int r, const CuGroup* groups, int n_groups,
                             const CuSwap* swaps, float* out) {
        grid_rows(n_groups, [&](size_t first, int count) {
            launch_interchanges<S, FIRST, SLOPES>(ctx, r, groups + first, count, swaps, out);
        });
    }

    template<class Engine>
    void ensure_swept(const Engine& q, int b0, int cur_span, unsigned window_mask, int root_down = -1) {
        const size_t cur_pitch = (size_t)cur_span * W;
        const size_t one_rate_bytes = (size_t)q.input.size() * (size_t)(S + 1) * cur_pitch * sizeof(float);
        const bool same_key = (swept_tree_ver == q.tree_ver && swept_sites_ver == q.sites_ver &&
                               swept_post_ver == q.post_ver && swept_b0 == b0 && swept_span == cur_span && swept_root == root_down);
        if (same_key && cache_all_rates && (window_mask & ~swept_mask) == 0u) return;
        const size_t existing_msg = (d_msg_f.capacity + d_msg_e.capacity) * sizeof(float);
        const bool can_cache4 = (4 * one_rate_bytes <= (free_memory() + existing_msg) * 55 / 100);
        if (can_cache4) {
            d_msg_f.reserve((size_t)RATES * q.input.size() * S * cur_pitch);
            d_msg_e.reserve((size_t)RATES * q.input.size() * cur_pitch);
            if (!same_key || !cache_all_rates) swept_mask = 0;
            for (int r = 0; r < RATES; ++r) {
                if (!((window_mask >> r) & 1u) || ((swept_mask >> r) & 1u)) continue;
                const auto ctx = make_ctx(q, b0, cur_span, r, root_down);
                sweep(ctx, r, true);
                swept_mask |= (1u << r);
            }
            cache_all_rates = true;
            swept_tree_ver = q.tree_ver; swept_sites_ver = q.sites_ver; swept_post_ver = q.post_ver;
            swept_b0 = b0; swept_span = cur_span; swept_root = root_down;
        } else {
            cache_all_rates = false;
            swept_mask = 0;
            d_msg_f.reserve((size_t)q.input.size() * S * cur_pitch);
            d_msg_e.reserve((size_t)q.input.size() * cur_pitch);
        }
    }

    template<class Engine, class Part>
    void pack_part(
        const Engine& q, const Part& part,
        std::vector<CuMove>& hm, std::vector<CuGroup>& hmg, std::vector<int>& h_wbr, std::vector<int>& h_wside,
        std::vector<CuSwap>& hs, std::vector<CuGroup>& hsg, int& max_depth
    ) const {
        hm.clear(); hmg.clear(); h_wbr.clear(); h_wside.clear();
        hs.clear(); hsg.clear();
        max_depth = 1;
        for (size_t k = 0; k < part.move.size(); ++k) {
            const auto& c = part.move[k];
            const auto& m = q.move[c.id];
            const auto* way = q.steps.data() + m.path;
            max_depth = std::max(max_depth, m.len);
            if (c.fresh) hmg.push_back({(int)k, (int)k + 1});
            else hmg.back().to = (int)k + 1;
            CuMove cm{};
            cm.d_pos = q.pos[m.d]; cm.a_pos = q.pos[m.a]; cm.b_pos = q.pos[m.b]; cm.z_pos = q.pos[m.z];
            cm.way00_pos = q.pos[way[0][0]];
            cm.far0_pos = -1; cm.far1_pos = -1;
            if (c.gap >= 0) {
                const auto far = q.g.child[way[1][0] ^ 1];
                cm.far0_pos = q.pos[far[0]]; cm.far1_pos = q.pos[far[1]];
            }
            cm.way11_pos = q.pos[way[1][1]];
            cm.first_br = q.slot[way[1][0] / 2];
            cm.path_off = (int)h_wbr.size();
            cm.len = m.len; cm.share = c.share; cm.gap_idx = c.gap; cm.out_idx = (int)k;
            cm.t0 = m.t[0]; cm.t1 = m.t[1]; cm.t2 = m.t[2];
            cm.fresh = c.fresh ? 1 : 0;
            for (int slot_i = 0; slot_i < 4; ++slot_i)
                for (int r = 0; r < RATES; ++r) {
                    const auto a = part.arm_at(c, slot_i, r);
                    cm.at[slot_i * RATES + r] = {a.node, a.off};
                }
            for (int i = 1; i < m.len; ++i) {
                h_wbr.push_back(q.slot[way[i + 1][0] / 2]);
                h_wside.push_back(q.pos[way[i + 1][1]]);
            }
            hm.push_back(cm);
        }
        for (size_t k = 0; k < part.swap.size(); ++k) {
            const auto& c = part.swap[k];
            const auto& sw = q.swap[c.id];
            const auto x = q.g.child[2 * sw.e], y = q.g.child[2 * sw.e + 1];
            if (c.fresh) hsg.push_back({(int)k, (int)k + 1});
            else hsg.back().to = (int)k + 1;
            CuSwap cs{};
            cs.e_pos = q.pos[2 * sw.e]; cs.e_branch = q.slot[sw.e];
            cs.which = sw.which; cs.out_idx = (int)k; cs.fresh = c.fresh ? 1 : 0;
            cs.in_pos[0] = q.pos[x[0]]; cs.in_pos[1] = q.pos[x[1]];
            cs.in_pos[2] = q.pos[y[0]]; cs.in_pos[3] = q.pos[y[1]];
            for (int arm = 0; arm < 5; ++arm)
                for (int r = 0; r < RATES; ++r) {
                    const auto a = part.arm_at(c, arm, r);
                    cs.at[arm * RATES + r] = {a.node, a.off};
                }
            hs.push_back(cs);
        }
    }

    template<class Engine, class Part, class Pass>
    void run_parts(const Engine& q, const std::vector<Part>& parts, size_t border, Pass* const list[2]) {
        sync_static(q);
        const int nb = q.blocks();
        // Flatten all parts into two buckets: first=true (list[0]) and first=false (list[1])
        std::vector<std::vector<CuMove>> p_hm(parts.size());
        std::vector<std::vector<CuGroup>> p_hmg(parts.size()), p_hsg(parts.size());
        std::vector<std::vector<int>> p_wbr(parts.size()), p_wside(parts.size());
        std::vector<std::vector<CuSwap>> p_hs(parts.size());
        std::vector<int> p_depth(parts.size(), 1);
        size_t max_site_pb = 1, max_ref_pb = 1, max_sum_pb = 1;
        int max_d_all = 1;
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if (parts.size() > 4)
#endif
        for (size_t i = 0; i < parts.size(); ++i) {
            pack_part(q, parts[i], p_hm[i], p_hmg[i], p_wbr[i], p_wside[i], p_hs[i], p_hsg[i], p_depth[i]);
        }
        for (size_t i = 0; i < parts.size(); ++i) {
            const size_t nm = parts[i].move.size(), ns = parts[i].swap.size(), ng = (size_t)parts[i].gaps;
            max_site_pb = std::max(max_site_pb, (nm * 5 + ns * 7 + ng * 3) * W);
            max_d_all = std::max(max_d_all, p_depth[i]);
            max_sum_pb = std::max(max_sum_pb, nm * 11 + ns * 22 + ng * 4);
        }
        max_ref_pb = 256ULL * (size_t)max_d_all * (size_t)(S + 1) * W;
        const int span = choose_span(q, max_site_pb, max_ref_pb, max_sum_pb);

        std::vector<double> h_sums_f64;
        for (int b0 = 0; b0 < nb; b0 += span) {
            const int cur_span = std::min(span, nb - b0);
            const size_t cur_pitch = (size_t)cur_span * W;
            unsigned window_mask = 0;
            for (int b = b0; b < b0 + cur_span; ++b) window_mask |= q.mask[b];
            ensure_swept(q, b0, cur_span, window_mask);

            size_t p0 = 0;
            while (p0 < parts.size()) {
                size_t p1 = p0, tot_m = 0, tot_s = 0, tot_g = 0, tot_mg = 0;
                int b_depth = 1;
                while (p1 < parts.size()) {
                    const size_t nm = parts[p1].move.size(), ns = parts[p1].swap.size(), ng = (size_t)parts[p1].gaps;
                    const size_t nmg = p_hmg[p1].size();
                    const int nd = std::max(b_depth, p_depth[p1]);
                    const size_t next_site = ((tot_m + nm) * 5 + (tot_s + ns) * 7 + (tot_g + ng) * 3) * cur_pitch * sizeof(float);
                    if (p1 > p0 && next_site > (512ULL << 20)) break;
                    tot_m += nm; tot_s += ns; tot_g += ng; tot_mg += nmg; b_depth = nd;
                    ++p1;
                }
                const size_t m_floats = tot_m * 5 * cur_pitch;
                const size_t s_floats = tot_s * 7 * cur_pitch;
                const size_t g_floats = tot_g * 3 * cur_pitch;
                d_site.zero(std::max<size_t>(1, m_floats + s_floats));
                if (g_floats) d_gap_site.zero(g_floats);
                if (tot_mg) {
                    const size_t ref_slots = std::min<size_t>(tot_mg, 256);
                    d_ref_f.reserve(ref_slots * (size_t)b_depth * S * cur_pitch);
                    d_ref_e.reserve(ref_slots * (size_t)b_depth * cur_pitch);
                }
                std::vector<CuMove> bm[2]; std::vector<CuGroup> bmg[2], bsg[2];
                std::vector<int> bwbr[2], bwside[2]; std::vector<CuSwap> bs[2];
                size_t m_off = 0, s_off = 0, g_off = 0;
                for (size_t i = p0; i < p1; ++i) {
                    const int f = parts[i].first ? 0 : 1;
                    const int m_base = (int)bm[f].size();
                    const int p_base = (int)bwbr[f].size();
                    for (auto g : p_hmg[i]) bmg[f].push_back({g.from + m_base, g.to + m_base});
                    for (auto cm : p_hm[i]) {
                        cm.out_idx += (int)m_off;
                        if (cm.gap_idx >= 0) cm.gap_idx += (int)g_off;
                        cm.path_off += p_base;
                        bm[f].push_back(cm);
                    }
                    bwbr[f].insert(bwbr[f].end(), p_wbr[i].begin(), p_wbr[i].end());
                    bwside[f].insert(bwside[f].end(), p_wside[i].begin(), p_wside[i].end());
                    const int s_base = (int)bs[f].size();
                    for (auto g : p_hsg[i]) bsg[f].push_back({g.from + s_base, g.to + s_base});
                    for (auto cs : p_hs[i]) { cs.out_idx += (int)s_off; bs[f].push_back(cs); }
                    m_off += parts[i].move.size();
                    s_off += parts[i].swap.size();
                    g_off += (size_t)parts[i].gaps;
                }
                for (int f = 0; f < 2; ++f) {
                    if (!bm[f].empty()) {
                        dbm[f].copy(bm[f]); dbmg[f].copy(bmg[f]);
                        if (!bwbr[f].empty()) { dbwbr[f].copy(bwbr[f]); dbwside[f].copy(bwside[f]); }
                    }
                    if (!bs[f].empty()) { dbs[f].copy(bs[f]); dbsg[f].copy(bsg[f]); }
                }
                for (int r = 0; r < RATES; ++r) {
                    if (!((window_mask >> r) & 1u)) continue;
                    const auto ctx = make_ctx(q, b0, cur_span, cache_all_rates ? r : 0);
                    if (!cache_all_rates) sweep(ctx, r, false);
                    if (!bm[0].empty()) launch_regrafts<S, true, true>(ctx, r, dbmg[0].data, (int)bmg[0].size(), dbm[0].data, dbwbr[0].data, dbwside[0].data, d_ref_f.data, d_ref_e.data, b_depth, d_site.data, d_gap_site.data);
                    if (!bm[1].empty()) launch_regrafts<S, false, true>(ctx, r, dbmg[1].data, (int)bmg[1].size(), dbm[1].data, dbwbr[1].data, dbwside[1].data, d_ref_f.data, d_ref_e.data, b_depth, d_site.data, d_gap_site.data);
                    if (!bs[0].empty()) interchanges<true, true>(ctx, r, dbsg[0].data, (int)bsg[0].size(), dbs[0].data, d_site.data + m_floats);
                    if (!bs[1].empty()) interchanges<false, true>(ctx, r, dbsg[1].data, (int)bsg[1].size(), dbs[1].data, d_site.data + m_floats);
                }
                // Half-warp exact close<3/5/1> + on-GPU FP64 block reduction in exact ascending b = 0..cur_span-1 order!
                const size_t sm_n = tot_m * (size_t)cur_span * 11;
                const size_t ss_n = tot_s * (size_t)cur_span * 22;
                const size_t sg_n = tot_g * (size_t)cur_span * 4;
                const size_t rm_n = tot_m * 11, rs_n = tot_s * 22, rg_n = tot_g * 4;
                d_sums.reserve(std::max<size_t>(1, sm_n + ss_n + sg_n));
                d_sums_f64.reserve(std::max<size_t>(1, rm_n + rs_n + rg_n));
                if (tot_m) {
                    launch_close_blocks<3>(d_site.data, d_count.data + (size_t)b0 * W, cur_span, (int)tot_m, d_sums.data);
                    launch_reduce_close_f64(d_sums.data, cur_span, (int)tot_m, 11, d_sums_f64.data);
                }
                if (tot_s) {
                    launch_close_blocks<5>(d_site.data + m_floats, d_count.data + (size_t)b0 * W, cur_span, (int)tot_s, d_sums.data + sm_n);
                    launch_reduce_close_f64(d_sums.data + sm_n, cur_span, (int)tot_s, 22, d_sums_f64.data + rm_n);
                }
                if (tot_g) {
                    launch_close_blocks<1>(d_gap_site.data, d_count.data + (size_t)b0 * W, cur_span, (int)tot_g, d_sums.data + sm_n + ss_n);
                    launch_reduce_close_f64(d_sums.data + sm_n + ss_n, cur_span, (int)tot_g, 4, d_sums_f64.data + rm_n + rs_n);
                }
                h_sums_f64.resize(rm_n + rs_n + rg_n);
                if (!h_sums_f64.empty()) copy_to_host(h_sums_f64.data(), d_sums_f64.data, h_sums_f64.size() * sizeof(double));
                {
                    size_t mi = 0, si = 0, gi = 0;
                    for (size_t i = p0; i < p1; ++i) {
                        Pass& x = *list[i >= border];
                        for (const auto& y : parts[i].move) {
                            const double* ptr = h_sums_f64.data() + (mi++) * 11;
                            Engine::template take_f64<3>(ptr, x.m[y.out]);
                        }
                        for (const auto& y : parts[i].swap) {
                            const double* ptr = h_sums_f64.data() + rm_n + (si++) * 22;
                            Engine::template take_f64<5>(ptr, x.s[y.out]);
                        }
                        for (int gk : parts[i].g_out) {
                            const double* ptr = h_sums_f64.data() + rm_n + rs_n + (gi++) * 4;
                            Engine::template take_f64<1>(ptr, x.g[gk]);
                        }
                    }
                }
                p0 = p1;
            }
        }
    }

    template<class Engine, class Part, class Pass>
    void run_sites(const Engine& q, const std::vector<Part>& parts, const Pass& x, float* row) {
        sync_static(q);
        const int nb = q.blocks();
        std::vector<std::vector<CuMove>> p_hm(parts.size());
        std::vector<std::vector<CuGroup>> p_hmg(parts.size()), p_hsg(parts.size());
        std::vector<std::vector<int>> p_wbr(parts.size()), p_wside(parts.size());
        std::vector<std::vector<CuSwap>> p_hs(parts.size());
        std::vector<int> p_depth(parts.size(), 1);
        size_t max_site_pb = 1;
        int max_d_all = 1;
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if (parts.size() > 4)
#endif
        for (size_t i = 0; i < parts.size(); ++i) {
            pack_part(q, parts[i], p_hm[i], p_hmg[i], p_wbr[i], p_wside[i], p_hs[i], p_hsg[i], p_depth[i]);
        }
        for (size_t i = 0; i < parts.size(); ++i) {
            max_site_pb = std::max(max_site_pb, (parts[i].move.size() + parts[i].swap.size()) * W);
            max_d_all = std::max(max_d_all, p_depth[i]);
        }
        const size_t max_ref_pb = 256ULL * (size_t)max_d_all * (size_t)(S + 1) * W;
        const int span = choose_span(q, max_site_pb, max_ref_pb, 0);

        std::vector<float> h_site;
        for (int b0 = 0; b0 < nb; b0 += span) {
            const int cur_span = std::min(span, nb - b0);
            const size_t cur_pitch = (size_t)cur_span * W;
            unsigned window_mask = 0;
            for (int b = b0; b < b0 + cur_span; ++b) window_mask |= q.mask[b];
            ensure_swept(q, b0, cur_span, window_mask);

            size_t p0 = 0;
            while (p0 < parts.size()) {
                size_t p1 = p0, tot_m = 0, tot_s = 0, tot_mg = 0;
                int b_depth = 1;
                while (p1 < parts.size()) {
                    const size_t nm = parts[p1].move.size(), ns = parts[p1].swap.size(), nmg = p_hmg[p1].size();
                    const int nd = std::max(b_depth, p_depth[p1]);
                    const size_t next_site = (tot_m + nm + tot_s + ns) * cur_pitch * sizeof(float);
                    if (p1 > p0 && next_site > (512ULL << 20)) break;
                    tot_m += nm; tot_s += ns; tot_mg += nmg; b_depth = nd;
                    ++p1;
                }
                const size_t tot_c = tot_m + tot_s;
                d_site.zero(std::max<size_t>(1, tot_c * cur_pitch));
                if (tot_mg) {
                    const size_t ref_slots = std::min<size_t>(tot_mg, 256);
                    d_ref_f.reserve(ref_slots * (size_t)b_depth * S * cur_pitch);
                    d_ref_e.reserve(ref_slots * (size_t)b_depth * cur_pitch);
                }
                std::vector<CuMove> bm; std::vector<CuGroup> bmg, bsg;
                std::vector<int> bwbr, bwside; std::vector<CuSwap> bs;
                size_t m_off = 0, s_off = 0;
                for (size_t i = p0; i < p1; ++i) {
                    const int m_base = (int)bm.size(), p_base = (int)bwbr.size();
                    for (auto g : p_hmg[i]) bmg.push_back({g.from + m_base, g.to + m_base});
                    for (auto cm : p_hm[i]) { cm.out_idx += (int)m_off; cm.path_off += p_base; bm.push_back(cm); }
                    bwbr.insert(bwbr.end(), p_wbr[i].begin(), p_wbr[i].end());
                    bwside.insert(bwside.end(), p_wside[i].begin(), p_wside[i].end());
                    const int s_base = (int)bs.size();
                    for (auto g : p_hsg[i]) bsg.push_back({g.from + s_base, g.to + s_base});
                    for (auto cs : p_hs[i]) { cs.out_idx += (int)s_off; bs.push_back(cs); }
                    m_off += parts[i].move.size(); s_off += parts[i].swap.size();
                }
                if (!bm.empty()) {
                    dbm[0].copy(bm); dbmg[0].copy(bmg);
                    if (!bwbr.empty()) { dbwbr[0].copy(bwbr); dbwside[0].copy(bwside); }
                }
                if (!bs.empty()) { dbs[0].copy(bs); dbsg[0].copy(bsg); }
                for (int r = 0; r < RATES; ++r) {
                    if (!((window_mask >> r) & 1u)) continue;
                    const auto ctx = make_ctx(q, b0, cur_span, cache_all_rates ? r : 0);
                    if (!cache_all_rates) sweep(ctx, r, false);
                    if (!bm.empty()) launch_regrafts<S, false, false>(ctx, r, dbmg[0].data, (int)bmg.size(), dbm[0].data, dbwbr[0].data, dbwside[0].data, d_ref_f.data, d_ref_e.data, b_depth, d_site.data, nullptr);
                    if (!bs.empty()) interchanges<false, false>(ctx, r, dbsg[0].data, (int)bsg.size(), dbs[0].data, d_site.data + tot_m * cur_pitch);
                }
                if (tot_c) {
                    launch_logs(d_site.data, (int)cur_pitch, (int)tot_c);
                    h_site.resize(tot_c * cur_pitch);
                    copy_to_host(h_site.data(), d_site.data, h_site.size() * sizeof(float));
                    size_t mi = 0, si = 0;
                    for (size_t i = p0; i < p1; ++i) {
                        for (const auto& y : parts[i].move) {
                            const float* base_ptr = h_site.data() + (mi++) * cur_pitch;
                            for (int b = 0; b < cur_span; ++b) q.spread(b0 + b, base_ptr + (size_t)b * W, row + (x.swap.size() + y.out) * q.data.p);
                        }
                        for (const auto& y : parts[i].swap) {
                            const float* base_ptr = h_site.data() + (tot_m + si++) * cur_pitch;
                            for (int b = 0; b < cur_span; ++b) q.spread(b0 + b, base_ptr + (size_t)b * W, row + (size_t)y.out * q.data.p);
                        }
                    }
                }
                p0 = p1;
            }
        }
    }

    // GPU whole(): posterior() + eval(slopes, joint) with exact CPU accumulation order & 4-rate sweep caching!
    template<class Engine, class DoubleVec>
    double run_whole(Engine& q, int nw, DoubleVec* slopes, DoubleVec* joint, double (*combine_fn)(Engine&, int, const float*, const int32_t*, float, int&)) {
        sync_static(q);
        const int nb = q.blocks(), E = q.g.E;
        // Build CuEdge array for all E edges in visiting order (0..E-1)
        std::vector<CuEdge> h_edges(E);
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if (E > 1024)
#endif
        for (int i = 0; i < E; ++i) {
            const int d = q.order[i];
            const auto& pl = q.place[i];
            CuEdge ce{};
            ce.tip = pl.tip;
            const bool root_tip = (i == E - 1 && q.place[E].tip >= 0);
            ce.own_pos = root_tip ? -1 : q.pos[d];
            if (pl.tip < 0) {
                ce.in0 = q.pos[q.g.child[d][0]];
                ce.in1 = q.pos[q.g.child[d][1]];
            } else { ce.in0 = ce.in1 = -1; }
            if (root_tip) {
                ce.bey_tip = q.place[E].tip;
                ce.bey0 = ce.bey1 = -1;
            } else {
                ce.bey_tip = -1;
                const auto ch = q.g.child[d ^ 1];
                ce.bey0 = q.pos[ch[0]];
                ce.bey1 = q.pos[ch[1]];
            }
            for (int r = 0; r < RATES; ++r) {
                const auto a = q.branch[(size_t)r * E + i];
                ce.at[r] = {a.node, a.off};
            }
            h_edges[i] = ce;
        }
        d_edges.copy(h_edges);

        // Choose VRAM-safe block span for whole() (all 4 rates needed for posterior + down!)
        const size_t slope_pb = slopes ? (size_t)E * 2 : 0;
        const size_t joint_pb = joint ? (size_t)E * S * S : 0;
        const int span = choose_span(q, 4 * W, 0, slope_pb + joint_pb);

// All-4-rate sweep uses ignore_mask=true cleanly without touching d_mask!

        if (slopes) slopes->assign((size_t)E * RATES * 2, 0.0);
        if (joint) joint->assign((size_t)E * RATES * S * S, 0.0);
        std::vector<double> part(nb, 0.0);
        const float least = 0.0f;

        // Exact CPU accumulation structure (matches TreeEngine::whole chunking bit-for-bit!)
        (void)nw;
        const bool chunked_acc = false; // exact flat b=0..nb-1 double reduction matching CPU TreeEngine::whole() 0-ULP bit-for-bit
        const int acc_span = chunked_acc ? (nb + 127) / 128 : 1;
        std::vector<double> cur_s_sum(slopes ? slopes->size() : 0, 0.0);
        std::vector<double> cur_j_sum(joint ? joint->size() : 0, 0.0);
        int cur_acc_task = 0;

        std::vector<float> h_like, h_slope, h_joint;
        std::vector<int32_t> h_shift;
        const bool single_gpu_reduce = (slopes != nullptr && span >= nb);
        const int root_down = (slopes || joint) ? q.place[E].tip : -1;
        for (int b0 = 0; b0 < nb; b0 += span) {
            const int cur_span = std::min(span, nb - b0);
            const size_t cur_pitch = (size_t)cur_span * W;
            ensure_swept(q, b0, cur_span, 0xFu, root_down);
            d_like.reserve((size_t)RATES * cur_pitch);
            d_shift.reserve((size_t)RATES * cur_pitch);
            for (int r = 0; r < RATES; ++r) {
                const auto ctx = make_ctx(q, b0, cur_span, cache_all_rates ? r : 0, root_down);
                if (!cache_all_rates) sweep(ctx, r, true);
                launch_root_like<S>(ctx, r, h_edges[E - 1], d_like.data + (size_t)r * cur_pitch, d_shift.data + (size_t)r * cur_pitch);
            }
            h_like.resize((size_t)RATES * cur_pitch);
            h_shift.resize((size_t)RATES * cur_pitch);
            copy_to_host(h_like.data(), d_like.data, h_like.size() * sizeof(float));
            copy_to_host(h_shift.data(), d_shift.data, h_shift.size() * sizeof(int32_t));
            for (int b = 0; b < cur_span; ++b) {
                float blk_like[RATES * W];
                int32_t blk_shift[RATES * W];
                for (int r = 0; r < RATES; ++r) {
                    std::copy_n(h_like.data() + (size_t)r * cur_pitch + (size_t)b * W, W, blk_like + r * W);
                    std::copy_n(h_shift.data() + (size_t)r * cur_pitch + (size_t)b * W, W, blk_shift + r * W);
                }
                int active = 0;
                part[b0 + b] = combine_fn(q, (b0 + b) * W, blk_like, blk_shift, least, active);
            }
            if (slopes) {
                d_post.reserve((size_t)nb * RATES * W);
                copy_to_device(d_post.data + (size_t)b0 * RATES * W, q.post(b0), (size_t)cur_span * RATES * W * sizeof(float));
                d_slope.reserve((size_t)cur_span * E * 2);
                if (joint) d_joint.reserve((size_t)cur_span * E * S * S);
                if (single_gpu_reduce) {
                    d_slope_f64.reserve(slopes->size());
                    if (joint) d_joint_f64.reserve(joint->size());
                    for (int r = 0; r < RATES; ++r) {
                        const auto ctx = make_ctx(q, b0, cur_span, cache_all_rates ? r : 0, root_down);
                        if (!cache_all_rates) sweep(ctx, r, true);
                        launch_down_eval<S>(ctx, r, d_edges.data, E, d_slope.data, joint ? d_joint.data : nullptr);
                        launch_reduce_whole_f64(d_slope.data, cur_span, E, 2, r, chunked_acc ? acc_span : 0, d_slope_f64.data);
                        if (joint) launch_reduce_whole_f64(d_joint.data, cur_span, E, S * S, r, chunked_acc ? acc_span : 0, d_joint_f64.data);
                    }
                    copy_to_host(slopes->data(), d_slope_f64.data, slopes->size() * sizeof(double));
                    if (joint) copy_to_host(joint->data(), d_joint_f64.data, joint->size() * sizeof(double));
                } else {
                    h_slope.resize((size_t)RATES * cur_span * E * 2);
                    if (joint) h_joint.resize((size_t)RATES * cur_span * E * S * S);
                    for (int r = 0; r < RATES; ++r) {
                        const auto ctx = make_ctx(q, b0, cur_span, cache_all_rates ? r : 0, root_down);
                        if (!cache_all_rates) sweep(ctx, r, true);
                        launch_down_eval<S>(ctx, r, d_edges.data, E, d_slope.data, joint ? d_joint.data : nullptr);
                        copy_to_host(h_slope.data() + (size_t)r * cur_span * E * 2, d_slope.data, (size_t)cur_span * E * 2 * sizeof(float));
                        if (joint) copy_to_host(h_joint.data() + (size_t)r * cur_span * E * S * S, d_joint.data, (size_t)cur_span * E * S * S * sizeof(float));
                    }
                    for (int b = 0; b < cur_span; ++b) {
                        const int gb = b0 + b;
                        if (chunked_acc) {
                            const int t_idx = gb / acc_span;
                            if (t_idx != cur_acc_task) {
                                for (size_t k = 0; k < cur_s_sum.size(); ++k) (*slopes)[k] += cur_s_sum[k];
                                for (size_t k = 0; k < cur_j_sum.size(); ++k) (*joint)[k] += cur_j_sum[k];
                                std::fill(cur_s_sum.begin(), cur_s_sum.end(), 0.0);
                                std::fill(cur_j_sum.begin(), cur_j_sum.end(), 0.0);
                                cur_acc_task = t_idx;
                            }
                            for (int r = 0; r < RATES; ++r) {
                                const float* sp = h_slope.data() + ((size_t)r * cur_span + b) * E * 2;
                                for (int i = 0; i < E; ++i) {
                                    cur_s_sum[((size_t)i * RATES + r) * 2]     += sp[2 * i];
                                    cur_s_sum[((size_t)i * RATES + r) * 2 + 1] += sp[2 * i + 1];
                                }
                                if (joint) {
                                    const float* jp = h_joint.data() + ((size_t)r * cur_span + b) * E * S * S;
                                    for (int i = 0; i < E; ++i)
                                        for (int k = 0; k < S * S; ++k)
                                            cur_j_sum[((size_t)i * RATES + r) * S * S + k] += jp[(size_t)i * S * S + k];
                                }
                            }
                        } else {
                            for (int r = 0; r < RATES; ++r) {
                                const float* sp = h_slope.data() + ((size_t)r * cur_span + b) * E * 2;
                                for (int i = 0; i < E; ++i) {
                                    (*slopes)[((size_t)i * RATES + r) * 2]     += sp[2 * i];
                                    (*slopes)[((size_t)i * RATES + r) * 2 + 1] += sp[2 * i + 1];
                                }
                                if (joint) {
                                    const float* jp = h_joint.data() + ((size_t)r * cur_span + b) * E * S * S;
                                    for (int i = 0; i < E; ++i)
                                        for (int k = 0; k < S * S; ++k)
                                            (*joint)[((size_t)i * RATES + r) * S * S + k] += jp[(size_t)i * S * S + k];
                                }
                            }
                        }
                    }
                }
            }
        }
        if (slopes && chunked_acc && !single_gpu_reduce) {
            for (size_t k = 0; k < cur_s_sum.size(); ++k) (*slopes)[k] += cur_s_sum[k];
            for (size_t k = 0; k < cur_j_sum.size(); ++k) (*joint)[k] += cur_j_sum[k];
        }
        double ll = 0.0;
        for (double v : part) ll += v;
        return ll;
    }

    // GPU slopes_at_zero(): exact match to CPU Kernel::bare across all 4 rates (reuses 4-rate sweep cache!).
    template<class Engine>
    void run_slopes_at_zero(const Engine& q, const std::vector<int>& edges, float* row) {
        if (edges.empty()) return;
        sync_static(q);
        const int nb = q.blocks(), ne = (int)edges.size();
        std::vector<int> h_ep(ne), h_in4((size_t)ne * 4);
        for (int k = 0; k < ne; ++k) {
            const int e = edges[k];
            h_ep[k] = q.pos[2 * e];
            const auto x = q.g.child[2 * e], y = q.g.child[2 * e + 1];
            h_in4[4 * k + 0] = q.pos[x[0]]; h_in4[4 * k + 1] = q.pos[x[1]];
            h_in4[4 * k + 2] = q.pos[y[0]]; h_in4[4 * k + 3] = q.pos[y[1]];
        }
        d_bare_ep.copy(h_ep);
        d_bare_in4.copy(h_in4);
// All-4-rate sweep uses ignore_mask=true cleanly without touching d_mask!

        const int span = choose_span(q, (size_t)ne * 3 * W, 0, 0);
        std::vector<float> h_out;
        for (int b0 = 0; b0 < nb; b0 += span) {
            const int cur_span = std::min(span, nb - b0);
            const size_t cur_pitch = (size_t)cur_span * W;
            ensure_swept(q, b0, cur_span, 0xFu);
            d_site.zero((size_t)ne * 2 * cur_pitch);
            for (int r = 0; r < RATES; ++r) {
                const auto ctx = make_ctx(q, b0, cur_span, cache_all_rates ? r : 0);
                if (!cache_all_rates) sweep(ctx, r, true);
                grid_rows(ne, [&](size_t first, int count) {
                    launch_bare<S>(ctx, r, d_bare_ep.data + first, d_bare_in4.data + 4 * first,
                                   count, d_site.data + first * 2 * cur_pitch);
                });
            }
            d_bare_out.reserve((size_t)ne * cur_pitch);
            grid_rows(ne, [&](size_t first, int count) {
                launch_bare_finish(d_site.data + first * 2 * cur_pitch, (int)cur_pitch,
                                   count, d_bare_out.data + first * cur_pitch);
            });
            h_out.resize((size_t)ne * cur_pitch);
            copy_to_host(h_out.data(), d_bare_out.data, h_out.size() * sizeof(float));
            for (int k = 0; k < ne; ++k) {
                const float* bp = h_out.data() + (size_t)k * cur_pitch;
                for (int b = 0; b < cur_span; ++b) q.spread(b0 + b, bp + (size_t)b * W, row + (size_t)k * q.data.p);
            }
        }
    }

    // GPU Resampling::sum(): bit-exact sequential __fmaf_rn matching CPU add_counts (zero ODR change to struct Resampling!).
    template<class Resamp, class FloatArr>
    void run_resample_sum(Resamp& resamp, const float* x, int rows, int draws, FloatArr& y) {
        constexpr int WIDTH = Resamp::WIDTH;
        const int P = resamp.patterns;
        y.size((size_t)rows * WIDTH + 1);
        if (P == 0 || rows <= 0) {
            std::fill_n(y.get(), (size_t)std::max(rows, 0) * WIDTH, 0.0f);
            return;
        }
        d_rx.copy(x, (size_t)rows * P);
        d_ry.reserve((size_t)rows * WIDTH);
        for (int first = 0; first < P; first += resamp.window) {
            resamp.hold(first);
            const int size = std::min(resamp.window, P - first);
            if (cached_resamp_ptr != (const void*)&resamp || cached_resamp_from != first) {
                d_rplace.copy(resamp.place);
                if (!resamp.rare.empty()) d_rrare.copy(resamp.rare.data(), resamp.rare.size());
                if (!resamp.frequent.empty()) d_rfreq.copy(resamp.frequent.data(), resamp.frequent.size());
                cached_resamp_ptr = (const void*)&resamp;
                cached_resamp_from = first;
            }
            grid_rows(rows, [&](size_t row, int count) {
                launch_resample_sum(
                    d_rx.data + row * P, P, first, size, count,
                    d_rplace.data, d_rrare.data, d_rfreq.data,
                    WIDTH, draws, first > 0, d_ry.data + row * WIDTH
                );
            });
        }
        copy_to_host(y.get(), d_ry.data, (size_t)rows * WIDTH * sizeof(float));
    }
};

} // namespace device
} // namespace pathml
} // namespace cladon
