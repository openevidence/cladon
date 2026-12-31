#pragma once
// =================================================================================================
// Unified Multi-Channel Native PathML Engine (`--c20`, `--indel`, `-p` partitions, `--alphabet codon`,
// `-t` starting trees, and `-g` topological constraints) on CPU AVX-512 & 8-arch CUDA!
// ONE single `MultiChannelEngine<S>` class drives all multi-channel modes with zero duplication,
// O(N) windowed scratch (released between channel sweeps), exact clamped-boundary Newton chain rule,
// strict four-gamete NNI+SPR ConstraintSet enforcement, and full RELL `branch_supports()`.
// =================================================================================================

#include "cladon_tree_search.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace cladon::pathml {

struct IndelChannelData {
    int M_ind = 0;
    double p0 = 0.5, p1 = 0.5;
    vector<uint8_t> raw; // [N * M_ind], codes: 0=present, 1=gap, 4=missing
};

// Exact column-order-invariant unique-gap-pattern extraction (gap or not, by taxon).
// times: how often every row occurs in the alignment (null: once).
inline IndelChannelData extract_internal_indels(int N, int M, int S_dim, const uint8_t* aln, const int* times = nullptr) {
    IndelChannelData out;
    if (N < 3 || M <= 0 || !aln) return out;
    const uint8_t gap_code  = (uint8_t)S_dim;
    const int n_words = (N + 63) / 64;

    struct VecHash {
        size_t operator()(const vector<uint64_t>& v) const noexcept {
            size_t h = 14695981039346656037ULL;
            for (uint64_t x : v) { h ^= (size_t)x; h *= 1099511628211ULL; }
            return h;
        }
    };
    std::unordered_map<vector<uint64_t>, vector<uint8_t>, VecHash> uniq_gaps;
    int64_t gaps = 0, total = 0;
    vector<uint64_t> key((size_t)n_words * 2);
    vector<uint8_t> col_vec((size_t)N);

    for (int c = 0; c < M; ++c) {
        std::fill(key.begin(), key.end(), 0ULL);
        int64_t n_gap = 0, n_pres = 0;
        for (int i = 0; i < N; ++i) {
            const uint8_t v = aln[(size_t)i * (size_t)M + (size_t)c];
            if (v < (uint8_t)S_dim || (S_dim == 4 && v >= 16 && v < 32)) {
                col_vec[i] = 0u;
                n_pres += times ? times[i] : 1;
            } else if (v == gap_code) {
                col_vec[i] = 1u;
                key[(size_t)(i >> 6)] |= (1ULL << (i & 63));
                n_gap += times ? times[i] : 1;
            } else {
                col_vec[i] = 4u;
                key[(size_t)n_words + (size_t)(i >> 6)] |= (1ULL << (i & 63));
            }
        }
        // A gap in one row, or a residue in one row, is a change on one terminal branch whatever the tree.
        if (n_gap >= 2 && n_pres >= 2) {
            total += n_gap + n_pres;
            gaps += n_gap;
            uniq_gaps.emplace(key, col_vec);
        }
    }
    if (uniq_gaps.empty()) return out;

    vector<vector<uint8_t>> sorted_cols;
    sorted_cols.reserve(uniq_gaps.size());
    for (auto& kv : uniq_gaps) sorted_cols.push_back(std::move(kv.second));
    std::sort(sorted_cols.begin(), sorted_cols.end(), [](const vector<uint8_t>& a, const vector<uint8_t>& b) {
        const size_t n = std::min(a.size(), b.size());
        for (size_t i = 0; i < n; ++i) if (a[i] != b[i]) return a[i] < b[i];
        return a.size() < b.size();
    });

    out.M_ind = (int)sorted_cols.size();
    out.raw.assign((size_t)N * (size_t)out.M_ind, 4u);
    for (int j = 0; j < out.M_ind; ++j)
        for (int i = 0; i < N; ++i)
            out.raw[(size_t)i * (size_t)out.M_ind + (size_t)j] = sorted_cols[j][i];

    const double p1 = ((double)gaps + 0.5) / ((double)total + 1.0);
    out.p1 = p1;
    out.p0 = 1.0 - p1;
    return out;
}

struct MultiChannelConfig {
    bool has_c20 = false;
    const int* col_struct_cls = nullptr;
    const double* c20_pi = nullptr;
    const double* c20_ev = nullptr;
    const double* c20_U = nullptr;
    const double* c20_Uinv = nullptr;
    IndelChannelData indel;
};

struct PartitionInputDesc {
    int M = 0, S = 4;
    const uint8_t* aln = nullptr;
    int n_cand = 0;
    int fit_gtr = 0;
    const int* cand_extra = nullptr;
    const int64_t* cand_pi_off = nullptr;
    const int64_t* cand_mat_off = nullptr;
    const double* cand_pi = nullptr;
    const double* cand_ev = nullptr;
    const double* cand_U = nullptr;
    const double* cand_Uinv = nullptr;
};

template<int S>
struct MultiChannelEngine {
    static constexpr int S_DIM = S;
    static constexpr int W = TreeEngine<S>::W;
    static constexpr int M = TreeEngine<S>::M;
    static constexpr int MSG = TreeEngine<S>::MSG;
    static constexpr double LONGEST = 15.0;       // of a branch in one partition; beyond it all transitions are at equilibrium

    using Scratch = decltype(TreeEngine<S>::scratch);
    using Pass  = typename TreeEngine<S>::Pass;
    using Swap  = typename TreeEngine<S>::Interchange;
    using Move  = typename decltype(TreeEngine<S>::move)::value_type;
    using Patch = typename TreeEngine<S>::Patch;
    using Input = typename TreeEngine<S>::Input;
    using Receiver = typename TreeEngine<S>::Receiver;

    struct Chan4 {
        int part_idx = 0;
        double rate = 1.0;
        double weight_m = 1.0;
        bool fit_gtr = true;
        bool is_indel = false;
        int best_cid = 0;
        double last_ll = -INFINITY;
        std::unique_ptr<Data<4>> owned_data;
        const Data<4>* data_ptr = nullptr;
        std::unique_ptr<TreeEngine<4>> eng;
        Model<4> model;
    };
    struct Chan20 {
        int part_idx = 0;
        double rate = 1.0;
        double weight_m = 1.0;
        bool fit_gtr = false;
        int best_cid = 0;
        double last_ll = -INFINITY;
        std::unique_ptr<Data<20>> owned_data;
        const Data<20>* data_ptr = nullptr;
        std::unique_ptr<TreeEngine<20>> eng;
        Model<20> model;
    };

    const Data<S>& data;
    Scratch scratch;
    Graph g;
    vector<Swap> swap;
    vector<Move> move;
    Array<array<int, 2>> steps;
    vector<Input> input;
    vector<uint8_t> modal;
    Array<uint8_t> tips;

    bool partitioned_mode = false;
    bool has_c20 = false;
    bool has_indel = false;
    double ind_p0 = 0.5, ind_p1 = 0.5, mu_indel = 0.05;
    int indel_slot = -1; // index into ch4 when has_indel

    vector<Chan4> ch4;
    vector<Chan20> ch20;
    vector<int> combined_weights;
    int combined_p = 0, combined_m = 0;

    // Constructor A: `--c20` and/or `--indel` mode (single alignment `d`, zero duplication!)
    MultiChannelEngine(const Data<S>& d, const MultiChannelConfig& cfg)
        : data(d), partitioned_mode(false), has_c20(cfg.has_c20 && S == 20 && cfg.col_struct_cls && cfg.c20_pi) {
        if constexpr (S == 20) {
            if (has_c20) {
                vector<vector<int>> by_cls(20);
                for (int c = 0; c < d.m; ++c) by_cls[std::clamp(cfg.col_struct_cls[c], 0, 19)].push_back(c);
                for (int cls = 0; cls < 20; ++cls) {
                    if (by_cls[cls].empty()) continue;
                    Chan20 ch;
                    ch.part_idx = cls;
                    ch.owned_data = std::make_unique<Data<20>>(d.n, d.m, d.rows, by_cls[cls]);
                    ch.data_ptr = ch.owned_data.get();
                    ch.weight_m = (double)ch.data_ptr->m;
                    ch.eng = std::make_unique<TreeEngine<20>>(*ch.data_ptr);
                    CTMCEigen e; e.S = 20;
                    e.pi.assign(cfg.c20_pi + (size_t)cls * 20, cfg.c20_pi + (size_t)(cls + 1) * 20);
                    e.evals.assign(cfg.c20_ev + (size_t)cls * 20, cfg.c20_ev + (size_t)(cls + 1) * 20);
                    e.U.assign(cfg.c20_U + (size_t)cls * 400, cfg.c20_U + (size_t)(cls + 1) * 400);
                    e.Uinv.assign(cfg.c20_Uinv + (size_t)cls * 400, cfg.c20_Uinv + (size_t)(cls + 1) * 400);
                    ch.model.init_from_cladon_eigen(e, 1.0);
                    ch20.push_back(std::move(ch));
                }
            } else {
                Chan20 ch;
                ch.data_ptr = &d; ch.weight_m = (double)d.m;
                ch.eng = std::make_unique<TreeEngine<20>>(d);
                ch20.push_back(std::move(ch));
            }
        } else {
            Chan4 ch;
            ch.data_ptr = &d; ch.weight_m = (double)d.m;
            ch.eng = std::make_unique<TreeEngine<4>>(d);
            ch4.push_back(std::move(ch));
        }

        if (cfg.indel.M_ind > 0) {
            has_indel = true;
            ind_p0 = cfg.indel.p0; ind_p1 = cfg.indel.p1; mu_indel = 0.05;
            Chan4 ic;
            ic.is_indel = true;
            vector<uint8_t> copy_raw = cfg.indel.raw;
            ic.owned_data = std::make_unique<Data<4>>(d.n, std::move(copy_raw), cfg.indel.M_ind);
            ic.data_ptr = ic.owned_data.get();
            ic.weight_m = (double)ic.data_ptr->m;
            ic.eng = std::make_unique<TreeEngine<4>>(*ic.data_ptr);
            ic.model.init_binary_indel(ind_p0, ind_p1, mu_indel);
            indel_slot = (int)ch4.size();
            ch4.push_back(std::move(ic));
        }
        finalize_weights();
    }

    // Constructor B: `-p` partitioned / `--alphabet codon` / `-t` / `-g` mode (pure DNA, pure Protein, OR mixed DNA+Protein!)
    MultiChannelEngine(const Data<S>& proxy, int N, const vector<PartitionInputDesc>& parts)
        : data(proxy), partitioned_mode(true) {
        for (int p = 0; p < (int)parts.size(); ++p) {
            const auto& pd = parts[p];
            if (pd.S == 4) {
                Chan4 c;
                c.part_idx = p; c.weight_m = (double)pd.M; c.fit_gtr = (pd.fit_gtr != 0);
                c.owned_data = std::make_unique<Data<4>>(N, pd.M, pd.aln, true);
                c.data_ptr = c.owned_data.get();
                c.eng = std::make_unique<TreeEngine<4>>(*c.data_ptr);
                ch4.push_back(std::move(c));
            } else {
                Chan20 c;
                c.part_idx = p; c.weight_m = (double)pd.M;
                c.owned_data = std::make_unique<Data<20>>(N, pd.M, pd.aln, false);
                c.data_ptr = c.owned_data.get();
                c.eng = std::make_unique<TreeEngine<20>>(*c.data_ptr);
                ch20.push_back(std::move(c));
            }
        }
        finalize_weights();
    }

    void finalize_weights() {
        combined_weights.clear();
        combined_m = 0;
        for (const auto& c : ch20) {
            combined_weights.insert(combined_weights.end(), c.data_ptr->weight.begin(), c.data_ptr->weight.end());
            combined_m += c.data_ptr->m;
        }
        for (const auto& c : ch4) {
            combined_weights.insert(combined_weights.end(), c.data_ptr->weight.begin(), c.data_ptr->weight.end());
            combined_m += c.data_ptr->m;
        }
        combined_p = (int)combined_weights.size();
        modal.assign(data.p, 0);
        tips.resize(1, 0);
    }

    size_t n_channels() const { return ch20.size() + ch4.size(); }
    int total_p() const { return combined_p; }
    int total_m() const { return combined_m; }
    const vector<int>& total_weights() const { return combined_weights; }
    size_t survey_bytes() const { return !ch20.empty() ? ch20[0].eng->survey_bytes() : ch4[0].eng->survey_bytes(); }
    size_t reusable() const { return !ch20.empty() ? ch20[0].eng->reusable() : ch4[0].eng->reusable(); }
    int blocks() const { return !ch20.empty() ? ch20[0].eng->blocks() : ch4[0].eng->blocks(); }

    void allocate_tips() {
        for (auto& c : ch20) c.eng->allocate_tips();
        for (auto& c : ch4)  c.eng->allocate_tips();
    }
    void place_sites() {
        for (auto& c : ch20) c.eng->place_sites();
        for (auto& c : ch4)  c.eng->place_sites();
    }
    void release_scratch() {
        scratch.clear();
        for (auto& c : ch20) c.eng->release_scratch();
        for (auto& c : ch4)  c.eng->release_scratch();
    }
    void reset_resamp_cache() {
        for (auto& c : ch20) c.eng->reset_resamp_cache();
        for (auto& c : ch4)  c.eng->reset_resamp_cache();
    }

    static Tree scale_tree(const Tree& t, double r) {
        if (r == 1.0) return t;
        Tree s = t;
        for (auto& e : s.edges) e.length = std::min(e.length * r, LONGEST);
        return s;
    }

    template<class EType>
    void sync_sub(EType& eng, double r) {
        eng.swap.resize(swap.size());
        for (size_t i = 0; i < swap.size(); ++i) {
            eng.swap[i].e = swap[i].e; eng.swap[i].which = swap[i].which;
            for (int k = 0; k < 5; ++k)
                eng.swap[i].t[k] = (r == 1.0) ? swap[i].t[k] : (float)std::min((double)swap[i].t[k] * r, LONGEST);
        }
        eng.move.resize(move.size());
        for (size_t i = 0; i < move.size(); ++i) {
            eng.move[i].d = move[i].d; eng.move[i].z = move[i].z;
            eng.move[i].a = move[i].a; eng.move[i].b = move[i].b;
            eng.move[i].path = move[i].path; eng.move[i].len = move[i].len;
            eng.move[i].gap = (r == 1.0) ? move[i].gap : (float)std::min((double)move[i].gap * r, LONGEST);
            for (int k = 0; k < 3; ++k)
                eng.move[i].t[k] = (r == 1.0) ? move[i].t[k] : (float)std::min((double)move[i].t[k] * r, LONGEST);
        }
        eng.steps = steps;
    }

    template<int D>
    static Info<D> zero_info() {
        Info<D> z{};
        z.ll = 0.0;
        z.out = 0;
        for (int i = 0; i < D; ++i) {
            z.g[i] = 0.0;
            for (int j = 0; j <= i; ++j) z.h[i][j] = 0.0;
        }
        return z;
    }

    template<int D>
    static void add_scaled_info(Info<D>& dst, const Info<D>& src, const float* raw_t, double r) {
        dst.ll += src.ll;
        dst.out += src.out * r;                     // changes per unit of length on the shared tree
        if (r == 1.0) {
            for (int i = 0; i < D; ++i) dst.g[i] += src.g[i];
            for (int i = 0; i < D; ++i) for (int j = 0; j <= i; ++j) dst.h[i][j] += src.h[i][j];
            return;
        }
        bool free_k[D];
        for (int i = 0; i < D; ++i) {
            const double scaled = (double)raw_t[i] * r;
            free_k[i] = scaled < LONGEST;
            if (free_k[i]) dst.g[i] += src.g[i] * r;
        }
        for (int i = 0; i < D; ++i) {
            if (!free_k[i]) continue;
            for (int j = 0; j <= i; ++j) if (free_k[j]) dst.h[i][j] += src.h[i][j] * r * r;
        }
    }

    void clear() {
        swap.clear(); move.clear(); steps.clear();
        for (auto& c : ch20) c.eng->clear();
        for (auto& c : ch4)  c.eng->clear();
    }

    template<class Fn> auto list(int n, Fn&& fn) {
        auto run_l = [&](auto& eng0) {
            eng0.clear();
            auto of = eng0.list(n, std::forward<Fn>(fn));
            move.resize(eng0.move.size());
            for (size_t i = 0; i < eng0.move.size(); ++i) {
                move[i].d = eng0.move[i].d; move[i].z = eng0.move[i].z;
                move[i].a = eng0.move[i].a; move[i].b = eng0.move[i].b;
                move[i].path = eng0.move[i].path; move[i].len = eng0.move[i].len;
                move[i].gap = eng0.move[i].gap;
                std::copy_n(eng0.move[i].t, 3, move[i].t);
            }
            steps = eng0.steps;
            return of;
        };
        if constexpr (S == 20) {
            if (!ch20.empty()) return run_l(*ch20[0].eng);
            return run_l(*ch4[0].eng);
        } else {
            return run_l(*ch4[0].eng);
        }
    }

    template<class Resamp>
    void resample_sum(Resamp& resampled, const float* x_ptr, int rows, int draws, AlignedArray<float>& sum, bool full_row) {
        (void)draws;
        if (full_row) resampled.sum(x_ptr, rows, sum);
    }

    void sync_nonpart_model(const Model<S>& m) {
        if (partitioned_mode) return;
        if (has_indel && m.gap > 0.0) set_mu_indel(m.gap);
        if constexpr (S == 20) {
            if (has_c20) {
                for (auto& c : ch20) { c.model.alpha = m.alpha; c.model.rate = m.rate; }
            } else if (!ch20.empty()) {
                ch20[0].model = m;
            }
        } else {
            if (!ch4.empty() && !ch4[0].is_indel) ch4[0].model = m;
        }
    }

    void set(const Tree& t, const Model<S>& m) {
        sync_nonpart_model(m);
        for (auto& c : ch20) c.eng->set(scale_tree(t, c.rate), c.model);
        for (auto& c : ch4)  c.eng->set(scale_tree(t, c.rate), c.model);
        auto copy_in = [&](const auto& src_in) {
            input.resize(src_in.size());
            for (size_t i = 0; i < src_in.size(); ++i) {
                input[i].tip = src_in[i].tip;
                input[i].from[0] = src_in[i].from[0];
                input[i].from[1] = src_in[i].from[1];
                input[i].branch = src_in[i].branch;
            }
        };
        if (!ch20.empty()) { g = ch20[0].eng->g; copy_in(ch20[0].eng->input); }
        else if (!ch4.empty()) { g = ch4[0].eng->g; copy_in(ch4[0].eng->input); }
        else g.reset(t);
    }

    double posterior() {
        const bool multi = (n_channels() > 1);
        double tot = 0.0;
        for (auto& c : ch20) { c.last_ll = c.eng->posterior(); tot += c.last_ll; if (multi) c.eng->release_scratch(); }
        for (auto& c : ch4)  { c.last_ll = c.eng->posterior(); tot += c.last_ll; if (multi) c.eng->release_scratch(); }
        if (!partitioned_mode && !has_c20) {
            if constexpr (S == 20) modal = ch20[0].eng->modal;
            else modal = ch4[0].eng->modal;
        } else {
            modal.assign(data.p, 1);
        }
        return tot;
    }

    double eval(const Tree& t, const Model<S>& m, Stats<S>& z, bool all) {
        set(t, m);
        const int E = g.E;
        z.branch.assign(E, {});
        z.ind_branch.clear();
        z.num.fill(0.0);
        z.ll = 0.0;
        const bool multi = (n_channels() > 1);

        if (!partitioned_mode) {
            const bool do_ex = all && !has_c20 && (S == 4);
            if constexpr (S == 20) {
                for (auto& c : ch20) {
                    Stats<20> zk;
                    z.ll += c.eng->eval(t, c.model, zk, false);
                    for (int e = 0; e < E; ++e)
                        for (int r = 0; r < RATES; ++r) {
                            z.branch[e][r].num += zk.branch[e][r].num;
                            z.branch[e][r].haz += zk.branch[e][r].haz;
                        }
                    if (multi) c.eng->release_scratch();
                }
            } else {
                Stats<4> zk;
                z.ll += ch4[0].eng->eval(t, ch4[0].model, zk, do_ex);
                for (int e = 0; e < E; ++e)
                    for (int r = 0; r < RATES; ++r) {
                        z.branch[e][r].num += zk.branch[e][r].num;
                        z.branch[e][r].haz += zk.branch[e][r].haz;
                        if (do_ex) for (int s = 0; s < 4; ++s) z.branch[e][r].dwell[s] += zk.branch[e][r].dwell[s];
                    }
                if (do_ex) for (int q = 0; q < 16; ++q) z.num[q] += zk.num[q];
                if (multi) ch4[0].eng->release_scratch();
            }
            if (has_indel && indel_slot >= 0) {
                auto& ic = ch4[indel_slot];
                Stats<4> zi;
                z.ll += ic.eng->eval(t, ic.model, zi, false);
                z.ind_branch.resize(E);
                for (int e = 0; e < E; ++e) {
                    double n_sum = 0.0, h_sum = 0.0;
                    for (int r = 0; r < RATES; ++r) { n_sum += zi.branch[e][r].num; h_sum += zi.branch[e][r].haz; }
                    z.ind_branch[e] = {n_sum, h_sum};
                }
                if (multi) ic.eng->release_scratch();
            }
            return z.ll;
        }

        // Partitioned mode (`-p` / `--alphabet codon` / `-t` / `-g`):
        // expected changes and exits (which carry the length and rate of the branch in the partition already) add up over partitions. A branch
        // at its longest in a partition does not respond there.
        z.ind_branch.assign(E, {0.0, 0.0});
        auto acc_part = [&](auto& c) {
            constexpr int CS = (std::is_same_v<decltype(c.model), Model<4>>) ? 4 : 20;
            Stats<CS> zk;
            const double llk = c.eng->eval(scale_tree(t, c.rate), c.model, zk, false);
            c.last_ll = llk;
            z.ll += llk;
            for (int e = 0; e < E; ++e) {
                const double scaled = t.edges[e].length * c.rate;
                if (scaled < LONGEST) {
                    for (int r = 0; r < RATES; ++r) {
                        z.ind_branch[e].num += zk.branch[e][r].num;
                        z.ind_branch[e].haz += zk.branch[e][r].haz;
                    }
                }
            }
            if (multi) c.eng->release_scratch();
        };
        for (auto& c : ch20) acc_part(c);
        for (auto& c : ch4)  acc_part(c);
        return z.ll;
    }

    // Adds what every channel says about the listed rearrangements, in lengths of the shared tree.
    void clear_results(Pass& x) {
        x.s.assign(x.swap.size(), zero_info<5>());
        x.m.assign(x.move.size(), zero_info<3>());
        x.g.assign(x.gap.size(), zero_info<1>());
    }
    // A gap is listed by the subtree that leaves it; its length stands with the moves of that subtree.
    vector<float> gap_lengths() const {
        vector<float> length(2 * (size_t)g.E, 0.0f);
        for (const auto& q : move) length[q.d] = q.gap;
        return length;
    }
    template<class Part> void add_results(Pass& x, const Part& y, const vector<float>& gap_length, double rate) {
        for (size_t i = 0; i < x.swap.size(); ++i) add_scaled_info<5>(x.s[i], y.s[i], swap[x.swap[i]].t, rate);
        for (size_t i = 0; i < x.move.size(); ++i) add_scaled_info<3>(x.m[i], y.m[i], move[x.move[i]].t, rate);
        for (size_t i = 0; i < x.gap.size(); ++i) add_scaled_info<1>(x.g[i], y.g[i], &gap_length[x.gap[i]], rate);
    }
    template<class Part> static Part listed(const Pass& x) {
        Part y;
        y.swap = x.swap; y.move = x.move; y.gap = x.gap;
        return y;
    }

    void run(Pass& now, Pass& later) {
        clear_results(now); clear_results(later);
        const auto gap_length = gap_lengths();
        auto run_one = [&](auto& c) {
            using Part = typename std::remove_reference_t<decltype(*c.eng)>::Pass;
            sync_sub(*c.eng, c.rate);
            Part x = listed<Part>(now), y = listed<Part>(later);
            c.eng->run(x, y);
            add_results(now, x, gap_length, c.rate);
            add_results(later, y, gap_length, c.rate);
        };
        for (auto& c : ch20) run_one(c);
        for (auto& c : ch4)  run_one(c);
    }

    void run(Pass& p, bool at_zero) {
        clear_results(p);
        const auto gap_length = gap_lengths();
        auto run_one = [&](auto& c) {
            using Part = typename std::remove_reference_t<decltype(*c.eng)>::Pass;
            sync_sub(*c.eng, c.rate);
            Part x = listed<Part>(p);
            c.eng->run(x, at_zero);
            add_results(p, x, gap_length, c.rate);
        };
        for (auto& c : ch20) run_one(c);
        for (auto& c : ch4)  run_one(c);
    }

    vector<double> gains(const vector<Patch>& patches) {
        vector<double> tot(patches.size(), 0.0);
        const bool multi = (n_channels() > 1);
        auto run_g = [&](auto& c) {
            using EType = typename std::remove_reference_t<decltype(*c.eng)>;
            vector<typename EType::Patch> ps(patches.size());
            for (size_t i = 0; i < patches.size(); ++i) {
                ps[i].here = patches[i].here;
                ps[i].join.resize(patches[i].join.size());
                for (size_t j = 0; j < patches[i].join.size(); ++j) {
                    ps[i].join[j].in[0] = patches[i].join[j].in[0];
                    ps[i].join[j].in[1] = patches[i].join[j].in[1];
                    ps[i].join[j].t[0] = (c.rate == 1.0) ? patches[i].join[j].t[0] : (float)std::min((double)patches[i].join[j].t[0] * c.rate, LONGEST);
                    ps[i].join[j].t[1] = (c.rate == 1.0) ? patches[i].join[j].t[1] : (float)std::min((double)patches[i].join[j].t[1] * c.rate, LONGEST);
                }
            }
            const auto gk = c.eng->gains(ps);
            for (size_t i = 0; i < patches.size(); ++i) tot[i] += gk[i];
            if (multi) c.eng->release_scratch();
        };
        for (auto& c : ch20) run_g(c);
        for (auto& c : ch4)  run_g(c);
        return tot;
    }

    void sites(const Pass& x, float* row, int step = std::numeric_limits<int>::max(), const Receiver& emit = {}) {
        const int nrows = (int)(x.move.size() + x.swap.size());
        const bool full = (step >= combined_p);
        const bool multi = (n_channels() > 1);
        int off = 0;
        auto run_s = [&](auto& c) {
            using EType = typename std::remove_reference_t<decltype(*c.eng)>;
            sync_sub(*c.eng, c.rate);
            typename EType::Pass cx;
            cx.swap = x.swap; cx.move = x.move; cx.gap = x.gap;
            const int pk = c.data_ptr->p;
            if (full) {
                AlignedArray<float> tmp((size_t)nrows * (size_t)pk);
                c.eng->sites(cx, tmp.get(), pk);
                for (int r = 0; r < nrows; ++r)
                    std::copy_n(tmp.get() + (size_t)r * pk, pk, row + (size_t)r * step + off);
            } else {
                const int st = std::min(step, pk);
                c.eng->sites(cx, row, st, [&](int first, int width) {
                    if (emit) emit(off + first, width);
                });
            }
            if (multi) c.eng->release_scratch();
            off += pk;
        };
        for (auto& c : ch20) run_s(c);
        for (auto& c : ch4)  run_s(c);
        if (full && emit) emit(0, combined_p);      // whole rows are handed over once, when every channel has filled its part
    }

    void slopes_at_zero(const vector<int>& edges, float* row, int step = std::numeric_limits<int>::max(), const Receiver& emit = {}) {
        const int nrows = (int)edges.size();
        const bool full = (step >= combined_p);
        const bool multi = (n_channels() > 1);
        int off = 0;
        auto run_sl = [&](auto& c) {
            const int pk = c.data_ptr->p;
            const float rf = (float)c.rate;
            if (full) {
                AlignedArray<float> tmp((size_t)nrows * (size_t)pk);
                c.eng->slopes_at_zero(edges, tmp.get(), pk);
                for (int r = 0; r < nrows; ++r) {
                    float* dst = row + (size_t)r * step + off;
                    const float* src = tmp.get() + (size_t)r * pk;
                    if (rf == 1.0f) std::copy_n(src, pk, dst);
                    else for (int j = 0; j < pk; ++j) dst[j] = src[j] * rf;
                }
            } else {
                const int st = std::min(step, pk);
                c.eng->slopes_at_zero(edges, row, st, [&](int first, int width) {
                    if (rf != 1.0f) {
                        for (int r = 0; r < nrows; ++r) {
                            float* dst = row + (size_t)r * width;
                            for (int j = 0; j < width; ++j) dst[j] *= rf;
                        }
                    }
                    if (emit) emit(off + first, width);
                });
            }
            if (multi) c.eng->release_scratch();
            off += pk;
        };
        for (auto& c : ch20) run_sl(c);
        for (auto& c : ch4)  run_sl(c);
        if (full && emit) emit(0, combined_p);
    }

    double exact_log_likelihood(const Tree& t) {
        double tot = 0.0;
        for (auto& c : ch20) { c.last_ll = log_likelihood<20>(*c.data_ptr, scale_tree(t, c.rate), c.model); tot += c.last_ll; }
        for (auto& c : ch4)  { c.last_ll = log_likelihood<4>(*c.data_ptr, scale_tree(t, c.rate), c.model);  tot += c.last_ll; }
        return tot;
    }

    void set_mu_indel(double mu) {
        if (!has_indel || indel_slot < 0) return;
        mu_indel = mu;
        ch4[indel_slot].model.init_binary_indel(ind_p0, ind_p1, mu);
    }
    // Rate at which gaps come and go relative to substitutions on a given tree, by golden section between a thousandth and a hundred, both
    // far from anything alignments show. 0 without a gap channel.
    double fit_gap_rate(const Tree& t) {
        if (!has_indel) return 0.0;
        auto& ic = ch4[indel_slot];
        auto value = [&](double log_rate) {
            set_mu_indel(std::exp(log_rate));
            ic.eng->set(t, ic.model);
            return ic.eng->posterior();
        };
        double lo = std::log(1e-3), hi = std::log(1e2);
        constexpr double GOLDEN = 0.6180339887498949;
        double a = hi - GOLDEN * (hi - lo), b = lo + GOLDEN * (hi - lo), fa = value(a), fb = value(b);
        while (a < b && std::abs(fa - fb) > single_resolution(fa)) {
            if (fa > fb) { hi = b; b = a; fb = fa; a = hi - GOLDEN * (hi - lo); fa = value(a); }
            else         { lo = a; a = b; fa = fb; b = lo + GOLDEN * (hi - lo); fb = value(b); }
        }
        set_mu_indel(std::exp(fa > fb ? a : b));
        ic.eng->release_scratch();
        return mu_indel;
    }

    // Model of every partition, then its rate, on the shared tree. Rates are relative to a mean of one; the tree takes up the factor, so the
    // likelihood of every partition stays as fitted.
    void optimize_partition_models(Tree& t, double tol) {
        auto opt_one = [&](auto& c) {
            constexpr int CS = (std::is_same_v<decltype(c.model), Model<4>>) ? 4 : 20;
            Tree ts = scale_tree(t, c.rate);
            const bool do_ex = (CS == 4) && c.fit_gtr;
            Model<CS> m_try = c.model;
            const double ll_before = log_likelihood<CS>(*c.data_ptr, ts, c.model);
            fit_parameters<CS>(
                [&](const Tree& a, const Model<CS>& b, Stats<CS>& z) { return c.eng->eval(a, b, z, do_ex); },
                ts, m_try, std::max(1e-3, tol), do_ex, min_branch_len(c.data_ptr->m)
            );
            const double ll_after = log_likelihood<CS>(*c.data_ptr, scale_tree(t, c.rate), m_try);
            if (ll_after > ll_before) { c.model = m_try; c.last_ll = ll_after; }
            else c.last_ll = ll_before;
            c.eng->release_scratch();
        };
        for (auto& c : ch20) opt_one(c);
        for (auto& c : ch4)  opt_one(c);

        if (n_channels() >= 2) {
            auto opt_rate = [&](auto& c) {
                constexpr int CS = (std::is_same_v<decltype(c.model), Model<4>>) ? 4 : 20;
                double lo = std::log(0.05), hi = std::log(20.0);
                constexpr double gr = 0.3819660112501051;
                double x1 = lo + gr * (hi - lo), x2 = hi - gr * (hi - lo);
                auto eval_r = [&](double lr) { return log_likelihood<CS>(*c.data_ptr, scale_tree(t, std::exp(lr)), c.model); };
                double f1 = eval_r(x1), f2 = eval_r(x2);
                while (x1 < x2 && std::abs(f1 - f2) > resolution(f1)) {
                    if (f1 < f2) { lo = x1; x1 = x2; f1 = f2; x2 = hi - gr * (hi - lo); f2 = eval_r(x2); }
                    else         { hi = x2; x2 = x1; f2 = f1; x1 = lo + gr * (hi - lo); f1 = eval_r(x1); }
                }
                const double r = std::exp(f1 > f2 ? x1 : x2);
                if (std::max(f1, f2) > c.last_ll) c.rate = r;
            };
            for (auto& c : ch20) opt_rate(c);
            for (auto& c : ch4)  opt_rate(c);
            double wsum = 0.0, wrsum = 0.0;
            for (const auto& c : ch20) { wsum += c.weight_m; wrsum += c.weight_m * c.rate; }
            for (const auto& c : ch4)  { wsum += c.weight_m; wrsum += c.weight_m * c.rate; }
            const double mean_r = (wsum > 0.0 && wrsum > 0.0) ? (wrsum / wsum) : 1.0;
            for (auto& c : ch20) c.rate /= mean_r;
            for (auto& c : ch4)  c.rate /= mean_r;
            for (auto& e : t.edges) e.length *= mean_r;
        }
    }
};

template<int S>
inline InferredTree infer_multichannel_ml_tree(
    int N, int M, const uint8_t* aln,
    int n_cand, const int* cand_extra,
    const double* cand_pi, const double* cand_ev, const double* cand_U, const double* cand_Uinv,
    const MultiChannelConfig& cfg, const vector<int>& of = {}
) {
    const Data<S> data(N, M, aln, true);
    auto owner = std::make_unique<TreeSearch<S, MultiChannelEngine<S>>>(data, cfg);
    auto& search = *owner;
    InferredTree out;
    out.tree = search.start();

    Model<S> model;
    if (cfg.has_c20 && S == 20) {
        out.model = 0;
        model.alpha = 1.0;
        model.rate = gamma_categories(1.0);
        CTMCEigen e; e.S = S;
        e.pi.assign(cand_pi, cand_pi + S); e.evals.assign(cand_ev, cand_ev + S);
        e.U.assign(cand_U, cand_U + (size_t)S * S); e.Uinv.assign(cand_Uinv, cand_Uinv + (size_t)S * S);
        model.init_from_cladon_eigen(e, 1.0);
    } else {
        auto make_cand = [&](int k) {
            CTMCEigen e; e.S = S;
            e.pi.assign(cand_pi + (size_t)k * S, cand_pi + (size_t)(k + 1) * S);
            e.evals.assign(cand_ev + (size_t)k * S, cand_ev + (size_t)(k + 1) * S);
            e.U.assign(cand_U + (size_t)k * S * S, cand_U + (size_t)(k + 1) * S * S);
            e.Uinv.assign(cand_Uinv + (size_t)k * S * S, cand_Uinv + (size_t)(k + 1) * S * S);
            Model<S> m; m.init_from_cladon_eigen(e, 1.0); return m;
        };
        double best_bic = INFINITY;
        for (int k = 0; k < n_cand; ++k) {
            const Model<S> m_k = make_cand(k);
            const double ll_k = log_likelihood<S>(data, out.tree, m_k);
            const double bic_k = -2.0 * ll_k + (double)cand_extra[k] * std::log(std::max(1.0, (double)M));
            if (bic_k < best_bic) { best_bic = bic_k; out.model = k; model = m_k; }
        }
    }

    // The gap rate comes first: started from a guess, branch lengths would bend to it. From then on it is fitted together with them.
    model.gap = search.engine.fit_gap_rate(out.tree);
    search.fit(out.tree, model, -TENTH, !cfg.has_c20);
    search.run(out.tree, model);

    out.interchanges = search.interchanges;
    out.regrafts = search.regrafts;
    search.engine.set(out.tree, model);
    out.ll = search.engine.exact_log_likelihood(out.tree);
    out.alpha = model.alpha;
    out.mu_indel = search.engine.has_indel ? search.engine.mu_indel : 0.0;
    out.used_c20 = search.engine.has_c20 ? 1 : 0;
    out.used_indel = search.engine.has_indel ? 1 : 0;

    if (of.empty()) {
        add_supports<S>(search, out.tree, model, out.ll);
        return out;
    }
    MultiChannelConfig more = cfg;
    const int M_ind = cfg.indel.M_ind;
    for (int u : of) for (int j = 0; j < M_ind; ++j) more.indel.raw.push_back(cfg.indel.raw[(size_t)u * M_ind + j]);
    owner.reset();
    const Data<S> all(N + (int)of.size(), M, aln, true);
    TreeSearch<S, MultiChannelEngine<S>> with(all, more);
    add_supports_with_copies<S>(with, out.tree, model, out.ll, of);
    return out;
}

struct PartitionedMLOutcome {
    Tree tree;
    double ll = -INFINITY;
    double alpha = 1.0;
    int interchanges = 0;
    int regrafts = 0;
    vector<double> part_stats; // [4 * n_parts]: rate, alpha, ll, best_cid
    vector<uint8_t> protected_edges;
};

template<int S>
inline PartitionedMLOutcome infer_partitioned_ml_tree_impl(
    int N,
    const vector<PartitionInputDesc>& parts,
    const uint8_t* concat_aln, int concat_M,
    const Tree* init_tree,
    const ConstraintSet* constr,
    bool do_supports
) {
    Data<S> proxy_data(N, concat_M, concat_aln, S == 4);
    TreeSearch<S, MultiChannelEngine<S>> search(proxy_data, N, parts);
    auto& eng = search.engine;
    search.constraints = constr;

    Tree t = (init_tree != nullptr) ? *init_tree : search.start();

    auto init_chan = [&](auto& c) {
        const auto& pd = parts[c.part_idx];
        constexpr int CS = (std::is_same_v<decltype(c.model), Model<4>>) ? 4 : 20;
        auto load_cand = [&](int lc) {
            CTMCEigen e; e.S = CS;
            const int64_t poff = pd.cand_pi_off[lc], moff = pd.cand_mat_off[lc];
            e.pi.assign(pd.cand_pi + poff, pd.cand_pi + poff + CS);
            e.evals.assign(pd.cand_ev + poff, pd.cand_ev + poff + CS);
            e.U.assign(pd.cand_U + moff, pd.cand_U + moff + (size_t)CS * CS);
            e.Uinv.assign(pd.cand_Uinv + moff, pd.cand_Uinv + moff + (size_t)CS * CS);
            Model<CS> m; m.init_from_cladon_eigen(e, 1.0); return m;
        };
        int best_c = 0;
        if (pd.n_cand <= 1) {
            c.model = load_cand(0);
        } else {
            double best_bic = 1e300;
            for (int lc = 0; lc < pd.n_cand; ++lc) {
                Model<CS> m_try = load_cand(lc);
                const double llp = log_likelihood<CS>(*c.data_ptr, t, m_try);
                const double bic = -2.0 * llp + (double)pd.cand_extra[lc] * std::log(std::max(1.0, (double)pd.M));
                if (bic < best_bic) { best_bic = bic; best_c = lc; c.model = m_try; }
            }
        }
        c.best_cid = best_c;
    };
    for (auto& c : eng.ch20) init_chan(c);
    for (auto& c : eng.ch4)  init_chan(c);

    // Ensure dummy_m is always valid (even on pure-DNA inside S=20 or pure-Protein!)
    Model<S> dummy_m;
    if constexpr (S == 4) {
        if (!eng.ch4.empty()) dummy_m = eng.ch4[0].model;
    } else {
        if (!eng.ch20.empty()) dummy_m = eng.ch20[0].model;
        else {
            dummy_m.pi.fill(1.0 / (double)S);
            dummy_m.R.fill(1.0);
            for (int i = 0; i < S; ++i) dummy_m.R[i * S + i] = 0.0;
            dummy_m.alpha = 1.0;
            dummy_m.rebuild();
        }
    }

    const double ll0 = eng.exact_log_likelihood(t);
    search.fit(t, dummy_m, single_resolution(ll0), false);
    eng.optimize_partition_models(t, single_resolution(ll0));
    search.run(t, dummy_m);
    eng.optimize_partition_models(t, single_resolution(eng.exact_log_likelihood(t)));
    search.fit(t, dummy_m, single_resolution(eng.exact_log_likelihood(t)), false);

    PartitionedMLOutcome out;
    out.tree = std::move(t);
    out.interchanges = search.interchanges;
    out.regrafts = search.regrafts;
    eng.set(out.tree, dummy_m);
    out.ll = eng.exact_log_likelihood(out.tree);

    out.part_stats.assign((size_t)parts.size() * 4, 0.0);
    double wsum = 0.0, asum = 0.0;
    for (const auto& c : eng.ch20) {
        const size_t o = (size_t)c.part_idx * 4;
        out.part_stats[o + 0] = c.rate; out.part_stats[o + 1] = c.model.alpha;
        out.part_stats[o + 2] = c.last_ll; out.part_stats[o + 3] = (double)c.best_cid;
        wsum += c.weight_m; asum += c.weight_m * c.model.alpha;
    }
    for (const auto& c : eng.ch4) {
        const size_t o = (size_t)c.part_idx * 4;
        out.part_stats[o + 0] = c.rate; out.part_stats[o + 1] = c.model.alpha;
        out.part_stats[o + 2] = c.last_ll; out.part_stats[o + 3] = (double)c.best_cid;
        wsum += c.weight_m; asum += c.weight_m * c.model.alpha;
    }
    out.alpha = (wsum > 0.0) ? (asum / wsum) : 1.0;
    if (do_supports) add_supports<S>(search, out.tree, dummy_m, out.ll);
    if (constr && constr->active()) out.protected_edges = constr->protected_edges(out.tree);
    return out;
}

} // namespace cladon::pathml
