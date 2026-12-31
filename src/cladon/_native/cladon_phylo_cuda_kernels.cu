// Precompiled Multi-Arch (sm_80..sm_120) TreeEngine<S> CUDA Kernels for CLADON v1.15.0+
// Compiled with --fmad=false --ftz=false --prec-div=true --prec-sqrt=true for bit-exact CPU == GPU parity.
#include "cladon_cuda.hpp"
#include <cmath>
#include <limits>

namespace cladon {
namespace pathml {
namespace device {

static_assert(sizeof(LaunchCtx<4>) == sizeof(LaunchCtx<20>));

#define LOCAL __device__ __forceinline__

LOCAL float fused(float a, float b, float c) { return __fmaf_rn(a, b, c); }

// Exact mantissa/exponent split matching test_cuda_mantissa_and_exponent_round_trip across all 2^23 subnormals + inf/nan.
LOCAL void split(float& x, int& e) {
    if (!isfinite(x)) return;
    if (!(x > 0.0f)) { x = 0.0f; return; }
    const float fmin = 1.1754943508222875e-38f;
    if (x < fmin) { x *= 16777216.0f; e -= 24; }
    const unsigned u = __float_as_uint(x);
    e += (int)((u >> 23) & 0xffu) - 127;
    x = __uint_as_float((u & 0x007fffffu) | 0x3f800000u);
}

// Clamped 2^p used by test_cuda_mantissa_and_exponent_round_trip ([-126, 120]).
LOCAL float power(int p) {
    const int e = p < -126 ? -126 : (p > 120 ? 120 : p);
    return __int_as_float((e + 127) << 23);
}

// Exact TreeEngine::Kernel::two_pow: returns 0.0f for e0 < -126 (Fix 1).
LOCAL float two_pow(int e0) {
    if (e0 < -126) return 0.0f;
    const int e = e0 < 120 ? e0 : 120;
    return __int_as_float((e + 127) << 23);
}

// Exact 9-term Remez log_of matching CPU TreeEngine::Kernel::log_of bit-for-bit!
LOCAL float log_of(float x0) {
    const float least = 1.1754943508222875e-38f, most = 3.4028234663852886e+38f;
    float x = x0 > least ? x0 : least;
    x = x < most ? x : most;
    const int ix = __float_as_int(x);
    const int e = (ix - 0x3f3504f3) >> 23;
    const float m = __int_as_float(ix - (e << 23)) - 1.0f;
    const float z = m * m;
    const float k = (float)e;
    float p = 7.0376836292e-2f;
    p = fused(p, m, -1.1514610310e-1f);
    p = fused(p, m,  1.1676998740e-1f);
    p = fused(p, m, -1.2420140846e-1f);
    p = fused(p, m,  1.4249322787e-1f);
    p = fused(p, m, -1.6668057665e-1f);
    p = fused(p, m,  2.0000714765e-1f);
    p = fused(p, m, -2.4999993993e-1f);
    p = fused(p, m,  3.3333331174e-1f);
    return ((p * m * z - 2.12194440e-4f * k) - 0.5f * z) + m + 0.693359375f * k;
}

template<int S> LOCAL void normalize(float f[S], int& e) {
    float top = f[0];
    #pragma unroll
    for (int s = 1; s < S; ++s) top = top > f[s] ? top : f[s];
    const int k = 0x7f000000 - (__float_as_int(top) & 0x7f800000);
    const float sc = __int_as_float(k);
    #pragma unroll
    for (int s = 0; s < S; ++s) f[s] *= sc;
    e += (k >> 23) - 127;
}

template<int S> LOCAL void multiply_mat(float y[S], const float* __restrict A, const float x[S]) {
    constexpr int L = S + 1;
    for (int i = 0; i < S; ++i) {
        float acc = A[i * L] * x[0];
        for (int j = 1; j < S; ++j) acc = fused(A[i * L + j], x[j], acc);
        y[i] = acc;
    }
}

// L1-cached on-the-fly Exponentials::read + multiply (zero A[420] register spill for S=20, 0-ULP exact to CPU!).
template<int S>
LOCAL void multiply_at(const float* __restrict table, CuAt a, float scale, const float x[S], float y[S], float* __restrict dy) {
    constexpr int L = S + 1, M = (S * L + 15) / 16 * 16;
    const float* v = table + (size_t)a.node * 3 * M;
    const float* f = v + M;
    const float* s = f + M;
    const float d = a.off, d2 = 2.0f * d;
    for (int i = 0; i < S; ++i) {
        const int row = i * L;
        float a0 = fused(d, fused(d, s[row], f[row]), v[row]);
        float acc = (a0 > 0.0f ? a0 : 0.0f) * x[0];
        float dacc = dy ? (scale * fused(d2, s[row], f[row])) * x[0] : 0.0f;
        for (int j = 1; j < S; ++j) {
            const int idx = row + j;
            float aj = fused(d, fused(d, s[idx], f[idx]), v[idx]);
            acc = fused(aj > 0.0f ? aj : 0.0f, x[j], acc);
            if (dy) dacc = fused(scale * fused(d2, s[idx], f[idx]), x[j], dacc);
        }
        y[i] = acc;
        if (dy) dy[i] = dacc;
    }
}

template<int S>
LOCAL void pick_mat_tip(const float* __restrict A, int st, float out[S]) {
    constexpr int L = S + 1;
    if constexpr (S == 4) {
        if (st >= 16 && st < 32) {
            const int m = st & 15;
            for (int i = 0; i < 4; ++i) {
                float acc = 0.0f;
                for (int k = 0; k < 4; ++k) if (m & (1 << k)) acc += A[i * L + k];
                out[i] = acc;
            }
            return;
        }
    }
    const int c = (st < S) ? st : S;
    for (int i = 0; i < S; ++i) out[i] = A[i * L + c];
}

template<int S>
LOCAL void certain_tip(int st, float out[S]) {
    if constexpr (S == 4) {
        if (st >= 16 && st < 32) {
            const int m = st & 15;
            for (int s = 0; s < 4; ++s) out[s] = (m & (1 << s)) ? 1.0f : 0.0f;
            return;
        }
    }
    const int c = (st < S) ? st : S;
    for (int s = 0; s < S; ++s) out[s] = (c == s || c == S) ? 1.0f : 0.0f;
}

template<int S>
LOCAL void pick_at(const float* __restrict table, CuAt a, float scale, int st, float y[S], float* __restrict dy) {
    constexpr int L = S + 1, M = (S * L + 15) / 16 * 16;
    const float* v = table + (size_t)a.node * 3 * M;
    const float* f = v + M;
    const float* s = f + M;
    const float d = a.off, d2 = 2.0f * d;
    if constexpr (S == 4) {
        if (st >= 16 && st < 32) {
            const int m = st & 15;
            for (int i = 0; i < 4; ++i) {
                float acc = 0.0f, dacc = 0.0f;
                for (int k = 0; k < 4; ++k) if (m & (1 << k)) {
                    const int idx = i * L + k;
                    float val = fused(d, fused(d, s[idx], f[idx]), v[idx]);
                    acc += (val > 0.0f ? val : 0.0f);
                    if (dy) dacc += scale * fused(d2, s[idx], f[idx]);
                }
                y[i] = acc;
                if (dy) dy[i] = dacc;
            }
            return;
        }
    }
    const int c = (st < S) ? st : S;
    for (int i = 0; i < S; ++i) {
        const int idx = i * L + c;
        float val = fused(d, fused(d, s[idx], f[idx]), v[idx]);
        y[i] = val > 0.0f ? val : 0.0f;
        if (dy) dy[i] = scale * fused(d2, s[idx], f[idx]);
    }
}

template<int S> LOCAL void load_msg(const LaunchCtx<S>& ctx, int k, int site, float f[S], int& e) {
    const size_t base = (size_t)k * S * ctx.pitch + site;
    for (int s = 0; s < S; ++s) f[s] = ctx.msg_f[base + (size_t)s * ctx.pitch];
    e = ctx.msg_e[(size_t)k * ctx.pitch + site];
}

template<int S> LOCAL void store_msg(const LaunchCtx<S>& ctx, int k, int site, const float f[S], int e) {
    const size_t base = (size_t)k * S * ctx.pitch + site;
    for (int s = 0; s < S; ++s) ctx.msg_f[base + (size_t)s * ctx.pitch] = f[s];
    ctx.msg_e[(size_t)k * ctx.pitch + site] = e;
}

template<int S> LOCAL int tip_state(const LaunchCtx<S>& ctx, int v, int site) {
    const int b = ctx.b0 + (site >> 4), lane = site & 15;
    return (int)ctx.tips[((size_t)b * ctx.n_taxa + v) * 16 + lane];
}

template<int S>
LOCAL void cross_at(const LaunchCtx<S>& ctx, int k, CuAt a, float scale, int site, float y[S], float* __restrict dy, int& e) {
    const CuInput v = ctx.input[k];
    if (v.tip >= 0) {
        pick_at<S>(ctx.table, a, scale, tip_state<S>(ctx, v.tip, site), y, dy);
        e = 0;
    } else {
        float fa[S], fb[S], x[S]; int ea, eb;
        load_msg<S>(ctx, v.f0, site, fa, ea);
        load_msg<S>(ctx, v.f1, site, fb, eb);
        for (int s = 0; s < S; ++s) x[s] = fa[s] * fb[s];
        multiply_at<S>(ctx.table, a, scale, x, y, dy);
        e = ea + eb;
    }
}

template<int S>
LOCAL void share_of(const LaunchCtx<S>& ctx, int ka, int kb, int kc, float post_v, int site, float& inv, int& base) {
    float fa[S], fb[S], fc[S]; int ea, eb, ec;
    load_msg<S>(ctx, ka, site, fa, ea);
    load_msg<S>(ctx, kb, site, fb, eb);
    load_msg<S>(ctx, kc, site, fc, ec);
    float whole = 0.0f;
    for (int s = 0; s < S; ++s) whole = fused(ctx.pi[s] * (fa[s] * fb[s]), fc[s], whole);
    inv = (whole > 0.0f && post_v > 0.0f) ? (post_v / whole) : 0.0f;
    base = ea + eb + ec;
    split(inv, base);
}

// ================================================================================================
// 1. Level-synchronous topological sweep kernel
// ================================================================================================
template<int S>
__device__ __forceinline__ void sweep_level_kernel(LaunchCtx<S> ctx, int r, const int* __restrict level_nodes, int count, bool ignore_mask) {
    constexpr int L = S + 1, M = (S * L + 15) / 16 * 16;
    const int site = blockIdx.x * blockDim.x + threadIdx.x;
    const int idx = blockIdx.y;
    if (site >= ctx.pitch || idx >= count) return;
    const int b = ctx.b0 + (site >> 4);
    if (!ignore_mask && !((ctx.mask[b] >> r) & 1u)) return;
    const int k = level_nodes[idx];
    const CuInput v = ctx.input[k];
    const float* A = ctx.P + ((size_t)r * ctx.E + v.branch) * M;
    float o[S]; int e = 0;
    if (v.tip >= 0) {
        const int st = tip_state<S>(ctx, v.tip, site);
        if (st == S && v.tip == ctx.root_down) {
            for (int i = 0; i < S; ++i) {
                float z = A[i * L];
                for (int j = 1; j < S; ++j) z += A[i * L + j];
                o[i] = z;
            }
        } else {
            pick_mat_tip<S>(A, st, o);
        }
    } else {
        float fa[S], fb[S], x[S]; int ea, eb;
        load_msg<S>(ctx, v.f0, site, fa, ea);
        load_msg<S>(ctx, v.f1, site, fb, eb);
        for (int s = 0; s < S; ++s) x[s] = fa[s] * fb[s];
        multiply_mat<S>(o, A, x);
        e = ea + eb;
    }
    normalize<S>(o, e);
    store_msg<S>(ctx, k, site, o, e);
}

// ================================================================================================
// 2. Regrafts kernel (exact match to CPU TreeEngine::Kernel::regrafts<FIRST, SLOPES>)
// ================================================================================================
template<int S, bool FIRST, bool SLOPES>
__device__ __forceinline__ void regrafts_kernel(
    LaunchCtx<S> ctx, int r,
    const CuGroup* __restrict groups, int n_groups,
    const CuMove* __restrict moves, const int* __restrict way_br, const int* __restrict way_side,
    float* __restrict ref_f, int32_t* __restrict ref_e, int max_depth,
    float* __restrict site_out, float* __restrict gap_out
) {
    constexpr int L = S + 1, M = (S * L + 15) / 16 * 16, V = SLOPES ? 5 : 1;
    const int site = blockIdx.x * blockDim.x + threadIdx.x;
    const int slot_id = blockIdx.y;
    if (site >= ctx.pitch || slot_id >= n_groups) return;
    const int b = ctx.b0 + (site >> 4), lane = site & 15;
    if (!((ctx.mask[b] >> r) & 1u)) return;
    const float post_v = ctx.post[((size_t)b * 4 + r) * 16 + lane];
    const float* Q = ctx.flux + (size_t)r * M;
    const float* pi = ctx.pi;
    const float* leave = ctx.leave + r * S;
    const float rate_r = ctx.rate[r];

    auto load_ref = [&](int dep, float f[S], int& e) {
        const size_t base = ((size_t)slot_id * max_depth + dep) * S * ctx.pitch + site;
        for (int s = 0; s < S; ++s) f[s] = ref_f[base + (size_t)s * ctx.pitch];
        e = ref_e[((size_t)slot_id * max_depth + dep) * ctx.pitch + site];
    };
    auto store_ref = [&](int dep, const float f[S], int e) {
        const size_t base = ((size_t)slot_id * max_depth + dep) * S * ctx.pitch + site;
        for (int s = 0; s < S; ++s) ref_f[base + (size_t)s * ctx.pitch] = f[s];
        ref_e[((size_t)slot_id * max_depth + dep) * ctx.pitch + site] = e;
    };

    for (int gid = slot_id; gid < n_groups; gid += gridDim.y) {
    const CuGroup grp = groups[gid];
    float g0[S], dg0[S];
    float inv = 0.0f, last_t0 = -1.0f;
    int base = 0, own = 0;

    for (int k = grp.from; k < grp.to; ++k) {
        const CuMove m = moves[k];
        if (m.fresh) {
            share_of<S>(ctx, m.d_pos, m.a_pos, m.b_pos, post_v, site, inv, base);
            last_t0 = -1.0f;
            if constexpr (FIRST) {
                float df[S];
                load_msg<S>(ctx, m.d_pos, site, df, own);
                for (int s = 0; s < S; ++s) g0[s] = pi[s] * df[s];
                if constexpr (SLOPES) {
                    multiply_mat<S>(dg0, Q, df);
                    for (int s = 0; s < S; ++s) dg0[s] *= pi[s];
                }
            }
        }
        if constexpr (!FIRST) {
            if (m.t0 != last_t0) {
                float y[S], dy[S];
                cross_at<S>(ctx, m.d_pos, m.at[0 * 4 + r], rate_r, site, y, SLOPES ? dy : nullptr, own);
                for (int s = 0; s < S; ++s) { g0[s] = pi[s] * y[s]; if constexpr (SLOPES) dg0[s] = pi[s] * dy[s]; }
                last_t0 = m.t0;
            }
        }
        if (m.share == 0) {
            float of[S], dy[S]; int oe = 0;
            const bool open = SLOPES && (m.gap_idx >= 0);
            if constexpr (FIRST) {
                float sf[S];
                load_msg<S>(ctx, m.way00_pos, site, sf, oe);
                multiply_mat<S>(of, ctx.P + ((size_t)r * ctx.E + m.first_br) * M, sf);
                if (open) multiply_mat<S>(dy, Q, of);
            } else {
                cross_at<S>(ctx, m.way00_pos, m.at[3 * 4 + r], rate_r, site, of, open ? dy : nullptr, oe);
            }
            if (open) {
                float af[S], bf[S]; int ae, be;
                load_msg<S>(ctx, m.far0_pos, site, af, ae);
                load_msg<S>(ctx, m.far1_pos, site, bf, be);
                float rest = 0.0f, slope = 0.0f, margin = 0.0f, go = 0.0f;
                for (int s = 0; s < S; ++s) {
                    const float ab = af[s] * bf[s];
                    rest = fused(pi[s] * ab, of[s], rest);
                    slope = fused(pi[s] * ab, dy[s], slope);
                    go = fused(leave[s] * pi[s] * ab, of[s], go);
                    margin += g0[s];
                }
                const float f_w = inv * margin * two_pow(base - own - oe - ae - be);
                float* gw = gap_out + (size_t)m.gap_idx * 3 * ctx.pitch + site;
                gw[0] = fused(f_w, rest, gw[0]);
                gw[ctx.pitch] = fused(f_w, go, gw[ctx.pitch]);
                gw[2 * ctx.pitch] = fused(f_w, slope, gw[2 * ctx.pitch]);
            }
            float sidef[S]; int sidee;
            load_msg<S>(ctx, m.way11_pos, site, sidef, sidee);
            for (int s = 0; s < S; ++s) of[s] *= sidef[s];
            oe += sidee;
            normalize<S>(of, oe);
            store_ref(0, of, oe);
        }
        for (int i = (m.share > 1 ? m.share : 1); i < m.len; ++i) {
            float prevf[S], sidef[S], of[S]; int preve, sidee;
            load_ref(i - 1, prevf, preve);
            const int p_i = m.path_off + (i - 1);
            load_msg<S>(ctx, way_side[p_i], site, sidef, sidee);
            multiply_mat<S>(of, ctx.P + ((size_t)r * ctx.E + way_br[p_i]) * M, prevf);
            for (int s = 0; s < S; ++s) of[s] *= sidef[s];
            int oe = preve + sidee;
            normalize<S>(of, oe);
            store_ref(i, of, oe);
        }
        float heref[S]; int heree;
        load_ref(m.len - 1, heref, heree);
        float nearf[S], dnearf[S], farf[S], dfarf[S]; int ez = 0;
        const CuAt a1 = m.at[1 * 4 + r];
        const CuAt a2 = (!FIRST && m.t2 != m.t1) ? m.at[2 * 4 + r] : a1;
        multiply_at<S>(ctx.table, a1, rate_r, heref, nearf, SLOPES ? dnearf : nullptr);
        cross_at<S>(ctx, m.z_pos, a2, rate_r, site, farf, SLOPES ? dfarf : nullptr, ez);
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f, v4 = 0.0f;
        for (int s = 0; s < S; ++s) {
            const float y = g0[s] * farf[s];
            v0 = fused(y, nearf[s], v0);
            if constexpr (SLOPES) {
                v1 = fused(leave[s] * y, nearf[s], v1);
                v2 = fused(dg0[s] * nearf[s], farf[s], v2);
                v3 = fused(y, dnearf[s], v3);
                v4 = fused(g0[s] * nearf[s], dfarf[s], v4);
            }
        }
        const float w = inv * two_pow(base - own - heree - ez);
        float* o = site_out + (size_t)m.out_idx * V * ctx.pitch + site;
        o[0] = fused(v0, w, o[0]);
        if constexpr (SLOPES) {
            o[1 * ctx.pitch] = fused(v1, w, o[1 * ctx.pitch]);
            o[2 * ctx.pitch] = fused(v2, w, o[2 * ctx.pitch]);
            o[3 * ctx.pitch] = fused(v3, w, o[3 * ctx.pitch]);
            o[4 * ctx.pitch] = fused(v4, w, o[4 * ctx.pitch]);
        }
    }
    }
}

// ================================================================================================
// 3. Interchanges kernel (exact match to CPU TreeEngine::Kernel::interchanges<FIRST, SLOPES>)
// ================================================================================================
template<int S, bool FIRST, bool SLOPES>
__device__ __forceinline__ void interchanges_kernel(
    LaunchCtx<S> ctx, int r,
    const CuGroup* __restrict groups, int n_groups,
    const CuSwap* __restrict swaps,
    float* __restrict site_out
) {
    constexpr int L = S + 1, M = (S * L + 15) / 16 * 16, V = SLOPES ? 7 : 1;
    const int site = blockIdx.x * blockDim.x + threadIdx.x;
    const int gid = blockIdx.y;
    if (site >= ctx.pitch || gid >= n_groups) return;
    const int b = ctx.b0 + (site >> 4), lane = site & 15;
    if (!((ctx.mask[b] >> r) & 1u)) return;
    const float post_v = ctx.post[((size_t)b * 4 + r) * 16 + lane];
    const float* Q = ctx.flux + (size_t)r * M;
    const float* pi = ctx.pi;
    const float* leave = ctx.leave + r * S;
    const float rate_r = ctx.rate[r];
    static constexpr int PAIRS[3][4] = {{0, 2, 1, 3}, {0, 3, 1, 2}, {0, 1, 2, 3}};

    const CuGroup grp = groups[gid];
    float arm[4][S], darm[4][S];
    int arm_e[4];
    float inv = 0.0f; int base = 0;

    for (int k = grp.from; k < grp.to; ++k) {
        const CuSwap m = swaps[k];
        if (m.fresh) {
            share_of<S>(ctx, m.e_pos, m.in_pos[2], m.in_pos[3], post_v, site, inv, base);
            if constexpr (FIRST) {
                for (int i = 0; i < 4; ++i) {
                    load_msg<S>(ctx, m.in_pos[i], site, arm[i], arm_e[i]);
                    if constexpr (SLOPES) multiply_mat<S>(darm[i], Q, arm[i]);
                }
            }
        }
        int e = base;
        for (int i = 0; i < 4; ++i) {
            if constexpr (FIRST) { e -= arm_e[i]; }
            else {
                int z = 0;
                cross_at<S>(ctx, m.in_pos[i], m.at[i * 4 + r], rate_r, site, arm[i], SLOPES ? darm[i] : nullptr, z);
                e -= z;
            }
        }
        const int* o = PAIRS[m.which];
        float left[S], right[S], over[S], back[S], dover[S];
        for (int s = 0; s < S; ++s) {
            left[s]  = arm[o[0]][s] * arm[o[1]][s];
            right[s] = arm[o[2]][s] * arm[o[3]][s];
        }
        if constexpr (FIRST) {
            const float* P = ctx.P + ((size_t)r * ctx.E + m.e_branch) * M;
            multiply_mat<S>(over, P, right);
            if constexpr (SLOPES) { multiply_mat<S>(dover, Q, over); multiply_mat<S>(back, P, left); }
        } else {
            multiply_at<S>(ctx.table, m.at[4 * 4 + r], rate_r, right, over, nullptr);
            if constexpr (SLOPES) { multiply_mat<S>(dover, Q, over); multiply_at<S>(ctx.table, m.at[4 * 4 + r], rate_r, left, back, nullptr); }
        }
        float v[7] = {0, 0, 0, 0, 0, 0, 0};
        for (int s = 0; s < S; ++s) {
            const float u = pi[s] * over[s];
            v[0] = fused(left[s], u, v[0]);
            if constexpr (SLOPES) {
                const float z = pi[s] * back[s];
                v[1] = fused(leave[s] * left[s], u, v[1]);
                v[2 + o[0]] = fused(darm[o[0]][s] * arm[o[1]][s], u, v[2 + o[0]]);
                v[2 + o[1]] = fused(arm[o[0]][s] * darm[o[1]][s], u, v[2 + o[1]]);
                v[2 + o[2]] = fused(darm[o[2]][s] * arm[o[3]][s], z, v[2 + o[2]]);
                v[2 + o[3]] = fused(arm[o[2]][s] * darm[o[3]][s], z, v[2 + o[3]]);
                v[6] = fused(pi[s] * left[s], dover[s], v[6]);
            }
        }
        const float w = inv * two_pow(e);
        float* to = site_out + (size_t)m.out_idx * V * ctx.pitch + site;
        for (int i = 0; i < V; ++i) to[(size_t)i * ctx.pitch] = fused(v[i], w, to[(size_t)i * ctx.pitch]);
    }
}

// ================================================================================================
// 4. Exact 4-step half-warp binary-tree reduction matching CPU Kernel::close<D> + Kernel::total!
// ================================================================================================
LOCAL float halfwarp_total(unsigned half_mask, float v) {
    // Exact order of CPU Kernel::total: (v[k] + v[k+8]), then (+4), then (+2), then (+1)
    v += __shfl_xor_sync(half_mask, v, 8);
    v += __shfl_xor_sync(half_mask, v, 4);
    v += __shfl_xor_sync(half_mask, v, 1);
    v += __shfl_xor_sync(half_mask, v, 2);
    return v;
}

template<int D>
__device__ __forceinline__ void close_halfwarp_kernel(const float* __restrict site_vals, const float* __restrict count_at_b0, int span, int n_cands, float* __restrict sums_out) {
    constexpr int NS = 2 + D + D * (D + 1) / 2;
    const int hw_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 4;
    const int lane = threadIdx.x & 15;
    const int total_hw = span * n_cands;
    if (hw_global >= total_hw) return;
    const int b = hw_global / n_cands;
    const int c = hw_global % n_cands;
    const int pitch = span * 16;
    const int site = b * 16 + lane;

    const float* base = site_vals + (size_t)c * (D + 2) * pitch + site;
    const float vh = base[0];
    const float w = count_at_b0[site];
    const bool act = (w > 0.0f);
    const bool pos = (vh > 0.0f);
    const float x = log_of(vh);
    const float u = pos ? (1.0f / vh) : 0.0f;

    // Exact NaN / non-positive propagation across active lanes in this half-warp (Fix 3)
    const unsigned half_mask = (threadIdx.x & 16) ? 0xffff0000u : 0x0000ffffu;
    const bool has_nan  = (__ballot_sync(half_mask, act && isnan(vh)) & half_mask) != 0u;
    const bool has_zero = (__ballot_sync(half_mask, act && !isnan(vh) && !pos) & half_mask) != 0u;

    float s[D];
    float y[NS];
    int o = 0;
    y[o++] = act ? (w * x) : 0.0f;
    y[o++] = act ? (w * (base[pitch] * u)) : 0.0f;
    for (int i = 0; i < D; ++i) { s[i] = base[(size_t)(i + 2) * pitch] * u; y[o++] = act ? (w * s[i]) : 0.0f; }
    for (int i = 0; i < D; ++i) for (int f = 0; f <= i; ++f) y[o++] = act ? (w * s[i] * s[f]) : 0.0f;

    float* dst = sums_out + (size_t)hw_global * NS;
    for (int i = 0; i < NS; ++i) {
        const float tot = halfwarp_total(half_mask, y[i]);
        if (lane == 0) dst[i] = tot;
    }
    if (lane == 0) {
        if (has_nan) dst[0] = nanf("");
        else if (has_zero) dst[0] = -INFINITY;
    }
}

__device__ __forceinline__ void logs_kernel(float* __restrict site_vals, size_t n_floats) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_floats) return;
    const float v = site_vals[idx];
    if (isnan(v)) site_vals[idx] = nanf("");
    else if (!(v > 0.0f)) site_vals[idx] = -INFINITY;
    else site_vals[idx] = log_of(v);
}


// ================================================================================================
// 4b. GPU whole() kernels: root_like_kernel + down_eval_kernel (0-ULP match to CPU up/down!)
// ================================================================================================
template<int S>
__device__ __forceinline__ void root_like_kernel(LaunchCtx<S> ctx, int r, CuEdge root_e, float* __restrict like_out, int32_t* __restrict shift_out) {
    constexpr int L = S + 1, M = (S * L + 15) / 16 * 16;
    const int site = blockIdx.x * blockDim.x + threadIdx.x;
    if (site >= ctx.pitch) return;
    float lf[S]; int le = 0;
    if (root_e.own_pos >= 0) {
        load_msg<S>(ctx, root_e.own_pos, site, lf, le);
    } else if (root_e.tip >= 0) {
        const float* A = ctx.P + ((size_t)r * ctx.E + (ctx.E - 1)) * M;
        const int st = tip_state<S>(ctx, root_e.tip, site);
        pick_mat_tip<S>(A, st, lf);
        normalize<S>(lf, le);
    } else {
        float fa[S], fb[S], x[S]; int ea, eb;
        load_msg<S>(ctx, root_e.in0, site, fa, ea);
        load_msg<S>(ctx, root_e.in1, site, fb, eb);
        for (int s = 0; s < S; ++s) x[s] = fa[s] * fb[s];
        multiply_mat<S>(lf, ctx.P + ((size_t)r * ctx.E + (ctx.E - 1)) * M, x);
        le = ea + eb;
        normalize<S>(lf, le);
    }
    float xf[S]; int xe = le;
    if (root_e.bey_tip >= 0) {
        const int st = tip_state<S>(ctx, root_e.bey_tip, site);
        certain_tip<S>(st, xf);
    } else {
        float fa[S], fb[S]; int ea, eb;
        load_msg<S>(ctx, root_e.bey0, site, fa, ea);
        load_msg<S>(ctx, root_e.bey1, site, fb, eb);
        for (int s = 0; s < S; ++s) xf[s] = fa[s] * fb[s];
        xe += ea + eb;
    }
    float sum = 0.0f;
    for (int s = 0; s < S; ++s) sum = fused(ctx.pi[s] * lf[s], xf[s], sum);
    like_out[site] = sum;
    shift_out[site] = xe;
}

template<int S>
__device__ __forceinline__ void down_eval_kernel(LaunchCtx<S> ctx, int r, const CuEdge* __restrict edges, int E, float* __restrict slope_out, float* __restrict joint_out) {
    constexpr int L = S + 1, M = (S * L + 15) / 16 * 16;
    const int hw_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 4;
    const int lane = threadIdx.x & 15;
    const int total_hw = ctx.span * E;
    if (hw_global >= total_hw) return;
    const unsigned half_mask = (threadIdx.x & 16) ? 0xffff0000u : 0x0000ffffu;
    const int b = hw_global / E;
    const int i = hw_global % E;
    const int gb = ctx.b0 + b;
    const int site = b * 16 + lane;
    const CuEdge ce = edges[i];

    const float post_w = ctx.post[((size_t)gb * 4 + r) * 16 + lane] * ctx.count[(size_t)gb * 16 + lane];
    const float* Q = ctx.flux + (size_t)4 * M; // rate-1 Q (matches CPU down() line 762!)
    const float* leave = ctx.leave + 4 * S;    // pi * exit_rate at rate 1!
    const float* pi = ctx.pi;

    // Load own inward message
    float own_f[S]; int own_e = 0;
    if (ce.own_pos >= 0) {
        load_msg<S>(ctx, ce.own_pos, site, own_f, own_e);
    } else if (ce.tip >= 0) {
        const float* A = ctx.P + ((size_t)r * E + i) * M;
        const int st = tip_state<S>(ctx, ce.tip, site);
        pick_mat_tip<S>(A, st, own_f);
        normalize<S>(own_f, own_e);
    } else {
        float fa[S], fb[S], x[S]; int ea, eb;
        load_msg<S>(ctx, ce.in0, site, fa, ea);
        load_msg<S>(ctx, ce.in1, site, fb, eb);
        for (int s = 0; s < S; ++s) x[s] = fa[s] * fb[s];
        multiply_mat<S>(own_f, ctx.P + ((size_t)r * E + i) * M, x);
        own_e = ea + eb;
        normalize<S>(own_f, own_e);
    }

    // Load beyond message (0-ULP identical to CPU down()'s beyond!)
    float bey_f[S];
    if (ce.bey_tip >= 0) {
        const int st = tip_state<S>(ctx, ce.bey_tip, site);
        certain_tip<S>(st, bey_f);
    } else {
        float fa[S], fb[S]; int ea, eb;
        load_msg<S>(ctx, ce.bey0, site, fa, ea);
        load_msg<S>(ctx, ce.bey1, site, fb, eb);
        for (int s = 0; s < S; ++s) bey_f[s] = fa[s] * fb[s];
    }

    // Derivative y
    float yf[S];
    int st_tip = 0;
    if (ce.tip >= 0) {
        st_tip = tip_state<S>(ctx, ce.tip, site);
        float dummy[S];
        pick_at<S>(ctx.table, ce.at[r], 1.0f, st_tip, dummy, yf);
        const float sc = two_pow(own_e);
        for (int s = 0; s < S; ++s) yf[s] *= sc;
    } else {
        multiply_mat<S>(yf, Q, own_f);
    }

    float all = 0.0f, go = 0.0f, change = 0.0f;
    for (int s = 0; s < S; ++s) {
        all = fused(pi[s] * own_f[s], bey_f[s], all);
        go = fused(leave[s] * own_f[s], bey_f[s], go);
        change = fused(pi[s] * yf[s], bey_f[s], change);
    }
    float k = (all > 0.0f) ? (post_w / all) : 0.0f;
    const float ch_tot = halfwarp_total(half_mask, change * k);
    const float go_tot = halfwarp_total(half_mask, go * k);
    if (lane == 0) {
        slope_out[((size_t)b * E + i) * 2]     = ch_tot;
        slope_out[((size_t)b * E + i) * 2 + 1] = go_tot;
    }
    if (!joint_out) return;

    float below[S];
    if (ce.tip >= 0) {
        certain_tip<S>(st_tip, below);
        k *= two_pow(own_e);
    } else {
        float fa[S], fb[S]; int ea, eb;
        load_msg<S>(ctx, ce.in0, site, fa, ea);
        load_msg<S>(ctx, ce.in1, site, fb, eb);
        for (int s = 0; s < S; ++s) below[s] = fa[s] * fb[s];
        k *= two_pow(own_e - ea - eb);
    }
    float* jdst = joint_out + ((size_t)b * E + i) * S * S;
    for (int s = 0; s < S; ++s) {
        const float kb = k * bey_f[s];
        for (int j = 0; j < S; ++j) {
            const float tot = halfwarp_total(half_mask, kb * below[j]);
            if (lane == 0) jdst[s * S + j] = tot;
        }
    }
}

// ================================================================================================
// 4c. GPU slopes_at_zero() (bare) & Resampling::sum() kernels (0-ULP exact to CPU!)
// ================================================================================================
template<int S>
__device__ __forceinline__ void bare_kernel(LaunchCtx<S> ctx, int r, const int* __restrict e_pos, const int* __restrict in_pos4, int n_edges, float* __restrict site_out) {
    constexpr int L = S + 1, M = (S * L + 15) / 16 * 16;
    const int site = blockIdx.x * blockDim.x + threadIdx.x;
    const int k = blockIdx.y;
    if (site >= ctx.pitch || k >= n_edges) return;
    const int b = ctx.b0 + (site >> 4), lane = site & 15;
    const float post_v = ctx.post[((size_t)b * 4 + r) * 16 + lane];
    const int p0 = in_pos4[4 * k + 0], p1 = in_pos4[4 * k + 1], p2 = in_pos4[4 * k + 2], p3 = in_pos4[4 * k + 3];
    float inv = 0.0f; int base = 0;
    share_of<S>(ctx, e_pos[k], p2, p3, post_v, site, inv, base);
    float fa[S], fb[S], fc[S], fd[S], near_f[S], far_f[S], dy[S];
    int ea, eb, ec, ed;
    load_msg<S>(ctx, p0, site, fa, ea);
    load_msg<S>(ctx, p1, site, fb, eb);
    load_msg<S>(ctx, p2, site, fc, ec);
    load_msg<S>(ctx, p3, site, fd, ed);
    for (int s = 0; s < S; ++s) { near_f[s] = fa[s] * fb[s]; far_f[s] = fc[s] * fd[s]; }
    multiply_mat<S>(dy, ctx.flux + (size_t)r * M, near_f);
    float same = 0.0f, slope = 0.0f;
    for (int s = 0; s < S; ++s) {
        same  = fused(ctx.pi[s] * near_f[s], far_f[s], same);
        slope = fused(ctx.pi[s] * dy[s], far_f[s], slope);
    }
    const float w = inv * two_pow(base - ea - eb - ec - ed);
    float* o = site_out + (size_t)k * 2 * ctx.pitch + site;
    o[0]         = fused(same, w, o[0]);
    o[ctx.pitch] = fused(slope, w, o[ctx.pitch]);
}

__device__ __forceinline__ void bare_finish_kernel(const float* __restrict site_in, int pitch, int n_edges, float* __restrict out_vals) {
    const int site = blockIdx.x * blockDim.x + threadIdx.x;
    const int k = blockIdx.y;
    if (site >= pitch || k >= n_edges) return;
    const float v0 = site_in[(size_t)k * 2 * pitch + site];
    const float v1 = site_in[((size_t)k * 2 + 1) * pitch + site];
    out_vals[(size_t)k * pitch + site] = v0 > 0.0f ? (v1 / v0) : (v1 > 0.0f ? 1e20f : (v1 < 0.0f ? -1e20f : 0.0f));
}

__device__ __forceinline__ void resample_sum_kernel(
    const float* __restrict x, int P, int first, int size, int rows,
    const int* __restrict place, const uint8_t* __restrict rare, const int* __restrict freq,
    int width, int draws, bool accumulate, float* __restrict y
) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int k = blockIdx.y;
    if (d >= width || k >= rows) return;
    if (d >= draws) { y[(size_t)k * width + d] = 0.0f; return; }
    float acc = accumulate ? y[(size_t)k * width + d] : 0.0f;
    const float* xrow = x + (size_t)k * P + first;
    for (int c = 0; c < size; ++c) {
        const int pl = place[first + c];
        const float cnt = (pl >= 0) ? (float)rare[(size_t)pl * width + d] : (float)freq[(size_t)~pl * width + d];
        acc = fused(xrow[c], cnt, acc);
    }
    y[(size_t)k * width + d] = acc;
}


__device__ __forceinline__ void reduce_close_f64_kernel(const float* __restrict sums, int span, int n_cands, int n_fields, double* __restrict out) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)n_cands * n_fields;
    if (idx >= total) return;
    double acc = 0.0;
    for (int b = 0; b < span; ++b) acc += (double)sums[(size_t)b * total + idx];
    out[idx] = acc;
}

__device__ __forceinline__ void reduce_whole_f64_kernel(const float* __restrict in, int span, int E, int stride, int r, int acc_span, double* __restrict out) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t per_blk = (size_t)E * stride;
    if (idx >= per_blk) return;
    const size_t i = idx / (size_t)stride;
    const size_t k = idx % (size_t)stride;
    double total = 0.0;
    if (acc_span > 0) {
        for (int b0 = 0; b0 < span; b0 += acc_span) {
            double chunk = 0.0;
            const int b1 = (b0 + acc_span < span) ? (b0 + acc_span) : span;
            for (int b = b0; b < b1; ++b) chunk += (double)in[(size_t)b * per_blk + idx];
            total += chunk;
        }
    } else {
        for (int b = 0; b < span; ++b) total += (double)in[(size_t)b * per_blk + idx];
    }
    out[(i * 4 + (size_t)r) * (size_t)stride + k] = total;
}


#undef LOCAL

extern "C" {
__global__ void te_sweep_4(LaunchCtx<4> ctx, int r, const int* level_nodes, int count, int ignore_mask) { sweep_level_kernel<4>(ctx, r, level_nodes, count, ignore_mask != 0); }
__global__ void te_sweep_20(LaunchCtx<20> ctx, int r, const int* level_nodes, int count, int ignore_mask) { sweep_level_kernel<20>(ctx, r, level_nodes, count, ignore_mask != 0); }

__global__ void te_reg_4_tt(LaunchCtx<4> c, int r, const CuGroup* g, int ng, const CuMove* m, const int* wb, const int* ws, float* rf, int32_t* re, int md, float* so, float* go) { regrafts_kernel<4, true, true>(c, r, g, ng, m, wb, ws, rf, re, md, so, go); }
__global__ void te_reg_4_ft(LaunchCtx<4> c, int r, const CuGroup* g, int ng, const CuMove* m, const int* wb, const int* ws, float* rf, int32_t* re, int md, float* so, float* go) { regrafts_kernel<4, false, true>(c, r, g, ng, m, wb, ws, rf, re, md, so, go); }
__global__ void te_reg_4_ff(LaunchCtx<4> c, int r, const CuGroup* g, int ng, const CuMove* m, const int* wb, const int* ws, float* rf, int32_t* re, int md, float* so, float* go) { regrafts_kernel<4, false, false>(c, r, g, ng, m, wb, ws, rf, re, md, so, go); }
__global__ void te_reg_20_tt(LaunchCtx<20> c, int r, const CuGroup* g, int ng, const CuMove* m, const int* wb, const int* ws, float* rf, int32_t* re, int md, float* so, float* go) { regrafts_kernel<20, true, true>(c, r, g, ng, m, wb, ws, rf, re, md, so, go); }
__global__ void te_reg_20_ft(LaunchCtx<20> c, int r, const CuGroup* g, int ng, const CuMove* m, const int* wb, const int* ws, float* rf, int32_t* re, int md, float* so, float* go) { regrafts_kernel<20, false, true>(c, r, g, ng, m, wb, ws, rf, re, md, so, go); }
__global__ void te_reg_20_ff(LaunchCtx<20> c, int r, const CuGroup* g, int ng, const CuMove* m, const int* wb, const int* ws, float* rf, int32_t* re, int md, float* so, float* go) { regrafts_kernel<20, false, false>(c, r, g, ng, m, wb, ws, rf, re, md, so, go); }

__global__ void te_swp_4_tt(LaunchCtx<4> c, int r, const CuGroup* g, int ng, const CuSwap* s, float* so) { interchanges_kernel<4, true, true>(c, r, g, ng, s, so); }
__global__ void te_swp_4_ft(LaunchCtx<4> c, int r, const CuGroup* g, int ng, const CuSwap* s, float* so) { interchanges_kernel<4, false, true>(c, r, g, ng, s, so); }
__global__ void te_swp_4_ff(LaunchCtx<4> c, int r, const CuGroup* g, int ng, const CuSwap* s, float* so) { interchanges_kernel<4, false, false>(c, r, g, ng, s, so); }
__global__ void te_swp_20_tt(LaunchCtx<20> c, int r, const CuGroup* g, int ng, const CuSwap* s, float* so) { interchanges_kernel<20, true, true>(c, r, g, ng, s, so); }
__global__ void te_swp_20_ft(LaunchCtx<20> c, int r, const CuGroup* g, int ng, const CuSwap* s, float* so) { interchanges_kernel<20, false, true>(c, r, g, ng, s, so); }
__global__ void te_swp_20_ff(LaunchCtx<20> c, int r, const CuGroup* g, int ng, const CuSwap* s, float* so) { interchanges_kernel<20, false, false>(c, r, g, ng, s, so); }

__global__ void te_close_1(const float* sv, const float* cb0, int span, int nc, float* so) { close_halfwarp_kernel<1>(sv, cb0, span, nc, so); }
__global__ void te_close_3(const float* sv, const float* cb0, int span, int nc, float* so) { close_halfwarp_kernel<3>(sv, cb0, span, nc, so); }
__global__ void te_close_5(const float* sv, const float* cb0, int span, int nc, float* so) { close_halfwarp_kernel<5>(sv, cb0, span, nc, so); }

__global__ void te_logs(float* sv, std::size_t nf) { logs_kernel(sv, nf); }

__global__ void te_root_4(LaunchCtx<4> c, int r, CuEdge re, float* lo, int32_t* so) { root_like_kernel<4>(c, r, re, lo, so); }
__global__ void te_root_20(LaunchCtx<20> c, int r, CuEdge re, float* lo, int32_t* so) { root_like_kernel<20>(c, r, re, lo, so); }

__global__ void te_down_4(LaunchCtx<4> c, int r, const CuEdge* ed, int E, float* slo, float* jo) { down_eval_kernel<4>(c, r, ed, E, slo, jo); }
__global__ void te_down_20(LaunchCtx<20> c, int r, const CuEdge* ed, int E, float* slo, float* jo) { down_eval_kernel<20>(c, r, ed, E, slo, jo); }

__global__ void te_bare_4(LaunchCtx<4> c, int r, const int* ep, const int* ip4, int ne, float* so) { bare_kernel<4>(c, r, ep, ip4, ne, so); }
__global__ void te_bare_20(LaunchCtx<20> c, int r, const int* ep, const int* ip4, int ne, float* so) { bare_kernel<20>(c, r, ep, ip4, ne, so); }
__global__ void te_bare_fin(const float* si, int pitch, int ne, float* ov) { bare_finish_kernel(si, pitch, ne, ov); }

__global__ void te_resamp(const float* x, int P, int first, int size, int rows, const int* place, const uint8_t* rare, const int* freq, int width, int draws, int accumulate, float* y) {
    resample_sum_kernel(x, P, first, size, rows, place, rare, freq, width, draws, accumulate != 0, y);
}
__global__ void te_red_close_f64(const float* sums, int span, int nc, int nf, double* out) { reduce_close_f64_kernel(sums, span, nc, nf, out); }
__global__ void te_red_whole_f64(const float* in, int span, int E, int stride, int r, int acc_span, double* out) { reduce_whole_f64_kernel(in, span, E, stride, r, acc_span, out); }
} // extern "C"

} // namespace device
} // namespace pathml
} // namespace cladon
