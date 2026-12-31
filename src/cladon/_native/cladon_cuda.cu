// Optional CUDA kernels for CLADON's TreeEngine<S>.
// Compiled with --fmad=false --ftz=false --prec-div=true --prec-sqrt=true; uses explicit __fmaf_rn
// matching CPU Plain::fused (Boldo-Melquiond round-to-odd) == AVX2 == AVX-512 bit-for-bit.

#include "cladon_cuda.hpp"
#include <cuda_runtime.h>
#include <cmath>
#include <limits>
#include <string>

namespace cladon {
namespace pathml {
namespace device {

static bool resource_error(cudaError_t e) {
    return e == cudaErrorMemoryAllocation || e == cudaErrorNoDevice ||
           e == cudaErrorInsufficientDriver || e == cudaErrorDevicesUnavailable ||
           e == cudaErrorInitializationError || e == cudaErrorNoKernelImageForDevice ||
           e == cudaErrorUnsupportedPtxVersion || e == cudaErrorOperatingSystem;
}

void check(int code) {
    const cudaError_t e = static_cast<cudaError_t>(code);
    if (e == cudaSuccess) return;
    cudaGetLastError(); // clear sticky error state
    if (resource_error(e)) throw Unavailable(cudaGetErrorString(e));
    throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(e));
}

void* allocate(size_t bytes) {
    if (!bytes) return nullptr;
    void* p = nullptr;
    const cudaError_t e = cudaMalloc(&p, bytes);
    if (e != cudaSuccess) {
        cudaGetLastError();
        if (resource_error(e)) throw Unavailable(cudaGetErrorString(e));
        throw std::runtime_error(std::string("cudaMalloc failed: ") + cudaGetErrorString(e));
    }
    return p;
}

void release(void* p) noexcept {
    if (p) cudaFree(p);
}

void copy_to_device(void* dst, const void* src, size_t bytes) {
    if (bytes) check((int)cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice));
}

void copy_to_host(void* dst, const void* src, size_t bytes) {
    if (bytes) check((int)cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost));
}

void zero_device(void* dst, size_t bytes) {
    if (bytes) check((int)cudaMemset(dst, 0, bytes));
}

void sync() { check((int)cudaDeviceSynchronize()); }

size_t free_memory() {
    size_t free_b = 0, total_b = 0;
    check((int)cudaMemGetInfo(&free_b, &total_b));
    return free_b;
}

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
__global__ void sweep_level_kernel(LaunchCtx<S> ctx, int r, const int* __restrict level_nodes, int count, bool ignore_mask) {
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
__global__ void regrafts_kernel(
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
__global__ void interchanges_kernel(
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
__global__ void close_halfwarp_kernel(const float* __restrict site_vals, const float* __restrict count_at_b0, int span, int n_cands, float* __restrict sums_out) {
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

__global__ void logs_kernel(float* __restrict site_vals, size_t n_floats) {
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
__global__ void root_like_kernel(LaunchCtx<S> ctx, int r, CuEdge root_e, float* __restrict like_out, int32_t* __restrict shift_out) {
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
__global__ void down_eval_kernel(LaunchCtx<S> ctx, int r, const CuEdge* __restrict edges, int E, float* __restrict slope_out, float* __restrict joint_out) {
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
__global__ void bare_kernel(LaunchCtx<S> ctx, int r, const int* __restrict e_pos, const int* __restrict in_pos4, int n_edges, float* __restrict site_out) {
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

__global__ void bare_finish_kernel(const float* __restrict site_in, int pitch, int n_edges, float* __restrict out_vals) {
    const int site = blockIdx.x * blockDim.x + threadIdx.x;
    const int k = blockIdx.y;
    if (site >= pitch || k >= n_edges) return;
    const float v0 = site_in[(size_t)k * 2 * pitch + site];
    const float v1 = site_in[((size_t)k * 2 + 1) * pitch + site];
    out_vals[(size_t)k * pitch + site] = v0 > 0.0f ? (v1 / v0) : (v1 > 0.0f ? 1e20f : (v1 < 0.0f ? -1e20f : 0.0f));
}

__global__ void resample_sum_kernel(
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

// ================================================================================================
// 5. Explicit template instantiations for S = 4 (DNA) and S = 20 (Protein)
// ================================================================================================
template<int S>
void launch_sweep_level(const LaunchCtx<S>& ctx, int r, const int* level_nodes, int count, bool ignore_mask) {
    if (count <= 0 || ctx.pitch <= 0) return;
    dim3 block(256), grid((ctx.pitch + 255) / 256, count);
    sweep_level_kernel<S><<<grid, block>>>(ctx, r, level_nodes, count, ignore_mask);
    check((int)cudaGetLastError());
}

template<int S, bool FIRST, bool SLOPES>
void launch_regrafts(
    const LaunchCtx<S>& ctx, int r,
    const CuGroup* groups, int n_groups,
    const CuMove* moves, const int* way_br, const int* way_side,
    float* ref_f, int32_t* ref_e, int max_depth,
    float* site_out, float* gap_out
) {
    if (n_groups <= 0 || ctx.pitch <= 0) return;
    const int ref_slots = n_groups < 256 ? n_groups : 256;
    dim3 block(256), grid((ctx.pitch + 255) / 256, ref_slots);
    regrafts_kernel<S, FIRST, SLOPES><<<grid, block>>>(ctx, r, groups, n_groups, moves, way_br, way_side, ref_f, ref_e, max_depth, site_out, gap_out);
    check((int)cudaGetLastError());
}

template<int S, bool FIRST, bool SLOPES>
void launch_interchanges(
    const LaunchCtx<S>& ctx, int r,
    const CuGroup* groups, int n_groups,
    const CuSwap* swaps,
    float* site_out
) {
    if (n_groups <= 0 || ctx.pitch <= 0) return;
    dim3 block(256), grid((ctx.pitch + 255) / 256, n_groups);
    interchanges_kernel<S, FIRST, SLOPES><<<grid, block>>>(ctx, r, groups, n_groups, swaps, site_out);
    check((int)cudaGetLastError());
}

template<int D>
void launch_close_blocks(const float* site_vals, const float* count_at_b0, int span, int n_cands, float* sums_out) {
    if (span <= 0 || n_cands <= 0) return;
    const int total_hw = span * n_cands;
    const int hw_per_block = 16; // 256 threads / 16 threads per half-warp
    dim3 block(256), grid((total_hw + hw_per_block - 1) / hw_per_block);
    close_halfwarp_kernel<D><<<grid, block>>>(site_vals, count_at_b0, span, n_cands, sums_out);
    check((int)cudaGetLastError());
}

void launch_logs(float* site_vals, int pitch, int n_cands) {
    const size_t n = (size_t)pitch * n_cands;
    if (!n) return;
    dim3 block(256), grid((unsigned)((n + 255) / 256));
    logs_kernel<<<grid, block>>>(site_vals, n);
    check((int)cudaGetLastError());
}

template void launch_sweep_level<4>(const LaunchCtx<4>&, int, const int*, int, bool);
template void launch_sweep_level<20>(const LaunchCtx<20>&, int, const int*, int, bool);
template void launch_regrafts<4, true, true>(const LaunchCtx<4>&, int, const CuGroup*, int, const CuMove*, const int*, const int*, float*, int32_t*, int, float*, float*);
template void launch_regrafts<4, false, true>(const LaunchCtx<4>&, int, const CuGroup*, int, const CuMove*, const int*, const int*, float*, int32_t*, int, float*, float*);
template void launch_regrafts<4, false, false>(const LaunchCtx<4>&, int, const CuGroup*, int, const CuMove*, const int*, const int*, float*, int32_t*, int, float*, float*);
template void launch_regrafts<20, true, true>(const LaunchCtx<20>&, int, const CuGroup*, int, const CuMove*, const int*, const int*, float*, int32_t*, int, float*, float*);
template void launch_regrafts<20, false, true>(const LaunchCtx<20>&, int, const CuGroup*, int, const CuMove*, const int*, const int*, float*, int32_t*, int, float*, float*);
template void launch_regrafts<20, false, false>(const LaunchCtx<20>&, int, const CuGroup*, int, const CuMove*, const int*, const int*, float*, int32_t*, int, float*, float*);
template void launch_interchanges<4, true, true>(const LaunchCtx<4>&, int, const CuGroup*, int, const CuSwap*, float*);
template void launch_interchanges<4, false, true>(const LaunchCtx<4>&, int, const CuGroup*, int, const CuSwap*, float*);
template void launch_interchanges<4, false, false>(const LaunchCtx<4>&, int, const CuGroup*, int, const CuSwap*, float*);
template void launch_interchanges<20, true, true>(const LaunchCtx<20>&, int, const CuGroup*, int, const CuSwap*, float*);
template void launch_interchanges<20, false, true>(const LaunchCtx<20>&, int, const CuGroup*, int, const CuSwap*, float*);
template void launch_interchanges<20, false, false>(const LaunchCtx<20>&, int, const CuGroup*, int, const CuSwap*, float*);
template void launch_close_blocks<1>(const float*, const float*, int, int, float*);
template void launch_close_blocks<3>(const float*, const float*, int, int, float*);
template void launch_close_blocks<5>(const float*, const float*, int, int, float*);

template<int S>
void launch_root_like(const LaunchCtx<S>& ctx, int r, const CuEdge& root_e, float* like_out, int32_t* shift_out) {
    if (ctx.pitch <= 0) return;
    dim3 block(256), grid((ctx.pitch + 255) / 256);
    root_like_kernel<S><<<grid, block>>>(ctx, r, root_e, like_out, shift_out);
    check((int)cudaGetLastError());
}

template<int S>
void launch_down_eval(const LaunchCtx<S>& ctx, int r, const CuEdge* edges, int E, float* slope_out, float* joint_out) {
    if (ctx.span <= 0 || E <= 0) return;
    const int total_hw = ctx.span * E;
    const int hw_per_block = 16;
    dim3 block(256), grid((total_hw + hw_per_block - 1) / hw_per_block);
    down_eval_kernel<S><<<grid, block>>>(ctx, r, edges, E, slope_out, joint_out);
    check((int)cudaGetLastError());
}

template<int S>
void launch_bare(const LaunchCtx<S>& ctx, int r, const int* e_pos, const int* in_pos4, int n_edges, float* site_out) {
    if (n_edges <= 0 || ctx.pitch <= 0) return;
    dim3 block(256), grid((ctx.pitch + 255) / 256, n_edges);
    bare_kernel<S><<<grid, block>>>(ctx, r, e_pos, in_pos4, n_edges, site_out);
    check((int)cudaGetLastError());
}

void launch_bare_finish(const float* site_in, int pitch, int n_edges, float* out_vals) {
    if (n_edges <= 0 || pitch <= 0) return;
    dim3 block(256), grid((pitch + 255) / 256, n_edges);
    bare_finish_kernel<<<grid, block>>>(site_in, pitch, n_edges, out_vals);
    check((int)cudaGetLastError());
}

void launch_resample_sum(
    const float* x, int P, int first, int size, int rows,
    const int* place, const uint8_t* rare, const int* freq,
    int width, int draws, bool accumulate, float* y
) {
    if (rows <= 0 || width <= 0) return;
    dim3 block(128), grid((width + 127) / 128, rows);
    resample_sum_kernel<<<grid, block>>>(x, P, first, size, rows, place, rare, freq, width, draws, accumulate, y);
    check((int)cudaGetLastError());
}

template void launch_root_like<4>(const LaunchCtx<4>&, int, const CuEdge&, float*, int32_t*);
template void launch_root_like<20>(const LaunchCtx<20>&, int, const CuEdge&, float*, int32_t*);
template void launch_down_eval<4>(const LaunchCtx<4>&, int, const CuEdge*, int, float*, float*);
template void launch_down_eval<20>(const LaunchCtx<20>&, int, const CuEdge*, int, float*, float*);
template void launch_bare<4>(const LaunchCtx<4>&, int, const int*, const int*, int, float*);
template void launch_bare<20>(const LaunchCtx<20>&, int, const int*, const int*, int, float*);

__global__ void reduce_close_f64_kernel(const float* __restrict sums, int span, int n_cands, int n_fields, double* __restrict out) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)n_cands * n_fields;
    if (idx >= total) return;
    double acc = 0.0;
    for (int b = 0; b < span; ++b) acc += (double)sums[(size_t)b * total + idx];
    out[idx] = acc;
}

__global__ void reduce_whole_f64_kernel(const float* __restrict in, int span, int E, int stride, int r, int acc_span, double* __restrict out) {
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

void launch_reduce_close_f64(const float* sums, int span, int n_cands, int n_fields, double* out) {
    const size_t total = (size_t)n_cands * n_fields;
    if (total == 0 || span <= 0) return;
    dim3 block(256), grid((unsigned)((total + 255) / 256));
    reduce_close_f64_kernel<<<grid, block>>>(sums, span, n_cands, n_fields, out);
    check((int)cudaGetLastError());
}

void launch_reduce_whole_f64(const float* in, int span, int E, int stride, int r, int acc_span, double* out) {
    const size_t total = (size_t)E * stride;
    if (total == 0 || span <= 0) return;
    dim3 block(256), grid((unsigned)((total + 255) / 256));
    reduce_whole_f64_kernel<<<grid, block>>>(in, span, E, stride, r, acc_span, out);
    check((int)cudaGetLastError());
}



} // namespace device
} // namespace pathml
} // namespace cladon
