// Ordered likelihood products, one GPU thread per site and independent task.
// Compile with --fmad=false --ftz=false --prec-div=true --prec-sqrt=true.
#include "cladon_cuda.hpp"
#include "cladon_spectral.hpp"
#include <cuda_runtime.h>
#include <string>

namespace cladon::pathml::device {

static bool unavailable(cudaError_t status) {
    return status == cudaErrorMemoryAllocation || status == cudaErrorNoDevice ||
           status == cudaErrorInsufficientDriver || status == cudaErrorInitializationError ||
           status == cudaErrorNoKernelImageForDevice || status == cudaErrorInvalidDeviceFunction;
}
static void check(cudaError_t status) {
    if (status == cudaSuccess) return;
    const std::string message = std::string("CUDA tree: ") + cudaGetErrorString(status);
    if (!unavailable(status)) throw std::runtime_error(message);
    // A failed allocation can also remain in this thread's launch status.
    // Consume it now, or a later, successful fit inherits the stale error.
    const auto pending = cudaGetLastError();
    if (pending != cudaSuccess && !unavailable(pending))
        throw std::runtime_error(std::string("CUDA tree: ") + cudaGetErrorString(pending));
    if (status == cudaErrorMemoryAllocation) throw NoMemory(message);
    throw Unavailable(message);
}

// A starting bound only. Require an actual allocation before choosing a window.
size_t available_bytes() {
    size_t available, capacity;
    check(cudaMemGetInfo(&available, &capacity));
    return available;
}
void* pin(size_t bytes) {
    void* p = nullptr;
    check(cudaMallocHost(&p, bytes));
    return p;
}
void unpin(void* p) noexcept { if (p) cudaFreeHost(p); }
void* allocate(size_t bytes) {
    void* p = nullptr;
    check(cudaMalloc(&p, bytes));
    return p;
}
void release(void* p) noexcept { if (p) cudaFree(p); }
void upload(void* to, const void* from, size_t bytes) { check(cudaMemcpy(to, from, bytes, cudaMemcpyHostToDevice)); }
void download(void* to, const void* from, size_t bytes) { check(cudaMemcpy(to, from, bytes, cudaMemcpyDeviceToHost)); }

static_assert(THREADS % 16 == 0); // reduction blocks have the host's width
#define LOCAL __device__ __forceinline__

template<int S> struct Column { float x[S]; };

template<int S> LOCAL void apply(Column<S>& y, const float *a, const Column<S>& x) {
    #pragma unroll
    for (int i = 0; i < S; ++i) {
        float sum = a[i * (S + 1)] * x.x[0];
        #pragma unroll
        for (int j = 1; j < S; ++j) sum += a[i * (S + 1) + j] * x.x[j];
        y.x[i] = sum;
    }
}

template<int S> LOCAL void q_apply(Column<S>& y, const float *a, const Column<S>& x) {
    #pragma unroll
    for (int i = 0; i < S; ++i) {
        float sum = 0.0f;
        #pragma unroll
        for (int j = 0; j < S; ++j) sum += a[i * (S + 1) + j] * x.x[j];
        y.x[i] = sum;
    }
}

template<int S> LOCAL float normalize(Column<S>& x) {
    float top = x.x[0];
    #pragma unroll
    for (int i = 1; i < S; ++i) top = top > x.x[i] ? top : x.x[i];
    const float k = __int_as_float(0x7f000000 - (__float_as_int(top) & 0x7f800000));
    #pragma unroll
    for (int i = 0; i < S; ++i) x.x[i] *= k;
    return k;
}
LOCAL int exponent(float x) { return (__float_as_int(x) >> 23) - 127; }
LOCAL void split(float& x, int& e) {
    if (!isfinite(x)) return;
    if (x > 0.0f) {
        // Match the host mantissa extraction even below the normal range.
        if (x < 0x1p-126f) { x *= 0x1p24f; e -= 24; }
        e += exponent(x);
        x = __int_as_float((__float_as_int(x) & 0x007fffff) | 0x3f800000);
    } else x = 0.0f;
}
LOCAL float power(int e) { return __int_as_float((max(-126, min(120, e)) + 127) << 23); }

template<int S> LOCAL float dot(const Column<S>& a, const Column<S>& b, const float *pi) {
    float sum = pi[0] * a.x[0] * b.x[0];
    #pragma unroll
    for (int i = 1; i < S; ++i) sum += pi[i] * a.x[i] * b.x[i];
    return sum;
}

template<int S> LOCAL void times(Column<S>& a, const Column<S>& b) {
    #pragma unroll
    for (int i = 0; i < S; ++i) a.x[i] *= b.x[i];
}

template<int S> struct Lane {
    const View<S>& v;
    int r, j;
    LOCAL float weight() const { return v.posterior[((size_t)(j / 16) * 4 + r) * 16 + j % 16]; }
    LOCAL float* data(const Arc& a, int column) const {
        return v.message + a.position + (size_t)r * (S + 1) * a.pitch + column;
    }
    LOCAL float* table(int u, int state_index) const {
        return v.terminals + ((size_t)u * 4 + r) * (S + 1) * (S + 1) + state_index;
    }
    LOCAL const float* matrix(int d) const {
        return v.transitions + ((size_t)r * v.e + v.arcs[d].slot) * Model<S>::MS;
    }
    LOCAL int state(int tip) const {
        return v.tips[((size_t)(j / 16) * v.n + tip) * 16 + j % 16];
    }
    // The underlying basis consists of terminal columns and the
    // normalized messages on retained directions of interior edges.
    LOCAL float basis(const Arc& a, Column<S>& x) const {
        if (a.source < v.n) {
            const float* p = table(a.source, state(a.source));
            #pragma unroll
            for (int i = 0; i < S; ++i) x.x[i] = p[i * (S + 1)];
            return p[S * (S + 1)];
        }
        const int code = a.labels == ~std::uint64_t(0) ? j : v.labels[a.labels + j];
        const float* p = data(a, code);
        #pragma unroll
        for (int i = 0; i < S; ++i) x.x[i] = p[i * a.pitch];
        return p[S * a.pitch];
    }
    // Messages ending at an internal vertex.
    LOCAL float read(int d, Column<S>& x) const {
        const Arc a = v.arcs[d];
        return basis(a, x);
    }
    LOCAL Column<S> at(int d) const {
        Column<S> x;
        read(d, x);
        return x;
    }
    LOCAL int shift(int d) const {
        Column<S> x;
        return exponent(read(d, x));
    }
    LOCAL Column<S> raw(int d) const {
        const Arc a = v.arcs[d];
        Column<S> x;
        if (a.source < v.n) {
            const int s = state(a.source);
            #pragma unroll
            for (int i = 0; i < S; ++i) x.x[i] = (s == i || s == S) ? 1.0f : 0.0f;
        } else {
            x = at(a.a);
            times(x, at(a.b));
        }
        return x;
    }
    // A message that terminates on a tip cannot feed another message.
    // Root evaluation and the all-edge fit can still request it directly.
    LOCAL float complete(int d, Column<S>& x) const {
        if (v.arcs[d ^ 1].source >= v.n) return read(d, x);
        const auto z = raw(d);
        apply(x, matrix(d), z);
        return normalize(x);
    }
};

template<int S> __global__ void terminal_group(View<S> v) {
    const int d = (int)blockIdx.x, u = v.arcs[d].source;
    const int who = (int)threadIdx.x, s = who % (S + 1);
    if (u >= v.n) return;
    const Lane<S> a{v, who / (S + 1), 0};
    Column<S> x;
    const auto m = a.matrix(d);
    #pragma unroll
    for (int i = 0; i < S; ++i) x.x[i] = m[i * (S + 1) + s];
    const float scale = normalize(x);
    auto p = a.table(u, s);
    #pragma unroll
    for (int i = 0; i < S; ++i) p[i * (S + 1)] = x.x[i];
    p[S * (S + 1)] = scale;
}
template<int S> void terminal_columns(View<S> v) {
    terminal_group<S><<<2 * v.e, 4 * (S + 1)>>>(v);
    check(cudaGetLastError());
}
template void terminal_columns<4>(View<4>);
template void terminal_columns<20>(View<20>);

template<int S> __global__ void sweep_group(View<S> v, const int* order, int cols) {
    const int j = (blockIdx.x % cols) * blockDim.x + threadIdx.x;
    if (j >= v.p) return;
    const int k = blockIdx.x / cols;
    const int d = order[k / 4];
    const auto row = v.arcs[d];
    if (j >= row.length) return;
    const int site = row.labels == ~std::uint64_t(0) ? j : v.labels[row.labels + v.p + j];
    const Lane<S> a{v, k % 4, site};
    Column<S> y;
    const auto raw = a.raw(d);
    apply(y, a.matrix(d), raw);
    const float scale = normalize(y);
    float* o = a.data(row, j);
    #pragma unroll
    for (int i = 0; i < S; ++i) o[i * row.pitch] = y.x[i];
    o[S * row.pitch] = scale;
}

template<int S> void sweep(View<S> v, const int* order, int count) {
    const int cols = (v.p + THREADS - 1) / THREADS;
    sweep_group<S><<<4 * count * cols, THREADS>>>(v, order, cols);
    check(cudaGetLastError());
}

LOCAL void decay(float x, float& e, float& less) {
    float n, q0;
    spectral::reduce(x, n, q0);
    constexpr float big = spectral::rounding_bias;
    const int m = __float_as_int(n + big) - __float_as_int(big);
    const float w2 = __int_as_float((m + 127) << 23);
    e = (1.0f + q0) * w2;
    less = q0 * w2 + (w2 - 1.0f);
}

template<bool scores, int S> LOCAL void flow_impl(const Model<S>& m, float r, float t, const Column<S>& x, Column<S>& y, Column<S>& dy) {
    const float rt = r * t;
    if (fabsf(rt * m.min_lam) <= spectral::short_radius) {
        Column<S> q1, q2;
        q_apply(q1, m.Q, x);
        q_apply(q2, m.Q, q1);
        const float c2 = 0.5f * rt * rt;
        #pragma unroll
        for (int i = 0; i < S; ++i) {
            const float w = x.x[i] + rt * q1.x[i] + c2 * q2.x[i];
            y.x[i] = w > 0.0f ? w : 0.0f;
            if constexpr (scores) dy.x[i] = r * (q1.x[i] + rt * q2.x[i]);
        }
    } else {
        Column<S> hat, u, du;
        apply(hat, m.inv, x);
        #pragma unroll
        for (int s = 0; s < S; ++s) {
            float e, less;
            decay(m.lambda[s] * rt, e, less);
            u.x[s] = less * hat.x[s];
            if constexpr (scores) du.x[s] = (r * m.lambda[s] * e) * hat.x[s];
        }
        apply(y, m.U, u);
        #pragma unroll
        for (int i = 0; i < S; ++i) {
            const float w = x.x[i] + y.x[i];
            y.x[i] = w > 0.0f ? w : 0.0f;
        }
        if constexpr (scores) apply(dy, m.U, du);
    }
}

// The 20-state product is large. Emit one copy rather than expanding
// all five transforms at each call site of the six-arm kernel.
template<bool scores> __device__ __noinline__ void protein_transform(const Model<20>& m, float r, float t, const Column<20>& x, Column<20>& y, Column<20>& dy) {
    flow_impl<scores>(m, r, t, x, y, dy);
}
template<bool scores, int S> LOCAL void flow(const Model<S>& m, float r, float t, const Column<S>& x, Column<S>& y, Column<S>& dy) {
    if constexpr (S == 20) protein_transform<scores>(m, r, t, x, y, dy);
    else flow_impl<scores>(m, r, t, x, y, dy);
}

template<int C, class T> LOCAL T* cell(T* dst, size_t pitch, int k, int j) {
    return dst + ((size_t)k * pitch + (j / 16) * 16) * C + j % 16;
}

template<int S, bool scores> __global__ void place_group(View<S> v, int cols, const Placement* placement, const Step* steps, float* out, float* gaps) {
    const int k = blockIdx.x / cols, j = (blockIdx.x % cols) * blockDim.x + threadIdx.x;
    if (j >= v.p) return;
    const Placement c = placement[k];
    const auto* st = steps + c.path;
    const auto& m = *v.model;
    const Arc home = v.arcs[c.d ^ 1];
    const bool open = scores && c.gap_id >= 0;
    float sum[4]{}, gap[2]{};
    #pragma unroll 1
    for (int r = 0; r < 4; ++r) {
        const Lane<S> a{v, r, j};
        const float rate = m.rates[r], post = a.weight();
        if (!(post > 0.0f)) continue;
        const float whole = dot(a.at(c.d), a.raw(c.d ^ 1), m.pi);
        if (!(whole > 0.0f)) continue;
        int e = a.shift(home.a) + a.shift(home.b) + a.shift(c.d);
        float p = post / whole;
        split(p, e);
        Column<S> ref, dref;
        flow<scores>(m, rate, c.gap, a.raw(st[0].edge), ref, dref);
        const auto far = a.raw(st[1].edge ^ 1);
        const float rest = dot(ref, far, m.pi);
        auto d = a.raw(c.d);
        const int d_power = exponent(normalize(d));
        if (open) {
            float margin = m.pi[0] * d.x[0];
            #pragma unroll
            for (int i = 1; i < S; ++i) margin += m.pi[i] * d.x[i];
            float g = p * margin;
            int ge = e - d_power;
            split(g, ge);
            gap[0] += (g * rest) * power(ge);
            gap[1] += (g * dot(dref, far, m.pi)) * power(ge);
        }
        p *= rest;
        split(p, e);
        times(ref, a.at(st[1].side));
        normalize(ref);
        for (int i = 1; i < c.depth; ++i) {
            const auto prev = ref;
            apply(ref, a.matrix(st[i + 1].edge), prev);
            times(ref, a.at(st[i + 1].side));
            normalize(ref);
        }
        const float target = dot(ref, a.at(c.z), m.pi);
        if (!(target > 0.0f && p > 0.0f)) continue;
        float scale = p / target;
        auto z = a.raw(c.z);
        const int z_power = exponent(normalize(z));
        e += a.shift(c.z) - (d_power + z_power);
        split(scale, e);
        Column<S> y0, y1, y2, d0, d1, d2;
        flow<scores>(m, rate, c.t[0], d, y0, d0);
        flow<scores>(m, rate, c.t[1], ref, y1, d1);
        flow<scores>(m, rate, c.t[2], z, y2, d2);
        float term[4]{};
        #pragma unroll
        for (int i = 0; i < S; ++i) {
            const float edge = y1.x[i] * y2.x[i] * m.pi[i];
            term[0] += y0.x[i] * edge;
            if constexpr (scores) {
                const float stem = y0.x[i] * m.pi[i];
                term[1] += d0.x[i] * edge;
                term[2] += d1.x[i] * y2.x[i] * stem;
                term[3] += y1.x[i] * d2.x[i] * stem;
            }
        }
        #pragma unroll
        for (int i = 0; i < (scores ? 4 : 1); ++i) sum[i] += (scale * term[i]) * power(e);
    }
    if constexpr (scores) {
        float* dst = cell<4>(out, v.pitch, k, j);
        #pragma unroll
        for (int i = 0; i < 4; ++i) dst[i * 16] = sum[i];
        if (open) {
            float* g = cell<2>(gaps, v.pitch, c.gap_id, j);
            g[0] = gap[0];
            g[16] = gap[1];
        }
    } else out[(size_t)k * v.p + j] = sum[0];
}

template<int S, bool scores> LOCAL void pair(const Lane<S>& a, const Exchange& c, int i, Column<S>& y, Column<S>& d0, Column<S>& d1, int& e) {
    Column<S> left, right, dl, dr;
    const auto& m = *a.v.model;
    const int x = c.perm[i], z = c.perm[i + 1];
    auto first = a.raw(c.dir[x]);
    auto second = a.raw(c.dir[z]);
    e -= exponent(normalize(first));
    e -= exponent(normalize(second));
    flow<scores>(m, m.rates[a.r], c.t[x], first, left, dl);
    flow<scores>(m, m.rates[a.r], c.t[z], second, right, dr);
    #pragma unroll
    for (int s = 0; s < S; ++s) {
        y.x[s] = left.x[s] * right.x[s];
        if constexpr (scores) {
            d0.x[s] = dl.x[s] * right.x[s];
            d1.x[s] = left.x[s] * dr.x[s];
        }
    }
}

template<int S, bool scores> __global__ void exchange_group(View<S> v, int cols, const Exchange* changes, float* out) {
    const int k = blockIdx.x / cols, j = (blockIdx.x % cols) * blockDim.x + threadIdx.x;
    if (j >= v.p) return;
    const Exchange c = changes[k];
    const auto& m = *v.model;
    float sum[6]{};
    #pragma unroll 1
    for (int r = 0; r < 4; ++r) {
        const Lane<S> a{v, r, j};
        const float post = a.weight();
        if (!(post > 0.0f)) continue;
        const float whole = dot(a.at(c.edge), a.raw(c.edge ^ 1), m.pi);
        if (!(whole > 0.0f)) continue;
        float scale = post / whole;
        int e = a.shift(c.edge);
        #pragma unroll
        for (int i = 0; i < 4; ++i) e += a.shift(c.dir[i]);
        split(scale, e);
        Column<S> left, right, da, db, dc, dd, over, d_over, back, unused;
        pair<S, scores>(a, c, 0, left, da, db, e);
        pair<S, scores>(a, c, 2, right, dc, dd, e);
        // The two flows normalize opposite ends of the internal edge. Each
        // derivative must remove the scale applied to its opposite end.
        const int over_power = e - exponent(normalize(right));
        flow<scores>(m, m.rates[r], c.t[4], right, over, d_over);
        int back_power = e;
        if constexpr (scores) {
            auto across = left;
            back_power -= exponent(normalize(across));
            flow<false>(m, m.rates[r], c.t[4], across, back, unused);
        }
        float term[6]{};
        #pragma unroll
        for (int i = 0; i < S; ++i) {
            const float pl = over.x[i] * m.pi[i];
            term[0] += left.x[i] * pl;
            if constexpr (scores) {
                const float pr = back.x[i] * m.pi[i];
                term[1] += da.x[i] * pl;
                term[2] += db.x[i] * pl;
                term[3] += dc.x[i] * pr;
                term[4] += dd.x[i] * pr;
                term[5] += left.x[i] * d_over.x[i] * m.pi[i];
            }
        }
        #pragma unroll
        for (int i = 0; i < (scores ? 6 : 1); ++i)
            sum[i] += (scale * term[i]) * power(i == 3 || i == 4 ? back_power : over_power);
    }
    if constexpr (scores) {
        float* dst = cell<6>(out, v.pitch, k, j);
        dst[0] = sum[0];
        #pragma unroll
        for (int i = 0; i < 4; ++i) dst[(c.perm[i] + 1) * 16] = sum[i + 1];
        dst[5 * 16] = sum[5];
    } else out[(size_t)k * v.p + j] = sum[0];
}

template<int S> void moves(View<S> v, int count, const Placement* placement, const Step* step, float* out, float* gaps) {
    const int cols = (v.p + THREADS - 1) / THREADS;
    if (gaps) place_group<S, true><<<count * cols, THREADS>>>(v, cols, placement, step, out, gaps);
    else place_group<S, false><<<count * cols, THREADS>>>(v, cols, placement, step, out, nullptr);
    check(cudaGetLastError());
}
template<int S> void swaps(View<S> v, int count, const Exchange* exchange, float* out, bool scores) {
    const int cols = (v.p + THREADS - 1) / THREADS;
    if (scores) exchange_group<S, true><<<count * cols, THREADS>>>(v, cols, exchange, out);
    else exchange_group<S, false><<<count * cols, THREADS>>>(v, cols, exchange, out);
    check(cudaGetLastError());
}

template void sweep<4>(View<4>, const int*, int);
template void sweep<20>(View<20>, const int*, int);
template void moves<4>(View<4>, int, const Placement*, const Step*, float*, float*);
template void moves<20>(View<20>, int, const Placement*, const Step*, float*, float*);
template void swaps<4>(View<4>, int, const Exchange*, float*, bool);
template void swaps<20>(View<20>, int, const Exchange*, float*, bool);

// Integer exponents can be combined in any order; probabilities are combined
// with the base-2 scaling and original site's logarithm on the host.
template<int S> __global__ void sum_scale(View<S> v, const int* inward, int *power_sum, int groups) {
    const int chunk = blockIdx.x / groups, j = (blockIdx.x % groups) * blockDim.x + threadIdx.x;
    if (j >= v.p) return;
    const int r = chunk % 4, from = (chunk / 4) * THREADS;
    const Lane<S> a{v, r, j};
    int total = 0;
    for (int i = from; i < min(v.e, from + THREADS); ++i) {
        Column<S> z;
        total += exponent(a.complete(inward[i], z));
    }
    atomicAdd(power_sum + (size_t)r * v.p + j, total);
}
template<int S> __global__ void root_values(View<S> v, float* prob) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= v.p) return;
    for (int r = 0; r < 4; ++r) {
        const Lane<S> a{v, r, j};
        Column<S> top;
        a.complete(1, top);
        prob[(size_t)r * v.p + j] = dot(top, a.raw(0), v.model->pi);
    }
}
template<int S> void root(View<S> v, const int* inward, int* scale, float* prob) {
    check(cudaMemset(scale, 0, (size_t)4 * v.p * sizeof(int)));
    const int groups = (v.p + THREADS - 1) / THREADS;
    sum_scale<S><<<4 * groups * ((v.e + THREADS - 1) / THREADS), THREADS>>>(v, inward, scale, groups);
    check(cudaGetLastError());
    root_values<S><<<groups, THREADS>>>(v, prob);
    check(cudaGetLastError());
}

template<int S, bool joint> __global__ void edge_stats(View<S> v, int groups, int from, int rows,
                                                       const int* weight, double* partial) {
    constexpr int parts = joint ? S * S : 2;
    __shared__ float local[parts][THREADS];
    const int tid = threadIdx.x, j = (blockIdx.x % groups) * blockDim.x + tid;
    const int edge_rate = from + blockIdx.x / groups;
    const Lane<S> a{v, edge_rate % 4, j};
    if (j < v.p) {
        const auto& m = *v.model;
        int near = 2 * (edge_rate / 4) + 1;
        if (v.arcs[near].source >= v.n && v.arcs[near ^ 1].source < v.n) near ^= 1;
        Column<S> far;
        const float multiple = a.complete(near ^ 1, far);
        const auto z = a.raw(near);
        const float all = dot(far, z, m.pi);
        const float k = all > 0.0f ? (float)weight[j] * a.weight() / all : 0.0f;
        if constexpr (joint) {
            const auto b = a.raw(near ^ 1);
            #pragma unroll
            for (int s = 0; s < S; ++s) {
                #pragma unroll
                for (int c = 0; c < S; ++c) local[s * S + c][tid] = k * multiple * z.x[s] * b.x[c];
            }
        } else {
            Column<S> y;
            const int source = v.arcs[near].source;
            float change;
            if (source < v.n) {
                const int state = a.state(source);
                #pragma unroll
                for (int s = 0; s < S; ++s) y.x[s] = m.Q[s * (S + 1) + state];
                change = dot(far, y, m.pi);
            } else {
                apply(y, m.Q, far);
                change = dot(y, z, m.pi);
            }
            local[0][tid] = change * k;
            local[1][tid] = dot(far, z, m.exit) * k;
        }
    } else {
        #pragma unroll
        for (int i = 0; i < parts; ++i) local[i][tid] = 0.0f;
    }
    __syncthreads();
    // Each thread sums one component of one block, in ascending lane order.
    if (tid < parts * (THREADS / 16)) {
        const int s = tid % parts, first = (tid / parts) * 16;
        const int start = (blockIdx.x % groups) * blockDim.x + first;
        if (start >= v.p) return;
        double total = 0.0;
        #pragma unroll
        for (int i = 0; i < 16; ++i) total += local[s][first + i];
        partial[(size_t)(start / 16) * rows * parts + (edge_rate - from) * parts + s] = total;
    }
}
__global__ void total_stats(int n, int blocks, const double* partial, double* out, bool resume) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double total = resume ? out[i] : 0.0;
    for (int k = 0; k < blocks; ++k) total += partial[(size_t)k * n + i];
    out[i] = total;
}
template<int S> void slopes(View<S> v, const int* weight, bool joint, double* partial, size_t capacity,
                            double* out, bool resume) {
    const int groups = (v.p + THREADS - 1) / THREADS, blocks = v.pitch / 16;
    const int fields = joint ? S * S : 2;
    const int chunk = (int)std::min<size_t>(4 * v.e, capacity / blocks / fields);
    if (!chunk) throw std::logic_error("no space for an edge row");
    for (int from = 0; from < 4 * v.e;) {
        const int rows = std::min(4 * v.e - from, chunk);
        if (joint) {
            if constexpr (S == 4) edge_stats<S, true><<<rows * groups, THREADS>>>(v, groups, from, rows, weight, partial);
            else throw std::invalid_argument("joint scores require nucleotide data");
        } else edge_stats<S, false><<<rows * groups, THREADS>>>(v, groups, from, rows, weight, partial);
        check(cudaGetLastError());
        const int n = rows * fields;
        total_stats<<<1 + (n - 1) / THREADS, THREADS>>>(n, blocks, partial, out + (size_t)from * fields, resume);
        check(cudaGetLastError());
        from += rows;
    }
}
template void root<4>(View<4>, const int*, int*, float*);
template void root<20>(View<20>, const int*, int*, float*);
template void slopes<4>(View<4>, const int*, bool, double*, size_t, double*, bool);
template void slopes<20>(View<20>, const int*, bool, double*, size_t, double*, bool);

// Each thread follows one draw along consecutive sites. Several rows share
// the count load; no tensor-core rounding or contraction is allowed here.
constexpr int rows_per_thread = 8;

template<class Count> __global__ void add_draws(const Count* groups, const float* x, float* out,
                                               int rows, int draws, int stride, int from, int size) {
    const int batches = (draws + THREADS - 1) / THREADS;
    const int b = (blockIdx.x % batches) * THREADS + threadIdx.x;
    const int start = (blockIdx.x / batches) * rows_per_thread;
    if (b >= draws) return;
    float total[rows_per_thread]{};
    if (from) {
        #pragma unroll
        for (int i = 0; i < rows_per_thread; ++i) if (start + i < rows) total[i] = out[(size_t)(start + i) * draws + b];
    }
    #pragma unroll 4
    for (int c = 0; c < size; ++c) {
        const float n = (float)groups[(size_t)c * draws + b];
        #pragma unroll
        for (int i = 0; i < rows_per_thread; ++i) {
            if (start + i < rows) total[i] += n * x[(size_t)(start + i) * stride + c];
        }
    }
    #pragma unroll
    for (int i = 0; i < rows_per_thread; ++i) if (start + i < rows) out[(size_t)(start + i) * draws + b] = total[i];
}

template<class Count> void resample(const Count* groups, const float* x, float* out,
                                    int rows, int draws, int stride, int from, int size) {
    const int units = ((rows + rows_per_thread - 1) / rows_per_thread) * ((draws + THREADS - 1) / THREADS);
    add_draws<Count><<<units, THREADS>>>(groups, x, out, rows, draws, stride, from, size);
    check(cudaGetLastError());
}
template void resample(const uint8_t*, const float*, float*, int, int, int, int, int);
template void resample(const uint16_t*, const float*, float*, int, int, int, int, int);
template void resample(const float*, const float*, float*, int, int, int, int, int);

// Each independent group forms exactly one ordered block per 16 sites, then
// total_stats combines them across consecutive blocks as on the host. Only
// ratios cross back per site, for the host's own std::log implementation.
template<int D> __global__ void gradient_blocks(int pitch, int p, int rows, const int* count,
                                             const float* values, float* ratios, double* partial) {
    constexpr int components = D + D * (D + 1) / 2;
    constexpr int width = 16;
    constexpr int step = THREADS / width;
    __shared__ double score[D][THREADS];
    __shared__ int multiplicity[THREADS];
    const int groups = (p + THREADS - 1) / THREADS;
    const int k = blockIdx.x / groups, base = (blockIdx.x % groups) * THREADS;
    const int t = threadIdx.x, j = base + t;
    multiplicity[t] = j < p ? count[j] : 0;
    const float* x = cell<D + 1>(values, pitch, k, min(j, p - 1));
    const double ratio = *x;
    if (j < p) ratios[(size_t)k * p + j] = (float)ratio;
    // The host closes a block at its first nonpositive or NaN ratio.
    // Mask that lane and its successors in this block, not the next one.
    const unsigned invalid = __ballot_sync(~0u, !(ratio > 0.0));
    const unsigned prefix = ((2u << (t % width)) - 1u) << (t % warpSize / width * width);
    const bool active = j < p && !(invalid & prefix);
    #pragma unroll
    for (int i = 0; i < D; ++i) score[i][t] = active ? x[(i + 1) * width] / ratio : 0.0;
    __syncthreads();
    for (int u = t; u < components * step; u += THREADS) {
        const int field = u % components, first = u / components * width;
        if (base + first >= p) continue;
        int a = field, b = -1;
        if (field >= D) {
            a = 0;
            b = field - D;
            while (b > a) b -= ++a;
        }
        double y = 0.0;
        #pragma unroll
        for (int i = 0; i < width; ++i) {
            const int c = first + i;
            const double g = multiplicity[c] * score[a][c];
            y += b < 0 ? g : g * score[b][c];
        }
        partial[((size_t)((base + first) / width) * rows + k) * components + field] = y;
    }
}
template<int D> void gradients(int pitch, int p, int n, const int* counts, const float* values,
                               float* ratios, double* partial, double* total, bool resume) {
    const int blocks = n * ((p + THREADS - 1) / THREADS);
    gradient_blocks<D><<<blocks, THREADS>>>(pitch, p, n, counts, values, ratios, partial);
    check(cudaGetLastError());
    const int cells = n * (D + D * (D + 1) / 2);
    total_stats<<<(cells + THREADS - 1) / THREADS, THREADS>>>(cells, pitch / 16, partial, total, resume);
    check(cudaGetLastError());
}
template void gradients<1>(int, int, int, const int*, const float*, float*, double*, double*, bool);
template void gradients<3>(int, int, int, const int*, const float*, float*, double*, double*, bool);
template void gradients<5>(int, int, int, const int*, const float*, float*, double*, double*, bool);

#undef LOCAL
} // namespace cladon::pathml::device
