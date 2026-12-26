#pragma once
#include <limits>

namespace cladon::pathml::spectral {

// Compile-time Newton cube root (standard C++20 constexpr in both g++ and nvcc).
constexpr float cbrt_ce(float x) {
    double y = 0.01;
    for (int i = 0; i < 32; ++i) y = (2.0 * y + (double)x / (y * y)) / 3.0;
    return (float)y;
}

// Derived IEEE-754 binary32 3rd-order Lagrange remainder bound (6 * eps_f32)^(1/3) = 0.0089435f:
// both CPU and CUDA backends share this exact dimensionless Taylor-2 short-branch crossover.
inline constexpr float short_radius = cbrt_ce(6.0f * std::numeric_limits<float>::epsilon());
inline constexpr float rounding_bias = 12582912.0f; // 1.5 * 2^23

// Reduce x to x = n ln(2) + r, |r| <= ln(2)/2. Evaluate expm1(r) to
// degree six. F is a CPU vector of sites or one scalar GPU site.
template<class F>
#ifdef __CUDACC__
__device__ __forceinline__
#else
__attribute__((always_inline)) inline
#endif
void reduce(const F& arg, F& n, F& q0) {
    const F lo = F{} - 87.0f; // ceil(log(smallest normal float))
    const F x = arg > lo ? arg : lo;
    const F big = F{} + rounding_bias;
    n = (x * 1.44269504f + big) - big;
    const F r = (x - n * 0.693359375f) + n * 2.12194440e-4f;
    q0 = r * (1.0f + r * (1.0f / 2 + r * (1.0f / 6 + r * (1.0f / 24 + r * (1.0f / 120 + r * (1.0f / 720))))));
}

} // namespace cladon::pathml::spectral
