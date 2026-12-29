#pragma once
// =================================================================================================
// Zero-Toolkit C++20 CUDA Driver API Loader (dlopen("libcuda.so.1") — zero CUDA headers, zero nvcc)
// Shares the device primary context safely across threads via cuDevicePrimaryCtxRetain + cuCtxSetCurrent.
// =================================================================================================
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__linux__)
#include <dlfcn.h>
#endif

namespace cladon::cuda_drv {

using CUresult    = int;
using CUdevice    = int;
using CUcontext   = void*;
using CUmodule    = void*;
using CUfunction  = void*;
using CUstream    = void*;
using CUdeviceptr = std::uint64_t;

static constexpr CUresult CUDA_SUCCESS                        = 0;
static constexpr CUresult CUDA_ERROR_OUT_OF_MEMORY            = 2;
static constexpr CUresult CUDA_ERROR_NOT_INITIALIZED          = 3;
static constexpr CUresult CUDA_ERROR_STUB_LIBRARY             = 34;
static constexpr CUresult CUDA_ERROR_INSUFFICIENT_DRIVER      = 35;
static constexpr CUresult CUDA_ERROR_DEVICE_UNAVAILABLE       = 46;
static constexpr CUresult CUDA_ERROR_NO_DEVICE                = 100;
static constexpr CUresult CUDA_ERROR_INVALID_DEVICE           = 101;
static constexpr CUresult CUDA_ERROR_INVALID_IMAGE            = 200;
static constexpr CUresult CUDA_ERROR_NO_BINARY_FOR_GPU        = 209;
static constexpr CUresult CUDA_ERROR_JIT_COMPILER_NOT_FOUND   = 221;
static constexpr CUresult CUDA_ERROR_UNSUPPORTED_PTX_VERSION  = 222;
static constexpr CUresult CUDA_ERROR_OPERATING_SYSTEM         = 304;
static constexpr CUresult CUDA_ERROR_NOT_PERMITTED            = 800;
static constexpr CUresult CUDA_ERROR_NOT_SUPPORTED            = 801;
static constexpr CUresult CUDA_ERROR_SYSTEM_NOT_READY         = 802;
static constexpr CUresult CUDA_ERROR_SYSTEM_DRIVER_MISMATCH   = 803;
static constexpr CUresult CUDA_ERROR_COMPAT_NOT_SUPPORTED     = 804;
static constexpr CUresult CUDA_ERROR_MPS_CONNECTION_FAILED    = 805;
static constexpr int CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75;
static constexpr int CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR = 76;

struct Api {
    bool ok = false;
    // diag_code: 0=no_driver, 1=ok, 2=no_device, 3=init_or_ctx_fail, 4=sm_too_old
    int diag_code = 0;
    int sm_major = 0, sm_minor = 0;
    void* handle = nullptr;
    CUdevice dev = 0;
    CUcontext ctx = nullptr;

    CUresult (*cuInit)(unsigned int) = nullptr;
    CUresult (*cuDeviceGetCount)(int*) = nullptr;
    CUresult (*cuDeviceGet)(CUdevice*, int) = nullptr;
    CUresult (*cuDeviceGetAttribute)(int*, int, CUdevice) = nullptr;
    CUresult (*cuDevicePrimaryCtxRetain)(CUcontext*, CUdevice) = nullptr;
    CUresult (*cuCtxSetCurrent)(CUcontext) = nullptr;
    CUresult (*cuCtxSynchronize)() = nullptr;
    CUresult (*cuMemGetInfo_v2)(std::size_t*, std::size_t*) = nullptr;
    CUresult (*cuMemAlloc_v2)(CUdeviceptr*, std::size_t) = nullptr;
    CUresult (*cuMemFree_v2)(CUdeviceptr) = nullptr;
    CUresult (*cuMemHostAlloc)(void**, std::size_t, unsigned int) = nullptr;
    CUresult (*cuMemFreeHost)(void*) = nullptr;
    CUresult (*cuMemcpyHtoD_v2)(CUdeviceptr, const void*, std::size_t) = nullptr;
    CUresult (*cuMemcpyDtoH_v2)(void*, CUdeviceptr, std::size_t) = nullptr;
    CUresult (*cuMemsetD8_v2)(CUdeviceptr, unsigned char, std::size_t) = nullptr;
    CUresult (*cuMemsetD32_v2)(CUdeviceptr, unsigned int, std::size_t) = nullptr;
    CUresult (*cuModuleLoadData)(CUmodule*, const void*) = nullptr;
    CUresult (*cuModuleUnload)(CUmodule) = nullptr;
    CUresult (*cuModuleGetFunction)(CUfunction*, CUmodule, const char*) = nullptr;
    CUresult (*cuLaunchKernel)(
        CUfunction, unsigned int, unsigned int, unsigned int,
        unsigned int, unsigned int, unsigned int,
        unsigned int, CUstream, void**, void**
    ) = nullptr;
    CUresult (*cuGetErrorString)(CUresult, const char**) = nullptr;

    std::string err_str(CUresult r) const {
        const char* s = nullptr;
        if (cuGetErrorString && cuGetErrorString(r, &s) == CUDA_SUCCESS && s) return std::string(s);
        return "CUresult=" + std::to_string(r);
    }

    bool ensure_current() const {
        if (!ok || !ctx || !cuCtxSetCurrent) return false;
        return cuCtxSetCurrent(ctx) == CUDA_SUCCESS;
    }
};

inline const Api& get_api(int min_sm_major = 8) {
    static Api api;
    static std::once_flag once;
    std::call_once(once, [&]() {
#if defined(__linux__)
        void* h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (!h) h = dlopen("libcuda.so", RTLD_LAZY | RTLD_LOCAL);
        if (!h) return;
        auto fail_close = [&]() {
            dlclose(h);
            api = Api{};
        };
        auto sym = [&](auto& fn, const char* name, const char* fallback = nullptr) -> bool {
            void* p = dlsym(h, name);
            if (!p && fallback) p = dlsym(h, fallback);
            if (!p) return false;
            std::memcpy(&fn, &p, sizeof(p));
            return true;
        };
        if (!sym(api.cuInit, "cuInit") ||
            !sym(api.cuDeviceGetCount, "cuDeviceGetCount") ||
            !sym(api.cuDeviceGet, "cuDeviceGet") ||
            !sym(api.cuDeviceGetAttribute, "cuDeviceGetAttribute") ||
            !sym(api.cuDevicePrimaryCtxRetain, "cuDevicePrimaryCtxRetain") ||
            !sym(api.cuCtxSetCurrent, "cuCtxSetCurrent") ||
            !sym(api.cuCtxSynchronize, "cuCtxSynchronize") ||
            !sym(api.cuMemGetInfo_v2, "cuMemGetInfo_v2", "cuMemGetInfo") ||
            !sym(api.cuMemAlloc_v2, "cuMemAlloc_v2", "cuMemAlloc") ||
            !sym(api.cuMemFree_v2, "cuMemFree_v2", "cuMemFree") ||
            !sym(api.cuMemHostAlloc, "cuMemHostAlloc") ||
            !sym(api.cuMemFreeHost, "cuMemFreeHost") ||
            !sym(api.cuMemcpyHtoD_v2, "cuMemcpyHtoD_v2", "cuMemcpyHtoD") ||
            !sym(api.cuMemcpyDtoH_v2, "cuMemcpyDtoH_v2", "cuMemcpyDtoH") ||
            !sym(api.cuMemsetD8_v2, "cuMemsetD8_v2", "cuMemsetD8") ||
            !sym(api.cuMemsetD32_v2, "cuMemsetD32_v2", "cuMemsetD32") ||
            !sym(api.cuModuleLoadData, "cuModuleLoadData") ||
            !sym(api.cuModuleGetFunction, "cuModuleGetFunction") ||
            !sym(api.cuLaunchKernel, "cuLaunchKernel")) {
            fail_close();
            return;
        }
        sym(api.cuModuleUnload, "cuModuleUnload");
        sym(api.cuGetErrorString, "cuGetErrorString");

        if (api.cuInit(0) != CUDA_SUCCESS) { fail_close(); api.diag_code = 3; return; }
        int cnt = 0;
        if (api.cuDeviceGetCount(&cnt) != CUDA_SUCCESS || cnt <= 0) { fail_close(); api.diag_code = 2; return; }
        if (api.cuDeviceGet(&api.dev, 0) != CUDA_SUCCESS) { fail_close(); api.diag_code = 2; return; }
        int sm_maj = 0, sm_min = 0;
        if (api.cuDeviceGetAttribute(&sm_maj, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, api.dev) != CUDA_SUCCESS) { fail_close(); api.diag_code = 3; return; }
        api.cuDeviceGetAttribute(&sm_min, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, api.dev);
        if (sm_maj < 8) {
            fail_close();
            api.sm_major = sm_maj;
            api.sm_minor = sm_min;
            api.diag_code = 4;
            return;
        }
        api.sm_major = sm_maj;
        api.sm_minor = sm_min;
        if (api.cuDevicePrimaryCtxRetain(&api.ctx, api.dev) != CUDA_SUCCESS || !api.ctx) { fail_close(); api.diag_code = 3; return; }
        if (api.cuCtxSetCurrent(api.ctx) != CUDA_SUCCESS) { fail_close(); api.diag_code = 3; return; }
        api.handle = h;
        api.ok = true;
        api.diag_code = 1;
#endif
    });
    (void)min_sm_major;
    return api;
}

inline bool read_binary_file(const char* path, std::vector<char>& buf) {
    if (!path || !path[0]) return false;
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) return false;
    const auto sz = ifs.tellg();
    if (sz <= 0) return false;
    buf.resize((std::size_t)sz);
    ifs.seekg(0, std::ios::beg);
    return (bool)ifs.read(buf.data(), sz);
}

} // namespace cladon::cuda_drv
