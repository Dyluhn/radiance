// exl3i_chain.hip.h -- chained launch wait/done for exl3i device kernels (RadKernelChainFn, abi/rad_abi.h).
// Matches libr4d/r4d_chain.h: any kernel whose mangled symbol contains "r4dchain" receives a record at
// RAD_CHAIN_KARG_OFF and drops its AQL barrier bit; exl3i_chain_wait() invalidates both vector and scalar
// caches (so rad_kernel_chain returns 2), and every block reaches exl3i_chain_done() exactly once.
#pragma once
#include <hip/hip_runtime.h>
#include "rad_abi.h"

struct r4dchain       { static constexpr bool on = true;  static constexpr bool wait = true;  static constexpr bool done = true;  };
struct r4dchain_ord   { static constexpr bool on = true;  static constexpr bool wait = false; static constexpr bool done = true;  };
struct Exl3iUnchained { static constexpr bool on = false; static constexpr bool wait = false; static constexpr bool done = false; };

struct Exl3iChainRec {
    unsigned long long  magic, target;
    unsigned long long* ctr;
    unsigned long long  check;
};

static __device__ __forceinline__ const Exl3iChainRec* exl3i_chain_rec() {
    const Exl3iChainRec* r = (const Exl3iChainRec*)((const char*)__builtin_amdgcn_kernarg_segment_ptr() +
                                                    RAD_CHAIN_KARG_OFF);
    const unsigned long long magic = r->magic, target = r->target, check = r->check;
    const unsigned long long* ctr = r->ctr;
    if (magic != RAD_CHAIN_MAGIC ||
        check != (magic ^ target ^ (unsigned long long)(uintptr_t)ctr ^ RAD_CHAIN_CHECK))
        return nullptr;
    return r;
}

static __device__ __forceinline__ bool exl3i_chain_wait() {
    const Exl3iChainRec* r = exl3i_chain_rec();
    if (!r) return false;
    if (threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0) {
        const unsigned long long target = r->target;
        unsigned long long* ctr = r->ctr;
        const unsigned nblk = gridDim.x * gridDim.y * gridDim.z;
        int n = 0;
        while (__hip_atomic_load(ctr, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < target) {
            if (n < 8) {
                __builtin_amdgcn_s_sleep(1);
                ++n;
            } else if (nblk <= 16) {
                __builtin_amdgcn_s_sleep(1);
            } else if (nblk <= 64) {
                __builtin_amdgcn_s_sleep(4);
            } else {
                __builtin_amdgcn_s_sleep(16);
            }
        }
    }
    __syncthreads();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    asm volatile("s_dcache_inv" ::: "memory");
    return true;
}

static __device__ __forceinline__ void exl3i_chain_done() {
    const Exl3iChainRec* r = exl3i_chain_rec();
    if (!r) return;
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    if (threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0)
        __hip_atomic_fetch_add(r->ctr, 1ull, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
}
