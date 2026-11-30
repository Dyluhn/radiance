// exl3i_gf2.hip.h -- RDNA4 (gfx12) device implementation of the frozen T57b GF2-Conv-VdC codebook.
//
// Exact specification (common/exl3i_gf2.h, quant-map results/T57b/codebook.py):
//   idx12    = T(s) = T_HI[s >> 8] ^ T_LO[s & 0xFF]   (linear over GF(2), 0 diffs over all 65,536 states)
//   byte_off = 2 * idx12 = ((uint32_t)T_LO_U8[s & 0xFF] << 5) ^ (uint32_t)T_HI_B[s >> 8]
//   val16    = LUT4096[idx12] == *(const uint16_t*)((const uint8_t*)LUT4096 + byte_off)
//
// RDNA4 (gfx1201) microarchitectural layout (tuned across 25 variants on Radeon AI PRO R9700):
//   - T_LO_U8[256] (256 B = 2 L1D cache lines, aligned 128 B) + T_HI_B[256] (512 B = 4 L1D cache lines, aligned 128 B)
//     in __constant__ L1D (6 lines total, zero extra shift/add for LDS address, zero VGPR pressure).
//   - LUT4096[4096] (8,192 B = fits inside the existing 8 KiB decode epilogue LDS with zero extra LDS allocation)
//     preloaded once per workgroup via coalesced uint4 copies and read via packed v2u16 (ds_load_u16_d16 + d16_hi).
//   - Combined with EXL3I_GF2_DEC_PF = 2, this achieves 86 VGPRs (K4) / 90 VGPRs (fractional) with 0 spills,
//     6.3x faster than naive 12-popcount and ~442 GB/s on LM head K4 decode while matching mad f16 on T2 prefill.
#pragma once
#include <hip/hip_runtime.h>
#include <stdint.h>
#include "exl3i_gf2.h"

#ifndef EXL3I_GF2_DEC_PF
#define EXL3I_GF2_DEC_PF 2
#endif

static __device__ __constant__ __attribute__((aligned(128))) const uint8_t  exl3i_gf2_c_tlo_u8[256] = EXL3I_GF2_T_LO_U8_INIT;
static __device__ __constant__ __attribute__((aligned(128))) const uint16_t exl3i_gf2_c_thi_b[256]  = EXL3I_GF2_T_HI_B_INIT;
static __device__ __constant__ __attribute__((aligned(128))) const uint16_t exl3i_gf2_c_lut[4096]   = EXL3I_GF2_LUT4096_INIT;

static constexpr int EXL3I_GF2_LDS_BYTES = 8192;

static __device__ __forceinline__ void exl3i_gf2_lds_load(uint16_t* dst, int tid, int nth) {
  constexpr int N4 = EXL3I_GF2_LDS_BYTES / 16;
  uint4* d4 = reinterpret_cast<uint4*>(dst);
  const uint4* s4 = reinterpret_cast<const uint4*>(exl3i_gf2_c_lut);
  for (int i = tid; i < N4; i += nth) d4[i] = s4[i];
}

static __device__ __forceinline__ unsigned exl3i_gf2_byte_off(unsigned state) {
  const unsigned s = state & 0xFFFFu;
  return ((unsigned)exl3i_gf2_c_tlo_u8[s & 0xFFu] << 5) ^ (unsigned)exl3i_gf2_c_thi_b[s >> 8];
}

static __device__ __forceinline__ uint16_t exl3i_gf2_read_b(const uint16_t* base, unsigned byte_off) {
  return *reinterpret_cast<const uint16_t*>(reinterpret_cast<const unsigned char*>(base) + byte_off);
}

// Constant-only lookup (no LDS required; used by rerank, embed_exl3i, and standalone decode tests).
static __device__ __forceinline__ unsigned exl3i_gf2_val_u16_const(unsigned state) {
  return (unsigned)exl3i_gf2_read_b(exl3i_gf2_c_lut, exl3i_gf2_byte_off(state));
}

template <bool USE_LDS>
static __device__ __forceinline__ unsigned exl3i_gf2_val_u16(unsigned state, const uint16_t* gf2_lds) {
  const unsigned off = exl3i_gf2_byte_off(state);
  if constexpr (USE_LDS) return (unsigned)exl3i_gf2_read_b(gf2_lds, off);
  else return (unsigned)exl3i_gf2_read_b(exl3i_gf2_c_lut, off);
}

template <bool USE_LDS>
static __device__ __forceinline__ unsigned exl3i_gf2_pair(unsigned s0, unsigned s1, const uint16_t* gf2_lds) {
  typedef uint16_t v2u16 __attribute__((ext_vector_type(2)));
  const unsigned o0 = exl3i_gf2_byte_off(s0);
  const unsigned o1 = exl3i_gf2_byte_off(s1);
  if constexpr (USE_LDS) {
    return __builtin_bit_cast(unsigned, (v2u16){ exl3i_gf2_read_b(gf2_lds, o0), exl3i_gf2_read_b(gf2_lds, o1) });
  } else {
    return __builtin_bit_cast(unsigned, (v2u16){ exl3i_gf2_read_b(exl3i_gf2_c_lut, o0), exl3i_gf2_read_b(exl3i_gf2_c_lut, o1) });
  }
}

// Decode a full 8-element tile fragment (run 0 -> u[0], u[2]; run 1 -> u[1], u[3]).
template <bool USE_LDS>
static __device__ __forceinline__ void exl3i_gf2_tile8(unsigned p0, unsigned p1, unsigned p2, unsigned p3,
                                                       const uint16_t* gf2_lds, unsigned (&u)[4]) {
  typedef uint16_t v2u16 __attribute__((ext_vector_type(2)));
  const unsigned o0 = exl3i_gf2_byte_off(p0 & 0xFFFFu);
  const unsigned o1 = exl3i_gf2_byte_off(p0 >> 16);
  const unsigned o2 = exl3i_gf2_byte_off(p1 & 0xFFFFu);
  const unsigned o3 = exl3i_gf2_byte_off(p1 >> 16);
  const unsigned o4 = exl3i_gf2_byte_off(p2 & 0xFFFFu);
  const unsigned o5 = exl3i_gf2_byte_off(p2 >> 16);
  const unsigned o6 = exl3i_gf2_byte_off(p3 & 0xFFFFu);
  const unsigned o7 = exl3i_gf2_byte_off(p3 >> 16);
  if constexpr (USE_LDS) {
    u[0] = __builtin_bit_cast(unsigned, (v2u16){ exl3i_gf2_read_b(gf2_lds, o0), exl3i_gf2_read_b(gf2_lds, o1) });
    u[2] = __builtin_bit_cast(unsigned, (v2u16){ exl3i_gf2_read_b(gf2_lds, o2), exl3i_gf2_read_b(gf2_lds, o3) });
    u[1] = __builtin_bit_cast(unsigned, (v2u16){ exl3i_gf2_read_b(gf2_lds, o4), exl3i_gf2_read_b(gf2_lds, o5) });
    u[3] = __builtin_bit_cast(unsigned, (v2u16){ exl3i_gf2_read_b(gf2_lds, o6), exl3i_gf2_read_b(gf2_lds, o7) });
  } else {
    u[0] = __builtin_bit_cast(unsigned, (v2u16){ exl3i_gf2_read_b(exl3i_gf2_c_lut, o0), exl3i_gf2_read_b(exl3i_gf2_c_lut, o1) });
    u[2] = __builtin_bit_cast(unsigned, (v2u16){ exl3i_gf2_read_b(exl3i_gf2_c_lut, o2), exl3i_gf2_read_b(exl3i_gf2_c_lut, o3) });
    u[1] = __builtin_bit_cast(unsigned, (v2u16){ exl3i_gf2_read_b(exl3i_gf2_c_lut, o4), exl3i_gf2_read_b(exl3i_gf2_c_lut, o5) });
    u[3] = __builtin_bit_cast(unsigned, (v2u16){ exl3i_gf2_read_b(exl3i_gf2_c_lut, o6), exl3i_gf2_read_b(exl3i_gf2_c_lut, o7) });
  }
}
