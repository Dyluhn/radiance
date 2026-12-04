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
#ifndef EXL3I_GF2_VPERM
#define EXL3I_GF2_VPERM 1
#endif

static __device__ __constant__ __attribute__((aligned(128))) const uint8_t  exl3i_gf2_c_tlo_u8[256] = EXL3I_GF2_T_LO_U8_INIT;
static __device__ __constant__ __attribute__((aligned(128))) const uint16_t exl3i_gf2_c_thi_b[256]  = EXL3I_GF2_T_HI_B_INIT;
static __device__ __constant__ __attribute__((aligned(128))) const uint16_t exl3i_gf2_c_lut[4096]   = EXL3I_GF2_LUT4096_INIT;

static constexpr int EXL3I_GF2_LDS_BYTES = 8192;
static constexpr int EXL3I_GF2_FULL_LDS_BYTES = 8960;  // 8192 B LUT4096 + 256 B T_LO_U8 + 512 B T_HI_B

// Preload LUT4096 (8192 B) + T_LO_U8 (256 B) + T_HI_B (512 B) = 8960 B into LDS.
static __device__ __forceinline__ void exl3i_gf2_full_lds_load(uint16_t* dst, int tid, int nth) {
  uint4* d4 = reinterpret_cast<uint4*>(dst);
  const uint4* s_lut = reinterpret_cast<const uint4*>(exl3i_gf2_c_lut);
  for (int i = tid; i < 512; i += nth) d4[i] = s_lut[i];
  const uint4* s_tlo = reinterpret_cast<const uint4*>(exl3i_gf2_c_tlo_u8);
  if (tid < 16) d4[512 + tid] = s_tlo[tid];
  const uint4* s_thi = reinterpret_cast<const uint4*>(exl3i_gf2_c_thi_b);
  if (tid < 32) d4[528 + tid] = s_thi[tid];
}

static __device__ __forceinline__ unsigned exl3i_gf2_byte_off_lds(unsigned state, const uint16_t* gf2_lds) {
  const uint8_t*  lds_tlo = reinterpret_cast<const uint8_t*>(gf2_lds) + 8192;
  const uint16_t* lds_thi = reinterpret_cast<const uint16_t*>(lds_tlo + 256);
  const unsigned s = state & 0xFFFFu;
  return ((unsigned)lds_tlo[s & 0xFFu] << 5) ^ (unsigned)lds_thi[s >> 8];
}

// Zero-L1D SWAR 4-state GF(2) linear transform via AMDGCN v_perm_b32 (0 diffs across all 65,536 states).
// Splits 16-bit state s into 6 bit-groups:
//   a=s[2:0] (3b), b=s[4:3] (2b), c=s[7:5] (3b), d=s[10:8] (3b), e=s[13:11] (3b), f=s[15:14] (2b).
// Because T(s) is upper-triangular over GF(2), lo8 = byte_off[7:0] depends ONLY on {c,d,e,f} (4 v_perm),
// while hi8 = byte_off[15:8] depends on {a,b,c,d,e,f} (6 v_perm). All 17 table words stay in SGPRs,
// replacing 16 scattered L1D VMEM loads per 8-element tile with pure VALU instructions.
static __device__ __forceinline__ void exl3i_gf2_byte_off4_pairs(unsigned p01, unsigned p23,
                                                                 unsigned& o0, unsigned& o1,
                                                                 unsigned& o2, unsigned& o3) {
  static constexpr unsigned kHI_A_0 = 0x18081000u, kHI_A_1 = 0x04140C1Cu;
  static constexpr unsigned kHI_B_0 = 0x010F0E00u;
  static constexpr unsigned kHI_C_0 = 0x041A1E00u, kHI_C_1 = 0x001E1A04u;
  static constexpr unsigned kHI_D_0 = 0x1B081300u, kHI_D_1 = 0x1D0E1506u;
  static constexpr unsigned kHI_E_0 = 0x04060200u, kHI_E_1 = 0x10121614u;
  static constexpr unsigned kHI_F_0 = 0x100D1D00u;
  static constexpr unsigned kLO_C_0 = 0x40C08000u, kLO_C_1 = 0x20A0E060u;
  static constexpr unsigned kLO_D_0 = 0x28381000u, kLO_D_1 = 0x74644C5Cu;
  static constexpr unsigned kLO_E_0 = 0xBEF04E00u, kLO_E_1 = 0x9ED06E20u;
  static constexpr unsigned kLO_F_0 = 0xA0DC7C00u;

  const unsigned p_lo = __builtin_amdgcn_perm(p23, p01, 0x06040200u);
  const unsigned p_hi = __builtin_amdgcn_perm(p23, p01, 0x07050301u);

  const unsigned a = p_lo & 0x07070707u;
  const unsigned b = (p_lo >> 3) & 0x03030303u;
  const unsigned c = (p_lo >> 5) & 0x07070707u;
  const unsigned d = p_hi & 0x07070707u;
  const unsigned e = (p_hi >> 3) & 0x07070707u;
  const unsigned f = (p_hi >> 6) & 0x03030303u;

  const unsigned lc = __builtin_amdgcn_perm(kLO_C_1, kLO_C_0, c);
  const unsigned ld = __builtin_amdgcn_perm(kLO_D_1, kLO_D_0, d);
  const unsigned le = __builtin_amdgcn_perm(kLO_E_1, kLO_E_0, e);
  const unsigned lf = __builtin_amdgcn_perm(0u,      kLO_F_0, f);
  const unsigned lo8 = (lc ^ ld ^ le) ^ lf;

  const unsigned ha = __builtin_amdgcn_perm(kHI_A_1, kHI_A_0, a);
  const unsigned hb = __builtin_amdgcn_perm(0u,      kHI_B_0, b);
  const unsigned hc = __builtin_amdgcn_perm(kHI_C_1, kHI_C_0, c);
  const unsigned hd = __builtin_amdgcn_perm(kHI_D_1, kHI_D_0, d);
  const unsigned he = __builtin_amdgcn_perm(kHI_E_1, kHI_E_0, e);
  const unsigned hf = __builtin_amdgcn_perm(0u,      kHI_F_0, f);
  const unsigned hi8 = (ha ^ hb ^ hc) ^ (hd ^ he ^ hf);

  o0 = __builtin_amdgcn_perm(hi8, lo8, 0x0C0C0400u);
  o1 = __builtin_amdgcn_perm(hi8, lo8, 0x0C0C0501u);
  o2 = __builtin_amdgcn_perm(hi8, lo8, 0x0C0C0602u);
  o3 = __builtin_amdgcn_perm(hi8, lo8, 0x0C0C0703u);
}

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
// GF2_MODE: 0 = L1D T_LO/T_HI + LUT(LDS/const), 1 = v_perm_b32 + LUT(LDS/const), 2 = FULL LDS (T_LO+T_HI+LUT in LDS).
template <bool USE_LDS, int GF2_MODE = (EXL3I_GF2_VPERM != 0 ? 1 : 0)>
static __device__ __forceinline__ void exl3i_gf2_tile8(unsigned p0, unsigned p1, unsigned p2, unsigned p3,
                                                       const uint16_t* gf2_lds, unsigned (&u)[4]) {
  typedef uint16_t v2u16 __attribute__((ext_vector_type(2)));
  unsigned o0, o1, o2, o3, o4, o5, o6, o7;
  if constexpr (GF2_MODE == 1) {
    exl3i_gf2_byte_off4_pairs(p0, p1, o0, o1, o2, o3);
    exl3i_gf2_byte_off4_pairs(p2, p3, o4, o5, o6, o7);
  } else if constexpr (GF2_MODE == 2 && USE_LDS) {
    o0 = exl3i_gf2_byte_off_lds(p0 & 0xFFFFu, gf2_lds);
    o1 = exl3i_gf2_byte_off_lds(p0 >> 16, gf2_lds);
    o2 = exl3i_gf2_byte_off_lds(p1 & 0xFFFFu, gf2_lds);
    o3 = exl3i_gf2_byte_off_lds(p1 >> 16, gf2_lds);
    o4 = exl3i_gf2_byte_off_lds(p2 & 0xFFFFu, gf2_lds);
    o5 = exl3i_gf2_byte_off_lds(p2 >> 16, gf2_lds);
    o6 = exl3i_gf2_byte_off_lds(p3 & 0xFFFFu, gf2_lds);
    o7 = exl3i_gf2_byte_off_lds(p3 >> 16, gf2_lds);
  } else {
    o0 = exl3i_gf2_byte_off(p0 & 0xFFFFu);
    o1 = exl3i_gf2_byte_off(p0 >> 16);
    o2 = exl3i_gf2_byte_off(p1 & 0xFFFFu);
    o3 = exl3i_gf2_byte_off(p1 >> 16);
    o4 = exl3i_gf2_byte_off(p2 & 0xFFFFu);
    o5 = exl3i_gf2_byte_off(p2 >> 16);
    o6 = exl3i_gf2_byte_off(p3 & 0xFFFFu);
    o7 = exl3i_gf2_byte_off(p3 >> 16);
  }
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

// Direct 8-state overload avoiding redundant perm pack/unpack when states are already in st0[4], st1[4].
template <bool USE_LDS, int GF2_MODE = (EXL3I_GF2_VPERM != 0 ? 1 : 0)>
static __device__ __forceinline__ void exl3i_gf2_tile8_st(const unsigned (&st0)[4], const unsigned (&st1)[4],
                                                          const uint16_t* gf2_lds, unsigned (&u)[4]) {
  if constexpr (GF2_MODE == 1) {
    const unsigned p0 = __builtin_amdgcn_perm(st0[1], st0[0], 0x05040100u);
    const unsigned p1 = __builtin_amdgcn_perm(st0[3], st0[2], 0x05040100u);
    const unsigned p2 = __builtin_amdgcn_perm(st1[1], st1[0], 0x05040100u);
    const unsigned p3 = __builtin_amdgcn_perm(st1[3], st1[2], 0x05040100u);
    exl3i_gf2_tile8<USE_LDS, 1>(p0, p1, p2, p3, gf2_lds, u);
  } else {
    typedef uint16_t v2u16 __attribute__((ext_vector_type(2)));
    unsigned o0, o1, o2, o3, o4, o5, o6, o7;
    if constexpr (GF2_MODE == 2 && USE_LDS) {
      o0 = exl3i_gf2_byte_off_lds(st0[0], gf2_lds);
      o1 = exl3i_gf2_byte_off_lds(st0[1], gf2_lds);
      o2 = exl3i_gf2_byte_off_lds(st0[2], gf2_lds);
      o3 = exl3i_gf2_byte_off_lds(st0[3], gf2_lds);
      o4 = exl3i_gf2_byte_off_lds(st1[0], gf2_lds);
      o5 = exl3i_gf2_byte_off_lds(st1[1], gf2_lds);
      o6 = exl3i_gf2_byte_off_lds(st1[2], gf2_lds);
      o7 = exl3i_gf2_byte_off_lds(st1[3], gf2_lds);
    } else {
      o0 = exl3i_gf2_byte_off(st0[0]);
      o1 = exl3i_gf2_byte_off(st0[1]);
      o2 = exl3i_gf2_byte_off(st0[2]);
      o3 = exl3i_gf2_byte_off(st0[3]);
      o4 = exl3i_gf2_byte_off(st1[0]);
      o5 = exl3i_gf2_byte_off(st1[1]);
      o6 = exl3i_gf2_byte_off(st1[2]);
      o7 = exl3i_gf2_byte_off(st1[3]);
    }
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
}
