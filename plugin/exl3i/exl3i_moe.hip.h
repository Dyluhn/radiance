// exl3i_moe.hip.h -- the routed-expert GEMMs (moe_exl3_gate_up, moe_exl3_down; include/exl3i_moe_abi.h) over exl3i
// experts on gfx1201's f16 matrix cores, with the trellis decode a template parameter R, a rate policy
// (exl3i_rate.hip.h) -- THE CODEBOOK HOOK: nothing in this file knows a codebook. Included by a codebook's translation
// unit (exl3i_moe_mad.hip / exl3i_moe_gf2.hip), which instantiates it and exports the launch.
//
// Optimized for both TP=1 and TP=2 decode & prefill:
//   * 2-level wave32 prefix-scan units kernel + scratch-backed Split-K arrival counter zeroing;
//   * R::K4 3-word buffer loads (sharing middle word) + nontemporal weight loads on decode;
//   * Cross-WG Split-K (KS) on small-grid decode + single-row v_dot2_f32_f16 (DOT) fast path whenever r1 - rc == 1;
//   * NPW=1 (8 waves / 256 threads) on MATS=1 (down / up) for 2x faster GF2 LUT preload & higher occupancy;
//   * Double-buffered activation LDS staging (ALDS) on prefill (MT > 1) cutting VGPRs and redundant A traffic;
//   * r4dchain chained decode kernels (exl3i_chain.hip.h) eliminating inter-dispatch AQL barrier bubbles.
#pragma once
#include <hip/hip_runtime.h>
#include <stdint.h>
#include <atomic>
#include <mutex>

#include "exl3r4d_common.hip.h"
#include "exl3i_rate.hip.h"
#include "exl3i_moe_dev.h"
#include "exl3i_chain.hip.h"

#ifndef EXL3I_MOE_NPW_GU      // column tiles a wave for MATS=2 (gate_up) decode/MT=2: 8 waves (256 threads)
#define EXL3I_MOE_NPW_GU 2
#endif
#ifndef EXL3I_MOE_NPW_GU_DOT  // column tiles a wave for MATS=2 (gate_up) DOT (M=1): 8 waves (256 threads -> half LUT/kpart traffic!)
#define EXL3I_MOE_NPW_GU_DOT 2
#endif
#ifndef EXL3I_MOE_NPW_GU_PF4  // column tiles a wave for MATS=2 (gate_up) MT=4 prefill (M>=512): 16 waves (+12.8%)
#define EXL3I_MOE_NPW_GU_PF4 1
#endif
#ifndef EXL3I_MOE_NPW_DN_DEC  // column tiles a wave for MATS=1 (down/up) small decode: 8 waves (256 threads) at NPW=1
#define EXL3I_MOE_NPW_DN_DEC 1
#endif
#ifndef EXL3I_MOE_NPW_DN_PF   // column tiles a wave for MATS=1 (down/up) larger decode & prefill: 4 waves (128 threads)
#define EXL3I_MOE_NPW_DN_PF 2
#endif
#ifndef EXL3I_MOE_PF          // load stages of the K loop
#define EXL3I_MOE_PF 2
#endif
#ifndef EXL3I_MOE_ALDS        // double-buffered LDS activation staging on large prefill (MT >= 4)
#define EXL3I_MOE_ALDS 0
#endif
#ifndef EXL3I_MOE_NT          // nontemporal weight loads on single-tile decode (0 keeps L2 reuse across C>1)
#define EXL3I_MOE_NT 0
#endif
#ifndef EXL3I_MOE_DEC_GF2_LDS // preload GF2 LUT4096 into LDS on single-tile decode
#define EXL3I_MOE_DEC_GF2_LDS 1
#endif
#ifndef EXL3I_MOE_PF_GF2_LDS  // preload GF2 LUT4096 into LDS on prefill (MT > 1)
#define EXL3I_MOE_PF_GF2_LDS 1
#endif
#ifndef EXL3I_MOE_LB_MIN      // min WGs/CU hint for decode (0 = default)
#define EXL3I_MOE_LB_MIN 0
#endif
#ifndef EXL3I_MOE_WPE_DEC     // amdgpu_waves_per_eu hint on decode (10 = <=144 VGPRs on gfx1201)
#define EXL3I_MOE_WPE_DEC 10
#endif
#ifndef EXL3I_MOE_WPE_PF      // amdgpu_waves_per_eu hint on prefill (0 = default)
#define EXL3I_MOE_WPE_PF 0
#endif
#ifndef EXL3I_MOE_GF2_DEC     // GF2 mode for decode (MT=1): 0=L1D, 1=v_perm POS[2048], 2=FULL_LDS, 3=HYB6/2, 4=HYB4/4
#define EXL3I_MOE_GF2_DEC 1
#endif
#ifndef EXL3I_MOE_GF2_PF2     // GF2 mode for medium prefill (MT=2): 0=L1D, 1=v_perm POS[2048], 2=FULL_LDS, 4=HYB4/4
#define EXL3I_MOE_GF2_PF2 1
#endif
#ifndef EXL3I_MOE_GF2_PF4     // GF2 mode for large prefill (MT=4): 0=L1D, 1=v_perm POS[2048], 2=FULL_LDS, 4=HYB4/4
#define EXL3I_MOE_GF2_PF4 1
#endif
#ifndef EXL3I_MOE_INLINE_UNITS // inline 2-level wave32 unit scan on single-tile decode (eliminates units launch & barrier)
#define EXL3I_MOE_INLINE_UNITS 1
#endif

// ----------------------------------------------------------------------------- the unit table, and the zero rows
// Workgroup 0: units from expert_offset via 2-level wave32 scan (and zeroes kctr when KS > 1).
// Workgroups 1..: rows [8 (b - 1), 8 b) zeroed when no expert owns them (i < off[0] or i >= off[n_expert]).
static __device__ __forceinline__ void exl3i_moe_units_body(const Exl3iMoe& q) {
  const Exl3r4dGemm& p = q.q.g;
  const int tid = (int)threadIdx.x;
  const int ne = p.n_expert, rw = q.rw;
  if (blockIdx.x > 0) {
    const int row = ((int)blockIdx.x - 1) * 8 + tid / WAVE32, l = tid % WAVE32;
    if (row >= p.T) return;
    const int o0 = p.off[0], o1 = p.off[ne];
    if (row >= o0 && row < o1) return;
    unsigned short* yr = (unsigned short*)p.y + (size_t)row * p.y_pitch;
    for (int c = 0; c < p.y_cols; c += 128) *(v2u*)(yr + c + 4 * l) = (v2u)(0u);
    return;
  }
  if (q.q.ksn > 1 && q.q.kctr) {
    const int nctr = q.max_units * (p.y_cols / 128);
    for (int i = tid; i < nctr; i += 256) q.q.kctr[i] = 0u;
  }
  const int lane = tid & 31, wave = tid >> 5;
  const int C = (ne + 255) / 256;
  int sum = 0;
  for (int i = 0; i < C; i++) {
    const int e = tid * C + i;
    if (e < ne) {
      const int len = p.off[e + 1] - p.off[e];
      if (len > 0) sum += (len + rw - 1) / rw;
    }
  }
  int inc = sum;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const int up = __shfl_up(inc, off, 32);
    if (lane >= off) inc += up;
  }
  const int excl = inc - sum;
  __shared__ int s_wave[8];
  if (lane == 31) s_wave[wave] = inc;
  __syncthreads();
  int wbase = 0;
#pragma unroll
  for (int w = 0; w < 8; w++) wbase += (w < wave) ? s_wave[w] : 0;
  int base = wbase + excl;
  if (tid == 255) q.units[0] = min(base + sum, q.max_units);
  for (int i = 0; i < C; i++) {
    const int e = tid * C + i;
    if (e >= ne) break;
    const int o = p.off[e], o1 = p.off[e + 1];
    for (int r = o; r < o1; r += rw) {
      if (base >= q.max_units) break;   // a malformed offset table: never past the scratch
      int* u = q.units + EXL3I_MOE_UNIT_HEAD + 4 * base;
      u[0] = e;
      u[1] = r;
      u[2] = min(r + rw, o1);
      u[3] = 0;
      base++;
    }
  }
}

template <class CH>
static __global__ void __launch_bounds__(256) exl3i_moe_units_kernel(Exl3iMoe q) {
  if constexpr (CH::wait) exl3i_chain_wait();
  exl3i_moe_units_body(q);
  if constexpr (CH::done) exl3i_chain_done();
}

// ----------------------------------------------------------------------------- the input rotation of a unit's rows
// Rotates 128-feature blocks [kb0, kb1) of rows [rc, rc + nrows) into xr[row][mat * cols + kb * 128].
template <int MATS, bool GATHER = (MATS == 2), bool NT_STORE = false>
static __device__ __forceinline__ void moe_rotate(const Exl3r4dGemm& p, const Planes& w, int rc, int nrows, int wave,
                                                  int nwaves, int lane, int kb0, int kb1) {
  constexpr int NB = 4;
  typedef const __attribute__((address_space(1))) v2u* gv2;
  const int blocks = kb1 - kb0, per_row = MATS * blocks, tasks = nrows * per_row;
  const gu8 xb = (gu8)(const unsigned char*)p.x;
  _Float16* xo = (_Float16*)p.xr;
  for (int t0 = wave; t0 < tasks; t0 += NB * nwaves) {
    int bi[NB], bm[NB], bk[NB], bt[NB];
    v2u bx[NB], bs[NB];
#pragma unroll
    for (int b = 0; b < NB; b++) {
      const int t1 = t0 + b * nwaves, tsk = t1 < tasks ? t1 : t0;
      bi[b] = tsk / per_row;
      const int rem = tsk - bi[b] * per_row;
      bm[b] = rem / blocks;
      bk[b] = rem - bm[b] * blocks + kb0;
      bt[b] = p.sorted[rc + bi[b]];
    }
#pragma unroll
    for (int b = 0; b < NB; b++) {
      const int xrow = GATHER ? min(bt[b] / p.top_k, p.n_tok - 1) : rc + bi[b];
      bx[b] = *(gv2)(xb + ((size_t)(bt[b] >= 0 ? xrow : 0) * p.x_pitch + bk[b] * 128 + 4 * lane) * 2);
      bs[b] = *(gv2)((gu8)(const unsigned char*)(bm[b] ? w.suh1 : w.suh) + (size_t)(bk[b] * 128 + 4 * lane) * 2);
    }
#pragma unroll
    for (int b = 0; b < NB; b++)
      if (t0 + b * nwaves < tasks) {   // wave-uniform
        const v2u o = bt[b] >= 0 ? rotate128_math(bx[b], bs[b], p.x_bf16 == 0, lane) : (v2u)(0u);
        v2u* const dst = (v2u*)(xo + (size_t)(rc + bi[b]) * p.xr_pitch + bm[b] * w.cols + bk[b] * 128 + 4 * lane);
        if constexpr (NT_STORE) __builtin_nontemporal_store(o, dst);
        else *dst = o;
      }
  }
}

// The prefill / medium-batch rotation: one workgroup a unit, before the GEMM (stream-ordered or chained).
template <int MATS, bool GATHER = (MATS == 2), bool NT_STORE = false, class CH = Exl3iUnchained>
static __global__ void __launch_bounds__(256) exl3i_moe_prep_kernel(Exl3iMoe q) {
  if constexpr (CH::wait) exl3i_chain_wait();
  const Exl3r4dGemm& p = q.q.g;
  const int u = (int)blockIdx.x;
  if (u < __builtin_amdgcn_readfirstlane(q.units[0])) {
    const int* un = q.units + EXL3I_MOE_UNIT_HEAD + 4 * u;
    const int e = __builtin_amdgcn_readfirstlane(un[0]), rc = __builtin_amdgcn_readfirstlane(un[1]);
    const int r1 = __builtin_amdgcn_readfirstlane(un[2]);
    const Planes w = planes_of(p, e);
    const int lane = (int)threadIdx.x % WAVE32;
    const int wave = __builtin_amdgcn_readfirstlane((int)threadIdx.x / WAVE32);
    moe_rotate<MATS, GATHER, NT_STORE>(p, w, rc, r1 - rc, wave, 256 / WAVE32, lane, 0, w.cols / 128);
  }
  if constexpr (CH::done) exl3i_chain_done();
}

static __device__ __forceinline__ void* rfl_ptr(const void* p) {
  const uint64_t v = reinterpret_cast<uintptr_t>(p);
  const uint32_t lo = __builtin_amdgcn_readfirstlane((uint32_t)v);
  const uint32_t hi = __builtin_amdgcn_readfirstlane((uint32_t)(v >> 32));
  return reinterpret_cast<void*>((uint64_t)lo | ((uint64_t)hi << 32));
}

// Compact 1-row epilogue for DOT=true (M==1, only nl==0 i.e. lanes 0 & 16 active): uses only 1280 B LDS
// instead of 20480 B (doubling gate_up C=1 occupancy to 6 WGs/WGP!) and is bit-identical to epilogue_block.
template <int NPW, int MATS, bool UP = false>
static __device__ __forceinline__ void epilogue_dot_1row(const Exl3r4dGemm& p, const Planes& w, const v8f (&acc)[NPW],
                                                         int col_local, int lane, int cb, int rc, float* lds) {
  constexpr float RS = 0.08838834764831845f;
  constexpr int OPW = epi_opw<NPW, MATS>();
  const int h = lane >> 4, nl = lane & 15;
  const int width = MATS == 2 ? w.rows / 2 : w.rows;
  const bool writer = col_local * OPW < 8;
  const float sgn_h = h ? -1.f : 1.f;
  const bool li0 = p.sorted[rc] >= 0;
  float* const xs = lds;  // [8 * MATS tiles][2 halves][8 floats] = 1024 B (MATS=2) or 512 B (MATS=1)
#pragma unroll
  for (int j = 0; j < NPW; j++) {
    float v[8];
#pragma unroll
    for (int e = 0; e < 8; e++) v[e] = acc[j][e];
    had16_lane(v, sgn_h);
    if (nl == 0) lds_put(xs + (col_local * NPW + j) * 16 + h * 8, v);
  }
  lds_barrier();
  auto had_tiles_1r = [&](const float* base, int t, float (&out)[8]) {
#pragma unroll
    for (int e = 0; e < 8; e++) out[e] = 0.f;
#pragma unroll
    for (int t2 = 0; t2 < 8; t2++) {
      const float sg = (__builtin_popcount(t & t2) & 1) ? -1.f : 1.f;
      const v4f a = *(const v4f*)(base + t2 * 16 + h * 8);
      const v4f b = *(const v4f*)(base + t2 * 16 + h * 8 + 4);
#pragma unroll
      for (int e = 0; e < 4; e++) {
        out[e] = fmaf(sg, a[e], out[e]);
        out[4 + e] = fmaf(sg, b[e], out[4 + e]);
      }
    }
  };
  _Float16* const hst = reinterpret_cast<_Float16*>((unsigned char*)lds + 1024);
  if (writer && nl == 0) {
    for (int o = 0; o < OPW; o++) {
      const int t = col_local * OPW + o;
      const int n0 = cb * 128 + 16 * t + 8 * h;
      if constexpr (MATS == 2) {
        float g[8], u[8], sg[8], su[8];
        had_tiles_1r(xs, t, g);
        had_tiles_1r(xs + 8 * 16, t, u);
        load_h8(w.svh + n0, sg);
        load_h8(w.svh + width + n0, su);
        union { _Float16 hv[8]; v4u u; } out;
#pragma nounroll
        for (int e = 0; e < 8; e++) {
          float gv = (g[e] * RS) * sg[e], uv = (u[e] * RS) * su[e];
          if (p.limit > 0.0f) {
            gv = fminf(gv, p.limit);
            uv = fminf(fmaxf(uv, -p.limit), p.limit);
          }
          const float av = p.glu ? 0.5f * gv * (1.0f + tanhf(0.7978845608028654f * (gv + 0.044715f * gv * gv * gv)))
                                 : gv * (1.0f / (1.0f + expf(-gv)));
          out.hv[e] = li0 ? (_Float16)(av * uv) : (_Float16)0.f;
        }
        if (p.h_rot) *(v4u*)(hst + 16 * t + 8 * h) = out.u;
        else st_row<kStH>((_Float16*)p.y + (size_t)rc * p.y_pitch + n0, out.u);
      } else {
        float r[8], sv[8];
        had_tiles_1r(xs, t, r);
        load_h8(w.svh + n0, sv);
        if constexpr (UP) {
          union { _Float16 hv[8]; v4u u; } oh;
#pragma unroll
          for (int e = 0; e < 8; e++) {
            float v = (r[e] * RS) * sv[e];
            if (p.glu == 2) v = v > 0.0f ? fminf(v * v, 65504.0f) : 0.0f;
            oh.hv[e] = li0 ? (_Float16)v : (_Float16)0.f;
          }
          if (p.h_rot) *(v4u*)(hst + 16 * t + 8 * h) = oh.u;
          else st_row<kStH>((_Float16*)p.y + (size_t)rc * p.y_pitch + n0, oh.u);
        } else {
          v4u out;
#pragma unroll
          for (int q = 0; q < 4; q++)
            out[q] = li0 ? (unsigned)f32_to_bf16((r[2 * q] * RS) * sv[2 * q]) |
                               ((unsigned)f32_to_bf16((r[2 * q + 1] * RS) * sv[2 * q + 1]) << 16)
                         : 0u;
          st_row<kStY>((unsigned short*)p.y + (size_t)rc * p.y_pitch + n0, out);
        }
      }
    }
  }
  if ((MATS == 2 || UP) && p.h_rot) {
    lds_barrier();
    if (col_local == 0) {
      typedef const __attribute__((address_space(1))) v2u* gv2;
      const v2u sr = *(gv2)((const unsigned char*)w.dn_suh + (size_t)(cb * 128 + 4 * lane) * 2);
      const v2u xr = *(const v2u*)(hst + 4 * lane);
      const v2u o = li0 ? rotate128_math(xr, sr, true, lane) : (v2u)(0u);
      st_row<kStH>((_Float16*)p.y + (size_t)rc * p.y_pitch + cb * 128 + 4 * lane, o);
    }
  }
}

// ----------------------------------------------------------------------------- one unit x one 128-column block
template <class R, int NPW, int MATS, int MT, bool ROT, bool GATHER = (MATS == 2), bool UP = false, bool KS = false,
          bool DOT = false, bool PRELOADED_LUT = false>
static __device__ __forceinline__ void moe_pass(const Exl3r4dGemm& p, const Planes& w, int u, int cb, int rc, int r1,
                                                float* lds, int m, int ksn, float* kpart, unsigned* kctr) {
  constexpr int NW = R::NW;
  const int WORDS = R::words(m);
  constexpr int PF = DOT ? 4 : EXL3I_MOE_PF;
  constexpr int WV = 8 * MATS / NPW;
  constexpr bool kGf2Lds = (R::CBV == EXL3I_DEV_CB_GF2) && (EXL3I_GF2_LDS_BYTES > 0) &&
                           ((MT > 1) ? (EXL3I_MOE_PF_GF2_LDS != 0) : (EXL3I_MOE_DEC_GF2_LDS != 0));
  constexpr int kGf2Mode = (MT == 1) ? EXL3I_MOE_GF2_DEC : (MT == 2) ? EXL3I_MOE_GF2_PF2 : EXL3I_MOE_GF2_PF4;
  constexpr bool kGf2FullLds = kGf2Lds && (kGf2Mode == 2);
  constexpr bool kAlds = (MT >= 4) && !ROT && (EXL3I_MOE_ALDS != 0);
  constexpr int kKC = (MATS == 2) ? 2 : 4;
  constexpr int kAP = 16 * kKC + 8;
  constexpr int kRows = 16 * MT;
  constexpr int kMSlab = kRows * kAP;
  constexpr int kSlab = MATS * kMSlab;
  constexpr int kAux = (MT == 1 && EXL3I_MOE_NT != 0) ? 1 : 0;
  const int tid = (int)threadIdx.x, lane = tid % WAVE32;
  const int wave = __builtin_amdgcn_readfirstlane(tid / WAVE32);
  const int col_local = wave;
  const int h = lane >> 4, nl = lane & 15;
  const int width = MATS == 2 ? w.rows / 2 : w.rows;   // the output's columns
  const int ntiles = w.rows / 16, ksteps = w.cols / 16;
  const int vl = col_local * NPW;
  const int mat = vl / 8;
  const int nt0 = mat * (width / 16) + cb * 8 + vl % 8;

  // KS slice bounds (128-feature blocks [kb0, kb1))
  int kb0 = 0, kb1 = w.cols / 128;
  if constexpr (KS) {
    const int nkb = w.cols / 128, z = (int)blockIdx.z;
    kb0 = nkb * z / ksn;
    kb1 = nkb * (z + 1) / ksn;
  }
  const int ks0 = KS ? kb0 * 8 : 0;
  const int kps = KS ? (kb1 - kb0) * 8 : ksteps;

  const R plan(lane, m);
  unsigned wvo[2][NW];
#pragma unroll
  for (int r = 0; r < 2; r++)
#pragma unroll
    for (int x = 0; x < NW; x++) wvo[r][x] = 4u * (unsigned)plan.woff[r][x];
  constexpr bool kUseB64 = R::K56 && (MATS == 2) && (DOT || KS);
  const unsigned bwm = wvo[0][0], bw0 = wvo[0][1], bwp = wvo[1][NW - 1];
  const unsigned b64_0 = (lane == 0) ? 0u : wvo[0][0];
  const unsigned b64_1 = wvo[1][0];
  const unsigned* wexp = w.codes;
  const size_t kbytes = (size_t)ntiles * WORDS * 4;
  const __amdgpu_buffer_rsrc_t wrs = __builtin_amdgcn_make_buffer_rsrc(rfl_ptr(wexp), (short)0, 0x7fffffff, 0x31004000);
  const unsigned bso = __builtin_amdgcn_readfirstlane((unsigned)(((size_t)ks0 * ntiles + (size_t)nt0) * WORDS * 4));
  const unsigned kb_u = __builtin_amdgcn_readfirstlane((unsigned)kbytes);

#define MOE_LOADW(ks, W_)                                                            \
  do {                                                                               \
    const unsigned so_ = bso + (unsigned)(ks) * kb_u;                                \
    _Pragma("unroll") for (int j = 0; j < NPW; j++) {                                \
      if constexpr (R::K4) {                                                         \
        unsigned m_, z_, q_;                                                         \
        m_ = __builtin_amdgcn_raw_buffer_load_b32(wrs, bwm + j * 128, so_, kAux);    \
        z_ = __builtin_amdgcn_raw_buffer_load_b32(wrs, bw0 + j * 128, so_, kAux);    \
        q_ = __builtin_amdgcn_raw_buffer_load_b32(wrs, bwp + j * 128, so_, kAux);    \
        W_[j][0][0] = m_; W_[j][0][1] = z_; W_[j][1][0] = z_; W_[j][1][1] = q_;      \
      } else if constexpr (kUseB64) {                                                \
        const v2u p0_ = __builtin_amdgcn_raw_buffer_load_b64(wrs, b64_0 + j * WORDS * 4, so_, kAux); \
        const v2u p1_ = __builtin_amdgcn_raw_buffer_load_b64(wrs, b64_1 + j * WORDS * 4, so_, kAux); \
        W_[j][0][0] = p0_[0]; W_[j][0][1] = p0_[1];                                  \
        W_[j][1][0] = p1_[0]; W_[j][1][1] = p1_[1];                                  \
      } else {                                                                       \
        _Pragma("unroll") for (int r = 0; r < 2; r++)                                \
          _Pragma("unroll") for (int x = 0; x < NW; x++)                             \
            W_[j][r][x] = __builtin_amdgcn_raw_buffer_load_b32(wrs, wvo[r][x] + j * WORDS * 4, so_, kAux); \
      }                                                                              \
    }                                                                                \
  } while (0)

  // Hoist first PF-1 weight-stage loads ahead of rotate128 + gf2_lds preload + __syncthreads()
  // so cold GDDR6 weight fetch latency overlaps with the prologue!
  unsigned wb[PF][NPW][2][NW];
  if constexpr (!kAlds) {
#pragma unroll
    for (int st = 0; st < PF - 1; st++) MOE_LOADW(st < kps ? st : kps - 1, wb[st]);
  }

  constexpr bool kRotLds = DOT && ROT;
  const int rot_blocks = kb1 - kb0;
  const int nrun = r1 - rc;
  const int nt_live = (MT > 1) ? __builtin_amdgcn_readfirstlane((nrun + 15) / 16) : 1;
  uint16_t* gf2_lds = nullptr;
  if constexpr (kGf2Lds) {
    if constexpr (kAlds) {
      constexpr int kSlabBytes = 2 * kSlab * 2;
      constexpr int kGf2Off = (kSlabBytes + 255) & ~255;
      gf2_lds = (uint16_t*)((unsigned char*)lds + kGf2Off);
    } else {
      gf2_lds = (uint16_t*)lds;
    }
  }
  auto moe_decode_w = [&](const unsigned (&wraw)[2][NW]) __attribute__((always_inline)) -> v8h {
    if constexpr (kUseB64) {
      unsigned wfix[2][NW];
      const unsigned wlast = __builtin_amdgcn_readlane(wraw[1][1], 31);
      wfix[0][0] = (lane == 0) ? wlast : wraw[0][0];
      wfix[0][1] = (lane == 0) ? wraw[0][0] : wraw[0][1];
      wfix[1][0] = wraw[1][0];
      wfix[1][1] = wraw[1][1];
      return plan.template decode<false, kGf2Lds, kGf2Mode>(wfix, gf2_lds);
    } else {
      return plan.template decode<false, kGf2Lds, kGf2Mode>(wraw, gf2_lds);
    }
  };
  constexpr size_t kGf2LdsUse = kGf2Lds ? (kGf2FullLds ? (size_t)EXL3I_GF2_FULL_LDS_BYTES : (size_t)EXL3I_GF2_LDS_BYTES) : 0;
  constexpr size_t kXrlOff = kGf2Lds ? (kGf2LdsUse + 64) : 64;
  _Float16* const xrl = reinterpret_cast<_Float16*>((unsigned char*)lds + kXrlOff);
  if constexpr (kRotLds) {
    // Single-row rotation directly into LDS (lds+8256, 64B-aligned): zero global xr writes,
    // zero 4-way L2 write-coherence stalls across cb, zero NB=4 register bloat, zero global A loads.
    const int bt0 = p.sorted[rc];
    const int xrow0 = GATHER ? min(bt0 / p.top_k, p.n_tok - 1) : rc;
    const int tasks = MATS * rot_blocks;
    const gu8 xb = (gu8)(const unsigned char*)p.x;
    typedef const __attribute__((address_space(1))) v2u* gv2;
    for (int tsk = wave; tsk < tasks; tsk += WV) {
      const int bm = tsk / rot_blocks;
      const int blk = tsk - bm * rot_blocks;
      const int bk = blk + kb0;
      v2u o = (v2u)(0u);
      if (bt0 >= 0) {
        const v2u bx = *(gv2)(xb + ((size_t)xrow0 * p.x_pitch + bk * 128 + 4 * lane) * 2);
        const v2u bs = *(gv2)((gu8)(const unsigned char*)(bm ? w.suh1 : w.suh) + (size_t)(bk * 128 + 4 * lane) * 2);
        o = rotate128_math(bx, bs, p.x_bf16 == 0, lane);
      }
      *(v2u*)(xrl + ((size_t)bm * rot_blocks + blk) * 128 + 4 * lane) = o;
    }
  } else if constexpr (ROT) {
    moe_rotate<MATS, GATHER>(p, w, rc, min(EXL3_BLOCK * MT, r1 - rc), wave, WV, lane, kb0, kb1);
  }
  if constexpr (kGf2Lds && !kAlds && !PRELOADED_LUT) {
    if constexpr (kGf2FullLds) exl3i_gf2_full_lds_load(gf2_lds, tid, WV * WAVE32);
    else exl3i_gf2_lds_load(gf2_lds, tid, WV * WAVE32);
  }
  if constexpr (ROT || (kGf2Lds && !kAlds && !PRELOADED_LUT)) {
    __syncthreads();   // release/acquire on global/LDS (ROT) and LDS (GF2 LUT4096)
  }

  // Tile t's rows: rc + 16 t + nl; a row past the run reads the run's first row (valid memory) and is not stored.
  int row[MT];
  bool in_run[MT], live[MT];
  unsigned avo[MT];
#pragma unroll
  for (int t = 0; t < MT; t++) {
    row[t] = rc + EXL3_BLOCK * t + nl;
    in_run[t] = row[t] < r1;
    live[t] = in_run[t] && p.sorted[in_run[t] ? row[t] : rc] >= 0;
    if constexpr (!kRotLds)
      avo[t] = (unsigned)((size_t)(in_run[t] ? row[t] : rc) * p.xr_pitch + 4 * h) * 2;
    else
      avo[t] = 0u;
  }
  const void* const aptr = (const _Float16*)p.xr + (size_t)mat * w.cols + (size_t)ks0 * 16;
  const _Float16* const alds_base = xrl + (size_t)mat * (size_t)rot_blocks * 128 + 4 * h;

  v8f acc[MT][NPW];
  float dacc[NPW];
  if constexpr (DOT) {
#pragma unroll
    for (int j = 0; j < NPW; j++) dacc[j] = 0.f;
  } else {
#pragma unroll
    for (int t = 0; t < MT; t++)
#pragma unroll
      for (int j = 0; j < NPW; j++) acc[t][j] = (v8f)(0.f);
  }

  const __amdgpu_buffer_rsrc_t ars = __builtin_amdgcn_make_buffer_rsrc(rfl_ptr(aptr), (short)0, 0x7fffffff, 0x31004000);

#define MOE_LOADA(ks, A_)                                                            \
  do {                                                                               \
    if constexpr (kRotLds) {                                                         \
      union { v2u w[2]; v8h f; } x_;                                                 \
      x_.w[0] = *(const v2u*)(alds_base + (size_t)(ks) * 16);                        \
      x_.w[1] = *(const v2u*)(alds_base + (size_t)(ks) * 16 + 8);                    \
      A_[0] = x_.f;                                                                  \
    } else {                                                                         \
      _Pragma("unroll") for (int t = 0; t < MT; t++) {                               \
        union { v2u w[2]; v8h f; } x_;                                               \
        x_.w[0] = __builtin_amdgcn_raw_buffer_load_b64(ars, avo[t], (unsigned)(ks) * 32u, 0);       \
        x_.w[1] = __builtin_amdgcn_raw_buffer_load_b64(ars, avo[t] + 16u, (unsigned)(ks) * 32u, 0); \
        A_[t] = x_.f;                                                                \
      }                                                                              \
    }                                                                                \
  } while (0)

#define MOE_LOAD(ks, W_, A_)                                                         \
  do {                                                                               \
    MOE_LOADW(ks, W_);                                                               \
    MOE_LOADA(ks, A_);                                                               \
  } while (0)

  if constexpr (kAlds) {
    static_assert(kKC % PF == 0, "weight stages index by slab step");
    _Float16* const abuf = (_Float16*)lds;
    constexpr int nth = WV * WAVE32;
    constexpr int kTotalV4 = MATS * kRows * 2 * kKC;
    constexpr int NLD = (kTotalV4 + nth - 1) / nth;
    const _Float16* const xr_base = (const _Float16*)p.xr;
    v4u stg[NLD];
    auto slab_load = [&](int c) {
#pragma unroll
      for (int i = 0; i < NLD; i++) {
        const int idx = tid + nth * i;
        if (idx < kTotalV4) {
          const int m_i = idx / (kRows * 2 * kKC);
          const int rem = idx - m_i * (kRows * 2 * kKC);
          const int r = rem / (2 * kKC), q = rem % (2 * kKC);
          const int rr = rc + r < r1 ? rc + r : rc;
          stg[i] = *(const v4u*)(xr_base + (size_t)rr * p.xr_pitch + (size_t)m_i * w.cols + c * kKC * 16 + q * 8);
        }
      }
    };
    auto slab_store = [&](int b) {
#pragma unroll
      for (int i = 0; i < NLD; i++) {
        const int idx = tid + nth * i;
        if (idx < kTotalV4) {
          const int m_i = idx / (kRows * 2 * kKC);
          const int rem = idx - m_i * (kRows * 2 * kKC);
          const int r = rem / (2 * kKC), q = rem % (2 * kKC);
          *(v4u*)(abuf + b * kSlab + m_i * kMSlab + r * kAP + q * 8) = stg[i];
        }
      }
    };
    for (int st = 0; st < PF - 1; st++) MOE_LOADW(st < kps ? st : kps - 1, wb[st]);
    const int nchunks = kps / kKC;
    slab_load(0);
    slab_store(0);
    if constexpr (kGf2Lds) {
      if constexpr (kGf2FullLds) exl3i_gf2_full_lds_load(gf2_lds, tid, nth);
      else exl3i_gf2_lds_load(gf2_lds, tid, nth);
    }
    lds_barrier();
    for (int c = 0; c < nchunks; c++) {
      if (c + 1 < nchunks) slab_load(c + 1);
      const _Float16* const ab_ = abuf + (c & 1) * kSlab + mat * kMSlab;
#pragma unroll
      for (int st = 0; st < kKC; st++) {
        const int ks = c * kKC + st;
        const int ls = ks + PF - 1 < kps ? ks + PF - 1 : kps - 1;
        MOE_LOADW(ls, wb[(st + PF - 1) % PF]);
        v8h af[MT];
#pragma unroll
        for (int t = 0; t < MT; t++) af[t] = frag_lds(ab_ + (16 * t + nl) * kAP + st * 16 + 4 * h);
#pragma unroll
        for (int j = 0; j < NPW; j++) {
          const v8h wf = moe_decode_w(wb[st % PF][j]);
#pragma unroll
          for (int t = 0; t < MT; t++) acc[t][j] = mma(wf, af[t], acc[t][j]);
        }
      }
      if (c + 1 < nchunks) slab_store((c + 1) & 1);
      lds_barrier();
    }
  } else if constexpr (MT > 1) {
    // Prefill (MT=2 / MT=5): load activation tiles af[t] on-the-fly ONLY for t < nt_live (workgroup-uniform SGPR),
    // avoiding ab[PF][MT] VGPR bloat/spills and skipping empty tail tiles while keeping weight loads pipelined.
    static_assert(8 % PF == 0, "kps is always a multiple of 8 (128-feature blocks)");
    for (int ks = 0; ks + PF <= kps; ks += PF) {
#pragma unroll
      for (int st = 0; st < PF; st++) {
        const int cur = ks + st;
        const int ls = cur + PF - 1 < kps ? cur + PF - 1 : kps - 1;
        MOE_LOADW(ls, wb[(st + PF - 1) % PF]);
        v8h af[MT];
#pragma unroll
        for (int t = 0; t < MT; t++) {
          if (t < nt_live) {
            union { v2u w[2]; v8h f; } x_;
            x_.w[0] = __builtin_amdgcn_raw_buffer_load_b64(ars, avo[t], (unsigned)cur * 32u, 0);
            x_.w[1] = __builtin_amdgcn_raw_buffer_load_b64(ars, avo[t] + 16u, (unsigned)cur * 32u, 0);
            af[t] = x_.f;
          }
        }
#pragma unroll
        for (int j = 0; j < NPW; j++) {
          const v8h wf = moe_decode_w(wb[st][j]);
#pragma unroll
          for (int t = 0; t < MT; t++)
            if (t < nt_live) acc[t][j] = mma(wf, af[t], acc[t][j]);
        }
      }
    }
  } else {
    v8h ab[PF][MT];
    static_assert(8 % PF == 0, "kps is always a multiple of 8 (128-feature blocks)");
#pragma unroll
    for (int st = 0; st < PF - 1; st++) MOE_LOADA(st < kps ? st : kps - 1, ab[st]);
    for (int ks = 0; ks + PF <= kps; ks += PF) {
#pragma unroll
      for (int st = 0; st < PF; st++) {
        const int ls = ks + st + PF - 1 < kps ? ks + st + PF - 1 : kps - 1;
        MOE_LOAD(ls, wb[(st + PF - 1) % PF], ab[(st + PF - 1) % PF]);
#pragma unroll
        for (int j = 0; j < NPW; j++) {
          const v8h wf = moe_decode_w(wb[st][j]);
          if constexpr (DOT) {
            const v8h af_ = ab[st][0];
            float d_ = dacc[j];
#pragma unroll
            for (int e = 0; e < 8; e += 2)
              d_ = __builtin_amdgcn_fdot2((v2h){wf[e], wf[e + 1]}, (v2h){af_[e], af_[e + 1]}, d_, false);
            dacc[j] = d_;
          } else {
#pragma unroll
            for (int t = 0; t < MT; t++) acc[t][j] = mma(wf, ab[st][t], acc[t][j]);
          }
        }
      }
    }
  }
#undef MOE_LOAD
#undef MOE_LOADA
#undef MOE_LOADW

  if constexpr ((kGf2Lds && !kAlds) || kRotLds) lds_barrier();   // every wave done reading gf2_lds / xrl before epilogue overwrites lds[]

  if constexpr (DOT) {
    static_assert(MT == 1, "DOT is single-row decode only");
#pragma unroll
    for (int j = 0; j < NPW; j++) {
      const float c = dacc[j] + __shfl_xor(dacc[j], 16, WAVE32);
#pragma unroll
      for (int e = 0; e < 8; e++) acc[0][j][e] = __shfl(c, 8 * h + e, WAVE32);
    }
  }

  if constexpr (KS) {
    static_assert(MT == 1, "KS is decode single-tile only");
    const int nrun = r1 - rc;
    const int ncb = p.y_cols / 128;
    const size_t row_stride = (size_t)MATS * (size_t)p.y_cols;
    const size_t col_base = (size_t)mat * (size_t)p.y_cols + (size_t)cb * 128;
    if (nl < nrun) {
      float* const pz = kpart + ((size_t)blockIdx.z * (size_t)p.T + (size_t)(rc + nl)) * row_stride + col_base;
#pragma unroll
      for (int j = 0; j < NPW; j++) {
        float* const d = pz + 16 * ((vl % 8) + j) + 8 * h;
        *(v4f*)d = (v4f){acc[0][j][0], acc[0][j][1], acc[0][j][2], acc[0][j][3]};
        *(v4f*)(d + 4) = (v4f){acc[0][j][4], acc[0][j][5], acc[0][j][6], acc[0][j][7]};
      }
    }
    __threadfence();
    __syncthreads();
    // Use lds[0] instead of static __shared__ so extern __shared__ lds[] stays at LDS offset 0 (16B-aligned).
    unsigned* const s_arrived = reinterpret_cast<unsigned*>(lds);
    if (tid == 0)
      *s_arrived = __hip_atomic_fetch_add(&kctr[(size_t)u * ncb + cb], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    __syncthreads();
    if ((unsigned)__builtin_amdgcn_readfirstlane(*s_arrived) != (unsigned)ksn - 1u) return;   // workgroup-uniform
    if (tid == 0)
      __hip_atomic_store(&kctr[(size_t)u * ncb + cb], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    __syncthreads();
#pragma unroll
    for (int j = 0; j < NPW; j++) {
      v8f s = (v8f)(0.f);
      if (nl < nrun) {
        for (int z = 0; z < ksn; z++) {
          const float* const d = kpart + ((size_t)z * (size_t)p.T + (size_t)(rc + nl)) * row_stride
                                 + col_base + 16 * ((vl % 8) + j) + 8 * h;
          const v4f a = *(const v4f*)d, b = *(const v4f*)(d + 4);
          s += (v8f){a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]};
        }
      }
      acc[0][j] = s;
    }
  }

  if constexpr (DOT) {
    epilogue_dot_1row<NPW, MATS, UP>(p, w, acc[0], col_local, lane, cb, rc, lds);
  } else {
#pragma unroll
    for (int t = 0; t < MT; t++)
      if (t == 0 || t < nt_live)
        epilogue_block<NPW, MATS, false, false, true, UP>(p, w, acc[t], col_local, 0, lane, cb, row[t], in_run[t], live[t], lds);
  }
}

#if EXL3I_MOE_WPE_DEC > 0
#define EXL3I_MOE_ATTR_DEC(nt) __launch_bounds__((nt)) __attribute__((amdgpu_waves_per_eu(EXL3I_MOE_WPE_DEC)))
#else
#define EXL3I_MOE_ATTR_DEC(nt) __launch_bounds__((nt))
#endif
#if EXL3I_MOE_WPE_PF > 0
#define EXL3I_MOE_ATTR_PF(nt) __launch_bounds__((nt)) __attribute__((amdgpu_waves_per_eu(EXL3I_MOE_WPE_PF)))
#else
#define EXL3I_MOE_ATTR_PF(nt) __launch_bounds__((nt))
#endif

// Inline 2-level wave32 unit scan for decode (eliminates the separate exl3i_moe_units_kernel launch & AQL barrier).
// Also zeroes unowned output rows (< off[0] or >= off[ne]) for this column block in (blockIdx.y==0, blockIdx.z==0).
template <int WV>
static __device__ __forceinline__ bool inline_find_unit(const Exl3iMoe& q, int u, int* sl, int& e_out, int& rc_out, int& r1_out) {
  const Exl3r4dGemm& p = q.q.g;
  const int tid = (int)threadIdx.x;
  const int lane = tid & 31, wave = tid >> 5;
  constexpr int nth = WV * WAVE32;
  const int ne = p.n_expert, rw = q.rw;
  const int o0_all = __builtin_amdgcn_readfirstlane(p.off[0]);
  const int o1_all = __builtin_amdgcn_readfirstlane(p.off[ne]);
  if (u == 0 && blockIdx.z == 0) {
    if (o0_all > 0 || o1_all < p.T) {
      const int cb = (int)blockIdx.x;
      for (int row = wave; row < p.T; row += WV) {
        if (row < o0_all || row >= o1_all) {
          unsigned short* yr = (unsigned short*)p.y + (size_t)row * p.y_pitch;
          *(v2u*)(yr + cb * 128 + 4 * lane) = (v2u)(0u);
        }
      }
    }
  }
  const int C = (ne + nth - 1) / nth;
  if (rw == 1) {
    // Fast path for DOT (rw == 1): p.off[] is already the exact prefix sum! Zero wave scan, only 1 barrier.
    const int n_units = min(o1_all - o0_all, q.max_units);
    if (u >= n_units) return false;
    const int target = o0_all + u;
    int* const s_u = sl;
    if (C == 1) {
      if (tid < ne) {
        const int a = p.off[tid], b = p.off[tid + 1];
        if (target >= a && target < b) s_u[0] = tid;
      }
    } else {
      for (int i = 0; i < C; i++) {
        const int e = tid * C + i;
        if (e >= ne) break;
        const int a = p.off[e], b = p.off[e + 1];
        if (target >= a && target < b) { s_u[0] = e; break; }
      }
    }
    __syncthreads();
    e_out = __builtin_amdgcn_readfirstlane(s_u[0]);
    rc_out = target;
    r1_out = target + 1;
    return true;
  }
  if (u >= o1_all - o0_all) return false;
  int sum = 0, o0_c1 = 0, o1_c1 = 0;
  if (C == 1) {
    if (tid < ne) {
      o0_c1 = p.off[tid];
      o1_c1 = p.off[tid + 1];
      const int len = o1_c1 - o0_c1;
      if (len > 0) sum = (len + rw - 1) / rw;
    }
  } else {
    for (int i = 0; i < C; i++) {
      const int e = tid * C + i;
      if (e < ne) {
        const int len = p.off[e + 1] - p.off[e];
        if (len > 0) sum += (len + rw - 1) / rw;
      }
    }
  }
  int inc = sum;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const int up = __shfl_up(inc, off, 32);
    if (lane >= off) inc += up;
  }
  const int excl = inc - sum;
  int* const s_wave = sl;
  int* const s_u = sl + WV;
  if (lane == 31) s_wave[wave] = inc;
  __syncthreads();
  int wbase = 0, tot = 0;
#pragma unroll
  for (int w = 0; w < WV; w++) {
    const int sw = __builtin_amdgcn_readfirstlane(s_wave[w]);
    if (w < wave) wbase += sw;
    tot += sw;
  }
  const int n_units = __builtin_amdgcn_readfirstlane(min(tot, q.max_units));
  if (u >= n_units) return false;
  const int base = wbase + excl;
  if (u >= base && u < base + sum) {
    if (C == 1) {
      const int r = o0_c1 + (u - base) * rw;
      s_u[0] = tid;
      s_u[1] = r;
      s_u[2] = min(r + rw, o1_c1);
    } else {
      int cur = base;
      for (int i = 0; i < C; i++) {
        const int e = tid * C + i;
        if (e >= ne) break;
        const int o0 = p.off[e], o1 = p.off[e + 1];
        const int len = o1 - o0;
        if (len <= 0) continue;
        const int k = (len + rw - 1) / rw;
        if (u < cur + k) {
          const int r = o0 + (u - cur) * rw;
          s_u[0] = e;
          s_u[1] = r;
          s_u[2] = min(r + rw, o1);
          break;
        }
        cur += k;
      }
    }
  }
  __syncthreads();
  e_out = __builtin_amdgcn_readfirstlane(s_u[0]);
  rc_out = __builtin_amdgcn_readfirstlane(s_u[1]);
  r1_out = __builtin_amdgcn_readfirstlane(s_u[2]);
  return true;
}

// Self-resetting Split-K arrival counter pool for inline-units decode (zero at module load; last arriving WG resets to 0).
#define EXL3I_MOE_KCTR_SLOTS 32
#define EXL3I_MOE_KCTR_N 1024
static __device__ unsigned exl3i_moe_kctr_pool[EXL3I_MOE_KCTR_SLOTS * EXL3I_MOE_KCTR_N];
static unsigned* exl3i_moe_kctr_for(void* stream, const void* key) {
  static std::mutex mu;
  static struct { int dev; void* s; const void* k; unsigned* p; } tab[512];
  static int n = 0, used[64];
  int dev = 0;
  if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 64) return nullptr;
  std::lock_guard<std::mutex> g(mu);
  for (int i = 0; i < n; i++)
    if (tab[i].dev == dev && tab[i].s == stream && tab[i].k == key) return tab[i].p;
  if (n == 512 || used[dev] == EXL3I_MOE_KCTR_SLOTS) return nullptr;
  void* base = nullptr;
  if (hipGetSymbolAddress(&base, HIP_SYMBOL(exl3i_moe_kctr_pool)) != hipSuccess || !base) return nullptr;
  tab[n] = {dev, stream, key, (unsigned*)base + (size_t)used[dev]++ * EXL3I_MOE_KCTR_N};
  return tab[n++].p;
}

template <class R, int NPW, int MATS, int MT, bool ROT, bool GATHER, bool UP, bool KS, bool DOT = false,
          class CH = Exl3iUnchained>
static __global__ void EXL3I_MOE_ATTR_DEC(8 * MATS / NPW * WAVE32) exl3i_moe_gemm_dec_kernel(Exl3iMoe q) {
  if constexpr (CH::wait) exl3i_chain_wait();
  extern __shared__ float lds[];
  const Exl3r4dGemm& p = q.q.g;
  const int u = (int)blockIdx.y;
  int e = 0, rc = 0, r1 = 0;
  bool active = true;
  if (q.units == nullptr) {
    if constexpr (DOT) {
      // rw==1 only writes 4B s_u[0] right after gf2_lds (if used) and before xrl: disjoint, zero extra barrier.
      constexpr size_t kSuOff = ((R::CBV == EXL3I_DEV_CB_GF2) && (EXL3I_GF2_LDS_BYTES > 0) && (EXL3I_MOE_DEC_GF2_LDS != 0))
          ? ((EXL3I_MOE_GF2_DEC == 2) ? (size_t)EXL3I_GF2_FULL_LDS_BYTES : (size_t)EXL3I_GF2_LDS_BYTES)
          : 0;
      active = inline_find_unit<8 * MATS / NPW>(q, u, reinterpret_cast<int*>((unsigned char*)lds + kSuOff), e, rc, r1);
    } else if constexpr (MATS == 2) {
      // gate_up smem is 20480 B: place sl after gf2_lds (8192) so it is disjoint and needs no extra barrier.
      constexpr size_t kSuOff = ((R::CBV == EXL3I_DEV_CB_GF2) && (EXL3I_GF2_LDS_BYTES > 0) && (EXL3I_MOE_DEC_GF2_LDS != 0))
          ? ((EXL3I_MOE_GF2_DEC == 2) ? (size_t)EXL3I_GF2_FULL_LDS_BYTES : (size_t)EXL3I_GF2_LDS_BYTES)
          : 0;
      active = inline_find_unit<8 * MATS / NPW>(q, u, reinterpret_cast<int*>((unsigned char*)lds + kSuOff), e, rc, r1);
    } else {
      // Reuse lds[0..] so down keeps smem=8192 B exact (8 WGs/WGP on 64KB LDS) with one cheap barrier before gf2_lds.
      active = inline_find_unit<8 * MATS / NPW>(q, u, reinterpret_cast<int*>(lds), e, rc, r1);
      if (active) lds_barrier();
    }
  } else {
    if (u >= __builtin_amdgcn_readfirstlane(q.units[0])) {
      active = false;
    } else {
      const int* un = q.units + EXL3I_MOE_UNIT_HEAD + 4 * u;
      e = un[0];
      rc = un[1];
      r1 = un[2];
    }
  }
  if (active) {
    // Re-assert wave uniformity after the branch phi so planes_of() & make_buffer_rsrc() stay pure SGPR (no waterfall!).
    e = __builtin_amdgcn_readfirstlane(e);
    rc = __builtin_amdgcn_readfirstlane(rc);
    r1 = __builtin_amdgcn_readfirstlane(r1);
    const Planes w = planes_of(p, e);
    moe_pass<R, NPW, MATS, MT, ROT, GATHER, UP, KS, DOT, false>(p, w, u, (int)blockIdx.x, rc, r1, lds, q.q.m, q.q.ksn,
                                                                q.q.part, q.q.kctr);
  }
  if constexpr (CH::done) exl3i_chain_done();
}

template <class R, int NPW, int MATS, int MT, bool ROT, bool GATHER, bool UP, bool KS>
static __global__ void EXL3I_MOE_ATTR_PF(8 * MATS / NPW * WAVE32) exl3i_moe_gemm_pf_kernel(Exl3iMoe q) {
  extern __shared__ float lds[];
  const Exl3r4dGemm& p = q.q.g;
  const int u = (int)blockIdx.y;
  if (u >= __builtin_amdgcn_readfirstlane(q.units[0])) return;
  const int* un = q.units + EXL3I_MOE_UNIT_HEAD + 4 * u;
  const int e = __builtin_amdgcn_readfirstlane(un[0]), rc = __builtin_amdgcn_readfirstlane(un[1]);
  const int r1 = __builtin_amdgcn_readfirstlane(un[2]);
  const Planes w = planes_of(p, e);
  moe_pass<R, NPW, MATS, MT, ROT, GATHER, UP, KS, false>(p, w, u, (int)blockIdx.x, rc, r1, lds, q.q.m, q.q.ksn,
                                                         q.q.part, q.q.kctr);
}

template <class R, bool DOT, class CH = Exl3iUnchained>
static const void* moe_fn_dec_dn(int npw_dn, bool rot_in_gemm, bool ks) {
  if (npw_dn == 1) {
    if (!rot_in_gemm)
      return ks ? (const void*)exl3i_moe_gemm_dec_kernel<R, 1, 1, 1, false, false, false, true, DOT, CH>
                : (const void*)exl3i_moe_gemm_dec_kernel<R, 1, 1, 1, false, false, false, false, DOT, CH>;
    return ks ? (const void*)exl3i_moe_gemm_dec_kernel<R, 1, 1, 1, true, false, false, true, DOT, CH>
              : (const void*)exl3i_moe_gemm_dec_kernel<R, 1, 1, 1, true, false, false, false, DOT, CH>;
  }
  if (!rot_in_gemm)
    return ks ? (const void*)exl3i_moe_gemm_dec_kernel<R, 2, 1, 1, false, false, false, true, DOT, CH>
              : (const void*)exl3i_moe_gemm_dec_kernel<R, 2, 1, 1, false, false, false, false, DOT, CH>;
  return ks ? (const void*)exl3i_moe_gemm_dec_kernel<R, 2, 1, 1, true, false, false, true, DOT, CH>
            : (const void*)exl3i_moe_gemm_dec_kernel<R, 2, 1, 1, true, false, false, false, DOT, CH>;
}

template <class R, bool DOT, class CH = Exl3iUnchained>
static const void* moe_fn_dec_gu(int mode, int npw_gu, int npw_dn, bool rot_in_gemm, bool ks) {
  if (mode == 1) {
    if constexpr (DOT) {
      if (npw_gu == 1) {
        if (rot_in_gemm)
          return ks ? (const void*)exl3i_moe_gemm_dec_kernel<R, 1, 2, 1, true, true, false, true, true, CH>
                    : (const void*)exl3i_moe_gemm_dec_kernel<R, 1, 2, 1, true, true, false, false, true, CH>;
        return (const void*)exl3i_moe_gemm_dec_kernel<R, 1, 2, 1, false, true, false, false, true, CH>;
      }
    }
    if (rot_in_gemm)
      return ks ? (const void*)exl3i_moe_gemm_dec_kernel<R, EXL3I_MOE_NPW_GU, 2, 1, true, true, false, true, DOT, CH>
                : (const void*)exl3i_moe_gemm_dec_kernel<R, EXL3I_MOE_NPW_GU, 2, 1, true, true, false, false, DOT, CH>;
    return (const void*)exl3i_moe_gemm_dec_kernel<R, EXL3I_MOE_NPW_GU, 2, 1, false, true, false, false, DOT, CH>;
  }
  if (npw_dn == 1) {
    if (rot_in_gemm)
      return ks ? (const void*)exl3i_moe_gemm_dec_kernel<R, 1, 1, 1, true, true, true, true, DOT, CH>
                : (const void*)exl3i_moe_gemm_dec_kernel<R, 1, 1, 1, true, true, true, false, DOT, CH>;
    return (const void*)exl3i_moe_gemm_dec_kernel<R, 1, 1, 1, false, true, true, false, DOT, CH>;
  }
  if (rot_in_gemm)
    return ks ? (const void*)exl3i_moe_gemm_dec_kernel<R, 2, 1, 1, true, true, true, true, DOT, CH>
              : (const void*)exl3i_moe_gemm_dec_kernel<R, 2, 1, 1, true, true, true, false, DOT, CH>;
  return (const void*)exl3i_moe_gemm_dec_kernel<R, 2, 1, 1, false, true, true, false, DOT, CH>;
}

template <class R, bool DOT, class CH = Exl3iUnchained>
static const void* moe_fn_dec(int mode, int npw_gu, int npw_dn, bool rot_in_gemm, bool ks) {
  if (mode != 0) return moe_fn_dec_gu<R, DOT, CH>(mode, npw_gu, npw_dn, rot_in_gemm, ks);
  return moe_fn_dec_dn<R, DOT, CH>(npw_dn, rot_in_gemm, ks);
}

// One op at rate policy R: units kernel (chained on decode when chain=1), optional prep kernel, the GEMM.
template <class R>
static int exl3i_moe_launch_t(const Exl3iMoe* a, void* stream) {
  const Exl3r4dGemm& g = a->q.g;
  const int mode = a->gate_up;   // 1 gate_up, 2 up, 0 down
  const bool is_dot = a->rw == 1;
  const bool single_tile = is_dot || (a->rw == 16);
  const bool prep = a->prep != 0;
  const bool rot = a->rot != 0;
  const bool rot_in_gemm = single_tile && !prep && rot;
  const bool ks = single_tile && !prep && a->q.ksn > 1 && a->q.part && a->q.kctr;
  const bool ch_u = single_tile && a->chain != 0;
  const int mats = mode == 1 ? 2 : 1;
  // Adaptive NPW: on DOT (M=1), use NPW=1 (16 waves) when few active WGs per rank (eff_wgs <= 16, e.g. TP>=2 EP)
  // and NPW=2 (8 waves) when >= 32 active WGs (TP=1), avoiding LUT/kpart oversubscription.
  const int ncb = (int)(g.y_cols / 128);
  const int est_wgs = (int)(g.T < g.n_expert ? g.T : g.n_expert) * ncb;
  const int eff_wgs = (g.n_expert <= 128) ? (est_wgs + 1) / 2 : est_wgs;
  const int npw_dn = (single_tile && g.T <= 64) ? EXL3I_MOE_NPW_DN_DEC : EXL3I_MOE_NPW_DN_PF;
  // Prefill MT=5 gate_up: NPW=2 (8 waves, 158 VGPRs -> 2 waves/SIMD instead of NPW=4's 256 VGPRs / 1 wave/SIMD).
  const int npw_gu_pf = 2;
  const int npw_gu = (!single_tile && a->rw != 32) ? npw_gu_pf
                   : (is_dot && eff_wgs <= 16) ? 1 : EXL3I_MOE_NPW_GU;
  const int npw = mode == 1 ? npw_gu : npw_dn;
  if (a->rw != 1 && a->rw != 16 && a->rw != 32 && a->rw != 16 * EXL3I_MOE_MT) return RAD_E_INVAL;
  if (g.T < 1 || a->max_units < 1 || a->max_units > 65535) return RAD_E_UNSUPPORTED;
  if (g.cls[0].cols % 128 || g.y_cols % 128 || !a->units || !g.xr) return RAD_E_SHAPE;
  Exl3iMoe q = *a;
  if (!ks) q.q.ksn = 1;
  bool use_inline = (EXL3I_MOE_INLINE_UNITS != 0) && single_tile && !prep && (g.T <= 1024);
  if (use_inline && ks) {
    unsigned* kc = (a->max_units * ncb <= EXL3I_MOE_KCTR_N) ? exl3i_moe_kctr_for(stream, g.y) : nullptr;
    if (kc) q.q.kctr = kc;
    else use_inline = false;
  }
  if (use_inline) q.units = nullptr;
  void* args[] = {&q};
  const hipStream_t st = (hipStream_t)stream;
  if (!use_inline) {
    const void* ufn = ch_u ? (const void*)exl3i_moe_units_kernel<r4dchain>
                           : (const void*)exl3i_moe_units_kernel<Exl3iUnchained>;
    if (hipLaunchKernel(ufn, dim3(1u + (unsigned)((g.T + 7) / 8)), dim3(256), args, 0, st) != hipSuccess)
      return RAD_E_DEVICE;
  }
  if (prep && rot) {
    // Use nontemporal stores when rotated xr exceeds 48 MiB (e.g. M>=1024 prefill) so xr avoids RFO & MALL thrash.
    const size_t xr_bytes = (size_t)g.T * (size_t)mats * (size_t)g.cls[0].cols * 2;
    const bool nt_prep = xr_bytes > (48u << 20);
    const void* pf = (ch_u && !nt_prep)
        ? (mode == 1 ? (const void*)exl3i_moe_prep_kernel<2, true, false, r4dchain>
         : mode == 2 ? (const void*)exl3i_moe_prep_kernel<1, true, false, r4dchain>
                     : (const void*)exl3i_moe_prep_kernel<1, false, false, r4dchain>)
        : nt_prep
        ? (mode == 1 ? (const void*)exl3i_moe_prep_kernel<2, true, true, Exl3iUnchained>
         : mode == 2 ? (const void*)exl3i_moe_prep_kernel<1, true, true, Exl3iUnchained>
                     : (const void*)exl3i_moe_prep_kernel<1, false, true, Exl3iUnchained>)
        : (mode == 1 ? (const void*)exl3i_moe_prep_kernel<2, true, false, Exl3iUnchained>
         : mode == 2 ? (const void*)exl3i_moe_prep_kernel<1, true, false, Exl3iUnchained>
                     : (const void*)exl3i_moe_prep_kernel<1, false, false, Exl3iUnchained>);
    if (hipLaunchKernel(pf, dim3((unsigned)a->max_units), dim3(256), args, 0, st) != hipSuccess) return RAD_E_DEVICE;
  }
  size_t smem = is_dot ? (size_t)1280
              : mode == 1 ? (size_t)kHrotStage + 4096
              : (mode == 2 && g.h_rot) ? (size_t)8 * 256 * 4 + 4096
                                       : (size_t)8 * 256 * 4;
  const bool need_gf2_lds = (R::CBV == EXL3I_DEV_CB_GF2) && (EXL3I_GF2_LDS_BYTES > 0) &&
                            (single_tile ? (EXL3I_MOE_DEC_GF2_LDS != 0) : (EXL3I_MOE_PF_GF2_LDS != 0));
  const int gf2_mode = single_tile ? EXL3I_MOE_GF2_DEC : (a->rw == 32 ? EXL3I_MOE_GF2_PF2 : EXL3I_MOE_GF2_PF4);
  const size_t gf2_lds_bytes = need_gf2_lds ? (size_t)(gf2_mode == 2 ? EXL3I_GF2_FULL_LDS_BYTES : EXL3I_GF2_LDS_BYTES) : 0;
  if (gf2_lds_bytes > smem) smem = gf2_lds_bytes;
  const size_t xrl_off = need_gf2_lds ? (gf2_lds_bytes + 64) : (size_t)64;
  if (use_inline && is_dot && smem < xrl_off) smem = xrl_off;
  if (is_dot && rot_in_gemm) {
    const int nkb = (int)(g.cls[0].cols / 128);
    const int max_kb = (nkb + q.q.ksn - 1) / q.q.ksn;
    const size_t rot_lds_end = xrl_off + (size_t)mats * (size_t)max_kb * 256;
    if (rot_lds_end > smem) smem = rot_lds_end;
  }
  if (!single_tile && a->rw != 32 && EXL3I_MOE_ALDS) {
    const size_t kc = mode == 1 ? 2 : 4;
    const size_t ap = 16 * kc + 8;
    const size_t slab_bytes = 2 * (size_t)mats * (size_t)(16 * EXL3I_MOE_MT) * ap * 2;
    size_t alds_need = slab_bytes;
    if (gf2_lds_bytes > 0)
      alds_need = ((slab_bytes + 255) & ~(size_t)255) + gf2_lds_bytes;
    if (alds_need > smem) smem = alds_need;
  }
  const dim3 grid((unsigned)(g.y_cols / 128), (unsigned)a->max_units, ks ? (unsigned)q.q.ksn : 1u);
  const dim3 block((unsigned)(8 * mats / npw * WAVE32));
  const void* gfn = nullptr;
  if (!single_tile) {
    if (a->rw == 32) {
      gfn = mode == 1 ? (const void*)exl3i_moe_gemm_pf_kernel<R, EXL3I_MOE_NPW_GU, 2, 2, false, true, false, false>
          : mode == 2 ? (const void*)exl3i_moe_gemm_pf_kernel<R, EXL3I_MOE_NPW_DN_PF, 1, 2, false, true, true, false>
                      : (const void*)exl3i_moe_gemm_pf_kernel<R, EXL3I_MOE_NPW_DN_PF, 1, 2, false, false, false, false>;
    } else {
      gfn = mode == 1 ? (npw_gu_pf == 4
                             ? (const void*)exl3i_moe_gemm_pf_kernel<R, 4, 2, EXL3I_MOE_MT, false, true, false, false>
                             : (const void*)exl3i_moe_gemm_pf_kernel<R, 2, 2, EXL3I_MOE_MT, false, true, false, false>)
          : mode == 2 ? (const void*)exl3i_moe_gemm_pf_kernel<R, EXL3I_MOE_NPW_DN_PF, 1, EXL3I_MOE_MT, false, true, true, false>
                      : (const void*)exl3i_moe_gemm_pf_kernel<R, EXL3I_MOE_NPW_DN_PF, 1, EXL3I_MOE_MT, false, false, false, false>;
    }
  } else {
    // Chain decode down always (both DOT M==1 and WMMA M==2..32: lets down launch at 0us gap behind
    // gate_up AND lets gather_hc_write / ar_gather_hc_write launch at 0us gap behind down).
    // For gate_up: full r4dchain when DOT & eff_wgs <= 16 (EP ranks where active WGs leave ample CU
    // slots for router+shared), else r4dchain_ord (ordered entry avoids starving router/shared, while
    // exit increments chain_ctr so down launches with ordered=false and 0us AQL barrier gap!).
    const bool chain_full = ch_u && (mode == 0 || (is_dot && eff_wgs <= 16));
    const bool chain_ord  = ch_u && !chain_full;
    if (is_dot) {
      gfn = chain_full ? moe_fn_dec<R, true, r4dchain>(mode, npw_gu, npw_dn, rot_in_gemm, ks)
          : chain_ord  ? moe_fn_dec_gu<R, true, r4dchain_ord>(mode, npw_gu, npw_dn, rot_in_gemm, ks)
                       : moe_fn_dec<R, true, Exl3iUnchained>(mode, npw_gu, npw_dn, rot_in_gemm, ks);
    } else {
      gfn = chain_full ? moe_fn_dec_dn<R, false, r4dchain>(npw_dn, rot_in_gemm, ks)
          : chain_ord  ? moe_fn_dec_gu<R, false, r4dchain_ord>(mode, npw_gu, npw_dn, rot_in_gemm, ks)
                       : moe_fn_dec<R, false, Exl3iUnchained>(mode, npw_gu, npw_dn, rot_in_gemm, ks);
    }
  }
  if (hipLaunchKernel(gfn, grid, block, args, smem, st) != hipSuccess) return RAD_E_DEVICE;
  return RAD_OK;
}

// Every rate of codebook CB (exl3i_nt.hip.h's exl3i_launch_cb, for these ops).
template <int CB>
static int exl3i_moe_launch_cb(const Exl3iMoe* a, void* stream) {
  const int m = a->q.m;
  if (m < 2 || m > 128 || m % 2) return RAD_E_DTYPE;
  if (m % 16 == 0) switch (m / 16) {
    case 1: return exl3i_moe_launch_t<RateInt<1, CB>>(a, stream);
    case 2: return exl3i_moe_launch_t<RateInt<2, CB>>(a, stream);
    case 3: return exl3i_moe_launch_t<RateInt<3, CB>>(a, stream);
    case 4: return exl3i_moe_launch_t<RateInt<4, CB>>(a, stream);
    case 5: return exl3i_moe_launch_t<RateInt<5, CB>>(a, stream);
    case 6: return exl3i_moe_launch_t<RateInt<6, CB>>(a, stream);
    case 7: return exl3i_moe_launch_t<RateInt<7, CB>>(a, stream);
    default: return exl3i_moe_launch_t<RateInt<8, CB>>(a, stream);
  }
  if (m < 16) return exl3i_moe_launch_t<RateFrac<CB, 1>>(a, stream);
  if (m < 80) return exl3i_moe_launch_t<RateFrac<CB, 0>>(a, stream);
  return exl3i_moe_launch_t<RateFrac<CB, 2>>(a, stream);
}
