// exl3i_nt_gf2.hip -- exl3i's dense linear, codebook gf2 (T57b, every rate): exl3i_nt.hip.h instantiated once.
#include "exl3i_nt.hip.h"

extern "C" int exl3i_launch_nt_gf2(const Exl3iGemm* a, int npw, void* stream) {
  return exl3i_launch_cb<EXL3I_DEV_CB_GF2>(a, npw, stream);
}
