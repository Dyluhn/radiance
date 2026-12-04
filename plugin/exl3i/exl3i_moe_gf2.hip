// exl3i_moe_gf2.hip -- exl3i's routed-expert GEMMs, codebook gf2 (every rate): exl3i_moe.hip.h instantiated once.
#include "exl3i_moe.hip.h"

extern "C" int exl3i_launch_moe_gf2(const Exl3iMoe* a, void* stream) {
  return exl3i_moe_launch_cb<EXL3I_DEV_CB_GF2>(a, stream);
}
