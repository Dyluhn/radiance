/* qwen4exp_gguf_q6k -- the GGUF variant of qwen4exp_fp8 for Q6_K releases (file_type 18,
 * e.g. unsloth/Qwen4-35B-A3B-GGUF UD-Q6_K_XL): the same declaration and step, claiming the
 * ftype-18 descriptor so the quantised GGUF converts and serves natively. */
#define qwen4exp_fp8 qwen4exp_gguf_q6k
#define QWEN4EXP_PLUGIN "qwen4exp_gguf_q6k"
#define QWEN4EXP_QUANT "gguf_ftype_18"
#include "../qwen4exp_fp8/qwen4exp_fp8.cpp"

/* GGUF file_type names the quant, never an imported tool descriptor: imports stay
 * with the family's base plugin (rad_builder.h, rad_arch_serves_imports). */
RAD_ARCH_SERVES_IMPORTS(0)
