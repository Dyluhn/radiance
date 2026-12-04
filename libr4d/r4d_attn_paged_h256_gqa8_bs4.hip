// R4D attention at eight queries per KV head, head_dim 256, 4-token KV page:
// Qwen4-35B-A3B's QSA layers (16 query heads over 2 KV heads at TP1/TP2).
// Disambiguates symbols via GQ_SYM(..., 8_bs4, ...) so it coexists cleanly with
// r4d_attn_paged_gqa8.hip (16-token pages).
#define R4D_ATTN_GQA  8
#define R4D_ATTN_H128 0
#define G8_BLOCK_SIZE 4
#define GQ_JOIN_(a, b, c) a##b##c
#define GQ_JOIN(a, b, c)  GQ_JOIN_(a, b, c)
#define GQ_SYM(pre, suf)  GQ_JOIN(pre, 8_bs4, suf)

#include "r4d_attn_paged_gqa8.hip"
