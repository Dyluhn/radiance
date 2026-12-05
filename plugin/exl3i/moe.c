/* moe.c -- the host side of exl3i's routed-expert rows (moe_exl3_gate_up / moe_exl3_down, include/exl3i_moe_abi.h): the
 * operand checks, the argument block, the scratch (the unit table, then the rotated rows) and the tables' layout hooks.
 *
 * After radiance-exl3's kernels/exl3r4d/launch.c + layout.c (Dylan Johnston, Apache-2.0; its two-dispatch path: a prep
 * kernel and the GEMM, no counters), on exl3i's record.
 *
 * THE STORED TABLES. An expert's planes are stored exactly as exl3i_dense stores a trunk weight's (nt.c): the record's
 * tiles k-major (dtype EXL3I_DT_TILES, tag "exl3i.tiles.kmajor"), the scale vectors copied 256-B aligned. A table is the
 * engine's pointer table (stride[0] == 0: one device pointer an expert) or the stacked form a tool passes.
 *
 * THE SCRATCH: [the unit table, exl3i_moe_unit_bytes][the rotated rows f16 [T][2 K] (gate_up) or [T][K] (down, h_rot 0)].
 * Sized at the declared M (T = M top_k rows); a launch's T is its output's rows. */
#include "exl3i_moe.h"
#include "exl3i_moe_dev.h"
#include "rad_types.h"

#include <stdlib.h>
#include <string.h>

static int64_t align256(int64_t b) { return (b + 255) / 256 * 256; }

/* EXL3I_MOE_FORM=decode|dot|prefill|prefill2|prefill4 (tests, benches): force a form whatever the pass's tokens.
 * Default:
 *   - rw = 1  (MT=1 DOT v_dot2_f32_f16 + LDS-direct rotate + compact 1-row epilogue): M == 1 decode (zero re-reads);
 *   - rw = 16 (MT=1 WMMA) while avg tokens/expert < 4 and M <= 64 (multi-stream decode / MTP verify);
 *   - rw = 32 (MT=2) while avg tokens/expert < 24 (medium prefill);
 *   - rw = 16*EXL3I_MOE_MT (MT=5, rw=80) for large prefill where expert runs average >= 24..64 rows (avoids Poisson-64 split). */
static int form_rw(int op, int64_t T, int64_t top_k, int64_t n_expert) {
    (void)op;
    const char* f = getenv("EXL3I_MOE_FORM");
    if (f && !strcmp(f, "dot")) return 1;
    if (f && !strcmp(f, "decode")) return 16;
    if (f && !strcmp(f, "prefill2")) return 32;
    if (f && !strcmp(f, "prefill4")) return 16 * EXL3I_MOE_MT;
    if (f && !strcmp(f, "prefill")) return 16 * EXL3I_MOE_MT;
    const int64_t M = (T + top_k - 1) / top_k;
    if (M == 1 && T <= top_k) return 1;
    if (T < 4 * n_expert || (n_expert <= 128 && T < 6 * n_expert && M <= 128)) return 16;
    if (M <= EXL3I_MOE_DEC_TOK) return 16;
    if (T < 24 * n_expert) return 32;
    return 16 * EXL3I_MOE_MT;
}

/* Cross-WG Split-K slices for small decode passes where active WGs would otherwise underfill CUs.
 * Sweep-verified on gfx1201 (64 CUs): never split short-K down (K=512, nkb=4 -> KS>1 adds +2..7 us);
 * on gate_up (K=2048, nkb=16, ncb=4), KS=8/4 fills CUs at low concurrency and KS=1 avoids kpart overhead above 128 WGs. */
static int pick_ksn(int64_t T, int64_t n_expert, int64_t K, int64_t y_cols, int rw, int prep) {
    if ((rw != 1 && rw != 16) || prep || T > 64) return 1;
    const int64_t nkb = K / 128;
    if (nkb < 8) return 1;
    const int64_t ncb = y_cols / 128;
    const int64_t est_u = T < n_expert ? T : n_expert;
    const int64_t est_wgs = est_u * ncb;
    const int64_t eff_wgs = (n_expert <= 128) ? (est_wgs + 1) / 2 : est_wgs;
    if (eff_wgs <= 16) return 8;
    if (eff_wgs <= 32) return (rw == 1) ? 4 : 8;
    if (eff_wgs <= 128) return 4;
    return 1;
}

static int64_t kctr_bytes_for(const Exl3iMoeGeom* g, int64_t T, int rw) {
    return align256(exl3i_moe_max_units(T, g->n_expert, rw) * (g->y_cols / 128) * 4);
}
static int64_t kpart_bytes_for(const Exl3iMoeGeom* g, int64_t T, int ksn) {
    if (ksn <= 1) return 0;
    const int64_t mats = g->op == EXL3I_MOE_GATE_UP ? 2 : 1;
    return align256((int64_t)ksn * T * mats * g->y_cols * 4);
}

static int64_t region_bytes(const Exl3iMoeGeom* g, int64_t T) {
    if (g->op == EXL3I_MOE_DOWN && g->h_rot) return 0;
    return align256(T * (g->op == EXL3I_MOE_GATE_UP ? 2 : 1) * g->K * 2);
}
static int64_t scratch_bytes(const Exl3iMoeGeom* g, int64_t T) {
    /* any form's unit table + worst-case KS scratch (KS runs only for T <= 64) + rotated rows */
    const int64_t u1 = exl3i_moe_unit_bytes(T, g->n_expert, 1);
    const int64_t u16 = exl3i_moe_unit_bytes(T, g->n_expert, 16);
    const int64_t u64 = exl3i_moe_unit_bytes(T, g->n_expert, 16 * EXL3I_MOE_MT);
    int64_t ub = u1 > u16 ? u1 : u16;
    if (u64 > ub) ub = u64;
    const int64_t t_ks = T < 64 ? T : 64;
    const int64_t kb = kctr_bytes_for(g, t_ks, 1);
    const int64_t pb = kpart_bytes_for(g, t_ks, 8);
    return ub + kb + pb + region_bytes(g, T);
}
static int64_t op_scratch(const RadArgs* a, int op) {
    Exl3iMoeGeom g;
    if (exl3i_moe_geom_parse(op, a->p, a->n_p, &g) != RAD_OK) return -1;
    return scratch_bytes(&g, g.M * g.top_k);
}
int64_t exl3i_moe_gu_scratch(const RadArgs* a) { return op_scratch(a, EXL3I_MOE_GATE_UP); }
int64_t exl3i_moe_dn_scratch(const RadArgs* a) { return op_scratch(a, EXL3I_MOE_DOWN); }
int64_t exl3i_moe_up_scratch(const RadArgs* a) { return op_scratch(a, EXL3I_MOE_UP); }

/* One table: `need` entries of plane p of an [N, K] weight as the layout hooks store it (or verbatim /km RAD_U32 for
 * non-gate_up ops). *s0: 0 for the pointer table, else the stacked form's bytes an entry. */
static int table(const RadTensor* t, int op, int p, int64_t N, int64_t K, int64_t y_cols, int m, int64_t need, int64_t* s0) {
    int64_t numel = 1;
    const int rec = p == EXL3I_MP_RECORD;
    if (t->rank < 2 || t->shape[0] < need) return RAD_E_SHAPE;
    for (uint32_t r = 1; r < t->rank; ++r) numel *= t->shape[r];
    if (rec) {
        if (op == EXL3I_MOE_GATE_UP ? t->dtype != EXL3I_DT_TILES : (t->dtype != EXL3I_DT_TILES && t->dtype != RAD_U32))
            return RAD_E_DTYPE;
        if (t->rank != 3 || t->shape[1] != N / 16 || t->shape[2] != exl3i_row_words(K, m)) return RAD_E_SHAPE;
    } else {
        if (t->dtype != RAD_F16) return RAD_E_DTYPE;
        if (numel != (p == EXL3I_MP_SVH ? N : p == EXL3I_MP_DN_SUH ? y_cols : K)) return RAD_E_SHAPE;
    }
    if (t->stride[0] != 0 && t->stride[0] < numel) return RAD_E_STRIDE;
    *s0 = t->stride[0] * (rec ? 4 : 2);
    if (t->stride[0] != 0) {   /* the stacked form's entries: the alignment the kernels read at */
        if (!rad_ptr_aligned(t->data, rec ? 4 : 8) || *s0 % (rec ? 4 : 8)) return RAD_E_ALIGN;
    } else if (!rad_ptr_aligned(t->data, 8)) {
        return RAD_E_ALIGN;
    }
    return RAD_OK;
}

static int fill(const RadArgs* a, int op, Exl3iMoe* q) {
    Exl3iMoeGeom g;
    const Exl3iMoePos* at = exl3i_moe_positions(op);
    int rc = exl3i_moe_geom_parse(op, a->p, a->n_p, &g);
    if (rc != RAD_OK) return rc;
    if (a->n_t < at->n_opd) return RAD_E_INVAL;
    const int gate_up = op == EXL3I_MOE_GATE_UP;
    const int up_only = op == EXL3I_MOE_UP;
    const int is_in_tok = gate_up || up_only;
    const RadTensor* x = rad_arg_in(a, at->x);
    const RadTensor* y = rad_arg_in(a, at->y);
    const RadTensor* ts = rad_arg_in(a, at->sorted);
    const RadTensor* to = rad_arg_in(a, at->offset);
    const RadTensor* tab[2][EXL3I_MP_N];
    if (!x || !y || !ts || !to) return RAD_E_INVAL;
    int n_odd = 0, n_want = 0;
    for (int c = 0; c < 2; ++c)
        for (int p = 0; p < EXL3I_MP_N; ++p) {
            tab[c][p] = at->plane[c][p] >= 0 ? rad_arg_in(a, at->plane[c][p]) : 0;
            if (at->plane[c][p] < 0 || p == EXL3I_MP_DN_SUH) continue;
            if (c == 0 && !tab[c][p]) return RAD_E_INVAL;
            if (c == 1) { ++n_want; n_odd += tab[c][p] != 0; }
        }
    if (n_odd != 0 && n_odd != n_want) return RAD_E_INVAL;
    const int n_class = n_odd ? 2 : 1;
    if (is_in_tok && g.h_rot)
        for (int c = 0; c < n_class; ++c)
            if (!tab[c][EXL3I_MP_DN_SUH]) return RAD_E_INVAL;
    if (is_in_tok ? x->dtype != RAD_F16 && x->dtype != RAD_BF16 : x->dtype != RAD_F16) return RAD_E_DTYPE;
    if (y->dtype != (is_in_tok ? (uint32_t)RAD_F16 : (uint32_t)RAD_BF16)) return RAD_E_DTYPE;
    if (ts->dtype != RAD_I32 || to->dtype != RAD_I32) return RAD_E_DTYPE;
    if (!rad_tensor_is_contiguous(ts) || !rad_tensor_is_contiguous(to)) return RAD_E_STRIDE;
    if (x->rank < 2 || y->rank < 2) return RAD_E_SHAPE;
    if (x->stride[x->rank - 1] != 1 || y->stride[y->rank - 1] != 1) return RAD_E_STRIDE;
    const int64_t T = rad_tensor_rows(y), xrows = rad_tensor_rows(x);
    const int64_t xp = rad_tensor_row_pitch(x), yp = rad_tensor_row_pitch(y);
    if (T < 1 || xrows < 1 || T > 0x7FFFFFFF / 2 || xrows > 0x7FFFFFFF) return RAD_E_SHAPE;
    if (rad_tensor_lastdim(y) != g.y_cols || rad_tensor_lastdim(x) < g.K) return RAD_E_SHAPE;
    if (rad_tensor_numel(ts) < T || rad_tensor_numel(to) < g.n_expert + 1) return RAD_E_SHAPE;
    if (!is_in_tok && xrows < T) return RAD_E_SHAPE;
    if (!rad_ptr_aligned(x->data, 8) || (xp * 2) % 8) return RAD_E_ALIGN;
    if (!rad_ptr_aligned(y->data, 16) || (yp * 2) % 16) return RAD_E_ALIGN;
    if (!rad_ptr_aligned(ts->data, 4) || !rad_ptr_aligned(to->data, 4)) return RAD_E_ALIGN;

    memset(q, 0, sizeof *q);
    Exl3r4dGemm* d = &q->q.g;
    for (int c = 0; c < 2; ++c) {
        const int cs = c < n_class ? c : 0;
        Exl3r4dCls* k = &d->cls[c];
        const int64_t need = exl3i_moe_class_entries(g.n_expert, n_class, cs);
        const void** ptr[EXL3I_MP_N] = { &k->codes, &k->suh, &k->suh1, &k->svh, &k->dn_suh };
        int64_t* s0[EXL3I_MP_N] = { &k->codes_s0, &k->suh_s0, &k->suh1_s0, &k->svh_s0, &k->dn_suh_s0 };
        for (int p = 0; p < EXL3I_MP_N; ++p) {
            const RadTensor* t = tab[cs][p];
            if (!t || (p == EXL3I_MP_DN_SUH && !g.h_rot) || need == 0) continue;   /* a class of no experts: never read */
            rc = table(t, op, p, g.N, g.K, g.y_cols, g.m, need, s0[p]);
            if (rc != RAD_OK) return rc;
            *ptr[p] = t->data;
        }
        k->rows = (int32_t)g.N;
        k->cols = (int32_t)g.K;
    }
    const int rw = form_rw(op, T, g.top_k, g.n_expert);
    const int rot = !(op == EXL3I_MOE_DOWN && g.h_rot);
    /* Inline rotation & unit scan win all the way through T=512 (C=8 DFlash2 verify steps):
     * saves 120 launches/step (units+prep) and -14..18 us/layer on TP=2, while down (rot=0)
     * never needs prep at single-tile widths. */
    const int prep = (rw > 16) || (rot && T > 512);
    const int ksn = pick_ksn(T, g.n_expert, g.K, g.y_cols, rw, prep);
    const int64_t ub = exl3i_moe_unit_bytes(T, g.n_expert, rw);
    const int64_t kb = ksn > 1 ? kctr_bytes_for(&g, T, rw) : 0;
    const int64_t pb = kpart_bytes_for(&g, T, ksn);
    const int64_t need = ub + kb + pb + region_bytes(&g, T);
    if (!a->scratch || a->scratch_bytes < need) return RAD_E_SCRATCH;
    if (!rad_ptr_aligned(a->scratch, 256)) return RAD_E_ALIGN;
    q->units = (int32_t*)a->scratch;
    q->gate_up = gate_up ? 1 : up_only ? 2 : 0;
    q->rw = rw;
    q->max_units = (int32_t)exl3i_moe_max_units(T, g.n_expert, rw);
    q->rot = rot;
    q->prep = prep;
    q->chain = ((rw == 1 || rw == 16) && rad_param_geti(a->p, a->n_p, "chain", 0) != 0) ? 1 : 0;
    d->x = x->data;
    d->y = y->data;
    d->sorted = (const int32_t*)ts->data;
    d->off = (const int32_t*)to->data;
    d->x_pitch = xp;
    d->y_pitch = yp;
    if (q->rot) {
        d->xr = (char*)a->scratch + ub + kb + pb;
        d->xr_pitch = (gate_up ? 2 : 1) * g.K;
    } else {   /* down reads gate_up/up's rotated h in place */
        d->xr = x->data;
        d->xr_pitch = xp;
    }
    if ((int64_t)T * d->xr_pitch * 2 + 4 * g.K >= ((int64_t)1 << 31)) return RAD_E_UNSUPPORTED;   /* ars num_records is 0x7fffffff */
    d->T = (int32_t)T;
    d->n_tok = (int32_t)xrows;
    d->n_expert = (int32_t)g.n_expert;
    d->top_k = (int32_t)g.top_k;
    d->n_class = n_class;
    d->y_cols = (int32_t)g.y_cols;
    d->x_bf16 = x->dtype == RAD_BF16;
    d->y_dt = 0;   /* down: bf16 (gate_up/up epilogue writes f16 h whatever this says) */
    d->sk = 1;
    d->chunk = 16;
    d->nslot = q->max_units;
    d->h_rot = is_in_tok ? g.h_rot : 0;
    d->limit = gate_up ? g.limit : 0.0f;
    d->glu = is_in_tok ? g.glu : 0;
    q->q.m = g.m;
    q->q.cb = g.cb;
    q->q.ksn = ksn;
    q->q.kctr = ksn > 1 ? (unsigned*)((char*)a->scratch + ub) : NULL;
    q->q.part = ksn > 1 ? (float*)((char*)a->scratch + ub + kb) : NULL;
    return RAD_OK;
}

static int op_launch(const RadArgs* a, RadStream s, int op) {
    Exl3iMoe q;
    const int rc = fill(a, op, &q);
    if (rc != RAD_OK) return rc;
    if (q.q.cb == EXL3I_CB_MAD) return exl3i_launch_moe_mad(&q, s);
    if (q.q.cb == EXL3I_CB_GF2) return exl3i_launch_moe_gf2(&q, s);
    return RAD_E_UNSUPPORTED;
}
int exl3i_moe_gu_launch(const RadArgs* a, RadStream s) { return op_launch(a, s, EXL3I_MOE_GATE_UP); }
int exl3i_moe_dn_launch(const RadArgs* a, RadStream s) { return op_launch(a, s, EXL3I_MOE_DOWN); }
int exl3i_moe_up_launch(const RadArgs* a, RadStream s) { return op_launch(a, s, EXL3I_MOE_UP); }

/* ------------------------------------------------------------------ the layout hooks (one table entry = one plane of
 * one expert's exl3i encoding) */

static int check(int op, int operand, const RadParam* p, int n_p, const RadEncoding* enc, const int* sel,
                 const RadTensor* planes, int n_planes, int* plane, int64_t* rows, int64_t* cols, int* m, int* km_out) {
    Exl3iMoeGeom g;
    int em, ecb, stacked, o16, km = 0;
    int64_t er, ec;
    const int pl = exl3i_moe_plane_of(op, operand, 0);
    if (pl < 0) return RAD_E_UNSUPPORTED;
    if (exl3i_moe_geom_parse(op, p, n_p, &g) != RAD_OK) return RAD_E_SHAPE;
    if (exl3i_encoding_read_ext(enc, &em, &ecb, &stacked, &er, &ec, &o16, &km) != RAD_OK) return RAD_E_DTYPE;
    if (o16 || ecb != g.cb) return RAD_E_DTYPE;
    if (km && op == EXL3I_MOE_GATE_UP) return RAD_E_DTYPE;
    if (n_planes != 1 || !sel || !planes || sel[0] < 0 || sel[0] >= (int)enc->n_planes) return RAD_E_SHAPE;
    if (strcmp(enc->plane[sel[0]].role, exl3i_moe_role(pl)) != 0) return RAD_E_SHAPE;
    if (planes[0].rank != 2) return RAD_E_SHAPE;
    if (pl == EXL3I_MP_DN_SUH) {   /* down's suh: a plane of the DOWN weight [hidden, y_cols] (or TP slice of it) */
        if (g.y_cols > ec || ec % g.y_cols || planes[0].dtype != RAD_F16 ||
            planes[0].shape[0] * planes[0].shape[1] != g.y_cols)
            return RAD_E_SHAPE;
    } else {
        if (em != g.m) return RAD_E_DTYPE;
        if (g.N > er || g.K > ec || er % g.N || ec % g.K || stacked != (op == EXL3I_MOE_GATE_UP))
            return RAD_E_SHAPE;
        if (km && (g.N != er || g.K != ec)) return RAD_E_DTYPE;
        if (pl == EXL3I_MP_RECORD) {
            if (planes[0].dtype != RAD_U32) return RAD_E_DTYPE;
            if (planes[0].shape[0] != g.N / 16 || planes[0].shape[1] != exl3i_row_words(g.K, em)) return RAD_E_SHAPE;
        } else {
            if (planes[0].dtype != RAD_F16) return RAD_E_DTYPE;
            if (planes[0].shape[0] * planes[0].shape[1] != (pl == EXL3I_MP_SVH ? g.N : g.K)) return RAD_E_SHAPE;
        }
    }
    *plane = pl;
    *rows = g.N;
    *cols = g.K;
    *m = em;
    if (km_out) *km_out = km;
    return RAD_OK;
}

static int64_t record_bytes(int64_t rows, int64_t cols, int m) { return rows / 16 * exl3i_row_words(cols, m) * 4; }

static int op_layout(int op, const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel,
                     const RadTensor* planes, int n_planes, RadLayout* out) {
    int64_t rows, cols;
    int m, pl, km = 0;
    const int rc = check(op, operand, p, n_p, enc, sel, planes, n_planes, &pl, &rows, &cols, &m, &km);
    if (rc != RAD_OK) return rc;
    /* Pre-tiled k-major experts (/km): already in the exact layout the kernel reads, so declare identity
     * (RAD_E_UNSUPPORTED -> w.identity = true -> weight_file_direct = true for O_DIRECT SSD tiering). */
    if (km) return RAD_E_UNSUPPORTED;
    if (!out) return RAD_E_INVAL;
    memset(out, 0, sizeof *out);
    out->rank = 2;
    out->shape[0] = planes[0].shape[0];
    out->shape[1] = planes[0].shape[1];
    out->align = 256;
    if (pl != EXL3I_MP_RECORD) {
        out->tag = "exl3i.f16.vec";
        out->dtype = RAD_F16;
        out->bytes = planes[0].shape[0] * planes[0].shape[1] * 2;
        return RAD_OK;
    }
    out->tag = "exl3i.tiles.kmajor";
    out->dtype = EXL3I_DT_TILES;
    out->bytes = record_bytes(rows, cols, m);
    return RAD_OK;
}

static int op_relayout(int op, const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel,
                       const RadTensor* planes, int n_planes, void* dst, int64_t dst_bytes) {
    int64_t rows, cols;
    int m, pl, km = 0;
    const int rc = check(op, operand, p, n_p, enc, sel, planes, n_planes, &pl, &rows, &cols, &m, &km);
    if (rc != RAD_OK) return rc;
    if (pl != EXL3I_MP_RECORD) {
        const int64_t b = planes[0].shape[0] * planes[0].shape[1] * 2;
        if (!dst || !planes[0].data || dst_bytes < b) return RAD_E_INVAL;
        memcpy(dst, planes[0].data, (size_t)b);
        return RAD_OK;
    }
    const int64_t rb = record_bytes(rows, cols, m);
    if (!dst || !planes[0].data || dst_bytes < rb) return RAD_E_INVAL;
    if (km) memcpy(dst, planes[0].data, (size_t)rb);
    else exl3i_rows_to_tiles((const uint32_t*)planes[0].data, rows, cols, m, (uint32_t*)dst);
    return RAD_OK;
}

static int op_unrelayout(int op, const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel,
                         const void* src, int64_t src_bytes, const RadTensor* planes, int n_planes) {
    int64_t rows, cols;
    int m, pl, km = 0;
    const int rc = check(op, operand, p, n_p, enc, sel, planes, n_planes, &pl, &rows, &cols, &m, &km);
    if (rc != RAD_OK) return rc;
    if (pl != EXL3I_MP_RECORD) {
        const int64_t b = planes[0].shape[0] * planes[0].shape[1] * 2;
        if (!src || !planes[0].data || src_bytes < b) return RAD_E_INVAL;
        memcpy(planes[0].data, src, (size_t)b);
        return RAD_OK;
    }
    const int64_t rb = record_bytes(rows, cols, m);
    if (!src || !planes[0].data || src_bytes < rb) return RAD_E_INVAL;
    if (km) memcpy(planes[0].data, src, (size_t)rb);
    else exl3i_tiles_to_rows((const uint32_t*)src, rows, cols, m, (uint32_t*)planes[0].data);
    return RAD_OK;
}

#define EXL3I_MOE_HOOKS(tag, OP)                                                                                        \
    int exl3i_moe_##tag##_layout(const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel,       \
                                 const RadTensor* planes, int n_planes, RadLayout* out) {                              \
        return op_layout(OP, p, n_p, operand, enc, sel, planes, n_planes, out);                                        \
    }                                                                                                                   \
    int exl3i_moe_##tag##_relayout(const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel,     \
                                   const RadTensor* planes, int n_planes, void* dst, int64_t dst_bytes) {              \
        return op_relayout(OP, p, n_p, operand, enc, sel, planes, n_planes, dst, dst_bytes);                           \
    }                                                                                                                   \
    int exl3i_moe_##tag##_unrelayout(const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel,   \
                                     const void* src, int64_t src_bytes, const RadTensor* planes, int n_planes) {      \
        return op_unrelayout(OP, p, n_p, operand, enc, sel, src, src_bytes, planes, n_planes);                         \
    }
EXL3I_MOE_HOOKS(gu, EXL3I_MOE_GATE_UP)
EXL3I_MOE_HOOKS(dn, EXL3I_MOE_DOWN)
EXL3I_MOE_HOOKS(up, EXL3I_MOE_UP)
#undef EXL3I_MOE_HOOKS

/* ------------------------------------------------------------------ the shape hook: the operands as a tool
 * synthesises them (tables STACKED, in the container's form; both classes present) */
static void desc(RadOpdDesc* d, uint32_t dt, uint32_t rank, const int64_t* shape, uint32_t fill) {
    memset(d, 0, sizeof *d);
    d->dtype = dt;
    d->rank = rank;
    for (uint32_t r = 0; r < rank; ++r) d->shape[r] = shape[r];
    d->fill = fill;
    d->idx_const = -1;
}
static int op_shape(int op, const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    Exl3iMoeGeom g;
    const Exl3iMoePos* at = exl3i_moe_positions(op);
    if (exl3i_moe_geom_parse(op, p, n_p, &g) != RAD_OK) return RAD_E_UNSUPPORTED;
    if (operand < 0 || operand >= at->n_opd || !out) return RAD_E_SHAPE;
    const int64_t T = g.M * g.top_k;
    int cls = 0;
    const int pl = exl3i_moe_plane_of(op, operand, &cls);
    const int is_in_tok = op == EXL3I_MOE_GATE_UP || op == EXL3I_MOE_UP;
    if (operand == at->x) {
        desc(out, RAD_F16, 2, (int64_t[]){ is_in_tok ? g.M : T, g.K }, RAD_FILL_NORMAL);
    } else if (operand == at->y) {
        desc(out, is_in_tok ? RAD_F16 : RAD_BF16, 2, (int64_t[]){ T, g.y_cols }, RAD_FILL_NORMAL);
    } else if (operand == at->sorted) {
        desc(out, RAD_I32, 1, (int64_t[]){ T }, RAD_FILL_INDEX);
        out->idx_max = T;
    } else if (operand == at->offset) {
        desc(out, RAD_I32, 1, (int64_t[]){ g.n_expert + 1 }, RAD_FILL_INDEX);
        out->idx_max = T + 1;
        out->flags = RAD_OPD_F_IDX_CU;
    } else if (pl >= 0) {
        const int64_t ent = exl3i_moe_class_entries(g.n_expert, 2, cls);
        if (pl == EXL3I_MP_RECORD) {
            desc(out, RAD_U32, 3, (int64_t[]){ ent, g.N / 16, exl3i_row_words(g.K, g.m) }, RAD_FILL_INDEX);
            out->idx_max = (int64_t)1 << 32;
        } else {
            desc(out, RAD_F16, 2,
                 (int64_t[]){ ent, pl == EXL3I_MP_SVH ? g.N : pl == EXL3I_MP_DN_SUH ? g.y_cols : g.K }, RAD_FILL_NORMAL);
            if (pl == EXL3I_MP_DN_SUH && !g.h_rot) out->flags = RAD_OPD_F_ABSENT;
        }
    } else {
        return RAD_E_SHAPE;
    }
    return RAD_OK;
}
int exl3i_moe_gu_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    return op_shape(EXL3I_MOE_GATE_UP, p, n_p, operand, out);
}
int exl3i_moe_dn_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    return op_shape(EXL3I_MOE_DOWN, p, n_p, operand, out);
}
int exl3i_moe_up_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    return op_shape(EXL3I_MOE_UP, p, n_p, operand, out);
}
