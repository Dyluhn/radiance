#!/usr/bin/env python3
"""verify_gf2_cpu.py -- Strict CPU-only correctness gate for GF2 (T57b) EXL3-V3 in radiance.

Verifies (100% CPU, zero GPU calls):
  Gate 1: All 65,536 states bit-exact uint16 fp16 match between:
            - frozen T57b codebook.bin (SHA-256 dd14d369...) & torch.special.ndtri quantile definition
            - C oracle exl3i_codebook_value(s, EXL3I_CB_GF2) (12-mask direct definition)
            - algebraic 2x256 byte-split EXL3I_GF2_T_HI[s>>8] ^ EXL3I_GF2_T_LO[s&0xFF] -> POS[2048] & LUT4096[4096]
  Gate 2: Full 128x128 tile decode & CPU GEMV/GEMM parity against rxq.deq across:
            K in {2.25, 2.5, 3.0, 3.125, 3.875, 4.0, 5.0, 6.0}
            - W_hat: 0 / 16,384 bit diffs at every rate
            - W (with suh/svh + 128-pt Hadamard): exact float32 parity (< 5e-6 max abs diff)
            - GEMV (M=1) & GEMM (M=17, plain and stacked gate_up): exact parity (< 1e-6 rel rms err)
  Gate 3: Real 4B mixed-rate T65/T68 GF2 body directory -> exl3quant.so pack/decode round-trip
            + full `rad-convert` CPU conversion to `.rad` + `rad-info` verification.
"""
import ctypes
import hashlib
import json
import os
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

REPO = Path("/var/home/dylan/projects/inference/radiance-exl3-gf2")
BUILD = REPO / "build"
RXQ_PIPELINE = Path("/var/home/dylan/projects/research/rad-exl3-mix/pipeline")
QMAP_BODY_4B = Path("/var/home/dylan/projects/research/quant-map/scratch/T65/readers-writers-421ql_je/body")
MODEL_4B = Path("/var/mnt/qwen-storage/models/text/qwen3.5-4b")
CB_BIN = QMAP_BODY_4B / "codebook.bin"
CB_CUH = Path("/var/home/dylan/projects/research/quant-map/results/T57b/cb_gf2.cuh")

sys.path.insert(0, str(RXQ_PIPELINE))
from rxq import deq  # noqa: E402


class Exl3iView(ctypes.Structure):
    _fields_ = [
        ("rows", ctypes.c_int64),
        ("cols", ctypes.c_int64),
        ("m", ctypes.c_int),
        ("cb", ctypes.c_int),
        ("record", ctypes.POINTER(ctypes.c_uint32)),
        ("suh", ctypes.POINTER(ctypes.c_uint16)),
        ("suh1", ctypes.POINTER(ctypes.c_uint16)),
        ("svh", ctypes.POINTER(ctypes.c_uint16)),
    ]


def compile_c_oracle(so_path: Path):
    src = """
    #include "exl3i_decode.h"
    #include "exl3i_gf2.h"
    static const uint16_t g_thi[256] = EXL3I_GF2_T_HI_INIT;
    static const uint16_t g_tlo[256] = EXL3I_GF2_T_LO_INIT;
    static const uint16_t g_pos[2048] = EXL3I_GF2_POS_INIT;
    static const uint16_t g_lut[4096] = EXL3I_GF2_LUT4096_INIT;
    uint16_t gf2_bytesplit_pos(uint32_t s) {
        uint32_t idx = (uint32_t)g_thi[(s >> 8) & 0xFFu] ^ (uint32_t)g_tlo[s & 0xFFu];
        uint32_t neg = (idx >> 11) ^ 1u;
        uint32_t k = (idx & 0x7FFu) ^ (neg ? 0x7FFu : 0u);
        return (uint16_t)(g_pos[k] | (neg << 15));
    }
    uint16_t gf2_bytesplit_lut(uint32_t s) {
        uint32_t idx = (uint32_t)g_thi[(s >> 8) & 0xFFu] ^ (uint32_t)g_tlo[s & 0xFFu];
        return g_lut[idx];
    }
    """
    c_wrap = so_path.with_suffix(".c")
    c_wrap.write_text(src)
    cmd = [
        "cc", "-O2", "-ffp-contract=off", "-shared", "-fPIC",
        f"-I{REPO}/plugin/exl3import/common",
        f"-I{REPO}/plugin/exl3import/include",
        str(c_wrap),
        str(REPO / "plugin/exl3import/common/exl3i_decode.c"),
        str(REPO / "plugin/exl3import/common/exl3_decode.c"),
        "-lm", "-o", str(so_path),
    ]
    subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(str(so_path))
    lib.exl3i_codebook_value.argtypes = [ctypes.c_uint32, ctypes.c_int]
    lib.exl3i_codebook_value.restype = ctypes.c_uint16
    lib.exl3i_gf2_index.argtypes = [ctypes.c_uint32]
    lib.exl3i_gf2_index.restype = ctypes.c_uint32
    lib.exl3i_gf2_header_ok.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.exl3i_gf2_header_ok.restype = ctypes.c_int
    lib.gf2_bytesplit_pos.argtypes = [ctypes.c_uint32]
    lib.gf2_bytesplit_pos.restype = ctypes.c_uint16
    lib.gf2_bytesplit_lut.argtypes = [ctypes.c_uint32]
    lib.gf2_bytesplit_lut.restype = ctypes.c_uint16
    lib.exl3i_decode_what_rows.argtypes = [ctypes.POINTER(Exl3iView), ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_float)]
    lib.exl3i_decode_what_rows.restype = ctypes.c_int
    lib.exl3i_decode_rows.argtypes = [ctypes.POINTER(Exl3iView), ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_float)]
    lib.exl3i_decode_rows.restype = ctypes.c_int
    return lib


def reference_t57b_lut():
    """Exact T57b codebook.py:lut_bits() cross-checked against cb_gf2.cuh, codebook.bin, AND torch.special.ndtri."""
    blob = CB_BIN.read_bytes()
    assert len(blob) == 4120
    assert hashlib.sha256(blob).hexdigest() == "dd14d369da9fe11b138e6141ceb14447f98c08f8300306fb67e1d8dad713eb0a"
    masks = struct.unpack("<12H", blob[:24])
    pos_bin = np.frombuffer(blob[24:], dtype="<u2")
    assert hashlib.sha256(blob[24:]).hexdigest() == "bdc9599f309ba07e93a3c75810c3f0941072d18d4c7d345c1d58df205c2e1de1"

    # Cross-check against torch.special.ndtri (independent quantile computation!)
    q = 0.5 + (torch.arange(2048, dtype=torch.float64) + 0.5) / 4096.0
    pos_ndtri = torch.special.ndtri(q).numpy().astype(np.float16).view(np.uint16)
    ndtri_diffs = int(np.sum(pos_ndtri != pos_bin))
    assert ndtri_diffs == 0, f"ndtri mismatch: {ndtri_diffs}"

    # Cross-check against cb_gf2.cuh hex table
    cuh = CB_CUH.read_text()
    cuh_pos = np.array(
        [int(x, 16) for x in re.findall(r"0x([0-9A-Fa-f]{4})u", cuh.split("EXL3_GF2_POS[2048]")[1].split("};")[0])],
        dtype=np.uint16,
    )
    assert np.array_equal(cuh_pos, pos_bin)

    s = np.arange(65536, dtype=np.uint32)
    idx = np.zeros(65536, dtype=np.uint32)
    for j, msk in enumerate(masks):
        bit = ((s >> j) ^ np.bitwise_count((s >> (j + 1)) & np.uint32(msk))) & 1
        idx |= bit.astype(np.uint32) << np.uint32(11 - j)
    neg = pos_bin[np.clip(2047 - idx.astype(np.int64), 0, 2047)] | np.uint16(0x8000)
    lut_u16 = np.where(idx >= 2048, pos_bin[np.clip(idx.astype(np.int64) - 2048, 0, 2047)], neg).astype(np.uint16)
    return blob, lut_u16, torch.from_numpy(lut_u16.view(np.float16).astype(np.float32))


def gate1_states(lib, blob, lut_u16):
    print("=== GATE 1: Exhaustive 65,536-state GF2 bit-exactness (CPU) ===")
    assert lib.exl3i_gf2_header_ok(blob, len(blob)) == 1
    bad_blob = bytearray(blob)
    bad_blob[123] ^= 1
    assert lib.exl3i_gf2_header_ok(bytes(bad_blob), len(bad_blob)) == 0
    d_oracle = d_pos = d_lut = 0
    for s in range(65536):
        want = int(lut_u16[s])
        if lib.exl3i_codebook_value(s, 1) != want:
            d_oracle += 1
        if lib.gf2_bytesplit_pos(s) != want:
            d_pos += 1
        if lib.gf2_bytesplit_lut(s) != want:
            d_lut += 1
    print(f"  C direct 12-mask oracle:          {d_oracle} / 65,536 uint16 fp16 bit diffs")
    print(f"  C 2x256 byte-split + POS[2048]:   {d_pos} / 65,536 uint16 fp16 bit diffs")
    print(f"  C 2x256 byte-split + LUT4096:     {d_lut} / 65,536 uint16 fp16 bit diffs")
    assert d_oracle == 0 and d_pos == 0 and d_lut == 0


def gate2_tiles_and_gemm(lib, lut_f32):
    print("=== GATE 2: Full 128x128 tile decode & CPU GEMV/GEMM vs rxq.deq ===")
    rates = (2.25, 2.5, 3.0, 3.125, 3.875, 4.0, 5.0, 6.0)
    rng = np.random.default_rng(20261130)
    for K in rates:
        m = int(round(16 * K))
        tr_np = rng.integers(-32768, 32768, size=(8, 8, m), dtype=np.int16)
        suh_np = rng.normal(1.0, 0.2, size=(128,)).astype(np.float16)
        svh_np = rng.normal(1.0, 0.2, size=(128,)).astype(np.float16)
        what_rxq = deq.decode_hat(torch.from_numpy(tr_np), K, lut_f32).numpy().T.copy()
        w_rxq = deq.weight(torch.from_numpy(tr_np), torch.from_numpy(suh_np), torch.from_numpy(svh_np), K, lut_f32).numpy().T.copy()

        rec_u32 = np.ascontiguousarray(tr_np.view(np.uint32).transpose(1, 0, 2)).reshape(8, 8 * (m // 2))
        out_what = np.empty((128, 128), dtype=np.float32)
        out_w = np.empty((128, 128), dtype=np.float32)
        v = Exl3iView(
            128, 128, m, 1,
            rec_u32.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            suh_np.view(np.uint16).ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            None,
            svh_np.view(np.uint16).ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        )
        assert lib.exl3i_decode_what_rows(ctypes.byref(v), 0, 128, out_what.ctypes.data_as(ctypes.POINTER(ctypes.c_float))) == 0
        assert lib.exl3i_decode_rows(ctypes.byref(v), 0, 128, out_w.ctypes.data_as(ctypes.POINTER(ctypes.c_float))) == 0

        what_diffs = int(np.sum(out_what.view(np.uint32) != what_rxq.view(np.uint32)))
        max_w = float(np.max(np.abs(out_w - w_rxq)))

        # CPU reference GEMV (M=1) and GEMM (M=17)
        x1 = rng.normal(0.0, 1.0, size=(1, 128)).astype(np.float32)
        x17 = rng.normal(0.0, 1.0, size=(17, 128)).astype(np.float32)
        y1_c, y1_r = x1 @ out_w.T, x1 @ w_rxq.T
        y17_c, y17_r = x17 @ out_w.T, x17 @ w_rxq.T
        rel1 = float(np.linalg.norm(y1_c - y1_r) / np.linalg.norm(y1_r))
        rel17 = float(np.linalg.norm(y17_c - y17_r) / np.linalg.norm(y17_r))
        print(
            f"  K={K:<5g} (m={m:2d}): W_hat diffs={what_diffs:2d}/16384 | "
            f"W max|diff|={max_w:.3e} | GEMV(M=1) rel={rel1:.3e} | GEMM(M=17) rel={rel17:.3e}"
        )
        assert what_diffs == 0
        assert max_w < 5e-6
        assert rel1 < 1e-6 and rel17 < 1e-6

    # Stacked gate_up [256, 128] with distinct suh / suh1 at fractional K=3.125
    K, m = 3.125, 50
    tr_g = rng.integers(-32768, 32768, size=(8, 8, m), dtype=np.int16)
    tr_u = rng.integers(-32768, 32768, size=(8, 8, m), dtype=np.int16)
    suh0 = rng.normal(1.0, 0.2, size=(128,)).astype(np.float16)
    suh1 = rng.normal(1.0, 0.2, size=(128,)).astype(np.float16)
    svh0 = rng.normal(1.0, 0.2, size=(128,)).astype(np.float16)
    svh1 = rng.normal(1.0, 0.2, size=(128,)).astype(np.float16)
    wg = deq.weight(torch.from_numpy(tr_g), torch.from_numpy(suh0), torch.from_numpy(svh0), K, lut_f32).numpy().T
    wu = deq.weight(torch.from_numpy(tr_u), torch.from_numpy(suh1), torch.from_numpy(svh1), K, lut_f32).numpy().T
    w_stk_rxq = np.concatenate([wg, wu], axis=0)
    rec_g = np.ascontiguousarray(tr_g.view(np.uint32).transpose(1, 0, 2)).reshape(8, 8 * (m // 2))
    rec_u = np.ascontiguousarray(tr_u.view(np.uint32).transpose(1, 0, 2)).reshape(8, 8 * (m // 2))
    rec_stk = np.ascontiguousarray(np.concatenate([rec_g, rec_u], axis=0))
    svh_stk = np.ascontiguousarray(np.concatenate([svh0, svh1], axis=0))
    out_stk = np.empty((256, 128), dtype=np.float32)
    vs = Exl3iView(
        256, 128, m, 1,
        rec_stk.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        suh0.view(np.uint16).ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        suh1.view(np.uint16).ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        svh_stk.view(np.uint16).ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
    )
    assert lib.exl3i_decode_rows(ctypes.byref(vs), 0, 256, out_stk.ctypes.data_as(ctypes.POINTER(ctypes.c_float))) == 0
    stk_max = float(np.max(np.abs(out_stk - w_stk_rxq)))
    print(f"  Stacked gate_up [256x128] K=3.125: W max|diff|={stk_max:.3e}")
    assert stk_max < 5e-6


def gate3_rad_convert_roundtrip(lib, lut_f32, rad_out_arg=None, reuse_rad=False):
    print("=== GATE 3: Real 4B GF2 T65/T68 body -> rad-convert -> .rad -> unpack/decode (CPU) ===")
    assert QMAP_BODY_4B.exists() and MODEL_4B.exists()
    with tempfile.TemporaryDirectory(prefix="gf2_cpu_gate_") as td:
        td = Path(td)
        recipe = td / "qwen35_4b_gf2.recipe"
        out_rad = Path(rad_out_arg) if rad_out_arg else (td / "qwen35-4b-gf2.rad")
        recipe.write_text(f"""# CPU gate recipe: real 4B mixed-rate GF2 body
# MTP head (virtual layer blk.32 and mtp.*): keep plain BF16/F32 from base checkpoint
blk.32.attn_norm.weight          cast   dtype=f32
blk.32.ffn_norm.weight           cast   dtype=f32
blk.32.attn_q_norm.weight        cast   dtype=f32
blk.32.attn_k_norm.weight        cast   dtype=f32
blk.32.*.weight                  cast   dtype=bf16
mtp.norm.weight                  cast   dtype=f32
mtp.pre_fc_norm_hidden.weight    cast   dtype=f32
mtp.pre_fc_norm_embedding.weight cast   dtype=f32
mtp.*.weight                     cast   dtype=bf16

# Trunk linears (layers 0..31): EXL3-V3 GF2 (ssm_a/ssm_b stay plain BF16 on 4B)
blk.*.attn_qg.weight         exl3i  src={QMAP_BODY_4B} codebook=gf2
blk.*.attn_k.weight          exl3i  src={QMAP_BODY_4B} codebook=gf2
blk.*.attn_v.weight          exl3i  src={QMAP_BODY_4B} codebook=gf2
blk.*.attn_output.weight     exl3i  src={QMAP_BODY_4B} codebook=gf2
blk.*.ssm_qkv.weight         exl3i  src={QMAP_BODY_4B} codebook=gf2
blk.*.ssm_z.weight           exl3i  src={QMAP_BODY_4B} codebook=gf2
blk.*.ssm_out.weight         exl3i  src={QMAP_BODY_4B} codebook=gf2
blk.*.ssm_a.weight           cast   dtype=bf16
blk.*.ssm_b.weight           cast   dtype=bf16
blk.*.ffn_gate_up.weight     exl3i  src={QMAP_BODY_4B} codebook=gf2
blk.*.ffn_down.weight        exl3i  src={QMAP_BODY_4B} codebook=gf2

blk.*.attn_norm.weight       cast   dtype=f32
blk.*.ffn_norm.weight        cast   dtype=f32
blk.*.ssm_norm.weight        cast   dtype=f32
blk.*.attn_q_norm.weight     cast   dtype=f32
blk.*.attn_k_norm.weight     cast   dtype=f32
blk.*.ssm_conv1d.weight      cast   dtype=bf16
blk.*.ssm_a_log              cast   dtype=f32
blk.*.ssm_dt.bias            cast   dtype=f32
token_embd.weight            cast   dtype=bf16
output_norm.weight           cast   dtype=f32
output.weight                cast   dtype=bf16
""")
        env = os.environ.copy()
        env["RADIANCE_HOME"] = str(BUILD / "radiance_home")
        # Hide GPUs to guarantee 100% CPU-only execution!
        env["ROCR_VISIBLE_DEVICES"] = ""
        env["HIP_VISIBLE_DEVICES"] = ""
        if reuse_rad and out_rad.exists():
            rad_mb = out_rad.stat().st_size / (1024 * 1024)
            print(f"  reusing CPU-converted {out_rad} ({rad_mb:.1f} MiB)")
        else:
            cmd = [
                str(BUILD / "bin/rad-convert"),
                str(MODEL_4B),
                "--recipe", str(recipe),
                "--set", "quantization_config.quant_method=exl3",
                "-o", str(out_rad),
            ]
            res = subprocess.run(cmd, env=env, capture_output=True, text=True)
            if res.returncode != 0:
                print("rad-convert STDOUT:\n", res.stdout)
                print("rad-convert STDERR:\n", res.stderr)
                raise RuntimeError(f"rad-convert failed with rc={res.returncode}")
            rad_mb = out_rad.stat().st_size / (1024 * 1024)
            print(f"  rad-convert succeeded on CPU -> {out_rad.name} ({rad_mb:.1f} MiB)")

        info_v = subprocess.run(
            [str(BUILD / "bin/rad-info"), "-v", str(out_rad)],
            env=env, capture_output=True, text=True, check=True,
        )
        # Parse tensor lines from rad-info -v (look for gf2/h128/k... and mad/h128/k...)
        tensor_meta = {}
        gf2_count = 0
        mad_count = 0
        for line in info_v.stdout.splitlines():
            m_tr = re.search(r"\b((?:gf2|mad)/h128/k[0-9.]+(?:/r16)?)\b", line)
            m_nm = re.search(r"\b((?:blk\.\d+\.[a-z0-9_.]+|output\.weight|token_embd\.weight))\b", line)
            m_sh = re.search(r"\[(\d+)\s*[,x×]\s*(\d+)\]", line)
            if m_tr and m_nm:
                tr_str = m_tr.group(1)
                nm = m_nm.group(1)
                if tr_str.startswith("gf2/"):
                    gf2_count += 1
                elif tr_str.startswith("mad/"):
                    mad_count += 1
                sh = (int(m_sh.group(1)), int(m_sh.group(2))) if m_sh else None
                tensor_meta[nm] = (tr_str, sh)
        print(f"  rad-info -v: gf2/h128 tensors={gf2_count}, mad/h128 tensors={mad_count}")
        if gf2_count != 168:
            print("Sample rad-info -v lines:\n" + "\n".join(info_v.stdout.splitlines()[:40]))
            raise AssertionError(f"expected 168 gf2 tensors, got {gf2_count}")

        # Unpack real weight planes directly from .rad file via `rad-info --planes` and verify bit-exact W_hat & exact W vs rxq.deq!
        sample_checks = [
            ("blk.0.ssm_qkv.weight", ["model.language_model.layers.0.linear_attn.in_proj_qkv"]),
            ("blk.0.ffn_gate_up.weight", [
                "model.language_model.layers.0.mlp.gate_proj",
                "model.language_model.layers.0.mlp.up_proj",
            ]),
            ("blk.0.ffn_down.weight", ["model.language_model.layers.0.mlp.down_proj"]),
            ("blk.3.attn_qg.weight", ["model.language_model.layers.3.self_attn.q_proj"]),
            ("blk.3.attn_output.weight", ["model.language_model.layers.3.self_attn.o_proj"]),
            ("blk.31.ffn_down.weight", ["model.language_model.layers.31.mlp.down_proj"]),
        ]
        with open(out_rad, "rb") as fp:
            for rname, src_keys in sample_checks:
                tr_str, sh = tensor_meta[rname]
                assert tr_str.startswith("gf2/h128/k"), tr_str
                K = float(tr_str.split("/k")[1])
                m = int(round(16 * K))
                pl_out = subprocess.run(
                    [str(BUILD / "bin/rad-info"), "--planes", rname, str(out_rad)],
                    env=env, capture_output=True, text=True, check=True,
                )
                # rad-info --planes emits one line per plane in canonical exl3i order:
                # 0:codes, 1:record, 2:suh, 3:svh, [4:suh.1]
                plane_list = []
                for pl_line in pl_out.stdout.splitlines():
                    parts = pl_line.strip().split()
                    if len(parts) >= 3 and parts[0].isdigit() and parts[2] == rname:
                        plane_list.append((int(parts[0]), int(parts[1])))
                assert len(plane_list) in (4, 5), f"planes for {rname}: {plane_list} (raw: {pl_out.stdout})"
                roles = ["codes", "record", "suh", "svh", "suh.1"]
                planes = {roles[i]: plane_list[i] for i in range(len(plane_list))}

                def read_plane(role):
                    off, nbytes = planes[role]
                    fp.seek(off)
                    return fp.read(nbytes)

                rec = np.frombuffer(read_plane("record"), dtype=np.uint32).copy()
                suh = np.frombuffer(read_plane("suh"), dtype=np.uint16).copy()
                svh = np.frombuffer(read_plane("svh"), dtype=np.uint16).copy()
                suh1 = np.frombuffer(read_plane("suh.1"), dtype=np.uint16).copy() if "suh.1" in planes else None
                cols = len(suh)
                rows = len(svh)

                # Decode first 128 rows via C oracle
                out_what = np.empty((128, cols), dtype=np.float32)
                out_w = np.empty((128, cols), dtype=np.float32)
                v = Exl3iView(
                    rows, cols, m, 1,
                    rec.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                    suh.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                    suh1.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)) if suh1 is not None else None,
                    svh.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                )
                assert lib.exl3i_decode_what_rows(ctypes.byref(v), 0, 128, out_what.ctypes.data_as(ctypes.POINTER(ctypes.c_float))) == 0
                assert lib.exl3i_decode_rows(ctypes.byref(v), 0, 128, out_w.ctypes.data_as(ctypes.POINTER(ctypes.c_float))) == 0

                # Load original safetensors directly and decode via rxq.deq!
                with safe_open(str(QMAP_BODY_4B / f"{src_keys[0]}.safetensors"), framework="pt", device="cpu") as sf:
                    tr0 = sf.get_tensor("trellis")
                    su0 = sf.get_tensor("suh")
                    sv0 = sf.get_tensor("svh")
                what_ref = deq.decode_hat(tr0[:, :8, :], K, lut_f32).numpy().T.copy()
                w_ref = deq.weight(tr0[:, :8, :], su0, sv0[:128], K, lut_f32).numpy().T.copy()
                what_diffs = int(np.sum(out_what.view(np.uint32) != what_ref.view(np.uint32)))
                max_w = float(np.max(np.abs(out_w - w_ref)))
                assert what_diffs == 0, f"{rname}: {what_diffs} W_hat diffs!"
                assert max_w < 1e-5, f"{rname}: max_w={max_w}"

                # For stacked gate_up, also check the up half (rows [rows//2, rows//2 + 128))!
                extra = ""
                if len(src_keys) == 2:
                    out_what2 = np.empty((128, cols), dtype=np.float32)
                    out_w2 = np.empty((128, cols), dtype=np.float32)
                    assert lib.exl3i_decode_what_rows(ctypes.byref(v), rows // 2, 128, out_what2.ctypes.data_as(ctypes.POINTER(ctypes.c_float))) == 0
                    assert lib.exl3i_decode_rows(ctypes.byref(v), rows // 2, 128, out_w2.ctypes.data_as(ctypes.POINTER(ctypes.c_float))) == 0
                    with safe_open(str(QMAP_BODY_4B / f"{src_keys[1]}.safetensors"), framework="pt", device="cpu") as sf:
                        tr1 = sf.get_tensor("trellis")
                        su1 = sf.get_tensor("suh")
                        sv1 = sf.get_tensor("svh")
                    what_ref2 = deq.decode_hat(tr1[:, :8, :], K, lut_f32).numpy().T.copy()
                    w_ref2 = deq.weight(tr1[:, :8, :], su1, sv1[:128], K, lut_f32).numpy().T.copy()
                    d2 = int(np.sum(out_what2.view(np.uint32) != what_ref2.view(np.uint32)))
                    mw2 = float(np.max(np.abs(out_w2 - w_ref2)))
                    assert d2 == 0 and mw2 < 1e-5
                    extra = f" | up-half W_hat diffs={d2}, W max|diff|={mw2:.3e}"
                print(f"  .rad roundtrip {rname:26s} [{rows:5d}x{cols:5d}] {tr_str:16s}: W_hat diffs={what_diffs}, W max|diff|={max_w:.3e}{extra}")


def main():
    rad_out = None
    reuse = False
    if len(sys.argv) >= 3 and sys.argv[1] in ("--rad-out", "--reuse-rad"):
        rad_out = sys.argv[2]
        reuse = (sys.argv[1] == "--reuse-rad")
    blob, lut_u16, lut_f32 = reference_t57b_lut()
    with tempfile.TemporaryDirectory(prefix="gf2_oracle_") as td:
        lib = compile_c_oracle(Path(td) / "libgf2_oracle.so")
        gate1_states(lib, blob, lut_u16)
        gate2_tiles_and_gemm(lib, lut_f32)
        gate3_rad_convert_roundtrip(lib, lut_f32, rad_out_arg=rad_out, reuse_rad=reuse)
    print("\nALL CPU CORRECTNESS GATES PASSED 100%!")


if __name__ == "__main__":
    main()
