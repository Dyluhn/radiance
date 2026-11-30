#!/usr/bin/env bash
# pack_t68_27b.sh -- Pack a T68 (or T65) mixed-rate GF2 EXL3 checkpoint directory into a radiance .rad container.
#
# Usage:
#   ./tools/pack_t68_27b.sh <T68_CKPT_DIR> [OUT_RAD] [options]
#
# Examples:
#   ./tools/pack_t68_27b.sh /var/mnt/qwen-storage/models/qwen3.8-27b-gf2-3bpw
#   ./tools/pack_t68_27b.sh /var/mnt/qwen-storage/models/qwen3.8-27b-gf2-4bpw /var/mnt/qwen-storage/models/qwen3.8-27b-gf2-4bpw.rad
#   ./tools/pack_t68_27b.sh /path/to/t68-dir --dry-run
#
# Options:
#   --base DIR         BF16 base HF checkpoint (default: /var/mnt/qwen-storage/models/text/qwen3.8-27b-bf16)
#   --lm-head-bf16     Keep output.weight (lm_head) in BF16 even if lm_head.safetensors exists in body
#   --max-spec N       Pass --max-spec N to rad-convert (e.g. 0 to omit MTP draft head; default: checkpoint default)
#   --dry-run          Validate inputs & cb_gf2.bin SHA-256, print recipe and rad-convert command, then exit
#   -h, --help         Show this help
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
BUILD_DIR="${RADIANCE_BUILD_DIR:-$REPO_DIR/build}"
RAD_HOME="${RADIANCE_HOME:-$BUILD_DIR/radiance_home}"
ROCM_VENV="${ROCM_VENV:-/var/home/dylan/models-boot/venvs/rocm-gfx120x}"

BASE_DIR="/var/mnt/qwen-storage/models/text/qwen3.8-27b-bf16"
LM_HEAD_BF16=0
MAX_SPEC=""
DRY_RUN=0
POSITIONAL=()

usage() {
  sed -n '2,18p' "$0" | sed 's/^# \{0,1\}//'
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --base)         BASE_DIR="$2"; shift 2 ;;
    --lm-head-bf16) LM_HEAD_BF16=1; shift ;;
    --max-spec)     MAX_SPEC="$2"; shift 2 ;;
    --dry-run)      DRY_RUN=1; shift ;;
    -h|--help)      usage; exit 0 ;;
    -*)             echo "ERROR: unknown option: $1" >&2; usage; exit 2 ;;
    *)              POSITIONAL+=("$1"); shift ;;
  esac
done

if [[ ${#POSITIONAL[@]} -lt 1 || ${#POSITIONAL[@]} -gt 2 ]]; then
  usage >&2
  exit 2
fi

SRC_INPUT="$(readlink -f "${POSITIONAL[0]}")"
if [[ ! -d "$SRC_INPUT" ]]; then
  echo "ERROR: checkpoint directory not found: $SRC_INPUT" >&2
  exit 1
fi

# Auto-detect whether body files live directly in SRC_INPUT or in SRC_INPUT/body
if [[ -f "$SRC_INPUT/manifest.json" || -f "$SRC_INPUT/body.json" ]]; then
  BODY_DIR="$SRC_INPUT"
elif [[ -d "$SRC_INPUT/body" && ( -f "$SRC_INPUT/body/manifest.json" || -f "$SRC_INPUT/body/body.json" ) ]]; then
  BODY_DIR="$SRC_INPUT/body"
else
  echo "ERROR: neither $SRC_INPUT nor $SRC_INPUT/body contains manifest.json or body.json" >&2
  exit 1
fi

OUT_RAD="${POSITIONAL[1]:-${SRC_INPUT%/}.rad}"
BASE_DIR="$(readlink -f "$BASE_DIR")"
if [[ ! -f "$BASE_DIR/config.json" ]]; then
  echo "ERROR: base checkpoint config.json not found in: $BASE_DIR" >&2
  exit 1
fi

# Verify frozen T57b GF2 codebook binary (4,120 bytes, exact SHA-256)
EXPECTED_SHA="dd14d369da9fe11b138e6141ceb14447f98c08f8300306fb67e1d8dad713eb0a"
CB_BIN=""
if [[ -f "$BODY_DIR/cb_gf2.bin" ]]; then
  CB_BIN="$BODY_DIR/cb_gf2.bin"
elif [[ -f "$BODY_DIR/codebook.bin" ]]; then
  CB_BIN="$BODY_DIR/codebook.bin"
else
  echo "ERROR: missing cb_gf2.bin / codebook.bin in $BODY_DIR" >&2
  exit 1
fi

CB_SIZE="$(stat -c %s "$CB_BIN")"
CB_SHA="$(sha256sum "$CB_BIN" | awk '{print $1}')"
if [[ "$CB_SIZE" != "4120" || "$CB_SHA" != "$EXPECTED_SHA" ]]; then
  echo "ERROR: codebook binary mismatch at $CB_BIN!" >&2
  echo "  got:      size=$CB_SIZE sha256=$CB_SHA" >&2
  echo "  expected: size=4120 sha256=$EXPECTED_SHA" >&2
  exit 1
fi

# Inspect base model config.json for exact trunk layer count & MTP head presence
read -r N_LAYERS HAS_MTP TIE_EMB < <(python3 - "$BASE_DIR/config.json" <<'PY'
import json, sys
cfg = json.load(open(sys.argv[1]))
tc = cfg.get("text_config", cfg)
n_layers = int(tc["num_hidden_layers"])
has_mtp = 1 if int(tc.get("mtp_num_hidden_layers", 0) or 0) > 0 else 0
tie_emb = 1 if tc.get("tie_word_embeddings", cfg.get("tie_word_embeddings", False)) else 0
print(n_layers, has_mtp, tie_emb)
PY
)

# Detect whether lm_head.safetensors exists in BODY_DIR
USE_GF2_HEAD=0
if [[ "$LM_HEAD_BF16" -eq 0 && -f "$BODY_DIR/lm_head.safetensors" ]]; then
  USE_GF2_HEAD=1
fi

N_SAFETENSORS="$(find "$BODY_DIR" -maxdepth 1 -name '*.safetensors' | wc -l)"
echo "=== pack_t68_27b.sh ==="
echo "  Body dir:    $BODY_DIR ($N_SAFETENSORS .safetensors files)"
echo "  Codebook:    $CB_BIN (4120 B, T57b GF2 SHA-256 VERIFIED)"
echo "  Base BF16:   $BASE_DIR (layers=$N_LAYERS, mtp=$HAS_MTP, tie_emb=$TIE_EMB)"
echo "  lm_head:     $([[ $USE_GF2_HEAD -eq 1 ]] && echo 'EXL3-V3 GF2 (lm_head.safetensors)' || echo 'BF16 (base checkpoint)')"
echo "  Output .rad: $OUT_RAD"

# Set up ROCm runtime libs if present
if [[ -d "$ROCM_VENV/lib/python3.12/site-packages/_rocm_sdk_core/lib" ]]; then
  CORE_LIB="$ROCM_VENV/lib/python3.12/site-packages/_rocm_sdk_core/lib"
  DEVEL_LIB="$ROCM_VENV/lib/python3.12/site-packages/_rocm_sdk_devel/lib"
  export LD_LIBRARY_PATH="$CORE_LIB:$DEVEL_LIB:${LD_LIBRARY_PATH:-}"
fi
export RADIANCE_HOME="$RAD_HOME"

RAD_CONVERT="$BUILD_DIR/bin/rad-convert"
RAD_INFO="$BUILD_DIR/bin/rad-info"
if [[ ! -x "$RAD_CONVERT" ]]; then
  echo "ERROR: rad-convert binary not found at $RAD_CONVERT (build the fork first)" >&2
  exit 1
fi

RECIPE_FILE="$(mktemp /tmp/t68_gf2_recipe.XXXXXX.recipe)"
trap 'rm -f "$RECIPE_FILE"' EXIT

{
  echo "# Auto-generated T68 mixed-rate EXL3-V3 GF2 recipe for radiance"
  echo "# Body: $BODY_DIR"
  echo ""
  if [[ "$HAS_MTP" -eq 1 ]]; then
    echo "# MTP head (virtual layer blk.${N_LAYERS}.* and mtp.*): keep plain BF16/F32 from base checkpoint"
    echo "blk.${N_LAYERS}.attn_norm.weight          cast   dtype=f32"
    echo "blk.${N_LAYERS}.ffn_norm.weight           cast   dtype=f32"
    echo "blk.${N_LAYERS}.attn_q_norm.weight        cast   dtype=f32"
    echo "blk.${N_LAYERS}.attn_k_norm.weight        cast   dtype=f32"
    echo "blk.${N_LAYERS}.*.weight                  cast   dtype=bf16"
    echo "mtp.norm.weight                           cast   dtype=f32"
    echo "mtp.pre_fc_norm_hidden.weight             cast   dtype=f32"
    echo "mtp.pre_fc_norm_embedding.weight          cast   dtype=f32"
    echo "mtp.*.weight                              cast   dtype=bf16"
    echo ""
  fi
  echo "# Trunk linears (layers 0..$((N_LAYERS - 1))): EXL3-V3 GF2 (per-tensor fractional rates from trellis)"
  echo "blk.*.attn_qg.weight         exl3i  src=$BODY_DIR codebook=gf2"
  echo "blk.*.attn_k.weight          exl3i  src=$BODY_DIR codebook=gf2"
  echo "blk.*.attn_v.weight          exl3i  src=$BODY_DIR codebook=gf2"
  echo "blk.*.attn_output.weight     exl3i  src=$BODY_DIR codebook=gf2"
  echo "blk.*.ssm_qkv.weight         exl3i  src=$BODY_DIR codebook=gf2"
  echo "blk.*.ssm_z.weight           exl3i  src=$BODY_DIR codebook=gf2"
  echo "blk.*.ssm_out.weight         exl3i  src=$BODY_DIR codebook=gf2"
  echo "blk.*.ssm_a.weight           cast   dtype=bf16"
  echo "blk.*.ssm_b.weight           cast   dtype=bf16"
  echo "blk.*.ffn_gate_up.weight     exl3i  src=$BODY_DIR codebook=gf2"
  echo "blk.*.ffn_down.weight        exl3i  src=$BODY_DIR codebook=gf2"
  echo ""
  echo "# Norms, conv1d, GDN parameters, embedding, and output head"
  echo "blk.*.attn_norm.weight       cast   dtype=f32"
  echo "blk.*.ffn_norm.weight        cast   dtype=f32"
  echo "blk.*.ssm_norm.weight        cast   dtype=f32"
  echo "blk.*.attn_q_norm.weight     cast   dtype=f32"
  echo "blk.*.attn_k_norm.weight     cast   dtype=f32"
  echo "blk.*.ssm_conv1d.weight      cast   dtype=bf16"
  echo "blk.*.ssm_a_log              cast   dtype=f32"
  echo "blk.*.ssm_dt.bias            cast   dtype=f32"
  echo "token_embd.weight            cast   dtype=bf16"
  echo "output_norm.weight           cast   dtype=f32"
  if [[ "$USE_GF2_HEAD" -eq 1 ]]; then
    echo "output.weight                exl3i  src=$BODY_DIR codebook=gf2"
  else
    echo "output.weight                cast   dtype=bf16"
  fi
} > "$RECIPE_FILE"

CMD=(
  "$RAD_CONVERT" "$BASE_DIR"
  --recipe "$RECIPE_FILE"
  --set quantization_config.quant_method=exl3
)
if [[ -n "$MAX_SPEC" ]]; then
  CMD+=(--max-spec "$MAX_SPEC")
fi
CMD+=(-o "$OUT_RAD")

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo ""
  echo "--- Generated Recipe ---"
  cat "$RECIPE_FILE"
  echo "--- Command ---"
  printf ' %q' "${CMD[@]}"
  echo ""
  exit 0
fi

echo ""
echo "Running rad-convert..."
"${CMD[@]}"

echo ""
echo "=== Verification via rad-info ==="
python3 - "$RAD_INFO" "$OUT_RAD" <<'PY'
import collections, re, subprocess, sys
rad_info, out_rad = sys.argv[1], sys.argv[2]
txt = subprocess.check_output([rad_info, "-v", out_rad], text=True)
rates = collections.Counter()
for line in txt.splitlines():
    m = re.search(r"\b(gf2/h128/k[0-9.]+(?:/r16)?)\b", line)
    if m:
        rates[m.group(1)] += 1
total = sum(rates.values())
print(f"  Container: {out_rad}")
print(f"  Total GF2 tensors: {total}")
print("  Rate histogram:", ", ".join(f"{k}:{v}" for k, v in sorted(rates.items())))
if total == 0:
    sys.exit("ERROR: 0 GF2 tensors found in output .rad!")
PY

echo ""
echo "DONE! Serve on dual R9700s with Radiance 2.4.1 (--config YAML):"
echo "  cat <<'YAML' > /tmp/serve_27b_gf2.yaml"
echo "  server:"
echo "    radiance-home: $RAD_HOME"
echo "    host: 127.0.0.1"
echo "    port: 8080"
echo "  models:"
echo "    qwen38-27b-gf2:"
echo "      model: $OUT_RAD"
echo "      tp: 2"
echo "  YAML"
echo "  $BUILD_DIR/bin/radiance --config /tmp/serve_27b_gf2.yaml"
