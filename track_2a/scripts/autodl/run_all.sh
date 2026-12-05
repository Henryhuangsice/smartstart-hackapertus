#!/usr/bin/env bash
# One-click LoRA post-training + evaluation of the Apertus 1.5 8B assessor on a single
# cloud GPU (written for AutoDL; works on any Linux + NVIDIA box with CUDA PyTorch).
#
#   cd track_2a
#   export HF_TOKEN=hf_...                    # read token; accept the model terms on HF first
#   bash scripts/autodl/run_all.sh            # bf16 LoRA  (A100 / A800 / H800 / L40S, >= 40 GB)
#   QLORA=1 bash scripts/autodl/run_all.sh    # 4-bit QLoRA (RTX 4090 / 3090, 24 GB)
#
# Stages run in order and are skipped when their output exists, so a rerun resumes:
#   setup -> download -> data -> train -> eval (base vs. LoRA, with / without retrieval)
# STAGES="eval" bash scripts/autodl/run_all.sh  runs only the named stages.
# SMOKE=1 bash scripts/autodl/run_all.sh        ~10-minute dry run of the whole chain
#   (5 training steps, 1 answer per language) into separate folders — do this first.
#
# Network (mainland China): the script uses HF_ENDPOINT=https://hf-mirror.com unless you set
# HF_ENDPOINT yourself. If the mirror refuses the gated download, use AutoDL's academic
# acceleration instead:  source /etc/network_turbo && HF_ENDPOINT=https://huggingface.co bash ...
set -euo pipefail

cd "$(dirname "$0")/../.."                                    # -> track_2a
MODEL="${MODEL:-swiss-ai/Apertus-v1.5-8B}"
RANK="${RANK:-16}"
RUN="${RUN:-finetune/runs/assessor-r${RANK}${QLORA:+-qlora}${SMOKE:+-smoke}}"
OUT="${OUT:-eval/results_lora${SMOKE:+_smoke}}"
TRAIN_ARGS="${TRAIN_ARGS:-}${SMOKE:+ --max-steps 5}"
PER_LANG="${PER_LANG:-${SMOKE:+1}}"; PER_LANG="${PER_LANG:-25}"
PORT="${PORT:-8080}"
STAGES="${STAGES:-setup download data train eval}"
DATA_DISK="${DATA_DISK:-/root/autodl-tmp}"                    # AutoDL data disk (system disk is small)
[ -d "$DATA_DISK" ] || DATA_DISK="$PWD/.cache"
export HF_HOME="${HF_HOME:-$DATA_DISK/hf}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HUB_ENABLE_HF_TRANSFER=0 TOKENIZERS_PARALLELISM=false
# transformers 5 "hub kernels": model.train()/eval() would download optimised ops from the Hub
# through the `kernels` package (crashes through the mirror; the image ships `kernels`).
# Plain PyTorch ops are used instead — no effect on results.
export USE_HUB_KERNELS=0
export PYTHONUNBUFFERED=1   # per-answer progress shows up live through `tee`
# huggingface_hub >= 1.0 fetches files through the Xet protocol, which goes to Hugging Face's own
# CAS servers instead of the mirror and stalls from mainland China (measured on AutoDL: 0 MB/s
# after a few chunks). Plain HTTP through the mirror runs at ~9 MB/s.
[[ "$HF_ENDPOINT" == *huggingface.co* ]] || export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"
PY="${PY:-python3}"
mkdir -p "$RUN" "$HF_HOME"
LOG="$RUN/run_all.log"
exec > >(tee -a "$LOG") 2>&1
has() { [[ " $STAGES " == *" $1 "* ]]; }
say() { echo -e "\n=== [$(date +%H:%M:%S)] $*"; }

say "checks"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
: "${HF_TOKEN:?export HF_TOKEN=hf_... (huggingface.co/settings/tokens) and accept the terms on the model page}"
$PY -c 'import sys; assert sys.version_info >= (3, 11), "Python >= 3.11 needed (transformers 5)"'
df -h "$DATA_DISK" | tail -1
echo "model=$MODEL run=$RUN qlora=${QLORA:-0} HF_HOME=$HF_HOME HF_ENDPOINT=$HF_ENDPOINT"

if has setup; then
  say "setup: training stack (torch from the image is kept)"
  $PY -c 'import torch; assert torch.cuda.is_available(), "no CUDA GPU visible"; v = tuple(int(x) for x in torch.__version__.split(".")[:2]); assert v >= (2, 6), f"torch {torch.__version__} < 2.6: pick a PyTorch >= 2.6 image (e.g. 2.8.0 / Python 3.12 / CUDA 12.8)"; torch.ones(1).cuda(); print("torch", torch.__version__, "cuda", torch.version.cuda)'
  $PY -m pip install -q -r finetune/requirements.txt ${QLORA:+"bitsandbytes>=0.45"}
  $PY -c 'import transformers, peft; from transformers import Apertus1p5ForConditionalGeneration; print("transformers", transformers.__version__, "peft", peft.__version__)'
fi

if has download && [ ! -d "$MODEL" ]; then  # a local MODEL folder (fast_download.sh) needs no download
  say "download $MODEL (~17 GB incl. vision/audio tokenizers) to $HF_HOME"
  $PY - <<EOF
from huggingface_hub import snapshot_download
p = snapshot_download("$MODEL", token="$HF_TOKEN",
                      allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt", "*.model"])
print("ok:", p)
EOF
fi

if has data; then
  say "SFT data (E1 test set held out)"
  [ -s finetune/data/train.jsonl ] || $PY finetune/build_sft.py --out finetune/data
fi

if has train; then
  if [ -s "$RUN/adapter_model.safetensors" ]; then
    say "train: adapter already in $RUN, skipping (delete it to retrain)"
  else
    say "train: LoRA r=$RANK ${QLORA:+(QLoRA 4-bit)}"
    nvidia-smi --query-gpu=timestamp,memory.used --format=csv -l 10 > "$RUN/nvidia-smi.csv" &
    SMI=$!
    $PY finetune/train_lora.py --model "$MODEL" --data finetune/data --out "$RUN" \
        --rank "$RANK" --alpha $((RANK * 2)) ${QLORA:+--qlora} $TRAIN_ARGS
    kill $SMI || true
    echo "peak whole-process GPU memory (nvidia-smi): $(sort -t, -k2 -n "$RUN/nvidia-smi.csv" | tail -1)"
  fi
fi

if has eval; then
  say "eval: transformers server with the adapter on :$PORT (base and 'assessor' from one process)"
  $PY scripts/serve_transformers.py --model "$MODEL" --adapter "$RUN" --port "$PORT" \
      > "$RUN/serve.log" 2>&1 &
  SRV=$!
  trap 'kill $SRV 2>/dev/null || true' EXIT
  for _ in $(seq 1 180); do
    grep -q "ready on" "$RUN/serve.log" && break
    kill -0 $SRV 2>/dev/null || { cat "$RUN/serve.log"; exit 1; }
    sleep 5
  done
  grep -q "ready on" "$RUN/serve.log" || { echo "server did not start"; tail "$RUN/serve.log"; exit 1; }
  export LLM_BASE_URL="http://localhost:$PORT/v1" LLM_NAME="$MODEL" LLM_TIMEOUT_S=600
  for tag in base_rag base_norag lora_rag lora_norag; do
    [ -s "$OUT/$tag.json" ] && { echo "$tag: done"; continue; }
    say "eval $tag"
    ASSESS=""; [[ $tag == lora_* ]] && ASSESS=assessor
    NORAG=""; [[ $tag == *_norag ]] && NORAG=--no-retrieval
    LLM_ASSESS_MODEL="$ASSESS" $PY eval/eval_assess.py --out "$OUT" --tag "$tag" --per-lang "$PER_LANG" $NORAG
  done
  $PY eval/compare_lora.py --results "$OUT"
  cp "$RUN/train_summary.json" "$OUT/" 2>/dev/null || true
  say "done — results: $OUT/RESULTS_LORA.md, training: $RUN/train_summary.json"
fi
