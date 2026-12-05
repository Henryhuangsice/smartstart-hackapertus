#!/bin/bash
# LoRA / QLoRA fine-tuning of the Apertus 1.5 8B assessor on one Clariden GH200 node.
#   cd track_2a && sbatch scripts/cscs/train_lora.sbatch            (bf16 LoRA)
#   QLORA=1 RANK=16 sbatch scripts/cscs/train_lora.sbatch           (4-bit QLoRA)
# Reuses the vLLM image (torch + CUDA for arm64); training deps go into a venv on scratch.
#SBATCH --job-name=apertus-lora
#SBATCH --account=g238
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=04:00:00
#SBATCH --output=apertus-lora-%j.log

export HF_TOKEN="${HF_TOKEN:?set HF_TOKEN before sbatch: export HF_TOKEN=hf_...}"
RANK="${RANK:-16}"
RUN="finetune/runs/assessor-r${RANK}${QLORA:+-qlora}"
VENV="/capstor/scratch/cscs/${USER}/venv-lora"

srun --environment=apertus-vllm bash -c "
  set -e
  [ -d $VENV ] || python -m venv --system-site-packages $VENV
  source $VENV/bin/activate
  # Apertus 1.5 needs the swiss-ai transformers branch (model card); bitsandbytes only for QLoRA
  pip install -q 'transformers @ git+https://github.com/swiss-ai/transformers.git@3797303dda74844e3d1f8977ff5518bb91f818b4' \
                 'peft>=0.13' 'accelerate>=1.0' ${QLORA:+'bitsandbytes>=0.45'}
  python finetune/build_sft.py --out finetune/data
  nvidia-smi --query-gpu=memory.used --format=csv -l 10 > $RUN.nvidia-smi.csv &
  python finetune/train_lora.py --model swiss-ai/Apertus-v1.5-8B --data finetune/data \
      --out $RUN --rank $RANK --alpha $((RANK * 2)) ${QLORA:+--qlora}
"
