#!/bin/bash
# Serve Apertus 1.5 8B with vLLM *and* the LoRA assessor adapter from the same process
# (multi-LoRA: the base model answers every request, the adapter is applied per request
# when the request names model "assessor"). Point the coach at it with
#   LLM_NAME=swiss-ai/Apertus-v1.5-8B  LLM_ASSESS_MODEL=assessor
#   ADAPTER=finetune/runs/assessor-r16 sbatch scripts/cscs/serve_apertus_lora.sbatch
#SBATCH --job-name=apertus-vllm-lora
#SBATCH --account=g238
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=06:00:00
#SBATCH --output=apertus-vllm-lora-%j.log

export HF_TOKEN="${HF_TOKEN:?set HF_TOKEN before sbatch: export HF_TOKEN=hf_...}"
ADAPTER="$(realpath "${ADAPTER:-finetune/runs/assessor-r16}")"
RANK="$(python3 -c "import json;print(json.load(open('$ADAPTER/adapter_config.json'))['r'])")"

srun --environment=apertus-vllm \
  vllm serve swiss-ai/Apertus-v1.5-8B \
    --host 0.0.0.0 --port 8000 \
    --chat-template-content-format string \
    --max-model-len 8192 \
    --gpu-memory-utilization 0.22 \
    --enable-lora --max-lora-rank "$RANK" --max-loras 1 \
    --lora-modules assessor="$ADAPTER"
