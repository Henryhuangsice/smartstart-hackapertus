# Post-training: LoRA / QLoRA assessor for Apertus 1.5 8B

The coach's `assess` step (rubric levels, coach action, gaps, follow-up; one call per
answer) is the step that decides how the interview goes. In the hackathon build it is
steered only by prompting plus retrieved FHGR exemplars (accuracy of the next action
0.44 → 0.80–0.83). This branch adds **parameter-efficient fine-tuning** of that step and
serves the adapter **next to the unchanged base model in the same vLLM process**.

```
FHGR annotations ──► build_sft.py ──► train/dev JSONL ──► train_lora.py ──► LoRA adapter (~tens of MB)
(706 answers)        exact assess       538 / 60           LoRA or QLoRA         │
                     prompt + JSON      E1 100 held out    completion-only loss   ▼
                                                                    vllm serve --enable-lora
                                                                    --lora-modules assessor=…
                                                                              │
          coach: LLM_ASSESS_MODEL=assessor  ──► only `assess` uses the adapter; interviewer,
                                               feedback and rewrite stay on base Apertus
```

## What is in it

| File | Role |
|---|---|
| `build_sft.py` | Builds the SFT set: each example is the **exact inference prompt** (`coach.assess_messages`) + the target JSON reconstructed from the annotation |
| `train_lora.py` | LoRA (bf16) or QLoRA (`--qlora`, 4-bit NF4 + double quantisation, paged 8-bit AdamW) with PEFT + HF Trainer |
| `merge_lora.py` | Merges the adapter into the base weights for engines without LoRA support |
| `../scripts/cscs/train_lora.sbatch` | Training job on one Clariden GH200 |
| `../scripts/cscs/serve_apertus_lora.sbatch` | vLLM multi-LoRA serving (base + `assessor`) |
| `../eval/compare_lora.py` | 2 × 2 comparison (base / LoRA × retrieval on / off) + paired sign test |

### Design decisions
- **Train/inference prompt parity.** `coach.assess` and the data builder call the same
  `assess_messages`, so the adapter never sees a prompt format it will not get in production.
- **No leakage into the test set.** The frozen E1 set (`splits.e1_sample`, the same 100 answers
  as in the technical report) is excluded from training targets *and* from the exemplars
  retrieved inside training prompts (asserted at build time). Train/dev are stratified by
  language group × quality level.
- **Completion-only loss.** Prompt tokens are masked (`-100`); the loss is on the ≈ 700-character (≈ 200-token)
  JSON answer, not the ≈ 5 400-character rubric/exemplar prompt.
- **Retrieval dropout (25 %).** Some training prompts have no exemplars, so the adapter learns
  the rubric itself; `eval-lora` measures whether it can replace few-shot retrieval
  (shorter prompts, less prefill).
- **Language-correct targets.** The annotation lists are German for every answer; free text the
  student reads (`strength`, `tip`, `follow_up`) comes from `coach_feedback` /
  `follow_up_question`, which are in the answer's language. German gap lists are not taught to
  fr/it sessions.
- **Adapter only on the language model.** The target regex excludes the vision/audio encoders
  of Apertus 1.5.
- **One GPU process for both models.** vLLM applies the adapter per request, so the memory
  budget stays the measured 25.8 GiB plus the adapter, instead of a second 16 GB model.

## Run it

### Any single cloud GPU (AutoDL, RunPod, Vast, …)

Image: PyTorch >= 2.6 with Python >= 3.11 (e.g. AutoDL "PyTorch 2.8.0 / Python 3.12 / CUDA 12.8").

```bash
cd track_2a
bash scripts/autodl/fast_download.sh         # mainland China: model from ModelScope (same SHA256), no token
export MODEL=/root/autodl-tmp/models/Apertus-v1.5-8B   # or: export HF_TOKEN=hf_... to download from HF
bash scripts/autodl/run_all.sh               # bf16 LoRA on a >= 40 GB GPU (A100/A800/L40S)
QLORA=1 bash scripts/autodl/run_all.sh       # 4-bit QLoRA on a 24 GB GPU (RTX 4090)
```

One script: install → download (to the data disk) → SFT data → training → evaluation of
base vs. LoRA (with/without retrieval) → `eval/results_lora/RESULTS_LORA.md`. Stages are
resumable. Evaluation uses `scripts/serve_transformers.py --adapter …`, which serves the base
model and the adapter (`assessor`) from one process like vLLM multi-LoRA; mainline vLLM does
not support the Apertus 1.5 architecture yet, so this path does not need vLLM.

### CSCS (Slurm, vLLM)

```bash
make sft-data                      # finetune/data/{train,dev}.jsonl + stats.json (no GPU)
# on CSCS (from track_2a/):
sbatch scripts/cscs/train_lora.sbatch              # LoRA r=16, bf16
QLORA=1 sbatch scripts/cscs/train_lora.sbatch      # QLoRA, 4-bit base
ADAPTER=finetune/runs/assessor-r16 sbatch scripts/cscs/serve_apertus_lora.sbatch
# client (SSH tunnel to port 8000 as before):
LLM_BASE_URL=http://localhost:8000/v1 make eval-lora   # writes eval/results_lora/RESULTS_LORA.md
```

`train_summary.json` in the run folder records trainable parameters, dev loss, training time
and peak GPU memory; `*.nvidia-smi.csv` the whole-process memory.

## Results

Run on 6 Dec 2026: 1x A800 80GB (AutoDL), Apertus 1.5 8B bf16, LoRA r=16 / alpha=32 on the language
model's q/k/v/o/up/down projections — **39.8M trainable parameters (0.449 %)**, 3 epochs, **27.7 min**,
peak 21.1 GiB allocated (43.1 GiB whole process). Dev loss 0.857 → 0.671, no overfitting.
Full write-up (Chinese) with figures and the cloud troubleshooting log:
[`docs/finetune_run/TECH_REPORT_zh.md`](../docs/finetune_run/TECH_REPORT_zh.md).

Held-out E1 set (n = 100; never a training target nor a retrieved exemplar in training):

| Setting | Action acc. | Follow-up acc. | Level acc. | Level ±1 | Level MAE ↓ | Distress recall | JSON valid |
|---|---|---|---|---|---|---|---|
| Base + retrieval (current coach) | 0.79 | 0.83 | 0.57 | 0.96 | 0.51 | 1.00 | 0.98 |
| Base, no retrieval | 0.61 | 0.81 | 0.59 | 0.98 | 0.46 | 0.00 | 0.98 |
| **LoRA + retrieval** | **0.89** | **0.91** | 0.83 | **0.99** | 0.18 | 0.50 | **1.00** |
| **LoRA, no retrieval** | 0.87 | 0.89 | **0.86** | 0.98 | **0.17** | 0.00 | 0.99 |

- Action accuracy, LoRA+RAG vs. base+RAG: 13 vs. 3 discordant pairs, exact sign test **p = 0.021**.
- Gains in every language group (action / level, base+RAG → LoRA+RAG): de 0.72→0.84 / 0.44→0.72,
  gsw 0.76→0.92 / 0.48→0.84, fr 0.88→0.92 / 0.72→0.92, it 0.80→0.88 / 0.64→0.84.
- Without retrieval the prompt is ~33 % shorter (~1,486 → ~990 tokens) and the adapter keeps most of
  its accuracy; LoRA answers are ~35 % shorter (~310 → ~200 tokens).
- The base row reproduces the technical report (0.79 / 0.57 vs. 0.80 / 0.57 with vLLM on GH200),
  measured with the fixed E1 script on a different engine and GPU.
- **Regression:** the adapter never predicts the rare actions `support_and_refer` (5 training
  examples) or `redirect` (10). Both distress cases in E1 become `probe` (the `distress_signal`
  flag is still set on 1 of 2). Keep a rule-based / base-model distress check in front of it and
  rebalance the rare classes before using it with students.

Raw outputs: `eval/results_lora/*.json`, `docs/finetune_run/logs/`.

**Trained adapter:** GitHub Release [`lora-assessor-v1`](https://github.com/Henryhuangsice/smartstart-hackapertus/releases/tag/lora-assessor-v1) — PEFT folder as a zip
(384 tensors, 39.8M params, 159 MB) with SHA256 checksums.

## Limitations
- Labels are the FHGR annotations: `annotator = synthetic-llm`, `review_status = unreviewed` for
  all 706. The adapter learns to match those labels; E1 measures agreement with them, not with
  human experts.
- 538 training answers, 85 % German; fr / it / Swiss German have 23–31 examples each, so
  per-language gains should be read with the paired test, not the raw percentage.
- `strength` / `improvement` / `tip` targets are picked from `coach_feedback` with sentence
  heuristics (`build_sft.py`); spot-check `finetune/data/train.jsonl` before a long run.
