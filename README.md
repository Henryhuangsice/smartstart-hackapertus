# SmartStart — Hack Apertus 2026 (Track 2A, FHGR)

Apertus-based AI job-interview coach for Swiss apprenticeship candidates.
The project lives in [`track_2a/`](track_2a/) — see its [README](track_2a/README.md)
and [technical report](track_2a/technical_report.md).

```bash
cd track_2a
make run
```

## LoRA post-training of the assessor

The coach's **assess** step (rubric levels, next coach action, gaps, follow-up as JSON) was fine-tuned
with LoRA on Apertus 1.5 8B: r = 16 on the language model's attention and MLP projections,
**39.8M trainable parameters (0.449 %)**, 538 FHGR-annotated answers, completion-only loss,
3 epochs in **27.7 min on one A800 80GB** (≈ ¥17 for the whole cloud run, incl. download and evaluation).

Held-out test set (E1, n = 100 — never a training target nor a retrieved exemplar during training):

| Setting | Action acc. | Level acc. | Level MAE ↓ | JSON valid |
|---|---|---|---|---|
| Base + retrieval (current coach) | 0.79 | 0.57 | 0.51 | 0.98 |
| Base, no retrieval | 0.61 | 0.59 | 0.46 | 0.98 |
| **LoRA + retrieval** | **0.89** | 0.83 | 0.18 | **1.00** |
| **LoRA, no retrieval** | 0.87 | **0.86** | **0.17** | 0.99 |

- **+10 pt action accuracy** over the current coach (13 vs. 3 discordant pairs, exact sign test **p = 0.021**),
  **+26 pt level accuracy**, gains in all four language groups (de / Swiss German / fr / it).
- Without retrieval the adapter keeps 0.87 / 0.86 with a ~33 % shorter prompt.
- **Known regression:** the adapter never predicts the rare actions `support_and_refer` / `redirect`
  (5 and 10 training examples), so distress referral drops (recall 1.0 → 0.5, n = 2). A rule-based or
  base-model distress check must stay in front of it; rebalancing the rare classes is the next step.

| | |
|---|---|
| Technical report (Chinese) — method, results, limitations, cloud troubleshooting with screenshots | [`track_2a/docs/finetune_run/TECH_REPORT_zh.md`](track_2a/docs/finetune_run/TECH_REPORT_zh.md) |
| Pipeline (data builder, LoRA/QLoRA training, serving, evaluation) | [`track_2a/finetune/README.md`](track_2a/finetune/README.md) |
| Trained adapter (PEFT, 159 MB, SHA256) | [Release `lora-assessor-v1`](https://github.com/Henryhuangsice/smartstart-hackapertus/releases/tag/lora-assessor-v1) |
| One-click run on a single cloud GPU | [`track_2a/scripts/autodl/run_all.sh`](track_2a/scripts/autodl/run_all.sh) |
