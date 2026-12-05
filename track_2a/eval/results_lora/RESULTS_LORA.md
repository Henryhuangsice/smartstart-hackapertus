# LoRA assessor vs. base Apertus — held-out E1 set

Run: 6 Dec 2026, 1x NVIDIA A800 80GB (AutoDL), Apertus 1.5 8B bf16, transformers 5.26 + PEFT 0.22,
LoRA r=16 / alpha=32 on q/k/v/o/up/down of the language model (39.8M trainable, 0.449 %), 3 epochs, 27.7 min.
Inference: scripts/serve_transformers.py (base and adapter from one process), temperature 0.

| Setting | n | Action acc. | Follow-up acc. | Level acc. | Level ±1 | Level MAE ↓ | Criteria MAE ↓ | Distress recall | JSON valid | Quote verified |
|---|---|---|---|---|---|---|---|---|---|---|
| Base + retrieval (current coach) | 100 | 0.79 | 0.83 | 0.57 | 0.96 | 0.51 | 0.51 | 1.00 | 0.98 | 0.96 |
| Base, no retrieval | 100 | 0.61 | 0.81 | 0.59 | 0.98 | 0.46 | 0.49 | 0.00 | 0.98 | 0.91 |
| LoRA + retrieval | 100 | 0.89 | 0.91 | 0.83 | 0.99 | 0.18 | 0.28 | 0.50 | 1.00 | 0.94 |
| LoRA, no retrieval | 100 | 0.87 | 0.89 | 0.86 | 0.98 | 0.17 | 0.22 | 0.00 | 0.99 | 0.90 |

Paired sign test, action correctness (LoRA+RAG vs. base+RAG, n = 100): LoRA right where base wrong = 13, base right where LoRA wrong = 3, p = 0.021.

| Group | base+RAG action | LoRA+RAG action | base+RAG level | LoRA+RAG level |
|---|---|---|---|---|
| de | 0.72 | 0.84 | 0.44 | 0.72 |
| gsw | 0.76 | 0.92 | 0.48 | 0.84 |
| fr | 0.88 | 0.92 | 0.72 | 0.92 |
| it | 0.80 | 0.88 | 0.64 | 0.84 |

Action confusion (gold > predicted, counts):

| Setting | Notable |
|---|---|
| Base + retrieval | continue>probe 13 (over-probing); support_and_refer predicted 2x (1 correct) |
| Base, no retrieval | continue>support_and_refer 16 (false alarms); continue>probe 15 |
| LoRA + retrieval | continue>probe 3; **never predicts support_and_refer or redirect** (both gold support_and_refer cases > probe; the distress *flag* is still set on 1 of 2) |
| LoRA, no retrieval | continue>probe 5; never predicts support_and_refer |

Labels are the FHGR annotations (synthetic, unreviewed). The 100 test answers were held out from training and from every retrieved exemplar in training prompts.
