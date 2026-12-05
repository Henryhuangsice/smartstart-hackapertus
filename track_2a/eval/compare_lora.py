"""Base vs. LoRA assessor on the held-out E1 set: 2 × 2 table (adapter × retrieval).

Reads the four runs written by `make eval-lora` and writes RESULTS_LORA.md next to them.
Also reports a paired sign test on per-answer action correctness (base+RAG vs. LoRA+RAG),
since n = 100 is small.

    python eval/compare_lora.py --results eval/results_lora
"""

from __future__ import annotations

import argparse
import json
from math import comb
from pathlib import Path

RUNS = [("base_rag", "Base + retrieval (current coach)"), ("base_norag", "Base, no retrieval"),
        ("lora_rag", "LoRA + retrieval"), ("lora_norag", "LoRA, no retrieval")]
METRICS = [("action_acc", "Action acc."), ("followup_acc", "Follow-up acc."), ("level_acc", "Level acc."),
           ("level_acc_pm1", "Level ±1"), ("level_mae", "Level MAE ↓"), ("criteria_mae", "Criteria MAE ↓"),
           ("distress_recall", "Distress recall"), ("json_parse_rate", "JSON valid"),
           ("quote_verified_rate", "Quote verified")]


def sign_test(a: list[bool], b: list[bool]) -> tuple[int, int, float]:
    """Exact two-sided sign test on discordant pairs (b right & a wrong vs. a right & b wrong)."""
    wins = sum(y and not x for x, y in zip(a, b))
    losses = sum(x and not y for x, y in zip(a, b))
    n = wins + losses
    if n == 0:
        return wins, losses, 1.0
    k = min(wins, losses)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)
    return wins, losses, p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="eval/results_lora")
    args = ap.parse_args()
    d = Path(args.results)
    runs = {k: json.loads((d / f"{k}.json").read_text()) for k, _ in RUNS if (d / f"{k}.json").exists()}
    if not runs:
        raise SystemExit(f"no runs in {d}; run `make eval-lora` first")
    lines = ["# LoRA assessor vs. base Apertus — held-out E1 set", "",
             "| Setting | n | " + " | ".join(m for _, m in METRICS) + " |",
             "|---|---|" + "---|" * len(METRICS)]
    for key, label in RUNS:
        if key in runs:
            s = runs[key]["summary"]["overall"]
            lines.append(f"| {label} | {s.get('n')} | " + " | ".join(
                "–" if s.get(m) is None else f"{s[m]:.2f}" for m, _ in METRICS) + " |")
    if "base_rag" in runs and "lora_rag" in runs:
        a = {r["answer_id"]: r["gold_action"] == r["pred_action"] for r in runs["base_rag"]["rows"]}
        b = {r["answer_id"]: r["gold_action"] == r["pred_action"] for r in runs["lora_rag"]["rows"]}
        ids = sorted(set(a) & set(b))
        w, l, p = sign_test([a[i] for i in ids], [b[i] for i in ids])
        lines += ["", f"Paired sign test, action correctness (LoRA+RAG vs. base+RAG, n = {len(ids)}): "
                      f"LoRA right where base wrong = {w}, base right where LoRA wrong = {l}, p = {p:.3f}."]
        by = ["", "| Group | base+RAG action | LoRA+RAG action | base+RAG level | LoRA+RAG level |", "|---|---|---|---|---|"]
        for g in ("de", "gsw", "fr", "it"):
            x, y = runs["base_rag"]["summary"].get(g, {}), runs["lora_rag"]["summary"].get(g, {})
            if x and y:
                by.append(f"| {g} | {x['action_acc']:.2f} | {y['action_acc']:.2f} | {x['level_acc']:.2f} | {y['level_acc']:.2f} |")
        lines += by
    lines += ["", "Labels are the FHGR annotations (synthetic, unreviewed). The 100 test answers were "
                  "held out from training and from every retrieved exemplar in training prompts."]
    (d / "RESULTS_LORA.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
