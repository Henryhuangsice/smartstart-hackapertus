"""Merge a trained LoRA adapter into the base weights (fallback when the serving stack
cannot load adapters, e.g. MLX or an engine without LoRA support for Apertus).

    python finetune/merge_lora.py --adapter finetune/runs/assessor-r16 --out finetune/merged/assessor
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel

from train_lora import load_model, load_tokenizer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    base = json.loads(Path(args.adapter, "adapter_config.json").read_text())["base_model_name_or_path"]
    model = load_model(base, qlora=False, dtype=torch.bfloat16)  # merge into full-precision weights
    model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
    model.save_pretrained(args.out, safe_serialization=True)
    load_tokenizer(base).save_pretrained(args.out)
    print(f"merged {args.adapter} into {base} -> {args.out}")


if __name__ == "__main__":
    main()
