"""Parameter-efficient fine-tuning (LoRA / QLoRA) of the Apertus assessor.

  * Base model frozen; low-rank adapters on the language model's attention and MLP
    projections only (vision / audio towers of Apertus 1.5 are left untouched).
  * Completion-only loss: prompt tokens (system + rubric + exemplars + answer) are
    masked with -100, so the adapter learns the assessment JSON, not to copy the prompt.
  * --qlora loads the frozen base in 4-bit NF4 (bitsandbytes, double quantisation) and
    trains the adapters in bf16 — the same recipe fits on a single 24 GB consumer GPU.
  * Best checkpoint by dev loss (early stopping); the adapter (a few dozen MB) is saved
    to --out and served with `vllm serve ... --enable-lora --lora-modules assessor=<out>`.

    python finetune/train_lora.py --model swiss-ai/Apertus-v1.5-8B \
        --data finetune/data --out finetune/runs/assessor-r16
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from pathlib import Path

import torch
import transformers
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (AutoTokenizer, EarlyStoppingCallback, Trainer, TrainingArguments,
                          set_seed)

# language-model projections only; the negative lookahead keeps vision/audio encoders frozen
DEFAULT_TARGETS = (r"^(?!.*(vision|visual|audio|image|mm_projector|multi_modal)).*"
                   r"\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$")
# used only when a (tiny test) tokenizer ships without a chat template
FALLBACK_TEMPLATE = ("{% for m in messages %}<|{{ m['role'] }}|>\n{{ m['content'] }}\n{% endfor %}"
                     "{% if add_generation_prompt %}<|assistant|>\n{% endif %}")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="swiss-ai/Apertus-v1.5-8B")
    ap.add_argument("--data", default="finetune/data")
    ap.add_argument("--out", default="finetune/runs/assessor")
    ap.add_argument("--qlora", action="store_true", help="4-bit NF4 base model (bitsandbytes)")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--targets", default=DEFAULT_TARGETS, help="regex of module names to adapt")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch", type=int, default=1, help="per-device batch size")
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--patience", type=int, default=2, help="early-stopping patience (evaluations)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-steps", type=int, default=-1, help="for smoke tests")
    ap.add_argument("--no-grad-ckpt", action="store_true")
    return ap.parse_args()


def load_model(name: str, qlora: bool, dtype: torch.dtype):
    kw: dict = {"dtype": dtype}
    if qlora:
        kw["quantization_config"] = transformers.BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
        kw["device_map"] = {"": 0}
    # Apertus 1.5 (model_type "apertus1p5") only maps to AutoModelForImageTextToText
    # (Apertus1p5ForConditionalGeneration, weights under model.language_model.*);
    # plain causal LMs load with AutoModelForCausalLM. The same class must be used for
    # training, merging and evaluation, otherwise adapter module names do not match.
    errors = []
    for cls_name in ("AutoModelForCausalLM", "AutoModelForMultimodalLM", "AutoModelForImageTextToText"):
        cls = getattr(transformers, cls_name, None)
        if cls is None:
            continue
        try:
            model, info = cls.from_pretrained(name, output_loading_info=True, **kw)
        except (ValueError, KeyError) as e:  # unsupported config for this auto class
            errors.append(f"{cls_name}: {e}")
            continue
        # a wrong class silently initialises missing weights at random: refuse to train on that.
        # Exception: Apertus 1.5's image/audio *tokenizers* — transformers 5.26 names their modules
        # differently from the official checkpoint (212 vision_tokenizer.encoder.* keys on the real
        # model). They only run when pixel/audio inputs are given, which this text-only task never
        # does, so they are reported but do not block; every language-model weight must load.
        all_missing = [k for k in info.get("missing_keys", []) if not k.endswith("lm_head.weight")]
        side = [k for k in all_missing if re.search(r"(vision|audio|wav)_?tokenizer", k)]
        missing = [k for k in all_missing if k not in side]
        if side:
            print(f"note: {len(side)} image/audio-tokenizer weights not in checkpoint naming "
                  f"(unused for text-only input), e.g. {side[:2]}", flush=True)
        if missing:
            raise RuntimeError(f"{cls_name} left {len(missing)} weights uninitialised, e.g. {missing[:3]}")
        print(f"loaded {name} with {cls_name} -> {type(model).__name__}", flush=True)
        return model
    raise RuntimeError("could not load model:\n" + "\n".join(errors))


def load_tokenizer(name: str):
    try:
        proc = transformers.AutoProcessor.from_pretrained(name)
        tok = getattr(proc, "tokenizer", proc)
        if getattr(proc, "chat_template", None) and not getattr(tok, "chat_template", None):
            tok.chat_template = proc.chat_template
    except Exception:
        tok = AutoTokenizer.from_pretrained(name)
    if not getattr(tok, "chat_template", None):
        tok.chat_template = FALLBACK_TEMPLATE
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def encode(tok, messages: list[dict], max_len: int) -> dict | None:
    """Token ids for the whole dialogue; labels only on the assistant answer (+ EOS)."""
    prompt_ids = tok.apply_chat_template(messages[:-1], add_generation_prompt=True, tokenize=True)
    full_ids = tok.apply_chat_template(messages, tokenize=True)
    # transformers >= 5 returns a BatchEncoding, 4.x a plain list
    prompt_ids, full_ids = (list(x["input_ids"]) if hasattr(x, "keys") else list(x)
                            for x in (prompt_ids, full_ids))
    if full_ids[:len(prompt_ids)] != prompt_ids:  # template is not prefix-stable → fall back
        answer_ids = tok(messages[-1]["content"], add_special_tokens=False)["input_ids"]
        full_ids = prompt_ids + answer_ids + ([tok.eos_token_id] if tok.eos_token_id is not None else [])
    if len(full_ids) > max_len:
        return None  # never truncate the target JSON; such examples are skipped and counted
    labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]
    return {"input_ids": full_ids, "attention_mask": [1] * len(full_ids), "labels": labels}


class JsonlDataset(torch.utils.data.Dataset):
    def __init__(self, path: Path, tok, max_len: int):
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        enc = [encode(tok, r["messages"], max_len) for r in rows]
        self.items = [e for e in enc if e]
        self.skipped = len(enc) - len(self.items)
        lens = [len(e["input_ids"]) for e in self.items]
        self.stats = {"n": len(self.items), "skipped_too_long": self.skipped,
                      "tokens_max": max(lens), "tokens_mean": round(sum(lens) / len(lens)),
                      "target_tokens_mean": round(sum(sum(l != -100 for l in e["labels"])
                                                      for e in self.items) / len(self.items))}

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> dict:
        return self.items[i]


def collate(pad_id: int):
    def fn(batch: list[dict]) -> dict:
        n = max(len(b["input_ids"]) for b in batch)
        out = {k: [] for k in ("input_ids", "attention_mask", "labels")}
        for b in batch:
            pad = n - len(b["input_ids"])
            out["input_ids"].append(b["input_ids"] + [pad_id] * pad)
            out["attention_mask"].append(b["attention_mask"] + [0] * pad)
            out["labels"].append(b["labels"] + [-100] * pad)
        return {k: torch.tensor(v) for k, v in out.items()}
    return fn


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    cuda = torch.cuda.is_available()
    bf16 = cuda and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if bf16 else torch.float32

    tok = load_tokenizer(args.model)
    data = Path(args.data)
    train = JsonlDataset(data / "train.jsonl", tok, args.max_len)
    dev = JsonlDataset(data / "dev.jsonl", tok, args.max_len)
    print("train", train.stats, "\ndev", dev.stats, flush=True)

    model = load_model(args.model, args.qlora, dtype)
    model.config.use_cache = False
    if args.qlora:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=not args.no_grad_ckpt)
    elif not args.no_grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    lora = LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=args.dropout,
                      target_modules=args.targets, bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(model, lora)
    trainable, total = model.get_nb_trainable_parameters()
    print(f"trainable params: {trainable:,} / {total:,} ({100 * trainable / total:.3f} %)", flush=True)

    steps_per_epoch = math.ceil(len(train) / (args.batch * args.grad_accum))
    eval_every = max(1, steps_per_epoch // 2)
    total_steps = args.max_steps if args.max_steps > 0 else math.ceil(steps_per_epoch * args.epochs)
    targs = TrainingArguments(
        output_dir=args.out,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch,
        per_device_eval_batch_size=args.batch,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=max(1, round(0.05 * total_steps)),  # 5 % warm-up (warmup_ratio is gone in transformers 5)
        weight_decay=0.0,
        bf16=bf16,
        logging_steps=5,
        eval_strategy="steps",
        eval_steps=eval_every,
        save_strategy="steps",
        save_steps=eval_every,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        optim="paged_adamw_8bit" if args.qlora else "adamw_torch",
        report_to="none",
        seed=args.seed,
        remove_unused_columns=False,
    )
    trainer = Trainer(model=model, args=targs, train_dataset=train, eval_dataset=dev,
                      data_collator=collate(tok.pad_token_id),
                      callbacks=[EarlyStoppingCallback(early_stopping_patience=args.patience)])
    t0 = time.time()
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    trainer.train()
    metrics = trainer.evaluate()
    model.save_pretrained(args.out)  # adapter only (adapter_config.json + adapter_model.safetensors)
    tok.save_pretrained(args.out)
    summary = {
        "base_model": args.model, "method": "QLoRA (NF4)" if args.qlora else "LoRA (bf16)" if bf16 else "LoRA",
        "rank": args.rank, "alpha": args.alpha, "dropout": args.dropout,
        "trainable_params": trainable, "total_params": total,
        "epochs": args.epochs, "lr": args.lr, "effective_batch": args.batch * args.grad_accum,
        "train": train.stats, "dev": dev.stats,
        "best_dev_loss": metrics.get("eval_loss"),
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "train_minutes": round((time.time() - t0) / 60, 1),
        "peak_gpu_mem_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2) if cuda else None,
        "log_history": trainer.state.log_history,
    }
    Path(args.out, "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "log_history"}, indent=2))


if __name__ == "__main__":
    main()
