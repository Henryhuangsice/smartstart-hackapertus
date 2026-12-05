"""Deterministic data splits shared by the evaluation and the fine-tuning pipeline.

`e1_sample` is the frozen E1 evaluation set (stratified by language group and quality
level, seed 13). The fine-tuning data builder holds it out completely — neither as a
training target nor as a retrieved exemplar inside a training prompt — so base and
LoRA assessor are compared on answers the adapter has never seen.
"""

from __future__ import annotations

import random
from collections import defaultdict

from .data import Dataset


def lang_group(answer: dict) -> str:
    return "gsw" if answer.get("lang") == "gsw" else answer.get("lang", "de")


def annotated_ids(ds: Dataset) -> list[str]:
    return sorted(aid for aid, a in ds.answers.items()
                  if aid in ds.annotations and a.get("question_id") in ds.questions)


def e1_sample(ds: Dataset, per_lang: int = 25, seed: int = 13) -> list[str]:
    """Answer ids of the E1 set: `per_lang` per language group, every quality level represented."""
    rng = random.Random(seed)
    groups: dict[str, list[str]] = defaultdict(list)
    for aid, a in ds.answers.items():
        if aid in ds.annotations and a.get("question_id") in ds.questions:
            groups[lang_group(a)].append(aid)
    sample: list[str] = []
    for g in sorted(groups):
        ids = sorted(groups[g])
        by_lvl = defaultdict(list)
        for i in ids:
            by_lvl[ds.annotations[i]["quality_level"]].append(i)
        picked: list[str] = []
        while len(picked) < min(per_lang, len(ids)):
            for lvl in sorted(by_lvl):
                if by_lvl[lvl] and len(picked) < per_lang:
                    picked.append(by_lvl[lvl].pop(rng.randrange(len(by_lvl[lvl]))))
        sample += picked
    return sample


def train_dev_split(ds: Dataset, held_out: set[str], dev_frac: float = 0.1,
                    seed: int = 7) -> tuple[list[str], list[str]]:
    """Split the remaining annotated answers into train / dev, stratified by (language group, level)."""
    rng = random.Random(seed)
    strata: dict[tuple, list[str]] = defaultdict(list)
    for aid in annotated_ids(ds):
        if aid not in held_out:
            strata[(lang_group(ds.answers[aid]), ds.annotations[aid]["quality_level"])].append(aid)
    train, dev = [], []
    for key in sorted(strata):
        ids = strata[key]
        rng.shuffle(ids)
        n_dev = max(1, round(len(ids) * dev_frac)) if len(ids) >= 5 else 0
        dev += ids[:n_dev]
        train += ids[n_dev:]
    return sorted(train), sorted(dev)
