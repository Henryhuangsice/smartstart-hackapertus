"""Build the supervised fine-tuning (SFT) set for the LoRA assessor.

Every example is the *exact* prompt `coach.assess` sends at inference time
(`coach.assess_messages`: system + user with rubric and retrieved exemplars) and, as
the assistant turn, the JSON assessment reconstructed from the FHGR annotation.

Leakage control
  * The frozen E1 test set (100 answers, `splits.e1_sample`) is excluded entirely:
    it is never a target, and never retrieved as an exemplar inside a training prompt.
  * Train / dev are disjoint, stratified by (language group, quality level).
  * A training answer never retrieves its own annotation (leave-one-out, as in E1).

Retrieval dropout
  A fraction of training prompts get no exemplars ("(none)"), so the adapter learns
  the rubric itself and stays usable when retrieval returns nothing.

Language of the targets
  The annotation lists (strengths / weaknesses / missing_elements) are written in German
  for every answer, while `coach_feedback` and `follow_up_question` are in the answer's
  language. Free-text fields the student reads are therefore taken from `coach_feedback`
  (strength = first sentence, tip = next-step sentence) and the German gap lists are
  only used as `observed` / `missing` targets for German sessions. For fr/it sessions
  those two keys are left out rather than taught in the wrong language
  (`coach.assess` treats an absent key as an empty list).

    python finetune/build_sft.py --out finetune/data
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from smartstart import coach  # noqa: E402
from smartstart.data import Dataset, get_dataset  # noqa: E402
from smartstart.planner import default_posting  # noqa: E402
from smartstart.splits import e1_sample, lang_group, train_dev_split  # noqa: E402

FLAGS = {"one_word", "extrinsic_only", "badmouthing", "distress_signal", "inappropriate_tone",
         "dishonesty", "privacy_oversharing", "off_topic"}
_QUOTE = re.compile(r"[«\"„“]([^«»\"„“”]{3,200})[»\"“”]")
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-ZÄÖÜÀ-ÝÈÉ«„\"])")


def session_lang(answer: dict) -> str:
    return answer["lang"] if answer["lang"] in ("de", "fr", "it") else "de"


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT.split(text or "") if s.strip()]


# marker words for the "next step" and the "gap" sentence in FHGR-style feedback
_ADVICE = {
    "de": re.compile(r"\b(nächste[ns]? mal|versuch|achte|ergänz|üb|probier|könntest|nenn|erzähl|such dir|wenn du)", re.I),
    "fr": re.compile(r"\b(la prochaine fois|essaie|pense à|tu pourrais|ajoute|entraîne|prépare|si tu)", re.I),
    "it": re.compile(r"\b(la prossima volta|prova|pensa a|potresti|aggiungi|allenati|prepara|se )", re.I),
}
_GAP = {
    "de": re.compile(r"\b(noch nicht|noch|fehlt|aber|allerdings)\b", re.I),
    "fr": re.compile(r"\b(pas encore|encore|manque|mais|par contre)\b", re.I),
    "it": re.compile(r"\b(non ancora|ancora|manca|però|ma)\b", re.I),
}


def _pick(sents: list[str], pattern: re.Pattern) -> str:
    return next((s for s in sents if pattern.search(s)), "")


def _label(item: str) -> str:
    """'Klare Handlung: «meinem Berufsbildner sagen»' -> 'Klare Handlung'."""
    head = re.split(r"\s*[:(]\s*[«\"„]", item, maxsplit=1)[0]
    return head.strip(" :;,-")[:120]


def _evidence(ann: dict, answer: str) -> str:
    """First quote in the annotation's strengths/weaknesses that really occurs in the answer."""
    for item in (ann.get("strengths") or []) + (ann.get("weaknesses") or []):
        for m in _QUOTE.finditer(item):
            q = m.group(1).strip()
            if coach.verify_quote(q, answer):
                return q
    return ""


def target_json(ds: Dataset, aid: str, crit: list[str], lang: str) -> dict:
    """The assessment the coach should return for answer `aid`, in the prompt's key order."""
    a, ann = ds.answers[aid], ds.annotations[aid]
    action = ann.get("coach_action") or "continue"
    gold = ann.get("criteria_scores") or {}
    fb = _sentences(ann.get("coach_feedback") or "")
    strength = fb[0] if fb else ""
    tip = _pick(fb[1:], _ADVICE[lang]) or (fb[-2] if len(fb) >= 3 else "")
    if lang == "de" and ann.get("weaknesses"):
        improvement = ann["weaknesses"][0]  # German annotation list: usable as-is
    else:
        improvement = _pick([x for x in fb[1:] if x != tip], _GAP[lang]) or tip
    follow = action in ("probe", "redirect")
    missing = [m for m in (ann.get("missing_elements") or []) if m.strip()][:3]
    out: dict = {
        "quality_level": int(ann["quality_level"]),
        "scores": {c: gold.get(c) for c in crit},
        "evidence": _evidence(ann, a["text"]),
        "strength": strength,
        "improvement": improvement,
        "coach_action": action,
        "problem_flags": [f for f in (ann.get("problem_flags") or []) if f in FLAGS],
    }
    if lang == "de":  # the annotation gap lists are German
        out["observed"] = [_label(s) for s in (ann.get("strengths") or [])][:3]
        out["missing"] = missing
        out["follow_up_target"] = missing[0] if follow and missing else ""
    out["follow_up"] = (ann.get("follow_up_question") or "").strip() if follow else ""
    out["candidate_question"] = ""
    out["tip"] = tip
    if lang == "de":
        out = {k: (v.replace("ß", "ss") if isinstance(v, str) else v) for k, v in out.items()}
    return out


def build_example(ds: Dataset, aid: str, exclude: set[str], use_retrieval: bool) -> dict:
    a = ds.answers[aid]
    lang = session_lang(a)
    s = coach.new_session("", lang=lang, posting_id=default_posting(ds, lang), ds=ds)
    messages, ex, crit = coach.assess_messages(
        ds, s, a["question_id"], ds.answer_question(a), a["text"],
        use_retrieval=use_retrieval, exclude=exclude | {aid},
    )
    target = target_json(ds, aid, crit, lang)
    messages = messages + [{"role": "assistant", "content": json.dumps(target, ensure_ascii=False)}]
    return {
        "messages": messages,
        "meta": {"answer_id": aid, "group": lang_group(a), "level": target["quality_level"],
                 "action": target["coach_action"], "retrieval": use_retrieval,
                 "exemplars": [e.answer_id for e in ex]},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="finetune/data")
    ap.add_argument("--dev-frac", type=float, default=0.1)
    ap.add_argument("--retrieval-dropout", type=float, default=0.25,
                    help="share of training prompts built without exemplars")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    ds = get_dataset()
    test = set(e1_sample(ds))
    train_ids, dev_ids = train_dev_split(ds, test, dev_frac=args.dev_frac, seed=args.seed)
    rng = random.Random(args.seed)
    out = ROOT / args.out if not args.out.startswith("/") else Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    stats: dict = {"held_out_test": len(test)}
    for name, ids in (("train", train_ids), ("dev", dev_ids)):
        # exemplars may only come from the training pool: test and dev annotations never leak in
        exclude = test | set(dev_ids)
        rows = []
        for aid in ids:
            use_ret = True if name == "dev" else rng.random() >= args.retrieval_dropout
            rows.append(build_example(ds, aid, exclude, use_ret))
        leaked = {e for r in rows for e in r["meta"]["exemplars"]} & (test | set(dev_ids))
        assert not leaked, f"held-out annotations leaked into {name} prompts: {sorted(leaked)[:5]}"
        with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        stats[name] = {
            "n": len(rows),
            "by_group": dict(Counter(r["meta"]["group"] for r in rows)),
            "by_level": dict(sorted(Counter(r["meta"]["level"] for r in rows).items())),
            "by_action": dict(Counter(r["meta"]["action"] for r in rows)),
            "with_retrieval": sum(r["meta"]["retrieval"] for r in rows),
            "with_evidence_quote": sum(bool(json.loads(r["messages"][-1]["content"])["evidence"]) for r in rows),
            "prompt_chars_max": max(len(r["messages"][1]["content"]) for r in rows),
        }
    (out / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "test_ids.json").write_text(json.dumps(sorted(test), indent=0), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
