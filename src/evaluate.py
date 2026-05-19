"""Step 3 of MemoryBank-on-LoCoMo.

Compute the standard LoCoMo metrics on the predictions with updated categories:
1 = multi-hop, 2 = temporal, 3 = open-domain, 4 = single-hop, 5 = adversarial.
"""
from __future__ import annotations

import argparse
import json
import re
import string
from collections import Counter, defaultdict
from typing import Dict, List, Tuple

import nltk
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

# Download punkt tokenizer data silently on first run
for _pkg in ("punkt", "punkt_tab"):
    try:
        nltk.data.find(f"tokenizers/{_pkg}")
    except LookupError:
        nltk.download(_pkg, quiet=True)

# Note: Keeping the import as requested, ensure locomo_data.py is in your path
try:
    from .locomo_data import load_locomo
except (ImportError, ValueError):
    # Fallback if not running as a package
    def load_locomo(path): return []


# ---------------------------------------------------------------------- #
#  Text normalisation + F1 (SQuAD-style, used by LoCoMo)                 #
# ---------------------------------------------------------------------- #

def _normalise(s) -> str:
    if s is None:
        return ""
    s = str(s).lower()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\s+", " ", s).strip()
    return s


def f1_score(pred, gold) -> float:
    p_toks = _normalise(pred).split()
    g_toks = _normalise(gold).split()
    if not p_toks or not g_toks:
        return float(p_toks == g_toks)
    common = Counter(p_toks) & Counter(g_toks)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(p_toks)
    recall = overlap / len(g_toks)
    return 2 * precision * recall / (precision + recall)


def em_score(pred, gold) -> float:
    return float(_normalise(pred) == _normalise(gold))


def bleu1_score(pred, gold) -> float:
    hyp = _normalise(pred).split()
    ref = _normalise(gold).split()
    if not hyp or not ref:
        return 0.0
    smoothie = SmoothingFunction().method1
    return sentence_bleu(
        [ref], hyp,
        weights=(1.0, 0, 0, 0),
        smoothing_function=smoothie,
    )


def recall_at_k(predicted_ids: List[str], gold_ids: List[str]) -> float:
    if not gold_ids:
        return float("nan")
    pred_set = set(predicted_ids)
    return sum(1 for g in gold_ids if g in pred_set) / len(gold_ids)


# ---------------------------------------------------------------------- #
#  Aggregation & Updated Mapping                                         #
# ---------------------------------------------------------------------- #

# Updated Category Mapping
CATEGORY_NAMES = {
    1: "multi-hop",
    2: "temporal",
    3: "open-domain",
    4: "single-hop",
    5: "adversarial",
}


def evaluate(predictions: List[Dict]) -> Dict:
    by_cat: Dict[int, List[Tuple[float, float, float, float]]] = defaultdict(list)
    overall: List[Tuple[float, float, float, float]] = []

    for p in predictions:
        gold = p.get("gold")
        gold = "" if gold is None else str(gold)
        pred = str(p.get("prediction") or "")
        
        metrics = (
            f1_score(pred, gold),
            em_score(pred, gold),
            bleu1_score(pred, gold),
            recall_at_k(p.get("retrieved_dia_ids", []), p.get("evidence", []))
        )
        
        overall.append(metrics)
        cat = p.get("category")
        if cat is not None:
            by_cat[int(cat)].append(metrics)

    def _mean(xs):
        xs = [x for x in xs if not (isinstance(x, float) and (x != x))]
        return sum(xs) / len(xs) if xs else float("nan")

    def _agg(rows):
        return {
            "n": len(rows),
            "f1": _mean([r[0] for r in rows]),
            "em": _mean([r[1] for r in rows]),
            "bleu1": _mean([r[2] for r in rows]),
            "recall_at_k_evidence": _mean([r[3] for r in rows]),
        }

    out = {"overall": _agg(overall), "by_category": {}}
    for cat in sorted(by_cat.keys()):
        name = CATEGORY_NAMES.get(cat, "unknown")
        out["by_category"][f"{cat}-{name}"] = _agg(by_cat[cat])
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--predictions", required=True)
    p.add_argument("--data", default=None)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    with open(args.predictions, "r", encoding="utf-8") as f:
        preds = json.load(f)

    if args.data:
        convs = load_locomo(args.data)
        total_qa = sum(len(c.qa) for c in convs)
        print(f"[evaluate] dataset count: {total_qa}, predictions count: {len(preds)}")

    results = evaluate(preds)

    print("\n=== Overall ===")
    for k, v in results["overall"].items():
        print(f"  {k:25s}: {v:.4f}" if isinstance(v, float) else f"  {k:25s}: {v}")

    print("\n=== By category ===")
    header = f"  {'category':16s}  {'n':>5s}  {'F1':>7s}  {'EM':>7s}  {'BLEU-1':>7s}  {'R@k':>7s}"
    print(header)
    print("  " + "-" * (len(header) - 2))
    
    for k, v in results["by_category"].items():
        m = {mk: (f"{mv:.4f}" if mv == mv else "   nan") for mk, mv in v.items() if mk != 'n'}
        print(f"  {k:16s}  {v['n']:>5d}  {m['f1']:>7s}  {m['em']:>7s}  {m['bleu1']:>7s}  {m['recall_at_k_evidence']:>7s}")

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"\n[evaluate] saved to {args.out}")


if __name__ == "__main__":
    main()