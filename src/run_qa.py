"""Step 2 of MemoryBank-on-LoCoMo.

For each conversation:
  1. Build a FAISS index over both raw turns and per-session event summaries.
  2. For every QA item, retrieve top-k memory pieces.
  3. Stuff them — together with the global event summary and the two
     personality profiles — into a QA prompt and call the LLM.
  4. Save predictions.
"""
from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List

from tqdm import tqdm

from .llm_client import VLLMClient
from .locomo_data import Conversation, load_locomo
from .prompts import QA_SYSTEM, QA_TEMPLATE
from .retriever import MemoryPiece, MemoryRetriever


def _build_pieces(conv: Conversation, mem: Dict) -> List[MemoryPiece]:
    pieces: List[MemoryPiece] = []

    # (a) Raw dialogue turns — each turn becomes one retrievable piece.
    sess_date = {d["session_id"]: d.get("date_time", "") for d in mem.get("daily", [])}
    for sess in conv.sessions:
        date_str = sess_date.get(sess.session_id, sess.date_time)
        for t in sess.turns:
            text = f"[Session {sess.session_id} — {date_str}] {t.speaker}: {t.text}"
            pieces.append(
                MemoryPiece(
                    text=text,
                    kind="turn",
                    session_id=sess.session_id,
                    dia_id=t.dia_id,
                    date_time=date_str,
                )
            )

    # (b) Daily event summaries — one piece per session.
    for d in mem.get("daily", []):
        if d.get("daily_event_summary"):
            text = (
                f"[Session {d['session_id']} event summary — {d.get('date_time', '')}]\n"
                f"{d['daily_event_summary']}"
            )
            pieces.append(
                MemoryPiece(
                    text=text,
                    kind="event_summary",
                    session_id=d["session_id"],
                    date_time=d.get("date_time", ""),
                )
            )
    return pieces


def _format_retrieved(pieces: List[MemoryPiece]) -> str:
    if not pieces:
        return "(none)"
    out = []
    for i, p in enumerate(pieces, 1):
        out.append(f"({i}) {p.text}")
    return "\n\n".join(out)


def run(args) -> None:
    convs = load_locomo(args.data)
    with open(args.memory, "r", encoding="utf-8") as f:
        memory = {x["sample_id"]: x for x in json.load(f)}

    if args.limit > 0:
        convs = convs[: args.limit]

    client = VLLMClient(base_url=args.vllm_base, model=args.model)
    retriever = MemoryRetriever(embed_model=args.embed_model)

    # Resume: load existing predictions.
    predictions: List[Dict] = []
    done_keys = set()
    if os.path.exists(args.out):
        try:
            with open(args.out, "r", encoding="utf-8") as f:
                predictions = json.load(f)
            done_keys = {(p["sample_id"], p["q_idx"]) for p in predictions}
            print(f"[run_qa] resumed: {len(predictions)} answers already done")
        except Exception:  # noqa: BLE001
            predictions = []
            done_keys = set()

    for conv in tqdm(convs, desc="conversations"):
        mem = memory.get(conv.sample_id)
        if mem is None:
            print(f"[run_qa] WARNING: no memory bank for {conv.sample_id}, skipping")
            continue

        pieces = _build_pieces(conv, mem)
        retriever.build(pieces)

        for q_idx, qa in enumerate(
            tqdm(conv.qa, desc=f"  qa of {conv.sample_id}", leave=False)
        ):
            key = (conv.sample_id, q_idx)
            if key in done_keys:
                continue

            retrieved = retriever.search(qa.question, top_k=args.top_k)
            prompt = QA_TEMPLATE.format(
                speaker_a=conv.speaker_a,
                speaker_b=conv.speaker_b,
                global_events=mem.get("global_event_summary", "") or "(none)",
                personality_a=mem.get("global_personality_a", "") or "(none)",
                personality_b=mem.get("global_personality_b", "") or "(none)",
                retrieved=_format_retrieved(retrieved),
                question=qa.question,
            )
            answer = client.chat(
                prompt,
                system=QA_SYSTEM,
                temperature=0.0,
                max_tokens=args.max_answer_tokens,
            ).strip()

            predictions.append(
                {
                    "sample_id": conv.sample_id,
                    "q_idx": q_idx,
                    "question": qa.question,
                    "category": qa.category,
                    "gold": qa.gold,
                    "evidence": qa.evidence,
                    "prediction": answer,
                    "retrieved_dia_ids": [
                        p.dia_id for p in retrieved if p.kind == "turn"
                    ],
                }
            )

            # Save every 25 predictions so we can resume.
            if len(predictions) % 25 == 0:
                _save(args.out, predictions)

        _save(args.out, predictions)

    _save(args.out, predictions)
    print(f"[run_qa] wrote {len(predictions)} predictions to {args.out}")


def _save(path: str, preds: List[Dict]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(preds, f, ensure_ascii=False, indent=2)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--memory", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--vllm-base", default="http://localhost:8000/v1")
    p.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    p.add_argument("--embed-model", default="sentence-transformers/all-MiniLM-L6-v2")
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--max-answer-tokens", type=int, default=128)
    p.add_argument("--limit", type=int, default=-1)
    args = p.parse_args()
    run(args)


if __name__ == "__main__":
    main()
