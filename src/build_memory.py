"""Step 1 of MemoryBank-on-LoCoMo.

For every LoCoMo conversation we:

  1. Walk through sessions in order.
  2. For each session, ask the LLM to produce
     (a) an event summary  (`daily_event_summary`)
     (b) a personality summary for speaker_a (`daily_personality_a`)
     (c) a personality summary for speaker_b (`daily_personality_b`)
  3. Concatenate all daily summaries to get
     (d) a global event summary
     (e) a global personality for each speaker

This matches MemoryBank's "memory storage with hierarchical summarization"
pipeline (Zhong et al. 2023, §3.1; original repo
`memory_bank/summarize_memory.py`).

The output is one big JSON keyed by sample_id.
"""
from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List

from tqdm import tqdm

from .llm_client import VLLMClient
from .locomo_data import Conversation, Session, load_locomo
from .prompts import (
    DAILY_EVENT_SUMMARY_SYSTEM,
    DAILY_EVENT_SUMMARY_TEMPLATE,
    DAILY_PERSONALITY_SYSTEM,
    DAILY_PERSONALITY_TEMPLATE,
    GLOBAL_EVENT_SUMMARY_SYSTEM,
    GLOBAL_EVENT_SUMMARY_TEMPLATE,
    GLOBAL_PERSONALITY_SYSTEM,
    GLOBAL_PERSONALITY_TEMPLATE,
    format_dialog,
)


def _summarise_session(client: VLLMClient, conv: Conversation, sess: Session) -> Dict[str, str]:
    """Produce daily event summary + personality for one session."""
    dialog = format_dialog([{"speaker": t.speaker, "text": t.text} for t in sess.turns])

    event_prompt = DAILY_EVENT_SUMMARY_TEMPLATE.format(
        speaker_a=conv.speaker_a,
        speaker_b=conv.speaker_b,
        dialog=dialog,
    )
    pers_a_prompt = DAILY_PERSONALITY_TEMPLATE.format(
        target_speaker=conv.speaker_a, dialog=dialog
    )
    pers_b_prompt = DAILY_PERSONALITY_TEMPLATE.format(
        target_speaker=conv.speaker_b, dialog=dialog
    )

    event = client.chat(
        event_prompt, system=DAILY_EVENT_SUMMARY_SYSTEM,
        temperature=0.0, max_tokens=400,
    )
    pers_a = client.chat(
        pers_a_prompt, system=DAILY_PERSONALITY_SYSTEM,
        temperature=0.0, max_tokens=200,
    )
    pers_b = client.chat(
        pers_b_prompt, system=DAILY_PERSONALITY_SYSTEM,
        temperature=0.0, max_tokens=200,
    )

    return {
        "session_id": sess.session_id,
        "date_time": sess.date_time,
        "daily_event_summary": event.strip(),
        "daily_personality_a": pers_a.strip(),
        "daily_personality_b": pers_b.strip(),
    }


def _aggregate_global(client: VLLMClient, conv: Conversation, daily: List[Dict]) -> Dict[str, str]:
    if not daily:
        return {"global_event_summary": "", "global_personality_a": "", "global_personality_b": ""}

    events_blob = "\n\n".join(
        f"[Session {d['session_id']} — {d['date_time']}]\n{d['daily_event_summary']}"
        for d in daily
    )
    pers_a_blob = "\n\n".join(
        f"[Session {d['session_id']}] {d['daily_personality_a']}" for d in daily
    )
    pers_b_blob = "\n\n".join(
        f"[Session {d['session_id']}] {d['daily_personality_b']}" for d in daily
    )

    g_events = client.chat(
        GLOBAL_EVENT_SUMMARY_TEMPLATE.format(
            speaker_a=conv.speaker_a, speaker_b=conv.speaker_b, events=events_blob,
        ),
        system=GLOBAL_EVENT_SUMMARY_SYSTEM,
        temperature=0.0, max_tokens=600,
    )
    g_pers_a = client.chat(
        GLOBAL_PERSONALITY_TEMPLATE.format(
            target_speaker=conv.speaker_a, daily_personalities=pers_a_blob,
        ),
        system=GLOBAL_PERSONALITY_SYSTEM,
        temperature=0.0, max_tokens=300,
    )
    g_pers_b = client.chat(
        GLOBAL_PERSONALITY_TEMPLATE.format(
            target_speaker=conv.speaker_b, daily_personalities=pers_b_blob,
        ),
        system=GLOBAL_PERSONALITY_SYSTEM,
        temperature=0.0, max_tokens=300,
    )

    return {
        "global_event_summary": g_events.strip(),
        "global_personality_a": g_pers_a.strip(),
        "global_personality_b": g_pers_b.strip(),
    }


def build_for_conversation(client: VLLMClient, conv: Conversation) -> Dict:
    daily = []
    for sess in tqdm(
        conv.sessions, desc=f"  sessions of {conv.sample_id}", leave=False
    ):
        daily.append(_summarise_session(client, conv, sess))

    g = _aggregate_global(client, conv, daily)

    return {
        "sample_id": conv.sample_id,
        "speaker_a": conv.speaker_a,
        "speaker_b": conv.speaker_b,
        "daily": daily,
        **g,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="path to locomo10.json")
    p.add_argument("--out", required=True, help="where to write memory_bank.json")
    p.add_argument("--vllm-base", default="http://localhost:8000/v1")
    p.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    p.add_argument(
        "--limit", type=int, default=-1,
        help="only process the first N conversations (debug)",
    )
    args = p.parse_args()

    client = VLLMClient(base_url=args.vllm_base, model=args.model)
    convs = load_locomo(args.data)
    if args.limit > 0:
        convs = convs[: args.limit]

    # Resume support: skip conversations that were already summarised.
    existing: Dict[str, Dict] = {}
    if os.path.exists(args.out):
        try:
            with open(args.out, "r", encoding="utf-8") as f:
                existing = {x["sample_id"]: x for x in json.load(f)}
            print(f"[build_memory] resumed: {len(existing)} conversations already done")
        except Exception:  # noqa: BLE001
            existing = {}

    results: List[Dict] = []
    for conv in tqdm(convs, desc="conversations"):
        if conv.sample_id in existing:
            results.append(existing[conv.sample_id])
            continue
        out = build_for_conversation(client, conv)
        results.append(out)
        # Save after each conversation so we can resume on crash.
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"[build_memory] wrote {len(results)} conversations to {args.out}")


if __name__ == "__main__":
    main()
