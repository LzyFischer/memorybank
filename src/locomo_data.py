"""LoCoMo dataset loader.

The released `locomo10.json` is a list of 10 conversation samples. Each sample
looks like:

    {
        "sample_id": "conv-1",
        "conversation": {
            "speaker_a": "Alice",
            "speaker_b": "Bob",
            "session_1_date_time": "1:56 pm on 8 May, 2023",
            "session_1": [
                {"speaker": "Alice", "dia_id": "D1:1", "text": "Hi Bob..."},
                {"speaker": "Bob",   "dia_id": "D1:2", "text": "Hey..."},
                ...
            ],
            "session_2_date_time": "...",
            "session_2": [...],
            ...
        },
        "qa": [
            {
                "question": "...",
                "answer": "...",                 # categories 1-4
                "evidence": ["D1:1", "D2:5"],
                "category": 1,
                "adversarial_answer": "..."      # category 5 only
            },
            ...
        ],
        "event_summary": {                       # ground-truth events (not used by us)
            "events_session_1": {"speaker_a": [...], "speaker_b": [...]},
            ...
        }
    }
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class Turn:
    speaker: str
    dia_id: str
    text: str


@dataclass
class Session:
    session_id: int          # 1, 2, 3, ...
    date_time: str
    turns: List[Turn]


@dataclass
class QAItem:
    question: str
    answer: Optional[str]
    evidence: List[str] = field(default_factory=list)
    category: Optional[int] = None
    adversarial_answer: Optional[str] = None

    @property
    def gold(self) -> str:
        """Return the appropriate gold answer for evaluation."""
        if self.category == 5 and self.adversarial_answer:
            return self.adversarial_answer
        return self.answer or ""


@dataclass
class Conversation:
    sample_id: str
    speaker_a: str
    speaker_b: str
    sessions: List[Session]
    qa: List[QAItem]

    def all_turns(self) -> List[Turn]:
        return [t for s in self.sessions for t in s.turns]


_SESSION_TURNS_KEY = re.compile(r"^session_(\d+)$")
_SESSION_DATE_KEY = re.compile(r"^session_(\d+)_date_time$")


def _parse_sessions(conv: Dict) -> List[Session]:
    # Group by session number.
    turns_by_id: Dict[int, List[Turn]] = {}
    date_by_id: Dict[int, str] = {}

    for k, v in conv.items():
        m = _SESSION_TURNS_KEY.match(k)
        if m and isinstance(v, list):
            sid = int(m.group(1))
            tlist: List[Turn] = []
            for t in v:
                tlist.append(
                    Turn(
                        speaker=t.get("speaker", ""),
                        dia_id=t.get("dia_id", ""),
                        text=t.get("text", "") or t.get("clean_text", ""),
                    )
                )
            turns_by_id[sid] = tlist
            continue

        m2 = _SESSION_DATE_KEY.match(k)
        if m2 and isinstance(v, str):
            date_by_id[int(m2.group(1))] = v

    sessions = []
    for sid in sorted(turns_by_id.keys()):
        sessions.append(
            Session(
                session_id=sid,
                date_time=date_by_id.get(sid, ""),
                turns=turns_by_id[sid],
            )
        )
    return sessions


def _parse_qa(qa_list) -> List[QAItem]:
    out: List[QAItem] = []
    for q in qa_list or []:
        ev = q.get("evidence", []) or []
        if isinstance(ev, str):
            ev = [ev]
        out.append(
            QAItem(
                question=q.get("question", ""),
                answer=q.get("answer"),
                evidence=list(ev),
                category=q.get("category"),
                adversarial_answer=q.get("adversarial_answer"),
            )
        )
    return out


def load_locomo(path: str) -> List[Conversation]:
    """Load the released `locomo10.json` into a list of Conversation objects."""
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    if not isinstance(raw, list):
        raise ValueError(f"Expected top-level list in {path}, got {type(raw)}")

    convs: List[Conversation] = []
    for i, sample in enumerate(raw):
        conv_dict = sample.get("conversation", {})
        sessions = _parse_sessions(conv_dict)
        qa = _parse_qa(sample.get("qa", []))

        convs.append(
            Conversation(
                sample_id=str(sample.get("sample_id", f"conv-{i}")),
                speaker_a=conv_dict.get("speaker_a", "Speaker A"),
                speaker_b=conv_dict.get("speaker_b", "Speaker B"),
                sessions=sessions,
                qa=qa,
            )
        )
    return convs
