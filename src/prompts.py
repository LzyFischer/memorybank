"""Prompt templates used by MemoryBank.

These mirror the wording from the MemoryBank paper (Zhong et al. 2023, §3.1)
and the official repo's `memory_bank/summarize_memory.py`:

  - Daily event summary:
      "Summarize the events and key information in the content {dialog}"
  - Daily personality:
      "Based on the following dialogue, please summarize the user's
       personality traits and emotions. {dialog}"
  - Global personality:
      "The following are the user's exhibited personality traits and
       emotions throughout multiple days. {daily_personalities}
       Summarize the user's overall personality."
  - Global event summary:
      "Summarize the events and key information in the content {events}"

The QA prompt follows the LoCoMo evaluation conventions: the model is asked
to answer concisely (a few words) using the retrieved memories.
"""
from __future__ import annotations

from typing import List


# ---------------------------------------------------------------------- #
#  Memory construction prompts                                           #
# ---------------------------------------------------------------------- #

DAILY_EVENT_SUMMARY_SYSTEM = (
    "You are a helpful assistant that produces concise, factual summaries "
    "of conversations between two people."
)

DAILY_EVENT_SUMMARY_TEMPLATE = """Summarize the events and key information in the following conversation between {speaker_a} and {speaker_b}. Keep the summary in 4-8 short bullet points. Each bullet should mention who did/said what and any specific names, places, dates, or numbers.

Conversation:
{dialog}

Event summary (bullet points):"""


DAILY_PERSONALITY_SYSTEM = (
    "You are a careful psychologist who infers personality traits and emotions "
    "from a conversation."
)

DAILY_PERSONALITY_TEMPLATE = """Based on the following dialogue, please summarize the personality traits and emotions exhibited by {target_speaker}. Keep the summary to 2-4 sentences.

Dialogue:
{dialog}

Personality and emotions of {target_speaker}:"""


GLOBAL_EVENT_SUMMARY_SYSTEM = (
    "You are a helpful assistant that consolidates multiple daily summaries "
    "into a single coherent global summary."
)

GLOBAL_EVENT_SUMMARY_TEMPLATE = """The following are daily event summaries from multiple sessions of conversation between {speaker_a} and {speaker_b}, in chronological order. Combine them into a single coherent timeline of events. Keep specific names, places, dates, and numbers. Use 8-15 short bullet points.

Daily summaries:
{events}

Global event summary (bullet points):"""


GLOBAL_PERSONALITY_SYSTEM = (
    "You are a careful psychologist who consolidates multiple daily personality "
    "snapshots into a stable overall personality profile."
)

GLOBAL_PERSONALITY_TEMPLATE = """The following are personality and emotion summaries of {target_speaker} from multiple sessions, in chronological order. Summarize their overall personality in 3-5 sentences.

Daily personality summaries:
{daily_personalities}

Overall personality of {target_speaker}:"""


# ---------------------------------------------------------------------- #
#  QA prompt                                                             #
# ---------------------------------------------------------------------- #

QA_SYSTEM = (
    "You are a helpful assistant answering questions about a long-running "
    "conversation between two people. You are given (a) retrieved relevant "
    "snippets from the conversation, (b) a global summary of events, and "
    "(c) personality profiles of the two speakers. Use only this information "
    "to answer. Answer as briefly and factually as possible — usually a few "
    "words or one short sentence. If the answer cannot be determined from the "
    "provided context, reply exactly: Not mentioned in the conversation."
)

QA_TEMPLATE = """### Speakers
{speaker_a} and {speaker_b}

### Global event summary
{global_events}

### Personality of {speaker_a}
{personality_a}

### Personality of {speaker_b}
{personality_b}

### Retrieved memory snippets (most relevant first)
{retrieved}

### Question
{question}

### Answer (be brief; if unanswerable from the above, say "Not mentioned in the conversation"):"""


def format_dialog(turns: List[dict]) -> str:
    """Render a list of {speaker, text} turns into a plain-text dialogue."""
    lines = []
    for t in turns:
        spk = t.get("speaker", "Speaker")
        txt = t.get("text", "")
        lines.append(f"{spk}: {txt}")
    return "\n".join(lines)
