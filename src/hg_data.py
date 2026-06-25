"""
Dataset loaders for LoCoMo and DMR, normalized to a common schema.

A normalized conversation is a dict:
{
  "id": str,
  "sessions": [ {"idx": int, "turns": [ {"speaker": str, "text": str} ] }, ... ],
  "qa": [ {"question": str, "answer": str, "category": str, "evidence": list } ]
}

LoCoMo:
  Download the official JSON (e.g. locomo10.json) from
  https://github.com/snap-research/locomo  (data/ directory).
  Cite the exact file/commit you use in the paper.

DMR (Deep Memory Retrieval), introduced with MemGPT:
  Obtain from the MemGPT / Letta repository. Adapt `load_dmr` to the exact
  JSON shape you download; a permissive loader is provided.
"""
from __future__ import annotations

import json
import re
from typing import Dict, List


# ---------------------------------------------------------------------------
# LoCoMo
# ---------------------------------------------------------------------------

_CATEGORY_NAMES = {
    1: "multi_hop", 2: "temporal", 3: "open_domain",
    4: "single_hop", 5: "adversarial",
}
# NOTE: the integer->name mapping in LoCoMo releases has varied. Verify against
# the version you download and adjust here so per-category reporting is correct.


def load_locomo(path: str) -> List[dict]:
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    if isinstance(raw, dict):
        raw = [raw]
    conversations = []
    for s, sample in enumerate(raw):
        conv = sample.get("conversation", {})
        sessions = []
        idx = 1
        while f"session_{idx}" in conv:
            turns = []
            for turn in conv[f"session_{idx}"]:
                turns.append({"speaker": str(turn.get("speaker", "")),
                              "text": str(turn.get("text", ""))})
            sessions.append({"idx": idx, "turns": turns})
            idx += 1
        qa = []
        for item in sample.get("qa", []):
            ans = item.get("answer", item.get("adversarial_answer", ""))
            cat = item.get("category", "")
            cat = _CATEGORY_NAMES.get(cat, str(cat))
            qa.append({"question": str(item.get("question", "")),
                       "answer": str(ans), "category": cat,
                       "evidence": item.get("evidence", [])})
        conversations.append({"id": str(sample.get("sample_id", f"locomo_{s}")),
                              "sessions": sessions, "qa": qa})
    return conversations


# ---------------------------------------------------------------------------
# DMR
# ---------------------------------------------------------------------------


def load_dmr(path: str) -> List[dict]:
    """Permissive DMR loader. Adapt field names to your downloaded file."""
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    if isinstance(raw, dict):
        raw = raw.get("data", [raw])
    conversations = []
    for s, sample in enumerate(raw):
        sessions = []
        raw_sessions = sample.get("sessions") or sample.get("conversation") or []
        for i, sess in enumerate(raw_sessions, start=1):
            turns = []
            for turn in sess:
                if isinstance(turn, dict):
                    turns.append({"speaker": str(turn.get("speaker", turn.get("role", ""))),
                                  "text": str(turn.get("text", turn.get("content", "")))})
                else:
                    turns.append({"speaker": "", "text": str(turn)})
            sessions.append({"idx": i, "turns": turns})
        qa = [{"question": str(sample.get("question", "")),
               "answer": str(sample.get("answer", "")),
               "category": "single_hop", "evidence": []}]
        conversations.append({"id": str(sample.get("id", f"dmr_{s}")),
                              "sessions": sessions, "qa": qa})
    return conversations


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def session_text(session: dict) -> str:
    return "\n".join(f"{t['speaker']}: {t['text']}" for t in session["turns"])


def turn_chunks(sessions: List[dict], window: int = 2) -> List[Dict]:
    """Sliding-window chunks for the flat vector baseline."""
    chunks = []
    for sess in sessions:
        turns = sess["turns"]
        for i in range(0, len(turns), window):
            block = turns[i:i + window]
            text = " ".join(f"{t['speaker']}: {t['text']}" for t in block)
            chunks.append({"id": f"s{sess['idx']}_c{i}", "text": text,
                           "t": sess["idx"]})
    return chunks
