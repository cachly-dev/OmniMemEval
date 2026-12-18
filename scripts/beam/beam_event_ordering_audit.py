"""Offline audit of BEAM ``event_ordering`` failures: retrieval gap or ordering gap?

Costs nothing: it reads a finished run (``*_search_results.json`` and
``*_judged.json``) and the BEAM data file. No service, no LLM, no network.

For every ``event_ordering`` question it asks, per evidence message
(``source_chat_ids`` in the BEAM data), whether that message appears in the
stored top-k context. A failed question is then put in exactly one class:

* ``retrieval_gap`` - at least one evidence message is missing from the context.
  No ordering or prompt change can help; the retrieval has to bring it in.
* ``order_gap``     - every evidence message is there, but the context shows them
  in another order than the conversation.
* ``reader_gap``    - every message is there, in order; the answer is still wrong.

Presence is measured with word 5-grams: a message counts as present when at
least ``threshold`` (default 0.25) of its 5-grams occur in the context. That is a
LOWER bound: redactions, inserted dates and chunk joins break n-grams. The
judge's own numbers (coverage, tau_b) are reported next to it as a check that
does not depend on this heuristic.

Usage::

    python scripts/beam/beam_event_ordering_audit.py \\
        --data data/beam/beam_100k.json --run results/beam/cachly-beam-g2
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import sys
from typing import Any, Dict, Iterable, List, Optional, Tuple

SHINGLE = 5
DEFAULT_THRESHOLD = 0.25
SHORT_WORDS = 30
LONG_WORDS = 100

_MARKER = re.compile(r"->->\s*\d+,\d+\s*$")
_WORD = re.compile(r"[a-z0-9_]+")
_REASON = re.compile(r"tau_b=([-\d.]+).*?coverage=([\d.]+)")


def words(text: str) -> List[str]:
    """Lower-case word list; the trailing ``->-> 1,7`` marker of BEAM messages is dropped."""
    return _WORD.findall(_MARKER.sub("", (text or "").strip()).lower())


def shingles(tokens: List[str], n: int = SHINGLE) -> set:
    """Set of n-word strings; a text shorter than n words gives its one short string."""
    if not tokens:
        return set()
    return {" ".join(tokens[i:i + n]) for i in range(max(1, len(tokens) - n + 1))}


def presence(message: str, context_shingles: set) -> float:
    """Share (0..1) of the message's 5-grams that occur in the context."""
    own = shingles(words(message))
    return len(own & context_shingles) / len(own) if own else 0.0


def first_offset(message: str, context_joined: str) -> Optional[int]:
    """Character offset in the joined context word string of the message's first matching 5-gram."""
    tokens = words(message)
    for i in range(max(1, len(tokens) - SHINGLE + 1)):
        at = context_joined.find(" ".join(tokens[i:i + SHINGLE]))
        if at >= 0:
            return at
    return None


def evidence_ids(source_chat_ids: Iterable[Any]) -> List[int]:
    """Flat, de-duplicated message ids in listed order. BEAM nests some groups and repeats some ids."""
    seen: List[int] = []
    for item in source_chat_ids:
        for i in (item if isinstance(item, list) else [item]):
            if i not in seen:
                seen.append(i)
    return seen


def parse_reason(reason: str) -> Tuple[Optional[float], float]:
    """``'tau_b=1.0000, coverage=0.40, score=0.4000'`` -> (1.0, 0.4). No match: (None, 0.0)."""
    m = _REASON.search(reason or "")
    return (float(m.group(1)), float(m.group(2))) if m else (None, 0.0)


def classify(score: float, evidence: List[dict], threshold: float = DEFAULT_THRESHOLD) -> str:
    """One class per question: perfect | retrieval_gap | order_gap | reader_gap."""
    if score >= 1.0:
        return "perfect"
    if any(e["presence"] < threshold for e in evidence):
        return "retrieval_gap"
    if context_order_inverted(evidence, threshold):
        return "order_gap"
    return "reader_gap"


def context_order_inverted(evidence: List[dict], threshold: float = DEFAULT_THRESHOLD) -> bool:
    """Do the present evidence messages stand in another order in the context than in the chat?"""
    shown = [e for e in evidence if e["presence"] >= threshold and e["offset"] is not None]
    if len(shown) < 2:
        return False
    by_context = [e["id"] for e in sorted(shown, key=lambda e: e["offset"])]
    return by_context != sorted(by_context)


def load_conversations(path: str) -> Dict[str, dict]:
    """BEAM data file (JSON Lines, one conversation per line) -> {conversation_id: conversation}."""
    out: Dict[str, dict] = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                conv = json.loads(line)
                out[str(conv["conversation_id"])] = conv
    return out


def _probing(conv: dict) -> dict:
    pq = conv["probing_questions"]
    return ast.literal_eval(pq) if isinstance(pq, str) else pq


def _messages_by_id(conv: dict) -> Dict[int, dict]:
    return {m["id"]: m for batch in conv["chat"] for m in batch}


def _flatten(grouped: dict) -> List[dict]:
    return [x for rows in grouped.values() for x in rows]


def audit(data_path: str, run_dir: str, dimension: str = "event_ordering",
          threshold: float = DEFAULT_THRESHOLD) -> dict:
    """Audit one finished run. Returns {'summary': {...}, 'questions': [...]}."""
    convs = load_conversations(data_path)
    run = {}
    for name in ("search_results", "judged"):
        hits = [f for f in os.listdir(run_dir) if f.endswith(f"_{name}.json")]
        if len(hits) != 1:
            raise FileNotFoundError(f"{run_dir}: expected one *_{name}.json, found {hits}")
        with open(os.path.join(run_dir, hits[0]), encoding="utf-8") as fh:
            run[name] = json.load(fh)
    judged = {j["key"]: j for j in _flatten(run["judged"])}

    questions: List[dict] = []
    for item in _flatten(run["search_results"]):
        if item.get("dimension") != dimension:
            continue
        conv = convs[str(item["conv_id"])]
        probe = [q for q in _probing(conv)[dimension] if q["question"] == item["question"]]
        if not probe:
            raise KeyError(f"{item['key']}: question not found in the data file")
        by_id = _messages_by_id(conv)
        context = item.get("search_context") or ""
        context_words = words(context)
        context_joined = " ".join(context_words)
        context_shingles = shingles(context_words)
        evidence = []
        for mid in evidence_ids(probe[0]["source_chat_ids"]):
            text = by_id[mid]["content"]
            evidence.append({
                "id": mid,
                "presence": round(presence(text, context_shingles), 4),
                "offset": first_offset(text, context_joined),
                "words": len(words(text)),
            })
        j = judged[item["key"]]
        tau, coverage = parse_reason((j.get("run_reasons") or [""])[0])
        score = float(j["nugget_score"])
        questions.append({
            "key": item["key"],
            "score": score,
            "tau_b": tau,
            "coverage": coverage,
            "class": classify(score, evidence, threshold),
            "evidence": evidence,
            "mentions": probe[0].get("total_mentions"),
            "rubric_items": len(probe[0].get("rubric", [])),
            "context_chars": len(context),
        })
    return {"summary": summarise(questions, threshold), "questions": questions}


def summarise(questions: List[dict], threshold: float = DEFAULT_THRESHOLD) -> dict:
    n = len(questions)
    if n == 0:
        return {"questions": 0}

    def mean(values: List[float]) -> float:
        return sum(values) / len(values) if values else 0.0

    msgs = [e for q in questions for e in q["evidence"]]
    present = [e for e in msgs if e["presence"] >= threshold]
    classes: Dict[str, int] = {}
    for q in questions:
        classes[q["class"]] = classes.get(q["class"], 0) + 1
    failed = [q for q in questions if q["class"] != "perfect"]
    taus = [q["tau_b"] for q in questions if q["tau_b"] is not None]

    def bucket(lo: int, hi: int) -> dict:
        rows = [e for e in msgs if lo <= e["words"] <= hi]
        return {"messages": len(rows), "present": sum(e["presence"] >= threshold for e in rows)}

    with_two = [q for q in questions
                if sum(e["presence"] >= threshold and e["offset"] is not None for e in q["evidence"]) >= 2]
    return {
        "questions": n,
        "threshold": threshold,
        "mean_score": mean([q["score"] for q in questions]),
        "mean_judge_coverage": mean([q["coverage"] for q in questions]),
        "mean_tau_b": mean(taus),
        "loss_total": 1.0 - mean([q["score"] for q in questions]),
        "loss_from_missing_events_in_answer": 1.0 - mean([q["coverage"] for q in questions]),
        "failed_questions": len(failed),
        "classes": classes,
        "evidence_messages": len(msgs),
        "evidence_messages_present": len(present),
        "questions_with_all_evidence_present": sum(
            all(e["presence"] >= threshold for e in q["evidence"]) for q in questions),
        "questions_with_two_or_more_present": len(with_two),
        "of_those_context_order_inverted": sum(
            context_order_inverted(q["evidence"], threshold) for q in with_two),
        "short_messages": bucket(0, SHORT_WORDS),
        "mid_messages": bucket(SHORT_WORDS + 1, LONG_WORDS),
        "long_messages": bucket(LONG_WORDS + 1, 10 ** 9),
        "ids_fewer_than_mentions": sum(
            len(q["evidence"]) < (q["mentions"] or 0) for q in questions),
    }


def format_report(result: dict) -> str:
    s = result["summary"]
    if not s.get("questions"):
        return "no questions found for this dimension"

    def pct(a: float, b: float) -> str:
        return f"{100 * a / b:.1f} %" if b else "-"

    failed = s["failed_questions"]
    classes = s["classes"]
    lines = [
        f"questions: {s['questions']}   mean score: {100 * s['mean_score']:.1f} %   "
        f"failed (score < 1): {failed}",
        f"points lost: {100 * s['loss_total']:.1f}; of these missing events in the answer "
        f"(1 - judge coverage): {100 * s['loss_from_missing_events_in_answer']:.1f}   "
        f"mean tau_b: {s['mean_tau_b']:.3f}",
        f"evidence messages present in the context (>= {s['threshold']:.2f} of 5-grams): "
        f"{s['evidence_messages_present']}/{s['evidence_messages']} = "
        f"{pct(s['evidence_messages_present'], s['evidence_messages'])}",
        f"questions with ALL evidence present: {s['questions_with_all_evidence_present']}/{s['questions']}",
        f"failure classes: retrieval_gap {classes.get('retrieval_gap', 0)}/{failed} = "
        f"{pct(classes.get('retrieval_gap', 0), failed)}, order_gap {classes.get('order_gap', 0)}, "
        f"reader_gap {classes.get('reader_gap', 0)}",
        f"context order inverted: {s['of_those_context_order_inverted']}/"
        f"{s['questions_with_two_or_more_present']} questions with >= 2 present messages",
    ]
    for label, key in (("<= 30 words", "short_messages"), ("31-100 words", "mid_messages"),
                       (">100 words", "long_messages")):
        b = s[key]
        lines.append(f"  user message {label}: {b['present']}/{b['messages']} present = "
                     f"{pct(b['present'], b['messages'])}")
    if s["ids_fewer_than_mentions"]:
        lines.append(f"note: {s['ids_fewer_than_mentions']} questions list fewer evidence ids than mentions; "
                     "their evidence is incomplete in the data, so the gap there is a lower bound")
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", required=True, help="BEAM data file, e.g. data/beam/beam_100k.json")
    ap.add_argument("--run", required=True, help="run folder, e.g. results/beam/cachly-beam-g2")
    ap.add_argument("--dimension", default="event_ordering")
    ap.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    ap.add_argument("--json", help="also write the full result (per question) to this file")
    args = ap.parse_args(argv)
    result = audit(args.data, args.run, args.dimension, args.threshold)
    print(format_report(result))
    if args.json:
        with open(args.json, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(result, fh, indent=1)
            fh.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
