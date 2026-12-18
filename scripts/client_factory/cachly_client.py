import hashlib
import json
import logging
import os
import re
from datetime import datetime, timezone

from .base_client import BaseApiClient, env_int, env_str

logger = logging.getLogger(__name__)

# Visible anchor in front of every message: [S003|T0012|2024-03-05]
#   S = session number, T = turn inside that session, date = UTC day of the session.
ANCHOR_RE = re.compile(r"\[S(\d{3,})\|T(\d{4,})\|(\d{4}-\d{2}-\d{2}|undated)\]")

# Ordering questions ("in which order did I bring up ...") name a topic, never the events themselves.
# The wording that marks them, and the filler words that carry no topic, are listed here in the open.
ORDERING_RE = re.compile(
    r"\b(in\s+order|order\s+in\s+which|the\s+order\s+of|in\s+what\s+order|chronolog\w*|"
    r"sequence\s+of|came\s+first|happened\s+first)\b", re.I)
_CUE_RE = re.compile(r"\b(?:including|such\s+as|namely|specifically)\b|e\.g\.|:", re.I)
_PART_SPLIT_RE = re.compile(r"[,;]|\bthen\b", re.I)
_FILLER = frozenset("""
can could would will you please list walk me through tell give show the order in which i how we my our your
brought bring up different aspect aspects idea ideas concept concepts topic topics way ways across throughout
during conversation conversations chat chats discussion discussions mention only and or items item sequence
chronological chronologically first then next later of to a an on for with about related regarding what was
were is are did do does at by from into that this these those it its their them
one two three four five six seven eight nine ten
""".split())
MAX_PARTS = 3


class CachlyClient(BaseApiClient):
    """cachly AI Brain client (self-hosted add/search service, AML memory-api-v1.1).

    Talks to a service in front of a cachly Brain: POST /v1/memory/add,
    /v1/memory/search and /v1/memory/delete with a bearer key. ``add`` is
    synchronous: it returns once the stored memories are searchable. Every
    ``user_id`` has its own isolated store.

    Environment variables:
        CACHLY_AML_URL            - base URL of the service (required)
        CACHLY_AML_KEY            - bearer key of the service (required; environment only)
        CACHLY_ADD_TIMEOUT        - seconds per add call (default: 3600; add waits for embeddings)
        CACHLY_SEARCH_TIMEOUT     - seconds per search call (default: 120)
        CACHLY_ANCHORS            - 1/true: put a visible [Sxxx|Tyyyy|YYYY-MM-DD] anchor in front
                                    of every added message (default: off, so LoCoMo runs stay
                                    byte-identical to earlier ones)
        AML_SORT                  - "chrono": order the returned records by their anchors
                                    (session, turn), oldest first. Unset/other: keep the service
                                    order (default). Records without an anchor keep their place
                                    after the anchored ones.
        AML_FANOUT                - "ordering": for questions that ask for an ORDER of events
                                    (wording pattern ORDERING_RE), search the question, its topic
                                    words and any enumerated parts separately, merge, drop
                                    duplicates and keep at most top_k records. Needs
                                    CACHLY_ANCHORS=1 and AML_SORT=chrono (the merge of several
                                    time-ordered lists is only ordered by the anchors). Default off.

    Search returns the top records as text, one per line. When the service orders
    them oldest first (``"ordnung": "zeit"``), the first line says so.
    """

    TIME_ORDER_NOTE = (
        "(Memories in chronological order, oldest first; "
        "when two memories disagree, the later one is the current state.)"
    )

    def __init__(self):
        url = env_str("CACHLY_AML_URL", "")
        if not url:
            raise ValueError("CACHLY_AML_URL environment variable is not set")
        key = env_str("CACHLY_AML_KEY", "")
        if not key:
            raise ValueError("CACHLY_AML_KEY environment variable is not set")
        super().__init__(
            base_url=url,
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
                "Authorization": f"Bearer {key}",
            },
        )
        self._add_timeout = env_int("CACHLY_ADD_TIMEOUT", 3600, min_value=1)
        self._search_timeout = env_int("CACHLY_SEARCH_TIMEOUT", 120, min_value=1)
        self._anchors = env_str("CACHLY_ANCHORS", "").strip().lower() in ("1", "true", "yes", "on")
        self._sort = env_str("AML_SORT", "").strip().lower()
        if self._sort not in ("", "chrono"):
            raise ValueError(f"AML_SORT must be 'chrono' or unset, got {self._sort!r}")
        self._fanout = env_str("AML_FANOUT", "").strip().lower()
        if self._fanout not in ("", "ordering"):
            raise ValueError(f"AML_FANOUT must be 'ordering' or unset, got {self._fanout!r}")
        if self._fanout and not (self._anchors and self._sort == "chrono"):
            raise ValueError("AML_FANOUT=ordering needs CACHLY_ANCHORS=1 and AML_SORT=chrono: the merged "
                             "result of several searches is only put in order by the anchors")
        self._session_counter = {}

    @staticmethod
    def _timestamp(msg):
        return msg.get("chat_time") or msg.get("timestamp") or ""

    @staticmethod
    def _unix_ms(value):
        """LoCoMo '1:56 pm on 8 May, 2023', ISO strings or numbers -> Unix ms (UTC), else None."""
        if value in (None, ""):
            return None
        if isinstance(value, (int, float)):
            return int(value if value > 1e11 else value * 1000)
        text = str(value).strip()
        for fmt in ("%I:%M %p on %d %B, %Y", "%I:%M %p on %d %b, %Y", "%Y/%m/%d (%a) %H:%M", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
            try:
                dt = datetime.strptime(text, fmt)
                return int(dt.replace(tzinfo=timezone.utc).timestamp() * 1000)
            except ValueError:
                pass
        try:
            dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return int(dt.timestamp() * 1000)
        except ValueError:
            return None

    @staticmethod
    def _day(ms):
        return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d") if ms is not None else "undated"

    @staticmethod
    def _session_number(session_key):
        """Trailing integer of 'u_session_7' -> 7; None when there is none."""
        m = re.search(r"(\d+)\s*$", str(session_key or ""))
        return int(m.group(1)) if m else None

    def _anchor(self, session_no, turn, ms):
        return f"[S{session_no:03d}|T{turn:04d}|{self._day(ms)}]"

    def add(self, messages, user_id, batch_size=None, session_key=None, **_ignored):
        session_no = None
        if self._anchors:
            session_no = self._session_number(session_key)
            if session_no is None:
                # No session id from the harness: count the adds of this user in this process.
                session_no = self._session_counter.get(user_id, 0)
            self._session_counter[user_id] = session_no + 1
        msgs = []
        undated = 0
        for turn, m in enumerate(messages):
            name = m.get("name") or ""
            content = m["content"]
            # LoCoMo already sends "Speaker: text"; only prefix when the name is missing.
            if name and not content.startswith(f"{name}:"):
                content = f"{name}: {content}"
            entry = {
                "role": "assistant" if m.get("role") == "assistant" else "user",
                "content": content,
            }
            ms = self._unix_ms(self._timestamp(m))
            if ms is not None:
                entry["timestamp"] = ms
            else:
                undated += 1
            if self._anchors:
                entry["content"] = f"{self._anchor(session_no, turn, ms)} {entry['content']}"
            msgs.append(entry)
        if undated:
            # Without a timestamp the service dates "yesterday" against the WRITE time (today), not
            # the session day: the relative-time dating is bypassed. Say so instead of staying silent.
            logger.warning("cachly add user=%s: %d of %d messages without a parsable time; "
                           "relative dates in them will be resolved against the write time",
                           user_id, undated, len(msgs))
        digest = hashlib.sha256(json.dumps([user_id, msgs], sort_keys=True).encode("utf-8")).hexdigest()[:32]
        payload = {"request_id": f"omni:{digest}", "messages": msgs, "user_id": user_id, "session_id": user_id}

        def _do():
            resp = self._post("/v1/memory/add", json=payload, timeout=self._add_timeout)
            resp.raise_for_status()
            return resp.json()

        result = self._retry(_do)
        if not result.get("success") or result.get("request_id") != payload["request_id"]:
            raise RuntimeError(f"cachly add incomplete: {result}")

    def _search_once(self, query, user_id, top_k):
        """One POST /v1/memory/search. Returns (records, service_says_oldest_first)."""
        payload = {"query": query, "user_id": user_id, "top_k": top_k}

        def _do():
            resp = self._post("/v1/memory/search", json=payload, timeout=self._search_timeout)
            resp.raise_for_status()
            return resp.json()

        res = self._retry(_do)
        return res.get("data", []), res.get("ordnung") == "zeit"

    def search(self, query, user_id, top_k):
        """Return plain text: one stored memory (full lesson text) per line, in recall order."""
        plan = self.plan_queries(query, top_k) if self._fanout else None
        if plan:
            lines = self._search_fanout(query, plan, user_id, top_k)
            ordered = False
        else:
            records, ordered = self._search_once(query, user_id, top_k)
            lines = [d.get("content", "") for d in records]
        if self._sort == "chrono" and lines:
            lines = self.sort_chrono(lines)
            ordered = True
        # A service that returns its records oldest first says so ("ordnung": "zeit");
        # the answer model then reads that as the first line instead of guessing the order.
        if lines and ordered:
            lines.insert(0, self.TIME_ORDER_NOTE)
        return "\n".join(lines)

    # AML_FANOUT=ordering ----------------------------------------------
    @classmethod
    def ordering_intent(cls, question):
        """True when the question asks for the ORDER of things (wording pattern, see ORDERING_RE)."""
        return bool(ORDERING_RE.search(question or ""))

    @staticmethod
    def topic_words(text):
        """The words of ``text`` that name a topic: filler, numbers and pronouns removed, order kept."""
        found = re.findall(r"[A-Za-z0-9][A-Za-z0-9'_\-]*", text or "")
        return " ".join(w for w in found if w.lower() not in _FILLER)

    @classmethod
    def split_parts(cls, question):
        """Parts the question itself enumerates ("including A, then B, C"); [] when it names none."""
        cue = _CUE_RE.search(question or "")
        if not cue:
            return []
        tail = question[cue.end():].split("?")[0]
        parts = []
        for piece in _PART_SPLIT_RE.split(tail):
            words = cls.topic_words(piece)
            if words and words not in parts:
                parts.append(words)
        return parts[:MAX_PARTS]

    @classmethod
    def plan_queries(cls, question, top_k):
        """[(query, k), ...] with sum(k) == top_k, or None to search the plain way.

        Never more than ``top_k`` records in total, so the answer model sees the same context
        budget as in every other run. The first query is the question itself and gets the remainder.
        """
        if not cls.ordering_intent(question):
            return None
        queries = [question]
        cue = _CUE_RE.search(question)
        head = question[:cue.start()] if cue else question  # the topic is what stands before an enumeration
        for extra in [cls.topic_words(head)] + cls.split_parts(question):
            if extra and extra.lower() not in (q.lower() for q in queries):
                queries.append(extra)
        if len(queries) < 2 or top_k < len(queries):
            return None
        each, rest = divmod(top_k, len(queries))
        return [(q, each + (rest if i == 0 else 0)) for i, q in enumerate(queries)]

    def _search_fanout(self, question, plan, user_id, top_k):
        merged, seen = [], set()

        def take(records):
            for rec in records:
                if len(merged) >= top_k:
                    return
                ident = rec.get("id") or rec.get("content", "")
                if ident not in seen:
                    seen.add(ident)
                    merged.append(rec.get("content", ""))

        for q, k in plan:
            take(self._search_once(q, user_id, k)[0])
        if len(merged) < top_k:
            # Overlap between the searches left room: top up from the plain question.
            take(self._search_once(question, user_id, top_k)[0])
        return merged

    @staticmethod
    def anchor_key(text):
        """(session, first turn) of the first anchor in a record, or None."""
        m = ANCHOR_RE.search(text or "")
        return (int(m.group(1)), int(m.group(2))) if m else None

    @classmethod
    def sort_chrono(cls, lines):
        """Oldest first by anchor (session, turn). Stable: ties and records without an
        anchor keep their service order, the latter after all anchored ones."""
        keyed = [(cls.anchor_key(t), i, t) for i, t in enumerate(lines)]
        keyed.sort(key=lambda k: (k[0] is None, k[0] or (0, 0), k[1]))
        return [t for _, _, t in keyed]

    def delete(self, user_id):
        """Remove the store of ``user_id``. Unknown users are not an error.

        Streaming runs delete every user after its questions, so a delete gets
        the same time limit and retries as a search.
        """
        payload = {"user_id": user_id}

        def _do():
            resp = self._post("/v1/memory/delete", json=payload, timeout=self._search_timeout)
            resp.raise_for_status()
            return resp.json()

        self._retry(_do)
