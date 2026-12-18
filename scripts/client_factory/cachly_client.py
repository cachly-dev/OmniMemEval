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

    def search(self, query, user_id, top_k):
        """Return plain text: one stored memory (full lesson text) per line, in recall order."""
        payload = {"query": query, "user_id": user_id, "top_k": top_k}

        def _do():
            resp = self._post("/v1/memory/search", json=payload, timeout=self._search_timeout)
            resp.raise_for_status()
            return resp.json()

        res = self._retry(_do)
        lines = [d.get("content", "") for d in res.get("data", [])]
        ordered = res.get("ordnung") == "zeit"
        if self._sort == "chrono" and lines:
            lines = self.sort_chrono(lines)
            ordered = True
        # A service that returns its records oldest first says so ("ordnung": "zeit");
        # the answer model then reads that as the first line instead of guessing the order.
        if lines and ordered:
            lines.insert(0, self.TIME_ORDER_NOTE)
        return "\n".join(lines)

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
