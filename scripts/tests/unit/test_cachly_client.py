"""Offline cachly adapter contract tests; no service needed (requests is patched)."""

import hashlib
import json
import os
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import Mock, patch

import requests
from dotenv import dotenv_values

from scripts.client_factory import registry
from scripts.client_factory.cachly_client import CachlyClient

URL = "http://cachly.test:8780"


def _response(status=200, body=None):
    resp = requests.Response()
    resp.status_code = status
    resp._content = json.dumps(body if body is not None else {}).encode("utf-8")
    resp.url = URL
    return resp


def _request_id(user_id, msgs):
    digest = hashlib.sha256(json.dumps([user_id, msgs], sort_keys=True).encode("utf-8")).hexdigest()[:32]
    return f"omni:{digest}"


class TestCachlyClient(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {"CACHLY_AML_URL": URL + "/", "CACHLY_AML_KEY": "test-key"}, clear=True)
        env.start()
        self.addCleanup(env.stop)
        sleep = patch("time.sleep")
        self.sleep = sleep.start()
        self.addCleanup(sleep.stop)
        self.client = CachlyClient()
        self.post = Mock()
        self.client._session.post = self.post

    def _add_ok(self, *_args, **kwargs):
        return _response(200, {"success": True, "request_id": kwargs["json"]["request_id"]})

    # configuration ----------------------------------------------------
    def test_missing_url_or_key_raises(self):
        with patch.dict(os.environ, {"CACHLY_AML_URL": ""}):
            with self.assertRaisesRegex(ValueError, "CACHLY_AML_URL"):
                CachlyClient()
        with patch.dict(os.environ, {"CACHLY_AML_KEY": ""}):
            with self.assertRaisesRegex(ValueError, "CACHLY_AML_KEY"):
                CachlyClient()

    def test_defaults_and_headers(self):
        self.assertEqual(self.client.base_url, URL)
        self.assertEqual(self.client._add_timeout, 3600)
        self.assertEqual(self.client._search_timeout, 120)
        self.assertEqual(self.client.headers["Authorization"], "Bearer test-key")

    def test_timeouts_from_environment(self):
        with patch.dict(os.environ, {"CACHLY_ADD_TIMEOUT": "7", "CACHLY_SEARCH_TIMEOUT": "9"}):
            client = CachlyClient()
        self.assertEqual((client._add_timeout, client._search_timeout), (7, 9))

    def test_env_template_has_placeholders_only(self):
        template = Path(__file__).resolve().parents[3] / "env_examples/.env.cachly"
        values = dict(dotenv_values(template, interpolate=False))
        self.assertTrue(values["CACHLY_AML_URL"].startswith("<"))
        self.assertTrue(values["CACHLY_AML_KEY"].startswith("<"))
        self.assertEqual(values["TOPK"], "20")

    def test_registered(self):
        self.assertIn("cachly", registry.SUPPORTED_LIBS)
        self.assertIsInstance(registry.create_client("cachly"), CachlyClient)

    # add --------------------------------------------------------------
    def test_add_payload(self):
        self.post.side_effect = self._add_ok
        self.client.add(
            [
                {"role": "user", "name": "Caroline", "content": "I like tea.",
                 "chat_time": "1:56 pm on 8 May, 2023"},
                {"role": "user", "name": "Melanie", "content": "Melanie: Me too."},
                {"role": "assistant", "content": "Noted.", "chat_time": "2023-05-08"},
                {"role": "tool", "content": "no time"},
            ],
            "u1",
        )
        (url,), kwargs = self.post.call_args
        self.assertEqual(url, f"{URL}/v1/memory/add")
        self.assertEqual(kwargs["timeout"], 3600)
        payload = kwargs["json"]
        ms = int(datetime(2023, 5, 8, 13, 56, tzinfo=timezone.utc).timestamp() * 1000)
        day = int(datetime(2023, 5, 8, tzinfo=timezone.utc).timestamp() * 1000)
        self.assertEqual(payload["messages"], [
            {"role": "user", "content": "Caroline: I like tea.", "timestamp": ms},
            {"role": "user", "content": "Melanie: Me too."},
            {"role": "assistant", "content": "Noted.", "timestamp": day},
            {"role": "user", "content": "no time"},
        ])
        self.assertEqual(payload["user_id"], "u1")
        self.assertEqual(payload["session_id"], "u1")

    def test_request_id_is_deterministic(self):
        self.post.side_effect = self._add_ok
        messages = [{"role": "user", "content": "hello"}]
        self.client.add(messages, "u1")
        first = self.post.call_args.kwargs["json"]
        self.client.add(messages, "u1")
        second = self.post.call_args.kwargs["json"]
        self.client.add(messages, "u2")
        other = self.post.call_args.kwargs["json"]
        self.assertEqual(first["request_id"], _request_id("u1", first["messages"]))
        self.assertEqual(first["request_id"], second["request_id"])
        self.assertNotEqual(first["request_id"], other["request_id"])

    def test_add_rejects_incomplete_answer(self):
        self.post.return_value = _response(200, {"success": False})
        with self.assertRaisesRegex(RuntimeError, "incomplete"):
            self.client.add([{"role": "user", "content": "x"}], "u1")
        self.post.return_value = _response(200, {"success": True, "request_id": "other"})
        with self.assertRaisesRegex(RuntimeError, "incomplete"):
            self.client.add([{"role": "user", "content": "x"}], "u1")

    def test_unix_ms_formats(self):
        f = CachlyClient._unix_ms
        self.assertIsNone(f(""))
        self.assertIsNone(f("not a date"))
        self.assertEqual(f(1_700_000_000), 1_700_000_000_000)
        self.assertEqual(f(1_700_000_000_000), 1_700_000_000_000)
        self.assertEqual(f("2023-05-08T13:56:00Z"), f("2023-05-08 13:56:00"))

    # search -----------------------------------------------------------
    def test_search_payload_and_text(self):
        self.post.return_value = _response(200, {"data": [{"content": "first"}, {"content": "second"}]})
        text = self.client.search("what tea?", "u1", 20)
        (url,), kwargs = self.post.call_args
        self.assertEqual(url, f"{URL}/v1/memory/search")
        self.assertEqual(kwargs["json"], {"query": "what tea?", "user_id": "u1", "top_k": 20})
        self.assertEqual(kwargs["timeout"], 120)
        self.assertEqual(text, "first\nsecond")

    def test_search_empty(self):
        self.post.return_value = _response(200, {"data": []})
        self.assertEqual(self.client.search("q", "u1", 5), "")

    def test_search_time_order_is_stated_first(self):
        body = {"data": [{"content": "older"}, {"content": "newer"}], "ordnung": "zeit"}
        self.post.return_value = _response(200, body)
        lines = self.client.search("q", "u1", 5).split("\n")
        self.assertEqual(lines[0], CachlyClient.TIME_ORDER_NOTE)
        self.assertEqual(lines[1:], ["older", "newer"])

    def test_search_time_order_without_records_stays_empty(self):
        self.post.return_value = _response(200, {"data": [], "ordnung": "zeit"})
        self.assertEqual(self.client.search("q", "u1", 5), "")

    def test_users_are_isolated(self):
        self.post.return_value = _response(200, {"data": []})
        self.client.search("q", "user-a", 5)
        sent = json.dumps(self.post.call_args.kwargs["json"])
        self.assertIn("user-a", sent)
        self.assertNotIn("user-b", sent)
        self.client.search("q", "user-b", 5)
        self.assertEqual(self.post.call_args.kwargs["json"]["user_id"], "user-b")

    # delete -----------------------------------------------------------
    def test_delete_route_and_payload(self):
        self.post.return_value = _response(200, {"deleted": True})
        self.client.delete("u1")
        (url,), kwargs = self.post.call_args
        self.assertEqual(url, f"{URL}/v1/memory/delete")
        self.assertEqual(kwargs["json"], {"user_id": "u1"})
        self.assertEqual(kwargs["timeout"], 120)

    def test_delete_5xx_is_retried(self):
        self.post.side_effect = [_response(503), _response(200, {"deleted": True})]
        self.client.delete("u1")
        self.assertEqual(self.post.call_count, 2)

    def test_delete_unknown_user_is_ok(self):
        self.post.return_value = _response(200, {"deleted": False})
        self.client.delete("nobody")

    def test_delete_error_raises(self):
        self.post.return_value = _response(500, {"error": "boom"})
        with self.assertRaises(requests.exceptions.HTTPError):
            self.client.delete("u1")

    # errors -----------------------------------------------------------
    def test_4xx_raises_without_retry(self):
        self.post.return_value = _response(401, {"error": "bad key"})
        with self.assertRaises(requests.exceptions.HTTPError):
            self.client.search("q", "u1", 5)
        self.assertEqual(self.post.call_count, 1)
        self.sleep.assert_not_called()

    def test_5xx_is_retried(self):
        self.post.side_effect = [_response(503), _response(502), _response(200, {"data": [{"content": "ok"}]})]
        self.assertEqual(self.client.search("q", "u1", 5), "ok")
        self.assertEqual(self.post.call_count, 3)
        self.assertEqual(self.sleep.call_count, 2)

    def test_connection_error_is_retried(self):
        msgs = [{"role": "user", "content": "x"}]
        ok = _response(200, {"success": True, "request_id": _request_id("u1", msgs)})
        self.post.side_effect = [requests.exceptions.ConnectionError("down"), ok]
        self.client.add(msgs, "u1")
        self.assertEqual(self.post.call_count, 2)
        self.assertEqual(self.sleep.call_count, 1)

    def test_persistent_5xx_gives_up(self):
        self.client._max_retries = 3
        self.post.return_value = _response(500)
        with self.assertRaises(requests.exceptions.HTTPError):
            self.client.search("q", "u1", 5)
        self.assertEqual(self.post.call_count, 3)


class TestCachlyLocomoSharedStore(unittest.TestCase):
    """LoCoMo: one shared store per conversation (ingest once, search once)."""

    META = {
        "session_date": "1:56 pm on 8 May, 2023", "conv_idx": 0, "session_key": "session_1",
        "speaker_a": "Caroline", "speaker_b": "Melanie",
        "speaker_a_user_id": "u_a", "speaker_b_user_id": "u_b",
    }
    SESSION = [{"speaker": "Caroline", "text": "Hi Mel!"}, {"speaker": "Melanie", "text": "Hey Caroline."}]

    def test_session_is_added_once_to_speaker_a(self):
        from scripts.locomo.locomo_ingestion import ingest_session

        client = Mock()
        ingest_session(client, self.SESSION, "cachly", dict(self.META))
        client.add.assert_called_once()
        msgs, user_id = client.add.call_args.args
        self.assertEqual(user_id, "u_a")
        self.assertEqual([m["content"] for m in msgs], ["Caroline: Hi Mel!", "Melanie: Hey Caroline."])

    def test_photo_description_is_kept_with_its_message(self):
        from scripts.locomo.locomo_ingestion import ingest_session

        session = [
            {"speaker": "Melanie", "text": "Our latest work!", "blip_caption": "a photo of a sunset with a palm tree"},
            {"speaker": "Caroline", "text": "Lovely."},
        ]
        client = Mock()
        ingest_session(client, session, "cachly", dict(self.META))
        msgs, _ = client.add.call_args.args
        self.assertEqual(
            [m["content"] for m in msgs],
            ["Melanie: Our latest work! [image: a photo of a sunset with a palm tree]", "Caroline: Lovely."],
        )

    def test_search_reads_one_store_and_answer_step_merges_it(self):
        from scripts.locomo.locomo_responses import _dedup_shared_context
        from scripts.locomo.locomo_search import search_query

        client = Mock()
        client.search.return_value = "Caroline: Hi Mel!"
        context = search_query(client, "who said hi?", dict(self.META), "cachly", top_k=20)[0]
        client.search.assert_called_once_with("who said hi?", "u_a", 20)
        merged = _dedup_shared_context(context)
        self.assertTrue(merged.startswith("Shared memories from conversation between Caroline and Melanie"))
        self.assertEqual(merged.count("Caroline: Hi Mel!"), 1)


class TestCachlyAnchorsAndChrono(unittest.TestCase):
    """0-USD: visible [Sxxx|Tyyyy|date] anchors and AML_SORT=chrono (no service, no LLM)."""

    def _client(self, **env):
        base = {"CACHLY_AML_URL": URL, "CACHLY_AML_KEY": "k"}
        base.update(env)
        patcher = patch.dict(os.environ, base, clear=True)
        patcher.start()
        self.addCleanup(patcher.stop)
        client = CachlyClient()
        client._session.post = Mock(side_effect=lambda *a, **kw: _response(
            200, {"success": True, "request_id": kw["json"]["request_id"]}))
        return client

    MSGS = [
        {"role": "user", "content": "I move to Lyon yesterday.", "chat_time": "2024-03-05T10:00:00+00:00"},
        {"role": "assistant", "content": "Welcome!", "chat_time": "2024-03-05T10:00:00+00:00"},
    ]

    def test_anchors_off_by_default_payload_unchanged(self):
        c = self._client()
        c.add([dict(m) for m in self.MSGS], "u", session_key="u_session_3")
        sent = c._session.post.call_args.kwargs["json"]["messages"]
        self.assertEqual(sent[0]["content"], "I move to Lyon yesterday.")

    def test_anchor_text_session_turn_day(self):
        c = self._client(CACHLY_ANCHORS="1")
        c.add([dict(m) for m in self.MSGS], "u", session_key="u_session_3")
        sent = c._session.post.call_args.kwargs["json"]["messages"]
        self.assertEqual(sent[0]["content"], "[S003|T0000|2024-03-05] I move to Lyon yesterday.")
        self.assertEqual(sent[1]["content"], "[S003|T0001|2024-03-05] Welcome!")

    def test_anchor_keeps_timestamp_so_service_still_dates_relative_words(self):
        # The service resolves "yesterday" from the message timestamp (gilt_ab). The anchor must
        # not replace it.
        c = self._client(CACHLY_ANCHORS="1")
        c.add([dict(m) for m in self.MSGS], "u", session_key="u_session_3")
        sent = c._session.post.call_args.kwargs["json"]["messages"]
        ms = int(datetime(2024, 3, 5, 10, tzinfo=timezone.utc).timestamp() * 1000)
        self.assertTrue(all(m["timestamp"] == ms for m in sent))

    def test_anchor_without_time_is_undated_and_warns(self):
        c = self._client(CACHLY_ANCHORS="1")
        with self.assertLogs("scripts.client_factory.cachly_client", level="WARNING") as logs:
            c.add([{"role": "user", "content": "hi"}], "u", session_key="u_session_0")
        sent = c._session.post.call_args.kwargs["json"]["messages"]
        self.assertEqual(sent[0]["content"], "[S000|T0000|undated] hi")
        self.assertNotIn("timestamp", sent[0])
        self.assertIn("write time", logs.output[0])

    def test_unparsable_time_warns_even_without_anchors(self):
        c = self._client()
        with self.assertLogs("scripts.client_factory.cachly_client", level="WARNING"):
            c.add([{"role": "user", "content": "hi", "chat_time": "sometime last spring"}], "u")

    def test_session_number_falls_back_to_a_counter_per_user(self):
        c = self._client(CACHLY_ANCHORS="1")
        c.add([{"role": "user", "content": "a", "chat_time": "2024-01-01"}], "u")
        c.add([{"role": "user", "content": "b", "chat_time": "2024-01-02"}], "u")
        c.add([{"role": "user", "content": "c", "chat_time": "2024-01-02"}], "other")
        contents = [call.kwargs["json"]["messages"][0]["content"] for call in c._session.post.call_args_list]
        self.assertEqual(contents, ["[S000|T0000|2024-01-01] a", "[S001|T0000|2024-01-02] b", "[S000|T0000|2024-01-02] c"])

    def test_anchor_request_id_differs_from_plain(self):
        plain, anchored = self._client(), self._client(CACHLY_ANCHORS="1")
        plain.add([dict(m) for m in self.MSGS], "u")
        anchored.add([dict(m) for m in self.MSGS], "u")
        self.assertNotEqual(plain._session.post.call_args.kwargs["json"]["request_id"],
                            anchored._session.post.call_args.kwargs["json"]["request_id"])

    def test_beam_passes_session_key_to_cachly(self):
        from scripts.utils.ingest_helpers import session_id_kwargs
        self.assertEqual(session_id_kwargs("cachly", "u_session_4"), {"session_key": "u_session_4"})

    # AML_SORT ----------------------------------------------------------
    def _search(self, client, data, ordnung=None):
        body = {"data": [{"content": t} for t in data]}
        if ordnung:
            body["ordnung"] = ordnung
        client._session.post = Mock(return_value=_response(200, body))
        return client.search("q", "u", 5).split("\n")

    A = "[S002|T0003|2024-03-06] second"
    B = "[S001|T0010|2024-03-05] first late turn"
    C = "[S001|T0002|2024-03-05] first early turn"

    def test_default_keeps_service_order(self):
        self.assertEqual(self._search(self._client(), [self.A, self.B, self.C]), [self.A, self.B, self.C])

    def test_chrono_sorts_by_session_then_turn_and_says_so(self):
        out = self._search(self._client(AML_SORT="chrono"), [self.A, self.B, self.C])
        self.assertEqual(out, [CachlyClient.TIME_ORDER_NOTE, self.C, self.B, self.A])

    def test_chrono_is_numeric_not_lexical(self):
        hi, lo = "[S010|T0001|2024-04-01] ten", "[S009|T0001|2024-03-31] nine"
        out = self._search(self._client(AML_SORT="chrono"), [hi, lo])
        self.assertEqual(out[1:], [lo, hi])

    def test_chrono_unanchored_records_go_last_in_service_order(self):
        out = self._search(self._client(AML_SORT="chrono"), ["plain 1", self.A, "plain 2", self.C])
        self.assertEqual(out[1:], [self.C, self.A, "plain 1", "plain 2"])

    def test_chrono_uses_first_anchor_of_a_multi_turn_chunk(self):
        chunk = "[session of 5 March 2024] Original dialogue: [S001|T0004|2024-03-05] x [S001|T0005|2024-03-05] y"
        out = self._search(self._client(AML_SORT="chrono"), [self.A, chunk])
        self.assertEqual(out[1:], [chunk, self.A])

    def test_chrono_empty_result_stays_empty(self):
        self.assertEqual(self._search(self._client(AML_SORT="chrono"), []), [""])

    def test_chrono_note_not_doubled_when_service_already_orders(self):
        out = self._search(self._client(AML_SORT="chrono"), [self.A, self.C], ordnung="zeit")
        self.assertEqual(out.count(CachlyClient.TIME_ORDER_NOTE), 1)

    def test_bad_sort_value_is_refused(self):
        with patch.dict(os.environ, {"CACHLY_AML_URL": URL, "CACHLY_AML_KEY": "k", "AML_SORT": "rank"}, clear=True):
            with self.assertRaisesRegex(ValueError, "AML_SORT"):
                CachlyClient()


class TestCachlyOrderingFanout(unittest.TestCase):
    """0-USD: AML_FANOUT=ordering searches an ordering question in parts (no service, no LLM)."""

    Q = ("Can you list the order in which I brought up different aspects of implementing the city "
         "autocomplete feature across our conversations, in order? Mention ONLY and ONLY five items.")
    TOPIC = "implementing city autocomplete feature"
    ON = {"CACHLY_ANCHORS": "1", "AML_SORT": "chrono", "AML_FANOUT": "ordering"}

    def _client(self, **env):
        base = {"CACHLY_AML_URL": URL, "CACHLY_AML_KEY": "k"}
        base.update(env)
        patcher = patch.dict(os.environ, base, clear=True)
        patcher.start()
        self.addCleanup(patcher.stop)
        return CachlyClient()

    @staticmethod
    def _service(answers, default=()):
        """post mock: answers maps query -> records; every call is recorded in .calls."""
        calls = []

        def post(url, json=None, timeout=None):
            calls.append((json["query"], json["top_k"]))
            return _response(200, {"data": list(answers.get(json["query"], default)), "ordnung": "zeit"})

        mock = Mock(side_effect=post)
        mock.calls = calls
        return mock

    @staticmethod
    def _rec(i, session=1):
        return {"id": f"aml:{i:02d}", "content": f"[S{session:03d}|T{i:04d}|2024-03-05] message {i}"}

    # configuration ----------------------------------------------------
    def test_default_is_off_and_one_plain_call(self):
        c = self._client()
        c._session.post = self._service({self.Q: [self._rec(1)]})
        c.search(self.Q, "u", 20)
        self.assertEqual(c._session.post.calls, [(self.Q, 20)])

    def test_bad_value_is_refused(self):
        with self.assertRaisesRegex(ValueError, "AML_FANOUT"):
            self._client(**{**self.ON, "AML_FANOUT": "all"})

    def test_needs_anchors_and_chrono_sort(self):
        for missing in ("CACHLY_ANCHORS", "AML_SORT"):
            env = {k: v for k, v in self.ON.items() if k != missing}
            with self.assertRaisesRegex(ValueError, "CACHLY_ANCHORS=1 and AML_SORT=chrono"):
                self._client(**env)

    # wording pattern and topic words ----------------------------------
    def test_ordering_intent(self):
        yes = [self.Q, "In what order did I mention the trips?", "Which came first, the move or the new job?",
               "List my plans chronologically.", "What was the sequence of events?"]
        no = ["What is my favourite tea?", "How many sessions did I book?", "Tell me about my order of tea."]
        self.assertTrue(all(CachlyClient.ordering_intent(q) for q in yes))
        self.assertFalse(any(CachlyClient.ordering_intent(q) for q in no))

    def test_topic_words_drop_filler_keep_content_in_order(self):
        self.assertEqual(CachlyClient.topic_words(self.Q.split(" across ")[0]), self.TOPIC)
        self.assertEqual(CachlyClient.topic_words("Mention ONLY and ONLY five items."), "")
        self.assertEqual(CachlyClient.topic_words("city"), "city")  # one content word is a topic

    def test_split_parts_only_from_an_enumeration_in_the_question(self):
        self.assertEqual(CachlyClient.split_parts(self.Q), [])
        q = ("List the order in which I brought up classifying triangles, including how I first "
             "approached understanding types, then moved on to calculating areas, comparing angles?")
        self.assertEqual(CachlyClient.split_parts(q),
                         ["approached understanding types", "moved calculating areas", "comparing angles"])

    # plan -------------------------------------------------------------
    def test_plan_question_plus_topic_splits_the_budget(self):
        plan = CachlyClient.plan_queries(self.Q, 20)
        self.assertEqual(plan, [(self.Q, 10), (self.TOPIC, 10)])

    def test_plan_budget_sums_to_top_k_and_remainder_goes_to_the_question(self):
        q = ("List the order in which I brought up triangles, including areas, then perimeter, "
             "then angles, then proofs?")
        plan = CachlyClient.plan_queries(q, 22)
        self.assertEqual(sum(k for _, k in plan), 22)
        self.assertEqual(plan[0][1], max(k for _, k in plan))

    def test_plan_none_for_plain_questions_and_tiny_budgets(self):
        self.assertIsNone(CachlyClient.plan_queries("What is my favourite tea?", 20))
        self.assertIsNone(CachlyClient.plan_queries(self.Q, 1))
        self.assertIsNone(CachlyClient.plan_queries("In what order? Mention ONLY five items.", 20))  # no topic words

    # search -----------------------------------------------------------
    def test_fanout_searches_question_and_topic_and_merges_in_chrono_order(self):
        c = self._client(**self.ON)
        c._session.post = self._service({
            self.Q: [self._rec(9), self._rec(2)],
            self.TOPIC: [self._rec(5), self._rec(2)],
        })
        out = c.search(self.Q, "u", 20).split("\n")
        self.assertEqual(c._session.post.calls[:2], [(self.Q, 10), (self.TOPIC, 10)])
        self.assertEqual(out[0], CachlyClient.TIME_ORDER_NOTE)
        self.assertEqual([t.split("] ")[1] for t in out[1:]], ["message 2", "message 5", "message 9"])

    def test_duplicates_are_dropped_by_id(self):
        c = self._client(**self.ON)
        c._session.post = self._service({self.Q: [self._rec(1)], self.TOPIC: [self._rec(1)]})
        out = c.search(self.Q, "u", 20).split("\n")
        self.assertEqual(len([t for t in out if t.endswith("message 1")]), 1)

    def test_room_left_by_overlap_is_filled_from_the_plain_question(self):
        c = self._client(**self.ON)
        full = [self._rec(i) for i in range(1, 21)]
        c._session.post = self._service({self.Q: full, self.TOPIC: full[:3]})
        # this service ignores top_k and returns 20 for Q; the merge still stops at 20
        out = c.search(self.Q, "u", 20).split("\n")
        self.assertEqual(len(out) - 1, 20)
        c2 = self._client(**self.ON)
        c2._session.post = self._service({self.Q: [self._rec(1)], self.TOPIC: [self._rec(1)]})
        c2.search(self.Q, "u", 20)
        self.assertEqual(c2._session.post.calls[-1], (self.Q, 20))  # top-up call

    def test_never_more_than_top_k_records(self):
        c = self._client(**self.ON)
        many = [self._rec(i) for i in range(1, 31)]
        c._session.post = self._service({}, default=many)
        out = c.search(self.Q, "u", 20).split("\n")
        self.assertLessEqual(len(out) - 1, 20)

    def test_plain_question_with_flag_on_is_one_plain_call(self):
        c = self._client(**self.ON)
        c._session.post = self._service({"What is my favourite tea?": [self._rec(1)]})
        c.search("What is my favourite tea?", "u", 20)
        self.assertEqual(c._session.post.calls, [("What is my favourite tea?", 20)])

    def test_no_hits_stays_empty(self):
        c = self._client(**self.ON)
        c._session.post = self._service({})
        self.assertEqual(c.search(self.Q, "u", 20), "")


if __name__ == "__main__":
    unittest.main()
