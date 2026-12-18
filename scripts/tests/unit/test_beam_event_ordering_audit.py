"""Offline tests for the BEAM event_ordering audit; tiny synthetic run, no service, no LLM."""

import json
import os
import tempfile
import unittest

from scripts.beam import beam_event_ordering_audit as audit

MSGS = {
    0: "I want to add a debounce delay of 300 ms to the city search box in my weather app.",
    2: "What happens when the API answers slower than the debounce delay in the search box?",
    4: "Please review how the autocomplete event listeners are removed to stop a memory leak.",
}


def _chat():
    # batch 0 holds ids 0..5; odd ids are assistant replies
    batch = []
    for i in range(6):
        batch.append({"id": i, "role": "user" if i % 2 == 0 else "assistant",
                      "content": MSGS.get(i, f"assistant reply number {i} about something else entirely here") +
                      (" ->-> 1,%d" % (i + 1) if i in MSGS else "")})
    return [batch]


def _question(text):
    return {"question": text, "source_chat_ids": [0, 2, 4], "total_mentions": 3,
            "rubric": ["debounce", "slow api", "listeners"]}


def _write_run(tmp, contexts_and_scores):
    """contexts_and_scores: list of (context, score, reason)."""
    questions = [_question(f"Order question {i}?") for i in range(len(contexts_and_scores))]
    conv = {"conversation_id": "1", "chat": _chat(),
            "probing_questions": repr({"event_ordering": questions})}  # BEAM stores a Python literal
    data = os.path.join(tmp, "beam.json")
    with open(data, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(conv) + "\n")
    run = os.path.join(tmp, "run")
    os.makedirs(run)
    searches, judged = [], []
    for i, (ctx, score, reason) in enumerate(contexts_and_scores):
        base = {"key": f"beam_x_1__q{i}", "conv_id": "1", "question_idx": i,
                "question": f"Order question {i}?", "dimension": "event_ordering"}
        searches.append({**base, "search_context": ctx})
        judged.append({**base, "nugget_score": score, "run_reasons": [reason]})
    with open(os.path.join(run, "x_beam_search_results.json"), "w", encoding="utf-8") as fh:
        json.dump({"beam_x_1": searches}, fh)
    with open(os.path.join(run, "x_beam_judged.json"), "w", encoding="utf-8") as fh:
        json.dump({"beam_x_1": judged}, fh)
    return data, run


class TestHelpers(unittest.TestCase):
    def test_words_drop_the_beam_marker(self):
        self.assertEqual(audit.words("Hello, World! ->-> 1,7"), ["hello", "world"])

    def test_evidence_ids_flatten_groups_and_drop_repeats(self):
        self.assertEqual(audit.evidence_ids([4, [6, 8], 4, 10]), [4, 6, 8, 10])

    def test_parse_reason(self):
        self.assertEqual(audit.parse_reason("tau_b=0.8000, coverage=0.60, score=0.4800"), (0.8, 0.6))
        self.assertEqual(audit.parse_reason("no number here"), (None, 0.0))

    def test_presence_is_a_share_of_five_grams(self):
        ctx = audit.shingles(audit.words(MSGS[0]))
        self.assertEqual(audit.presence(MSGS[0], ctx), 1.0)
        self.assertEqual(audit.presence(MSGS[2], ctx), 0.0)
        half = audit.shingles(audit.words(" ".join(MSGS[0].split()[:8])))
        self.assertTrue(0.2 < audit.presence(MSGS[0], half) < 0.8)


class TestAudit(unittest.TestCase):
    def _run(self, rows):
        with tempfile.TemporaryDirectory() as tmp:
            data, run = _write_run(tmp, rows)
            return audit.audit(data, run)

    def test_four_classes(self):
        in_order = " ".join(MSGS[i] for i in (0, 2, 4))
        reversed_ = " ".join(MSGS[i] for i in (4, 2, 0))
        missing_one = " ".join(MSGS[i] for i in (0, 4))
        res = self._run([
            (in_order, 1.0, "tau_b=1.0000, coverage=1.00, score=1.0000"),
            (reversed_, 0.4, "tau_b=-1.0000, coverage=1.00, score=0.4000"),
            (missing_one, 0.4, "tau_b=1.0000, coverage=0.67, score=0.4000"),
            (in_order, 0.5, "tau_b=0.5000, coverage=1.00, score=0.5000"),
        ])
        self.assertEqual([q["class"] for q in res["questions"]],
                         ["perfect", "order_gap", "retrieval_gap", "reader_gap"])
        s = res["summary"]
        self.assertEqual(s["questions"], 4)
        self.assertEqual(s["failed_questions"], 3)
        self.assertEqual(s["classes"], {"perfect": 1, "order_gap": 1, "retrieval_gap": 1, "reader_gap": 1})
        self.assertEqual(s["evidence_messages"], 12)
        self.assertEqual(s["evidence_messages_present"], 11)
        self.assertEqual(s["questions_with_all_evidence_present"], 3)
        self.assertEqual(s["questions_with_two_or_more_present"], 4)
        self.assertEqual(s["of_those_context_order_inverted"], 1)

    def test_a_missing_message_is_a_retrieval_gap_even_if_the_rest_is_in_order(self):
        res = self._run([(MSGS[0], 0.2, "tau_b=1.0000, coverage=0.33, score=0.2000")])
        self.assertEqual(res["questions"][0]["class"], "retrieval_gap")
        self.assertEqual(res["summary"]["evidence_messages_present"], 1)

    def test_loss_split_uses_the_judge_numbers(self):
        res = self._run([(MSGS[0], 0.25, "tau_b=0.5000, coverage=0.50, score=0.2500")])
        s = res["summary"]
        self.assertAlmostEqual(s["loss_total"], 0.75)
        self.assertAlmostEqual(s["loss_from_missing_events_in_answer"], 0.5)

    def test_report_names_the_gap(self):
        res = self._run([(MSGS[0], 0.2, "tau_b=1.0000, coverage=0.33, score=0.2000")])
        text = audit.format_report(res)
        self.assertIn("retrieval_gap 1/1 = 100.0 %", text)
        self.assertIn("ALL evidence present: 0/1", text)

    def test_unknown_question_is_an_error_not_a_silent_skip(self):
        with tempfile.TemporaryDirectory() as tmp:
            data, run = _write_run(tmp, [(MSGS[0], 0.2, "tau_b=1.0000, coverage=0.33, score=0.2000")])
            path = os.path.join(run, "x_beam_search_results.json")
            with open(path, encoding="utf-8") as fh:
                doc = json.load(fh)
            doc["beam_x_1"][0]["question"] = "A question the data file does not have?"
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(doc, fh)
            with self.assertRaises(KeyError):
                audit.audit(data, run)

    def test_missing_run_file_is_an_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            data, run = _write_run(tmp, [(MSGS[0], 0.2, "tau_b=1.0000, coverage=0.33, score=0.2000")])
            os.remove(os.path.join(run, "x_beam_judged.json"))
            with self.assertRaises(FileNotFoundError):
                audit.audit(data, run)


if __name__ == "__main__":
    unittest.main()
