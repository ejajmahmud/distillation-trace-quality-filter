"""Unit tests for distillation_trace_quality_filter."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from distillation_trace_quality_filter import (
    FilterPolicy,
    TeacherTrace,
    TraceFilterError,
    filter_distillation_traces,
    score_teacher_trace,
    verify_answer_match,
)
from distillation_trace_quality_filter.cli import main


class TestDistillationTraceQualityFilter(unittest.TestCase):
    def test_verify_answer_match_numeric_and_string(self) -> None:
        self.assertTrue(verify_answer_match("42.000", "42"))
        self.assertTrue(verify_answer_match("  Paris. ", "paris"))
        self.assertFalse(verify_answer_match("41", "42"))

    def test_wrong_answer_rejected(self) -> None:
        tr = TeacherTrace("p1", "t1", "First add 2 + 2 = 5.", "5", "4")
        ev = score_teacher_trace(tr)
        self.assertEqual(ev.decision, "reject")
        self.assertEqual(ev.reason, "answer_mismatch")

    def test_high_quality_trace_accepted(self) -> None:
        tr = TeacherTrace(
            "p1",
            "t1",
            "<think>First compute 6 * 7 = 42. Next verify 42 / 6 = 7. Therefore the answer is 42.</think>",
            "42",
            "42",
        )
        ev = score_teacher_trace(tr, FilterPolicy(require_think_tags=True))
        self.assertEqual(ev.decision, "accept")
        self.assertGreater(ev.composite_score, 0.75)

    def test_bloated_hesitation_trace_scores_lower_than_concise(self) -> None:
        concise = TeacherTrace(
            "p1",
            "t-concise",
            "First compute 3 * 9 = 27. Next add 3 to reach 30. Therefore the value is 30.",
            "30",
            "30",
        )
        bloated = TeacherTrace(
            "p1",
            "t-bloated",
            "Wait actually hold on hmm. Wait actually hold on hmm. I was wrong earlier. "
            + "Wait actually 3 * 9 is 27 and 27 + 3 is 30. " * 4,
            "30",
            "30",
        )
        ev_c = score_teacher_trace(concise)
        ev_b = score_teacher_trace(bloated)
        self.assertGreater(ev_c.composite_score, ev_b.composite_score)

    def test_near_duplicate_deduplication(self) -> None:
        t1 = TeacherTrace("p1", "a", "First compute 10 + 5 = 15. Therefore final answer is 15.", "15", "15")
        t2 = TeacherTrace("p1", "b", "First compute 10 + 5 = 15. Thus final answer is 15.", "15", "15")
        rep = filter_distillation_traces([t1, t2], FilterPolicy(min_quality_score=0.5, dedup_similarity_threshold=0.65))
        self.assertEqual(len(rep.accepted), 1)
        self.assertEqual(rep.duplicates_removed, 1)

    def test_invalid_inputs_raise_error(self) -> None:
        with self.assertRaises(TraceFilterError):
            filter_distillation_traces([])
        with self.assertRaises(TraceFilterError):
            filter_distillation_traces(
                [TeacherTrace("p1", "dup", "ok", "1", "1"), TeacherTrace("p1", "dup", "ok", "1", "1")]
            )

    def test_cli_demo_and_input(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            self.assertEqual(main(["--demo", "--json"]), 0)
        out = json.loads(buf.getvalue())
        self.assertEqual(len(out["accepted"]), 1)

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "traces.json"
            p.write_text(
                json.dumps({
                    "traces": [
                        {
                            "prompt_id": "q1",
                            "trace_id": "ok1",
                            "reasoning_text": "First multiply 5 * 5 = 25. Next subtract 5 = 20. Therefore 20.",
                            "predicted_answer": "20",
                            "reference_answer": "20",
                        }
                    ]
                }),
                encoding="utf-8",
            )
            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                self.assertEqual(main(["--input", str(p), "--json"]), 0)
            self.assertEqual(len(json.loads(buf2.getvalue())["accepted"]), 1)


if __name__ == "__main__":
    unittest.main()
