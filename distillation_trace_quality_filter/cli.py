"""CLI entrypoint for distillation-trace-quality-filter."""
import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import List, Optional

from .core import FilterPolicy, TeacherTrace, TraceFilterError, filter_distillation_traces


def _demo_traces() -> List[dict]:
    return [
        {
            "prompt_id": "math-1",
            "trace_id": "t-good",
            "reasoning_text": "<think>First factor 24 = 4 * 6. Next divide by 2 to obtain 12. Therefore the answer is 12.</think>",
            "predicted_answer": "12",
            "reference_answer": "12",
        },
        {
            "prompt_id": "math-1",
            "trace_id": "t-dup",
            "reasoning_text": "<think>First factor 24 = 4 * 6. Next divide by 2 to obtain 12. Thus the answer is 12.</think>",
            "predicted_answer": "12",
            "reference_answer": "12",
        },
        {
            "prompt_id": "math-1",
            "trace_id": "t-wrong",
            "reasoning_text": "<think>Multiply 24 by 2 to get 48.</think>",
            "predicted_answer": "48",
            "reference_answer": "12",
        },
    ]


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="distillation-trace-quality-filter",
        description="Filter teacher reasoning traces for RL/SFT distillation.",
    )
    parser.add_argument("--demo", action="store_true", help="Run built-in teacher-trace filter demo.")
    parser.add_argument("--input", type=str, help="Path to JSON file containing traces and optional policy.")
    parser.add_argument("--min-score", type=float, default=0.65, help="Minimum composite score.")
    parser.add_argument("--max-per-prompt", type=int, default=3, help="Maximum accepted traces per prompt.")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON report.")
    args = parser.parse_args(argv)

    if not args.demo and not args.input:
        parser.error("Provide --demo or --input <path>.")

    if args.input:
        payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
        raw_traces = payload["traces"]
        pol_raw = dict(payload.get("policy", {}))
    else:
        raw_traces = _demo_traces()
        pol_raw = {}

    pol_raw.setdefault("min_quality_score", args.min_score)
    pol_raw.setdefault("max_traces_per_prompt", args.max_per_prompt)

    try:
        traces = [TeacherTrace(**t) for t in raw_traces]
        report = filter_distillation_traces(traces, FilterPolicy(**pol_raw))
    except (TraceFilterError, KeyError, TypeError) as exc:
        print(f"Trace filter error: {exc}")
        return 2

    if args.as_json:
        print(json.dumps(asdict(report), indent=2))
    else:
        print(
            f"Total={report.total_traces} | Accepted={len(report.accepted)} "
            f"| Rejected={len(report.rejected)} | DupsRemoved={report.duplicates_removed}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
