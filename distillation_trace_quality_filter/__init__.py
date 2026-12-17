"""Distillation Trace Quality Filter: verification, coherence, and deduplication for CoT datasets."""
from .core import (
    FilterPolicy,
    FilterReport,
    TeacherTrace,
    TraceEvaluation,
    TraceFilterError,
    filter_distillation_traces,
    score_teacher_trace,
    verify_answer_match,
)

__version__ = "0.1.0"
__all__ = [
    "FilterPolicy",
    "FilterReport",
    "TeacherTrace",
    "TraceEvaluation",
    "TraceFilterError",
    "filter_distillation_traces",
    "score_teacher_trace",
    "verify_answer_match",
]
