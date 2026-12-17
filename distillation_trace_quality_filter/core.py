"""Scores, verifies, and deduplicates teacher-model reasoning traces for RL/SFT distillation."""
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple


WORD_RE = re.compile(r"[A-Za-z0-9_.+-]+")
FILLER_RE = re.compile(
    r"\b(?:wait|actually|hold on|let me check again|on second thought|hmm+|umm+)\b",
    re.I,
)
CONTRADICTION_RE = re.compile(
    r"\b(?:i was wrong earlier|contradicts my previous|no wait that makes no sense)\b",
    re.I,
)
STEP_CONNECTOR_RE = re.compile(
    r"\b(?:first|next|then|therefore|thus|hence|since|because|so|step\s*\d+)\b",
    re.I,
)


class TraceFilterError(ValueError):
    """Raised when teacher trace records or filter policy values are invalid."""


@dataclass(frozen=True)
class TeacherTrace:
    """Single teacher-generated reasoning trace with extracted and reference answers."""

    prompt_id: str
    trace_id: str
    reasoning_text: str
    predicted_answer: str
    reference_answer: str
    numeric_tolerance: float = 1e-6


@dataclass(frozen=True)
class FilterPolicy:
    """Thresholds and ranking parameters for distillation trace filtering."""

    min_quality_score: float = 0.65
    require_think_tags: bool = False
    ideal_min_tokens: int = 10
    ideal_max_tokens: int = 350
    dedup_similarity_threshold: float = 0.65
    max_traces_per_prompt: int = 3


@dataclass(frozen=True)
class TraceEvaluation:
    """Detailed quality assessment of a single teacher trace."""

    prompt_id: str
    trace_id: str
    answer_verified: bool
    format_valid: bool
    coherence_score: float
    efficiency_score: float
    composite_score: float
    token_count: int
    decision: str
    reason: str


@dataclass(frozen=True)
class FilterReport:
    """Summary of accepted and rejected teacher traces after verification and deduplication."""

    total_traces: int
    accepted: Tuple[TraceEvaluation, ...]
    rejected: Tuple[TraceEvaluation, ...]
    acceptance_rate: float
    duplicates_removed: int


def _normalize_answer(ans: str) -> str:
    return re.sub(r"\s+", " ", ans.strip().lower()).rstrip(".")


def verify_answer_match(predicted: str, reference: str, tol: float = 1e-6) -> bool:
    """Verify answer equivalence via normalized string match or numeric tolerance."""
    p_norm = _normalize_answer(predicted)
    r_norm = _normalize_answer(reference)
    if not p_norm or not r_norm:
        return False
    if p_norm == r_norm:
        return True
    try:
        return abs(float(p_norm.replace(",", "")) - float(r_norm.replace(",", ""))) <= tol
    except ValueError:
        return False


def _validate_think_tags(text: str) -> bool:
    open_cnt = text.count("<think>")
    close_cnt = text.count("</think>")
    if open_cnt == 0 and close_cnt == 0:
        return True
    if open_cnt != 1 or close_cnt != 1:
        return False
    return text.index("<think>") < text.index("</think>")


def _shingles(text: str, k: int = 2) -> Set[Tuple[str, ...]]:
    toks = [w.lower() for w in WORD_RE.findall(text)]
    if len(toks) < k:
        return {tuple(toks)} if toks else set()
    return {tuple(toks[i : i + k]) for i in range(len(toks) - k + 1)}


def _jaccard(sa: Set[Tuple[str, ...]], sb: Set[Tuple[str, ...]]) -> float:
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def score_teacher_trace(trace: TeacherTrace, policy: Optional[FilterPolicy] = None) -> TraceEvaluation:
    """Compute verification, coherence, and token-efficiency scores for one trace."""
    cfg = policy or FilterPolicy()
    if not trace.prompt_id.strip() or not trace.trace_id.strip():
        raise TraceFilterError("prompt_id and trace_id must be non-empty.")

    verified = verify_answer_match(trace.predicted_answer, trace.reference_answer, trace.numeric_tolerance)
    tags_balanced = _validate_think_tags(trace.reasoning_text)
    has_think = ("<think>" in trace.reasoning_text) and ("</think>" in trace.reasoning_text)
    format_valid = tags_balanced and (has_think if cfg.require_think_tags else True)

    tokens = [w.lower() for w in WORD_RE.findall(trace.reasoning_text)]
    tok_count = len(tokens)

    if not verified:
        return TraceEvaluation(
            prompt_id=trace.prompt_id,
            trace_id=trace.trace_id,
            answer_verified=False,
            format_valid=format_valid,
            coherence_score=0.0,
            efficiency_score=0.0,
            composite_score=0.0,
            token_count=tok_count,
            decision="reject",
            reason="answer_mismatch",
        )

    if not format_valid or tok_count == 0:
        return TraceEvaluation(
            prompt_id=trace.prompt_id,
            trace_id=trace.trace_id,
            answer_verified=True,
            format_valid=False,
            coherence_score=0.0,
            efficiency_score=0.0,
            composite_score=0.0,
            token_count=tok_count,
            decision="reject",
            reason="invalid_format_or_empty",
        )

    connectors = len(STEP_CONNECTOR_RE.findall(trace.reasoning_text))
    contradictions = len(CONTRADICTION_RE.findall(trace.reasoning_text))
    filler_hits = len(FILLER_RE.findall(trace.reasoning_text))

    coherence = min(1.0, 0.55 + 0.12 * min(4, connectors)) - 0.25 * contradictions - 0.05 * filler_hits
    coherence = max(0.0, min(1.0, coherence))

    unique_ratio = len(set(tokens)) / tok_count
    if tok_count < cfg.ideal_min_tokens:
        length_factor = tok_count / max(1, cfg.ideal_min_tokens)
    elif tok_count <= cfg.ideal_max_tokens:
        length_factor = 1.0
    else:
        excess = (tok_count - cfg.ideal_max_tokens) / max(1, cfg.ideal_max_tokens)
        length_factor = max(0.2, 1.0 - 0.5 * excess)

    filler_penalty = min(0.4, 0.06 * filler_hits)
    efficiency = max(0.0, min(1.0, (0.55 * unique_ratio + 0.45 * length_factor) - filler_penalty))

    composite = 0.40 * 1.0 + 0.35 * coherence + 0.25 * efficiency
    passed = composite >= cfg.min_quality_score
    return TraceEvaluation(
        prompt_id=trace.prompt_id,
        trace_id=trace.trace_id,
        answer_verified=True,
        format_valid=True,
        coherence_score=round(coherence, 4),
        efficiency_score=round(efficiency, 4),
        composite_score=round(composite, 4),
        token_count=tok_count,
        decision="accept" if passed else "reject",
        reason="passed_quality_gate" if passed else "below_min_quality_score",
    )


def filter_distillation_traces(
    traces: Sequence[TeacherTrace],
    policy: Optional[FilterPolicy] = None,
) -> FilterReport:
    """Verify, score, deduplicate, and select top-K distillation traces per prompt."""
    cfg = policy or FilterPolicy()
    if not traces:
        raise TraceFilterError("traces sequence must be non-empty.")
    if not (0.0 <= cfg.min_quality_score <= 1.0):
        raise TraceFilterError("min_quality_score must be in [0, 1].")
    if cfg.max_traces_per_prompt <= 0:
        raise TraceFilterError("max_traces_per_prompt must be positive.")

    trace_map: Dict[Tuple[str, str], TeacherTrace] = {}
    candidates_by_prompt: Dict[str, List[TraceEvaluation]] = {}
    rejected: List[TraceEvaluation] = []

    for tr in traces:
        key = (tr.prompt_id, tr.trace_id)
        if key in trace_map:
            raise TraceFilterError(f"Duplicate (prompt_id, trace_id): {key}")
        trace_map[key] = tr
        ev = score_teacher_trace(tr, cfg)
        if ev.decision == "accept":
            candidates_by_prompt.setdefault(tr.prompt_id, []).append(ev)
        else:
            rejected.append(ev)

    accepted: List[TraceEvaluation] = []
    dups_removed = 0

    for prompt_id in sorted(candidates_by_prompt.keys()):
        pool = sorted(
            candidates_by_prompt[prompt_id],
            key=lambda e: (-e.composite_score, e.token_count, e.trace_id),
        )
        kept_shingles: List[Set[Tuple[str, ...]]] = []
        kept_count = 0
        for ev in pool:
            sh = _shingles(trace_map[(ev.prompt_id, ev.trace_id)].reasoning_text)
            if any(_jaccard(sh, prev) >= cfg.dedup_similarity_threshold for prev in kept_shingles):
                dups_removed += 1
                rejected.append(
                    TraceEvaluation(
                        prompt_id=ev.prompt_id,
                        trace_id=ev.trace_id,
                        answer_verified=ev.answer_verified,
                        format_valid=ev.format_valid,
                        coherence_score=ev.coherence_score,
                        efficiency_score=ev.efficiency_score,
                        composite_score=ev.composite_score,
                        token_count=ev.token_count,
                        decision="reject",
                        reason="near_duplicate_trace",
                    )
                )
                continue
            if kept_count >= cfg.max_traces_per_prompt:
                rejected.append(
                    TraceEvaluation(
                        prompt_id=ev.prompt_id,
                        trace_id=ev.trace_id,
                        answer_verified=ev.answer_verified,
                        format_valid=ev.format_valid,
                        coherence_score=ev.coherence_score,
                        efficiency_score=ev.efficiency_score,
                        composite_score=ev.composite_score,
                        token_count=ev.token_count,
                        decision="reject",
                        reason="exceeded_max_per_prompt",
                    )
                )
                continue
            kept_shingles.append(sh)
            accepted.append(ev)
            kept_count += 1

    rate = len(accepted) / len(traces)
    return FilterReport(
        total_traces=len(traces),
        accepted=tuple(accepted),
        rejected=tuple(rejected),
        acceptance_rate=round(rate, 4),
        duplicates_removed=dups_removed,
    )
