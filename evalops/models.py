from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import List, Dict, Any, Optional
import uuid

# Run status values.
#   unscored          - generation finished, judge not run yet
#   ok                - generated AND judged successfully (only these count as evaluated)
#   generation_error  - Ollama call failed (timeout / connection / HTTP error)
#   judge_error       - model answered, but the judge failed or returned invalid output
STATUS_UNSCORED = "unscored"
STATUS_OK = "ok"
STATUS_GENERATION_ERROR = "generation_error"
STATUS_JUDGE_ERROR = "judge_error"


@dataclass
class EvalTask:
    """
    Represents a Golden Dataset task.

    Optional ground-truth fields:
      checks           - deterministic checks, e.g. {"type": "contains_all", "values": ["paris"]}
      expects_refusal  - True if the correct behaviour is to refuse / say the subject does not
                         exist (hallucination traps), False if the model should answer,
                         None if unlabeled.
    """
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    name: str = field(default="")
    input_prompt: str = field(default="")
    expected_output: str = field(default="")
    tags: List[str] = field(default_factory=list)
    created_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    checks: List[Dict[str, Any]] = field(default_factory=list)
    expects_refusal: Optional[bool] = None
    # "judge+checks" (default): judge score >= threshold AND all checks pass.
    # "checks": the task requirement is fully objective, so the deterministic checks decide;
    #           the judge score is still recorded but does not gate pass/fail.
    verdict: str = "judge+checks"

    def to_dict(self) -> Dict[str, Any]:
        """Convert EvalTask instance to a dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EvalTask":
        """Create an EvalTask instance from a dictionary."""
        expects = data.get("expects_refusal")
        return cls(
            id=data.get("id") or str(uuid.uuid4()),
            name=data.get("name", ""),
            input_prompt=data.get("input_prompt", ""),
            expected_output=data.get("expected_output", ""),
            tags=data.get("tags") or [],
            created_at=data.get("created_at") or datetime.utcnow().isoformat(),
            checks=data.get("checks") or [],
            expects_refusal=None if expects is None else bool(expects),
            verdict=data.get("verdict") or "judge+checks",
        )


@dataclass
class EvalRun:
    """
    Represents the output and performance metrics of a single task evaluated on a model.
    """
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    task_id: str = field(default="")
    model: str = field(default="")
    output: str = field(default="")
    score: float = field(default=0.0)
    latency_ms: float = field(default=0.0)
    tokens_used: int = field(default=0)
    run_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    run_id: str = field(default_factory=lambda: str(uuid.uuid4()))  # batch UUID
    # --- evaluation integrity fields ---
    status: str = field(default=STATUS_OK)
    error: str = field(default="")
    error_kind: str = field(default="")          # timeout | connection | rate_limit | http | judge_invalid ...
    prompt_version: str = field(default="")
    judge_model: str = field(default="")
    judge: Dict[str, Any] = field(default_factory=dict)       # reason, hallucination, correctness, relevance, completeness
    checks: List[Dict[str, Any]] = field(default_factory=list)  # deterministic check results
    task_hash: str = field(default="")           # fingerprint of prompt+expected+checks
    is_baseline: bool = field(default=False)

    def checks_passed(self) -> bool:
        """True when every deterministic check passed (vacuously True if there are none)."""
        return all(bool(c.get("passed")) for c in self.checks)

    def is_evaluated(self) -> bool:
        """A run is evaluated only if it was generated and judged without infrastructure errors."""
        return self.status == STATUS_OK

    def passed(self, threshold: float) -> bool:
        """Final verdict: valid evaluation, judge score >= threshold (unless the task is checks-only) and all checks passed."""
        judge_gates = self.judge.get("gating") is not False
        judge_ok = (self.score >= threshold) if judge_gates else True
        return self.is_evaluated() and judge_ok and self.checks_passed()

    def to_dict(self) -> Dict[str, Any]:
        """Convert EvalRun instance to a dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EvalRun":
        """Create an EvalRun instance from a dictionary."""
        return cls(
            id=data.get("id") or str(uuid.uuid4()),
            task_id=data.get("task_id", ""),
            model=data.get("model", ""),
            output=data.get("output", ""),
            score=float(data.get("score", 0.0)),
            latency_ms=float(data.get("latency_ms", 0.0)),
            tokens_used=int(data.get("tokens_used", 0)),
            run_at=data.get("run_at") or datetime.utcnow().isoformat(),
            run_id=data.get("run_id") or str(uuid.uuid4()),
            status=data.get("status") or STATUS_OK,
            error=data.get("error") or "",
            error_kind=data.get("error_kind") or "",
            prompt_version=data.get("prompt_version") or "",
            judge_model=data.get("judge_model") or "",
            judge=data.get("judge") or {},
            checks=data.get("checks") or [],
            task_hash=data.get("task_hash") or "",
            is_baseline=bool(data.get("is_baseline", False)),
        )


@dataclass
class Regression:
    """
    Tracks performance regression between a baseline evaluation and a candidate run.
    """
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    run_id: str = field(default="")
    task_id: str = field(default="")
    baseline_score: float = field(default=0.0)
    current_score: float = field(default=0.0)
    delta: float = field(default=0.0)
    is_regression: bool = field(default=False)
    detected_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    baseline_run_id: str = field(default="")
    reason: str = field(default="")

    def to_dict(self) -> Dict[str, Any]:
        """Convert Regression instance to a dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Regression":
        """Create a Regression instance from a dictionary."""
        return cls(
            id=data.get("id") or str(uuid.uuid4()),
            run_id=data.get("run_id", ""),
            task_id=data.get("task_id", ""),
            baseline_score=float(data.get("baseline_score", 0.0)),
            current_score=float(data.get("current_score", 0.0)),
            delta=float(data.get("delta", 0.0)),
            is_regression=bool(data.get("is_regression", False)),
            detected_at=data.get("detected_at") or datetime.utcnow().isoformat(),
            baseline_run_id=data.get("baseline_run_id") or "",
            reason=data.get("reason") or "",
        )


@dataclass
class HumanFeedback:
    """
    Captures human feedback rating and notes for audit/manual review.
    """
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    run_id: str = field(default="")
    task_id: str = field(default="")
    rating: int = field(default=5)  # Rating between 1 and 5
    notes: str = field(default="")
    submitted_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())

    def to_dict(self) -> Dict[str, Any]:
        """Convert HumanFeedback instance to a dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "HumanFeedback":
        """Create a HumanFeedback instance from a dictionary."""
        return cls(
            id=data.get("id") or str(uuid.uuid4()),
            run_id=data.get("run_id", ""),
            task_id=data.get("task_id", ""),
            rating=int(data.get("rating", 5)),
            notes=data.get("notes", ""),
            submitted_at=data.get("submitted_at") or datetime.utcnow().isoformat()
        )
