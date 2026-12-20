from datetime import datetime
from typing import List, Dict, Any, Optional
import math

from evalops.models import EvalRun, EvalTask, STATUS_OK, STATUS_GENERATION_ERROR, STATUS_JUDGE_ERROR
from evalops.storage import SQLiteStorage
from evalops.scorer import is_refusal
from evalops.utils import percentile


def _ratio(num: float, den: float) -> Optional[float]:
    """num/den, or None when the denominator is zero (undefined, not 0)."""
    return (num / den) if den else None


def summarize_runs(runs: List[EvalRun], threshold: float, regressions_count: int = 0) -> Dict[str, Any]:
    """
    Single source of truth for batch metrics (used by reports, API, dashboard and CLI).

    Definitions
      total_tasks   all runs in the batch
      evaluated     runs generated AND judged successfully (status "ok")
      errors        generation_errors + judge_errors (infrastructure problems, NOT quality failures)
      passed        evaluated runs with judge score >= threshold and all deterministic checks passed
      failed        evaluated - passed
      pass_rate     passed / evaluated            (None if nothing was evaluated)
      avg_score     mean judge score over evaluated runs
      latency       computed only over runs whose generation succeeded (failed requests have no valid latency)
      p50/p95       linear-interpolated percentiles
      run_valid     True only if there were no errors, i.e. the numbers describe the whole dataset
    """
    total = len(runs)
    evaluated = [r for r in runs if r.status == STATUS_OK]
    gen_errors = sum(1 for r in runs if r.status == STATUS_GENERATION_ERROR)
    judge_errors = sum(1 for r in runs if r.status == STATUS_JUDGE_ERROR)
    generated = [r for r in runs if r.status != STATUS_GENERATION_ERROR]  # generation succeeded
    passed = sum(1 for r in evaluated if r.passed(threshold))
    lat = [r.latency_ms for r in generated]
    judged = [r for r in evaluated if r.judge]
    flagged = sum(1 for r in judged if r.judge.get("hallucination"))

    def avg_sub(name: str) -> Optional[float]:
        vals = [r.judge[name] for r in judged if isinstance(r.judge.get(name), (int, float))]
        return (sum(vals) / len(vals)) if vals else None

    return {
        "total_tasks": total,
        "evaluated": len(evaluated),
        "passed": passed,
        "failed": len(evaluated) - passed,
        "errors": gen_errors + judge_errors,
        "generation_errors": gen_errors,
        "judge_errors": judge_errors,
        "unscored": sum(1 for r in runs if r.status == "unscored"),
        "pass_rate": _ratio(passed, len(evaluated)),
        "avg_score": _ratio(sum(r.score for r in evaluated), len(evaluated)) or 0.0,
        "avg_correctness": avg_sub("correctness"),
        "avg_relevance": avg_sub("relevance"),
        "avg_completeness": avg_sub("completeness"),
        "hallucination_flag_rate": _ratio(flagged, len(judged)),
        "checks_pass_rate": _ratio(
            sum(1 for r in evaluated if r.checks and r.checks_passed()),
            sum(1 for r in evaluated if r.checks)),
        "avg_latency_ms": (sum(lat) / len(lat)) if lat else 0.0,
        "p50_latency_ms": percentile(lat, 50),
        "p95_latency_ms": percentile(lat, 95),
        "total_tokens": sum(r.tokens_used for r in runs),
        "avg_tokens": (sum(r.tokens_used for r in generated) / len(generated)) if generated else 0.0,
        "regressions": regressions_count,
        "regressions_count": regressions_count,
        "pass_threshold": threshold,
        "run_valid": total > 0 and gen_errors + judge_errors == 0,
    }


def classification_metrics(runs: List[EvalRun], tasks: List[EvalTask]) -> Optional[Dict[str, Any]]:
    """
    Precision / recall / F1 / accuracy for REFUSAL behaviour, only where ground truth exists.

    Ground truth: task.expects_refusal (True for hallucination traps, False for answerable tasks).
    Prediction : scorer.is_refusal(output)  (deterministic phrase detection).
    Positive class = "should refuse". Tasks with expects_refusal None, and runs whose generation
    failed, are excluded. Returns None when there is no labelled data (nothing is invented).
    """
    labels = {t.id: t.expects_refusal for t in tasks if t.expects_refusal is not None}
    tp = fp = fn = tn = 0
    for r in runs:
        if r.task_id not in labels or r.status == STATUS_GENERATION_ERROR:
            continue
        truth, pred = labels[r.task_id], is_refusal(r.output)
        if truth and pred: tp += 1
        elif not truth and pred: fp += 1
        elif truth and not pred: fn += 1
        else: tn += 1
    n = tp + fp + fn + tn
    if n == 0:
        return None
    precision, recall = _ratio(tp, tp + fp), _ratio(tp, tp + fn)
    f1 = _ratio(2 * precision * recall, precision + recall) if precision is not None and recall is not None else None
    return {
        "task": "refusal_detection", "n": n, "positives": tp + fn,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": precision, "recall": recall, "f1": f1, "accuracy": _ratio(tp + tn, n),
    }

class MetricsCollector:
    """
    Collects, aggregates, and reports metrics such as latency, token usage,
    estimated costs, score history, and overall pass rate.
    """

    COST_PER_1K_TOKENS = 0.0015  # Structured default rate (e.g., $0.0015 / 1K tokens)

    def __init__(self, storage: Optional[SQLiteStorage] = None):
        self.storage = storage or SQLiteStorage()
        # In-memory dictionary for active/live latency tracking
        self.latencies: Dict[str, List[float]] = {}

    def record_latency(self, run: EvalRun) -> None:
        """
        Record generation latency for a task in-memory.
        """
        if run.task_id not in self.latencies:
            self.latencies[run.task_id] = []
        self.latencies[run.task_id].append(run.latency_ms)

    def avg_latency(self, task_id: Optional[str] = None) -> float:
        """
        Compute average latency across all tasks or for a specific task.
        """
        if task_id:
            task_lats = self.latencies.get(task_id, [])
            if not task_lats:
                return 0.0
            return sum(task_lats) / len(task_lats)
        else:
            all_lats = []
            for lats in self.latencies.values():
                all_lats.extend(lats)
            if not all_lats:
                return 0.0
            return sum(all_lats) / len(all_lats)

    def p95_latency(self, task_id: Optional[str] = None) -> float:
        """Compute 95th percentile latency (linear interpolation) across all tasks or one task."""
        return self._percentile(95, task_id)

    def p50_latency(self, task_id: Optional[str] = None) -> float:
        """Compute median latency across all tasks or one task."""
        return self._percentile(50, task_id)

    def _percentile(self, pct: float, task_id: Optional[str]) -> float:
        if task_id:
            values = self.latencies.get(task_id, [])
        else:
            values = [v for lats in self.latencies.values() for v in lats]
        return percentile(values, pct)

    def latency_trend(self, task_id: str, last_n: int = 10) -> List[float]:
        """
        Retrieve latency values for the last N runs of a specific task.
        """
        task_lats = self.latencies.get(task_id, [])
        return task_lats[-last_n:]

    def total_tokens(self, run_id: str) -> int:
        """
        Sum all tokens used across tasks within a specific batch run.
        """
        runs = self.storage.get_runs(run_id=run_id)
        return sum(run.tokens_used for run in runs)

    def avg_tokens(self, task_id: Optional[str] = None) -> float:
        """
        Compute average tokens consumed for a task or across all runs.
        """
        if task_id:
            runs = self.storage.get_runs(task_id=task_id)
        else:
            runs = self.storage.get_runs()
        
        if not runs:
            return 0.0
        return sum(run.tokens_used for run in runs) / len(runs)

    def estimate_cost(self, tokens: int) -> float:
        """
        Estimate API/inference cost for the specified token count.
        """
        return (tokens / 1000.0) * self.COST_PER_1K_TOKENS

    def run_cost_report(self, run_id: str) -> Dict[str, Any]:
        """
        Generate token usage and cost analysis for a run.
        """
        runs = self.storage.get_runs(run_id=run_id)
        tokens = sum(run.tokens_used for run in runs)
        cost = self.estimate_cost(tokens)
        model = runs[0].model if runs else "unknown"
        return {
            "total_tokens": tokens,
            "estimated_cost": cost,
            "model": model
        }

    def score_history(self, task_id: str, last_n: int = 20) -> List[float]:
        """
        Retrieve evaluation scores from database for the last N runs of a specific task.
        """
        runs = self.storage.get_runs(task_id=task_id)
        # Sort runs by execution time descending
        sorted_runs = sorted(runs, key=lambda r: r.run_at, reverse=True)
        # Take last N (most recent), but output chronologically
        recent_runs = sorted_runs[:last_n]
        recent_runs.reverse()
        return [run.score for run in recent_runs]

    def overall_pass_rate(self, run_id: str, threshold: Optional[float] = None) -> float:
        """
        Fraction of EVALUATED tasks in a run that passed (see summarize_runs). 0.0 if none evaluated.
        """
        threshold = self.storage.settings.judge_threshold if threshold is None else threshold
        summary = summarize_runs(self.storage.get_runs(run_id=run_id), threshold)
        return summary["pass_rate"] or 0.0

    def full_report(self, run_id: str, runs: List[EvalRun]) -> Dict[str, Any]:
        """
        Compile full evaluation metrics report (same numbers as every other report).
        """
        regs = self.storage.get_regressions(run_id=run_id)
        summary = summarize_runs(runs, self.storage.settings.judge_threshold, len(regs))
        return {
            "run_id": run_id,
            "timestamp": datetime.utcnow().isoformat(),
            "total_runs": summary["total_tasks"],
            **summary,
        }
