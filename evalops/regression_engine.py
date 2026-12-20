from dataclasses import dataclass
from typing import List, Optional, Dict, Any

from evalops.config import get_settings
from evalops.models import EvalTask, EvalRun, Regression, STATUS_OK
from evalops.storage import SQLiteStorage
from evalops.metrics import summarize_runs


@dataclass
class RegressionAlert:
    """
    User-facing alert metadata for a performance regression.
    """
    task_name: str
    baseline_score: float
    current_score: float
    delta: float
    model: str
    run_id: str


class RegressionEngine:
    """
    Compares a batch of runs with the explicitly flagged baseline batch.

    Rules
      * Runs are matched by task_id (and skipped as "task_changed" if the task's prompt/expected
        answer/checks fingerprint differs from the baseline's).
      * Only runs with status "ok" on BOTH sides are compared. Timeouts, connection errors,
        rate limits and judge failures are reported as skipped, never as quality regressions.
      * regression  : delta <= -threshold, or the task went from passed to failed
        improvement : delta >= +threshold, or the task went from failed to passed
      * No baseline -> the result says so (baseline_available=False); it never means "no regressions".
    """

    REGRESSION_THRESHOLD = 0.1  # default; overridable via REGRESSION_THRESHOLD env var or constructor

    def __init__(self, storage: Optional[SQLiteStorage] = None, threshold: Optional[float] = None):
        self.storage = storage or SQLiteStorage()
        self.settings = get_settings()
        self.threshold = threshold if threshold is not None else self.settings.regression_threshold

    # ------------------------------------------------------------------ comparison core
    def _compare_pair(self, base: EvalRun, cur: EvalRun) -> Dict[str, Any]:
        pass_thr = self.settings.judge_threshold
        delta = round(cur.score - base.score, 6)
        base_pass, cur_pass = base.passed(pass_thr), cur.passed(pass_thr)
        # For checks-only tasks the judge score is informational, so only pass/fail flips count.
        rule_delta = 0.0 if (base.judge.get("gating") is False or cur.judge.get("gating") is False) else delta
        if rule_delta <= -self.threshold:
            kind, reason = "regression", f"score dropped by {abs(delta):.2f} (threshold {self.threshold:.2f})"
        elif base_pass and not cur_pass:
            kind, reason = "regression", "task changed from pass to fail"
        elif rule_delta >= self.threshold:
            kind, reason = "improvement", f"score rose by {delta:.2f} (threshold {self.threshold:.2f})"
        elif cur_pass and not base_pass:
            kind, reason = "improvement", "task changed from fail to pass"
        else:
            kind, reason = "unchanged", ""
        return {"task_id": cur.task_id, "kind": kind, "reason": reason,
                "baseline_score": base.score, "current_score": cur.score, "delta": delta,
                "baseline_passed": base_pass, "current_passed": cur_pass}

    def compare_to_baseline(self, run_id: str, baseline_run_id: Optional[str] = None) -> Dict[str, Any]:
        """
        Compare batch `run_id` with the baseline batch (explicit id, else the flagged baseline).
        Pure read: nothing is written to the database.
        """
        baseline_run_id = baseline_run_id or self.storage.get_baseline_run_id()
        current = self.storage.get_runs(run_id=run_id)
        result: Dict[str, Any] = {
            "baseline_available": False, "baseline_run_id": baseline_run_id, "is_self": False,
            "regression_threshold": self.threshold, "compared": 0, "regressions": [], "improvements": [],
            "unchanged": 0, "skipped_errors": 0, "skipped_task_changed": 0, "unmatched": 0,
            "regression_pct": None, "model_changed": False, "prompt_version_changed": False,
            "baseline_model": None, "current_model": current[0].model if current else None,
            "baseline_prompt_version": None, "current_prompt_version": current[0].prompt_version if current else None,
            "baseline_summary": None, "note": "",
        }
        if not baseline_run_id:
            result["note"] = "No baseline set. Run with --set-baseline to create one; regressions were not evaluated."
            return result
        if baseline_run_id == run_id:
            result.update({"baseline_available": True, "is_self": True,
                           "note": "This run is the baseline; nothing to compare."})
            return result
        base_runs = self.storage.get_runs(run_id=baseline_run_id)
        if not base_runs:
            result["note"] = "Baseline batch not found in the database; regressions were not evaluated."
            return result

        result["baseline_available"] = True
        result["baseline_model"] = base_runs[0].model
        result["baseline_prompt_version"] = base_runs[0].prompt_version
        result["model_changed"] = base_runs[0].model != result["current_model"]
        result["prompt_version_changed"] = base_runs[0].prompt_version != result["current_prompt_version"]
        result["baseline_summary"] = summarize_runs(base_runs, self.settings.judge_threshold)

        base_map = {r.task_id: r for r in base_runs}
        for cur in current:
            base = base_map.get(cur.task_id)
            if base is None:
                result["unmatched"] += 1
            elif base.status != STATUS_OK or cur.status != STATUS_OK:
                result["skipped_errors"] += 1
            elif base.task_hash and cur.task_hash and base.task_hash != cur.task_hash:
                result["skipped_task_changed"] += 1
            else:
                item = self._compare_pair(base, cur)
                result["compared"] += 1
                if item["kind"] == "regression":
                    result["regressions"].append(item)
                elif item["kind"] == "improvement":
                    result["improvements"].append(item)
                else:
                    result["unchanged"] += 1
        if result["compared"]:
            result["regression_pct"] = 100.0 * len(result["regressions"]) / result["compared"]
        return result

    # ------------------------------------------------------------------ detection (persists regressions)
    def detect(self, task_id: str, current_run: EvalRun) -> Optional[Regression]:
        """
        Detect whether one run regressed against the baseline run of the same task.
        Returns the saved Regression, or None (no baseline, error status, or no regression).
        """
        baseline = self.storage.get_baseline(task_id, exclude_run_id=current_run.run_id)
        if not baseline or current_run.status != STATUS_OK:
            return None
        if baseline.task_hash and current_run.task_hash and baseline.task_hash != current_run.task_hash:
            return None
        item = self._compare_pair(baseline, current_run)
        if item["kind"] != "regression":
            return None
        regression = Regression(
            run_id=current_run.run_id, task_id=task_id, baseline_score=baseline.score,
            current_score=current_run.score, delta=item["delta"], is_regression=True,
            baseline_run_id=baseline.run_id, reason=item["reason"],
        )
        self.storage.save_regression(regression)
        return regression

    def detect_batch(self, runs: List[EvalRun], tasks: Optional[List[EvalTask]] = None) -> List[Regression]:
        """Detect (and store) regressions across a batch of runs. Re-running replaces earlier records."""
        if runs:
            self.storage.delete_regressions(runs[0].run_id)
        regressions = []
        for run in runs:
            reg = self.detect(run.task_id, run)
            if reg:
                regressions.append(reg)
        return regressions

    def generate_report(self, run_id: str) -> Dict[str, Any]:
        """Batch summary (same numbers as the full report) plus the stored regression count."""
        runs = self.storage.get_runs(run_id=run_id)
        regressions = self.storage.get_regressions(run_id=run_id)
        summary = summarize_runs(runs, self.settings.judge_threshold, len(regressions))
        return {"run_id": run_id, **summary}

    def format_alerts(self, regressions: List[Regression], tasks: List[EvalTask]) -> List[RegressionAlert]:
        """Format regression records into easy-to-read RegressionAlert summaries."""
        task_map = {t.id: t for t in tasks}
        alerts = []
        for r in regressions:
            task = task_map.get(r.task_id)
            task_name = task.name if task else "Unknown Task"
            model = "unknown"
            runs = self.storage.get_runs(run_id=r.run_id, task_id=r.task_id)
            if runs:
                model = runs[0].model
            alerts.append(RegressionAlert(
                task_name=task_name, baseline_score=r.baseline_score, current_score=r.current_score,
                delta=r.delta, model=model, run_id=r.run_id))
        return alerts
