"""
EvalOps — CI/CD for your prompts and AI agents.
An LLM regression testing platform for local-first evaluation.
"""

__version__ = "0.1.0"

from evalops.judge import LLMJudge
from evalops.regression_engine import RegressionEngine
from evalops.metrics import MetricsCollector
from evalops.storage import SQLiteStorage
from evalops.scorer import EvalScorer
from evalops.comparator import PairwiseComparator
from evalops.ollama_client import OllamaClient
from evalops.models import EvalTask, EvalRun, Regression, HumanFeedback

__all__ = [
    "EvalRunner",
    "LLMJudge",
    "RegressionEngine",
    "MetricsCollector",
    "SQLiteStorage",
    "EvalScorer",
    "PairwiseComparator",
    "OllamaClient",
    "EvalTask",
    "EvalRun",
    "Regression",
    "HumanFeedback",
    "print_last_report",
]


def __getattr__(name):
    """
    Lazy import of EvalRunner. Importing evalops.runner eagerly here made
    `python -m evalops.runner` emit a RuntimeWarning (module already in sys.modules).
    `from evalops import EvalRunner` keeps working.
    """
    if name == "EvalRunner":
        from evalops.runner import EvalRunner
        return EvalRunner
    raise AttributeError(f"module 'evalops' has no attribute {name!r}")


def print_last_report() -> None:
    """
    Print the most recent evaluation batch using the shared report builder
    (same numbers as results/latest.md, the JSON report and the dashboard).
    """
    from evalops.reporting import build_report

    storage = SQLiteStorage()
    storage.init_db()
    run_ids = storage.list_run_ids()
    if not run_ids:
        print("No evaluation runs found in the database.")
        print("Run 'python -m evalops.runner' to execute your first evaluation.")
        return

    r = build_report(storage, run_ids[0])
    pr = "n/a" if r["pass_rate"] is None else f"{r['pass_rate']:.1%}"
    print("=" * 60)
    print("  EvalOps - Evaluation Report")
    print("=" * 60)
    print(f"  Run ID:        {r['run_id']}")
    print(f"  Model / Judge: {r['model']} / {r['judge_model']}   version: {r['prompt_version'] or 'n/a'}")
    print(f"  Total Tasks:   {r['total_tasks']}  (evaluated {r['evaluated']}, errors {r['errors']})")
    print(f"  Passed/Failed: {r['passed']} / {r['failed']}   Pass rate: {pr}")
    print(f"  Avg Score:     {r['avg_score']:.3f}")
    print(f"  Latency:       avg {r['avg_latency_ms']:.0f} ms | p50 {r['p50_latency_ms']:.0f} ms | p95 {r['p95_latency_ms']:.0f} ms")
    print(f"  Total Tokens:  {r['total_tokens']}")
    print(f"  Regressions:   {r['regressions']}")
    b = r["baseline"]
    print(f"  Baseline:      {b['note'] or str(b['compared']) + ' compared, ' + str(len(b['improvements'])) + ' improvements'}")
    if not r["run_valid"]:
        print("  WARNING: run had infrastructure errors; results are incomplete.")
    print("-" * 60)
    for t in r["runs"]:
        verdict = "PASS" if t["passed"] else ("ERROR" if t["status"] != "ok" else "FAIL")
        print(f"  {verdict:<5} {t['task_name'][:38]:<38} score {t['score']:.2f}  {t['latency_ms']:>8.0f} ms")
    print("=" * 60)
