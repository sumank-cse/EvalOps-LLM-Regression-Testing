"""
Single report builder. The JSON report, Markdown report, API responses and dashboard all read the
dict produced by build_report(), so they cannot disagree.
"""
import json
import os
from datetime import datetime
from typing import Any, Dict, List, Optional

from evalops.config import get_settings
from evalops.metrics import summarize_runs, classification_metrics
from evalops.regression_engine import RegressionEngine
from evalops.storage import SQLiteStorage


def build_report(storage: SQLiteStorage, run_id: str, history_limit: int = 10) -> Optional[Dict[str, Any]]:
    """Build the complete report for one batch run, or None if the run does not exist."""
    runs = storage.get_runs(run_id=run_id)
    if not runs:
        return None
    settings = get_settings()
    engine = RegressionEngine(storage=storage)
    tasks = storage.get_tasks()
    task_map = {t.id: t for t in tasks}
    regressions = storage.get_regressions(run_id=run_id)
    threshold = settings.judge_threshold
    summary = summarize_runs(runs, threshold, len(regressions))

    rows: List[Dict[str, Any]] = []
    for r in runs:
        d = r.to_dict()
        t = task_map.get(r.task_id)
        d.update({
            "task_name": t.name if t else r.task_id,
            "input_prompt": t.input_prompt if t else "",
            "expected_output": t.expected_output if t else "",
            "tags": t.tags if t else [],
            "passed": r.passed(threshold),
            "checks_passed": r.checks_passed(),
        })
        rows.append(d)

    history = []
    for rid in storage.list_run_ids()[:history_limit]:
        h_runs = storage.get_runs(run_id=rid)
        hs = summarize_runs(h_runs, threshold, len(storage.get_regressions(run_id=rid)))
        history.append({
            "run_id": rid, "run_at": max(x.run_at for x in h_runs), "model": h_runs[0].model,
            "prompt_version": h_runs[0].prompt_version, "is_baseline": any(x.is_baseline for x in h_runs),
            "total_tasks": hs["total_tasks"], "pass_rate": hs["pass_rate"], "avg_score": hs["avg_score"],
            "avg_latency_ms": hs["avg_latency_ms"], "errors": hs["errors"], "regressions": hs["regressions"],
        })

    return {
        "run_id": run_id,
        "generated_at": datetime.utcnow().isoformat(),
        "model": runs[0].model,
        "judge_model": next((r.judge_model for r in runs if r.judge_model), settings.judge_model),
        "prompt_version": runs[0].prompt_version,
        "is_baseline": any(r.is_baseline for r in runs),
        "complete": summary["unscored"] == 0,
        **summary,
        "regression_threshold": engine.threshold,
        "classification": classification_metrics(runs, tasks),
        "baseline": engine.compare_to_baseline(run_id),
        "history": history,
        "runs": rows,
    }


def _pct(v: Optional[float]) -> str:
    return "n/a" if v is None else f"{v * 100:.1f}%"


def _num(v: Optional[float], digits: int = 2) -> str:
    return "n/a" if v is None else f"{v:.{digits}f}"


def render_markdown(r: Dict[str, Any]) -> str:
    """Render the report dict as Markdown."""
    L: List[str] = []
    L.append(f"# EvalOps Report – `{r['run_id']}`\n")
    L.append(f"- Model: `{r['model']}`  |  Judge: `{r['judge_model']}`  |  Prompt/dataset version: `{r['prompt_version'] or 'n/a'}`")
    L.append(f"- Pass threshold: judge score >= {r['pass_threshold']}  |  Regression threshold: {r['regression_threshold']}")
    L.append(f"- Generated: {r['generated_at']} UTC\n")
    if not r["run_valid"]:
        L.append(f"> **WARNING:** {r['errors']} task(s) had infrastructure errors "
                 f"({r['generation_errors']} generation, {r['judge_errors']} judge). "
                 "They are excluded from pass rate/score and are NOT counted as model failures. Treat this run as incomplete.\n")
    L.append("## Summary\n")
    L.append("| Metric | Value |\n|---|---|")
    rows = [
        ("Total tasks", r["total_tasks"]), ("Evaluated (valid)", r["evaluated"]), ("Passed", r["passed"]),
        ("Failed", r["failed"]), ("Errors (excluded)", r["errors"]), ("Pass rate (passed / evaluated)", _pct(r["pass_rate"])),
        ("Avg judge score", _num(r["avg_score"])), ("Avg correctness / relevance / completeness",
         f"{_num(r['avg_correctness'])} / {_num(r['avg_relevance'])} / {_num(r['avg_completeness'])}"),
        ("Judge hallucination-flag rate", _pct(r["hallucination_flag_rate"])),
        ("Deterministic checks pass rate", _pct(r["checks_pass_rate"])),
        ("Avg latency", f"{r['avg_latency_ms']:.0f} ms"), ("P50 latency", f"{r['p50_latency_ms']:.0f} ms"),
        ("P95 latency", f"{r['p95_latency_ms']:.0f} ms"), ("Total tokens (generation)", r["total_tokens"]),
        ("Avg tokens / task", f"{r['avg_tokens']:.1f}"), ("Regressions", r["regressions"]),
    ]
    L += [f"| {k} | {v} |" for k, v in rows]
    c = r.get("classification")
    L.append("\n## Refusal detection (labelled tasks only)\n")
    if c:
        L.append(f"Positive class = task where the correct behaviour is to refuse (n={c['n']}, positives={c['positives']}). "
                 f"TP={c['tp']} FP={c['fp']} FN={c['fn']} TN={c['tn']}\n")
        L.append(f"- Precision: {_pct(c['precision'])}  Recall: {_pct(c['recall'])}  F1: {_pct(c['f1'])}  Accuracy: {_pct(c['accuracy'])}")
    else:
        L.append("No tasks carry ground-truth labels, so no classification metrics are reported.")
    b = r["baseline"]
    L.append("\n## Baseline comparison\n")
    if not b["baseline_available"]:
        L.append(b["note"])
    elif b["is_self"]:
        L.append(b["note"])
    else:
        L.append(f"Baseline `{b['baseline_run_id']}` (model `{b['baseline_model']}`, version `{b['baseline_prompt_version'] or 'n/a'}`) "
                 f"vs current (model `{b['current_model']}`, version `{b['current_prompt_version'] or 'n/a'}`).")
        if b["model_changed"] or b["prompt_version_changed"]:
            L.append("Note: model and/or prompt version differ from the baseline.")
        bs = b["baseline_summary"]
        L.append(f"\n- Baseline pass rate {_pct(bs['pass_rate'])} -> current {_pct(r['pass_rate'])}; "
                 f"avg score {_num(bs['avg_score'])} -> {_num(r['avg_score'])}; "
                 f"avg latency {bs['avg_latency_ms']:.0f} -> {r['avg_latency_ms']:.0f} ms")
        L.append(f"- Compared tasks: {b['compared']}  |  Regressions: {len(b['regressions'])} "
                 f"({_num(b['regression_pct'], 1)}%)  |  Improvements: {len(b['improvements'])}  |  Unchanged: {b['unchanged']}")
        L.append(f"- Skipped: {b['skipped_errors']} (errors), {b['skipped_task_changed']} (task definition changed), {b['unmatched']} (not in baseline)")
        for title, key in (("Regressions", "regressions"), ("Improvements", "improvements")):
            if b[key]:
                L.append(f"\n**{title}**\n")
                L += [f"- `{x['task_id']}`: {x['baseline_score']:.2f} -> {x['current_score']:.2f} ({x['delta']:+.2f}) – {x['reason']}" for x in b[key]]
    L.append("\n## Per-task results\n")
    L.append("| Task | Status | Score | Checks | Latency (ms) | Tokens | Verdict |\n|---|---|---|---|---|---|---|")
    for t in r["runs"]:
        ok_checks = "n/a" if not t["checks"] else ("pass" if t["checks_passed"] else "FAIL")
        verdict = "PASS" if t["passed"] else ("ERROR" if t["status"] != "ok" else "FAIL")
        score = f"{t['score']:.2f}" if t["status"] == "ok" else "-"
        L.append(f"| {t['task_name']} | {t['status']} | {score} | {ok_checks} | {t['latency_ms']:.0f} | {t['tokens_used']} | {verdict} |")
    L.append("\n## Evaluation history (latest first)\n")
    L.append("| Run | Model | Version | Tasks | Pass rate | Avg score | Errors | Regressions |\n|---|---|---|---|---|---|---|---|")
    for h in r["history"]:
        flag = " (baseline)" if h["is_baseline"] else ""
        L.append(f"| `{h['run_id'][:8]}`{flag} | {h['model']} | {h['prompt_version'] or 'n/a'} | {h['total_tasks']} | "
                 f"{_pct(h['pass_rate'])} | {_num(h['avg_score'])} | {h['errors']} | {h['regressions']} |")
    return "\n".join(L) + "\n"


def write_reports(report: Dict[str, Any], directory: str = "results", json_path: Optional[str] = None) -> Dict[str, str]:
    """Write <run_id>.json/.md plus latest.json/latest.md (or json_path + sibling .md). Returns paths."""
    os.makedirs(directory, exist_ok=True)
    md = render_markdown(report)
    payload = json.dumps(report, indent=2, default=str)
    paths = {}
    targets = [(os.path.join(directory, f"{report['run_id']}.json"), payload),
               (os.path.join(directory, f"{report['run_id']}.md"), md),
               (os.path.join(directory, "latest.json"), payload),
               (os.path.join(directory, "latest.md"), md)]
    if json_path and os.path.abspath(json_path) != os.path.abspath(os.path.join(directory, "latest.json")):
        targets.append((json_path, payload))
        targets.append((os.path.splitext(json_path)[0] + ".md", md))
    for path, content in targets:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        paths[path] = path
    return paths
