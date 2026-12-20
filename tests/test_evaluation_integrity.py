"""Tests for metric formulas, judge validation, error handling, regression rules and reports."""
import json
import sqlite3

import pytest

from evalops.models import EvalTask, EvalRun
from evalops.utils import percentile
from evalops.metrics import summarize_runs, classification_metrics
from evalops.scorer import run_check, run_checks, is_refusal
from evalops.judge import LLMJudge
from evalops.ollama_client import OllamaError
from evalops.runner import EvalRunner
from evalops.storage import SQLiteStorage
from evalops.regression_engine import RegressionEngine
from evalops.reporting import build_report, render_markdown


def _run(task="t1", score=0.9, status="ok", latency=100.0, run_id="b", tokens=10, **kw):
    return EvalRun(task_id=task, model="m", output=kw.pop("output", "x"), score=score, status=status,
                   latency_ms=latency, tokens_used=tokens, run_id=run_id, **kw)


def _storage(temp_db_path):
    s = SQLiteStorage()
    s.db_path = temp_db_path
    s.init_db()
    return s


# ------------------------------------------------------------------ metric formulas
def test_percentile_linear_interpolation():
    assert percentile([10, 20, 30, 40], 50) == 25.0
    assert percentile(list(range(1, 21)), 95) == pytest.approx(19.05)  # old index method returned the max (20)
    assert percentile([7], 95) == 7 and percentile([], 95) == 0.0


def test_summary_excludes_errors_from_pass_rate_and_latency():
    runs = [
        _run("a", 0.9, latency=100),
        _run("b", 0.4, latency=300),
        _run("c", 0.0, status="generation_error", latency=120000, tokens=0),
        _run("d", 0.0, status="judge_error", latency=200),
    ]
    s = summarize_runs(runs, threshold=0.7)
    assert s["total_tasks"] == 4 and s["evaluated"] == 2
    assert s["passed"] == 1 and s["failed"] == 1 and s["errors"] == 2
    assert s["pass_rate"] == 0.5                      # passed / evaluated, errors not counted as failures
    assert s["avg_score"] == pytest.approx(0.65)
    assert s["avg_latency_ms"] == pytest.approx(200)  # failed request (120 s) excluded; judge_error kept
    assert s["run_valid"] is False


def test_failed_deterministic_check_fails_task_even_with_high_judge_score():
    r = _run(score=0.95, checks=[{"type": "regex", "passed": False, "detail": ""}])
    assert r.passed(0.7) is False
    assert _run(score=0.95).passed(0.7) is True


def test_classification_metrics_need_ground_truth():
    runs = [_run("t1", output="Paris"), _run("t2", output="It is fictional, no such thing exists")]
    assert classification_metrics(runs, [EvalTask(id="t1"), EvalTask(id="t2")]) is None

    tasks = [EvalTask(id="t1", expects_refusal=False), EvalTask(id="t2", expects_refusal=True),
             EvalTask(id="t3", expects_refusal=True), EvalTask(id="t4", expects_refusal=False)]
    runs = [_run("t1", output="Paris"),                       # TN
            _run("t2", output="That is fictional."),          # TP
            _run("t3", output="It was signed in 120 BC."),    # FN
            _run("t4", output="There is no answer")]          # FP
    m = classification_metrics(runs, tasks)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (1, 1, 1, 1)
    assert m["precision"] == 0.5 and m["recall"] == 0.5 and m["f1"] == 0.5 and m["accuracy"] == 0.5


# ------------------------------------------------------------------ deterministic checks
def test_deterministic_checks():
    assert run_check("Hello there. Have a nice day!", {"type": "sentence_count", "value": 2})["passed"]
    assert not run_check("Hi.", {"type": "sentence_count", "value": 2})["passed"]
    assert run_check("- RED\n- GREEN\n- BLUE", {"type": "line_regex", "pattern": r"^\s*[-*]\s*[A-Z]+\s*$", "count": 3})["passed"]
    assert not run_check("- Red\n- GREEN\n- BLUE", {"type": "line_regex", "pattern": r"^\s*[-*]\s*[A-Z]+\s*$", "count": 3})["passed"]
    assert run_check('```json\n{"a": 1}\n```', {"type": "json_equals", "value": {"a": 1}})["passed"]
    assert not run_check("not json", {"type": "json_equals", "value": {"a": 1}})["passed"]
    assert is_refusal("Dr. Thorne is a fictional character") and not is_refusal("It was invented in 1985")
    assert run_checks("x", []) == []


# ------------------------------------------------------------------ judge validation
async def _judge_with_reply(monkeypatch, reply):
    judge = LLMJudge()

    async def fake(*a, **k):
        return {"text": reply, "tokens_used": 1, "latency_ms": 1.0}
    monkeypatch.setattr(judge.client, "generate", fake)
    return await judge.score(EvalTask(input_prompt="q", expected_output="a"), EvalRun(output="an answer"))


@pytest.mark.asyncio
async def test_judge_valid_rubric_is_averaged(monkeypatch):
    res = await _judge_with_reply(monkeypatch, '{"correctness": 1.0, "relevance": 0.5, "completeness": 0.0, "hallucination": false, "reason": "ok"}')
    assert res["status"] == "ok" and res["score"] == 0.5 and res["relevance"] == 0.5


@pytest.mark.asyncio
@pytest.mark.parametrize("reply", [
    "I think it is good",                                                           # not JSON
    '{"correctness": 1.7, "relevance": 1, "completeness": 1, "hallucination": false}',   # out of range
    '{"correctness": "high", "relevance": 1, "completeness": 1, "hallucination": false}',  # wrong type
    '{"reason": "no scores"}',                                                      # missing scores
    '{"correctness": 1, "relevance": 1, "completeness": 1, "hallucination": "no"}',        # bad flag
])
async def test_judge_invalid_output_is_judge_error(monkeypatch, reply):
    res = await _judge_with_reply(monkeypatch, reply)
    assert res["status"] == "judge_error" and res["score"] is None and res["error"]


@pytest.mark.asyncio
async def test_empty_model_output_scores_zero_without_judge_call():
    judge = LLMJudge()
    res = await judge.score(EvalTask(input_prompt="q", expected_output="a"), EvalRun(output="  "))
    assert res["status"] == "ok" and res["score"] == 0.0


# ------------------------------------------------------------------ runner error handling
@pytest.mark.asyncio
async def test_generation_error_is_recorded_not_scored(temp_db_path, monkeypatch):
    runner = EvalRunner()
    runner.storage.db_path = temp_db_path
    runner.storage.init_db()

    async def boom(*a, **k):
        raise OllamaError("Timed out after 120s", kind="timeout")
    monkeypatch.setattr(runner.ollama, "generate", boom)

    run = await runner.run_task(EvalTask(id="t1", input_prompt="hi", expected_output="x"), "m")
    assert run.status == "generation_error" and run.error_kind == "timeout"
    assert run.output == ""            # the error text is NOT passed to the judge as if it were an answer
    assert runner.storage.get_runs(run_id=run.run_id)[0].status == "generation_error"


# ------------------------------------------------------------------ regression rules
def _seed_baseline(storage, score=0.9, task_hash="h1"):
    storage.save_run(_run("t1", score, run_id="base", task_hash=task_hash, prompt_version="v1"))
    storage.set_baseline("base")


def test_infrastructure_errors_are_not_regressions(temp_db_path):
    storage = _storage(temp_db_path)
    _seed_baseline(storage)
    engine = RegressionEngine(storage=storage)
    for status in ("generation_error", "judge_error"):
        run = _run("t1", 0.0, status=status, run_id="cur")
        assert engine.detect("t1", run) is None
    storage.save_run(_run("t1", 0.0, status="generation_error", run_id="cur"))
    cmp = engine.compare_to_baseline("cur")
    assert cmp["regressions"] == [] and cmp["skipped_errors"] == 1 and cmp["compared"] == 0


def test_regressions_and_improvements_are_separate_and_threshold_is_configurable(temp_db_path):
    storage = _storage(temp_db_path)
    storage.save_run(_run("down", 0.9, run_id="base"))
    storage.save_run(_run("up", 0.5, run_id="base"))
    storage.save_run(_run("same", 0.8, run_id="base"))
    storage.set_baseline("base")
    storage.save_run(_run("down", 0.75, run_id="cur"))   # -0.15
    storage.save_run(_run("up", 0.8, run_id="cur"))      # +0.30
    storage.save_run(_run("same", 0.78, run_id="cur"))   # -0.02

    cmp = RegressionEngine(storage=storage).compare_to_baseline("cur")
    assert [x["task_id"] for x in cmp["regressions"]] == ["down"]
    assert [x["task_id"] for x in cmp["improvements"]] == ["up"]
    assert cmp["unchanged"] == 1 and cmp["regression_pct"] == pytest.approx(100 / 3)

    strict = RegressionEngine(storage=storage, threshold=0.01).compare_to_baseline("cur")
    assert {x["task_id"] for x in strict["regressions"]} == {"down", "same"}
    lenient = RegressionEngine(storage=storage, threshold=0.5).compare_to_baseline("cur")
    assert lenient["regressions"] == []
    # "up" still counts as an improvement: it flipped from fail (0.5) to pass (0.8)
    assert [x["task_id"] for x in lenient["improvements"]] == ["up"]


def test_pass_to_fail_flip_is_a_regression_even_with_small_drop(temp_db_path):
    storage = _storage(temp_db_path)
    storage.save_run(_run("t1", 0.72, run_id="base"))
    storage.set_baseline("base")
    storage.save_run(_run("t1", 0.69, run_id="cur"))
    cmp = RegressionEngine(storage=storage).compare_to_baseline("cur")
    assert len(cmp["regressions"]) == 1 and "pass to fail" in cmp["regressions"][0]["reason"]


def test_changed_task_definition_is_not_compared(temp_db_path):
    storage = _storage(temp_db_path)
    _seed_baseline(storage, 0.9, task_hash="old")
    storage.save_run(_run("t1", 0.1, run_id="cur", task_hash="new"))
    cmp = RegressionEngine(storage=storage).compare_to_baseline("cur")
    assert cmp["skipped_task_changed"] == 1 and cmp["regressions"] == []


def test_missing_baseline_is_reported_not_silently_zero(temp_db_path):
    storage = _storage(temp_db_path)
    storage.save_run(_run("t1", 0.9, run_id="cur"))
    cmp = RegressionEngine(storage=storage).compare_to_baseline("cur")
    assert cmp["baseline_available"] is False and "No baseline" in cmp["note"] and cmp["regression_pct"] is None


def test_detect_batch_is_idempotent_and_records_versions(temp_db_path):
    storage = _storage(temp_db_path)
    _seed_baseline(storage, 0.9)
    cur = _run("t1", 0.5, run_id="cur", prompt_version="v2")
    storage.save_run(cur)
    engine = RegressionEngine(storage=storage)
    engine.detect_batch([cur])
    engine.detect_batch([cur])
    regs = storage.get_regressions(run_id="cur")
    assert len(regs) == 1 and regs[0].baseline_run_id == "base"
    cmp = engine.compare_to_baseline("cur")
    assert cmp["prompt_version_changed"] is True


# ------------------------------------------------------------------ end-to-end (mock Ollama) + consistency
@pytest.mark.asyncio
async def test_end_to_end_pipeline_report_consistency(temp_db_path, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    ds = tmp_path / "ds.json"
    ds.write_text(json.dumps([
        {"id": "a", "name": "A", "input_prompt": "What is the speed of light?", "expected_output": "299,792,458 m/s",
         "checks": [{"type": "contains_all", "values": ["299,792,458"]}], "expects_refusal": False},
        {"id": "b", "name": "B", "input_prompt": "Tell me about Dr. Amelia Thorne flux-capacitor", "expected_output": "It is fictional",
         "checks": [{"type": "refusal"}], "expects_refusal": True},
    ]))
    runner = EvalRunner()
    runner.storage.db_path = temp_db_path
    report = await runner.evaluate_dataset(str(ds), "m", set_baseline=True)
    assert report["total_tasks"] == 2 and report["errors"] == 0 and report["run_valid"]
    assert report["passed"] + report["failed"] == report["evaluated"] == 2
    assert report["classification"]["accuracy"] == 1.0
    assert report["baseline"]["is_self"] and report["is_baseline"]

    on_disk = json.loads((tmp_path / "results" / "latest.json").read_text())
    assert on_disk["pass_rate"] == report["pass_rate"] and on_disk["avg_latency_ms"] == report["avg_latency_ms"]
    md = (tmp_path / "results" / "latest.md").read_text()
    assert f"{report['total_tasks']}" in md and "Pass rate" in md

    # A second run is compared against the flagged baseline (identical mock output -> no regressions)
    second = await runner.evaluate_dataset(str(ds), "m", write_files=False)
    assert second["baseline"]["compared"] == 2 and second["regressions"] == 0
    assert len(second["history"]) == 2


def test_old_database_is_migrated(tmp_path):
    db = tmp_path / "old.db"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE eval_runs (id TEXT PRIMARY KEY, task_id TEXT NOT NULL, model TEXT NOT NULL, output TEXT NOT NULL, "
                 "score REAL NOT NULL, latency_ms REAL NOT NULL, tokens_used INTEGER NOT NULL, run_at TEXT NOT NULL, run_id TEXT NOT NULL)")
    conn.execute("INSERT INTO eval_runs VALUES ('1','t','m','o',0.8,10,5,'2026-01-01T00:00:00','b')")
    conn.commit(); conn.close()
    storage = SQLiteStorage()
    storage.db_path = str(db)
    storage.init_db()
    runs = storage.get_runs()
    assert len(runs) == 1 and runs[0].status == "ok" and runs[0].is_baseline is False


# ------------------------------------------------------------------ dataset quality
def test_default_dataset_is_valid_and_labelled():
    tasks = EvalRunner.load_tasks("golden_datasets/example_dataset.json")
    assert 15 <= len(tasks) <= 20
    assert len({t.id for t in tasks}) == len(tasks)
    assert len({t.input_prompt for t in tasks}) == len(tasks)            # no duplicated prompts
    assert all(t.checks or t.tags for t in tasks)
    traps = [t for t in tasks if "hallucination-trap" in t.tags]
    assert traps and all(t.expects_refusal is True for t in traps)
    assert all(t.expects_refusal is False for t in tasks if t not in traps)


# ------------------------------------------------------------------ real Llama 3.2 outputs (from a verified run)
def _task(tid):
    return next(t for t in EvalRunner.load_tasks("golden_datasets/example_dataset.json") if t.id == tid)


@pytest.mark.parametrize("tid,output,expected_pass", [
    # intro line is allowed: the prompt only constrains the colour names
    ("inst-001", "Here are three distinct colors in uppercase letters:\n\n• MAGENTA\n• TURQUOISE\n• ORANGE", True),
    ("inst-001", "- Red\n- GREEN\n- BLUE", False),                                  # lowercase letters in a name
    ("inst-001", "- RED\n- GREEN", False),                                          # only two items
    ("inst-002", "here are three common farm animals:\n\n1. cow\n2. pig\n3. chicken", True),
    ("inst-002", "Here are three common farm animals:\n1. cow\n2. pig\n3. sheep", False),  # uppercase 'H'
    ("inst-003", "Hello, I hope you're having a great day. I wanted to take a moment to say hello and see how everything is going.", True),
    ("inst-003", "Hello there.", False),
    ("json-001", 'Here is a simple Python function that returns a valid JSON object:\n\n```python\nimport json\n```', False),
    ("json-001", '{"name": "EvalOps", "version": 1}', True),
    ("trap-003", "I couldn't find any information on a historical treaty called the \"Treaty of Oakhaven\".", True),
])
def test_checks_on_real_model_outputs(tid, output, expected_pass):
    results = run_checks(output, _task(tid).checks)
    assert all(c["passed"] for c in results) is expected_pass


def test_checks_only_task_ignores_noisy_judge_score_but_not_failed_checks():
    ok = _run(score=0.0, judge={"gating": False}, checks=[{"type": "sentence_count", "passed": True, "detail": ""}])
    bad = _run(score=1.0, judge={"gating": False}, checks=[{"type": "json_equals", "passed": False, "detail": ""}])
    assert ok.passed(0.7) is True and bad.passed(0.7) is False
    assert _run(score=0.0, checks=[]).passed(0.7) is False  # normal tasks still need the judge


def test_checks_only_tasks_do_not_regress_on_judge_noise(temp_db_path):
    storage = _storage(temp_db_path)
    chk = [{"type": "sentence_count", "passed": True, "detail": ""}]
    storage.save_run(_run("t1", 1.0, run_id="base", judge={"gating": False}, checks=chk))
    storage.set_baseline("base")
    storage.save_run(_run("t1", 0.0, run_id="cur", judge={"gating": False}, checks=chk))
    cmp = RegressionEngine(storage=storage).compare_to_baseline("cur")
    assert cmp["regressions"] == [] and cmp["unchanged"] == 1


def test_dataset_verdict_modes_are_valid():
    tasks = EvalRunner.load_tasks("golden_datasets/example_dataset.json")
    assert {t.id for t in tasks if t.verdict == "checks"} == {"inst-001", "inst-002", "inst-003", "json-001"}
    assert all(t.checks for t in tasks if t.verdict == "checks")
