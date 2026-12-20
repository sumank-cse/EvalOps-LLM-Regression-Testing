import asyncio
import hashlib
import json
import time
import uuid
import os
import logging
from typing import List, Dict, Any, Optional
from tqdm import tqdm

try:
    from google.adk import Agent
    from google.adk.tools import FunctionTool
    _ADK_AVAILABLE = True
except ImportError:
    Agent = None
    FunctionTool = None
    _ADK_AVAILABLE = False

from evalops.config import get_settings
from evalops.models import (EvalTask, EvalRun, STATUS_OK, STATUS_UNSCORED,
                            STATUS_GENERATION_ERROR, STATUS_JUDGE_ERROR)
from evalops.storage import SQLiteStorage
from evalops.ollama_client import OllamaClient, OllamaError

logger = logging.getLogger(__name__)

# Define Tool wrapper functions for Agent SDK integration
async def run_eval_task(task_json: str) -> str:
    """
    Runs a single evaluation task.
    
    Args:
        task_json (str): JSON string representation of the EvalTask.
        
    Returns:
        str: JSON string of the completed EvalRun.
    """
    try:
        task_dict = json.loads(task_json)
        task = EvalTask.from_dict(task_dict)
        settings = get_settings()
        runner = EvalRunner()
        # Initialize DB in case it isn't
        runner.storage.init_db()
        run_result = await runner.run_task(task, settings.default_model)
        return json.dumps(run_result.to_dict())
    except Exception as e:
        return json.dumps({"error": str(e)})

async def list_available_models() -> str:
    """
    Lists all locally available Ollama models.
    
    Returns:
        str: JSON list of model names.
    """
    try:
        client = OllamaClient()
        models = await client.list_models()
        return json.dumps(models)
    except Exception as e:
        return json.dumps({"error": str(e)})

# Instantiating the Google Agent SDK Agent
eval_agent = (
    Agent(
        name="eval_runner",
        description="Runs LLM eval tasks",
        tools=[
            FunctionTool(run_eval_task),
            FunctionTool(list_available_models)
        ]
    )
    if _ADK_AVAILABLE
    else None
)

def task_fingerprint(task: EvalTask) -> str:
    """Short hash of everything that defines a task; used to detect tasks edited since the baseline."""
    blob = json.dumps([task.input_prompt, task.expected_output, task.checks, task.verdict], sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:12]


def dataset_version(dataset_path: str) -> str:
    """Short content hash of a dataset file (default prompt/dataset version label)."""
    with open(dataset_path, "rb") as f:
        return "ds-" + hashlib.sha256(f.read()).hexdigest()[:8]


class EvalRunner:
    """
    Orchestrates the evaluation runs. Loads golden datasets, executes LLM calls,
    judges outputs, records results and detects regressions.
    """

    def __init__(self):
        self.settings = get_settings()
        self.storage = SQLiteStorage()
        self.ollama = OllamaClient()

    async def run_task(self, task: EvalTask, model: str, run_id: Optional[str] = None,
                       prompt_version: str = "") -> EvalRun:
        """
        Generate a response for one task. Returns an EvalRun with status "unscored" on success
        or "generation_error" (output empty, error recorded) if Ollama failed. Scoring is separate.
        """
        start_time = time.monotonic()
        status, error, error_kind = STATUS_UNSCORED, "", ""
        output, tokens_used = "", 0
        try:
            resp = await self.ollama.generate(model=model, prompt=task.input_prompt)
            output, tokens_used = resp["text"], resp["tokens_used"]
            latency_ms = resp.get("latency_ms") or (time.monotonic() - start_time) * 1000.0
        except OllamaError as e:
            status, error, error_kind = STATUS_GENERATION_ERROR, str(e), e.kind
            latency_ms = (time.monotonic() - start_time) * 1000.0
        except Exception as e:  # never let one task kill the batch
            status, error, error_kind = STATUS_GENERATION_ERROR, str(e), "unexpected"
            latency_ms = (time.monotonic() - start_time) * 1000.0

        run = EvalRun(
            task_id=task.id, model=model, output=output, score=0.0,
            latency_ms=latency_ms, tokens_used=tokens_used,
            run_id=run_id or str(uuid.uuid4()), status=status, error=error, error_kind=error_kind,
            prompt_version=prompt_version, task_hash=task_fingerprint(task),
        )
        self.storage.save_run(run)
        return run

    async def run_batch(
        self, tasks: List[EvalTask], model: str, run_id: Optional[str] = None, prompt_version: str = ""
    ) -> List[EvalRun]:
        """
        Runs tasks (concurrency from settings, default 1) and tracks progress with tqdm.
        Results keep the order of `tasks`.
        """
        if not run_id:
            run_id = str(uuid.uuid4())

        sem = asyncio.Semaphore(self.settings.eval_concurrency)
        pbar = tqdm(total=len(tasks), desc=f"Evaluating {model}")

        async def worker(task: EvalTask) -> EvalRun:
            async with sem:
                run = await self.run_task(task, model, run_id=run_id, prompt_version=prompt_version)
                pbar.update(1)
                return run

        results = await asyncio.gather(*(worker(task) for task in tasks))
        pbar.close()
        return list(results)

    @staticmethod
    def load_tasks(dataset_path: str) -> List[EvalTask]:
        """Load and validate a dataset file (unique ids, non-empty prompts)."""
        if not os.path.exists(dataset_path):
            raise FileNotFoundError(f"Dataset path {dataset_path} does not exist")
        with open(dataset_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, list) or not data:
            raise ValueError("Dataset must be a non-empty JSON list of tasks")
        tasks = [EvalTask.from_dict(t) for t in data]
        ids = [t.id for t in tasks]
        if len(set(ids)) != len(ids):
            raise ValueError("Dataset contains duplicate task ids")
        empty = [t.id for t in tasks if not t.input_prompt.strip() or not t.expected_output.strip()]
        if empty:
            raise ValueError(f"Tasks with empty prompt or expected_output: {empty}")
        bad_verdict = [t.id for t in tasks if t.verdict not in ("judge+checks", "checks")
                       or (t.verdict == "checks" and not t.checks)]
        if bad_verdict:
            raise ValueError(f"Invalid verdict mode (or 'checks' verdict without checks) in tasks: {bad_verdict}")
        return tasks

    async def run_from_dataset(self, dataset_path: str, model: str, run_id: Optional[str] = None,
                               prompt_version: Optional[str] = None) -> List[EvalRun]:
        """
        Load tasks from a JSON dataset, save them, and run generation (no judging; see evaluate_dataset).
        """
        tasks = self.load_tasks(dataset_path)
        for task in tasks:
            self.storage.save_task(task)
        version = prompt_version or dataset_version(dataset_path)
        return await self.run_batch(tasks, model, run_id=run_id, prompt_version=version)

    async def score_runs(self, tasks: List[EvalTask], runs: List[EvalRun]) -> List[EvalRun]:
        """
        Judge every successfully generated run and run deterministic checks.
        Judge failures become status "judge_error" (score 0.0 stored, excluded from metrics).
        Generation errors are left untouched.
        """
        from evalops.judge import LLMJudge
        from evalops.scorer import run_checks

        judge = LLMJudge()
        task_map = {t.id: t for t in tasks}
        for run in runs:
            task = task_map.get(run.task_id)
            if task is None or run.status == STATUS_GENERATION_ERROR:
                continue
            res = await judge.score(task, run)
            run.checks = run_checks(run.output, task.checks)
            run.judge_model = res.get("judge_model", "")
            if res["status"] == STATUS_OK:
                run.status, run.score, run.error, run.error_kind = STATUS_OK, float(res["score"]), "", ""
                run.judge = {k: res[k] for k in ("reason", "hallucination", "correctness", "relevance",
                                                 "completeness", "reference_score") if k in res}
                if task.verdict == "checks":
                    run.judge["gating"] = False  # judge score informational; deterministic checks decide
            else:
                run.status, run.score = STATUS_JUDGE_ERROR, 0.0
                run.error, run.error_kind = res.get("error", "judge failed"), "judge_invalid"
                run.judge = {"reference_score": res.get("reference_score")}
            self.storage.save_run(run)
        return runs

    async def evaluate_dataset(
        self,
        dataset_path: str,
        model: str,
        run_id: Optional[str] = None,
        prompt_version: Optional[str] = None,
        set_baseline: bool = False,
        write_files: bool = True,
        json_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Full pipeline: load -> warm up -> generate -> judge + checks -> regression check -> report.
        Raises RuntimeError if Ollama is unreachable (no results are invented).
        """
        from evalops.regression_engine import RegressionEngine
        from evalops.reporting import build_report, write_reports

        self.storage.init_db()
        if not await self.ollama.health_check():
            raise RuntimeError(f"Ollama is not reachable at {self.settings.ollama_base_url}. Start it with 'ollama serve'.")

        run_id = run_id or str(uuid.uuid4())
        tasks = self.load_tasks(dataset_path)
        for task in tasks:
            self.storage.save_task(task)
        version = prompt_version or dataset_version(dataset_path)

        await self.ollama.warmup(model)
        if self.settings.judge_model != model:
            await self.ollama.warmup(self.settings.judge_model)

        runs = await self.run_batch(tasks, model, run_id=run_id, prompt_version=version)
        runs = await self.score_runs(tasks, runs)

        # Regression check happens BEFORE this batch can become the baseline.
        RegressionEngine(storage=self.storage).detect_batch(runs, tasks)

        if set_baseline:
            if any(r.status != STATUS_OK for r in runs):
                logger.warning("Not setting baseline: run has infrastructure errors.")
            else:
                self.storage.set_baseline(run_id)

        report = build_report(self.storage, run_id)
        if write_files:
            write_reports(report, json_path=json_path)
        return report


if __name__ == "__main__":
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="EvalOps Runner CLI: generate, judge, detect regressions, write reports")
    parser.add_argument("--dataset", type=str, default="golden_datasets/example_dataset.json", help="Path to golden dataset json")
    parser.add_argument("--model", type=str, default=None, help="Model to evaluate (default: DEFAULT_MODEL)")
    parser.add_argument("--output", type=str, default=None, help="Extra JSON report path (a .md is written beside it)")
    parser.add_argument("--prompt-version", type=str, default=None, help="Label for the prompt/dataset version (default: dataset hash)")
    parser.add_argument("--set-baseline", action="store_true", help="Mark this run as the baseline (only if it has no errors)")

    args = parser.parse_args()
    settings = get_settings()
    target_model = args.model or settings.default_model

    async def main() -> int:
        runner = EvalRunner()
        print(f"Starting evaluation: model={target_model} judge={settings.judge_model} dataset={args.dataset}")
        try:
            report = await runner.evaluate_dataset(
                args.dataset, target_model, prompt_version=args.prompt_version,
                set_baseline=args.set_baseline, json_path=args.output)
        except Exception as e:
            print(f"Evaluation could not run: {e}")
            return 2
        pr = report["pass_rate"]
        print(f"\nRun {report['run_id']}")
        print(f"Tasks: {report['total_tasks']}  evaluated: {report['evaluated']}  passed: {report['passed']}  "
              f"failed: {report['failed']}  errors: {report['errors']}")
        print(f"Pass rate: {'n/a' if pr is None else f'{pr:.1%}'}  avg score: {report['avg_score']:.3f}")
        print(f"Latency avg/p50/p95: {report['avg_latency_ms']:.0f}/{report['p50_latency_ms']:.0f}/{report['p95_latency_ms']:.0f} ms  tokens: {report['total_tokens']}")
        b = report["baseline"]
        print(f"Baseline: {b['note'] or ('compared ' + str(b['compared']) + ' tasks, ' + str(len(b['regressions'])) + ' regressions, ' + str(len(b['improvements'])) + ' improvements')}")
        print("Reports written to results/ (latest.json, latest.md)")
        if not report["run_valid"]:
            print("WARNING: run had infrastructure errors; results are incomplete.")
            return 1
        return 0

    sys.exit(asyncio.run(main()))
