import os
import uuid
import time
from typing import List, Dict, Any, Optional
from fastapi import FastAPI, BackgroundTasks, HTTPException, Depends, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from evalops.config import get_settings, Settings
from evalops.models import EvalTask, EvalRun, Regression, HumanFeedback
from evalops.storage import SQLiteStorage
from evalops.ollama_client import OllamaClient
from evalops.runner import EvalRunner
from evalops.judge import LLMJudge
from evalops.regression_engine import RegressionEngine
from evalops.comparator import PairwiseComparator
from evalops.metrics import MetricsCollector
from evalops.utils import timestamp_now
from evalops.reporting import build_report
from evalops.models import STATUS_OK

# Ensure templates and static directories exist to avoid mounting errors
os.makedirs("templates", exist_ok=True)
os.makedirs("static", exist_ok=True)

# Write a minimal dashboard template if it doesn't exist so mounting doesn't throw errors
dashboard_html_path = "templates/dashboard.html"
if not os.path.exists(dashboard_html_path):
    with open(dashboard_html_path, "w") as f:
        f.write("<html><body><h1>EvalOps Dashboard Stub</h1></body></html>")

app = FastAPI(
    title="EvalOps API",
    description="FastAPI REST API for LLM Regression Testing",
    version="0.1.0"
)

# CORS configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files and templates
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

# FastAPI Dependency Injection
def get_storage() -> SQLiteStorage:
    storage = SQLiteStorage()
    storage.init_db()
    return storage

def get_runner() -> EvalRunner:
    return EvalRunner()

def get_judge() -> LLMJudge:
    return LLMJudge()

def get_regression_engine(storage: SQLiteStorage = Depends(get_storage)) -> RegressionEngine:
    return RegressionEngine(storage=storage)

def get_comparator(judge: LLMJudge = Depends(get_judge)) -> PairwiseComparator:
    return PairwiseComparator(judge=judge)

def get_metrics(storage: SQLiteStorage = Depends(get_storage)) -> MetricsCollector:
    return MetricsCollector(storage=storage)

# Pydantic Schemas for Requests
class TaskCreate(BaseModel):
    name: str
    input_prompt: str
    expected_output: str
    tags: List[str] = Field(default_factory=list)

class RunTrigger(BaseModel):
    dataset_path: str
    model: str
    run_id: Optional[str] = None
    prompt_version: Optional[str] = None
    set_baseline: bool = False

class DatasetCreate(BaseModel):
    name: str
    tasks: List[Dict[str, Any]]

class FeedbackCreate(BaseModel):
    run_id: str
    task_id: str
    rating: int = Field(..., ge=1, le=5)
    notes: str = ""

class FeedbackReEvaluate(BaseModel):
    run_id: str
    task_id: str
    rating: int = Field(..., ge=1, le=5)
    notes: str = ""
    model: Optional[str] = None

# In-memory state of background evaluations: run_id -> {"state": running|complete|failed, "error": str}
RUN_STATE: Dict[str, Dict[str, str]] = {}

# Background evaluation task
async def run_evaluation_flow(
    dataset_path: str,
    model: str,
    run_id: str,
    runner: EvalRunner,
    prompt_version: Optional[str] = None,
    set_baseline: bool = False,
):
    """Runs the same pipeline as the CLI: generate -> judge -> regression check -> reports."""
    RUN_STATE[run_id] = {"state": "running", "error": ""}
    try:
        await runner.evaluate_dataset(
            dataset_path, model, run_id=run_id, prompt_version=prompt_version, set_baseline=set_baseline)
        RUN_STATE[run_id] = {"state": "complete", "error": ""}
    except Exception as e:
        RUN_STATE[run_id] = {"state": "failed", "error": str(e)}
        print(f"Background evaluation error for run {run_id}: {e}")

# API Endpoints
@app.get("/health")
async def health(
    storage: SQLiteStorage = Depends(get_storage),
    judge: LLMJudge = Depends(get_judge)
) -> Dict[str, Any]:
    ollama_ok = await judge.client.health_check()
    db_ok = False
    try:
        storage.get_tasks()
        db_ok = True
    except Exception:
        pass

    return {
        "status": "ok" if (ollama_ok and db_ok) else "degraded",
        "ollama": ollama_ok,
        "db": db_ok
    }

@app.get("/tasks")
async def list_tasks(
    tags: Optional[str] = Query(None, description="Comma-separated list of tags to filter by"),
    storage: SQLiteStorage = Depends(get_storage)
) -> List[Dict[str, Any]]:
    tag_list = [t.strip() for t in tags.split(",")] if tags else None
    tasks = storage.get_tasks(tags=tag_list)
    return [t.to_dict() for t in tasks]

@app.post("/tasks")
async def create_task(
    task: TaskCreate,
    storage: SQLiteStorage = Depends(get_storage)
) -> Dict[str, Any]:
    new_task = EvalTask(
        name=task.name,
        input_prompt=task.input_prompt,
        expected_output=task.expected_output,
        tags=task.tags
    )
    storage.save_task(new_task)
    return new_task.to_dict()

@app.get("/datasets")
async def list_datasets() -> List[Dict[str, Any]]:
    from pathlib import Path
    import json
    datasets_dir = Path("golden_datasets")
    datasets_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for f in sorted(datasets_dir.glob("*.json")):
        try:
            with open(f, "r") as fp:
                data = json.load(fp)
            count = len(data) if isinstance(data, list) else 0
        except Exception:
            count = 0
        results.append({
            "name": f.stem,
            "filename": f.name,
            "path": f"golden_datasets/{f.name}",
            "task_count": count
        })
    return results

@app.post("/datasets")
async def create_dataset(
    payload: DatasetCreate,
    storage: SQLiteStorage = Depends(get_storage)
) -> Dict[str, Any]:
    from pathlib import Path
    import json
    datasets_dir = Path("golden_datasets")
    datasets_dir.mkdir(parents=True, exist_ok=True)
    clean_name = payload.name.strip().lower().replace(" ", "_")
    fname = f"{clean_name}.json" if not clean_name.endswith(".json") else clean_name
    target_file = datasets_dir / fname
    
    with open(target_file, "w") as fp:
        json.dump(payload.tasks, fp, indent=2)

    # Also register tasks into SQLite
    for t_dict in payload.tasks:
        try:
            task = EvalTask.from_dict(t_dict)
            storage.save_task(task)
        except Exception:
            pass

    return {
        "status": "created",
        "filename": fname,
        "path": f"golden_datasets/{fname}",
        "task_count": len(payload.tasks)
    }

@app.post("/run")
async def trigger_run(
    payload: RunTrigger,
    background_tasks: BackgroundTasks,
    runner: EvalRunner = Depends(get_runner),
) -> Dict[str, str]:
    run_id = payload.run_id or str(uuid.uuid4())
    RUN_STATE[run_id] = {"state": "running", "error": ""}
    background_tasks.add_task(
        run_evaluation_flow, payload.dataset_path, payload.model, run_id, runner,
        payload.prompt_version, payload.set_baseline,
    )
    return {"run_id": run_id, "status": "started"}

@app.get("/runs/{run_id}/status")
async def get_run_status(run_id: str, storage: SQLiteStorage = Depends(get_storage)) -> Dict[str, Any]:
    state = RUN_STATE.get(run_id)
    if state:
        return {"run_id": run_id, **state}
    if storage.get_runs(run_id=run_id):
        return {"run_id": run_id, "state": "complete", "error": ""}
    raise HTTPException(status_code=404, detail="Run not found")

@app.post("/runs/{run_id}/baseline")
async def mark_baseline(run_id: str, storage: SQLiteStorage = Depends(get_storage)) -> Dict[str, Any]:
    runs = storage.get_runs(run_id=run_id)
    if not runs:
        raise HTTPException(status_code=404, detail="Run not found")
    bad = [r.task_id for r in runs if r.status != STATUS_OK]
    if bad:
        raise HTTPException(status_code=409, detail=f"Run has errors/unscored tasks and cannot be a baseline: {bad}")
    storage.set_baseline(run_id)
    return {"status": "baseline_set", "run_id": run_id}

@app.get("/runs/{run_id}")
async def get_run_report(
    run_id: str,
    storage: SQLiteStorage = Depends(get_storage),
) -> Dict[str, Any]:
    report = build_report(storage, run_id)
    if report is None:
        raise HTTPException(status_code=404, detail="Run not found")
    feedbacks = storage.get_feedback(run_id=run_id)
    fb_map = {}
    for fb in feedbacks:
        if fb.task_id not in fb_map:
            fb_map[fb.task_id] = fb.to_dict()
    return {**report, "feedback": fb_map}

@app.get("/runs/{run_id}/regressions")
async def get_run_regressions(
    run_id: str,
    storage: SQLiteStorage = Depends(get_storage),
    engine: RegressionEngine = Depends(get_regression_engine)
) -> List[Dict[str, Any]]:
    regressions = storage.get_regressions(run_id=run_id)
    tasks = storage.get_tasks()
    alerts = engine.format_alerts(regressions, tasks)
    return [
        {
            "task_name": a.task_name,
            "baseline_score": a.baseline_score,
            "current_score": a.current_score,
            "delta": a.delta,
            "model": a.model,
            "run_id": a.run_id,
            "task_id": r.task_id,
            "reason": r.reason,
        }
        for a, r in zip(alerts, regressions)
    ]

@app.get("/runs/{run_id}/compare")
async def compare_runs(
    run_id: str,
    baseline_run_id: str = Query(..., description="Baseline run ID for pairwise comparison"),
    storage: SQLiteStorage = Depends(get_storage),
    comparator: PairwiseComparator = Depends(get_comparator)
) -> List[Dict[str, Any]]:
    candidate_runs = storage.get_runs(run_id=run_id)
    baseline_runs = storage.get_runs(run_id=baseline_run_id)

    if not candidate_runs or not baseline_runs:
        raise HTTPException(status_code=404, detail="One or both runs not found")

    baseline_map = {r.task_id: r for r in baseline_runs}
    comparisons = []

    for rc in candidate_runs:
        rb = baseline_map.get(rc.task_id)
        if rb:
            comp = comparator.compare(rb, rc)
            comp["task_id"] = rc.task_id
            comparisons.append(comp)

    return comparisons

@app.post("/feedback")
async def submit_feedback(
    feedback: FeedbackCreate,
    storage: SQLiteStorage = Depends(get_storage)
) -> Dict[str, Any]:
    new_feedback = HumanFeedback(
        run_id=feedback.run_id,
        task_id=feedback.task_id,
        rating=feedback.rating,
        notes=feedback.notes
    )
    storage.save_feedback(new_feedback)
    return new_feedback.to_dict()

@app.get("/feedback/{run_id}")
async def get_feedback(
    run_id: str,
    storage: SQLiteStorage = Depends(get_storage)
) -> List[Dict[str, Any]]:
    feedbacks = storage.get_feedback(run_id=run_id)
    return [f.to_dict() for f in feedbacks]

@app.post("/feedback/re-evaluate")
async def re_evaluate_with_feedback(
    payload: FeedbackReEvaluate,
    storage: SQLiteStorage = Depends(get_storage),
    judge: LLMJudge = Depends(get_judge)
) -> Dict[str, Any]:
    """
    Active Alignment (RLHF) loop:
    Takes human feedback (rating + critique notes), injects it as alignment conditioning,
    re-runs the LLM on this exact task, re-evaluates with LLM Judge, and measures score delta.
    """
    tasks = storage.get_tasks()
    task = next((t for t in tasks if t.id == payload.task_id), None)
    if not task:
        raise HTTPException(status_code=404, detail="Task not found")

    runs = storage.get_runs(run_id=payload.run_id, task_id=payload.task_id)
    prev_run = runs[0] if runs else None
    prev_score = prev_run.score if prev_run else 0.0
    prev_output = prev_run.output if prev_run else ""

    # Save human feedback
    fb = HumanFeedback(
        run_id=payload.run_id,
        task_id=payload.task_id,
        rating=payload.rating,
        notes=payload.notes
    )
    storage.save_feedback(fb)

    # Condition model on human feedback
    model_name = payload.model or (prev_run.model if prev_run else get_settings().default_model)
    feedback_guidance = (
        f"You are refining an AI response to strictly align with human evaluator feedback.\n"
        f"Human Rating: {payload.rating}/5 stars.\n"
        f"Evaluator Critique / Guidance: '{payload.notes or 'Improve response clarity and accuracy according to expected standards.'}'.\n"
        f"Expected Reference Output: '{task.expected_output}'.\n"
        f"Generate an improved, high-quality response that directly satisfies the evaluator's critique."
    )

    client = OllamaClient()
    start_time = time.monotonic()
    try:
        resp = await client.generate(
            model=model_name,
            prompt=task.input_prompt,
            system_prompt=feedback_guidance
        )
        new_output = resp["text"]
        tokens_used = resp.get("tokens_used", 0)
        latency_ms = (time.monotonic() - start_time) * 1000.0
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Generation failed: {e}")

    # Re-evaluate with LLM Judge
    temp_run = EvalRun(
        id=prev_run.id if prev_run else str(uuid.uuid4()),
        task_id=task.id,
        model=model_name,
        output=new_output,
        score=0.0,
        latency_ms=latency_ms,
        tokens_used=tokens_used,
        run_id=payload.run_id
    )
    score_res = await judge.score(task, temp_run)
    if score_res.get("status") != STATUS_OK:
        raise HTTPException(status_code=502, detail=f"Judge failed: {score_res.get('error')}")
    new_score = score_res["score"]
    # NOTE: the refined output is returned but NOT stored. It was generated with the reference answer
    # in the prompt, so overwriting the evaluated run would contaminate metrics and baselines.

    score_delta = round(new_score - prev_score, 3)
    improved = new_score > prev_score

    return {
        "task_id": payload.task_id,
        "run_id": payload.run_id,
        "model": model_name,
        "feedback_rating": payload.rating,
        "feedback_notes": payload.notes,
        "original_score": prev_score,
        "original_output": prev_output,
        "refined_score": new_score,
        "refined_output": new_output,
        "score_delta": score_delta,
        "improved": improved,
        "judge_reason": score_res.get("reason", ""),
        "persisted": False,
        "latency_ms": latency_ms,
        "tokens_used": tokens_used
    }

@app.get("/dashboard", response_class=HTMLResponse)
async def serve_dashboard(
    request: Request,
    storage: SQLiteStorage = Depends(get_storage)
) -> HTMLResponse:
    # Quick queries to render dashboard overview
    unique_run_ids = storage.list_run_ids()

    return templates.TemplateResponse(
        request=request,
        name="dashboard.html",
        context={"run_ids": unique_run_ids}
    )

@app.get("/runs")
async def list_unique_runs(storage: SQLiteStorage = Depends(get_storage)) -> List[str]:
    return storage.list_run_ids()

@app.delete("/runs")
async def clear_all_runs(storage: SQLiteStorage = Depends(get_storage)) -> Dict[str, str]:
    from pathlib import Path
    storage.clear_runs()
    latest_file = Path("results/latest.json")
    if latest_file.exists():
        latest_file.write_text("[]", encoding="utf-8")
    return {"status": "cleared", "message": "All historical runs removed"}

@app.get("/report/{run_id}")
async def download_report(
    run_id: str,
    storage: SQLiteStorage = Depends(get_storage),
) -> JSONResponse:
    report = build_report(storage, run_id)
    if report is None:
        raise HTTPException(status_code=404, detail="Run not found")
    headers = {"Content-Disposition": f"attachment; filename=report_{run_id}.json"}
    return JSONResponse(content=report, headers=headers)
