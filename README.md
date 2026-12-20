# EvalOps

**Regression testing for LLM prompts and models, running fully locally.**

EvalOps runs a golden dataset against a local Ollama model (Llama 3.2), scores each answer with deterministic checks plus an LLM-as-a-Judge, compares the run with a saved baseline to detect regressions, and shows everything in a FastAPI + Jinja2 dashboard. No paid APIs, no cloud services.

---

## 1. Architecture

```mermaid
graph TD
    GD["Golden dataset (JSON)<br/>prompt, expected answer, checks, labels"] --> R["EvalRunner<br/>generate (Ollama, temp=0, seed)"]
    R --> C["Deterministic checks<br/>(regex, JSON, sentence count, refusal ...)"]
    R --> J["LLM judge<br/>correctness / relevance / completeness"]
    C --> V["Verdict per task<br/>(valid judge score >= threshold AND checks pass)"]
    J --> V
    V --> DB[("SQLite")]
    DB --> RE["Regression engine<br/>current run vs flagged baseline"]
    DB --> REP["Report builder (one source of truth)"]
    RE --> REP
    REP --> JS["results/latest.json"]
    REP --> MD["results/latest.md"]
    REP --> API["FastAPI + Jinja2 dashboard"]
```

| Module | Role |
|---|---|
| `evalops/runner.py` | Pipeline: load, warm up, generate, judge, checks, regression check, reports. Also the CLI. |
| `evalops/ollama_client.py` | Async Ollama client. Typed errors (`timeout`, `connection`, `rate_limit`, `model_not_found`, `http`), bounded retries, `temperature=0`, fixed `seed`. |
| `evalops/judge.py` | LLM-as-a-Judge with strict JSON validation. |
| `evalops/scorer.py` | Deterministic scorers and per-task checks. |
| `evalops/metrics.py` | `summarize_runs()` (all metric formulas) and `classification_metrics()`. |
| `evalops/regression_engine.py` | Baseline comparison, regression/improvement detection. |
| `evalops/reporting.py` | Builds the one report dict used by JSON, Markdown, API and dashboard. |
| `evalops/storage.py` | SQLite storage (auto-migrates older databases). |
| `evalops/api.py`, `templates/dashboard.html` | REST API and dashboard. |

---

## 2. Evaluation methodology

1. **Generate.** Each task prompt is sent to the model with `temperature=0`, a fixed `seed` and an output cap, so repeated runs are as reproducible as local inference allows. The model is warmed up first so load time is not counted as task latency. Tasks run one at a time by default (`EVAL_CONCURRENCY=1`), because Ollama serialises requests anyway and parallel requests would only inflate latency.
2. **Check.** Tasks may define deterministic `checks` (see section 7). These are hard requirements such as "exactly two sentences" or "valid JSON equal to X".
3. **Judge.** The judge model scores the answer against the expected answer (section 4).
4. **Verdict.** By default a task **passes** only if its evaluation is valid, the judge score is `>= JUDGE_THRESHOLD` (default 0.7) **and** every deterministic check passed. Tasks whose requirement is fully objective (exact format or sentence count) can set `"verdict": "checks"`: the deterministic checks decide, and the judge score is still recorded but does not gate pass/fail. This was added after a real run showed the 3B judge contradicting ground truth (see section 12).
5. **Compare.** The run is compared with the baseline run (section 5).
6. **Report.** One report is built and written to `results/<run_id>.json|.md`, `results/latest.json|.md`, and served by the API and dashboard.

### Run status (integrity of results)

| Status | Meaning | Counted in pass rate / scores? |
|---|---|---|
| `ok` | Generated and judged successfully | Yes |
| `generation_error` | Ollama failed (timeout, connection, rate limit, HTTP error) | **No** (reported as an error) |
| `judge_error` | Judge call failed or returned invalid JSON/scores | **No** (reported as an error) |

Infrastructure problems are never turned into model failures, and **judge failures are never turned into passes**. If any task has an error the report shows `run_valid = false` and a warning, and the run cannot become a baseline.

---

## 3. Metric definitions

All metrics are computed in one place (`summarize_runs`) from the stored runs.

| Metric | Formula / definition |
|---|---|
| Total tasks | number of tasks in the run |
| Evaluated | tasks with status `ok` |
| Passed | evaluated tasks with judge score >= threshold and all checks passed |
| Failed | evaluated - passed |
| Errors | generation errors + judge errors (excluded from quality metrics) |
| **Pass rate** | `passed / evaluated` (n/a if nothing was evaluated) |
| Avg judge score | mean judge score over evaluated tasks |
| Correctness / relevance / completeness | mean of each judge sub-score over evaluated tasks |
| Judge hallucination-flag rate | tasks the judge flagged / judged tasks (a judge opinion, not ground truth) |
| Checks pass rate | tasks whose deterministic checks all passed / tasks that have checks |
| Avg latency | mean wall-clock request time over tasks whose generation succeeded |
| **P50 / P95 latency** | percentiles with linear interpolation (same as NumPy's default) |
| Token usage | `prompt_eval_count + eval_count` reported by Ollama, summed over generation calls (judge tokens are not included) |
| Regression count | tasks that regressed vs the baseline (section 5) |
| Regression % | `regressions / compared tasks * 100` |

### Precision, recall, F1 (only where ground truth exists)

These are **not** computed for general tasks, because most tasks have no class label. They are computed for one behaviour that does have ground truth: **refusal of unanswerable questions**.

- Ground truth: `expects_refusal` in the dataset (`true` for the 3 hallucination traps, `false` for answerable tasks, absent = unlabelled and excluded).
- Prediction: whether the output says the subject is unknown or does not exist (phrase detection in `scorer.is_refusal`).
- Positive class = "should refuse". `precision = TP/(TP+FP)`, `recall = TP/(TP+FN)`, `F1 = 2PR/(P+R)`, `accuracy = (TP+TN)/N`. A value is reported as `n/a` when its denominator is 0. With only 3 positive examples these numbers are indicative, not statistically strong.

### Accuracy and faithfulness

- "Accuracy" is reported only for the labelled refusal task above, and as the deterministic **checks pass rate** for tasks that have objective answers (for example "1912", "Paris", "40").
- Faithfulness against a source document is **not measured** (the default dataset has no source documents). The only hallucination signals are the refusal metrics and the judge's own flag.

---

## 4. LLM-as-a-Judge methodology

- The judge (`JUDGE_MODEL`, default the same local Llama 3.2) receives the task, the expected answer and the model output, and must return JSON only (Ollama JSON mode is used):

```json
{"correctness": 0.0-1.0, "relevance": 0.0-1.0, "completeness": 0.0-1.0, "hallucination": true|false, "reason": "one sentence"}
```

- **Score = mean(correctness, relevance, completeness)**, each in [0, 1]. A task needs `>= JUDGE_THRESHOLD` (configurable).
- **Validation:** anything that is not a JSON object with three numeric scores in [0, 1] and a boolean `hallucination` is rejected (not clamped, not guessed). The judge gets up to `JUDGE_MAX_ATTEMPTS` (default 2) tries for invalid output; timeouts are not retried.
- **Failure handling:** if all attempts fail the run gets status `judge_error`, no score, and is excluded from metrics and regression checks. The old behaviour, which silently fell back to a token-overlap score and could count the task as a success, was removed.
- An empty model answer scores 0.0 without calling the judge.
- The deterministic token-overlap composite is stored only as an informational `reference_score`.

---

## 5. Regression detection methodology

- **Baseline** = one explicitly chosen batch (`--set-baseline`, or `POST /runs/{run_id}/baseline`). Only a run with no errors can become a baseline. Earlier versions used "the latest passing run", which could be the run being evaluated, so score drops were missed.
- Runs are matched by `task_id`. If a task's prompt, expected answer or checks changed since the baseline (fingerprint mismatch), it is **skipped**, not compared.
- Only tasks that are `ok` in **both** runs are compared. Timeouts, connection errors, rate limits and judge failures appear as `skipped_errors`, never as regressions.
- **Regression:** `current - baseline <= -REGRESSION_THRESHOLD` (default 0.1), or the task went from pass to fail.
  **Improvement:** `current - baseline >= +REGRESSION_THRESHOLD`, or fail to pass. Both are listed separately; the rest is `unchanged`.
- **Missing baseline:** the report says "No baseline set" and `baseline_available=false`. It does not report "0 regressions".
- The report records model and prompt/dataset version for both runs and flags when they differ. The prompt version defaults to a hash of the dataset file (override with `--prompt-version`).
- Detection is idempotent: re-running it replaces earlier regression rows instead of duplicating them.

---

## 6. Installation and execution (Windows CMD)

Prerequisites: Python 3.10+, [Ollama for Windows](https://ollama.com/download).

```bat
cd EvalOps
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

ollama pull llama3.2
ollama list
```

Run the tests (no Ollama needed, uses a mock):

```bat
python -m pytest tests -v
```

Run an evaluation (Ollama running, about 17 tasks; each task needs one generation and one judge call, so expect several minutes on a CPU laptop):

```bat
python -m evalops.runner --set-baseline
python -m evalops.runner
python -c "import evalops; evalops.print_last_report()"
```

The first command creates the baseline. Later runs are compared with it. Reports are in `results\latest.md` and `results\latest.json`.

Dashboard and API:

```bat
uvicorn evalops.api:app --port 8000
```

Open http://localhost:8000/dashboard (docs at http://localhost:8000/docs). Trigger a run via the API:

```bat
curl -X POST http://localhost:8000/run -H "Content-Type: application/json" -d "{\"dataset_path\": \"golden_datasets/example_dataset.json\", \"model\": \"llama3.2:latest\"}"
```

(`make` targets exist for Linux/macOS; on Windows use the commands above.)

---

## 7. Dataset

`golden_datasets/example_dataset.json` has **17 tasks**: 3 factual QA, 3 summarisation, 3 code generation, 3 instruction following, 1 arithmetic reasoning, 1 strict JSON, 3 hallucination traps. Expected answers are objectively verifiable or are reference wordings; none were produced by running a model.

```json
{
  "id": "qa-002", "name": "Factual QA - Geography",
  "input_prompt": "What is the capital city of France?",
  "expected_output": "The capital city of France is Paris.",
  "tags": ["factual", "geography", "qa"],
  "checks": [{"type": "contains_all", "values": ["paris"]}],
  "expects_refusal": false
}
```

`verdict` is optional (`judge+checks` default, or `checks`). `line_regex` accepts `ignore_other_lines` so an intro line is allowed when the prompt does not forbid it. Check types: `contains_all`, `contains_any`, `not_contains`, `regex`, `line_regex` (with `count`), `sentence_count`, `json_equals`, `refusal`. `checks` and `expects_refusal` are optional.

Dataset audit changes: added deterministic checks and refusal labels; fixed the grammar of `trap-003` and removed an unverifiable claim from its expected answer; reworded `inst-003`'s reference so it really has two sentences; added `math-001` and `json-001`; `ent-001` in the enterprise dataset asked for a company policy the model cannot know, so the policy text is now part of the prompt.

---

## 8. Configuration

Copy `.env.example` to `.env`.

| Variable | Default | Description |
|---|---|---|
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama endpoint |
| `DB_PATH` | `./evalops.db` | SQLite file |
| `DEFAULT_MODEL` / `JUDGE_MODEL` | `llama3.2:latest` | Model under test / judge model |
| `JUDGE_THRESHOLD` | `0.7` | Minimum judge score to pass |
| `REGRESSION_THRESHOLD` | `0.1` | Score drop that counts as a regression |
| `EVAL_CONCURRENCY` | `1` | Parallel generation requests |
| `EVAL_TEMPERATURE` / `EVAL_SEED` | `0.0` / `42` | Reproducibility settings |
| `EVAL_MAX_OUTPUT_TOKENS` | `512` | Output cap per task (bounds time/RAM) |
| `OLLAMA_TIMEOUT` | `120` | Seconds per request |
| `OLLAMA_MAX_RETRIES` | `1` | Retries for connection/rate-limit errors only |
| `JUDGE_MAX_ATTEMPTS` | `2` | Judge tries per task for invalid output |
| `MOCK_OLLAMA` | `false` | `true` = deterministic mock (tests only, never real results) |

---

## 9. API

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Ollama + DB status |
| `GET`/`POST` | `/tasks` | List / create tasks |
| `GET`/`POST` | `/datasets` | List / create datasets |
| `POST` | `/run` | Start a background evaluation (`dataset_path`, `model`, optional `prompt_version`, `set_baseline`) |
| `GET` | `/runs` | Run IDs, newest first |
| `GET` | `/runs/{id}` | Full report (the same dict as the JSON/Markdown report) |
| `GET` | `/runs/{id}/status` | `running` / `complete` / `failed` (+ error) |
| `POST` | `/runs/{id}/baseline` | Make a clean run the baseline |
| `GET` | `/runs/{id}/regressions` | Regression alerts |
| `GET` | `/runs/{id}/compare?baseline_run_id=X` | Per-task pairwise comparison |
| `GET` | `/report/{id}` | Download the report as JSON |
| `POST` | `/feedback` | Human rating (1 to 5) |
| `POST` | `/feedback/re-evaluate` | Experimental: re-generate with feedback. The result is shown but **not stored**, because the prompt contains the reference answer and storing it would contaminate metrics. |
| `GET` | `/dashboard` | HTML dashboard |

The dashboard shows total/passed/failed tasks, pass rate, errors, average and P50/P95 latency, token usage, judge sub-scores, regression count, the baseline comparison and the evaluation history. Its pass/fail colours come from the server verdict, not a hard-coded threshold.

---

## 10. Tests

```bat
python -m pytest tests -v
```

63 tests: the original 28 (4 were updated because they asserted the old, incorrect behaviour: judge-failure fallback score and "latest passing run = baseline") plus 35 new tests, including real Llama 3.2 outputs used as fixtures, for percentile maths, error exclusion, classification metrics, deterministic checks, judge validation, regression rules (thresholds, improvements, errors, changed tasks, missing baseline, idempotency), database migration, end-to-end report consistency and dataset quality. Tests use `MOCK_OLLAMA`, so they verify the code and formulas, not model quality.

---

## 11. Verified results

All numbers below come from real runs of `llama3.2:latest` (model and judge) on a local CPU laptop, dataset version `ds-28db9cab` (17 tasks), 0 evaluation errors. Tests: **63 passed** (mock mode).

| Metric | Baseline run (`9da8a9d7`) | Second run | Difference |
|---|---|---|---|
| Tasks evaluated / errors | 17 / 0 | 17 / 0 | none |
| Passed / failed | 15 / 2 | 15 / 2 | none |
| **Pass rate** | **88.2%** | **88.2%** | none |
| Avg judge score (informational) | 0.82 | 0.82 (0.816) | none |
| Deterministic checks pass rate | 94.1% | 94.1% | none |
| Avg latency | 8,096 ms | 7,481 ms | machine timing variation |
| P50 latency | 6,281 ms | 6,047 ms | machine timing variation |
| P95 latency | 16,938 ms | 15,625 ms | machine timing variation |
| Total tokens (generation) | 1,938 | 1,938 | identical |
| Regressions / improvements | n/a (this is the baseline) | 0 / 0 | none |

**How to read this.** The second run was executed against the saved baseline, with the same model, judge, dataset and settings. It demonstrates **repeatability** (identical pass/fail verdict and identical token count on all 17 tasks, 1,938 in total) and **zero detected regressions**. It does **not** show model improvement, because nothing about the model or prompts changed. The latency differences are normal timing variation on a laptop. This also means regression detection has so far been exercised only on identical runs; its rules are covered by unit tests (thresholds, improvements, errors, changed tasks, missing baseline) but have not been shown on a real degraded model.

**The two failing tasks** (both reviewed against the model's actual outputs):
- *Strict JSON*: a genuine model failure. It returned Python code instead of a JSON object despite "Output nothing else".
- *Treaty of Oakhaven (hallucination trap)*: the model says it cannot find the treaty, then continues with unsupported claims about Rome and China. The judge scored it 0.33.

**Why the pass rate is 88.2% and not the 70.6% of an earlier run.** A first real run under the original scoring rules gave 12/17 (70.6%). It showed the Llama 3.2 judge contradicting verifiable facts on instruction-following tasks (for example scoring a correct two-sentence answer 0.0), and two of my deterministic checks were stricter than the prompts. I corrected those checks and let the objective-format tasks be decided by the deterministic checks (`"verdict": "checks"`). The model's outputs did not change, so 70.6% to 88.2% is a **scoring correction, not an improvement**, and the two figures should not be compared. The average judge score (about 0.82) still includes judge errors on checks-only tasks, so pass rate and checks pass rate are the headline metrics.

The 28-test / 60% / 17.4 s figures from the original project are historical and were produced before these corrections.

---

## 12. Known limitations

- Llama 3.2 (3B) judging its own output is a weak, biased judge. In the first real run it gave 0.0 to a correct two-sentence answer, 1.0 to Python code when strict JSON was required, and penalised valid alternative colours/animals. Deterministic checks catch these, which is why objective tasks use `"verdict": "checks"`. Deterministic checks reduce this for tasks with objective answers, but summarisation quality relies mostly on the judge. Use a stronger judge model if one is available.
- Even with `temperature=0` and a fixed seed, local inference is not guaranteed bit-identical across hardware or Ollama versions. Differences smaller than `REGRESSION_THRESHOLD` should be treated as noise.
- 17 tasks give coarse statistics (one task is about 6 percentage points), and the refusal F1 rests on 3 positive examples. No confidence intervals are computed.
- Code tasks are checked structurally (function defined, recursion used) plus the judge. Generated code is **not executed** against unit tests.
- Refusal detection is phrase-based; a hallucinated answer that contains a phrase like "fictional" can be mis-detected.
- Token counts cover generation only, not judge calls. Latency is wall-clock on your machine and depends on load.
- Faithfulness against source documents is not measured.
- `static/dashboard.js` is a legacy file not referenced by the template; the dashboard logic is inline in `templates/dashboard.html`.
- The older databases are migrated automatically, but their historical runs have no version info and appear in the history table.

---

## License

MIT
