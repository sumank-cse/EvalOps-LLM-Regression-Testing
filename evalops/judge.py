import json
import math
import re
import logging
from typing import List, Dict, Any, Optional

from evalops.config import get_settings
from evalops.models import EvalTask, EvalRun, STATUS_OK, STATUS_JUDGE_ERROR
from evalops.ollama_client import OllamaClient, OllamaError
from evalops.scorer import EvalScorer

logger = logging.getLogger(__name__)

CRITERIA = ("correctness", "relevance", "completeness")

JUDGE_SYSTEM_PROMPT = (
    "You are a strict evaluator. Compare the model output with the expected answer for the task.\n"
    "Score each criterion from 0.0 to 1.0:\n"
    "- correctness: facts and logic agree with the expected answer (1.0 = fully correct, 0.0 = wrong).\n"
    "- relevance: the output addresses the task and follows its instructions (1.0 = on task, 0.0 = off task).\n"
    "- completeness: the output covers everything the task and expected answer require (1.0 = nothing missing).\n"
    "Set hallucination to true ONLY if the output states invented facts as if they were real "
    "(for example, describing a person, event or thing that the expected answer says does not exist).\n"
    "Different wording is fine if the meaning is the same.\n"
    "Return ONLY a JSON object: "
    "{\"correctness\": <float 0-1>, \"relevance\": <float 0-1>, \"completeness\": <float 0-1>, "
    "\"hallucination\": <bool>, \"reason\": \"<one sentence>\"}"
)


def _valid_unit_number(value: Any) -> bool:
    """True for a real number in [0, 1]. Booleans, strings, NaN and out-of-range values are invalid."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return not math.isnan(value) and 0.0 <= float(value) <= 1.0


class LLMJudge:
    """
    LLM-as-a-Judge using Ollama.

    Final judge score = mean(correctness, relevance, completeness), each in [0, 1].
    A judge failure (call error, unparsable JSON, missing/out-of-range scores) returns
    status "judge_error" with score None. It is NEVER converted into a passing score.
    """

    def __init__(self, settings: Optional[Any] = None):
        self.settings = settings or get_settings()
        self.client = OllamaClient()

    def _extract_json(self, text: str) -> Optional[Dict[str, Any]]:
        """Robustly extracts and parses JSON from text, handling markdown fences and partial strings."""
        text_clean = text.strip()

        if text_clean.startswith("```"):
            match = re.search(r'```(?:json)?\s*(.*?)\s*```', text_clean, re.DOTALL | re.IGNORECASE)
            if match:
                text_clean = match.group(1).strip()

        try:
            parsed = json.loads(text_clean)
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            pass

        try:
            start_idx = text_clean.find('{')
            end_idx = text_clean.rfind('}')
            if start_idx != -1 and end_idx != -1:
                parsed = json.loads(text_clean[start_idx:end_idx + 1])
                return parsed if isinstance(parsed, dict) else None
        except Exception:
            pass

        return None

    def _validate(self, parsed: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        """Turn parsed judge JSON into a result dict, or raise ValueError describing what is invalid."""
        if not parsed:
            raise ValueError("judge did not return a JSON object")

        if all(k in parsed for k in CRITERIA):
            subs = {k: parsed[k] for k in CRITERIA}
            bad = [k for k, v in subs.items() if not _valid_unit_number(v)]
            if bad:
                raise ValueError(f"invalid or out-of-range scores for: {bad}")
            score = round(sum(float(v) for v in subs.values()) / len(subs), 4)
            extra = {k: float(v) for k, v in subs.items()}
        elif "score" in parsed:  # legacy single-score format
            if not _valid_unit_number(parsed["score"]):
                raise ValueError(f"invalid or out-of-range score: {parsed['score']!r}")
            score, extra = round(float(parsed["score"]), 4), {}
        else:
            raise ValueError("judge JSON has no scores")

        halluc = parsed.get("hallucination", False)
        if not isinstance(halluc, bool):
            raise ValueError("hallucination must be true or false")
        return {"score": score, "reason": str(parsed.get("reason", "")), "hallucination": halluc, **extra}

    async def score(self, task: EvalTask, run: EvalRun) -> Dict[str, Any]:
        """
        Evaluate output of a run against the task expectation.

        Returns a dict with: status ("ok" | "judge_error"), score (float or None),
        reason, hallucination, correctness/relevance/completeness (when provided),
        error (on failure) and reference_score (deterministic token-overlap composite,
        informational only, never used for pass/fail).
        """
        reference = EvalScorer.composite_score(run.output, task.expected_output)
        judge_model = self.settings.judge_model

        if not run.output.strip():
            return {"status": STATUS_OK, "score": 0.0, "reason": "Empty model output.",
                    "hallucination": False, "correctness": 0.0, "relevance": 0.0,
                    "completeness": 0.0, "reference_score": reference, "judge_model": judge_model}

        prompt = (
            f"Task: {task.input_prompt}\n"
            f"Expected answer: {task.expected_output}\n"
            f"Model output: {run.output}\n"
            f"Score it."
        )

        last_error = "unknown judge failure"
        for _ in range(self.settings.judge_max_attempts):
            try:
                resp = await self.client.generate(
                    model=judge_model,
                    prompt=prompt,
                    system_prompt=JUDGE_SYSTEM_PROMPT,
                    max_tokens=self.settings.judge_max_output_tokens,
                    json_mode=True,
                )
                result = self._validate(self._extract_json(resp["text"]))
                result.update({"status": STATUS_OK, "reference_score": reference, "judge_model": judge_model})
                return result
            except OllamaError as e:
                last_error = f"{e.kind}: {e}"
                if e.kind in ("timeout", "model_not_found"):
                    break  # retrying will not help
            except ValueError as e:
                last_error = f"judge_invalid: {e}"
            except Exception as e:  # defensive: never let a judge bug look like a pass
                last_error = f"unexpected: {e}"
            logger.warning("Judge attempt failed: %s", last_error)

        return {"status": STATUS_JUDGE_ERROR, "score": None, "reason": "", "hallucination": False,
                "error": last_error, "reference_score": reference, "judge_model": judge_model}

    async def score_batch(self, tasks: List[EvalTask], runs: List[EvalRun]) -> List[Dict[str, Any]]:
        """Scores a list of tasks and runs."""
        results = []
        for task, run in zip(tasks, runs):
            results.append(await self.score(task, run))
        return results


class HallucinationDetector:
    """
    Detects hallucinations by calculating token overlap metrics against reference materials
    or calling LLM judge. (Heuristic helper; the evaluation pipeline reports the judge's
    hallucination flag and the deterministic refusal metrics instead.)
    """

    @staticmethod
    def check(output: str, known_facts: List[str]) -> float:
        """
        Fraction of output tokens that do not appear in the known reference facts.
        0.0 means no unsupported tokens, 1.0 means all tokens unsupported.
        """
        def tokenize(text: str) -> set:
            return set(re.findall(r'\w+', text.lower()))

        tokens_out = tokenize(output)
        if not tokens_out:
            return 0.0

        tokens_facts = set()
        for fact in known_facts:
            tokens_facts.update(tokenize(fact))

        hallucinated_tokens = tokens_out - tokens_facts
        return float(len(hallucinated_tokens)) / len(tokens_out)

    async def check_with_judge(self, task: EvalTask, run: EvalRun) -> bool:
        """Delegates the hallucination check to LLMJudge."""
        judge = LLMJudge()
        res = await judge.score(task, run)
        return res.get("hallucination", False)
