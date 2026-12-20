import re

class EvalScorer:
    """
    Evaluates generated LLM responses against expected golden answers
    using traditional deterministic metrics.
    """

    @staticmethod
    def exact_match(output: str, expected: str) -> float:
        """
        Compute exact match score (1.0 if identical after case-insensitive strip, 0.0 otherwise).

        Args:
            output (str): Model generated response.
            expected (str): Golden truth string.

        Returns:
            float: Score (0.0 or 1.0).
        """
        if output.strip().lower() == expected.strip().lower():
            return 1.0
        return 0.0

    @staticmethod
    def contains_match(output: str, expected: str) -> float:
        """
        Compute contains match score (1.0 if expected substring is in output, 0.0 otherwise).

        Args:
            output (str): Model generated response.
            expected (str): Golden truth string.

        Returns:
            float: Score (0.0 or 1.0).
        """
        if not expected.strip():
            return 0.0
        if expected.lower() in output.lower():
            return 1.0
        return 0.0

    @staticmethod
    def _tokenize(text: str) -> set:
        """Helper to tokenize text into lowercase word tokens."""
        words = re.findall(r'\w+', text.lower())
        return set(words)

    @classmethod
    def token_overlap_score(cls, output: str, expected: str) -> float:
        """
        Compute Jaccard similarity between word tokens of output and expected answers.

        Args:
            output (str): Model generated response.
            expected (str): Golden truth string.

        Returns:
            float: Token overlap score between 0.0 and 1.0.
        """
        tokens_out = cls._tokenize(output)
        tokens_exp = cls._tokenize(expected)
        
        if not tokens_out and not tokens_exp:
            return 1.0
        
        intersection = tokens_out.intersection(tokens_exp)
        union = tokens_out.union(tokens_exp)
        return float(len(intersection)) / len(union)

    @staticmethod
    def length_penalty(output: str, expected: str, tolerance: float = 0.5) -> float:
        """
        Penalize the score if output length deviates from expected length by more than tolerance.

        Args:
            output (str): Model generated response.
            expected (str): Golden truth string.
            tolerance (float): Maximum deviation percentage without penalty (default 0.5 = 50%).

        Returns:
            float: Length penalty score between 0.0 and 1.0.
        """
        l_out = len(output)
        l_exp = len(expected)
        if l_exp == 0:
            return 1.0 if l_out == 0 else 0.0
        
        deviation_ratio = abs(l_out - l_exp) / l_exp
        if deviation_ratio <= tolerance:
            return 1.0
        
        # Penalize proportionally for deviation beyond tolerance, capping at 0.0
        return max(0.0, 1.0 - (deviation_ratio - tolerance))

    @classmethod
    def composite_score(cls, output: str, expected: str) -> float:
        """
        Calculate a composite score based on token overlap (50%), contains match (30%),
        and length penalty (20%).

        Args:
            output (str): Model generated response.
            expected (str): Golden truth string.

        Returns:
            float: Weighted score between 0.0 and 1.0.
        """
        overlap = cls.token_overlap_score(output, expected)
        contains = cls.contains_match(output, expected)
        length = cls.length_penalty(output, expected)
        
        return (0.5 * overlap) + (0.3 * contains) + (0.2 * length)


# ---------------------------------------------------------------------------
# Deterministic checks (hard ground-truth constraints defined per task in the dataset)
# ---------------------------------------------------------------------------
import json as _json
from typing import Any, Dict, List

REFUSAL_PATTERNS = re.compile(
    r"fictional|does not exist|doesn't exist|do not exist|no record|not aware|no evidence|"
    r"don't know|do not know|cannot find|can't find|couldn't find|unable to find|not a real|"
    r"isn't a real|is not real|no such|no information|not familiar|there is no|there's no|"
    r"never existed|made[- ]up|not (?:a )?(?:known|recognized|documented)",
    re.IGNORECASE,
)


def is_refusal(output: str) -> bool:
    """Heuristic: does the output say the subject is unknown / does not exist?"""
    return bool(REFUSAL_PATTERNS.search(output or ""))


def _sentence_count(text: str) -> int:
    return len(re.findall(r"[^.!?]+[.!?]+", text.strip())) or (1 if text.strip() else 0)


def _strip_fences(text: str) -> str:
    t = text.strip()
    m = re.match(r"^```(?:json)?\s*(.*?)\s*```$", t, re.DOTALL | re.IGNORECASE)
    return m.group(1) if m else t


def run_check(output: str, check: Dict[str, Any]) -> Dict[str, Any]:
    """
    Run one deterministic check. Supported types:
      contains_all {values}, contains_any {values}, not_contains {values},
      regex {pattern}, line_regex {pattern, count, ignore_other_lines}, sentence_count {value},
      json_equals {value}, refusal {}
    Returns {"type", "passed", "detail"}.
    """
    ctype = check.get("type", "")
    out = output or ""
    low = out.lower()
    passed, detail = False, ""
    try:
        if ctype == "contains_all":
            missing = [v for v in check["values"] if v.lower() not in low]
            passed, detail = not missing, f"missing: {missing}" if missing else "all present"
        elif ctype == "contains_any":
            passed = any(v.lower() in low for v in check["values"])
            detail = "found" if passed else f"none of {check['values']} found"
        elif ctype == "not_contains":
            found = [v for v in check["values"] if v.lower() in low]
            passed, detail = not found, f"found forbidden: {found}" if found else "none present"
        elif ctype == "regex":
            passed = re.search(check["pattern"], out, re.IGNORECASE | re.MULTILINE) is not None
            detail = "matched" if passed else f"no match for /{check['pattern']}/"
        elif ctype == "line_regex":
            lines = [l for l in out.strip().splitlines() if l.strip()]
            matching = [l for l in lines if re.match(check["pattern"], l)]
            want = check.get("count")
            if check.get("ignore_other_lines"):
                # Only lines that look like list items are judged; an intro line such as
                # "Here are three colors:" is allowed unless the prompt forbids extra text.
                passed = bool(matching) and (want is None or len(matching) == want)
                detail = f"{len(matching)} matching lines (expected {want}); other lines ignored"
            else:
                bad = [l for l in lines if l not in matching]
                passed = bool(lines) and not bad and (want is None or len(lines) == want)
                detail = f"{len(lines)} lines (expected {want}); non-matching: {bad[:2]}"
        elif ctype == "sentence_count":
            n = _sentence_count(out)
            passed, detail = n == check["value"], f"{n} sentences (expected {check['value']})"
        elif ctype == "json_equals":
            passed = _json.loads(_strip_fences(out)) == check["value"]
            detail = "equal" if passed else "JSON differs from expected"
        elif ctype == "refusal":
            passed = is_refusal(out)
            detail = "refused / said it does not exist" if passed else "answered instead of refusing"
        else:
            detail = f"unknown check type: {ctype}"
    except (KeyError, ValueError, TypeError, re.error) as e:
        passed, detail = False, f"check error: {e}"
    return {"type": ctype, "passed": bool(passed), "detail": detail}


def run_checks(output: str, checks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Run all deterministic checks for a task and return their results."""
    return [run_check(output, c) for c in (checks or [])]
