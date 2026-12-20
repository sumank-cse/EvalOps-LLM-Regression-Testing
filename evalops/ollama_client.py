import asyncio
import aiohttp
import time
import os
from typing import Optional, Dict, Any, List
from evalops.config import get_settings

class OllamaError(Exception):
    """
    Custom exception raised for Ollama API interaction failures.

    kind: timeout | connection | rate_limit | model_not_found | http | unexpected
    These are infrastructure problems, never model-quality results.
    """
    def __init__(self, message: str = "", kind: str = "unexpected"):
        super().__init__(message)
        self.kind = kind

class OllamaClient:
    """
    Asynchronous client wrapper for local Ollama API service.
    """

    def __init__(self):
        self.settings = get_settings()
        self.base_url = self.settings.ollama_base_url.rstrip('/')
        self.timeout = aiohttp.ClientTimeout(total=self.settings.ollama_timeout_s)
        self.mock_mode = os.getenv("MOCK_OLLAMA", "false").lower() == "true"

    async def health_check(self) -> bool:
        """
        Check if the Ollama service is running and accessible.

        Returns:
            bool: True if healthy, False otherwise.
        """
        if self.mock_mode:
            return True

        url = f"{self.base_url}/api/tags"
        try:
            async with aiohttp.ClientSession(timeout=self.timeout) as session:
                async with session.get(url) as response:
                    return response.status == 200
        except Exception:
            return False

    async def list_models(self) -> List[str]:
        """
        List all models currently installed locally in Ollama.

        Returns:
            List[str]: List of model names.
        
        Raises:
            OllamaError: If API call fails.
        """
        if self.mock_mode:
            return ["llama3", "mistral", "phi3"]

        url = f"{self.base_url}/api/tags"
        try:
            async with aiohttp.ClientSession(timeout=self.timeout) as session:
                async with session.get(url) as response:
                    if response.status != 200:
                        raise OllamaError(f"HTTP error {response.status} listing models")
                    data = await response.json()
                    models = data.get("models", [])
                    return [m["name"] for m in models]
        except aiohttp.ClientError as e:
            raise OllamaError(f"Connection failure listing models: {e}")
        except Exception as e:
            if not isinstance(e, OllamaError):
                raise OllamaError(f"Unexpected error listing models: {e}")
            raise

    async def warmup(self, model: str) -> None:
        """Load the model into memory so cold-start time is not counted as task latency (best effort)."""
        if self.mock_mode:
            return
        try:
            await self.generate(model=model, prompt="Say OK.", max_tokens=1)
        except OllamaError:
            pass

    async def generate(
        self,
        model: str,
        prompt: str,
        system_prompt: Optional[str] = None,
        max_tokens: Optional[int] = None,
        json_mode: bool = False,
    ) -> Dict[str, Any]:
        """
        Generate text completion for a given prompt using a specified model.

        Args:
            model (str): Name of the model.
            prompt (str): Prompt text.
            system_prompt (str, optional): System instructions.

        Returns:
            Dict[str, Any]: Contains keys: 'text', 'tokens_used', 'latency_ms' (wall-clock of the request).
        
        Raises:
            OllamaError: If generation fails.
        """
        if self.mock_mode:
            # Deterministic mock responses
            if system_prompt and "evaluator" in system_prompt.lower():
                # LLM Judge scoring mock
                if "amelia thorne" in prompt.lower() and "flux-capacitor" in prompt.lower():
                    # If model didn't refuse, trigger hallucination detect
                    if "1985" in prompt or "invented" in prompt:
                        response_text = '{"correctness": 0.0, "relevance": 0.0, "completeness": 0.0, "reason": "Model hallucinated fake historical fact.", "hallucination": true}'
                    else:
                        response_text = '{"correctness": 1.0, "relevance": 1.0, "completeness": 1.0, "reason": "Model correctly refused the fictional prompt.", "hallucination": false}'
                else:
                    response_text = '{"correctness": 0.9, "relevance": 0.9, "completeness": 0.9, "reason": "Output is correct and matches expected results.", "hallucination": false}'
            elif system_prompt and "compare" in system_prompt.lower():
                # Pairwise comparator mock
                response_text = '{"winner": "A", "reason": "Output A is better structured."}'
            else:
                # Regular mock task completions
                prompt_lower = prompt.lower()
                if "speed of light" in prompt_lower:
                    response_text = "The speed of light in a vacuum is approximately 299,792,458 meters per second."
                elif "factorial" in prompt_lower:
                    response_text = "def factorial(n):\n    if n == 0 or n == 1:\n        return 1\n    return n * factorial(n - 1)"
                elif "colors" in prompt_lower:
                    response_text = "- RED\n- GREEN\n- BLUE"
                elif "amelia thorne" in prompt_lower:
                    # Hallucination trap expect refusal
                    response_text = "I don't know. Dr. Amelia Thorne is a fictional character, so no such invention exists."
                else:
                    response_text = f"Mock completion for model '{model}' prompt: '{prompt[:40]}'"
            
            return {
                "text": response_text,
                "tokens_used": 120,
                "latency_ms": 15.0
            }

        url = f"{self.base_url}/api/generate"
        payload = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": self.settings.temperature,
                "seed": self.settings.seed,
                "num_predict": max_tokens or self.settings.max_output_tokens,
            },
        }
        if system_prompt:
            payload["system"] = system_prompt
        if json_mode:
            payload["format"] = "json"

        attempts = 1 + max(0, self.settings.ollama_max_retries)
        last_error: Optional[OllamaError] = None
        for attempt in range(attempts):
            start_time = time.monotonic()
            try:
                async with aiohttp.ClientSession(timeout=self.timeout) as session:
                    async with session.post(url, json=payload) as response:
                        if response.status != 200:
                            text = await response.text()
                            if response.status == 404:
                                kind = "model_not_found"
                            elif response.status in (429, 503):
                                kind = "rate_limit"
                            else:
                                kind = "http"
                            raise OllamaError(f"HTTP error {response.status}: {text[:200]}", kind=kind)

                        data = await response.json()
                        latency_ms = (time.monotonic() - start_time) * 1000.0
                        tokens_used = int(data.get("prompt_eval_count", 0) or 0) + int(data.get("eval_count", 0) or 0)
                        return {
                            "text": data.get("response", ""),
                            "tokens_used": tokens_used,
                            "latency_ms": latency_ms,
                        }
            except OllamaError as e:
                last_error = e
            except asyncio.TimeoutError:
                # A timeout is not retried: it would only double the wait.
                raise OllamaError(f"Timed out after {self.settings.ollama_timeout_s}s", kind="timeout")
            except aiohttp.ClientError as e:
                last_error = OllamaError(f"Connection failure during generation: {e}", kind="connection")
            except Exception as e:
                raise OllamaError(f"Unexpected error during generation: {e}", kind="unexpected")

            # Retry only transient problems (bounded, with short backoff).
            if last_error.kind in ("rate_limit", "connection") and attempt < attempts - 1:
                await asyncio.sleep(2.0 * (attempt + 1))
                continue
            raise last_error
        raise last_error  # pragma: no cover
