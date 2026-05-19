"""Thin wrapper around vLLM's OpenAI-compatible chat-completion endpoint.

Used by every other module so we have a single place to control retries,
timeouts, sampling defaults, and concurrency.
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Optional

from openai import OpenAI


class VLLMClient:
    def __init__(
        self,
        base_url: str = "http://localhost:8000/v1",
        api_key: str = "EMPTY",  # vLLM doesn't check it, but the client requires a value
        model: str = "Qwen/Qwen2.5-3B-Instruct",
        timeout: float = 300.0,
    ):
        self.client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout)
        self.model = model

    # ------------------------------------------------------------------ #
    #  Single call                                                       #
    # ------------------------------------------------------------------ #
    def chat(
        self,
        prompt: str,
        system: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 512,
        top_p: float = 1.0,
        max_retries: int = 5,
    ) -> str:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        last_err: Optional[Exception] = None
        for attempt in range(max_retries):
            try:
                resp = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    top_p=top_p,
                )
                return resp.choices[0].message.content or ""
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                wait = min(2 ** attempt, 30)
                print(f"[VLLMClient] error: {exc}; retry {attempt + 1}/{max_retries} in {wait}s")
                time.sleep(wait)
        raise RuntimeError(f"vLLM call failed after {max_retries} retries: {last_err}")

    # ------------------------------------------------------------------ #
    #  Batched call (parallel)                                           #
    # ------------------------------------------------------------------ #
    def batch_chat(
        self,
        prompts: List[str],
        system: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 512,
        max_workers: int = 8,
    ) -> List[str]:
        results: List[str] = [""] * len(prompts)

        def _one(i: int) -> None:
            results[i] = self.chat(
                prompts[i],
                system=system,
                temperature=temperature,
                max_tokens=max_tokens,
            )

        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futures = [ex.submit(_one, i) for i in range(len(prompts))]
            for _ in as_completed(futures):
                pass
        return results
