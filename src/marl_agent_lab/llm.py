"""OpenAI-compatible xAI inference with bounded, observable retries."""
import time
from typing import Any, Callable, Optional
from uuid import uuid4

import httpx
from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAI


class GrokClient:
    def __init__(self, key: str, model: str, emit: Callable[..., None], *,
                 temperature: Optional[float] = None, max_tokens: Optional[int] = None,
                 reasoning_effort: Optional[str] = None, attempts: int = 3, client: Any = None, sleep: Callable = time.sleep,
                 cache_key: Optional[str] = None, before_request: Optional[Callable] = None, read_timeout: float = 60):
        if not key or not model:
            raise ValueError("XAI_API_KEY and XAI_MODEL must both be set")
        if attempts < 1:
            raise ValueError("attempts must be at least one")
        self.model, self.emit, self.attempts, self.sleep = model, emit, attempts, sleep
        self.cache_key = cache_key or uuid4().hex
        self.reasoning_effort = reasoning_effort
        self.before_request = before_request
        self.parameters = {k: v for k, v in {"temperature": temperature, "max_tokens": max_tokens}.items() if v is not None}
        # The installed OpenAI 1.17.0 passes the removed `proxies` argument when
        # constructing its own HTTPX client. Supplying one avoids that path.
        self.client = client or OpenAI(api_key=key, base_url="https://api.x.ai/v1",
                                       http_client=httpx.Client(timeout=httpx.Timeout(60, read=read_timeout)), max_retries=0)

    def complete(self, role: str, messages: Any, tools: Any, *, response_schema: Any = None) -> Any:
        for attempt in range(1, self.attempts + 1):
            if self.before_request is not None:
                self.before_request()
            start = time.monotonic()
            try:
                request = {"model": self.model, "messages": messages, "tools": tools, **self.parameters}
                extra_body = {"prompt_cache_key": f"{self.cache_key}:{role}"}
                if self.reasoning_effort is not None:
                    extra_body["reasoning_effort"] = self.reasoning_effort
                if response_schema is not None:
                    # The installed SDK predates the json_schema response format.
                    # extra_body passes it through without altering the pinned SDK.
                    extra_body["response_format"] = {"type": "json_schema",
                        "json_schema": {"name": role, "strict": True, "schema": response_schema}}
                request["extra_body"] = extra_body
                if self.before_request is not None:
                    self.emit("api_request_start", role=role, attempt=attempt)
                response = self.client.chat.completions.create(**request)
            except (APIConnectionError, APITimeoutError, APIStatusError) as exc:
                status = getattr(exc, "status_code", None)
                retryable = isinstance(exc, (APIConnectionError, APITimeoutError)) or status in (408, 409, 429) or (status is not None and status >= 500)
                self.emit("api_error", role=role, attempt=attempt, error_type=type(exc).__name__,
                          status_code=status, latency_seconds=time.monotonic() - start,
                          retrying=retryable and attempt < self.attempts)
                if not retryable or attempt == self.attempts:
                    raise
                self.sleep(min(2 ** (attempt - 1), 4))
            else:
                usage = response.usage.model_dump() if response.usage is not None else None
                self.emit("api_call", role=role, attempt=attempt,
                          latency_seconds=time.monotonic() - start, usage=usage,
                          response=response.choices[0].message.model_dump())
                return response
        raise AssertionError("unreachable")

    def close(self) -> None:
        self.client.close()
