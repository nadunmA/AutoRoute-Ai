import asyncio
import json
import time
from typing import AsyncIterator, Dict, List, Optional
import httpx
from autoroute.core.config import settings


class OllamaClient:
    """Async client to communicate with local Ollama with concurrency limiting & connection pooling."""

    def __init__(
        self,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        max_concurrent: Optional[int] = None,
    ):
        self.base_url = (base_url or settings.OLLAMA_BASE_URL).rstrip("/")
        self.model = model or settings.LOCAL_MODEL
        self.timeout = settings.LOCAL_TIMEOUT_SECONDS
        self.max_concurrent = max_concurrent or settings.LOCAL_MAX_CONCURRENT

        # Lazily bound to the active event loop (safe across uvicorn & pytest loops)
        self._semaphore: Optional[asyncio.Semaphore] = None
        self._semaphore_loop: Optional[asyncio.AbstractEventLoop] = None
        self._client: Optional[httpx.AsyncClient] = None
        self.active_requests: int = 0

    def _get_semaphore(self) -> asyncio.Semaphore:
        loop = asyncio.get_running_loop()
        if self._semaphore is None or self._semaphore_loop is not loop:
            self._semaphore = asyncio.Semaphore(self.max_concurrent)
            self._semaphore_loop = loop
        return self._semaphore

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            limits = httpx.Limits(
                max_connections=max(10, self.max_concurrent * 2),
                max_keepalive_connections=self.max_concurrent,
            )
            self._client = httpx.AsyncClient(timeout=self.timeout, limits=limits)
        return self._client

    async def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.2,
    ) -> Dict:
        """Sends a concurrency-limited non-streaming chat request to local Ollama."""
        url = f"{self.base_url}/api/chat"
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": temperature},
        }

        sem = self._get_semaphore()
        async with sem:
            self.active_requests += 1
            start_time = time.perf_counter()
            try:
                client = self._get_client()
                response = await client.post(url, json=payload)
                response.raise_for_status()
                data = response.json()
            finally:
                self.active_requests -= 1

        latency_ms = (time.perf_counter() - start_time) * 1000.0
        message_content = data.get("message", {}).get("content", "")
        eval_count = data.get("eval_count", 0)
        prompt_eval_count = data.get("prompt_eval_count", 0)

        return {
            "content": message_content,
            "latency_ms": latency_ms,
            "prompt_tokens": prompt_eval_count,
            "completion_tokens": eval_count,
            "model": self.model,
        }

    async def chat_stream(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.2,
    ) -> AsyncIterator[str]:
        """Streams token chunks asynchronously from local Ollama under semaphore control."""
        url = f"{self.base_url}/api/chat"
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "options": {"temperature": temperature},
        }

        sem = self._get_semaphore()
        async with sem:
            self.active_requests += 1
            try:
                client = self._get_client()
                async with client.stream("POST", url, json=payload) as response:
                    response.raise_for_status()
                    async for line in response.aiter_lines():
                        if not line.strip():
                            continue
                        try:
                            chunk = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        token = chunk.get("message", {}).get("content", "")
                        if token:
                            yield token
                        if chunk.get("done", False):
                            break
            finally:
                self.active_requests -= 1

    async def is_available(self) -> bool:
        """Checks if Ollama service is reachable and responsive."""
        try:
            async with httpx.AsyncClient(timeout=2.0) as client:
                res = await client.get(f"{self.base_url}/api/tags")
                return res.status_code == 200
        except Exception:
            return False

    async def close(self):
        """Cleanly closes the pooled HTTPX client on shutdown."""
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()