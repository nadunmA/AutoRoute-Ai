import time
from typing import Dict, List, Optional
import httpx
from autoroute.core.config import settings


class OllamaClient:
    """Async client to communicate with local Ollama service."""

    def __init__(self, base_url: Optional[str] = None, model: Optional[str] = None):
        self.base_url = base_url or settings.OLLAMA_BASE_URL
        self.model = model or settings.LOCAL_MODEL
        self.timeout = settings.LOCAL_TIMEOUT_SECONDS

    async def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.2,
    ) -> Dict:
        """
        Sends a chat completion request to the local Ollama instance.
        """
        url = f"{self.base_url}/api/chat"
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": temperature,
            },
        }

        start_time = time.perf_counter()
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(url, json=payload)
            response.raise_for_status()
            data = response.json()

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

    async def is_available(self) -> bool:
        """Checks if Ollama service is reachable and responsive."""
        try:
            async with httpx.AsyncClient(timeout=2.0) as client:
                res = await client.get(f"{self.base_url}/api/tags")
                return res.status_code == 200
        except Exception:
            return False
