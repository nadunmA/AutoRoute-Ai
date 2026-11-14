import time
from typing import Dict, List, Optional
import httpx
from autoroute.core.config import settings


class OpenAIClient:
    """Async client to communicate with OpenAI frontier models."""

    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None):
        self.api_key = api_key or settings.OPENAI_API_KEY
        self.model = model or settings.CLOUD_MODEL
        self.timeout = settings.CLOUD_TIMEOUT_SECONDS
        self.base_url = "https://api.openai.com/v1"

    async def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.2,
    ) -> Dict:
        """
        Sends a chat completion request to the OpenAI API.
        """
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY is not configured in settings or environment.")

        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
        }

        start_time = time.perf_counter()
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(url, headers=headers, json=payload)
            response.raise_for_status()
            data = response.json()

        latency_ms = (time.perf_counter() - start_time) * 1000.0

        choice = data["choices"][0]["message"]
        usage = data.get("usage", {})

        return {
            "content": choice.get("content", ""),
            "latency_ms": latency_ms,
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "completion_tokens": usage.get("completion_tokens", 0),
            "model": self.model,
        }
