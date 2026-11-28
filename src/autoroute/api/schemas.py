import time
import uuid
from typing import Any, Dict, List, Literal, Optional, Union
from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant", "function", "tool"]
    content: Optional[Union[str, List[Dict[str, Any]]]] = ""
    name: Optional[str] = None
    tool_calls: Optional[List[Dict[str, Any]]] = None
    tool_call_id: Optional[str] = None


class ChatCompletionRequest(BaseModel):
    model: Optional[str] = "autoroute-default"
    messages: List[ChatMessage]
    temperature: Optional[float] = 0.2
    top_p: Optional[float] = 1.0
    n: Optional[int] = 1
    stream: Optional[bool] = False
    max_tokens: Optional[int] = 1024
    presence_penalty: Optional[float] = 0.0
    frequency_penalty: Optional[float] = 0.0
    user: Optional[str] = None
    tools: Optional[List[Dict[str, Any]]] = None
    tool_choice: Optional[Any] = None


class ChatChoice(BaseModel):
    index: int = 0
    message: ChatMessage
    finish_reason: Optional[str] = "stop"


class UsageInfo(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class RoutingMetadata(BaseModel):
    route_chosen: str
    routing_strategy: str
    detected_language: Optional[str] = "python"
    escalated: bool = False
    validation_passed: Optional[bool] = None
    cache_hit: bool = False
    cache_similarity: Optional[float] = None
    local_latency_ms: Optional[float] = None
    validation_latency_ms: Optional[float] = None
    total_latency_ms: float = 0.0


class ChatCompletionResponse(BaseModel):
    id: str = Field(default_factory=lambda: f"chatcmpl-{uuid.uuid4().hex[:12]}")
    object: str = "chat.completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: List[ChatChoice]
    usage: UsageInfo = Field(default_factory=UsageInfo)
    # Extra AutoRoute Telemetry for research & benchmarking
    autoroute_metadata: Optional[RoutingMetadata] = None


class HealthResponse(BaseModel):
    status: str = "healthy"
    version: str = "0.1.0"
    routing_strategy: str
    local_model: str
    cloud_model: str
    docker_sandbox_enabled: bool
    timestamp: float = Field(default_factory=time.time)
