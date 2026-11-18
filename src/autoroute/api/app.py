import time
import re
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, BackgroundTasks
from autoroute.core.config import settings
from autoroute.core.logger import DecisionLog, log_decision_sync, calculate_cost_savings 
from autoroute.cache.semantic_cache import SemanticCache
from autoroute.api.schemas import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatChoice,
    ChatMessage,
    UsageInfo,
    RoutingMetadata,
    HealthResponse,
)
from autoroute.providers.ollama_client import OllamaClient
from autoroute.providers.openai_client import OpenAIClient
from autoroute.router.heuristics import route_heuristic
from autoroute.router.ml_router import route_adaptive
from autoroute.validation.ast_checker import validate_python_ast


ollama_client = OllamaClient()
openai_client = OpenAIClient()
semantic_cache = SemanticCache()


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Pre-warm semantic cache embedding model for sub-5ms lookups
    semantic_cache.warmup()
    yield


app = FastAPI(
    title="AutoRoute AI Gateway",
    description="Adaptive Hybrid Local/Cloud LLM Gateway with Validation-Gated Escalation",
    version="0.1.0",
    lifespan=lifespan,
)


def extract_python_code(content: str) -> str:
    """Extracts python code blocks from markdown, ignoring non-python shell blocks."""
    # 1. Match explicitly tagged python blocks
    py_pattern = r"```(?:python|py)\s*\n(.*?)```"
    py_matches = re.findall(py_pattern, content, re.DOTALL | re.IGNORECASE)
    if py_matches:
        valid_py = [b for b in py_matches if validate_python_ast(b).is_valid_syntax]
        if valid_py:
            return "\n\n".join(valid_py)
        return "\n\n".join(py_matches)

    # 2. Match code blocks excluding bash/shell/text/cmd
    non_py_tags = r"(?:bash|sh|shell|zsh|terminal|cmd|powershell|text|json|yaml|yml|toml|markdown|md|dockerfile)"
    generic_pattern = rf"```(?!{non_py_tags}\b)[a-zA-Z0-9_-]*\s*\n(.*?)```"
    generic_matches = re.findall(generic_pattern, content, re.DOTALL | re.IGNORECASE)
    if generic_matches:
        valid_generic = [b for b in generic_matches if validate_python_ast(b).is_valid_syntax]
        if valid_generic:
            return "\n\n".join(valid_generic)
        return "\n\n".join(generic_matches)

    return content


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint providing runtime configuration status."""
    return HealthResponse(
        status="healthy",
        version="0.1.0",
        routing_strategy=settings.ROUTING_STRATEGY,
        local_model=settings.LOCAL_MODEL,
        cloud_model=settings.CLOUD_MODEL,
        docker_sandbox_enabled=settings.USE_DOCKER_SANDBOX,
        timestamp=time.time(),
    )


@app.post("/v1/chat/completions", response_model=ChatCompletionResponse)
async def chat_completions(
    
    request: ChatCompletionRequest, 
    background_tasks: BackgroundTasks,):

    """
    OpenAI-compatible chat completions proxy endpoint with adaptive routing
    and validation-gated escalation.
    """
    start_total = time.perf_counter()

    # Extract user prompt from messages
    user_prompt = ""
    for msg in reversed(request.messages):
        if msg.role == "user":
            user_prompt = msg.content
            break

    messages_payload = [{"role": m.role, "content": m.content} for m in request.messages]

    # Step 0: Check Semantic Cache (Sub-5ms evaluation)
    if settings.ENABLE_SEMANTIC_CACHE:
        cached_entry = semantic_cache.get(user_prompt)
        if cached_entry:
            total_latency_ms = (time.perf_counter() - start_total) * 1000.0
            telemetry = RoutingMetadata(
                route_chosen="cache",
                routing_strategy=settings.ROUTING_STRATEGY,
                escalated=False,
                validation_passed=True,
                cache_hit=True,
                cache_similarity=cached_entry.similarity,
                total_latency_ms=total_latency_ms,
            )
            saved_tokens = cached_entry.tokens_saved or 150
            cost_saved = calculate_cost_savings("local", 50, saved_tokens)
            log_entry = DecisionLog(
                request_id=f"req-cache-{int(time.time()*1000)}",
                prompt_preview=user_prompt[:80].replace("\n", " "),
                prompt_length=len(user_prompt),
                route_chosen="cache",
                routing_strategy=settings.ROUTING_STRATEGY,
                validation_passed=True,
                escalated=False,
                local_latency_ms=0.0,
                validation_latency_ms=0.0,
                total_latency_ms=total_latency_ms,
                prompt_tokens=50,
                completion_tokens=saved_tokens,
                cost_saved_usd=cost_saved,
            )
            background_tasks.add_task(log_decision_sync, log_entry)

            return ChatCompletionResponse(
                model=f"{cached_entry.model_used} (semantic-cache)",
                choices=[
                    ChatChoice(
                        index=0,
                        message=ChatMessage(role="assistant", content=cached_entry.response_content),
                        finish_reason="stop",
                    )
                ],
                usage=UsageInfo(
                    prompt_tokens=50,
                    completion_tokens=saved_tokens,
                    total_tokens=50 + saved_tokens,
                ),
                autoroute_metadata=telemetry,
            )

    # Step 1: Determine initial target route
    strategy = settings.ROUTING_STRATEGY
    target_route = "local"
    routing_reason = "Default route"

    if strategy == "always_cloud":
        target_route = "cloud"
        routing_reason = "Always cloud strategy"
    elif strategy == "always_local":
        target_route = "local"
        routing_reason = "Always local strategy"
    elif strategy == "heuristic":
        target_route, routing_reason = route_heuristic(user_prompt)
    elif strategy == "adaptive":
        target_route, prob, routing_reason = route_adaptive(user_prompt, 
    threshold=settings.ROUTER_PROBABILITY_THRESHOLD)
    else:
        target_route = "local"

    escalated = False
    validation_passed = None
    local_latency_ms = None
    validation_latency_ms = None
    final_content = ""
    final_model = ""
    prompt_tokens = 0
    completion_tokens = 0

    # Step 2: Route execution
    if target_route == "local":
        try:
            # Send to Local SLM (Ollama)
            local_res = await ollama_client.chat(
                messages=messages_payload,
                temperature=request.temperature or 0.2,
            )
            local_latency_ms = local_res["latency_ms"]
            raw_content = local_res["content"]
            final_model = local_res["model"]
            prompt_tokens = local_res["prompt_tokens"]
            completion_tokens = local_res["completion_tokens"]

            # Step 3: Validation-Gated Escalation
            val_start = time.perf_counter()
            extracted_code = extract_python_code(raw_content)
            ast_result = validate_python_ast(extracted_code)
            validation_latency_ms = (time.perf_counter() - val_start) * 1000.0
            validation_passed = ast_result.is_valid_syntax

            if validation_passed:
                final_content = raw_content
            else:
                # Local validation failed -> Escalate to Cloud
                escalated = True
                cloud_res = await openai_client.chat(
                    messages=messages_payload,
                    temperature=request.temperature or 0.2,
                )
                final_content = cloud_res["content"]
                final_model = f"{cloud_res['model']} (escalated)"
                prompt_tokens += cloud_res["prompt_tokens"]
                completion_tokens += cloud_res["completion_tokens"]

        except Exception as e:
            # Fallback directly to cloud if local model encounters an operational error
            escalated = True
            try:
                cloud_res = await openai_client.chat(
                    messages=messages_payload,
                    temperature=request.temperature or 0.2,
                )
                final_content = cloud_res["content"]
                final_model = f"{cloud_res['model']} (escalated-fallback)"
                prompt_tokens = cloud_res["prompt_tokens"]
                completion_tokens = cloud_res["completion_tokens"]
            except Exception as cloud_err:
                raise HTTPException(
                    status_code=500,
                    detail=f"Both local SLM and cloud escalation failed: {str(e)} | {str(cloud_err)}",
                )
    else:
        # Direct Cloud Route
        cloud_res = await openai_client.chat(
            messages=messages_payload,
            temperature=request.temperature or 0.2,
        )
        final_content = cloud_res["content"]
        final_model = cloud_res["model"]
        prompt_tokens = cloud_res["prompt_tokens"]
        completion_tokens = cloud_res["completion_tokens"]

    total_latency_ms = (time.perf_counter() - start_total) * 1000.0

    telemetry = RoutingMetadata(
        route_chosen=target_route,
        routing_strategy=strategy,
        escalated=escalated,
        validation_passed=validation_passed,
        local_latency_ms=local_latency_ms,
        validation_latency_ms=validation_latency_ms,
        total_latency_ms=total_latency_ms,
    )

    # Record structured decision log in the background (Non-blocking)
    cost_saved = calculate_cost_savings(target_route if not escalated else "cloud", prompt_tokens, completion_tokens)
    log_entry = DecisionLog(
        request_id=f"req-{int(time.time()*1000)}",
        prompt_preview=user_prompt[:80].replace("\n", " "),
        prompt_length=len(user_prompt),
        route_chosen=target_route,
        routing_strategy=strategy,
        validation_passed=validation_passed,
        escalated=escalated,
        local_latency_ms=local_latency_ms,
        validation_latency_ms=validation_latency_ms,
        total_latency_ms=total_latency_ms,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        cost_saved_usd=cost_saved,
    )
    background_tasks.add_task(log_decision_sync, log_entry)

    # Populate semantic cache in background for valid, authentic responses (Anti-Poisoning Guardrail)
    is_simulated = "simulated" in final_model.lower()
    if settings.ENABLE_SEMANTIC_CACHE and final_content and not is_simulated and (validation_passed or not escalated):
        background_tasks.add_task(
            semantic_cache.set,
            user_prompt,
            final_content,
            final_model,
            completion_tokens,
        )

    return ChatCompletionResponse(
        model=final_model,
        choices=[
            ChatChoice(
                index=0,
                message=ChatMessage(role="assistant", content=final_content),
                finish_reason="stop",
            )
        ],
        usage=UsageInfo(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        ),
        autoroute_metadata=telemetry,
    )
