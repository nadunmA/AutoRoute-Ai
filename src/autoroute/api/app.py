import asyncio
import json
import logging
import random
import time
import uuid
from contextlib import asynccontextmanager
from typing import Optional

import httpx
from fastapi import BackgroundTasks, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse

from autoroute.api.schemas import (
    ChatChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    HealthResponse,
    RoutingMetadata,
    UsageInfo,
)
from autoroute.cache.semantic_cache import SemanticCache
from autoroute.core.config import settings
from autoroute.core.logger import (
    DecisionLog,
    DecisionReason,
    ShadowAuditLog,
    calculate_cost_savings,
    log_decision_sync,
    log_shadow_audit_sync,
)
from autoroute.providers.ollama_client import OllamaClient
from autoroute.providers.openai_client import CloudConfigurationError, OpenAIClient
from autoroute.router.adaptive_brain import adaptive_brain
from autoroute.router.heuristics import route_heuristic
from autoroute.validation.detector import detect_language, extract_code_by_language
from autoroute.validation.polyglot import validate_polyglot_syntax


logger = logging.getLogger("autoroute.gateway")
_background_shadow_tasks: set = set()

ollama_client = OllamaClient()
openai_client = OpenAIClient()
semantic_cache = SemanticCache()


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Pre-warm semantic cache embedding model for sub-5ms lookups
    semantic_cache.warmup()
    yield
    await ollama_client.close()


app = FastAPI(
    title="AutoRoute AI Gateway",
    description="Adaptive Hybrid Local/Cloud LLM Gateway with Validation-Gated Escalation",
    version="0.2.0",
    lifespan=lifespan,
)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """Returns clean OpenAI-compatible 422 JSON for malformed payloads."""
    return JSONResponse(
        status_code=422,
        content={
            "error": {
                "message": f"Invalid request payload: {exc.errors()[0].get('msg', 'Malformed JSON')}",
                "type": "invalid_request_error",
                "code": 422,
            }
        },
    )


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Prevents raw Python tracebacks from leaking to clients on unexpected errors."""
    return JSONResponse(
        status_code=500,
        content={
            "error": {
                "message": f"Internal AutoRoute Gateway error: {type(exc).__name__}",
                "type": "gateway_error",
                "code": 500,
            }
        },
    )


def _extract_text_content(content) -> str:
    """Safely extracts plain text from string or OpenAI multimodal array content."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            item.get("text", "")
            for item in content
            if isinstance(item, dict) and item.get("type") == "text"
        )
    return str(content or "")


def _format_provider_error(err: Exception, provider_name: str = "Cloud") -> HTTPException:
    """Translates upstream provider exceptions into actionable HTTP responses."""
    if isinstance(err, CloudConfigurationError):
        return HTTPException(status_code=401, detail=str(err))
    if isinstance(err, httpx.TimeoutException):
        return HTTPException(
            status_code=504,
            detail=f"{provider_name} provider timed out. Increase timeout in autoroute.yaml or check connectivity.",
        )
    if isinstance(err, httpx.HTTPStatusError):
        code = err.response.status_code
        if code == 401:
            return HTTPException(
                status_code=401,
                detail=f"{provider_name} authentication failed (401). Verify OPENAI_API_KEY in .env.",
            )
        if code == 429:
            return HTTPException(
                status_code=429,
                detail=f"{provider_name} rate limit exceeded (429). Please retry shortly.",
            )
        if code == 404:
            return HTTPException(
                status_code=404,
                detail=f"Configured {provider_name} model not found (404). Run `autoroute doctor` to inspect.",
            )
        return HTTPException(
            status_code=code,
            detail=f"{provider_name} HTTP error ({code}): {err.response.text[:200]}",
        )

    return HTTPException(status_code=502, detail=f"{provider_name} error: {str(err)}")


def _should_shadow_audit(strategy: str, decision_reason: str, has_tools: bool) -> bool:
    """Determines whether a pre-routed Cloud request should be shadow-audited locally."""
    if not settings.ENABLE_SHADOW_AUDIT:
        return False
    if has_tools or strategy == "always_cloud" or decision_reason != "pre_routed_cloud":
        return False
    return random.random() < settings.SHADOW_AUDIT_RATE


async def run_shadow_audit(
    user_prompt: str,
    messages_payload: list,
    detected_lang: str,
    temperature: float,
    request_id: str,
    client=None,
    brain=None,
    cache=None,
    log_path=None,
) -> Optional[ShadowAuditLog]:
    """Runs local SLM + AST validation in the background to detect over-escalated Cloud requests."""
    audit_client = client or ollama_client
    audit_brain = brain or adaptive_brain
    audit_cache = cache or semantic_cache

    try:
        local_res = await audit_client.chat(
            messages=messages_payload,
            temperature=temperature,
        )
        extracted_code = extract_code_by_language(local_res["content"], detected_lang)
        val_result = validate_polyglot_syntax(extracted_code, detected_lang)
        over_escalated = bool(val_result.is_valid_syntax)

        if over_escalated:
            audit_brain.learn_from_feedback(user_prompt, True)
            reason = DecisionReason.SHADOW_OVER_ESCALATED
        else:
            audit_brain.learn_from_feedback(user_prompt, False)
            audit_cache.record_failure(user_prompt, detected_lang, "shadow_ast_fail")
            reason = DecisionReason.SHADOW_CONFIRMED_CLOUD

        audit_entry = ShadowAuditLog(
            request_id=request_id,
            prompt_preview=user_prompt[:80].replace("\n", " "),
            detected_language=detected_lang,
            local_model=local_res.get("model", settings.LOCAL_MODEL),
            local_ast_valid=over_escalated,
            over_escalated=over_escalated,
            local_latency_ms=float(local_res.get("latency_ms", 0.0)),
            brain_generation_after=audit_brain.generation,
            decision_reason=reason,
        )
        log_shadow_audit_sync(audit_entry, log_path=log_path)
        return audit_entry
    except Exception as exc:
        logger.debug("Shadow audit skipped for %s: %s", request_id, exc)
        return None


def _format_sse_chunk(
    chunk_id: str,
    created: int,
    model: str,
    content: str = "",
    finish_reason=None,
) -> str:
    """Formats a single OpenAI-compatible Server-Sent Event (SSE) chunk."""
    payload = {
        "id": chunk_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [
            {
                "index": 0,
                "delta": {"content": content} if content else {},
                "finish_reason": finish_reason,
            }
        ],
    }
    return f"data: {json.dumps(payload)}\n\n"


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint providing runtime configuration status."""
    return HealthResponse(
        status="healthy",
        version="0.2.0",
        routing_strategy=settings.ROUTING_STRATEGY,
        local_model=settings.LOCAL_MODEL,
        cloud_model=settings.CLOUD_MODEL,
        docker_sandbox_enabled=settings.USE_DOCKER_SANDBOX,
        timestamp=time.time(),
    )


@app.post("/v1/chat/completions", response_model=ChatCompletionResponse)
async def chat_completions(
    request: ChatCompletionRequest,
    background_tasks: BackgroundTasks,
):
    """
    OpenAI-compatible chat completions proxy endpoint with adaptive routing,
    SSE streaming (incl. native tool_calls passthrough), and validation-gated escalation.
    """
    start_total = time.perf_counter()

    # Extract user prompt safely (supports both string & IDE multimodal list payloads)
    user_prompt = ""
    for msg in reversed(request.messages):
        if msg.role == "user":
            user_prompt = _extract_text_content(msg.content)
            break

    detected_lang = detect_language(user_prompt)
    messages_payload = [
        {"role": m.role, "content": _extract_text_content(m.content)}
        for m in request.messages
    ]
    cloud_messages_payload = [m.model_dump(exclude_none=True) for m in request.messages]
    cache_context_hash = SemanticCache.compute_context_hash(messages_payload)

    # Step 0: Check Semantic Cache (Sub-5ms evaluation, scoped by system/history context, bypass if tools requested)
    if settings.ENABLE_SEMANTIC_CACHE and not request.tools:
        cached_entry = semantic_cache.get(user_prompt, context_hash=cache_context_hash)
        if cached_entry:
            total_latency_ms = (time.perf_counter() - start_total) * 1000.0
            saved_tokens = cached_entry.tokens_saved or 150
            cost_saved = calculate_cost_savings("cache", 50, saved_tokens)
            log_entry = DecisionLog(
                request_id=f"req-cache-{int(time.time()*1000)}",
                prompt_preview=user_prompt[:80].replace("\n", " "),
                prompt_length=len(user_prompt),
                route_chosen="cache",
                routing_strategy=settings.ROUTING_STRATEGY,
                decision_reason="cache_hit",
                brain_generation=adaptive_brain.generation,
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

            if request.stream:
                async def stream_cached():
                    cid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
                    ts = int(time.time())
                    model_name = f"{cached_entry.model_used} (semantic-cache)"
                    yield _format_sse_chunk(cid, ts, model_name, cached_entry.response_content)
                    yield _format_sse_chunk(cid, ts, model_name, "", finish_reason="stop")
                    yield "data: [DONE]\n\n"

                return StreamingResponse(stream_cached(), media_type="text/event-stream")

            telemetry = RoutingMetadata(
                route_chosen="cache",
                routing_strategy=settings.ROUTING_STRATEGY,
                detected_language=detected_lang,
                escalated=False,
                validation_passed=True,
                cache_hit=True,
                cache_similarity=cached_entry.similarity,
                total_latency_ms=total_latency_ms,
            )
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
    decision_reason = "local_accepted"

    if request.tools or request.tool_choice is not None:
        target_route = "cloud"
        routing_reason = "IDE tool-calling payload pre-routed to Cloud"
        decision_reason = "pre_routed_tools"
    elif strategy == "always_cloud":
        target_route = "cloud"
        routing_reason = "Always cloud strategy"
        decision_reason = "pre_routed_cloud"
    elif strategy == "always_local":
        target_route = "local"
        routing_reason = "Always local strategy"
        decision_reason = "pre_routed_local"
    elif strategy == "heuristic":
        target_route, routing_reason = route_heuristic(user_prompt)
        decision_reason = "pre_routed_local" if target_route == "local" else "pre_routed_cloud"
    elif strategy == "adaptive":
        target_route, prob, routing_reason, decision_reason = adaptive_brain.decide_route(
            user_prompt,
            threshold=settings.ROUTER_PROBABILITY_THRESHOLD,
            cache=semantic_cache,
        )
    else:
        target_route = "local"

    # Step 1.5: SSE Streaming Mode (Upfront Routing + Raw Cloud tool_calls Passthrough)
    if request.stream:
        async def event_generator():
            cid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
            ts = int(time.time())
            collected_tokens = []
            used_model = settings.LOCAL_MODEL if target_route == "local" else settings.CLOUD_MODEL
            stream_escalated = False
            raw_done_sent = False

            try:
                if target_route == "local":
                    try:
                        async for token in ollama_client.chat_stream(
                            messages=messages_payload,
                            temperature=request.temperature or 0.2,
                        ):
                            collected_tokens.append(token)
                            yield _format_sse_chunk(cid, ts, used_model, token)
                    except Exception:
                        # Fallback to Cloud if Ollama fails to connect or stream
                        stream_escalated = True
                        used_model = f"{settings.CLOUD_MODEL} (escalated-stream)"
                        async for raw_line in openai_client.chat_stream_raw(
                            messages=cloud_messages_payload,
                            temperature=request.temperature or 0.2,
                            tools=request.tools,
                            tool_choice=request.tool_choice,
                        ):
                            collected_tokens.append(" ")
                            if "[DONE]" in raw_line:
                                raw_done_sent = True
                            yield raw_line
                else:
                    async for raw_line in openai_client.chat_stream_raw(
                        messages=cloud_messages_payload,
                        temperature=request.temperature or 0.2,
                        tools=request.tools,
                        tool_choice=request.tool_choice,
                    ):
                        collected_tokens.append(" ")
                        if "[DONE]" in raw_line:
                            raw_done_sent = True
                        yield raw_line
            except Exception as stream_err:
                err_http = _format_provider_error(stream_err, "Upstream")
                err_payload = {
                    "error": {
                        "message": err_http.detail,
                        "type": "stream_error",
                        "code": err_http.status_code,
                    }
                }
                yield f"data: {json.dumps(err_payload)}\n\n"
            finally:
                if not raw_done_sent:
                    yield _format_sse_chunk(cid, ts, used_model, "", finish_reason="stop")
                    yield "data: [DONE]\n\n"

                stream_latency_ms = (time.perf_counter() - start_total) * 1000.0
                approx_prompt_tok = max(1, len(user_prompt.split()) * 2)
                approx_comp_tok = max(1, len(collected_tokens))
                eff_route = "cloud" if stream_escalated else target_route
                log_entry = DecisionLog(
                    request_id=f"req-stream-{int(time.time()*1000)}",
                    prompt_preview=user_prompt[:80].replace("\n", " "),
                    prompt_length=len(user_prompt),
                    route_chosen=eff_route,
                    routing_strategy=f"{strategy}-stream",
                    decision_reason=decision_reason,
                    brain_generation=adaptive_brain.generation,
                    validation_passed=None,
                    escalated=stream_escalated,
                    local_latency_ms=stream_latency_ms if eff_route == "local" else None,
                    validation_latency_ms=0.0,
                    total_latency_ms=stream_latency_ms,
                    prompt_tokens=approx_prompt_tok,
                    completion_tokens=approx_comp_tok,
                    cost_saved_usd=calculate_cost_savings(eff_route, approx_prompt_tok, approx_comp_tok),
                )
                log_decision_sync(log_entry)

                if eff_route == "cloud" and _should_shadow_audit(
                    strategy, decision_reason, bool(request.tools)
                ):
                    task = asyncio.create_task(
                        run_shadow_audit(
                            user_prompt=user_prompt,
                            messages_payload=messages_payload,
                            detected_lang=detected_lang,
                            temperature=request.temperature or 0.2,
                            request_id=log_entry.request_id,
                        )
                    )
                    _background_shadow_tasks.add(task)
                    task.add_done_callback(_background_shadow_tasks.discard)

        return StreamingResponse(event_generator(), media_type="text/event-stream")

    # Step 2: Non-Streaming Route Execution (with AST Validation-Gated Escalation)
    escalated = False
    validation_passed = None
    local_latency_ms = None
    validation_latency_ms = None
    final_content = ""
    final_model = ""
    prompt_tokens = 0
    completion_tokens = 0

    if target_route == "local":
        try:
            local_res = await ollama_client.chat(
                messages=messages_payload,
                temperature=request.temperature or 0.2,
            )
            local_latency_ms = local_res["latency_ms"]
            raw_content = local_res["content"]
            final_model = local_res["model"]
            prompt_tokens = local_res["prompt_tokens"]
            completion_tokens = local_res["completion_tokens"]

            # Step 3: Validation-Gated Escalation (Polyglot)
            val_start = time.perf_counter()
            extracted_code = extract_code_by_language(raw_content, detected_lang)
            val_result = validate_polyglot_syntax(extracted_code, detected_lang)
            validation_latency_ms = (time.perf_counter() - val_start) * 1000.0
            validation_passed = val_result.is_valid_syntax

            if validation_passed:
                final_content = raw_content
                decision_reason = "canary_probe_passed" if decision_reason == "canary_probe" else "local_accepted"
                background_tasks.add_task(adaptive_brain.learn_from_feedback, user_prompt, True)
            else:
                escalated = True
                decision_reason = "escalated_ast_fail"
                background_tasks.add_task(adaptive_brain.learn_from_feedback, user_prompt, False)
                background_tasks.add_task(semantic_cache.record_failure, user_prompt, detected_lang, "ast_fail")
                cloud_res = await openai_client.chat(
                    messages=cloud_messages_payload,
                    temperature=request.temperature or 0.2,
                    tools=request.tools,
                    tool_choice=request.tool_choice,
                )
                final_content = cloud_res["content"]
                final_model = f"{cloud_res['model']} (escalated)"
                prompt_tokens += cloud_res["prompt_tokens"]
                completion_tokens += cloud_res["completion_tokens"]

        except Exception as local_err:
            escalated = True
            decision_reason = "escalated_local_error"
            try:
                cloud_res = await openai_client.chat(
                    messages=cloud_messages_payload,
                    temperature=request.temperature or 0.2,
                    tools=request.tools,
                    tool_choice=request.tool_choice,
                )
                final_content = cloud_res["content"]
                final_model = f"{cloud_res['model']} (escalated-fallback)"
                prompt_tokens = cloud_res["prompt_tokens"]
                completion_tokens = cloud_res["completion_tokens"]
            except Exception as cloud_err:
                if isinstance(cloud_err, CloudConfigurationError):
                    raise HTTPException(
                        status_code=401,
                        detail=f"Local SLM failed ({local_err}) and {cloud_err}",
                    )
                raise HTTPException(
                    status_code=500,
                    detail=f"Both local SLM and cloud escalation failed: {str(local_err)} | {str(cloud_err)}",
                )
    else:
        # Direct Cloud Route
        try:
            cloud_res = await openai_client.chat(
                messages=cloud_messages_payload,
                temperature=request.temperature or 0.2,
                tools=request.tools,
                tool_choice=request.tool_choice,
            )
            final_content = cloud_res["content"]
            final_model = cloud_res["model"]
            prompt_tokens = cloud_res["prompt_tokens"]
            completion_tokens = cloud_res["completion_tokens"]
        except Exception as cloud_err:
            raise _format_provider_error(cloud_err, "Cloud")

    total_latency_ms = (time.perf_counter() - start_total) * 1000.0

    telemetry = RoutingMetadata(
        route_chosen=target_route,
        routing_strategy=strategy,
        detected_language=detected_lang,
        escalated=escalated,
        validation_passed=validation_passed,
        local_latency_ms=local_latency_ms,
        validation_latency_ms=validation_latency_ms,
        total_latency_ms=total_latency_ms,
    )

    cost_saved = calculate_cost_savings(
        target_route if not escalated else "cloud",
        prompt_tokens,
        completion_tokens,
    )
    log_entry = DecisionLog(
        request_id=f"req-{int(time.time()*1000)}",
        prompt_preview=user_prompt[:80].replace("\n", " "),
        prompt_length=len(user_prompt),
        route_chosen=target_route,
        routing_strategy=strategy,
        decision_reason=decision_reason,
        brain_generation=adaptive_brain.generation,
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

    if target_route == "cloud" and not escalated and _should_shadow_audit(
        strategy, decision_reason, bool(request.tools)
    ):
        background_tasks.add_task(
            run_shadow_audit,
            user_prompt,
            messages_payload,
            detected_lang,
            request.temperature or 0.2,
            log_entry.request_id,
        )

    is_simulated = "simulated" in final_model.lower()
    if (
        settings.ENABLE_SEMANTIC_CACHE
        and final_content
        and not is_simulated
        and not request.tools
        and (validation_passed or not escalated)
    ):
        background_tasks.add_task(
            semantic_cache.set,
            user_prompt,
            final_content,
            final_model,
            completion_tokens,
            None,
            cache_context_hash,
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