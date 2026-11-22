"""Automated Benchmark Runner for Google MBPP (Mostly Basic Python Problems).
Evaluates AutoRoute AI's ML Router against unseen, out-of-distribution prompts
and validates output using the isolated sandbox.
"""
import asyncio
import json
import re
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import httpx
from autoroute.validation.sandbox import execute_in_sandbox
from benchmarks.loader import load_mbpp_dataset

GATEWAY_URL = "http://localhost:8000/v1/chat/completions"
OUTPUT_FILE = ROOT_DIR / "data" / "mbpp_ml_router.jsonl"

def extract_python_code(content: str) -> str:
    """Extracts python code blocks from markdown if present, otherwise returns raw text."""
    pattern = r"```(?:python)?\s*\n(.*?)```"
    matches = re.findall(pattern, content, re.DOTALL)
    if matches:
        return "\n\n".join(matches)
    return content

async def evaluate_mbpp_problem(problem: dict) -> dict:
    """Sends a single MBPP problem through the gateway and tests the output in sandbox."""
    task_id = problem["task_id"]
    prompt = problem["prompt"]
    test_list = problem.get("test_list", [])
    setup_code = problem.get("test_setup_code", "")

    print(f"\n[Evaluating {task_id}]...")

    sample_test = test_list[0] if test_list else ""
    user_prompt = (
        f"{prompt}\n\n"
        f"Example assertion to satisfy: `{sample_test}`\n"
        f"Write ONLY the complete Python function solving this problem."
    )

    payload = {
        "messages": [
            {
                "role": "system",
                "content": "You are an expert Python programmer. Write ONLY raw Python code inside markdown blocks. No explanations, no tests.",
            },
            {
                "role": "user",
                "content": user_prompt,  
            },
        ],

        "temperature": 0.2,
    }

    start_client_time = time.perf_counter()
    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            res = await client.post(GATEWAY_URL, json=payload)
            res.raise_for_status()
            data = res.json()

    except Exception as e:
        print(f"❌ Error communicating with gateway: {e}")
        return {
            "task_id": task_id,
            "passed": False,
            "error": str(e),
            "route_chosen": "failed_call",
        }
    
    total_time_ms = (time.perf_counter() - start_client_time) * 1000.0
    generated_content = data["choices"][0]["message"]["content"]
    code_to_test = extract_python_code(generated_content)

    meta = data.get("autoroute_metadata", {})
    route_chosen = meta.get("route_chosen", "unknown")
    escalated = meta.get("escalated", False)
    ast_passed = meta.get("validation_passed", False)
    detected_lang = meta.get("detected_language", "python")

    # Combine: (Setup Code) + (Generated Code) + (Assert Test Statements)
    tests_joined = "\n".join(test_list)
    full_script = f"{setup_code}\n\n{code_to_test}\n\n{tests_joined}\n"

    # Execute inside isolated execution sandbox
    sandbox_res = execute_in_sandbox(full_script, timeout_seconds=3.0)
    passed = getattr(sandbox_res, "passed", False)
    err_msg = (
        getattr(sandbox_res, "error", None)
        or getattr(sandbox_res, "error_message", None)
        or getattr(sandbox_res, "stderr", None)
        or "FAIL"
    )
    sandbox_status = "PASS" if passed else str(err_msg)

    status_icon = "✅ PASS" if passed else "❌ FAIL"
    route_icon = "⚡ LOCAL" if (route_chosen == "local" and not escalated) else "☁️ CLOUD"
    print(f"   -> Result: {status_icon} | Route: {route_icon} | Latency: {total_time_ms:.1f}ms | Sandbox: {sandbox_status}")

    return {
        "task_id": task_id,
        "prompt": prompt,
        "passed": passed,
        "sandbox_status": sandbox_status,
        "sandbox_error": None if passed else str(err_msg),
        "route_chosen": route_chosen,
        "escalated": escalated,
        "ast_validation_passed": ast_passed,
        "detected_language": detected_lang,
        "total_latency_ms": total_time_ms,
        "model_used": data.get("model", ""),
        "tokens": data.get("usage", {}).get("total_tokens", 0),
        "code_snippet": code_to_test[:150],
    }

async def run_mbpp_benchmark(limit: int = 50):
    print("=" * 65)
    print("🧪 AutoRoute AI - Google MBPP Out-of-Distribution Benchmark")
    print(f"   Gateway Target: {GATEWAY_URL}")
    print(f"   Output Log: {OUTPUT_FILE}")
    print(f"   Evaluation Limit: {limit} tasks")
    print("=" * 65)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    print("Fetching MBPP dataset from Hugging Face...")
    problems = load_mbpp_dataset(limit=limit)
    print(f"Loaded {len(problems)} MBPP benchmark tasks.")

    results = []
    passed_count = 0
    local_routed_count = 0
    cache_hit_count = 0
    cloud_routed_count = 0

    for prob in problems:
        res = await evaluate_mbpp_problem(prob)
        results.append(res)
        if res["passed"]:
            passed_count += 1

        route = res.get("route_chosen")
        if route == "cache":
            cache_hit_count += 1
        elif route == "local" and not res.get("escalated"):
            local_routed_count += 1
        else:
            cloud_routed_count += 1

        # Save telemetry sequentially so no data is lost
        with open(OUTPUT_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(res) + "\n")

    # Summary
    total = len(results)
    pass_rate = (passed_count / total) * 100 if total > 0 else 0
    zero_cost_count = local_routed_count + cache_hit_count
    zero_cost_pct = (zero_cost_count / total) * 100 if total > 0 else 0

    print("\n" + "=" * 65)
    print("📊 MBPP BENCHMARK SUMMARY (OUT-OF-DISTRIBUTION)")
    print("=" * 65)
    print(f"Total Evaluated        : {total}")
    print(f"Overall Pass@1 Rate    : {passed_count}/{total} ({pass_rate:.1f}%)")
    print(f"Local SLM Routed       : {local_routed_count}/{total} ({(local_routed_count/total)*100:.1f}%)")
    print(f"Semantic Cache Hits    : {cache_hit_count}/{total} ({(cache_hit_count/total)*100:.1f}%)")
    print(f"Total $0 Cost Offload  : {zero_cost_count}/{total} ({zero_cost_pct:.1f}%)")
    print(f"Cloud Escalation       : {cloud_routed_count}/{total} ({(cloud_routed_count/total)*100:.1f}%)")
    print("=" * 65)
    print(f"✅ Telemetry saved to: {OUTPUT_FILE}")

if __name__ == "__main__":
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    asyncio.run(run_mbpp_benchmark(limit=limit))