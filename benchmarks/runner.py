"""Automated Benchmark Runner for AutoRoute AI.
Executes standard benchmark datasets (HumanEval / MBPP) against the gateway
and validates generated solutions using the isolated sandbox.
"""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import asyncio
import re
import httpx
from autoroute.validation.sandbox import execute_in_sandbox
from benchmarks.loader import load_humaneval_dataset

GATEWAY_URL = "http://localhost:8000/v1/chat/completions"


def extract_python_code(content: str) -> str:
    """Extracts python code blocks from markdown if present, otherwise returns raw text."""
    pattern = r"```(?:python)?\s*\n(.*?)```"
    matches = re.findall(pattern, content, re.DOTALL)
    if matches:
        return "\n\n".join(matches)
    return content


async def evaluate_problem(problem: dict) -> dict:
    """Sends a single benchmark problem through the gateway and tests the output."""
    task_id = problem["task_id"]
    prompt = problem["prompt"]
    test_code = problem["test"]

    print(f"\n[Evaluating {task_id}]...")

    payload = {
        "messages": [
            {
                "role": "system",
                "content": "You are a code generator. Output ONLY raw Python code inside markdown blocks. No explanations, no tests.",
            },
            {
                "role": "user",
                "content": f"Complete the following Python function:\n\n{prompt}",
            },
        ],
        "temperature": 0.0,  # Greedy decoding for benchmark reproducibility
    }

    # 1. Request send to the gateway
    async with httpx.AsyncClient(timeout=60.0) as client:
        res = await client.post(GATEWAY_URL, json=payload)
        res.raise_for_status()
        data = res.json()

    raw_content = data["choices"][0]["message"]["content"]
    generated_code = extract_python_code(raw_content)
    telemetry = data.get("autoroute_metadata", {})

    # 2. Run Unit Tests inside Sandbox 
    sandbox_res = execute_in_sandbox(
        code=generated_code,
        test_code=test_code,
        timeout_seconds=3.0,
        use_docker=False,
    )

    status = "PASSED ✅" if sandbox_res.passed else "FAILED ❌"

    result = {
        "task_id": task_id,
        "status": status,
        "passed": sandbox_res.passed,
        "route_chosen": telemetry.get("route_chosen"),
        "total_latency_ms": telemetry.get("total_latency_ms"),
        "sandbox_duration_ms": sandbox_res.duration_ms,
        "error": sandbox_res.stderr if not sandbox_res.passed else None,
    }

    print(f"Result: {status} | Route: {result['route_chosen']} | Latency: {result['total_latency_ms']:.1f}ms")
    return result


async def main():
    print("=" * 60)
    print("🚀 AutoRoute AI - HumanEval Benchmark Pipeline")
    print("=" * 60)

    # Load HumanEval 1st Question
    dataset = load_humaneval_dataset(limit=5)
    print(f"Loaded {len(dataset)} problem(s). Starting execution...")

    results = []
    for problem in dataset:
        res = await evaluate_problem(problem)
        results.append(res)

    print("\n" + "=" * 60)
    print("📊 BENCHMARK SUMMARY")
    print("=" * 60)
    passed_count = sum(1 for r in results if r["passed"])
    print(f"Total: {len(results)} | Passed: {passed_count} | Pass@1: {(passed_count/len(results))*100:.1f}%\n")


if __name__ == "__main__":
    asyncio.run(main())