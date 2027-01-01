"""Automated Benchmark Runner for AutoRoute AI.
Executes standard benchmark datasets (HumanEval / MBPP) against the gateway
and validates generated solutions using the isolated sandbox.
"""

import argparse
import asyncio
import json
import re
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import httpx
from autoroute.validation.sandbox import execute_in_sandbox
from benchmarks.loader import load_humaneval_dataset

GATEWAY_URL = "http://localhost:8000/v1/chat/completions"
HELDOUT_IDS_FILE = ROOT_DIR / "models" / "humaneval_heldout_ids.json"
HELDOUT_OUTPUT_FILE = ROOT_DIR / "data" / "humaneval_ml_router_heldout.jsonl"
ALL_OUTPUT_FILE = ROOT_DIR / "data" / "humaneval_ml_router.jsonl"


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
    entry_point = problem.get("entry_point", "")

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

    # HumanEval defines `def check(candidate):` without calling it; invoke `check(entry_point)`
    full_test_code = f"{test_code}\n\ncheck({entry_point})\n" if entry_point else test_code

    # 2. Run Unit Tests inside Sandbox
    sandbox_res = execute_in_sandbox(
        code=generated_code,
        test_code=full_test_code,
        timeout_seconds=3.0,
        use_docker=False,
    )

    passed = bool(sandbox_res.passed)
    route_chosen = telemetry.get("route_chosen", "unknown")
    escalated = bool(telemetry.get("escalated", False))
    total_time_ms = float(telemetry.get("total_latency_ms") or 0.0)
    sandbox_status = "PASS" if passed else "FAIL"

    # Separate Semantic Cache hits from actual Cloud escalations
    status_icon = "✅ PASS" if passed else "❌ FAIL"
    if route_chosen == "cache":
        route_icon = "⚡ CACHE"
    elif route_chosen == "local" and not escalated:
        route_icon = "⚡ LOCAL"
    else:
        route_icon = "☁️ CLOUD"

    result = {
        "task_id": task_id,
        "entry_point": entry_point,
        "prompt": prompt,
        "passed": passed,
        "route_chosen": route_chosen,
        "escalated": escalated,
        "total_latency_ms": total_time_ms,
        "sandbox_duration_ms": sandbox_res.duration_ms,
        "error": sandbox_res.stderr.strip().splitlines()[-1] if (not passed and sandbox_res.stderr.strip()) else None,
    }

    print(f"   -> Result: {status_icon} | Route: {route_icon} | Latency: {total_time_ms:.1f}ms | Sandbox: {sandbox_status}")
    return result


async def main(split: str = "heldout", limit: int = 164):
    print("=" * 60)
    print(f"🚀 AutoRoute AI - HumanEval Benchmark Pipeline (split={split})")
    print("=" * 60)

    dataset = load_humaneval_dataset(limit=limit)

    if split == "heldout":
        if not HELDOUT_IDS_FILE.exists():
            raise FileNotFoundError(
                f"{HELDOUT_IDS_FILE} not found. Run `python src/autoroute/router/train.py` "
                "first to generate held-out test task IDs without train/test leakage."
            )
        heldout_ids = set(json.loads(HELDOUT_IDS_FILE.read_text(encoding="utf-8")).get("heldout_task_ids", []))
        dataset = [p for p in dataset if p["task_id"] in heldout_ids]
        output_file = HELDOUT_OUTPUT_FILE
    else:
        print("⚠️  [Warning] split='all' includes tasks used to train models/router.joblib (in-sample leakage).")
        output_file = ALL_OUTPUT_FILE

    print(f"Loaded {len(dataset)} problem(s). Starting execution...")

    output_file.parent.mkdir(parents=True, exist_ok=True)
    results = []

    with open(output_file, "w", encoding="utf-8") as f:
        for problem in dataset:
            res = await evaluate_problem(problem)
            results.append(res)
            f.write(json.dumps(res) + "\n")
            f.flush()

    print("\n" + "=" * 60)
    print("📊 BENCHMARK SUMMARY")
    print("=" * 60)
    if not results:
        print("No matching benchmark tasks evaluated.\n")
        return

    passed_count = sum(1 for r in results if r["passed"])
    local_results = [r for r in results if r["route_chosen"] == "local"]
    local_passed = sum(1 for r in local_results if r["passed"])
    cloud_count = len(results) - len(local_results)

    print(f"Split              : {split}")
    print(f"Total Tasks        : {len(results)}")
    print(f"Local Routed       : {len(local_results)}/{len(results)} ({(len(local_results)/len(results))*100:.1f}%)")
    print(f"Cloud Escalated    : {cloud_count}/{len(results)} ({(cloud_count/len(results))*100:.1f}%)")
    if local_results:
        print(f"Local Pass@1 Rate  : {local_passed}/{len(local_results)} ({(local_passed/len(local_results))*100:.1f}%) [Baseline was 68.3%]")
    print(f"Overall Passed     : {passed_count}/{len(results)} ({(passed_count/len(results))*100:.1f}%)")
    print(f"Saved dataset to   : {output_file}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run HumanEval benchmark against AutoRoute AI gateway.")
    parser.add_argument(
        "--split",
        choices=["heldout", "all"],
        default="heldout",
        help="Evaluate strictly on held-out test split (default, leak-free) or all 164 tasks.",
    )
    parser.add_argument("--limit", type=int, default=164, help="Max tasks to load from HumanEval before filtering.")
    args = parser.parse_args()
    asyncio.run(main(split=args.split, limit=args.limit))