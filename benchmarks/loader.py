"""Benchmark loader for HumanEval and MBPP datasets."""

from typing import Dict, List, Optional


def load_humaneval_dataset(limit: Optional[int] = None) -> List[Dict]:
    """
    Loads HumanEval dataset from Hugging Face datasets hub.
    Falls back to a built-in verification sample if network access is restricted.
    """
    try:
        from datasets import load_dataset
        
        ds = load_dataset("openai/openai_humaneval", split="test")
        
        records = []
        for row in ds:
            records.append({
                "task_id": row["task_id"],
                "prompt": row["prompt"],
                "entry_point": row["entry_point"],
                "test": row["test"],
                "canonical_solution": row.get("canonical_solution", ""),
            })
            if limit and len(records) >= limit:
                break
        return records
    except Exception as e:
        print(f"[Warning] Could not load HumanEval from Hugging Face ({e}). Using verification sample.")
        return [
            {
                "task_id": "HumanEval/0",
                "prompt": "def has_close_elements(numbers: list[float], threshold: float) -> bool:\n    \"\"\" Check if in given list of numbers, are any two numbers closer to each other than\n    given threshold.\n    >>> has_close_elements([1.0, 2.0, 3.0], 0.5)\n    False\n    >>> has_close_elements([1.0, 2.8, 3.0, 4.0, 5.0, 2.0], 0.3)\n    True\n    \"\"\"\n",
                "entry_point": "has_close_elements",
                "test": "def check(candidate):\n    assert candidate([1.0, 2.0, 3.9, 4.0, 5.0, 2.2], 0.3) == True\n    assert candidate([1.0, 2.0, 3.9, 4.0, 5.0, 2.2], 0.05) == False\ncheck(has_close_elements)\n",
                "canonical_solution": "    for idx, elem in enumerate(numbers):\n        for idx2, elem2 in enumerate(numbers):\n            if idx != idx2:\n                distance = abs(elem - elem2)\n                if distance < threshold:\n                    return True\n    return False\n",
            }
        ]


def load_mbpp_dataset(limit: Optional[int] = None) -> List[Dict]:
    """
    Loads Google MBPP (Mostly Basic Python Problems) dataset from Hugging Face hub.
    Falls back to a built-in sample if network access is restricted.
    """
    try:
        from datasets import load_dataset
        ds = load_dataset("google-research-datasets/mbpp", "sanitized", split="test")
        records = []
        for row in ds:
            prompt_text = row.get("prompt") or row.get("text", "")
            records.append({
                "task_id": f"MBPP/{row['task_id']}",
                "prompt": prompt_text,
                "test_list": row.get("test_list", []),
                "test_setup_code": row.get("test_setup_code", ""),
                "code": row.get("code", ""),
            })
            if limit and len(records) >= limit:
                break
        return records
    except Exception as e:
        print(f"[Warning] Could not load MBPP from Hugging Face ({e}). Using verification sample.")
        return [
            {
                "task_id": "MBPP/1",
                "prompt": "Write a function to find the minimum cost path to reach (m, n) from (0, 0) for the given cost matrix.",
                "test_list": [
                    "assert min_cost([[1, 2, 3], [4, 8, 2], [1, 5, 3]], 2, 2) == 8",
                    "assert min_cost([[2, 3, 4], [5, 9, 3], [2, 6, 4]], 2, 2) == 12"
                ],
                "test_setup_code": "",
                "code": "",
            }
        ]


if __name__ == "__main__":
    print("Testing HumanEval loader...")
    samples = load_humaneval_dataset(limit=2)
    print(f"Loaded {len(samples)} problem(s). Sample task_id: {samples[0]['task_id']}")
