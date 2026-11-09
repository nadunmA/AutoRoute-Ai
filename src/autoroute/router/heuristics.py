from typing import Tuple


def route_heuristic(prompt: str) -> Tuple[str, str]:
    """
    Baseline Heuristic Router (Approach D from Project Plan):
    Evaluates prompt complexity based on deterministic rules and heuristics.
    Returns: (target_route, reason) where target_route is either 'local' or 'cloud'.
    """
    prompt_lower = prompt.lower()
    char_count = len(prompt)
    line_count = len(prompt.splitlines())

    # Indicators of high complexity that typically exceed 1.5B model capacity
    complex_keywords = [
        "asyncio", "multiprocessing", "concurrency", "threadpool",
        "metaclass", "abstractmethod", "distributed", "compiler",
        "backtracking", "dynamic programming", "np-hard",
        "red-black tree", "segment tree", "dijkstra", "a* search",
        "microservice", "fastapi app", "architecture"
    ]

    for kw in complex_keywords:
        if kw in prompt_lower:
            return "cloud", f"Complex keyword match: '{kw}'"

    # Very long prompts usually contain complex specifications or long context
    if char_count > 1500 or line_count > 50:
        return "cloud", f"Prompt length threshold exceeded ({char_count} chars, {line_count} lines)"

    # Short to medium snippet generation, single functions, unit tests -> suitable for local SLM
    return "local", "Prompt length and vocabulary suitable for local SLM"
