"""Real-World Coding Eval & Threshold Calibration Harness for AutoRoute AI.

Sweeps routing confidence thresholds across 120 real-world IDE prompts
(boilerplate, unit tests, refactoring, debugging, architecture) to measure
Precision, Recall, F1, Local Offload %, and Estimated Monthly Cost Savings.
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List

from rich import box
from rich.console import Console
from rich.table import Table

from autoroute.router.ml_router import route_adaptive

EVAL_PATH = Path("data/realworld_eval.jsonl")
THRESHOLDS = [0.35, 0.45, 0.50, 0.55, 0.65]


def load_eval_set() -> List[Dict]:
    if not EVAL_PATH.exists():
        raise FileNotFoundError(
            f"{EVAL_PATH} not found. Run `python data/generate_realworld_eval.py` first."
        )
    with open(EVAL_PATH, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def evaluate_threshold(dataset: List[Dict], threshold: float) -> Dict:
    tp = fp = tn = fn = 0
    local_routed = 0

    for item in dataset:
        pred_route, prob, _ = route_adaptive(item["prompt"], threshold=threshold)
        expected = item["expected_route"]

        if pred_route == "local":
            local_routed += 1
            if expected == "local":
                tp += 1
            else:
                fp += 1  # Hard prompt sent to local (risk of escalation/failure)
        else:
            if expected == "cloud":
                tn += 1
            else:
                fn += 1  # Easy prompt sent to cloud (unnecessary API cost)

    total = len(dataset)
    accuracy = (tp + tn) / total
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    offload_pct = (local_routed / total) * 100.0
    cloud_pct = 100.0 - offload_pct

    # Estimated savings at 100k reqs/month (assuming ~$0.0012 avg frontier cost per coding request)
    est_monthly_saved = (offload_pct / 100.0) * 100_000 * 0.0012

    return {
        "threshold": threshold,
        "offload_pct": offload_pct,
        "cloud_pct": cloud_pct,
        "accuracy": accuracy * 100.0,
        "precision": precision * 100.0,
        "recall": recall * 100.0,
        "f1": f1 * 100.0,
        "fp": fp,
        "fn": fn,
        "est_monthly_saved": est_monthly_saved,
    }


def main():
    parser = argparse.ArgumentParser(description="Calibrate AutoRoute ML Router on 120 Real-World Prompts")
    parser.add_argument("--breakdown", action="store_true", help="Show per-category breakdown at best threshold")
    args = parser.parse_args()

    console = Console()
    dataset = load_eval_set()

    console.print(f"\n[bold cyan]AutoRoute AI — Real-World Calibration ({len(dataset)} IDE Prompts)[/bold cyan]\n")

    table = Table(box=box.ROUNDED, header_style="bold white")
    table.add_column("Threshold", justify="center")
    table.add_column("Local Offload", justify="right")
    table.add_column("Cloud Route", justify="right")
    table.add_column("Accuracy", justify="right")
    table.add_column("Precision (Safe)", justify="right")
    table.add_column("Recall", justify="right")
    table.add_column("F1 Score", justify="right")
    table.add_column("Risky Local (FP)", justify="right")
    table.add_column("Est. Saved / 100k", justify="right")

    results = [evaluate_threshold(dataset, t) for t in THRESHOLDS]
    best = max(results, key=lambda r: r["f1"])

    for r in results:
        is_best = r["threshold"] == best["threshold"]
        style = "bold green" if is_best else ""
        t_label = f"{r['threshold']:.2f} ★" if is_best else f"{r['threshold']:.2f}"
        table.add_row(
            t_label,
            f"{r['offload_pct']:.1f}%",
            f"{r['cloud_pct']:.1f}%",
            f"{r['accuracy']:.1f}%",
            f"{r['precision']:.1f}%",
            f"{r['recall']:.1f}%",
            f"{r['f1']:.1f}%",
            str(r["fp"]),
            f"${r['est_monthly_saved']:.2f}",
            style=style,
        )

    console.print(table)
    console.print(
        f"\n[bold green]Recommended Threshold:[/bold green] [cyan]{best['threshold']:.2f}[/cyan] "
        f"(F1={best['f1']:.1f}%, Local Precision={best['precision']:.1f}%, Offload={best['offload_pct']:.1f}%)\n"
    )

    if args.breakdown:
        cat_table = Table(title=f"Category Breakdown @ Threshold {best['threshold']:.2f}", box=box.SIMPLE_HEAVY)
        cat_table.add_column("Category")
        cat_table.add_column("Total", justify="right")
        cat_table.add_column("Routed Local", justify="right")
        cat_table.add_column("Routed Cloud", justify="right")

        categories = sorted({d["category"] for d in dataset})
        for cat in categories:
            subset = [d for d in dataset if d["category"] == cat]
            loc = sum(1 for d in subset if route_adaptive(d["prompt"], threshold=best["threshold"])[0] == "local")
            cat_table.add_row(cat, str(len(subset)), f"{loc} ({loc/len(subset)*100:.0f}%)", f"{len(subset)-loc}")
        console.print(cat_table)


if __name__ == "__main__":
    main()