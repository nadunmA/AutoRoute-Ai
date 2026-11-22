"""AutoRoute AI - Real-time TUI Observability Dashboard (TOKENTOP Style).

Monitors gateway routing telemetry, token throughput, cost savings,
semantic cache hits, and validation health in real time.
"""

import json
import os
import shutil
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Dict, List

from rich.align import Align
from rich.console import Console
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.progress_bar import ProgressBar
from rich.table import Table
from rich.text import Text

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOG_FILE = PROJECT_ROOT / "logs" / "gateway_decisions.jsonl"

# Benchmark Pricing Reference (GPT-4o Frontier baseline at ~$5.00 / 1M tokens)
FRONTIER_COST_PER_PROMPT_TOKEN = 2.50 / 1_000_000
FRONTIER_COST_PER_COMPLETION_TOKEN = 10.00 / 1_000_000

# Health check cache
_LAST_HEALTH_CHECK_TIME = 0.0
_IS_GATEWAY_ONLINE = False


def check_gateway_health() -> bool:
    """Checks http://localhost:8000/health with a 2-second cache to keep UI responsive."""
    global _LAST_HEALTH_CHECK_TIME, _IS_GATEWAY_ONLINE
    now = time.time()
    if now - _LAST_HEALTH_CHECK_TIME < 2.0:
        return _IS_GATEWAY_ONLINE

    _LAST_HEALTH_CHECK_TIME = now
    try:
        req = urllib.request.Request("http://localhost:8000/health", headers={"User-Agent": "AutoRouteTop"})
        with urllib.request.urlopen(req, timeout=0.25) as resp:
            _IS_GATEWAY_ONLINE = (resp.status == 200)
    except Exception:
        _IS_GATEWAY_ONLINE = False

    return _IS_GATEWAY_ONLINE


def read_telemetry_logs() -> List[Dict]:
    """Reads all telemetry events from the JSONL log file safely."""
    if not LOG_FILE.exists():
        return []

    records = []
    try:
        with open(LOG_FILE, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
    except Exception:
        return []
    return records


def compute_metrics(records: List[Dict]) -> Dict:
    """Computes routing ratios, realistic cost savings, route-wise latencies, and escalation stats."""
    total_requests = len(records)
    if total_requests == 0:
        return {
            "total_requests": 0,
            "local_count": 0,
            "cloud_count": 0,
            "cache_count": 0,
            "escalated_count": 0,
            "local_pct": 0.0,
            "cloud_pct": 0.0,
            "cache_pct": 0.0,
            "total_tokens": 0,
            "actual_cost": 0.0,
            "baseline_cloud_cost": 0.0,
            "cost_saved": 0.0,
            "savings_pct": 0.0,
            "avg_latency": 0.0,
            "avg_local_lat": 0.0,
            "avg_cloud_lat": 0.0,
            "avg_cache_lat": 0.0,
            "valid_ast_pct": 100.0,
            "lang_breakdown": {},
        }

    local_count = 0
    cloud_count = 0
    cache_count = 0
    escalated_count = 0

    total_tokens = 0
    total_latency = 0.0

    local_lat_sum = 0.0
    cloud_lat_sum = 0.0
    cache_lat_sum = 0.0

    actual_cost = 0.0
    baseline_cloud_cost = 0.0
    cost_saved = 0.0

    ast_valid_count = 0
    lang_counts: Dict[str, int] = {}

    for r in records:
        route = (r.get("route_chosen") or r.get("route") or "").lower()
        is_escalated = bool(r.get("escalated") or "escalat" in route)
        is_cloud = ("cloud" in route) or is_escalated

        if is_escalated:
            escalated_count += 1

        prompt_tok = r.get("prompt_tokens", 0) or 0
        comp_tok = r.get("completion_tokens", 0) or 0
        total_tokens += (prompt_tok + comp_tok)

        latency = r.get("total_latency_ms") or r.get("latency_ms") or r.get("local_latency_ms") or 0.0
        total_latency += latency

        # Hypothetical cost if this request were sent to GPT-4o frontier:
        hypothetical = (
            (prompt_tok * FRONTIER_COST_PER_PROMPT_TOKEN)
            + (comp_tok * FRONTIER_COST_PER_COMPLETION_TOKEN)
        )
        baseline_cloud_cost += hypothetical

        # Realistic Financial Routing Logic:
        if is_cloud:
            cloud_count += 1
            cloud_lat_sum += latency
            # Cloud request incurs actual cost (use logged cost_usd or hypothetical frontier charge)
            logged_cost = r.get("cost_usd")
            actual_cost += (logged_cost if logged_cost and logged_cost > 0 else hypothetical)
        elif "cache" in route:
            cache_count += 1
            cache_lat_sum += latency
            # Cache saved 100% of the frontier cost at $0
            cost_saved += hypothetical
        else:
            local_count += 1
            local_lat_sum += latency
            # Local SLM saved 100% of the frontier cost at $0
            cost_saved += hypothetical

        # AST Validation check
        val_passed = r.get("validation_passed")
        if val_passed is None:
            val_obj = r.get("validation", {})
            val_passed = val_obj.get("ast_valid", True) if isinstance(val_obj, dict) else True
        if val_passed:
            ast_valid_count += 1

        # Language breakdown
        lang = r.get("target_language") or r.get("language") or "python"
        lang_counts[lang] = lang_counts.get(lang, 0) + 1

    local_pct = (local_count / total_requests) * 100
    cloud_pct = (cloud_count / total_requests) * 100
    cache_pct = (cache_count / total_requests) * 100

    avg_latency = total_latency / total_requests
    avg_local_lat = (local_lat_sum / local_count) if local_count > 0 else 0.0
    avg_cloud_lat = (cloud_lat_sum / cloud_count) if cloud_count > 0 else 0.0
    avg_cache_lat = (cache_lat_sum / cache_count) if cache_count > 0 else 0.0

    ast_pct = (ast_valid_count / total_requests) * 100

    # Mathematically accurate ROI percentage:
    savings_pct = (cost_saved / baseline_cloud_cost * 100) if baseline_cloud_cost > 0 else 0.0

    return {
        "total_requests": total_requests,
        "local_count": local_count,
        "cloud_count": cloud_count,
        "cache_count": cache_count,
        "escalated_count": escalated_count,
        "local_pct": local_pct,
        "cloud_pct": cloud_pct,
        "cache_pct": cache_pct,
        "total_tokens": total_tokens,
        "actual_cost": actual_cost,
        "baseline_cloud_cost": baseline_cloud_cost,
        "cost_saved": cost_saved,
        "savings_pct": savings_pct,
        "avg_latency": avg_latency,
        "avg_local_lat": avg_local_lat,
        "avg_cloud_lat": avg_cloud_lat,
        "avg_cache_lat": avg_cache_lat,
        "valid_ast_pct": ast_pct,
        "lang_breakdown": lang_counts,
    }


def make_header() -> Panel:
    """Builds the TOKENTOP-styled header with active monitor badge and live health status."""
    is_online = check_gateway_health()

    if is_online:
        status_badge = "[bold green]● GATEWAY ONLINE[/bold green] [dim]| http://localhost:8000[/dim]"
        border_col = "cyan"
    else:
        status_badge = "[bold red]● GATEWAY OFFLINE[/bold red] [bold yellow]| uvicorn not running[/bold yellow]"
        border_col = "red"

    header_text = Text()
    header_text.append("█▀█ █ █ ▀█▀ █▀█ █▀█ █▀█ █ █ ▀█▀ █▀▀   ▀█▀ █▀█ █▀█\n", style="bold cyan")
    header_text.append("█▀█ █ █  █  █ █ █▀▄ █ █ █ █  █  █▀▀    █  █ █ █▀▀\n", style="bold deep_sky_blue1")
    header_text.append("▀ ▀ ▀▀▀  ▀  ▀▀▀ ▀ ▀ ▀▀▀ ▀▀▀  ▀  ▀▀▀    ▀  ▀▀▀ ▀  \n", style="bold blue")

    # Honest Zero-Fluff Status Bar
    header_text.append("  ")
    header_text.append(" ● LIVE TELEMETRY MONITOR ", style="bold black on bright_cyan")
    header_text.append("   ADAPTIVE ROUTING   |   SEMANTIC CACHE   |   POLYGLOT AST GATE  ", style="dim white")
    header_text.append(" v2.0-polyglot", style="dim cyan")

    return Panel(
        Align.center(header_text),
        border_style=border_col,
        subtitle=status_badge,
        subtitle_align="right",
    )


def make_summary_panel(metrics: Dict) -> Panel:
    """Top-level quick metrics banner with Route-wise Latency Breakdown."""
    table = Table.grid(expand=True)
    table.add_column(ratio=2)
    table.add_column(ratio=2)
    table.add_column(ratio=2)
    table.add_column(ratio=2)
    table.add_column(ratio=3)

    # Cost Saved
    cost_text = Text()
    cost_text.append("TOTAL SAVINGS (ROI)\n", style="bold dim white")
    cost_text.append(f"${metrics['cost_saved']:.4f}", style="bold green")
    cost_text.append(f" ({metrics['savings_pct']:.1f}% saved)", style="dim green")

    # Requests
    req_text = Text()
    req_text.append("TOTAL REQUESTS\n", style="bold dim white")
    req_text.append(f"{metrics['total_requests']:,}", style="bold cyan")
    req_text.append(f" ({metrics['total_tokens']:,} tok)", style="dim cyan")

    # Local Offload Ratio
    offload_text = Text()
    offload_text.append("LOCAL OFFLOAD RATIO\n", style="bold dim white")
    offload_text.append(f"{metrics['local_pct']:.1f}%", style="bold bright_green")
    offload_text.append(f" ({metrics['local_count']} reqs at $0)", style="dim green")

    # Semantic Cache
    cache_text = Text()
    cache_text.append("SEMANTIC CACHE HITS\n", style="bold dim white")
    cache_text.append(f"{metrics['cache_pct']:.1f}%", style="bold magenta")
    cache_text.append(f" ({metrics['cache_count']} instant)", style="dim magenta")

    # Latency Breakdown (Cache vs Local vs Cloud)
    latency_text = Text()
    latency_text.append("AVG LATENCY (ROUTE SPEED)\n", style="bold dim white")
    latency_text.append(f"{metrics['avg_latency']:.0f} ms ", style="bold yellow")
    latency_text.append(f"(AST: {metrics['valid_ast_pct']:.1f}%)\n", style="dim yellow")
    # Sub-breakdown:
    latency_text.append(
        f"⚡{metrics['avg_cache_lat']:.0f}ms  💻{metrics['avg_local_lat']:.0f}ms  ☁️{metrics['avg_cloud_lat']:.0f}ms",
        style="dim cyan",
    )

    table.add_row(cost_text, req_text, offload_text, cache_text, latency_text)

    return Panel(table, title="[bold white]GATEWAY TELEMETRY OVERVIEW[/bold white]", border_style="bright_blue")


def make_routing_bars(metrics: Dict) -> Panel:
    """Routing distribution progress bars including escalation count."""
    table = Table.grid(expand=True, padding=(0, 1))
    table.add_column(ratio=2)
    table.add_column(ratio=5)
    table.add_column(ratio=2)

    total = max(1, metrics["total_requests"])

    # Local SLM bar
    table.add_row(
        Text("Local SLM (Edge $0)", style="bold bright_green"),
        ProgressBar(total=total, completed=metrics["local_count"], complete_style="green", finished_style="green"),
        Text(f"{metrics['local_count']} ({metrics['local_pct']:.1f}%)", style="bold green"),
    )

    # Semantic Cache bar
    table.add_row(
        Text("Semantic Cache ($0)", style="bold magenta"),
        ProgressBar(total=total, completed=metrics["cache_count"], complete_style="magenta", finished_style="magenta"),
        Text(f"{metrics['cache_count']} ({metrics['cache_pct']:.1f}%)", style="bold magenta"),
    )

    # Cloud Escalation bar
    cloud_label = f"{metrics['cloud_count']} ({metrics['cloud_pct']:.1f}%)"
    if metrics["escalated_count"] > 0:
        cloud_label += f" [↻ {metrics['escalated_count']} rescued]"

    table.add_row(
        Text("Cloud Frontier", style="bold red"),
        ProgressBar(total=total, completed=metrics["cloud_count"], complete_style="red", finished_style="red"),
        Text(cloud_label, style="bold red"),
    )

    return Panel(table, title="[bold white]ROUTING DISTRIBUTION & ESCALATIONS[/bold white]", border_style="green")


def make_activity_table(records: List[Dict], max_rows: int = 15) -> Panel:
    """Recent live requests table with prompt preview and escalation rescue indicator."""
    table = Table(expand=True, box=None, header_style="bold dim white", pad_edge=False)
    table.add_column("TIME", style="dim white", width=9)
    table.add_column("ROUTE", width=14)
    table.add_column("MODEL / ENGINE", width=18)
    table.add_column("PROMPT PREVIEW", ratio=1, style="dim white", no_wrap=True)
    table.add_column("LATENCY", justify="right", width=11)
    table.add_column("SAVED", justify="right", width=11)
    table.add_column("STATUS", width=13)

    recent = records[-max_rows:][::-1]

    if not recent:
        table.add_row("--:--:--", "Waiting...", "-", "No requests logged yet", "-", "-", "-")
    else:
        for r in recent:
            # Time
            timestamp_str = r.get("timestamp", "")
            if timestamp_str:
                try:
                    dt = datetime.fromisoformat(timestamp_str)
                    t_str = dt.strftime("%H:%M:%S")
                except Exception:
                    t_str = timestamp_str[:8]
            else:
                t_str = "--:--:--"

            # Route styling
            route = (r.get("route_chosen") or r.get("route") or "LOCAL").upper()
            is_escalated = bool(r.get("escalated") or "ESCALAT" in route)

            if "CACHE" in route:
                route_styled = Text("⚡ CACHE", style="bold magenta")
                engine = "semantic-cache"
            elif "CLOUD" in route or is_escalated:
                route_styled = Text("☁️ CLOUD", style="bold red")
                engine = r.get("model") or "gpt-4o-mini"
            else:
                route_styled = Text("💻 LOCAL SLM", style="bold green")
                engine = r.get("model") or "qwen2.5:1.5b"

            # Prompt preview
            preview = r.get("prompt_preview") or r.get("prompt") or ""
            preview = preview.replace("\n", " ").strip()
            if len(preview) > 55:
                preview = preview[:52] + "..."

            # Latency
            lat = r.get("total_latency_ms") or r.get("latency_ms") or r.get("local_latency_ms") or 0.0
            lat_str = f"{lat:.0f} ms"

            # Cost Saved
            cost_saved = r.get("cost_saved_usd")
            if cost_saved is None:
                cost_saved = r.get("cost_usd", 0.0) or 0.0
            cost_str = f"+${cost_saved:.4f}"

            # AST validation & Escalation rescue status
            val_passed = r.get("validation_passed")
            if val_passed is None:
                val_obj = r.get("validation", {})
                val_passed = val_obj.get("ast_valid", True) if isinstance(val_obj, dict) else True

            if is_escalated:
                status_text = Text("↻ ESCALATED", style="bold bright_yellow")
            elif val_passed:
                status_text = Text("✔ VALID", style="bold green")
            else:
                status_text = Text("✘ FAIL", style="bold red")

            table.add_row(t_str, route_styled, engine, preview, lat_str, cost_str, status_text)

    return Panel(table, title="[bold white]LIVE GATEWAY REQUEST STREAM (Recent Activity)[/bold white]", border_style="cyan")


def generate_dashboard() -> Layout:
    """Builds the complete dashboard layout dynamically adjusting to terminal height."""
    records = read_telemetry_logs()
    metrics = compute_metrics(records)

    terminal_height = shutil.get_terminal_size().lines
    max_table_rows = max(8, terminal_height - 21)

    layout = Layout()
    layout.split_column(
        Layout(name="header", size=6),
        Layout(name="summary", size=5),
        Layout(name="distribution", size=6),
        Layout(name="activity", ratio=1),
        Layout(name="footer", size=1),
    )

    layout["header"].update(make_header())
    layout["summary"].update(make_summary_panel(metrics))
    layout["distribution"].update(make_routing_bars(metrics))
    layout["activity"].update(make_activity_table(records, max_rows=max_table_rows))

    footer_text = Text.assemble(
        ("  [Ctrl+C] Exit Dashboard  ", "bold white on blue"),
        ("  Logs: logs/gateway_decisions.jsonl  ", "dim cyan"),
        ("  Refresh Rate: 500ms  ", "dim yellow"),
        (f"  Sessions Loaded: {len(records)}", "dim green"),
    )
    layout["footer"].update(footer_text)

    return layout


def main():
    """Runs the live terminal dashboard."""
    console = Console()
    console.clear()

    try:
        with Live(generate_dashboard(), console=console, screen=True, refresh_per_second=2) as live:
            while True:
                time.sleep(0.5)
                live.update(generate_dashboard())
    except KeyboardInterrupt:
        console.clear()
        console.print("[bold green]✔ AutoRoute Top Dashboard closed.[/bold green]")
        sys.exit(0)


if __name__ == "__main__":
    main()