"""AutoRoute AI - Real-time TUI Observability Dashboard v0.4.0 (Wukong / TOKENTOP Style).

Features:
- Live Gateway /health & Ollama VRAM (/api/ps) monitoring (2s cached, zero UI stutter)
- Interactive keyboard controls: [f] Route Filter, [l] Polyglot/Sparkline Toggle, [q] Quit
- Real-time Unicode Latency Sparklines (last 30 requests)
- Projected Monthly Enterprise Savings Estimator (@ 100k reqs/mo)
- Adaptive Brain Generation badge + AST Rescue (↻ ESCALATED) indicators
"""

from datetime import datetime
import json
from pathlib import Path
import shutil
import sys
import time
from typing import Dict, List, Optional
import urllib.request

try:
    import select
    import termios
    import tty
    HAS_TERMIOS = True
except ImportError:
    HAS_TERMIOS = False

from rich import box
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

# Benchmark Pricing Reference (GPT-4o Frontier baseline)
FRONTIER_COST_PER_PROMPT_TOKEN = 2.50 / 1_000_000
FRONTIER_COST_PER_COMPLETION_TOKEN = 10.00 / 1_000_000

FILTER_MODES = ["ALL", "LOCAL", "CACHE", "CLOUD", "RESCUED"]
SPARK_CHARS = "▁▂▃▄▅▆▇█"

# Cached live probe states
_LAST_HEALTH_CHECK_TIME = 0.0
_IS_GATEWAY_ONLINE = False
_LAST_VRAM_CHECK_TIME = 0.0
_OLLAMA_VRAM_LABEL = "Idle"


class _NonBlockingKeyboard:
    """Context manager enabling instant single-key reads without breaking terminal on exit."""

    def __init__(self):
        self._fd: Optional[int] = None
        self._old_settings = None

    def __enter__(self):
        if HAS_TERMIOS and sys.stdin.isatty():
            try:
                self._fd = sys.stdin.fileno()
                self._old_settings = termios.tcgetattr(self._fd)
                tty.setcbreak(self._fd)
            except Exception:
                self._fd = None
        return self

    def read_key(self, timeout: float = 0.1) -> Optional[str]:
        if self._fd is None:
            time.sleep(timeout)
            return None
        try:
            ready, _, _ = select.select([sys.stdin], [], [], timeout)
            if ready:
                return sys.stdin.read(1)
        except Exception:
            pass
        return None

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._fd is not None and self._old_settings is not None:
            try:
                termios.tcsetattr(self._fd, termios.TCSADRAIN, self._old_settings)
            except Exception:
                pass


def check_gateway_health() -> bool:
    """Checks http://localhost:8000/health with a 2-second cache."""
    global _LAST_HEALTH_CHECK_TIME, _IS_GATEWAY_ONLINE
    now = time.time()
    if now - _LAST_HEALTH_CHECK_TIME < 2.0:
        return _IS_GATEWAY_ONLINE

    _LAST_HEALTH_CHECK_TIME = now
    try:
        req = urllib.request.Request(
            "http://localhost:8000/health",
            headers={"User-Agent": "AutoRouteTop"},
        )
        with urllib.request.urlopen(req, timeout=0.25) as resp:
            _IS_GATEWAY_ONLINE = resp.status == 200
    except Exception:
        _IS_GATEWAY_ONLINE = False

    return _IS_GATEWAY_ONLINE


def get_ollama_vram_status() -> str:
    """Polls Ollama /api/ps (2s cached) to report active model VRAM/Unified Memory usage."""
    global _LAST_VRAM_CHECK_TIME, _OLLAMA_VRAM_LABEL
    now = time.time()
    if now - _LAST_VRAM_CHECK_TIME < 2.0:
        return _OLLAMA_VRAM_LABEL

    _LAST_VRAM_CHECK_TIME = now
    try:
        req = urllib.request.Request(
            "http://localhost:11434/api/ps",
            headers={"User-Agent": "AutoRouteTop"},
        )
        with urllib.request.urlopen(req, timeout=0.25) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            models = data.get("models", [])
            if not models:
                _OLLAMA_VRAM_LABEL = "Idle (0.0 GB)"
            else:
                total_bytes = sum(m.get("size_vram") or m.get("size") or 0 for m in models)
                gb = total_bytes / (1024**3)
                _OLLAMA_VRAM_LABEL = f"{gb:.2f} GB"
    except Exception:
        _OLLAMA_VRAM_LABEL = "Offline"

    return _OLLAMA_VRAM_LABEL


def read_telemetry_logs() -> List[Dict]:
    """Reads all telemetry events from the JSONL log file safely."""
    if not LOG_FILE.exists():
        return []

    records: List[Dict] = []
    try:
        with open(LOG_FILE, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    except Exception:
        return []
    return records


def _request_frontier_cost(record: Dict) -> float:
    prompt_tok = record.get("prompt_tokens", 0) or 0
    comp_tok = record.get("completion_tokens", 0) or 0
    return (
        (prompt_tok * FRONTIER_COST_PER_PROMPT_TOKEN)
        + (comp_tok * FRONTIER_COST_PER_COMPLETION_TOKEN)
    )


def _classify_record(record: Dict) -> str:
    route = (record.get("route_chosen") or record.get("route") or "local").lower()
    is_escalated = bool(record.get("escalated") or "escalat" in route)
    if is_escalated:
        return "RESCUED"
    if "cache" in route:
        return "CACHE"
    if "cloud" in route:
        return "CLOUD"
    return "LOCAL"


def compute_metrics(records: List[Dict]) -> Dict:
    """Computes routing ratios, realistic ROI, monthly projection, sparkline series, and languages."""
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
            "est_monthly_100k": 0.0,
            "avg_latency": 0.0,
            "avg_local_lat": 0.0,
            "avg_cloud_lat": 0.0,
            "avg_cache_lat": 0.0,
            "recent_latencies": [],
            "valid_ast_pct": 100.0,
            "lang_breakdown": {},
            "brain_gen": 0,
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
    recent_latencies: List[float] = []
    brain_gen = 0

    for r in records:
        route = (r.get("route_chosen") or r.get("route") or "").lower()
        is_escalated = bool(r.get("escalated") or "escalat" in route)
        is_cloud = ("cloud" in route) or is_escalated

        if is_escalated:
            escalated_count += 1

        prompt_tok = r.get("prompt_tokens", 0) or 0
        comp_tok = r.get("completion_tokens", 0) or 0
        total_tokens += prompt_tok + comp_tok

        latency = float(
            r.get("total_latency_ms")
            or r.get("latency_ms")
            or r.get("local_latency_ms")
            or 0.0
        )
        total_latency += latency
        recent_latencies.append(latency)

        hypothetical = _request_frontier_cost(r)
        baseline_cloud_cost += hypothetical

        if is_cloud:
            cloud_count += 1
            cloud_lat_sum += latency
            logged_cost = r.get("cost_usd")
            actual_cost += (
                logged_cost if isinstance(logged_cost, (int, float)) and logged_cost > 0 else hypothetical
            )
        elif "cache" in route:
            cache_count += 1
            cache_lat_sum += latency
            cost_saved += hypothetical
        else:
            local_count += 1
            local_lat_sum += latency
            cost_saved += hypothetical

        val_passed = r.get("validation_passed")
        if val_passed is None:
            val_obj = r.get("validation", {})
            val_passed = val_obj.get("ast_valid", True) if isinstance(val_obj, dict) else True
        if val_passed:
            ast_valid_count += 1

        lang = (r.get("target_language") or r.get("language") or "python").lower()
        lang_counts[lang] = lang_counts.get(lang, 0) + 1

        gen = r.get("brain_generation") or 0
        if isinstance(gen, int) and gen > brain_gen:
            brain_gen = gen

    local_pct = (local_count / total_requests) * 100
    cloud_pct = (cloud_count / total_requests) * 100
    cache_pct = (cache_count / total_requests) * 100

    avg_latency = total_latency / total_requests
    avg_local_lat = (local_lat_sum / local_count) if local_count > 0 else 0.0
    avg_cloud_lat = (cloud_lat_sum / cloud_count) if cloud_count > 0 else 0.0
    avg_cache_lat = (cache_lat_sum / cache_count) if cache_count > 0 else 0.0

    ast_pct = (ast_valid_count / total_requests) * 100
    savings_pct = (cost_saved / baseline_cloud_cost * 100) if baseline_cloud_cost > 0 else 0.0
    est_monthly_100k = (cost_saved / total_requests) * 100_000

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
        "est_monthly_100k": est_monthly_100k,
        "avg_latency": avg_latency,
        "avg_local_lat": avg_local_lat,
        "avg_cloud_lat": avg_cloud_lat,
        "avg_cache_lat": avg_cache_lat,
        "recent_latencies": recent_latencies[-30:],
        "valid_ast_pct": ast_pct,
        "lang_breakdown": lang_counts,
        "brain_gen": brain_gen,
    }


def make_header(brain_gen: int = 0) -> Panel:
    """Builds the Wukong-themed cyberpunk header with live Gateway & Ollama VRAM status."""
    is_online = check_gateway_health()
    vram_str = get_ollama_vram_status()
    vram_color = "bright_cyan" if "GB" in vram_str and "0.0" not in vram_str else "dim white"

    if is_online:
        status_badge = (
            f"[bold green]● GATEWAY ONLINE[/bold green] [dim]| :8000 |[/dim] "
            f"[{vram_color}]🧠 Ollama VRAM: {vram_str}[/{vram_color}] "
        )
        border_col = "gold1"
    else:
        status_badge = (
            f"[bold red]● GATEWAY OFFLINE[/bold red] [dim]|[/dim] "
            f"[{vram_color}]🧠 Ollama VRAM: {vram_str}[/{vram_color}] "
        )
        border_col = "red"

    header_text = Text()

    # Compact 5-line Wukong crest (Phoenix plumes + Golden band + Fiery eyes)
    header_text.append("   \\|/           \\|/\n", style="bold green")
    header_text.append("    \\\\  ╭─────╮  //\n", style="bold bright_green")
    header_text.append("     \\\\ ╰{═★═★═}╯ //\n", style="bold gold1")
    header_text.append("      ─╮ / ◉ ◉ \\ ╭─\n", style="bold bright_yellow")
    header_text.append("       ╰─  ╲_╱  ─╯\n", style="bold orange1")

    # Block Title: Cyan → Dodger Blue → Purple
    header_text.append(" █▀▀█ █  █ ▀▀█▀▀ █▀▀█ █▀▀█ █▀▀█ █  █ ▀▀█▀▀ █▀▀ ░ ▀▀█▀▀ █▀▀█ █▀▀█ \n", style="bold bright_cyan")
    header_text.append(" █▄▄█ █  █   █   █  █ █▄▄▀ █  █ █  █   █   █▀▀ ░   █   █  █ █▄▄█ \n", style="bold dodger_blue1")
    header_text.append(" ▀  ▀  ▀▀▀   ▀   ▀▀▀▀ ▀ ▀▀ ▀▀▀▀  ▀▀▀   ▀   ▀▀▀ ░   ▀   ▀▀▀▀ █    \n", style="bold medium_purple1")

    # Feature Chips
    header_text.append(" ● LIVE MONITOR ", style="bold black on bright_cyan")
    header_text.append(" ")
    header_text.append(" ⚡ SEMANTIC CACHE ", style="bold cyan on grey15")
    header_text.append(" ")
    header_text.append(f" 🧠 BRAIN Gen-{brain_gen} ", style="bold bright_green on grey15")
    header_text.append(" ")
    header_text.append(" 🛡️ POLYGLOT AST ", style="bold yellow on grey15")
    header_text.append(" ")
    header_text.append(" v0.4.0 ", style="bold black on bright_magenta")

    return Panel(
        Align.center(header_text),
        box=box.ROUNDED,
        border_style=border_col,
        title="[bold dim white] ⚡ AUTOROUTE AI — INTELLIGENT HYBRID CODE GATEWAY [/bold dim white]",
        title_align="left",
        subtitle=status_badge,
        subtitle_align="right",
        padding=(0, 1),
    )


def make_summary_panel(metrics: Dict) -> Panel:
    """Top-level metrics banner with Projected Monthly Enterprise Savings & Route Speed."""
    table = Table.grid(expand=True, padding=(0, 1))
    table.add_column(ratio=3, no_wrap=True)
    table.add_column(ratio=2, no_wrap=True)
    table.add_column(ratio=2, no_wrap=True)
    table.add_column(ratio=2, no_wrap=True)
    table.add_column(ratio=3, no_wrap=True)

    # Cost Saved + Enterprise Monthly Projection
    cost_text = Text(no_wrap=True)
    cost_text.append("TOTAL SAVINGS (ROI)\n", style="bold dim white")
    cost_text.append(f"${metrics['cost_saved']:.4f}", style="bold green")
    cost_text.append(f" ({metrics['savings_pct']:.1f}%)\n", style="dim green")
    cost_text.append(f"Est.@100k/mo: ~${metrics['est_monthly_100k']:.2f}", style="bold bright_cyan")

    req_text = Text(no_wrap=True)
    req_text.append("TOTAL REQUESTS\n", style="bold dim white")
    req_text.append(f"{metrics['total_requests']:,}\n", style="bold cyan")
    req_text.append(f"{metrics['total_tokens']:,} tokens", style="dim cyan")

    offload_text = Text(no_wrap=True)
    offload_text.append("LOCAL OFFLOAD\n", style="bold dim white")
    offload_text.append(f"{metrics['local_pct']:.1f}%\n", style="bold bright_green")
    offload_text.append(f"{metrics['local_count']} reqs @ $0", style="dim green")

    cache_text = Text(no_wrap=True)
    cache_text.append("SEMANTIC CACHE\n", style="bold dim white")
    cache_text.append(f"{metrics['cache_pct']:.1f}%\n", style="bold magenta")
    cache_text.append(f"{metrics['cache_count']} instant hits", style="dim magenta")

    latency_text = Text(no_wrap=True)
    latency_text.append("AVG LATENCY · AST\n", style="bold dim white")
    latency_text.append(f"{metrics['avg_latency']:.0f}ms ", style="bold yellow")
    latency_text.append(f"(AST: {metrics['valid_ast_pct']:.1f}%)\n", style="dim yellow")
    latency_text.append(
        f"⚡{metrics['avg_cache_lat']:.0f}ms  💻{metrics['avg_local_lat']:.0f}ms  ☁️{metrics['avg_cloud_lat']:.0f}ms",
        style="dim cyan",
    )

    table.add_row(cost_text, req_text, offload_text, cache_text, latency_text)

    return Panel(
        table,
        title="[bold white]GATEWAY TELEMETRY OVERVIEW[/bold white]",
        border_style="bright_blue",
        padding=(0, 1),
    )


def make_routing_bars(metrics: Dict) -> Panel:
    """Routing distribution progress bars including escalation count."""
    table = Table.grid(expand=True, padding=(0, 1))
    table.add_column(ratio=2, no_wrap=True)
    table.add_column(ratio=4)
    table.add_column(ratio=2, no_wrap=True)

    total = max(1, metrics["total_requests"])

    table.add_row(
        Text("Local SLM ($0)", style="bold bright_green"),
        ProgressBar(total=total, completed=metrics["local_count"], complete_style="green", finished_style="green"),
        Text(f"{metrics['local_count']} ({metrics['local_pct']:.1f}%)", style="bold green"),
    )

    table.add_row(
        Text("Semantic Cache ($0)", style="bold magenta"),
        ProgressBar(total=total, completed=metrics["cache_count"], complete_style="magenta", finished_style="magenta"),
        Text(f"{metrics['cache_count']} ({metrics['cache_pct']:.1f}%)", style="bold magenta"),
    )

    cloud_label = f"{metrics['cloud_count']} ({metrics['cloud_pct']:.1f}%)"
    if metrics["escalated_count"] > 0:
        cloud_label += f" [↻{metrics['escalated_count']}]"

    table.add_row(
        Text("Cloud Frontier", style="bold red"),
        ProgressBar(total=total, completed=metrics["cloud_count"], complete_style="red", finished_style="red"),
        Text(cloud_label, style="bold red"),
    )

    return Panel(
        table,
        title="[bold white]ROUTING DISTRIBUTION & ESCALATIONS[/bold white]",
        border_style="green",
        padding=(0, 1),
    )


def make_sparkline_panel(metrics: Dict) -> Panel:
    """Real-time Unicode sparkline for the last 30 request latencies."""
    vals = metrics["recent_latencies"]
    if not vals:
        content = Text("Waiting for requests...", style="dim white")
    else:
        lo, hi = min(vals), max(vals)
        span = max(1.0, hi - lo)
        spark = Text()
        for v in vals:
            idx = int(((v - lo) / span) * (len(SPARK_CHARS) - 1))
            ch = SPARK_CHARS[idx]
            if v >= 2000:
                style = "bold red"
            elif v >= 800:
                style = "bold yellow"
            else:
                style = "bold bright_green"
            spark.append(ch, style=style)

        content = Text()
        content.append("Trend (last 30): ", style="dim white")
        content.append_text(spark)
        content.append("\n")
        content.append(
            f"Min: {lo:.0f}ms  |  Avg: {sum(vals)/len(vals):.0f}ms  |  Peak: {hi:.0f}ms",
            style="dim cyan",
        )

    return Panel(
        Align.center(content, vertical="middle"),
        title="[bold white]LATENCY SPARKLINE [dim]([l] Langs)[/dim][/bold white]",
        border_style="yellow",
        padding=(0, 1),
    )


def make_polyglot_panel(metrics: Dict) -> Panel:
    """Polyglot Language Breakdown side panel (toggled via [l])."""
    langs = metrics["lang_breakdown"]
    total = max(1, metrics["total_requests"])
    table = Table.grid(expand=True, padding=(0, 1))
    table.add_column(ratio=2, no_wrap=True)
    table.add_column(ratio=4)
    table.add_column(ratio=2, no_wrap=True)

    if not langs:
        table.add_row(Text("No data", style="dim white"), Text(""), Text(""))
    else:
        top_langs = sorted(langs.items(), key=lambda x: x[1], reverse=True)[:3]
        for lang_name, cnt in top_langs:
            pct = (cnt / total) * 100
            table.add_row(
                Text(lang_name.upper(), style="bold cyan"),
                ProgressBar(total=total, completed=cnt, complete_style="cyan", finished_style="cyan"),
                Text(f"{cnt} ({pct:.0f}%)", style="dim cyan"),
            )

    return Panel(
        table,
        title="[bold white]POLYGLOT LANGUAGES [dim]([l] Sparkline)[/dim][/bold white]",
        border_style="magenta",
        padding=(0, 1),
    )


def make_activity_table(
    records: List[Dict],
    max_rows: int = 15,
    filter_mode: str = "ALL",
) -> Panel:
    """Recent live requests table supporting interactive route filtering."""
    table = Table(expand=True, box=None, header_style="bold dim white", pad_edge=False)
    table.add_column("TIME", style="dim white", width=9)
    table.add_column("ROUTE", width=14)
    table.add_column("MODEL / ENGINE", width=18)
    table.add_column("PROMPT PREVIEW", ratio=1, style="dim white", no_wrap=True)
    table.add_column("LATENCY", justify="right", width=10)
    table.add_column("SAVED", justify="right", width=11)
    table.add_column("STATUS", width=13)

    if filter_mode == "ALL":
        filtered = records
    else:
        filtered = [r for r in records if _classify_record(r) == filter_mode]

    recent = filtered[-max_rows:][::-1]

    if not recent:
        table.add_row("--:--:--", "No matches", "-", f"No {filter_mode} requests yet", "-", "-", "-")
    else:
        for r in recent:
            timestamp_str = r.get("timestamp", "")
            if timestamp_str:
                try:
                    dt = datetime.fromisoformat(timestamp_str)
                    t_str = dt.strftime("%H:%M:%S")
                except Exception:
                    t_str = timestamp_str[:8]
            else:
                t_str = "--:--:--"

            route = (r.get("route_chosen") or r.get("route") or "LOCAL").upper()
            is_escalated = bool(r.get("escalated") or "ESCALAT" in route)
            is_cloud = ("CLOUD" in route) or is_escalated

            if "CACHE" in route:
                route_styled = Text("⚡ CACHE", style="bold magenta")
                engine = "semantic-cache"
            elif is_cloud:
                route_styled = Text("☁️ CLOUD", style="bold red")
                engine = r.get("model") or "gpt-4o-mini"
            else:
                route_styled = Text("💻 LOCAL SLM", style="bold green")
                engine = r.get("model") or "qwen2.5:1.5b"

            preview = (r.get("prompt_preview") or r.get("prompt") or "").replace("\n", " ").strip()
            if len(preview) > 55:
                preview = preview[:52] + "..."

            lat = (
                r.get("total_latency_ms")
                or r.get("latency_ms")
                or r.get("local_latency_ms")
                or 0.0
            )
            lat_str = f"{lat:.0f} ms"

            if is_cloud:
                cost_saved = 0.0
            else:
                logged_saved = r.get("cost_saved_usd")
                cost_saved = (
                    logged_saved
                    if isinstance(logged_saved, (int, float))
                    else _request_frontier_cost(r)
                )
            cost_str = f"+${cost_saved:.4f}"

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

    filter_badge = "" if filter_mode == "ALL" else f" [bold black on yellow] FILTER: {filter_mode} [/bold black on yellow]"
    return Panel(
        table,
        title=f"[bold white]LIVE GATEWAY REQUEST STREAM ({len(filtered)} shown)[/bold white]{filter_badge}",
        border_style="cyan",
        padding=(0, 1),
    )


def generate_dashboard(filter_mode: str = "ALL", show_languages: bool = False) -> Layout:
    """Builds the full v0.4.0 interactive dashboard layout."""
    records = read_telemetry_logs()
    metrics = compute_metrics(records)

    terminal_height = shutil.get_terminal_size().lines
    max_table_rows = max(5, terminal_height - 28)

    layout = Layout()
    layout.split_column(
        Layout(name="header", size=12),
        Layout(name="summary", size=6),
        Layout(name="middle", size=6),
        Layout(name="activity", ratio=1),
        Layout(name="footer", size=1),
    )

    layout["middle"].split_row(
        Layout(name="distribution", ratio=3),
        Layout(name="side_panel", ratio=2),
    )

    layout["header"].update(make_header(brain_gen=metrics["brain_gen"]))
    layout["summary"].update(make_summary_panel(metrics))
    layout["distribution"].update(make_routing_bars(metrics))

    if show_languages:
        layout["side_panel"].update(make_polyglot_panel(metrics))
    else:
        layout["side_panel"].update(make_sparkline_panel(metrics))

    layout["activity"].update(
        make_activity_table(records, max_rows=max_table_rows, filter_mode=filter_mode)
    )

    side_label = "Sparkline" if show_languages else "Polyglot"
    footer_text = Text.assemble(
        (" [f] Filter: ", "bold white on blue"),
        (f"{filter_mode} ", "bold yellow on blue"),
        ("  ", ""),
        (f" [l] Show {side_label} ", "bold white on magenta"),
        ("  ", ""),
        (" [q] Quit ", "bold white on red"),
        ("   Logs: logs/gateway_decisions.jsonl  ", "dim cyan"),
        (f"  Sessions: {len(records)}", "dim green"),
    )
    layout["footer"].update(footer_text)

    return layout


def main() -> None:
    """Runs the live interactive terminal dashboard."""
    console = Console()
    console.clear()

    filter_idx = 0
    show_languages = False
    last_refresh = 0.0

    try:
        with _NonBlockingKeyboard() as kb:
            with Live(
                generate_dashboard(FILTER_MODES[filter_idx], show_languages),
                console=console,
                screen=True,
                refresh_per_second=4,
            ) as live:
                while True:
                    key = kb.read_key(timeout=0.1)
                    force_update = False

                    if key:
                        k = key.lower()
                        if k == "q":
                            break
                        elif k == "f":
                            filter_idx = (filter_idx + 1) % len(FILTER_MODES)
                            force_update = True
                        elif k == "l":
                            show_languages = not show_languages
                            force_update = True

                    now = time.time()
                    if force_update or (now - last_refresh >= 0.5):
                        last_refresh = now
                        live.update(generate_dashboard(FILTER_MODES[filter_idx], show_languages))
    except KeyboardInterrupt:
        pass
    finally:
        console.clear()
        console.print("[bold green]✔ AutoRoute Top Dashboard v0.4.0 closed.[/bold green]")
        sys.exit(0)


if __name__ == "__main__":
    main()