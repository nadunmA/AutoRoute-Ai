"""AutoRoute AI - Diagnostic Health Check CLI (`autoroute doctor`).

Verifies configuration, local Ollama connectivity, pulled SLM models,
cloud API configuration, ML router artifacts, and port availability.
"""

import socket
import sys
from pathlib import Path

import httpx
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

# Ensure src/ is importable when run directly
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from autoroute.core.config import settings


def check_port(host: str, port: int) -> bool:
    """Returns True if port is already listening (gateway running), False if free."""
    target_host = "127.0.0.1" if host == "0.0.0.0" else host
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex((target_host, port)) == 0


def run_diagnostics() -> int:
    console = Console()
    console.print(
        Panel(
            "[bold cyan]AutoRoute AI — System Diagnostics (autoroute doctor)[/bold cyan]\n"
            "[dim]Checking local SLM, cloud fallback, ML artifacts, and gateway readiness...[/dim]",
            box=box.ROUNDED,
            border_style="cyan",
        )
    )

    table = Table(box=box.SIMPLE_HEAVY, show_header=True, header_style="bold white")
    table.add_column("Check", width=26)
    table.add_column("Status", width=14)
    table.add_column("Details / Action")

    critical_failures = 0

    # 1. Config files
    yaml_exists = (PROJECT_ROOT / "autoroute.yaml").exists()
    env_exists = (PROJECT_ROOT / ".env").exists()
    cfg_status = "[green]✔ OK[/green]" if yaml_exists else "[yellow]⚠ DEFAULT[/yellow]"
    cfg_detail = (
        f"autoroute.yaml: {'found' if yaml_exists else 'missing'} | "
        f".env: {'found' if env_exists else 'not set'} | Strategy: [cyan]{settings.ROUTING_STRATEGY}[/cyan]"
    )
    table.add_row("Configuration", cfg_status, cfg_detail)

    # 2. Ollama Connectivity & Model Check
    ollama_ok = False
    model_pulled = False
    available_models = []
    try:
        res = httpx.get(f"{settings.OLLAMA_BASE_URL.rstrip('/')}/api/tags", timeout=2.5)
        if res.status_code == 200:
            ollama_ok = True
            models_data = res.json().get("models", [])
            available_models = [m.get("name", "") for m in models_data]
            model_pulled = any(
                m == settings.LOCAL_MODEL or m.startswith(f"{settings.LOCAL_MODEL}:")
                for m in available_models
            )
    except Exception:
        ollama_ok = False

    if ollama_ok and model_pulled:
        table.add_row(
            "Local Ollama & Model",
            "[green]✔ READY[/green]",
            f"Connected at {settings.OLLAMA_BASE_URL} | Model [bold]{settings.LOCAL_MODEL}[/bold] pulled",
        )
    elif ollama_ok and not model_pulled:
        critical_failures += 1
        table.add_row(
            "Local Ollama & Model",
            "[yellow]⚠ MISSING[/yellow]",
            f"Ollama running, but [bold]{settings.LOCAL_MODEL}[/bold] not found. Fix: [cyan]ollama pull {settings.LOCAL_MODEL}[/cyan]",
        )
    else:
        if settings.ROUTING_STRATEGY in ("adaptive", "always_local"):
            critical_failures += 1
        table.add_row(
            "Local Ollama & Model",
            "[red]✘ OFFLINE[/red]",
            f"Cannot reach {settings.OLLAMA_BASE_URL}. Fix: Start Ollama app or run [cyan]ollama serve[/cyan]",
        )

    # 3. Cloud Provider & API Key
    if settings.OPENAI_API_KEY:
        masked = f"{settings.OPENAI_API_KEY[:6]}...{settings.OPENAI_API_KEY[-4:]}" if len(settings.OPENAI_API_KEY) > 10 else "***"
        table.add_row(
            "Cloud Fallback API",
            "[green]✔ CONFIGURED[/green]",
            f"{settings.CLOUD_BASE_URL} | Model: [bold]{settings.CLOUD_MODEL}[/bold] (Key: {masked})",
        )
    elif settings.ENABLE_MOCK_CLOUD:
        table.add_row(
            "Cloud Fallback API",
            "[yellow]⚠ MOCK MODE[/yellow]",
            "ENABLE_MOCK_CLOUD=true — Cloud escalations will use $0 simulated fallback",
        )
    else:
        table.add_row(
            "Cloud Fallback API",
            "[yellow]⚠ KEY MISSING[/yellow]",
            "OPENAI_API_KEY not set — Cloud calls will return HTTP 401 unless set in .env (or ENABLE_MOCK_CLOUD=true)",
        )

    # 4. ML Router Model
    router_path = PROJECT_ROOT / "models" / "router.joblib"
    if router_path.exists():
        table.add_row(
            "ML Adaptive Router",
            "[green]✔ READY[/green]",
            f"Loaded {router_path.name} (Threshold: {settings.ROUTER_PROBABILITY_THRESHOLD})",
        )
    else:
        critical_failures += 1
        table.add_row(
            "ML Adaptive Router",
            "[red]✘ MISSING[/red]",
            "models/router.joblib not found. Run: [cyan]python -m autoroute.router.train[/cyan]",
        )

    # 5. Gateway Port Status
    port_active = check_port(settings.HOST, settings.PORT)
    if port_active:
        table.add_row(
            f"Gateway Port ({settings.PORT})",
            "[green]● RUNNING[/green]",
            f"Gateway is already listening on http://localhost:{settings.PORT}",
        )
    else:
        table.add_row(
            f"Gateway Port ({settings.PORT})",
            "[cyan]○ FREE[/cyan]",
            f"Port {settings.PORT} is free. Start with: [cyan]uvicorn autoroute.api.app:app --port {settings.PORT}[/cyan]",
        )

    console.print(table)

    if critical_failures == 0:
        console.print("[bold green]✔ All critical checks passed! AutoRoute AI is ready.[/bold green]\n")
        return 0
    else:
        console.print(f"[bold red]✘ Found {critical_failures} issue(s) to fix before local routing can work optimally.[/bold red]\n")
        return 1


if __name__ == "__main__":
    sys.exit(run_diagnostics())