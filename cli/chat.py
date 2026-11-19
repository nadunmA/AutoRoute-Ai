import sys
import time
import httpx
from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown
from rich.prompt import Prompt
from rich.text import Text

console = Console()

GATEWAY_URL = "http://localhost:8000/v1/chat/completions"
HEALTH_URL = "http://localhost:8000/health"


def print_banner():
    banner = """[bold cyan]⚡ AutoRoute AI - Interactive CLI Client[/bold cyan]
[dim]Adaptive Hybrid Code Routing Gateway (Local SLM + Cloud Escalation)[/dim]
[yellow]Commands:[/yellow] [bold]exit[/bold] or [bold]/quit[/bold] to leave | [bold]/clear[/bold] to clear screen"""
    console.print(Panel(banner, border_style="cyan", expand=False))


def check_gateway_health() -> bool:
    try:
        res = httpx.get(HEALTH_URL, timeout=2.0)
        return res.status_code == 200
    except Exception:
        return False


def format_telemetry_badge(meta: dict, model_name: str, usage: dict) -> Panel:
    route = meta.get("route_chosen", "unknown").upper()
    escalated = meta.get("escalated", False)
    ast_passed = meta.get("validation_passed", False)
    total_ms = meta.get("total_latency_ms", 0.0)
    total_sec = total_ms / 1000.0

    tokens = usage.get("total_tokens", 0)

    badge_text = Text()

    cache_hit = meta.get("cache_hit", False)
    cache_sim = meta.get("cache_similarity")
    detected_lang = meta.get("detected_language", "python").upper()

    if cache_hit:
        badge_text.append("⚡ [ROUTE: SEMANTIC CACHE] ", style="bold bright_cyan")
        badge_text.append(f"Lang: {detected_lang} | ", style="bold yellow")
        badge_text.append(f"Model: {model_name} | ", style="cyan")
        if cache_sim is not None:
            badge_text.append(f"Similarity: {cache_sim*100:.1f}% | ", style="bold bright_yellow")
        badge_text.append("Cost: $0.0000 | ", style="bold green")
    elif route == "LOCAL" and not escalated:
        badge_text.append("⚡ [ROUTE: LOCAL SLM] ", style="bold green")
        badge_text.append(f"Lang: {detected_lang} | ", style="bold yellow")
        badge_text.append(f"Model: {model_name} | ", style="green")
        badge_text.append(f"Cost: $0.0000 | ", style="bold green")
        badge_text.append(f"Syntax: {'Valid' if ast_passed else 'N/A'} | ", style="green")
    elif escalated:
        badge_text.append("☁️ [ROUTE: CLOUD ESCALATED] ", style="bold magenta")
        badge_text.append(f"Lang: {detected_lang} | ", style="bold yellow")
        badge_text.append(f"Model: {model_name} | ", style="magenta")
        badge_text.append("Reason: Local Validation Failed | ", style="yellow")
    else:
        badge_text.append("☁️ [ROUTE: DIRECT CLOUD] ", style="bold blue")
        badge_text.append(f"Lang: {detected_lang} | ", style="bold yellow")
        badge_text.append(f"Model: {model_name} | ", style="blue")
        badge_text.append("Reason: High Complexity Task | ", style="cyan")

    if total_sec < 0.05:
        badge_text.append(f"Latency: {total_ms:.1f}ms | ", style="dim white")
    else:
        badge_text.append(f"Latency: {total_sec:.2f}s | ", style="dim white")
    badge_text.append(f"Tokens: {tokens}", style="dim white")

    border_color = "bright_cyan" if cache_hit else ("green" if (route == "LOCAL" and not escalated) else ("magenta" if escalated else "blue"))
    return Panel(badge_text, border_style=border_color, expand=False)


def main():
    print_banner()

    # Check Gateway Connection
    with console.status("[bold yellow]Connecting to AutoRoute Gateway (http://localhost:8000)...[/bold yellow]"):
        if not check_gateway_health():
            console.print("[bold red]❌ Error: Cannot connect to AutoRoute Gateway![/bold red]")
            console.print("[yellow]Make sure the server is running:[/yellow] [cyan]uvicorn autoroute.api.app:app --reload --port 8000[/cyan]")
            sys.exit(1)

    console.print("[bold green] Connected to AutoRoute Gateway successfully!\n[/bold green]")

    conversation_history = []

    while True:
        try:
            user_input = Prompt.ask("[bold green]You[/bold green]").strip()

            if not user_input:
                continue

            if user_input.lower() in ["exit", "quit", "/exit", "/quit"]:
                console.print("[yellow]Goodbye! 👋[/yellow]")
                break

            if user_input.lower() == "/clear":
                conversation_history.clear()
                console.clear()
                print_banner()
                continue

            conversation_history.append({"role": "user", "content": user_input})

            payload = {
                "model": "auto",
                "messages": conversation_history,
                "temperature": 0.2,
            }

            # Send request to Gateway with a live spinner
            with console.status("[bold cyan]Evaluating prompt complexity & routing...[/bold cyan]", spinner="dots"):
                
                try:
                    res = httpx.post(GATEWAY_URL, json=payload, timeout=60.0)
                    res.raise_for_status()
                    data = res.json()
                except httpx.HTTPStatusError as e:
                    console.print(f"[bold red]Gateway HTTP Error:[/bold red] {e.response.text}")
                    continue
                except Exception as e:
                    console.print(f"[bold red]Connection Error:[/bold red] {str(e)}")
                    continue

            # Extract assistant response
            choice = data["choices"][0]
            assistant_content = choice["message"]["content"]
            model_used = data.get("model", "unknown")
            metadata = data.get("autoroute_metadata", {})
            usage = data.get("usage", {})

            conversation_history.append({"role": "assistant", "content": assistant_content})

            # Display Response
            console.print("\n[bold cyan]AutoRoute AI[/bold cyan]:")
            console.print(Markdown(assistant_content))

            # Display Telemetry Pill
            telemetry_panel = format_telemetry_badge(metadata, model_used, usage)
            console.print(telemetry_panel)
            console.print("─" * console.width, style="dim")

        except KeyboardInterrupt:
            console.print("\n[yellow]Session interrupted. Exiting...[/yellow]")
            break


if __name__ == "__main__":
    main()