import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
from autoroute.core.config import settings


@dataclass
class SandboxResult:
    passed: bool
    stdout: str
    stderr: str
    returncode: int
    duration_ms: float
    timed_out: bool = False
    error: Optional[str] = None


def execute_in_sandbox(
    code: str,
    test_code: str = "",
    timeout_seconds: Optional[float] = None,
    use_docker: Optional[bool] = None,
) -> SandboxResult:
    """
    Executes Python code combined with test cases in an isolated environment.
    Supports either Docker container isolation or an isolated subprocess runner.
    """
    timeout = timeout_seconds or settings.SANDBOX_TIMEOUT_SECONDS
    docker_mode = use_docker if use_docker is not None else settings.USE_DOCKER_SANDBOX

    # Combine program code and test code
    full_script = f"{code}\n\n# --- Test Cases ---\n{test_code}\n"

    start_time = time.perf_counter()

    with tempfile.TemporaryDirectory() as tmpdir:
        script_file = Path(tmpdir) / "run_solution.py"
        script_file.write_text(full_script, encoding="utf-8")

        if docker_mode:
            # Docker execution mode (restricted container)
            cmd = [
                "docker",
                "run",
                "--rm",
                "--network", "none",
                "-m", f"{settings.SANDBOX_MAX_MEMORY_MB}m",
                "--cpus", "1.0",
                "-v", f"{tmpdir}:/workspace:ro",
                "-w", "/workspace",
                settings.DOCKER_IMAGE,
                "python", "run_solution.py",
            ]
        else:
            # Subprocess execution mode with strict timeout
            cmd = [sys.executable, str(script_file)]

        try:
            completed = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            duration_ms = (time.perf_counter() - start_time) * 1000.0
            return SandboxResult(
                passed=(completed.returncode == 0),
                stdout=completed.stdout,
                stderr=completed.stderr,
                returncode=completed.returncode,
                duration_ms=duration_ms,
                timed_out=False,
            )
        except subprocess.TimeoutExpired:
            duration_ms = (time.perf_counter() - start_time) * 1000.0
            return SandboxResult(
                passed=False,
                stdout="",
                stderr=f"Execution timed out after {timeout} seconds.",
                returncode=-1,
                duration_ms=duration_ms,
                timed_out=True,
                error="TIMEOUT",
            )
        except Exception as e:
            duration_ms = (time.perf_counter() - start_time) * 1000.0
            return SandboxResult(
                passed=False,
                stdout="",
                stderr=str(e),
                returncode=-1,
                duration_ms=duration_ms,
                timed_out=False,
                error=str(e),
            )
