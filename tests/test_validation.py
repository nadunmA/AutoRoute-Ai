from autoroute.validation.ast_checker import validate_python_ast
from autoroute.validation.sandbox import execute_in_sandbox


def test_ast_valid_python():
    valid_code = "def add(a: int, b: int) -> int:\n    return a + b\n"
    res = validate_python_ast(valid_code)
    assert res.is_valid_syntax is True
    assert "add" in res.defined_functions
    assert res.error_message is None


def test_ast_syntax_error():
    broken_code = "def add(a, b\n    return a + b"
    res = validate_python_ast(broken_code)
    assert res.is_valid_syntax is False
    assert res.error_message is not None


def test_sandbox_passing_execution():
    code = "def multiply(x, y):\n    return x * y\n"
    test_code = "assert multiply(3, 4) == 12\nassert multiply(0, 5) == 0\n"
    res = execute_in_sandbox(code, test_code, timeout_seconds=2.0, use_docker=False)
    assert res.passed is True
    assert res.returncode == 0
    assert res.timed_out is False


def test_sandbox_failing_execution():
    code = "def multiply(x, y):\n    return x + y\n"
    test_code = "assert multiply(3, 4) == 12\n"
    res = execute_in_sandbox(code, test_code, timeout_seconds=2.0, use_docker=False)
    assert res.passed is False
    assert res.returncode != 0
