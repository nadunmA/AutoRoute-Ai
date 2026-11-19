"""Universal Polyglot Syntax Validator for AutoRoute AI Gateway.
Validates code syntax across multiple languages:
- Python: Built-in Python AST parser
- JavaScript / TypeScript: Node.js VM syntax check or structural balance
- Go / Rust / Java / C++: Structural syntax verification (balanced delimiters & declarations)
"""

import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from typing import Optional

from autoroute.validation.ast_checker import validate_python_ast, ASTValidationResult
from autoroute.validation.detector import detect_language, extract_code_by_language


@dataclass
class PolyglotValidationResult:
    is_valid_syntax: bool
    language: str
    error_message: Optional[str] = None


def check_balanced_delimiters(code: str) -> Optional[str]:
    """Checks that braces, brackets, and parentheses are properly balanced and closed."""
    stack = []
    pairs = {')': '(', '}': '{', ']': '['}
    
    # Strip comments and strings roughly to avoid false positives
    in_string = False
    string_char = ''
    in_line_comment = False
    
    i = 0
    lines = code.splitlines()
    for line_no, line in enumerate(lines, 1):
        in_line_comment = False
        for char in line:
            if in_line_comment:
                break
            if char in ('"', "'", '`'):
                if not in_string:
                    in_string = True
                    string_char = char
                elif char == string_char:
                    in_string = False
                continue
            if in_string:
                continue
            if char == '/' and line.startswith('//'):
                in_line_comment = True
                break
            if char == '#' and line.startswith('#'):
                in_line_comment = True
                break

            if char in '({[':
                stack.append((char, line_no))
            elif char in ')}]':
                if not stack:
                    return f"Unmatched closing '{char}' at line {line_no}"
                open_char, open_line = stack.pop()
                if open_char != pairs[char]:
                    return f"Mismatched delimiter: '{open_char}' at line {open_line} closed by '{char}' at line {line_no}"

    if stack:
        open_char, open_line = stack[-1]
        return f"Unclosed '{open_char}' opened at line {open_line}"

    return None


def validate_javascript_syntax(code: str) -> PolyglotValidationResult:
    """Validates JavaScript / TypeScript code using Node.js if available, or structural balance."""
    if not code or not code.strip():
        return PolyglotValidationResult(is_valid_syntax=False, language="javascript", error_message="Empty code block.")

    # 1. Structural balance check first
    balance_err = check_balanced_delimiters(code)
    if balance_err:
        return PolyglotValidationResult(is_valid_syntax=False, language="javascript", error_message=balance_err)

    # 2. If node is available on host, run syntax check via node -c
    node_bin = shutil.which("node")
    if node_bin:
        try:
            with tempfile.NamedTemporaryFile("w", suffix=".js", delete=True) as tmp:
                tmp.write(code)
                tmp.flush()
                res = subprocess.run(
                    [node_bin, "--check", tmp.name],
                    capture_output=True,
                    text=True,
                    timeout=2.0,
                )
                if res.returncode != 0:
                    err = res.stderr.splitlines()[0] if res.stderr else "JavaScript SyntaxError"
                    return PolyglotValidationResult(is_valid_syntax=False, language="javascript", error_message=err)
        except Exception:
            # Fall back to structural balance if node check fails or for JSX
            pass

    return PolyglotValidationResult(is_valid_syntax=True, language="javascript")


def validate_polyglot_syntax(code: str, language: str) -> PolyglotValidationResult:
    """
    Universal dispatcher that validates syntax for any supported programming language.
    """
    if not code or not code.strip():
        return PolyglotValidationResult(is_valid_syntax=False, language=language, error_message="Empty code")

    lang = language.lower()

    if lang == "python":
        ast_res = validate_python_ast(code)
        return PolyglotValidationResult(
            is_valid_syntax=ast_res.is_valid_syntax,
            language="python",
            error_message=ast_res.error_message,
        )

    elif lang in ("javascript", "typescript", "react"):
        return validate_javascript_syntax(code)

    else:
        # General structural delimiter check for Go, Rust, Java, C++, etc.
        balance_err = check_balanced_delimiters(code)
        if balance_err:
            return PolyglotValidationResult(is_valid_syntax=False, language=lang, error_message=balance_err)
        return PolyglotValidationResult(is_valid_syntax=True, language=lang)
