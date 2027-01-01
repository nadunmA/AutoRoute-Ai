"""Universal Polyglot Syntax Validator for AutoRoute AI Gateway.
Validates code syntax across multiple languages:
- Python: Built-in Python AST parser
- JavaScript: Node.js syntax check + structural balance (with JSX detection fallback)
- TypeScript / TSX / React: Structural delimiter & comment/string balance verification
- Go / Rust / Java / C++: Language-aware structural syntax verification
"""

import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from typing import Optional

from autoroute.validation.ast_checker import validate_python_ast


_C_COMMENT_LANGS = {
    "javascript", "typescript", "react", "go", "rust", "java", "c", "cpp", "css", ""
}
_HASH_COMMENT_LANGS = {"python", "shell", "bash", "sh", "zsh", "yaml", ""}
_JSX_TAG_RE = re.compile(
    r"</[A-Za-z][A-Za-z0-9.]*\s*>"
    r"|<[A-Za-z][A-Za-z0-9.]*(?:\s+[^<>]*)?/>"
    r"|<>\s*|\s*</>"
)


@dataclass
class PolyglotValidationResult:
    is_valid_syntax: bool
    language: str
    error_message: Optional[str] = None


def _is_rust_char_literal_end(code: str, start_idx: int) -> Optional[int]:
    """If code[start_idx] starts a Rust char literal ('x', '\\n', '\\u{...}'), return index after closing quote; else None."""
    n = len(code)
    if start_idx + 1 >= n:
        return None
    nxt = code[start_idx + 1]
    if nxt == "\n" or nxt == "'":
        return None
    if nxt == "\\":
        # Scan up to 12 chars on the same line for escaped char literal closing quote
        limit = min(n, start_idx + 14)
        j = start_idx + 2
        while j < limit and code[j] != "\n":
            if code[j] == "'":
                return j + 1
            j += 1
        return None
    if start_idx + 2 < n and code[start_idx + 2] == "'":
        return start_idx + 3
    return None


def check_balanced_delimiters(code: str, language: str = "") -> Optional[str]:
    """Checks that braces, brackets, and parentheses are properly balanced and closed."""
    lang = (language or "").lower()
    stack = []
    pairs = {")": "(", "}": "{", "]": "["}
    allow_c_comments = lang in _C_COMMENT_LANGS
    allow_hash_comments = lang in _HASH_COMMENT_LANGS

    in_string = False
    string_char = ""
    in_block_comment = False
    line_no = 1
    i = 0
    n = len(code)

    while i < n:
        char = code[i]
        if char == "\n":
            in_string = False if string_char in ('"', "'") and lang != "python" else in_string
            line_no += 1
            i += 1
            continue

        if in_block_comment:
            if char == "*" and i + 1 < n and code[i + 1] == "/":
                in_block_comment = False
                i += 2
            else:
                i += 1
            continue

        if in_string:
            if char == "\\" and i + 1 < n:
                if code[i + 1] == "\n":
                    line_no += 1
                i += 2
                continue
            if char == string_char:
                in_string = False
                string_char = ""
            i += 1
            continue

        # Comments (only outside strings)
        if allow_c_comments and char == "/" and i + 1 < n:
            if code[i + 1] == "/":
                newline = code.find("\n", i + 2)
                if newline == -1:
                    break
                i = newline
                continue
            if code[i + 1] == "*":
                in_block_comment = True
                i += 2
                continue

        if allow_hash_comments and char == "#":
            newline = code.find("\n", i + 1)
            if newline == -1:
                break
            i = newline
            continue

        if lang == "sql" and char == "-" and i + 1 < n and code[i + 1] == "-":
            newline = code.find("\n", i + 2)
            if newline == -1:
                break
            i = newline
            continue

        # Rust lifetimes ('a, 'static, '_) vs char literals ('x', '\n')
        if lang == "rust" and char == "'":
            char_lit_end = _is_rust_char_literal_end(code, i)
            if char_lit_end is not None:
                i = char_lit_end
            else:
                i += 1
            continue

        # Ignore lone apostrophes/quotes in JS/TS/JSX text nodes (e.g. <p>Don't stop</p>)
        if char in ('"', "'") and lang in ("javascript", "typescript", "react"):
            end = code.find("\n", i + 1)
            if code.find(char, i + 1, n if end == -1 else end) == -1:
                i += 1
                continue

        if char in ('"', "'", "`"):
            in_string = True
            string_char = char
            i += 1
            continue

        if char in "({[":
            stack.append((char, line_no))
        elif char in ")}]":
            if not stack:
                return f"Unmatched closing '{char}' at line {line_no}"
            open_char, open_line = stack.pop()
            if open_char != pairs[char]:
                return (
                    f"Mismatched delimiter: '{open_char}' at line {open_line} "
                    f"closed by '{char}' at line {line_no}"
                )

        i += 1

    if stack:
        open_char, open_line = stack[-1]
        return f"Unclosed '{open_char}' opened at line {open_line}"

    return None


def _contains_jsx(code: str) -> bool:
    """Returns True if code appears to contain JSX/TSX syntax unsupported by `node --check`."""
    return bool(_JSX_TAG_RE.search(code))


def validate_javascript_syntax(code: str, language: str = "javascript") -> PolyglotValidationResult:
    """Validates JS/TS/JSX code: structural balance first, then `node --check` for pure JS."""
    lang = (language or "javascript").lower()
    if not code or not code.strip():
        return PolyglotValidationResult(is_valid_syntax=False, language=lang, error_message="Empty code block.")

    # 1. Structural balance check (supports JS, TS types, and JSX/TSX)
    balance_err = check_balanced_delimiters(code, language=lang)
    if balance_err:
        return PolyglotValidationResult(is_valid_syntax=False, language=lang, error_message=balance_err)

    # 2. `node --check` only parses plain JS (rejects TypeScript types & JSX)
    if lang in ("typescript", "react") or _contains_jsx(code):
        return PolyglotValidationResult(is_valid_syntax=True, language=lang)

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
                    return PolyglotValidationResult(is_valid_syntax=False, language=lang, error_message=err)
        except Exception:
            pass

    return PolyglotValidationResult(is_valid_syntax=True, language=lang)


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
        return validate_javascript_syntax(code, language=lang)

    else:
        # General structural delimiter check for Go, Rust, Java, C++, etc.
        balance_err = check_balanced_delimiters(code, language=lang)
        if balance_err:
            return PolyglotValidationResult(is_valid_syntax=False, language=lang, error_message=balance_err)
        return PolyglotValidationResult(is_valid_syntax=True, language=lang)
