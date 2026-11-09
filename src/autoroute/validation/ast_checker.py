import ast
from dataclasses import dataclass
from typing import List, Optional


@dataclass
class ASTValidationResult:
    is_valid_syntax: bool
    error_message: Optional[str] = None
    line_number: Optional[int] = None
    defined_functions: List[str] = None
    defined_classes: List[str] = None
    imported_modules: List[str] = None

    def __post_init__(self):
        if self.defined_functions is None:
            self.defined_functions = []
        if self.defined_classes is None:
            self.defined_classes = []
        if self.imported_modules is None:
            self.imported_modules = []


def validate_python_ast(code: str) -> ASTValidationResult:
    """
    Validates Python code syntax using the standard Abstract Syntax Tree (AST).
    Checks for syntax errors and inspects top-level declarations.
    """
    if not code or not code.strip():
        return ASTValidationResult(is_valid_syntax=False, error_message="Empty code block provided.")

    try:
        parsed_tree = ast.parse(code)
    except SyntaxError as e:
        return ASTValidationResult(
            is_valid_syntax=False,
            error_message=f"{e.msg} (at line {e.lineno})",
            line_number=e.lineno,
        )
    except Exception as e:
        return ASTValidationResult(
            is_valid_syntax=False,
            error_message=str(e),
        )

    # Extract declared symbols
    functions: List[str] = []
    classes: List[str] = []
    imports: List[str] = []

    for node in ast.walk(parsed_tree):
        if isinstance(node, ast.FunctionDef) or isinstance(node, ast.AsyncFunctionDef):
            functions.append(node.name)
        elif isinstance(node, ast.ClassDef):
            classes.append(node.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                imports.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                imports.append(node.module)

    return ASTValidationResult(
        is_valid_syntax=True,
        defined_functions=functions,
        defined_classes=classes,
        imported_modules=imports,
    )
