"""Polyglot Language Detector and Multi-Language Code Extractor for AutoRoute AI.
Detects programming language from user prompt and LLM markdown fences,
and extracts clean, syntax-verifiable code for any target language.
"""

import re
from typing import Dict, List, Optional, Set, Tuple

# Mapping of canonical language identifiers to code fence tags
LANGUAGE_TAGS: Dict[str, Set[str]] = {
    "python": {"python", "py", "python3"},
    "javascript": {"javascript", "js", "jsx", "node", "mjs", "cjs"},
    "typescript": {"typescript", "ts", "tsx"},
    "go": {"go", "golang"},
    "rust": {"rust", "rs"},
    "java": {"java"},
    "cpp": {"cpp", "c++", "cc", "cxx", "hpp", "hh"},
    "c": {"c", "h"},
    "sql": {"sql", "pgsql", "mysql", "sqlite"},
    "html": {"html", "htm"},
    "css": {"css", "scss", "sass"},
    "shell": {"bash", "sh", "zsh", "shell"},
}

# Reverse lookup: tag -> canonical language
TAG_TO_LANGUAGE: Dict[str, str] = {
    tag.lower(): lang
    for lang, tags in LANGUAGE_TAGS.items()
    for tag in tags
}

# Tier 1: Unambiguous explicit language / framework names (checked with word boundaries first)
EXPLICIT_LANGUAGE_PATTERNS: List[Tuple[str, str]] = [
    ("typescript", r"\b(typescript|tsx|ts)\b"),
    ("javascript", r"\b(javascript|js|jsx|react|reactjs|nextjs|nodejs|express|vue|vuejs)\b"),
    ("python", r"\b(python|python3|py|fastapi|flask|django|numpy|pandas|pytest|pydantic)\b"),
    ("java", r"\b(java|spring\s*boot|springboot|maven|gradle|jvm)\b"),
    (
        "go",
        r"\b(golang|goroutine|goroutines|gin|fiber|echo|net/http)\b"
        r"|\b(in|using|with|a|for)\s+go\b"
        r"|\bgo\s+(function|code|script|program|struct|channel|api|backend|server|service|handler|middleware|app|application|module|package|with)\b",
    ),
    ("rust", r"\b(rust|cargo|borrow\s*checker)\b"),
    ("cpp", r"(c\+\+|\bcpp\b|\bstd::|\bcout\b)"),
    ("c", r"\bc\s+(language|program|code|pointer|struct)\b|\b(malloc|printf)\b"),
    ("sql", r"\b(sql|postgres|postgresql|mysql|sqlite)\b"),
]

# Tier 2: Syntax/idiom fallback heuristics when no explicit language is named
SYNTAX_HEURISTICS: List[Tuple[str, List[str]]] = [
    ("typescript", ["type alias", "generic type", ": string", ": number", ": boolean"]),
    ("javascript", ["usestate", "useeffect", "console.log", "const ", "=>"]),
    ("java", ["public class", "public static void main", "system.out.println"]),
    ("go", ["package main", "func main"]),
    ("rust", ["fn main", "result<", "option<"]),
    ("cpp", ["vector<", "template<", "#include <iostream>"]),
    ("sql", ["select ", "insert into", "create table", "inner join", "left join"]),
    ("python", ["def ", "async def", "import ", "__init__"]),
]


def detect_language_from_fence(content: str) -> Optional[str]:
    """Detects canonical language from markdown code block tags in the text."""
    tags = re.findall(r"```([a-zA-Z0-9_+#-]+)", content)
    for tag in tags:
        lang = TAG_TO_LANGUAGE.get(tag.lower())
        if lang and lang != "shell":
            return lang
    return None


def detect_language_from_prompt(prompt: str) -> str:
    """Infers canonical programming language from user prompt text."""
    lower_prompt = prompt.lower()

    # Priority 1: Explicit language or framework mentions (prevents 'Java interface' -> TS collisions)
    for lang, pattern in EXPLICIT_LANGUAGE_PATTERNS:
        if re.search(pattern, lower_prompt):
            return lang

    # Priority 2: Code/syntax idiom clues
    for lang, keywords in SYNTAX_HEURISTICS:
        if any(kw in lower_prompt for kw in keywords):
            return lang

    return "python"


def detect_language(prompt: str, generated_content: str = "") -> str:
    """
    Comprehensive language detection:
    First checks explicit code fences in generated content, then falls back to prompt heuristics.
    """
    if generated_content:
        fence_lang = detect_language_from_fence(generated_content)
        if fence_lang:
            return fence_lang

    return detect_language_from_prompt(prompt)


def extract_code_by_language(content: str, language: str = "python") -> str:
    """
    Extracts code blocks matching the target language.
    Filters out shell/bash installation steps.
    """
    target_tags = LANGUAGE_TAGS.get(language, {language})

    # Supports both multi-line and single-line fenced blocks
    pattern = r"```([a-zA-Z0-9_+#-]*)\s+(.*?)```"
    matches = re.findall(pattern, content, re.DOTALL)

    target_blocks: List[str] = []
    generic_blocks: List[str] = []

    non_code_tags = {"bash", "sh", "shell", "zsh", "cmd", "terminal", "text", "output", "json"}

    for tag, code in matches:
        tag_clean = tag.strip().lower()
        if tag_clean in target_tags:
            target_blocks.append(code.strip())
        elif not tag_clean or tag_clean not in non_code_tags:
            generic_blocks.append(code.strip())

    if target_blocks:
        return "\n\n".join(target_blocks)

    if generic_blocks:
        return "\n\n".join(generic_blocks)

    return content.strip()


def extract_with_language(prompt: str, generated_content: str) -> Tuple[str, str]:
    """Convenience helper returning (canonical_language, clean_extracted_code)."""
    lang = detect_language(prompt, generated_content)
    code = extract_code_by_language(generated_content, lang)
    return lang, code