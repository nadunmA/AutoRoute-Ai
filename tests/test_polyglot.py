import pytest
from autoroute.validation.polyglot import validate_polyglot_syntax

# Valid code snippets
valid_snippets = {
    'python': """
def hello_world():
    print('Hello, World!')
""",
    'javascript': """
function helloWorld() {
    console.log('Hello, World!');
}
""",
    'go': """
package main

import "fmt"

func main() {
    fmt.Println("Hello, World!")
}
"""
}

# Invalid code snippets
invalid_snippets = {
    'python': """
def hello_world(
    print('Hello, World!')
""",
    'javascript': """
function helloWorld() {
    console.log('Hello, World!')
""",
    'go': """
package main

import "fmt"

func main() {
    fmt.Println("Hello, World!"
}
"""
}

@pytest.mark.parametrize('language, code', valid_snippets.items())
def test_validate_polyglot_syntax_valid(language, code):
    result = validate_polyglot_syntax(code, language)
    assert result.is_valid_syntax is True

@pytest.mark.parametrize('language, code', invalid_snippets.items())
def test_validate_polyglot_syntax_invalid(language, code):
    result = validate_polyglot_syntax(code, language)
    assert result.is_valid_syntax is False
