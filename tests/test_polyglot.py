import pytest
from autoroute.validation.polyglot import validate_polyglot_syntax

# Valid code snippets
valid_snippets = {
    "python": """
def hello_world():
    print('Hello, World!')
""",
    "javascript": """
function helloWorld() {
    console.log('Hello, World!');
}
""",
    "jsx": (
        "javascript",
        """
export function Greeting({ name }) {
    return (
        <div className="card">
            <span>Hello, {name}!</span>
            <Badge active={true} />
        </div>
    );
}
""",
    ),
    "jsx_apostrophe": (
        "javascript",
        """
export function Banner() {
    return (<p>Don't stop</p>);
}
""",
    ),
    "typescript": """
interface User {
    id: number;
    name: string;
}

export function formatUser<T extends User>(user: T): string {
    return `${user.id}: ${user.name}`;
}
""",
    "tsx": (
        "typescript",
        """
type Props = { items: string[] };
export const List = ({ items }: Props) => (
    <>
        {items.map((item, idx) => (
            <li key={idx}>{item}</li>
        ))}
    </>
);
""",
    ),
    "rust_lifetimes": (
        "rust",
        """
pub fn longest<'a>(x: &'a str, y: &'a str) -> &'a str {
    let quote: char = '\\''; // inline comment with ( should be ignored
    if x.len() > y.len() { x } else { y }
}
""",
    ),
    "go": """
package main

import "fmt"

func main() {
    fmt.Println("Hello, World!")
}
""",
}

# Invalid code snippets
invalid_snippets = {
    "python": """
def hello_world(
    print('Hello, World!')
""",
    "javascript": """
function helloWorld() {
    console.log('Hello, World!')
""",
    "typescript": """
interface Broken {
    items: Array<string>;
    fn: (x: number => {
        return x;
    }
""",
    "rust_unclosed": (
        "rust",
        """
fn broken<'a>(x: &'a str {
    x
}
""",
    ),
    "go": """
package main

import "fmt"

func main() {
    fmt.Println("Hello, World!"
}
""",
}


def _unpack(spec):
    if isinstance(spec, tuple):
        return spec
    return None, spec


@pytest.mark.parametrize("name, spec", valid_snippets.items())
def test_validate_polyglot_syntax_valid(name, spec):
    lang, code = _unpack(spec)
    result = validate_polyglot_syntax(code, lang or name)
    assert result.is_valid_syntax is True, f"{name} failed unexpectedly: {result.error_message}"


@pytest.mark.parametrize("name, spec", invalid_snippets.items())
def test_validate_polyglot_syntax_invalid(name, spec):
    lang, code = _unpack(spec)
    result = validate_polyglot_syntax(code, lang or name)
    assert result.is_valid_syntax is False, f"{name} passed unexpectedly"
