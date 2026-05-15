"""
Tool schemas (OpenAI format) and implementations for the Groq agent.

Two things live here:
  1. TOOLS — JSON-schema descriptions the *model* sees. The model picks a
             tool based on its `description`, so prompt engineering happens
             right here in the schema. OpenAI's format wraps each tool in
             {"type": "function", "function": {...}} with the schema under
             "parameters" (Anthropic uses "input_schema" with no wrapper).
  2. execute_tool() — dispatch table the *runtime* uses to actually run a
             tool when the model asks for it.
"""

from __future__ import annotations

import ast
import operator
import os
from pathlib import Path

from ddgs import DDGS


# ---------------------------------------------------------------------------
# 1. Tool schemas — what the model sees (OpenAI / Groq format)
# ---------------------------------------------------------------------------
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": (
                "Evaluate a math expression and return the numeric result. "
                "Supports +, -, *, /, **, parentheses, and unary minus. "
                "Use this for any arithmetic — do not compute in your head."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "A math expression, e.g. '22 * 1.15 * 9/5 + 32'",
                    }
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": (
                "Search the web via DuckDuckGo and return the top results "
                "(title, url, snippet). Use this for current events, facts you "
                "are unsure of, or anything that needs up-to-date information."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query"},
                    "max_results": {
                        "type": "integer",
                        "description": "How many results to return (1-10).",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": (
                "Read the contents of a text file from the local filesystem. "
                "Paths are resolved relative to the current working directory."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path to read."}
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": (
                "Write text content to a file, OVERWRITING it if it exists. "
                "Creates parent directories if needed."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path to write."},
                    "content": {"type": "string", "description": "Text to write."},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List entries in a directory (non-recursive).",
            "parameters": {
                "type": "object",
                "properties": {
                    "directory": {
                        "type": "string",
                        "description": "Directory path. Defaults to '.'.",
                    }
                },
            },
        },
    },
]


# ---------------------------------------------------------------------------
# 2. Tool implementations — what the runtime executes
# ---------------------------------------------------------------------------

# A tiny safe evaluator. `eval()` would let the model run arbitrary Python,
# which is a huge footgun once the model is choosing the input.
_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
    ast.Mod: operator.mod,
    ast.FloorDiv: operator.floordiv,
}


def _safe_eval(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
        return _SAFE_OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPS:
        return _SAFE_OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError(f"Unsupported expression: {ast.dump(node)}")


def calculator(expression: str) -> str:
    tree = ast.parse(expression, mode="eval")
    return str(_safe_eval(tree))


def web_search(query: str, max_results: int = 5) -> str:
    max_results = max(1, min(int(max_results), 10))
    with DDGS() as ddgs:
        results = list(ddgs.text(query, max_results=max_results))
    if not results:
        return "No results."
    lines = []
    for i, r in enumerate(results, 1):
        title = r.get("title", "")
        url = r.get("href") or r.get("url", "")
        body = r.get("body", "")
        lines.append(f"{i}. {title}\n   {url}\n   {body}")
    return "\n".join(lines)


def read_file(path: str) -> str:
    return Path(path).read_text(encoding="utf-8")


def write_file(path: str, content: str) -> str:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    return f"Wrote {len(content)} chars to {p.resolve()}"


def list_files(directory: str = ".") -> str:
    entries = sorted(os.listdir(directory))
    return "\n".join(entries) if entries else "(empty)"


TOOL_IMPLS = {
    "calculator": calculator,
    "web_search": web_search,
    "read_file": read_file,
    "write_file": write_file,
    "list_files": list_files,
}


def execute_tool(name: str, tool_input: dict) -> tuple[str, bool]:
    """Run a tool by name. Returns (result_text, is_error)."""
    impl = TOOL_IMPLS.get(name)
    if impl is None:
        return f"Unknown tool: {name}", True
    try:
        return str(impl(**tool_input)), False
    except Exception as exc:
        # Returning the error as a tool_result (instead of raising) lets the
        # model see what went wrong and try again — a key agent behaviour.
        return f"{type(exc).__name__}: {exc}", True
