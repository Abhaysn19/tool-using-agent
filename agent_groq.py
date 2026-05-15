"""
Same minimal tool-using agent as agent.py, but pointed at Groq (free).

Groq exposes an OpenAI-compatible API, so we use the openai SDK and just
override base_url + api_key. The agent loop is identical in spirit to
agent.py — only the API shape differs:
  - "stop_reason == tool_use"  →  "finish_reason == tool_calls"
  - tool result role "user"    →  role "tool" with tool_call_id
  - tool input is a dict       →  tool arguments are a JSON STRING (parse it)

Run:  python agent_groq.py
Env:  GROQ_API_KEY must be set.
"""

from __future__ import annotations

import json
import os
import sys

from dotenv import load_dotenv
from openai import OpenAI

from tools_openai import TOOLS, execute_tool

# Load GROQ_API_KEY (and anything else) from a .env file next to this script.
load_dotenv()


MODEL = "openai/gpt-oss-120b"   # strong tool-use on Groq; see alternatives below
MAX_TURNS = 10

SYSTEM_PROMPT = (
    "You are a helpful research assistant with access to tools. "
    "When a question needs math, current info, or files, USE A TOOL — "
    "do not guess. Chain tools if needed (e.g. search, then read, then "
    "calculate). When you have enough information, answer the user directly."
)


def _print_step(label: str, body: str = "") -> None:
    print(f"\n\033[1;36m[{label}]\033[0m {body}")


def run_agent(user_message: str) -> str:
    client = OpenAI(
        base_url="https://api.groq.com/openai/v1",
        api_key=os.environ["GROQ_API_KEY"],
    )

    messages: list[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_message},
    ]

    for turn in range(MAX_TURNS):
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=TOOLS,
            max_tokens=2048,
        )

        choice = response.choices[0]
        msg = choice.message

        if choice.finish_reason == "stop":
            final = msg.content or ""
            _print_step("FINAL", final)
            return final

        if choice.finish_reason != "tool_calls":
            return f"(stopped: {choice.finish_reason})"

        # Append the assistant turn (must include tool_calls so the API can
        # match each subsequent tool result back to the right call).
        messages.append(
            {
                "role": "assistant",
                "content": msg.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in (msg.tool_calls or [])
                ],
            }
        )

        if msg.content and msg.content.strip():
            _print_step("THINKING", msg.content.strip())

        for tc in msg.tool_calls or []:
            name = tc.function.name
            # OpenAI gives tool args as a JSON STRING (not a dict like Anthropic).
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError as exc:
                args = {}
                _print_step("TOOL ARG PARSE ERROR", str(exc))

            _print_step(f"TOOL CALL: {name}", json.dumps(args, indent=2))
            result_text, is_error = execute_tool(name, args)
            _print_step(
                f"TOOL RESULT ({'error' if is_error else 'ok'})",
                result_text[:500] + ("..." if len(result_text) > 500 else ""),
            )

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": result_text,
                }
            )

    return "(hit MAX_TURNS without finishing)"


def main() -> None:
    if not os.environ.get("GROQ_API_KEY"):
        print("ERROR: GROQ_API_KEY is not set in the environment.")
        sys.exit(1)

    print("Tool-using agent (Groq). Type a question, or 'quit' to exit.")
    print(
        f"Model: {MODEL}   Tools: "
        f"{', '.join(t['function']['name'] for t in TOOLS)}"
    )
    while True:
        try:
            q = input("\n\033[1;33myou>\033[0m ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q or q.lower() in {"quit", "exit"}:
            break
        run_agent(q)


if __name__ == "__main__":
    main()
