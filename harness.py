"""Agent harness from scratch — no framework."""

import json
import os
import time

import openai
from dotenv import load_dotenv
from openai import OpenAI
from tavily import TavilyClient

from registry import tool, get_schemas, dispatch

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
tavily_client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

MODEL = "gpt-4o-mini"
MEMORY_FILE = "memory.json"
MAX_ITERATIONS = 10


# ── cost tracking ──────────────────────────────────────────────────────────

# usd per 1M tokens
PRICING = {
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "gpt-4o":      {"input": 2.50, "output": 10.00},
}

CONTEXT_WINDOW = {"gpt-4o-mini": 128_000, "gpt-4o": 128_000}


class Usage:
    def __init__(self, model: str):
        self.model = model
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.context_tokens = 0     # last call's prompt, not the sum

    def record(self, usage):
        self.calls += 1
        self.input_tokens += usage.prompt_tokens
        self.output_tokens += usage.completion_tokens
        self.context_tokens = usage.prompt_tokens

    @property
    def cost(self) -> float:
        rates = PRICING.get(self.model, {"input": 0, "output": 0})
        return (self.input_tokens * rates["input"]
                + self.output_tokens * rates["output"]) / 1_000_000

    @property
    def context_pct(self) -> float:
        return self.context_tokens / CONTEXT_WINDOW.get(self.model, 128_000)

    def __str__(self):
        return (f"{self.calls} calls | {self.input_tokens:,} in + {self.output_tokens:,} out"
                f" | ${self.cost:.4f} | context {self.context_tokens:,} ({self.context_pct:.1%})")


# ── retry ──────────────────────────────────────────────────────────────────

MAX_RETRIES = 3

# transient only — 400/401/404 fail the same way on retry
RETRYABLE = (
    openai.RateLimitError,
    openai.APITimeoutError,
    openai.InternalServerError,
    openai.APIConnectionError,
)

MAX_SUBAGENT_DEPTH = 1


def _tools_for_depth(depth: int) -> list[dict]:
    """Hide delegate at max depth instead of rejecting the call."""
    schemas = get_schemas()
    if depth >= MAX_SUBAGENT_DEPTH:
        return [s for s in schemas if s["function"]["name"] != "delegate"]
    return schemas


def llm_call(messages, usage: "Usage | None" = None, use_tools: bool = True, depth: int = 0):
    last_error = None

    for attempt in range(MAX_RETRIES):
        try:
            kwargs = {"model": MODEL, "messages": messages}
            if use_tools:
                kwargs["tools"] = _tools_for_depth(depth)

            response = client.chat.completions.create(**kwargs)
            if usage is not None:
                usage.record(response.usage)
            return response.choices[0]

        except RETRYABLE as e:
            last_error = e
            if attempt < MAX_RETRIES - 1:
                wait = 2 ** attempt
                print(f"  [retry] {type(e).__name__} ({attempt + 1}/{MAX_RETRIES}), waiting {wait}s")
                time.sleep(wait)

    raise RuntimeError(f"llm_call failed after {MAX_RETRIES} attempts") from last_error


# ── compression ────────────────────────────────────────────────────────────

COMPRESS_AT = 0.85
KEEP_RECENT = 6


def _safe_cut(messages: list, cut: int) -> int:
    """Tool results must stay attached to their assistant call."""
    while cut < len(messages) and messages[cut].get("role") == "tool":
        cut -= 1
    return max(cut, 1)


def compress(messages: list, usage: "Usage") -> list:
    if len(messages) <= KEEP_RECENT + 1:
        return messages

    cut = _safe_cut(messages, len(messages) - KEEP_RECENT)

    system = messages[0]
    old = messages[1:cut]
    recent = messages[cut:]

    if not old:
        return messages

    transcript = [
        f"{m['role']}: {str(m['content'])[:500]}"
        for m in old if m.get("content") is not None
    ]

    summary = llm_call(
        messages=[
            {"role": "system", "content":
                "Summarize this conversation. Keep every fact, decision, tool result "
                "and open task — this replaces the originals."},
            {"role": "user", "content": "\n".join(transcript)},
        ],
        usage=usage,
        use_tools=False,
    )

    print(f"  [compress] {len(messages)} messages -> {2 + len(recent)}")

    summary_msg = {
        "role": "user",
        "content": "[summary of earlier conversation]\n" + summary.message.content,
    }
    return [system, summary_msg, *recent]


# ── tools ──────────────────────────────────────────────────────────────────

@tool
def web_search(search_query: str) -> str:
    """Search the web for current or factual information.

    search_query: what to search for
    """
    return json.dumps(tavily_client.search(search_query)["results"])


@tool
def write_to_memory(memory_key: str, memory_value: str) -> str:
    """Save a fact to long-term memory so it survives past this conversation.

    memory_key: what this fact is about
    memory_value: the fact itself
    """
    memory = _load_memory()
    memory[memory_key] = memory_value
    with open(MEMORY_FILE, "w") as f:
        json.dump(memory, f, indent=2)
    return f"saved {memory_key}"


@tool
def read_from_memory(memory_key: str) -> str:
    """Read a previously saved fact back out of long-term memory.

    memory_key: which fact to look up
    """
    return _load_memory().get(memory_key, f"nothing stored under '{memory_key}'")


@tool
def delegate(task: str) -> str:
    """Hand a self-contained task to a sub-agent and get back just its answer.

    Only worth it for multi-step work that produces intermediate output you
    don't need. A single search isn't worth delegating — just do it yourself.
    You only get a summary back, so anything you need the detail of, do directly.

    task: the full task, written so someone with no other context can do it
    """
    if _CURRENT_DEPTH >= MAX_SUBAGENT_DEPTH:
        return "cannot delegate: max sub-agent depth reached, do the task yourself"
    return run_sub_agent(task, _CURRENT_USAGE, depth=_CURRENT_DEPTH + 1)


def _load_memory() -> dict:
    if not os.path.exists(MEMORY_FILE):
        return {}
    with open(MEMORY_FILE, "r") as f:
        return json.load(f)


# ── the loop ───────────────────────────────────────────────────────────────

# dispatch() only forwards the model's args, so tools read these instead
_CURRENT_USAGE: "Usage | None" = None
_CURRENT_DEPTH: int = 0


def agent_loop(messages: list, usage: Usage, label: str = "", depth: int = 0) -> str:
    global _CURRENT_DEPTH

    for _ in range(MAX_ITERATIONS):
        if usage.context_pct > COMPRESS_AT:
            messages = compress(messages, usage)

        _CURRENT_DEPTH = depth      # a nested loop may have changed it

        response = llm_call(messages, usage, depth=depth)
        msg = response.message

        if response.finish_reason == "stop":
            return msg.content

        messages.append({
            "role": "assistant",
            "content": None,
            "tool_calls": msg.tool_calls,
        })

        for tool_call in msg.tool_calls:
            name = tool_call.function.name
            args = json.loads(tool_call.function.arguments)

            print(f"  {label}-> {name}({str(args)[:70]})")

            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": dispatch(name, args),
            })

    return "hit the iteration cap without finishing"


def run_sub_agent(task: str, usage: Usage, depth: int = 1) -> str:
    """Fresh context, shared Usage — only the answer comes back."""
    print(f"  [sub-agent] {task[:70]}")

    messages = [
        {"role": "system", "content":
            "You are a sub-agent given one specific task. Do it yourself and report "
            "back concisely — your reply is the entire result.\n\n"
            "Delegating further is almost never right: it doubles the cost and the "
            "caller ends up reading a summary of a summary. If the task feels too "
            "big, narrow it and answer what you can."},
        {"role": "user", "content": task},
    ]

    result = agent_loop(messages, usage, label="  " * depth, depth=depth)
    print(f"  [sub-agent] done, returned {len(result)} chars")
    return result


def run_agent(prompt: str, system: str | None = None) -> str:
    global _CURRENT_USAGE

    usage = Usage(MODEL)
    _CURRENT_USAGE = usage

    messages = [
        {"role": "system", "content": system or "You are a helpful assistant."},
        {"role": "user", "content": prompt},
    ]

    result = agent_loop(messages, usage)
    print(f"\n[usage] {usage}")
    return result


if __name__ == "__main__":
    print(run_agent(
        "use a sub-agent to research recent AI agent framework news, then write "
        "a short x post about the most interesting finding"
    ))
