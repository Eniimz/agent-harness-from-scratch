"""Agent harness from scratch — no framework."""

import json
import os
from pathlib import Path
import time
import uuid

import openai
from dotenv import load_dotenv
from openai import OpenAI
from tavily import TavilyClient
import sqlite3

from registry import tool, get_schemas, dispatch

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import ConsoleSpanExporter, SimpleSpanProcessor

_provider = TracerProvider(resource=Resource.create({"service.name": "harness"}))
_provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))
trace.set_tracer_provider(_provider)
tracer = trace.get_tracer("harness")

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
tavily_client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

connection = sqlite3.connect("database.db")
cursor = connection.cursor()

cursor.execute("""

CREATE TABLE IF NOT EXISTS conversations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    content TEXT,
    run_id TEXT,
    created_at TEXT
)

""")

def _tool_call_to_dict(tc):
    if isinstance(tc, dict):
        return tc
    return {
        "id": tc.id,
        "type": getattr(tc, "type", "function"),
        "function": {
            "name": tc.function.name,
            "arguments": tc.function.arguments,
        },
    }


def _dump_messages(messages):
    dumped = []
    for m in messages:
        item = dict(m)
        if item.get("tool_calls"):
            item["tool_calls"] = [_tool_call_to_dict(tc) for tc in item["tool_calls"]]
        dumped.append(item)
    return json.dumps(dumped)


def save(run_id, messages):
    cursor.execute(
        """
        INSERT INTO conversations (content, run_id)
        VALUES (?, ?)
        """,
        (_dump_messages(messages), run_id),
    )
    connection.commit()


def load(run_id):
    cursor.execute(
        """
        SELECT content FROM conversations WHERE run_id = ?
        ORDER BY id DESC LIMIT 1
        """,
        (run_id,),
    )
    row = cursor.fetchone()
    if row is None:
        return None
    return json.loads(row[0])


MODEL = "gpt-4o-mini"
MEMORY_FILE = "memory.json"
RULES_DIR = Path("rules")
SKILLS_DIR = Path("skills")
WORKSPACE_DIR = Path("workspace")
OFFLOAD_CHARS = 20_000 * 4  # ~20k tokens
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

            with tracer.start_as_current_span("llm_call") as span:
                span.set_attribute("llm.model", MODEL)
                response = client.chat.completions.create(**kwargs)
                if usage is not None:
                    usage.record(response.usage)
                if response.usage:
                    span.set_attribute("llm.prompt_tokens", response.usage.prompt_tokens)
                    span.set_attribute("llm.completion_tokens", response.usage.completion_tokens)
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


# ── system prompt: rules (always) + skill catalog (names only) ─────────────

def _split_frontmatter(text: str) -> tuple[dict, str]:
    """Pull YAML-ish key: value lines out of a leading --- block."""
    if not text.startswith("---"):
        return {}, text
    _, fm, body = text.split("---", 2)
    meta = {}
    for line in fm.strip().splitlines():
        if ":" not in line:
            continue
        key, _, value = line.partition(":")
        meta[key.strip()] = value.strip()
    return meta, body.strip()


def load_rules() -> str:
    if not RULES_DIR.is_dir():
        return ""
    parts = [f.read_text() for f in sorted(RULES_DIR.glob("*.md"))]
    return "\n\n".join(parts)


def skill_catalog() -> str:
    """Name + description only. Full body stays on disk until load_skill."""
    if not SKILLS_DIR.is_dir():
        return ""
    lines = []
    for skill_file in sorted(SKILLS_DIR.glob("*/SKILL.md")):
        meta, _ = _split_frontmatter(skill_file.read_text())
        name = meta.get("name") or skill_file.parent.name
        desc = meta.get("description", "")
        lines.append(f"- {name}: {desc}")
    if not lines:
        return ""
    return (
        "Skills (call load_skill with the name to get the full instructions):\n"
        + "\n".join(lines)
    )


def assemble_system() -> str:
    parts = [p for p in (load_rules(), skill_catalog()) if p]
    return "\n\n".join(parts) or "You are a helpful assistant."

def write_to_file(file_path: Path, content: str):
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(content)


def read_from_file(file_path: str) -> str:
    return Path(file_path).read_text()


# ── hooks: Python the harness runs, not tools the model calls ──────────────

HOOKS: dict[str, list] = {"pre_tool": [], "post_tool": [], "stop": []}


def on(event: str):
    """Register a function for pre_tool, post_tool, or stop."""
    def wrap(fn):
        HOOKS[event].append(fn)
        return fn
    return wrap


def run_pre_tool(name, args, label=""):
    for fn in HOOKS["pre_tool"]:
        fn(name, args, label)


def run_post_tool(name, args, result):
    for fn in HOOKS["post_tool"]:
        updated = fn(name, args, result)
        if updated is not None:
            result = updated
    return result


def run_stop(text, usage, depth=0):
    for fn in HOOKS["stop"]:
        fn(text, usage, depth)
    return text


@on("pre_tool")
def log_tool(name, args, label=""):
    print(f"  {label}-> {name}({str(args)[:70]})")


@on("post_tool")
def offload_large_result(name, args, result):
    _ = args
    if not result or len(result) <= OFFLOAD_CHARS:
        return result
    path = WORKSPACE_DIR / f"{name}_{int(time.time())}.txt"
    write_to_file(path, result)
    preview = "\n".join(result.splitlines()[:10])
    print(f"  [offload] {len(result)} chars -> {path}")
    return f"full result written to {path}\n\n{preview}"

@on("stop")
def log_usage(text, usage, depth=0):
    _ = text
    if depth == 0:
        print(f"\n[usage] {usage}")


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
def load_skill(name: str) -> str:
    """Load the full instructions for a named skill.

    name: exact skill name from the catalog (folder under skills/)
    """
    allowed = all(c.isalnum() or c in "-_" for c in name) and name
    path = SKILLS_DIR / name / "SKILL.md"
    if not allowed or not path.is_file():
        return f"unknown skill: {name}"
    return path.read_text()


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


def agent_loop(messages: list, usage: Usage, label: str = "", depth: int = 0, run_id: str = "") -> str:
    with tracer.start_as_current_span("agent_turn"):
        return _agent_loop(messages, usage, label, depth, run_id)


def _agent_loop(messages: list, usage: Usage, label: str, depth: int, run_id: str) -> str:
    global _CURRENT_DEPTH
    for _ in range(MAX_ITERATIONS):
        if usage.context_pct > COMPRESS_AT:
            messages[:] = compress(messages, usage)

        _CURRENT_DEPTH = depth      # a nested loop may have changed it

        response = llm_call(messages, usage, depth=depth)
        msg = response.message

        if response.finish_reason == "stop":

            messages.append({
                "role": "assistant",
                "content": msg.content,
            })

            if run_id:
                save(run_id, messages)

            return run_stop(msg.content, usage, depth)

        messages.append({
            "role": "assistant",
            "content": None,
            "tool_calls": msg.tool_calls,
        })

        if run_id:
            save(run_id, messages)

        for tool_call in msg.tool_calls:
            name = tool_call.function.name
            args = json.loads(tool_call.function.arguments)

            run_pre_tool(name, args, label)
            with tracer.start_as_current_span("tool") as span:
                span.set_attribute("tool.name", name)
                result = run_post_tool(name, args, dispatch(name, args))

            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": result,
            })

            if run_id:
                save(run_id, messages)

    if run_id:
        save(run_id, messages)
    return run_stop("hit the iteration cap without finishing", usage, depth)


def run_sub_agent(task: str, usage: Usage, depth: int = 1) -> str:
    """Fresh context, shared Usage — only the answer comes back."""
    print(f"  [sub-agent] {task[:70]}")

    messages = [
        {"role": "system", "content":
            assemble_system()
            + "\n\nYou are a sub-agent given one specific task. Do it yourself and "
            "report back concisely — your reply is the entire result.\n\n"
            "Delegating further is almost never right: it doubles the cost and the "
            "caller ends up reading a summary of a summary. If the task feels too "
            "big, narrow it and answer what you can."},
        {"role": "user", "content": task},
    ]

    with tracer.start_as_current_span("sub-agent") as span:
        span.set_attribute("subagent.task", task[:80])
        result = agent_loop(messages, usage, label="  " * depth, depth=depth)
    print(f"  [sub-agent] done, returned {len(result)} chars")
    return result


def run_agent(prompt: str, system: str | None = None, run_id: str = "") -> str:
    global _CURRENT_USAGE

    usage = Usage(MODEL)
    _CURRENT_USAGE = usage

    messages = [
        {"role": "system", "content": system or assemble_system()},
        {"role": "user", "content": prompt},
    ]

    return agent_loop(messages, usage, run_id=run_id)


def chat(system: str | None = None, run_id: str = ""):
    """Keep messages in RAM and wait for the next user line after each stop."""
    global _CURRENT_USAGE

    usage = Usage(MODEL)
    _CURRENT_USAGE = usage
    messages = [
        {"role": "system", "content": system or assemble_system()},
    ]

    if not run_id:
        run_id = input("run id (empty = new): ").strip()

    if run_id:
        loaded = load(run_id)
        if loaded:
            messages = loaded
            print(f"resumed {run_id}")
        else:
            print(f"no checkpoint for {run_id}, starting fresh")
    else:
        run_id = str(uuid.uuid4())

    print(f"run_id: {run_id}")
    print("chat started. quit / exit / Ctrl-C to stop.")
    while True:
        try:
            prompt = input("\nyou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not prompt or prompt.lower() in ("q", "quit", "exit"):
            break

        messages.append({"role": "user", "content": prompt})
        reply = agent_loop(messages, usage, run_id=run_id)
        print(f"\nassistant: {reply}")


if __name__ == "__main__":
    chat()
