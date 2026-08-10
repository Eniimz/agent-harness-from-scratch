# agent-harness-from-scratch

What LangGraph does for you, rebuilt from scratch in ~270 lines.

Built this to see what the frameworks were actually doing underneath. It's small enough to read in one sitting.

## What's in it

| | |
|---|---|
| **Tool registry** | `@tool` generates the JSON schema from the function signature and docstring. Dispatch is one line instead of an `if/elif` chain. |
| **Retry** | Transient errors only, with exponential backoff. |
| **Cost tracking** | Tokens and dollars per run, plus how full the context window is. |
| **Compression** | Summarizes old messages when the window fills. |
| **Sub-agents** | Delegate to a child with its own context; only the answer comes back. |

## Run it

```bash
pip install -r requirements.txt
cp .env.example .env        # add your OpenAI + Tavily keys
python harness.py
```

## Four things the framework was handling

**The message list can't be sliced anywhere.** An assistant message with `tool_calls` has to be followed immediately by its tool results. Compress across that boundary and the next call 400s. That's what `_safe_cut` is for.

**Not every error is worth retrying.** 429s, timeouts and 5xx are. A 400 isn't — it fails identically, three times slower, and buries the actual bug.

**You're billed on cumulative tokens, but compression triggers on the current prompt size.** Different numbers. Only one of them tells you how close the window is to full.

**Parallel tool calls cost a whole-file async conversion**, because one async leaf forces every caller above it. In LangGraph that's two edges from `START`.

That last one is the trade. The framework owns the scheduling, so it can hand you concurrency for free. A harness that runs your code directly has nothing to schedule.

## Limitations

- Tool calls run sequentially, not in parallel
- Module-level globals where a context object belongs — `dispatch()` only forwards the model's args, so tools have no other channel to the run's state
- One run per process
