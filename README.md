# agent-harness-from-scratch

What a packaged harness does for you, rebuilt in one file. No LangGraph, no Agent SDK.

Tool registry, retry, cost tracking, compression, skills, hooks, SQLite resume, OpenTelemetry spans, sub-agents. Small enough to read in one sitting.

## Run it

```bash
pip install -r requirements.txt
cp .env.example .env        # OpenAI + Tavily keys
python harness.py
```

Empty run id = new chat. Paste a previous id to resume. `quit` or Ctrl-C to stop.

Spans print to the terminal when each `llm_call` / `tool` / `agent_turn` ends (`ConsoleSpanExporter`). Swap that exporter for Phoenix or LangSmith later — the wrap sites stay.

## Layout

| Path | What it is |
|---|---|
| `harness.py` | loop, compression, chat, SQLite, OTEL |
| `registry.py` | `@tool` → JSON schema + `dispatch` |
| `rules/*.md` | always-on system prompt |
| `skills/*/SKILL.md` | name + description in context; body via `load_skill` |
| `workspace/` | offloaded tool results (>~20k tokens) |
| `database.db` | checkpoints, gitignored |

## Notes

**The message list can't be sliced anywhere.** An assistant message with `tool_calls` has to be followed immediately by its tool results. Compress across that boundary and the next call 400s.

**Not every error is worth retrying.** 429s, timeouts and 5xx are. A 400 isn't — it fails identically, three times slower, and buries the actual bug.

**Billing is on cumulative tokens; compression triggers on the current prompt size.** Different numbers. Only one tells you how full the window is.

**Rules vs skills.** Rules are standing constraints, always in message 0. Skills are procedures: catalog in the prompt, full file only after a tool call.

**Tool results that are too large don't belong in the window.** Over ~20k tokens they go to `workspace/` and the model sees a path + 10-line preview. Compression is the other half: old *turns* get summarized at 85%.

**OpenAI `tool_calls` are objects, not dicts.** `json.dumps` on the live `messages` list throws. Convert before SQLite.

**Parallel tool calls cost a whole-file async conversion**, because one async leaf forces every caller above it. In LangGraph that's two edges from `START`.

## Cut on purpose

- LiteLLM / Temporal
- Sandbox / secrets brokering
- Full Claude Code hook list (this has `pre_tool`, `post_tool`, `stop`)
- Prompt cache, tool-result read-back after offload

## Limitations

- Tool calls run sequentially
- Module globals (`_CURRENT_USAGE`, `_CURRENT_DEPTH`) where a context object belongs
