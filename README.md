# agent-harness-from-scratch

What LangGraph does for you, rebuilt from scratch in ~270 lines.

Tool registry, retry, token/cost tracking, context compression, sub-agents. No framework. Small enough to read in one sitting.

## Run it

```bash
pip install -r requirements.txt
cp .env.example .env        # add your OpenAI + Tavily keys
python harness.py
```

## Notes

**The message list can't be sliced anywhere.** An assistant message with `tool_calls` has to be followed immediately by its tool results. Compress across that boundary and the next call 400s.

**Not every error is worth retrying.** 429s, timeouts and 5xx are. A 400 isn't — it fails identically, three times slower, and buries the actual bug.

**Billing is on cumulative tokens; compression triggers on the current prompt size.** Different numbers. Only one tells you how full the window is.

**Parallel tool calls cost a whole-file async conversion**, because one async leaf forces every caller above it. In LangGraph that's two edges from `START`.

## Limitations

- Tool calls run sequentially
- Module globals where a context object belongs
- One run per process
