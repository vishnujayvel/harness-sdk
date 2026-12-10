# Context management example

An on-call agent reads a payments log of about 90,000 tokens to find one error line. A `ContextManager` keeps that log
out of the context window: the model is sent a short preview, and it searches the full log only for the lines it needs.

```typescript
const contextManager = new ContextManager({
  strategies: [Offload.truncate('toolResults', { previewTokens: 400 }).when({ blockThreshold: 2000 })],
})
```

What happens during the run:

1. The model calls `fetch_logs`. The result is over 2,000 tokens, so the truncate strategy replaces it with a
   head-and-tail preview that starts with `[Truncated: ...]` and ends with `[ref: <id>]`.
2. The archive is on by default, so the full result is kept there (in memory, since the agent has no `storage`) and the
   agent gets the `retrieve_context` tool.
3. The model calls `retrieve_context` with the reference and a pattern such as `ERROR`, and gets back the matching lines
   with a few lines of context around each.

At the end, the script prints the text size of each tool result in the agent's messages, which is what the model is
sent on every later call. With `contextManager: false`, the `fetch_logs` result stays the whole log.

The system prompt tells the model to search a truncated result rather than fetch it again. The `retrieve_context` tool
describes itself, but the hint makes the intended path explicit.

`contextManager: 'auto'` already truncates large tool results with tuned defaults. This example sets the strategy by
hand to show its knobs. See [Context management](https://strandsagents.com/docs/user-guide/sdk/context-management/)
for the other strategies, presets, and storage backends.

## Prerequisites

- Node.js 22+
- AWS credentials with Bedrock access to the SDK's default Bedrock model, `global.anthropic.claude-sonnet-4-6`

## Run

```bash
npm install
npm start
```

The SDK is linked from `../../`, so local SDK changes are picked up after `npm run build` in `strands-ts/`.
