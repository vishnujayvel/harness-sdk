# Steering example

A refund desk agent whose refund policy is enforced by a steering handler instead of a long system prompt. Each rule
fires only at the moment it matters:

| Moment                  | Rule                                                                | Action    |
| ----------------------- | ------------------------------------------------------------------- | --------- |
| Before `issue_refund`   | The order must have been looked up first                            | `guide`   |
| Before `issue_refund`   | A single refund can't exceed the order total                        | `guide`   |
| Before `issue_refund`   | A refund over $100 needs a human's approval                         | `confirm` |
| After the model replies | The reply must quote every refund reference issued for this request | `guide`   |

The pieces:

- `OrderTotalsProvider` is a custom `SteeringContextProvider`. It watches `AfterToolCallEvent` and records the total of
  each order from the `lookup_order` results. Its `context` is the snapshot the handler reads, and what an
  `LLMSteeringHandler` would pass to its model.
- `RefundPolicyHandler` extends `SteeringHandler`. Before a tool call, a `guide` cancels the call and returns the
  feedback to the model as the tool result. After a model reply, a `guide` discards the reply and retries the model call
  at once with the feedback added. The after-reply rule steers only a reply's first attempt, so a model that ignores it
  can't loop.
- `invokeWithApprovals` handles `confirm`: the agent stops with `stopReason: 'interrupt'`, the script asks on the
  terminal, and resumes the agent with an `InterruptResponseContent`. `y` or `yes` approves; any other answer, or
  closing the input with Ctrl+D, cancels the refund.

The agent runs tools one at a time (`toolExecutor: 'sequential'`), so a lookup and a refund requested in the same turn
are checked in order.

To express rules in plain language instead of code, see `LLMSteeringHandler` in the
[steering guide](https://strandsagents.com/docs/user-guide/sdk/agents/interventions/steering/).

## Prerequisites

- Node.js 22+
- AWS credentials with Bedrock access to the SDK's default Bedrock model, `global.anthropic.claude-sonnet-4-6`

## Run

```bash
npm install
npm start
```

The first request asks for more than the order total, so the handler steers the refund down to $59. The second asks for
$480, so the script waits for you to type `yes` or `no`. Whether the other rules fire depends on the model: a model that
looks the order up first and quotes the reference never triggers them.

The agent's printer streams a reply as the model writes it, so a reply the handler then discards still appears in the
output, followed by the `[steering]` line and the corrected reply.

The SDK is linked from `../../`, so local SDK changes are picked up after `npm run build` in `strands-ts/`.
