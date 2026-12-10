import { Agent, BedrockModel, tool } from '@strands-agents/sdk'
import { ContextManager, Offload } from '@strands-agents/sdk/context-manager'
import { z } from 'zod'

const SERVICE = 'payments'
const LOG_LINES = 4000
const ERROR_LINE = 2718

const fetchLogs = tool({
  name: 'fetch_logs',
  description: 'Fetch the full log for a service. Logs can be very long.',
  inputSchema: z.object({ service: z.string().describe('Service name, such as payments') }),
  callback: ({ service }) => buildLog(service),
})

async function main(): Promise<void> {
  const contextManager = new ContextManager({
    strategies: [
      // A tool result over 2,000 tokens is cut to a 400-token head-and-tail preview before the model reads it. The full
      // result stays in the archive, and the model can search it with the retrieve_context tool.
      Offload.truncate('toolResults', { previewTokens: 400 }).when({ blockThreshold: 2000 }),
    ],
  })

  const agent = new Agent({
    model: new BedrockModel(),
    systemPrompt:
      'You are an on-call assistant. When a tool result is truncated, search the full result with ' +
      'retrieve_context instead of fetching it again.',
    tools: [fetchLogs],
    contextManager,
  })

  const prompt = `Find the error in the ${SERVICE} service log and tell me the transaction id and what failed.`
  console.log(`--- User: ${prompt}\n`)
  const result = await agent.invoke(prompt)
  console.log(`\n::stop reason: ${result.stopReason}`)
  // The context manager registers retrieve_context when the agent first runs.
  console.log(`::tools: ${agent.tools.map((agentTool) => agentTool.name).join(', ')}\n`)

  printContextReport(agent)
}

/**
 * Prints the text size of every tool result as it now sits in the agent's messages, which is what the model is sent
 * on every later call.
 */
function printContextReport(agent: Agent): void {
  console.log(`Full log: ${buildLog(SERVICE).length.toLocaleString('en-US')} chars`)

  const toolNames = new Map<string, string>()
  for (const message of agent.messages) {
    for (const block of message.content) {
      if (block.type === 'toolUseBlock') toolNames.set(block.toolUseId, block.name)
      if (block.type !== 'toolResultBlock') continue
      const chars = block.content.reduce(
        (total, item) => total + (item.type === 'textBlock' ? item.text.length : JSON.stringify(item).length),
        0
      )
      console.log(`  ${toolNames.get(block.toolUseId)} result in context: ${chars.toLocaleString('en-US')} chars`)
    }
  }
}

/**
 * Builds a long, mostly uneventful service log with a single error buried in the middle: 4,000 lines of about 93
 * characters, or about 370,000 characters (roughly 90,000 tokens at 4 characters a token).
 */
function buildLog(service: string): string {
  const lines = []
  for (let line = 1; line <= LOG_LINES; line++) {
    const time = new Date(Date.UTC(2026, 0, 1, 9, 0, line)).toISOString()
    lines.push(
      line === ERROR_LINE
        ? `${time} ERROR ${service} upstream=ledger-db timeout after 30000ms txn=tx-${line} retries=3`
        : `${time} INFO  ${service} request ok path=/v1/charge latency_ms=${40 + (line % 17)} txn=tx-${line}`
    )
  }
  return lines.join('\n')
}

await main().catch(console.error)
