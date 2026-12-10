import { createInterface } from 'node:readline/promises'
import { z } from 'zod'
import {
  AfterToolCallEvent,
  Agent,
  BedrockModel,
  InterruptResponseContent,
  InterventionActions,
  tool,
} from '@strands-agents/sdk'
import { SteeringHandler } from '@strands-agents/sdk/vended-interventions/steering'
import type { AfterModelCallEvent, AgentResult, BeforeToolCallEvent, LocalAgent, Message } from '@strands-agents/sdk'
import type { SteeringContextData, SteeringContextProvider } from '@strands-agents/sdk/vended-interventions/steering'

type Proceed = ReturnType<typeof InterventionActions.proceed>
type Guide = ReturnType<typeof InterventionActions.guide>
type Confirm = ReturnType<typeof InterventionActions.confirm>

const ORDERS: Record<string, { item: string; total: number }> = {
  'A-1001': { item: 'Wireless headphones', total: 59 },
  'A-1002': { item: 'Espresso machine', total: 480 },
}

// Refunds above this amount pause for a human to approve.
const APPROVAL_LIMIT = 100

let nextRefundNumber = 1

const lookupOrder = tool({
  name: 'lookup_order',
  description: 'Look up an order by its id. Returns the item and the order total in dollars.',
  inputSchema: z.object({ orderId: z.string().describe('Order id, such as A-1001') }),
  callback: ({ orderId }) => {
    const order = ORDERS[orderId]
    if (!order) throw new Error(`No order with id ${orderId}`)
    return { orderId, ...order }
  },
})

const issueRefund = tool({
  name: 'issue_refund',
  description: 'Refund an amount in dollars to the customer for an order. Returns the refund reference.',
  inputSchema: z.object({
    orderId: z.string().describe('Order id, such as A-1001'),
    amount: z.number().describe('Amount to refund, in dollars'),
  }),
  callback: ({ orderId, amount }) => `Refund R-${nextRefundNumber++} of $${amount} issued for order ${orderId}.`,
})

async function main(): Promise<void> {
  const agent = new Agent({
    model: new BedrockModel(),
    systemPrompt: 'You are a refund desk assistant. Help customers get refunds for their orders.',
    tools: [lookupOrder, issueRefund],
    // One tool at a time, so a lookup has finished before the handler checks a refund made in the same turn.
    toolExecutor: 'sequential',
    interventions: [new RefundPolicyHandler(new OrderTotalsProvider())],
  })

  const prompts = [
    // Asks for more than the order total, so the handler steers the model down to the total.
    'My headphones from order A-1001 stopped working. Please refund me $75 to cover shipping too.',
    // Over the approval limit, so the handler pauses the refund until a human approves it.
    'The espresso machine from order A-1002 arrived broken. Please refund the full $480.',
  ]

  for (const prompt of prompts) {
    console.log(`\n--- User: ${prompt}\n`)
    const result = await invokeWithApprovals(agent, prompt)
    console.log(`\n::stop reason: ${result.stopReason}`)
  }
}

/**
 * Records the total of every order the agent has looked up, from the `lookup_order` results it saw.
 *
 * `context` is the snapshot a steering handler reads; `LLMSteeringHandler` would pass it to its model as is.
 */
class OrderTotalsProvider implements SteeringContextProvider {
  readonly name = 'orderTotals'
  private readonly _totals: Record<string, number> = {}

  observeAgent(agent: LocalAgent): void {
    agent.addHook(AfterToolCallEvent, (event) => {
      if (event.toolUse.name !== 'lookup_order' || event.result.status !== 'success') return
      for (const block of event.result.content) {
        if (block.type !== 'jsonBlock') continue
        const order = block.json as { orderId: string; total: number }
        this._totals[order.orderId] = order.total
      }
    })
  }

  get context(): SteeringContextData {
    return { type: 'orderTotals', totals: { ...this._totals } }
  }
}

/**
 * Enforces the refund policy one rule at a time, at the moment each rule matters, instead of front-loading every
 * rule into the system prompt.
 */
class RefundPolicyHandler extends SteeringHandler {
  override readonly name = 'refund-policy'

  constructor(private readonly _orders: OrderTotalsProvider) {
    super({ contextProviders: [_orders] })
  }

  override beforeToolCall(event: BeforeToolCallEvent): Proceed | Guide | Confirm {
    if (event.toolUse.name !== 'issue_refund') return InterventionActions.proceed()

    const { orderId, amount } = event.toolUse.input as { orderId: string; amount: number }
    const total = (this._orders.context.totals as Record<string, number>)[orderId]

    if (total === undefined) {
      return steer(`Look up order ${orderId} with lookup_order before refunding it, so the amount can be checked.`)
    }
    if (amount > total) {
      return steer(`Order ${orderId} totals $${total}. A refund can be at most that amount.`)
    }
    if (amount > APPROVAL_LIMIT) {
      return InterventionActions.confirm(`Approve a $${amount} refund for order ${orderId}?`)
    }
    return InterventionActions.proceed()
  }

  override afterModelCall(event: AfterModelCallEvent): Proceed | Guide {
    // Steer a reply only on its first attempt (retries after errors count too), so a model that ignores it can't loop.
    if (event.stopData?.stopReason !== 'endTurn' || event.attemptCount > 1) return InterventionActions.proceed()

    const reply = textOf(event.stopData.message)
    const missing = refundsSinceLastRequest(event.agent.messages).filter((reference) => !reply.includes(reference))
    if (missing.length > 0) {
      return steer(`Give the customer their refund reference: ${missing.join(', ')}.`)
    }
    return InterventionActions.proceed()
  }
}

/**
 * Returns a guide action for the feedback, and prints the feedback so the run shows when steering stepped in.
 */
function steer(feedback: string): Guide {
  console.log(`\n[steering] ${feedback}`)
  return InterventionActions.guide(feedback)
}

/**
 * Returns the refund references issued since the customer's latest request.
 */
function refundsSinceLastRequest(messages: Message[]): string[] {
  const isRequest = (message: Message): boolean =>
    message.role === 'user' && message.content.some((block) => block.type === 'textBlock')
  let start = messages.length
  while (start > 0 && !isRequest(messages[start - 1]!)) start--
  return messages
    .slice(start)
    .flatMap((message) => message.content)
    .flatMap((block) => (block.type === 'toolResultBlock' ? block.content : []))
    .flatMap((item) => (item.type === 'textBlock' ? (item.text.match(/R-\d+/g) ?? []) : []))
}

function textOf(message: Message): string {
  return message.content.map((block) => (block.type === 'textBlock' ? block.text : '')).join('')
}

/**
 * Invokes the agent and, while it pauses for a confirm, asks a human on the terminal and resumes with the answer.
 * The default confirm check approves only `y` or `yes`; closing the input (Ctrl+D) counts as no.
 */
async function invokeWithApprovals(agent: Agent, prompt: string): Promise<AgentResult> {
  let result = await agent.invoke(prompt)
  while (result.stopReason === 'interrupt') {
    const responses = []
    for (const interrupt of result.interrupts ?? []) {
      const answer = await ask(`\n[approval needed] ${String(interrupt.reason)} (yes/no) `)
      responses.push(new InterruptResponseContent({ interruptId: interrupt.id, response: answer }))
    }
    result = await agent.invoke(responses)
  }
  return result
}

/**
 * Asks one question on the terminal. Returns `'no'` if the input closes before an answer.
 */
async function ask(question: string): Promise<string> {
  // A new interface on an input that has already ended never emits 'close'.
  if (process.stdin.readableEnded) return 'no'
  const terminal = createInterface({ input: process.stdin, output: process.stdout })
  const closed = new Promise<string>((resolve) => terminal.once('close', () => resolve('no')))
  try {
    return await Promise.race([terminal.question(question), closed])
  } finally {
    terminal.close()
  }
}

await main().catch(console.error)
