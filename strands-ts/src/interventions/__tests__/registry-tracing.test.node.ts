import { afterAll, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'
import { SpanStatusCode, trace } from '@opentelemetry/api'
import { InMemorySpanExporter, SimpleSpanProcessor, type ReadableSpan } from '@opentelemetry/sdk-trace-base'
import { NodeTracerProvider } from '@opentelemetry/sdk-trace-node'
import { Agent } from '../../agent/agent.js'
import { MockMessageModel } from '../../__fixtures__/mock-message-model.js'
import { createMockTool } from '../../__fixtures__/tool-helpers.js'
import { InterventionHandler } from '../handler.js'
import type { InterventionAction, OnError, Proceed } from '../index.js'
import type { BeforeToolCallEvent } from '../../hooks/events.js'
import { SteeringHandler } from '../../vended-interventions/steering/handlers/handler.js'
import { guide, proceed } from '../actions.js'

/** Span attributes without the per-run timestamps. */
function stableAttributes(span: ReadableSpan): Record<string, unknown> {
  return Object.fromEntries(Object.entries(span.attributes).filter(([name]) => !name.startsWith('gen_ai.event.')))
}

const toolCallStart = {
  'gen_ai.operation.name': 'intervention',
  'gen_ai.system': 'strands-agents',
  'strands.intervention.lifecycle_event': 'before_tool_call',
  'strands.intervention.tool_name': 'lookup',
  'strands.intervention.tool_use_id': 'tool-1',
}

function toolTurnModel(): MockMessageModel {
  return new MockMessageModel()
    .addTurn({ type: 'toolUseBlock', name: 'lookup', toolUseId: 'tool-1', input: { q: 'x' } })
    .addTurn({ type: 'textBlock', text: 'done' })
}

function agentWith(...interventions: InterventionHandler[]): Agent {
  return new Agent({
    model: toolTurnModel(),
    tools: [createMockTool('lookup', () => 'found')],
    interventions,
    printer: false,
  })
}

class ToolGuide extends SteeringHandler {
  readonly name = 'tool-guide'

  override beforeToolCall(): ReturnType<SteeringHandler['beforeToolCall']> {
    return guide('use the cached answer')
  }
}

describe('intervention spans', () => {
  let exporter: InMemorySpanExporter
  let provider: NodeTracerProvider

  beforeAll(() => {
    exporter = new InMemorySpanExporter()
    provider = new NodeTracerProvider({ spanProcessors: [new SimpleSpanProcessor(exporter)] })
    provider.register()
  })

  beforeEach(() => {
    exporter.reset()
  })

  afterAll(async () => {
    await provider.shutdown()
    trace.disable()
  })

  function spansNamed(prefix: string): ReadableSpan[] {
    return exporter.getFinishedSpans().filter((span) => span.name.startsWith(prefix))
  }

  function parentOf(span: ReadableSpan): ReadableSpan | undefined {
    const parentId = span.parentSpanContext?.spanId
    return exporter.getFinishedSpans().find((candidate) => candidate.spanContext().spanId === parentId)
  }

  // ToolGuide keeps SteeringHandler's afterModelCall default, so the model calls add no span.
  it('records only the guided tool call, under the cycle span, with no execute_tool span for it', async () => {
    await agentWith(new ToolGuide()).invoke('go')

    const [decision, ...rest] = spansNamed('intervention ')
    expect(rest).toHaveLength(0)
    expect(decision!.name).toBe('intervention tool-guide')
    expect(stableAttributes(decision!)).toStrictEqual({
      'gen_ai.operation.name': 'intervention',
      'gen_ai.system': 'strands-agents',
      'strands.intervention.handler': 'tool-guide',
      'strands.intervention.lifecycle_event': 'before_tool_call',
      'strands.intervention.tool_name': 'lookup',
      'strands.intervention.tool_use_id': 'tool-1',
      'strands.intervention.action': 'guide',
      'strands.intervention.reason': 'use the cached answer',
    })
    expect(decision!.status.code).toBe(SpanStatusCode.OK)
    expect(parentOf(decision!)?.name).toBe('execute_agent_loop_cycle')
    expect(spansNamed('execute_tool')).toHaveLength(0)
  })

  it('traces a model lifecycle point without tool attributes, and copies the agent trace attributes', async () => {
    class ModelCheck extends InterventionHandler {
      readonly name = 'model-check'
      override afterModelCall(): Proceed {
        return proceed({ reason: 'response is on topic' })
      }
    }
    const agent = new Agent({
      model: new MockMessageModel().addTurn({ type: 'textBlock', text: 'done' }),
      interventions: [new ModelCheck()],
      traceAttributes: { 'session.id': 's-1' },
      printer: false,
    })

    await agent.invoke('go')

    const [decision] = spansNamed('intervention ')
    expect(stableAttributes(decision!)).toStrictEqual({
      'gen_ai.operation.name': 'intervention',
      'gen_ai.system': 'strands-agents',
      'strands.intervention.handler': 'model-check',
      'strands.intervention.lifecycle_event': 'after_model_call',
      'strands.intervention.action': 'proceed',
      'strands.intervention.reason': 'response is on topic',
      'session.id': 's-1',
    })
  })

  it('nests spans the handler starts, such as a judge model call, under its decision span', async () => {
    class Judge extends InterventionHandler {
      readonly name = 'judge'
      override async beforeToolCall(): Promise<InterventionAction> {
        await Promise.resolve()
        trace.getTracer('judge').startSpan('judge.call').end()
        return proceed()
      }
    }

    await agentWith(new Judge()).invoke('go')

    const [judgeCall] = spansNamed('judge.call')
    expect(parentOf(judgeCall!)?.name).toBe('intervention judge')
  })

  it.each<{ onError: OnError; expAction: string | undefined }>([
    { onError: 'deny', expAction: 'deny' },
    { onError: 'proceed', expAction: undefined },
  ])('ends the span as an error when the handler throws with onError=$onError', async ({ onError, expAction }) => {
    class Failing extends InterventionHandler {
      readonly name = 'failing'
      override readonly onError = onError
      override beforeToolCall(): InterventionAction {
        throw new Error('policy store down')
      }
    }

    await agentWith(new Failing()).invoke('go')

    const [decision] = spansNamed('intervention ')
    expect(decision!.status).toStrictEqual({ code: SpanStatusCode.ERROR, message: 'policy store down' })
    expect(stableAttributes(decision!)).toStrictEqual({
      ...toolCallStart,
      'strands.intervention.handler': 'failing',
      'error.type': 'Error',
      ...(expAction && {
        'strands.intervention.action': expAction,
        'strands.intervention.reason': 'Handler threw: policy store down',
      }),
    })
  })

  it('ends the span as an error and rethrows when the handler throws with onError=throw', async () => {
    class Failing extends InterventionHandler {
      readonly name = 'failing'
      override beforeToolCall(): InterventionAction {
        throw new Error('policy store down')
      }
    }

    await expect(agentWith(new Failing()).invoke('go')).rejects.toThrow('policy store down')

    const [decision] = spansNamed('intervention ')
    expect(decision!.status).toStrictEqual({ code: SpanStatusCode.ERROR, message: 'policy store down' })
    expect(stableAttributes(decision!)).toStrictEqual({
      ...toolCallStart,
      'strands.intervention.handler': 'failing',
      'error.type': 'Error',
    })
  })

  it('ends the span as cancelled, with status UNSET, when the handler interrupts', async () => {
    class Approval extends InterventionHandler {
      readonly name = 'approval'
      override beforeToolCall(event: BeforeToolCallEvent): InterventionAction {
        event.interrupt({ name: 'approval', reason: 'approve?' })
        return proceed()
      }
    }

    const result = await agentWith(new Approval()).invoke('go')

    expect(result.stopReason).toBe('interrupt')
    const [decision] = spansNamed('intervention ')
    expect(decision!.status.code).toBe(SpanStatusCode.UNSET)
    expect(stableAttributes(decision!)).toStrictEqual({
      ...toolCallStart,
      'strands.intervention.handler': 'approval',
      'strands.cancellation.type': 'InterruptError',
    })
  })

  it.each(['OTEL_SDK_DISABLED', 'STRANDS_OTEL_DISABLED'])(
    'exports no span and keeps the decision when %s is set',
    async (disableVar) => {
      vi.stubEnv(disableVar, 'true')
      const tool = vi.fn(() => 'found')
      const agent = new Agent({
        model: toolTurnModel(),
        tools: [createMockTool('lookup', tool)],
        interventions: [new ToolGuide()],
        printer: false,
      })

      await agent.invoke('go')

      expect(tool).not.toHaveBeenCalled()
      expect(exporter.getFinishedSpans()).toHaveLength(0)
    }
  )
})
