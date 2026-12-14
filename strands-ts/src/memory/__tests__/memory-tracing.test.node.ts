import { afterAll, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'
import { SpanKind, SpanStatusCode, trace } from '@opentelemetry/api'
import { InMemorySpanExporter, SimpleSpanProcessor } from '@opentelemetry/sdk-trace-base'
import { NodeTracerProvider } from '@opentelemetry/sdk-trace-node'
import { MemoryManager } from '../memory-manager.js'
import type { MemoryStore } from '../types.js'

describe('memory tracing through a real tracer provider', () => {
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

  it('exports a search_memory span under the latest conventions', async () => {
    vi.stubEnv('OTEL_SEMCONV_STABILITY_OPT_IN', 'gen_ai_latest_experimental')
    const store: MemoryStore = {
      name: 'personal',
      writable: false,
      search: vi.fn().mockResolvedValue([{ content: 'user prefers dark mode', metadata: { score: 0.9 } }]),
    }

    const results = await new MemoryManager({ stores: [store], injection: false }).search('theme')

    expect(results).toStrictEqual([
      { content: 'user prefers dark mode', storeName: 'personal', metadata: { score: 0.9 } },
    ])
    const [span, ...rest] = exporter.getFinishedSpans()
    expect(rest).toHaveLength(0)
    const attributes = Object.fromEntries(
      Object.entries(span!.attributes).filter(([name]) => !name.startsWith('gen_ai.event.'))
    )
    expect(span!.name).toBe('search_memory')
    expect(span!.kind).toBe(SpanKind.INTERNAL)
    expect(attributes).toStrictEqual({
      'gen_ai.operation.name': 'search_memory',
      'gen_ai.provider.name': 'strands-agents',
      'memory.store.names': '["personal"]',
      'memory.store.count': 1,
      'gen_ai.memory.store.id': 'personal',
      'gen_ai.memory.query.text': 'theme',
      'memory.result.count': 1,
      'memory.store.failure_count': 0,
      'gen_ai.memory.record.count': 1,
      'gen_ai.memory.records':
        '[{"content":"user prefers dark mode","store_name":"personal","metadata":{"score":0.9}}]',
    })
    expect(span!.status.code).toBe(SpanStatusCode.OK)
    expect(span!.events).toHaveLength(0)
  })
})
