import { afterAll, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'
import fs from 'fs'
import { context, SpanKind, SpanStatusCode, trace } from '@opentelemetry/api'
import { InMemorySpanExporter, SimpleSpanProcessor, type ReadableSpan } from '@opentelemetry/sdk-trace-base'
import { NodeTracerProvider } from '@opentelemetry/sdk-trace-node'
import { Sandbox, type ExecuteOptions } from '../base.js'
import { SandboxAbortError, SandboxTimeoutError } from '../errors.js'
import type { ExecutionResult, FileInfo, StreamChunk } from '../types.js'
import { TestSandbox } from '../../__fixtures__/test-sandbox.node.js'

type Step = ExecutionResult | Error | (() => void)

/** Sandbox whose streams replay a script: results are yielded, errors thrown, callbacks run. */
class ScriptedSandbox extends Sandbox {
  readonly calls: Array<{ input: string; language?: string; options?: ExecuteOptions }> = []

  constructor(private readonly _steps: Step[]) {
    super()
  }

  async *executeStreaming(command: string, options?: ExecuteOptions): AsyncGenerator<StreamChunk | ExecutionResult> {
    this.calls.push({ input: command, ...(options && { options }) })
    yield* this._replay()
  }

  async *executeCodeStreaming(
    code: string,
    language: string,
    options?: ExecuteOptions
  ): AsyncGenerator<StreamChunk | ExecutionResult> {
    this.calls.push({ input: code, language, ...(options && { options }) })
    yield* this._replay()
  }

  private async *_replay(): AsyncGenerator<StreamChunk | ExecutionResult> {
    yield { type: 'streamChunk', data: 'partial', streamType: 'stdout' }
    for (const step of this._steps) {
      if (step instanceof Error) throw step
      if (typeof step === 'function') {
        step()
        continue
      }
      yield step
    }
  }

  async readFile(): Promise<Uint8Array> {
    return new Uint8Array()
  }

  async writeFile(): Promise<void> {}

  async removeFile(): Promise<void> {}

  async listFiles(): Promise<FileInfo[]> {
    return []
  }
}

function executionResult(exitCode: number): ExecutionResult {
  return { type: 'executionResult', exitCode, stdout: 'out', stderr: '', outputFiles: [] }
}

/** Span attributes without the per-run timestamps. */
function stableAttributes(span: ReadableSpan): Record<string, unknown> {
  return Object.fromEntries(Object.entries(span.attributes).filter(([name]) => !name.startsWith('gen_ai.event.')))
}

const operations = [
  {
    name: 'execute',
    run: (sandbox: Sandbox, options?: ExecuteOptions) => sandbox.execute('ls', options),
    extra: {},
  },
  {
    name: 'execute_code',
    run: (sandbox: Sandbox, options?: ExecuteOptions) => sandbox.executeCode('print(1)', 'python', options),
    extra: { 'sandbox.language': 'python' },
  },
] as const

describe('Sandbox execution tracing', () => {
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

  it.each(operations)('$name records the sandbox class, timeout and exit code', async ({ name, run, extra }) => {
    const sandbox = new ScriptedSandbox([executionResult(0)])

    const result = await run(sandbox, { timeout: 30 })

    expect(result).toStrictEqual(executionResult(0))
    const [span, ...rest] = exporter.getFinishedSpans()
    expect(rest).toHaveLength(0)
    expect(span!.name).toBe(`sandbox.${name}`)
    expect(span!.kind).toBe(SpanKind.INTERNAL)
    expect(stableAttributes(span!)).toStrictEqual({
      'gen_ai.operation.name': `sandbox.${name}`,
      'gen_ai.system': 'strands-agents',
      'sandbox.type': 'ScriptedSandbox',
      ...extra,
      'sandbox.timeout': 30,
      'process.exit.code': 0,
    })
    expect(span!.status.code).toBe(SpanStatusCode.OK)
  })

  it('omits the timeout when none is given and uses gen_ai.provider.name under the latest conventions', async () => {
    vi.stubEnv('OTEL_SEMCONV_STABILITY_OPT_IN', 'gen_ai_latest_experimental')

    await new ScriptedSandbox([executionResult(0)]).execute('ls')

    expect(stableAttributes(exporter.getFinishedSpans()[0]!)).toStrictEqual({
      'gen_ai.operation.name': 'sandbox.execute',
      'gen_ai.provider.name': 'strands-agents',
      'sandbox.type': 'ScriptedSandbox',
      'process.exit.code': 0,
    })
  })

  it('leaves the status OK for a non-zero exit code', async () => {
    const result = await new ScriptedSandbox([executionResult(3)]).execute('exit 3')

    expect(result.exitCode).toBe(3)
    const [span] = exporter.getFinishedSpans()
    expect(span!.attributes['process.exit.code']).toBe(3)
    expect(span!.status.code).toBe(SpanStatusCode.OK)
  })

  describe.each(operations)('$name failures', ({ name, run, extra }) => {
    const startAttributes = {
      'gen_ai.operation.name': `sandbox.${name}`,
      'gen_ai.system': 'strands-agents',
      'sandbox.type': 'ScriptedSandbox',
      ...extra,
    }

    it('ends the span as an error on a timeout', async () => {
      const error = new SandboxTimeoutError(1)

      await expect(run(new ScriptedSandbox([error]))).rejects.toBe(error)

      const [span] = exporter.getFinishedSpans()
      expect(stableAttributes(span!)).toStrictEqual({ ...startAttributes, 'error.type': 'SandboxTimeoutError' })
      expect(span!.status).toStrictEqual({ code: SpanStatusCode.ERROR, message: 'Execution timed out after 1 seconds' })
      expect(span!.events.map((event) => event.name)).toStrictEqual(['exception'])
    })

    it('ends the span as cancelled, with status UNSET, on an abort', async () => {
      const error = new SandboxAbortError()

      await expect(run(new ScriptedSandbox([error]))).rejects.toBe(error)

      const [span] = exporter.getFinishedSpans()
      expect(stableAttributes(span!)).toStrictEqual({
        ...startAttributes,
        'strands.cancellation.type': 'SandboxAbortError',
      })
      expect(span!.status.code).toBe(SpanStatusCode.UNSET)
      expect(span!.events).toHaveLength(0)
    })

    it('ends the span as an error when the stream yields no result', async () => {
      const streamingMethod = name === 'execute' ? 'executeStreaming' : 'executeCodeStreaming'

      await expect(run(new ScriptedSandbox([]))).rejects.toThrow(
        `${streamingMethod}() did not yield an ExecutionResult`
      )

      const [span] = exporter.getFinishedSpans()
      expect(stableAttributes(span!)).toStrictEqual({ ...startAttributes, 'error.type': 'Error' })
      expect(span!.status).toStrictEqual({
        code: SpanStatusCode.ERROR,
        message: `${streamingMethod}() did not yield an ExecutionResult`,
      })
    })
  })

  it('nests under the active span and parents spans the backend starts', async () => {
    const hostTracer = trace.getTracer('host')
    const sandbox = new ScriptedSandbox([() => hostTracer.startSpan('backend.call').end(), executionResult(0)])
    const parent = hostTracer.startSpan('execute_tool shell')

    await context.with(trace.setSpan(context.active(), parent), () => sandbox.execute('ls'))
    parent.end()

    const spans = Object.fromEntries(exporter.getFinishedSpans().map((span) => [span.name, span]))
    expect(spans['sandbox.execute']!.parentSpanContext?.spanId).toBe(parent.spanContext().spanId)
    expect(spans['backend.call']!.parentSpanContext?.spanId).toBe(spans['sandbox.execute']!.spanContext().spanId)
  })

  it.each(['OTEL_SDK_DISABLED', 'STRANDS_OTEL_DISABLED'])(
    'exports no span and returns the same result when %s is set',
    async (disableVar) => {
      vi.stubEnv(disableVar, 'true')

      const result = await new ScriptedSandbox([executionResult(0)]).execute('ls')

      expect(result).toStrictEqual(executionResult(0))
      expect(exporter.getFinishedSpans()).toHaveLength(0)
    }
  )

  describe.skipIf(process.platform === 'win32')('PosixShellSandbox file operations', () => {
    const testDir = '/tmp/strands-test-sandbox-tracing'

    beforeEach(() => {
      fs.rmSync(testDir, { recursive: true, force: true })
      fs.mkdirSync(testDir, { recursive: true })
    })

    afterAll(() => {
      fs.rmSync(testDir, { recursive: true, force: true })
    })

    it('emit a sandbox.execute span each, since they run through execute', async () => {
      const sandbox = new TestSandbox(testDir)

      await sandbox.writeText('note.txt', 'hello')
      const text = await sandbox.readText('note.txt')

      expect(text).toBe('hello')
      const spans = exporter.getFinishedSpans()
      expect(spans.map((span) => span.name)).toStrictEqual(['sandbox.execute', 'sandbox.execute'])
      expect(spans.every((span) => span.attributes['sandbox.type'] === 'TestSandbox')).toBe(true)
    })
  })
})
