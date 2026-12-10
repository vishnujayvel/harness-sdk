import { tool } from '../../tools/tool-factory.js'
import { z } from 'zod'
import { spawn, type ChildProcess } from 'child_process'
import { Buffer } from 'buffer'
import { StringDecoder } from 'string_decoder'
import type { BashOutput } from './types.js'
import { BashTimeoutError, BashSessionError } from './types.js'
import { signalTree } from '../../sandbox/stream-process.js'

const bashInputSchema = z.object({
  mode: z
    .enum(['execute', 'restart'])
    .describe('Operation mode: "execute" to run a command, "restart" to restart the session'),
  command: z.string().optional().describe('The bash command to execute (required when mode is "execute")'),
  timeout: z.number().positive().optional().describe('Timeout in seconds (default: 120, applies only to execute mode)'),
})

/**
 * Internal class for managing a bash session.
 */
class BashSession {
  private _process: ChildProcess | null = null
  private _started = false
  private readonly _timeout: number
  private readonly _sentinel: string

  constructor(timeout = 120) {
    this._timeout = timeout
    this._sentinel = `__BASH_DONE_${Date.now()}_${Math.random().toString(36).slice(2)}__`
  }

  /**
   * Starts the bash process if not already started.
   */
  start(): void {
    if (this._started) {
      return
    }

    try {
      const proc = spawn('bash', [], {
        // Own process group on POSIX, so stop() reaches the command's children, not only bash.
        detached: process.platform !== 'win32',
        cwd: process.cwd(),
        env: { ...process.env, PS1: '', PS2: '' },
      })
      this._process = proc

      if (!proc.stdin || !proc.stdout || !proc.stderr) {
        throw new BashSessionError('Failed to create bash process streams')
      }

      this._started = true
      activeSessions.add(this)

      // A stopped session's bash can close after a new one has started; only reset for our own process.
      proc.on('close', () => {
        if (this._process !== proc) return
        this._process = null
        this._started = false
      })
    } catch (err) {
      throw new BashSessionError(`Failed to start bash session: ${(err as Error).message}`)
    }
  }

  /**
   * Stops the bash process and every process it started.
   *
   * @param force - Send SIGKILL right away, for when the host exits before a delayed SIGKILL could run.
   */
  stop(force = false): void {
    const proc = this._process
    if (proc) {
      if (force) {
        signalTree(proc, 'SIGKILL')
      } else {
        // Unconditional: the group can outlive bash's own close.
        signalTree(proc, 'SIGTERM')
        pendingKills.add(proc)
        setTimeout(() => {
          pendingKills.delete(proc)
          signalTree(proc, 'SIGKILL')
        }, 1000).unref()
      }
      this._process = null
      this._started = false
    }
    activeSessions.delete(this)
  }

  /**
   * Runs a command in the bash session.
   */
  async run(command: string, timeout?: number): Promise<BashOutput> {
    this.start()

    const proc = this._process
    if (!proc || !proc.stdin || !proc.stdout || !proc.stderr) {
      throw new BashSessionError('Bash session not properly initialized')
    }
    const { stdout, stderr, stdin } = proc

    const effectiveTimeout = timeout ?? this._timeout
    const stdoutDecoder = new StringDecoder('utf8')
    const stderrDecoder = new StringDecoder('utf8')
    let stdoutData = ''
    let stderrData = ''
    let timeoutHandle: ReturnType<typeof setTimeout> | null = null
    let isTimedOut = false

    return new Promise<BashOutput>((resolve, reject) => {
      // Handlers for stdout
      const onStdoutData = (chunk: unknown): void => {
        const data = stdoutDecoder.write(Buffer.from(chunk as Parameters<typeof Buffer.from>[0]))
        stdoutData += data

        // Check for sentinel
        if (stdoutData.includes(this._sentinel)) {
          cleanup()
          stdoutData += stdoutDecoder.end()
          stderrData += stderrDecoder.end()

          // Remove sentinel from output
          const output = stdoutData.replace(this._sentinel, '').trim()
          const error = stderrData.trim()

          resolve({ output, error })
        }
      }

      // Handlers for stderr
      const onStderrData = (chunk: unknown): void => {
        stderrData += stderrDecoder.write(Buffer.from(chunk as Parameters<typeof Buffer.from>[0]))
      }

      // Handler for process close
      const onClose = (code: number | null): void => {
        if (!isTimedOut) {
          cleanup()
          reject(new BashSessionError(`Bash process exited unexpectedly with code ${code ?? 'unknown'}`))
        }
      }

      // Handler for process errors
      const onError = (err: Error): void => {
        cleanup()
        this.stop()
        reject(new BashSessionError(`Bash process error: ${err.message}`))
      }

      // Cleanup function - removes per-command listeners and timeout.
      // Does NOT stop the process, preserving session state between calls.
      const cleanup = (): void => {
        if (timeoutHandle !== null) {
          clearTimeout(timeoutHandle)
          timeoutHandle = null
        }
        stdout.off('data', onStdoutData)
        stderr.off('data', onStderrData)
        proc.off('close', onClose)
        proc.off('error', onError)
      }

      // Set up timeout
      timeoutHandle = setTimeout(() => {
        isTimedOut = true
        cleanup()
        this.stop()
        reject(new BashTimeoutError(`Command timed out after ${effectiveTimeout} seconds`))
      }, effectiveTimeout * 1000)

      // Attach listeners
      stdout.on('data', onStdoutData)
      stderr.on('data', onStderrData)
      proc.on('close', onClose)
      proc.on('error', onError)

      // Send command with sentinel
      try {
        stdin.write(`${command}\necho "${this._sentinel}"\n`)
      } catch (err) {
        cleanup()
        this.stop()
        reject(new BashSessionError(`Failed to write command: ${(err as Error).message}`))
      }
    })
  }
}

/**
 * WeakMap to store bash sessions per agent instance.
 */
// eslint-disable-next-line @typescript-eslint/no-explicit-any
const sessions = new WeakMap<any, BashSession>()

/**
 * Track all active sessions for cleanup on process exit.
 */
const activeSessions = new Set<BashSession>()

/**
 * Clean up bash sessions when their associated agent is garbage collected.
 */
const sessionFinalizer = new FinalizationRegistry<BashSession>((session) => {
  session.stop()
})

/**
 * Stopped bash processes still waiting for their delayed SIGKILL, which an exiting host would skip.
 */
const pendingKills = new Set<ChildProcess>()

/**
 * Clean up all active bash sessions.
 *
 * @param force - SIGKILL right away, including processes still waiting for a delayed SIGKILL.
 */
function cleanupAllSessions(force: boolean): void {
  for (const session of activeSessions) {
    session.stop(force)
  }
  activeSessions.clear()
  if (!force) return
  for (const proc of pendingKills) signalTree(proc, 'SIGKILL')
  pendingKills.clear()
}

// Register cleanup handlers for process exit
process.on('beforeExit', () => {
  // beforeExit fires when event loop is empty but process is still alive
  // This is our chance to clean up bash processes before they prevent exit
  cleanupAllSessions(false)
})
// The host exits right after these handlers, before a delayed SIGKILL could run.
process.on('exit', () => cleanupAllSessions(true))
process.on('SIGINT', () => {
  cleanupAllSessions(true)
  /* c8 ignore next */
  process.exit(0)
})
/* c8 ignore start */
process.on('SIGTERM', () => {
  cleanupAllSessions(true)
  process.exit(0)
})
/* c8 ignore stop */

/**
 * Bash tool for executing shell commands in Node.js environments.
 *
 * This tool provides a persistent bash session that can execute commands and maintain state
 * across multiple invocations within the same agent session.
 *
 * **Security Warning**: This tool executes arbitrary bash commands without sandboxing.
 * Only use with trusted input and consider sandboxing for production deployments.
 *
 * **Node.js Only**: This tool requires Node.js and the `child_process` module.
 * It will not work in browser environments.
 *
 * @example
 * ```typescript
 * // With agent
 * const agent = new Agent({ tools: [bash] })
 * await agent.invoke('List files in the current directory')
 *
 * // Direct usage
 * const result = await bash.invoke(
 *   { mode: 'execute', command: 'echo "Hello"' },
 *   context
 * )
 * console.log(result.output) // "Hello"
 * ```
 */
const DEFAULT_DESCRIPTION =
  'Executes bash shell commands in a persistent session. Supports execute and restart modes. ' +
  'Commands persist state (variables, directory) within the session. Node.js only.'

/**
 * Host-only bash tool with a persistent session across calls.
 * State (variables, working directory) persists within the session.
 * Node.js only.
 */
export const bash = tool({
  name: 'bash',
  description: DEFAULT_DESCRIPTION,
  inputSchema: bashInputSchema,
  callback: async (input, context) => {
    if (!context) {
      throw new Error('Tool context is required for bash operations')
    }

    const agent = context.agent

    // Validate execute mode has command
    if (input.mode === 'execute' && !input.command) {
      throw new Error('command is required when mode is "execute"')
    }

    // Handle restart mode
    if (input.mode === 'restart') {
      const existingSession = sessions.get(agent)
      if (existingSession) {
        existingSession.stop()
        sessions.delete(agent)
      }
      // Create new session (will be added to activeSessions when started)
      const newSession = new BashSession(120)
      sessions.set(agent, newSession)
      sessionFinalizer.register(agent, newSession)
      return 'Bash session restarted'
    }

    // Handle execute mode
    // Get or create session
    let session = sessions.get(agent)
    if (!session) {
      session = new BashSession(input.timeout ?? 120)
      sessions.set(agent, session)
      sessionFinalizer.register(agent, session)
    }

    // Execute command
    return session.run(input.command!, input.timeout)
  },
})
