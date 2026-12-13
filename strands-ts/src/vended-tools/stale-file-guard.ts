/**
 * Opt-in guard that refuses edits and writes to files changed since the agent last read them.
 */

/**
 * Options for {@link StaleFileGuard}.
 */
export interface StaleFileGuardOptions {
  /**
   * Also refuse to edit or overwrite an existing file the agent has not read yet. Creating a new
   * file is always allowed. Defaults to `true`.
   */
  requireRead?: boolean
}

/**
 * Refuse an `edit` or `write` to a file that changed since the agent last read it.
 *
 * Share one guard between the `read`, `edit`, and `write` tools of one agent. `read` remembers a
 * hash of each file it returns (any successful read counts, including a partial one), and `edit`
 * and `write` remember the content they write. Before an edit or an overwrite, the tool compares
 * the file's current bytes with that hash and refuses when they differ, so a change made by a
 * user, another process, or a shell command is far less likely to be overwritten unseen. The
 * model is told to read the file again. Edits and writes to one path through the same guard run
 * one at a time, so parallel tool calls cannot lose each other's changes.
 *
 * Paths are compared as spelled, after removing repeated separators and `.` segments, so use one
 * guard per agent and sandbox. The tools a sandbox vends from `getTools()` have no guard; build
 * them with `makeRead`, `makeEdit`, and `makeWrite` to opt in.
 *
 * @example
 * ```typescript
 * const staleFileGuard = new StaleFileGuard()
 * const agent = new Agent({
 *   tools: [makeRead({ staleFileGuard }), makeEdit({ staleFileGuard }), makeWrite({ staleFileGuard })],
 * })
 * ```
 */
export class StaleFileGuard {
  /** Whether an existing file the agent has not read is refused. */
  readonly requireRead: boolean
  private readonly _hashes = new Map<string, string>()
  private readonly _tails = new Map<string, Promise<void>>()

  /**
   * Create a guard.
   *
   * @param options - Whether an existing file the agent has not read is refused.
   */
  constructor(options?: StaleFileGuardOptions) {
    this.requireRead = options?.requireRead ?? true
  }

  /**
   * Record `data` as the version of `filePath` the agent has seen.
   *
   * @internal
   * @param filePath - Absolute path of the file.
   * @param data - The file's full content.
   */
  async remember(filePath: string, data: Uint8Array): Promise<void> {
    this._hashes.set(key(filePath), await digest(data))
  }

  /**
   * Whether checking `filePath` needs its current content.
   *
   * @internal
   * @param filePath - Absolute path of the file.
   * @returns `true` when {@link StaleFileGuard.check} would look at the content.
   */
  needsCurrent(filePath: string): boolean {
    return this.requireRead || this._hashes.has(key(filePath))
  }

  /**
   * Throw when `current` is not the version of `filePath` the agent last saw.
   *
   * @internal
   * @param filePath - Absolute path of the file.
   * @param current - The file's current content.
   * @param action - What the caller is about to do, for the message (`'editing'`, `'writing to'`).
   * @throws Error when the file changed since the agent last read it, or when `requireRead` is set
   *   and the agent has not read it.
   */
  async check(filePath: string, current: Uint8Array, action: string): Promise<void> {
    const seen = this._hashes.get(key(filePath))
    if (seen === undefined) {
      if (this.requireRead) throw new Error(`${filePath} has not been read yet. Read it before ${action} it.`)
      return
    }
    if ((await digest(current)) !== seen) {
      throw new Error(
        `${filePath} changed since it was last read. Read it again before ${action} it, ` +
          'so that the changes are not overwritten.'
      )
    }
  }

  /**
   * Run `task` once every earlier task on the same path has settled.
   *
   * @internal
   * @param filePath - Absolute path of the file.
   * @param task - The read, check, and write to run alone.
   * @returns The task's result.
   */
  async locked<T>(filePath: string, task: () => Promise<T>): Promise<T> {
    const pathKey = key(filePath)
    const previous = this._tails.get(pathKey) ?? Promise.resolve()
    let release!: () => void
    const done = new Promise<void>((resolve) => (release = resolve))
    const tail = previous.then(() => done)
    this._tails.set(pathKey, tail)
    await previous
    try {
      return await task()
    } finally {
      release()
      if (this._tails.get(pathKey) === tail) this._tails.delete(pathKey)
    }
  }
}

/**
 * Spell a path one way, so `/a//b`, `/a/./b` and `/a/b/` share one entry.
 */
function key(filePath: string): string {
  const [root = '', ...segments] = filePath.split(/[/\\]/)
  return [root, ...segments.filter((segment) => segment !== '' && segment !== '.')].join('/')
}

async function digest(data: Uint8Array): Promise<string> {
  const hash = await globalThis.crypto.subtle.digest('SHA-256', data as Uint8Array<ArrayBuffer>)
  return Array.from(new Uint8Array(hash), (byte) => byte.toString(16).padStart(2, '0')).join('')
}
