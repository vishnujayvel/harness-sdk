import { describe, it, expect, beforeEach, afterEach } from 'vitest'
import { promises as fs } from 'fs'
import { tmpdir } from 'os'
import * as path from 'path'
import { StaleFileGuard } from '../stale-file-guard.js'
import { makeEdit } from '../edit/index.js'
import { makeRead } from '../read/index.js'
import { makeWrite } from '../write/index.js'
import { NotASandboxLocalEnvironment } from '../../sandbox/not-a-sandbox-local-environment.js'
import type { ToolContext } from '../../index.js'
import { createMockAgent } from '../../__fixtures__/agent-helpers.js'

class SlowReadSandbox extends NotASandboxLocalEnvironment {
  override async readFile(filePath: string): Promise<Uint8Array> {
    const data = await super.readFile(filePath)
    await new Promise((resolve) => setTimeout(resolve, 10))
    return data
  }
}

const PNG = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0, 0, 0, 0])

const POSIX_ONLY = process.platform !== 'win32'

describe.runIf(POSIX_ONLY)('StaleFileGuard', () => {
  let testDir: string
  let file: string
  let context: ToolContext

  const createContext = (): ToolContext => {
    const agent = createMockAgent()
    return {
      toolUse: { name: 'read', toolUseId: 'test-id', input: {} },
      agent,
      invocationState: {},
      cancelSignal: agent.cancelSignal,
      interrupt: () => {
        throw new Error('interrupt not available in mock context')
      },
    }
  }

  const toolsFor = (
    staleFileGuard: StaleFileGuard
  ): {
    read: ReturnType<typeof makeRead>
    edit: ReturnType<typeof makeEdit>
    write: ReturnType<typeof makeWrite>
  } => {
    const sandbox = new NotASandboxLocalEnvironment()
    return {
      read: makeRead(sandbox, { staleFileGuard }),
      edit: makeEdit(sandbox, { staleFileGuard }),
      write: makeWrite(sandbox, { staleFileGuard }),
    }
  }

  let tools: ReturnType<typeof toolsFor>

  const read = (filePath: string, extra: { offset?: number; limit?: number } = {}): Promise<unknown> =>
    tools.read.invoke({ path: filePath, ...extra }, context)
  const edit = (filePath: string, oldStr: string, newStr: string): Promise<unknown> =>
    tools.edit.invoke({ path: filePath, old_str: oldStr, new_str: newStr }, context)
  const write = (filePath: string, content: string): Promise<unknown> =>
    tools.write.invoke({ path: filePath, content }, context)

  beforeEach(async () => {
    testDir = await fs.mkdtemp(path.join(tmpdir(), 'stale-file-guard-test-'))
    file = path.join(testDir, 'app.py')
    await fs.writeFile(file, 'a = 1\nb = 2\n', 'utf-8')
    context = createContext()
    tools = toolsFor(new StaleFileGuard())
  })

  afterEach(async () => {
    await fs.rm(testDir, { recursive: true, force: true })
  })

  describe('edit', () => {
    it('edits a file after it was read', async () => {
      await read(file)
      await edit(file, 'a = 1', 'a = 10')
      expect(await fs.readFile(file, 'utf-8')).toBe('a = 10\nb = 2\n')
    })

    it('refuses a file that was not read', async () => {
      await expect(edit(file, 'a = 1', 'a = 10')).rejects.toThrow(
        `${file} has not been read yet. Read it before editing it.`
      )
      expect(await fs.readFile(file, 'utf-8')).toBe('a = 1\nb = 2\n')
    })

    it('refuses a file that changed after it was read', async () => {
      await read(file)
      await fs.writeFile(file, 'a = 1\nb = 2\nc = 3\n', 'utf-8')
      await expect(edit(file, 'a = 1', 'a = 10')).rejects.toThrow(
        `${file} changed since it was last read. Read it again before editing it, so that the changes are not overwritten.`
      )
      expect(await fs.readFile(file, 'utf-8')).toBe('a = 1\nb = 2\nc = 3\n')
    })

    it('edits after the changed file is read again', async () => {
      await read(file)
      await fs.writeFile(file, 'a = 1\nb = 2\nc = 3\n', 'utf-8')
      await read(file)
      await edit(file, 'a = 1', 'a = 10')
      expect(await fs.readFile(file, 'utf-8')).toBe('a = 10\nb = 2\nc = 3\n')
    })

    it('needs no read between consecutive edits', async () => {
      await read(file)
      await edit(file, 'a = 1', 'a = 10')
      await edit(file, 'b = 2', 'b = 20')
      expect(await fs.readFile(file, 'utf-8')).toBe('a = 10\nb = 20\n')
    })

    it('counts a partial read as a read', async () => {
      await read(file, { offset: 2, limit: 1 })
      await edit(file, 'a = 1', 'a = 10')
      expect(await fs.readFile(file, 'utf-8')).toBe('a = 10\nb = 2\n')
    })

    it('treats other spellings of the same path as one file', async () => {
      await read(file)
      await edit(`${testDir}//./app.py`, 'a = 1', 'a = 10')
      expect(await fs.readFile(file, 'utf-8')).toBe('a = 10\nb = 2\n')
    })

    it('edits a file with a byte order mark after it was read', async () => {
      await fs.writeFile(file, '\uFEFFa = 1\n', 'utf-8')
      await read(file)
      await edit(file, 'a = 1', 'a = 10')
      expect(await fs.readFile(file, 'utf-8')).toContain('a = 10\n')
    })

    it('counts removing a byte order mark as a change', async () => {
      await fs.writeFile(file, '\uFEFFa = 1\n', 'utf-8')
      await read(file)
      await fs.writeFile(file, 'a = 1\n', 'utf-8')
      await expect(edit(file, 'a = 1', 'a = 10')).rejects.toThrow('changed since it was last read')
    })

    it('edits a CRLF file twice', async () => {
      await fs.writeFile(file, 'a = 1\r\nb = 2\r\n', 'utf-8')
      await read(file)
      await edit(file, 'a = 1\nb = 2', 'a = 10\nb = 20')
      await edit(file, 'b = 20', 'b = 200')
      expect(await fs.readFile(file, 'utf-8')).toBe('a = 10\r\nb = 200\r\n')
    })

    it('counts a read refused for its size as a read', async () => {
      const staleFileGuard = new StaleFileGuard()
      const sandbox = new NotASandboxLocalEnvironment()
      await expect(makeRead(sandbox, { staleFileGuard, maxBytes: 3 }).invoke({ path: file }, context)).rejects.toThrow(
        'exceeding'
      )
      await makeEdit(sandbox, { staleFileGuard }).invoke({ path: file, old_str: 'a = 1', new_str: 'a = 10' }, context)
      expect(await fs.readFile(file, 'utf-8')).toBe('a = 10\nb = 2\n')
    })

    it('counts a read past the end as a read', async () => {
      await read(file, { offset: 50 })
      await edit(file, 'a = 1', 'a = 10')
      expect(await fs.readFile(file, 'utf-8')).toBe('a = 10\nb = 2\n')
    })

    it('lands both of two parallel edits to one file', async () => {
      const staleFileGuard = new StaleFileGuard()
      const sandbox = new SlowReadSandbox()
      const editTool = makeEdit(sandbox, { staleFileGuard })
      await makeRead(sandbox, { staleFileGuard }).invoke({ path: file }, context)
      await Promise.all([
        editTool.invoke({ path: file, old_str: 'a = 1', new_str: 'a = 10' }, context),
        editTool.invoke({ path: file, old_str: 'b = 2', new_str: 'b = 20' }, context),
      ])
      expect(await fs.readFile(file, 'utf-8')).toBe('a = 10\nb = 20\n')
    })
  })

  describe('write', () => {
    it('creates a new file without a read', async () => {
      const newFile = path.join(testDir, 'new', 'file.txt')
      await write(newFile, 'hello\n')
      expect(await fs.readFile(newFile, 'utf-8')).toBe('hello\n')
    })

    it('refuses to overwrite a file that was not read', async () => {
      await expect(write(file, 'x\n')).rejects.toThrow(`${file} has not been read yet. Read it before writing to it.`)
      expect(await fs.readFile(file, 'utf-8')).toBe('a = 1\nb = 2\n')
    })

    it('refuses to overwrite a file that changed after it was read', async () => {
      await read(file)
      await fs.writeFile(file, 'changed\n', 'utf-8')
      await expect(write(file, 'x\n')).rejects.toThrow('changed since it was last read')
      expect(await fs.readFile(file, 'utf-8')).toBe('changed\n')
    })

    it('overwrites a file after it was read', async () => {
      await read(file)
      await write(file, 'x\n')
      expect(await fs.readFile(file, 'utf-8')).toBe('x\n')
    })

    it('overwrites an empty file after it was read', async () => {
      await fs.writeFile(file, '', 'utf-8')
      await read(file)
      await write(file, 'x\n')
      expect(await fs.readFile(file, 'utf-8')).toBe('x\n')
    })

    it('lets the agent edit a file it wrote', async () => {
      const newFile = path.join(testDir, 'file.txt')
      await write(newFile, 'a = 1\n')
      await edit(newFile, 'a = 1', 'a = 2')
      expect(await fs.readFile(newFile, 'utf-8')).toBe('a = 2\n')
    })

    it('refuses to overwrite a binary file that was never read', async () => {
      const blob = path.join(testDir, 'blob.bin')
      await fs.writeFile(blob, new Uint8Array([0xff, 0xfe, 0x00]))
      await expect(write(blob, 'text\n')).rejects.toThrow('has not been read yet')
    })

    it('overwrites an image after reading it', async () => {
      const image = path.join(testDir, 'pic.png')
      await fs.writeFile(image, PNG)
      await read(image)
      await write(image, 'text\n')
      expect(await fs.readFile(image, 'utf-8')).toBe('text\n')
    })

    it('refuses an image changed after it was read', async () => {
      const image = path.join(testDir, 'pic.png')
      await fs.writeFile(image, PNG)
      await read(image)
      await fs.writeFile(image, new Uint8Array([...PNG, 1]))
      await expect(write(image, 'text\n')).rejects.toThrow('changed since it was last read')
    })

    it('refuses a file that became binary after it was read', async () => {
      await read(file)
      await fs.writeFile(file, new Uint8Array([0xff, 0xfe, 0x00]))
      await expect(write(file, 'x\n')).rejects.toThrow('changed since it was last read')
    })

    it('creates a file when a custom sandbox reports a raw ENOENT error', async () => {
      class RawErrorSandbox extends NotASandboxLocalEnvironment {
        override async readFile(filePath: string): Promise<Uint8Array> {
          try {
            return await super.readFile(filePath)
          } catch {
            throw Object.assign(new Error('no such file'), { code: 'ENOENT' })
          }
        }
      }
      const newFile = path.join(testDir, 'raw.txt')
      await makeWrite(new RawErrorSandbox(), { staleFileGuard: new StaleFileGuard() }).invoke(
        { path: newFile, content: 'x\n' },
        context
      )
      expect(await fs.readFile(newFile, 'utf-8')).toBe('x\n')
    })

    it('recreates a file deleted after it was read', async () => {
      await read(file)
      await fs.rm(file)
      await write(file, 'x\n')
      expect(await fs.readFile(file, 'utf-8')).toBe('x\n')
    })
  })

  describe('with requireRead off', () => {
    beforeEach(() => {
      tools = toolsFor(new StaleFileGuard({ requireRead: false }))
    })

    it('edits and overwrites a file that was not read', async () => {
      await edit(file, 'a = 1', 'a = 10')
      await write(file, 'x\n')
      expect(await fs.readFile(file, 'utf-8')).toBe('x\n')
    })

    it('still refuses to overwrite a file that changed after it was read', async () => {
      await read(file)
      await fs.writeFile(file, 'changed\n', 'utf-8')
      await expect(write(file, 'x\n')).rejects.toThrow('changed since it was last read')
      expect(await fs.readFile(file, 'utf-8')).toBe('changed\n')
    })

    it('still refuses a file that changed after it was read', async () => {
      await read(file)
      await fs.writeFile(file, 'changed\n', 'utf-8')
      await expect(edit(file, 'changed', 'x')).rejects.toThrow('changed since it was last read')
    })
  })

  it('leaves tools without a guard unchecked', async () => {
    const sandbox = new NotASandboxLocalEnvironment()
    await makeEdit(sandbox).invoke({ path: file, old_str: 'a = 1', new_str: 'a = 10' }, context)
    await makeWrite(sandbox).invoke({ path: file, content: 'x\n' }, context)
    expect(await fs.readFile(file, 'utf-8')).toBe('x\n')
  })

  describe('path keys', () => {
    it.each([
      ['/a//b/', '/a/b'],
      ['/a/./b', '/a/b'],
      ['C:\\x\\.\\y', 'C:/x/y'],
      ['C:/x//y', 'C:/x/y'],
    ])('treats %s and %s as one file', async (spelled, plain) => {
      const staleFileGuard = new StaleFileGuard()
      await staleFileGuard.remember(spelled, new Uint8Array([1]))
      await expect(staleFileGuard.check(plain, new Uint8Array([1]), 'editing')).resolves.toBeUndefined()
      await expect(staleFileGuard.check(plain, new Uint8Array([2]), 'editing')).rejects.toThrow('changed')
    })
  })
})
