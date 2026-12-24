const assert = require('node:assert/strict')
const { test } = require('node:test')
const fs = require('node:fs')
const os = require('node:os')
const path = require('node:path')
const { defaultSourceModule } = require('../support/source-defaults.cjs')

const tools = defaultSourceModule('./cli-tools')

function workspace() {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'the-clipper-cli-tools-'))
  process.on('exit', () => fs.rmSync(root, { recursive: true, force: true }))
  return root
}

function executable(file, body = '#!/bin/sh\necho "tool 1.0"\n') {
  fs.mkdirSync(path.dirname(file), { recursive: true })
  fs.writeFileSync(file, body, { mode: 0o755 })
  return file
}

test('each CLI engine maps to its own official binary and OpenRouter maps to none', () => {
  assert.equal(tools.cliForBackend('claude-cli'), 'claude')
  assert.equal(tools.cliForBackend('codex-cli'), 'codex')
  assert.equal(tools.cliForBackend('openrouter'), null)
  assert.equal(tools.cliForBackend('anything-else'), null)
})

test('the CLI is found in the user install folders even when a desktop launcher gives a short PATH', () => {
  const home = workspace()
  const claude = executable(path.join(home, '.npm-global', 'bin', 'claude'))
  assert.equal(tools.resolveCliBinary('claude', { PATH: '/nonexistent-dir' }, home), claude)
  assert.equal(tools.resolveCliBinary('codex', { PATH: '/nonexistent-dir' }, home), null)
})

test('PATH wins over the fallback folders, and relative PATH entries are ignored', () => {
  const home = workspace()
  const onPath = executable(path.join(home, 'first', 'claude'))
  executable(path.join(home, '.local', 'bin', 'claude'))
  assert.equal(tools.resolveCliBinary('claude', { PATH: path.join(home, 'first') }, home), onPath)
  const cwd = process.cwd()
  try {
    const trap = workspace()
    executable(path.join(trap, 'bin', 'claude'))
    process.chdir(trap)
    assert.notEqual(tools.resolveCliBinary('claude', { PATH: 'bin' }, workspace()), path.join(trap, 'bin', 'claude'), 'a relative PATH entry is not trusted')
  } finally { process.chdir(cwd) }
})

test('an explicit override must be an absolute executable file, and it replaces the search', () => {
  const home = workspace()
  const real = executable(path.join(home, 'custom', 'claude'))
  executable(path.join(home, '.local', 'bin', 'claude'))
  assert.equal(tools.resolveCliBinary('claude', { THE_CLIPPER_CLAUDE_BIN: real, PATH: '' }, home), real)
  assert.equal(tools.resolveCliBinary('claude', { THE_CLIPPER_CLAUDE_BIN: 'claude', PATH: '' }, home), null, 'relative override refused')
  assert.equal(tools.resolveCliBinary('claude', { THE_CLIPPER_CLAUDE_BIN: path.join(home, 'missing'), PATH: '' }, home), null, 'a bad override does not fall back silently')
  const notExecutable = path.join(home, 'plain-file')
  fs.writeFileSync(notExecutable, 'x', { mode: 0o644 })
  assert.equal(tools.resolveCliBinary('claude', { THE_CLIPPER_CLAUDE_BIN: notExecutable }, home), null)
  assert.equal(tools.resolveCliBinary('claude', { THE_CLIPPER_CLAUDE_BIN: home }, home), null, 'a directory is not a binary')
})

test('cliVersion reports the first line and returns null for a failing or missing binary', async () => {
  const dir = workspace()
  const good = executable(path.join(dir, 'good'), '#!/bin/sh\necho "2.1.226 (Claude Code)"\necho second\n')
  const broken = executable(path.join(dir, 'broken'), '#!/bin/sh\nexit 3\n')
  assert.equal(await tools.cliVersion(good), '2.1.226 (Claude Code)')
  assert.equal(await tools.cliVersion(broken), null)
  assert.equal(await tools.cliVersion(path.join(dir, 'absent')), null)
})

test('the local pre-flight names what is missing and checks nothing for OpenRouter', () => {
  const home = workspace()
  const env = { PATH: '', HOME: home }
  assert.equal(tools.localBackendProblem('openrouter', env, home), null)
  assert.match(tools.localBackendProblem('claude-cli', env, home) ?? '', /Claude Code was not found/)
  assert.match(tools.localBackendProblem('codex-cli', env, home) ?? '', /Codex CLI was not found/)

  const claude = executable(path.join(home, 'bin', 'claude'))
  const withClaude = { THE_CLIPPER_CLAUDE_BIN: claude, THE_CLIPPER_WHISPER_PYTHON: path.join(home, 'no-whisper', 'python') }
  assert.match(tools.localBackendProblem('claude-cli', withClaude, home) ?? '', /Local transcription is not set up/)

  const python = executable(path.join(home, 'whisper', 'python'))
  assert.equal(tools.localBackendProblem('claude-cli', { ...withClaude, THE_CLIPPER_WHISPER_PYTHON: python }, home), null)
})

test('the Whisper interpreter defaults to the per-user environment and honours an override', () => {
  assert.equal(tools.defaultWhisperPython('/home/u'), path.join('/home/u', '.local', 'share', 'the-clipper', 'whisper-venv', 'bin', 'python'))
  assert.equal(tools.whisperPython({}, '/home/u'), tools.defaultWhisperPython('/home/u'))
  assert.equal(tools.whisperPython({ THE_CLIPPER_WHISPER_PYTHON: '/opt/w/python' }, '/home/u'), '/opt/w/python')
})

test('the diagnostic children never inherit provider API keys', async () => {
  const dir = workspace()
  const leakKeys = ['OPENROUTER_API_KEY', 'ANTHROPIC_API_KEY', 'OPENAI_API_KEY']
  const saved = Object.fromEntries(leakKeys.map((key) => [key, process.env[key]]))
  for (const key of leakKeys) process.env[key] = 'leaked-secret'
  try {
    const showKeys = leakKeys.map((key) => `$${key}`).join('')
    const version = executable(path.join(dir, 'version'), `#!/bin/sh\necho "v1${showKeys}"\n`)
    assert.equal(await tools.cliVersion(version), 'v1', 'the version probe must not see API keys')
    const python = executable(path.join(dir, 'py'), `#!/bin/sh\n[ -z "${showKeys}" ]\n`)
    assert.equal(await tools.whisperReady(python), true, 'the Whisper probe must not see API keys')
  } finally {
    for (const key of leakKeys) {
      if (saved[key] === undefined) delete process.env[key]
      else process.env[key] = saved[key]
    }
  }
})

test('switching engine clears the model so the new backend uses its default; re-picking keeps it', () => {
  const engine = defaultSourceModule('../shared/engine-backend')
  assert.deepEqual({ ...engine.engineSwitchPatch('claude-cli', 'codex-cli') }, { engineBackend: 'codex-cli', cliModel: '' })
  assert.deepEqual({ ...engine.engineSwitchPatch('codex-cli', 'openrouter') }, { engineBackend: 'openrouter', cliModel: '' })
  assert.deepEqual({ ...engine.engineSwitchPatch('claude-cli', 'claude-cli') }, { engineBackend: 'claude-cli' })
})

test('whisperReady is false when the interpreter is missing or cannot import faster_whisper', async () => {
  const dir = workspace()
  assert.equal(await tools.whisperReady(path.join(dir, 'absent')), false)
  const lacking = executable(path.join(dir, 'py-no-module'), '#!/bin/sh\nexit 1\n')
  assert.equal(await tools.whisperReady(lacking), false)
  const ok = executable(path.join(dir, 'py-ok'), '#!/bin/sh\nexit 0\n')
  assert.equal(await tools.whisperReady(ok), true)
})
