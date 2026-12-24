import { accessSync, constants, existsSync, statSync } from 'fs'
import { homedir } from 'os'
import { delimiter, isAbsolute, join } from 'path'
import { execFile } from 'child_process'
import { promisify } from 'util'
import type { EngineBackend } from '../shared/engine-backend'

const execFileAsync = promisify(execFile)

const VERSION_TIMEOUT_MS = 10_000
const MAX_VERSION_TEXT = 120

/**
 * Environment for the diagnostic child processes: the same minimal allow-list
 * the pipeline launchers use (runtimeEnvironment in pipeline-runner.ts), so
 * provider API keys in the app's environment are never inherited.
 */
const DIAGNOSTIC_ENV_KEYS = ['PATH', 'Path', 'HOME', 'USERPROFILE', 'APPDATA', 'LOCALAPPDATA', 'TMPDIR', 'TEMP', 'TMP', 'SystemRoot', 'WINDIR', 'COMSPEC', 'LANG', 'LC_ALL', 'SSL_CERT_FILE', 'SSL_CERT_DIR']

function diagnosticEnvironment(source: NodeJS.ProcessEnv = process.env): Record<string, string> {
  const environment: Record<string, string> = {}
  for (const key of DIAGNOSTIC_ENV_KEYS) {
    const value = source[key]
    if (value) environment[key] = value
  }
  return environment
}

export type CliName = 'claude' | 'codex'

/** Which official binary each CLI backend runs. */
export function cliForBackend(backend: EngineBackend): CliName | null {
  return backend === 'claude-cli' ? 'claude' : backend === 'codex-cli' ? 'codex' : null
}

function isExecutableFile(path: string): boolean {
  try {
    if (!statSync(path).isFile()) return false
    accessSync(path, constants.X_OK)
    return true
  } catch {
    return false
  }
}

/**
 * Where the official CLIs usually live. A desktop launcher starts the app with
 * a short PATH, so the user-level install folders are searched explicitly.
 */
export function cliSearchDirectories(environmentPath = process.env.PATH ?? '', home = homedir()): string[] {
  const fromPath = environmentPath.split(delimiter).filter((entry) => entry && isAbsolute(entry))
  return [
    ...fromPath,
    join(home, '.local', 'bin'),
    join(home, '.npm-global', 'bin'),
    join(home, '.claude', 'local'),
    join(home, '.bun', 'bin'),
    '/usr/local/bin',
    '/usr/bin',
    '/opt/homebrew/bin'
  ]
}

/**
 * Absolute path of the official `claude` or `codex` binary, or null. An
 * explicit override (THE_CLIPPER_CLAUDE_BIN / THE_CLIPPER_CODEX_BIN) wins, so a
 * specific install can be chosen without touching PATH.
 */
export function resolveCliBinary(name: CliName, environment: NodeJS.ProcessEnv = process.env, home = homedir()): string | null {
  const override = environment[`THE_CLIPPER_${name.toUpperCase()}_BIN`]
  if (override) return isAbsolute(override) && isExecutableFile(override) ? override : null
  const seen = new Set<string>()
  for (const directory of cliSearchDirectories(environment.PATH ?? '', home)) {
    if (seen.has(directory)) continue
    seen.add(directory)
    const candidate = join(directory, name)
    if (isExecutableFile(candidate)) return candidate
  }
  return null
}

/** First line of `<cli> --version`, or null when the binary does not run. */
export async function cliVersion(binary: string): Promise<string | null> {
  try {
    const { stdout } = await execFileAsync(binary, ['--version'], { timeout: VERSION_TIMEOUT_MS, env: diagnosticEnvironment() })
    const line = stdout.split('\n')[0]?.trim()
    return line ? line.slice(0, MAX_VERSION_TEXT) : null
  } catch {
    return null
  }
}

/** Default interpreter of the per-user Whisper environment (scripts/setup-local-whisper.sh). */
export function defaultWhisperPython(home = homedir()): string {
  return join(home, '.local', 'share', 'the-clipper', 'whisper-venv', 'bin', 'python')
}

export function whisperPython(environment: NodeJS.ProcessEnv = process.env, home = homedir()): string {
  return environment.THE_CLIPPER_WHISPER_PYTHON || defaultWhisperPython(home)
}

/** True when the Whisper environment exists and can import faster-whisper. */
export async function whisperReady(python = whisperPython()): Promise<boolean> {
  if (!existsSync(python)) return false
  try {
    await execFileAsync(python, ['-c', 'import faster_whisper'], { timeout: VERSION_TIMEOUT_MS, env: diagnosticEnvironment() })
    return true
  } catch {
    return false
  }
}

/** Why a local run cannot start, or null when the backend is usable (cheap file checks only). */
export function localBackendProblem(backend: EngineBackend, environment: NodeJS.ProcessEnv = process.env, home = homedir()): string | null {
  const cli = cliForBackend(backend)
  if (!cli) return null
  if (!resolveCliBinary(cli, environment, home)) {
    return cli === 'claude'
      ? 'Claude Code was not found. Install the official claude CLI and sign in with your subscription, or choose another engine in Settings.'
      : 'Codex CLI was not found. Install the official codex CLI and sign in, or choose another engine in Settings.'
  }
  if (!existsSync(whisperPython(environment, home))) {
    return 'Local transcription is not set up. Run /opt/The Clipper/resources/setup-local-whisper.sh once, then retry.'
  }
  return null
}
