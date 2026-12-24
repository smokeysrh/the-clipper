/**
 * Which engine runs the AI work. `openrouter` is the original
 * hosted path. The CLI backends run the user's own signed-in Claude Code or
 * Codex subscription through the unmodified official binary, with
 * transcription done by a local Whisper model.
 */
export const ENGINE_BACKENDS = ['openrouter', 'claude-cli', 'codex-cli'] as const
export type EngineBackend = (typeof ENGINE_BACKENDS)[number]

/** The default for this fork: the subscription already paid for. */
export const DEFAULT_ENGINE_BACKEND: EngineBackend = 'claude-cli'

export function isEngineBackend(value: unknown): value is EngineBackend {
  return typeof value === 'string' && (ENGINE_BACKENDS as readonly string[]).includes(value)
}

/** True for the backends that need no OpenRouter key and bill nothing per call. */
export function isLocalBackend(backend: EngineBackend): boolean {
  return backend === 'claude-cli' || backend === 'codex-cli'
}

export const ENGINE_BACKEND_LABELS: Record<EngineBackend, string> = {
  openrouter: 'OpenRouter',
  'claude-cli': 'Claude Code',
  'codex-cli': 'Codex CLI'
}

/** What each backend uses when the model field is left empty. */
export const ENGINE_DEFAULT_MODEL: Record<EngineBackend, string> = {
  openrouter: '',
  'claude-cli': 'opus',
  'codex-cli': ''
}

/**
 * Settings to save when the user picks an engine. A model name belongs to the
 * backend it was typed for, so switching clears it and the new backend falls
 * back to its own default. Re-picking the current engine changes nothing.
 */
export function engineSwitchPatch(current: EngineBackend, next: EngineBackend): { engineBackend: EngineBackend; cliModel?: string } {
  return next === current ? { engineBackend: next } : { engineBackend: next, cliModel: '' }
}

/** Model aliases and ids such as `opus`, `claude-opus-5` or `gpt-5.5`. Mirrors the bridge's validation. */
export const CLI_MODEL_PATTERN = /^[A-Za-z0-9][A-Za-z0-9._:[\]-]{0,63}$/

export function isCliModel(value: unknown): value is string {
  return typeof value === 'string' && (value === '' || CLI_MODEL_PATTERN.test(value))
}

/** The engine choice a job was queued with. */
export interface JobEngine {
  backend: EngineBackend
  /** Empty means the backend's default model. */
  model: string
}
