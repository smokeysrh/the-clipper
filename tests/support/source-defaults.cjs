// The vm-based main-process tests resolve imports from a mock table. Modules
// that are plain, side-effect-free source (the engine choice and CLI discovery
// helpers) load from src/ here, so a test only mocks what it needs to control.
const fs = require('node:fs')
const path = require('node:path')
const vm = require('node:vm')
const ts = require('typescript')

const SOURCES = {
  '../shared/engine-backend': 'src/shared/engine-backend.ts',
  './cli-tools': 'src/main/cli-tools.ts'
}
const ROOT = path.join(__dirname, '../..')
const cache = new Map()

function transpile(file) {
  const source = fs.readFileSync(path.join(ROOT, file), 'utf8')
  return ts.transpileModule(source, { compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022 } }).outputText
}

/** The loaded module for a known source import, or undefined for anything else. */
function defaultSourceModule(id) {
  const file = SOURCES[id]
  if (!file) return undefined
  if (!cache.has(id)) {
    const module = { exports: {} }
    vm.runInNewContext(transpile(file), { module, exports: module.exports, require: (inner) => defaultSourceModule(inner) ?? require(inner), process, Buffer, console })
    cache.set(id, module.exports)
  }
  return cache.get(id)
}

module.exports = { defaultSourceModule }
