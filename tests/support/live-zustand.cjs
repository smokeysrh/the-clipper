// Test-only zustand. renderToStaticMarkup renders from zustand's *initial*
// state, so a test could never put a store into another state before rendering.
// This keeps the same store API but renders from live state.
const React = require('react')
const { createStore } = require('zustand/vanilla')

function create(initializer) {
  // zustand also supports create<State>()(initializer).
  if (initializer === undefined) return create
  const api = createStore(initializer)
  const useLiveStore = (selector = (state) => state) => {
    const read = () => selector(api.getState())
    return React.useSyncExternalStore(api.subscribe, read, read)
  }
  return Object.assign(useLiveStore, api)
}

module.exports = { ...require('zustand/vanilla'), create }
