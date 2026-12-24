// Single source for product identity, shared by the main process (menu,
// window title) and the renderer.
export const APP_NAME = 'The Clipper'
export const APP_TAGLINE = 'Open-source AI video clipping'

export const REPO_URL = 'https://github.com/smokeysrh/the-clipper'
export const ISSUES_URL = `${REPO_URL}/issues`
export const LICENSE_NAME = 'MIT'

/** The project this one is based on. Kept in the README and NOTICE too: the MIT notice travels with the code. */
export const UPSTREAM_URL = 'https://github.com/bridge-mind/bridgeclip'
export const CREDIT_LINE = 'Based on BridgeClip by BridgeMind (MIT)'

export const PROVIDER_LINKS = {
  openrouter: 'https://openrouter.ai/keys',
  zernio: 'https://zernio.com/dashboard/api-keys'
} as const

export const ZERNIO_LINKS = {
  signup: 'https://zernio.com/signup',
  pricing: 'https://zernio.com/pricing',
  billing: 'https://zernio.com/dashboard/billing'
} as const
