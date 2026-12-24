import type { AppAPI } from '../../preload/index'

declare global {
  interface Window {
    the_clipper: AppAPI
  }
}

export function getApi(): AppAPI {
  return window.the_clipper
}
