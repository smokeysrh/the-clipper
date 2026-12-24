import iconUrl from '../../../../resources/app-icon.svg'
import { APP_NAME } from '../../config/brand'
import { cn } from '../../lib/utils'

interface AppLogoProps {
  /**
   * lockup: the icon beside the app name.
   * icon:   the app icon tile.
   * mark:   the icon alone, for tight spaces such as the collapsed sidebar.
   */
  variant?: 'lockup' | 'icon' | 'mark'
  /** Size by height (e.g. "h-6"); width follows the artwork. */
  className?: string
  alt?: string
}

/**
 * The app's own artwork: resources/app-icon.svg and the app name. Replace the icon file (and
 * build/icon.*) with your own; nothing else refers to the artwork by name. The placeholder is drawn by
 * scripts/make_placeholder_icon.py.
 */
export function AppLogo({ variant = 'lockup', className, alt = APP_NAME }: AppLogoProps): React.JSX.Element {
  if (variant !== 'lockup') {
    return <img src={iconUrl} alt={alt} draggable={false} className={cn('w-auto shrink-0 select-none', className)} />
  }
  return (
    <span className={cn('inline-flex shrink-0 select-none items-center gap-2', className)}>
      <img src={iconUrl} alt="" draggable={false} className="h-full w-auto" />
      <span className="text-sm font-semibold tracking-[-0.01em] text-ink">{alt}</span>
    </span>
  )
}
