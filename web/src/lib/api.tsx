import { useEffect, useState, type ReactNode } from 'react'
import { load, type Source, type State } from './load'

export type { Source }

export function Live<T>({ path, demo, isEmpty, empty, children }: {
  path: string; demo: T; isEmpty?: (d: T) => boolean; empty?: string; children: (data: T, source: Source) => ReactNode
}) {
  const [state, setState] = useState<State<T>>({ status: 'loading' })
  useEffect(() => {
    const ctl = new AbortController()
    load<T>(path, ctl.signal).then((s) => s && setState(s))
    return () => ctl.abort()
  }, [path])

  if (state.status === 'loading') return <p role="status">Loading…</p>
  if (state.status === 'error') return <p role="alert">Could not load your data: {state.message}</p>
  const [data, source] = state.status === 'live' ? [state.data, 'live' as const] : [demo, 'demo' as const]
  if (isEmpty?.(data)) return <p>{empty}</p>
  return <>{children(data, source)}</>
}

/** Under each page title: which data you are looking at. Demo data gets a visible banner, so sample numbers are never mistaken for yours. */
export function SourceNote({ source }: { source: Source }) {
  return source === 'live' ? (
    <p className="mt-2 inline-flex items-center gap-2 rounded-full bg-positive/10 px-3 py-1 text-xs font-semibold text-positive">
      <span aria-hidden="true" className="size-2 rounded-full bg-positive" />Your data.
    </p>
  ) : (
    <p className="mt-2 max-w-3xl rounded-xl border border-warning/30 bg-warning/10 px-4 py-2 text-sm text-charcoal">
      <b className="text-warning">Demo data:</b> the API is not reachable, so this is sample data, not your own. Start it with npm run dev in api/ (see api/README.md).
    </p>
  )
}
