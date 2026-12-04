export type Source = 'live' | 'demo'
export type State<T> = { status: 'loading' } | { status: 'live'; data: T } | { status: 'demo' } | { status: 'error'; message: string }

/** Demo only when the API cannot be reached (network failure, or the dev server answering with its own HTML page). A reachable API that
 *  answers badly shows an error: real finances must never silently turn into sample data. */
export async function load<T>(path: string, signal: AbortSignal): Promise<State<T> | null> {
  let res: Response
  try {
    res = await fetch(path, { signal, headers: { Accept: 'application/json' } })
  } catch {
    return signal.aborted ? null : { status: 'demo' }
  }
  if (!(res.headers.get('content-type') ?? '').includes('application/json')) return { status: 'demo' }
  const body: unknown = await res.json().catch(() => undefined)
  if (!res.ok) return { status: 'error', message: `${res.status} ${(body as { error?: string } | undefined)?.error ?? res.statusText}` }
  return { status: 'live', data: body as T }
}
