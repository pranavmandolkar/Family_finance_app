import { useState } from 'react'

// Selections (year, month, filters, tab) that survive moving between pages. React drops a page's state when you leave it, so the value lives here:
// in memory, and in sessionStorage so a refresh keeps it too (closing the browser tab clears it). Only a choice the user makes is stored, never a
// default, so a default that follows the data (the latest month, the full date range) keeps following it.

const mem = new Map<string, unknown>() // also the fallback when sessionStorage is unavailable (private mode, tests)
const store = (): Storage | undefined => { try { return globalThis.sessionStorage } catch { return undefined } }
const full = (key: string) => `ff:${key}`

/** The saved value, or `initial` if there is none or `ok` rejects it (a month or category that no longer exists must not leave the page blank). */
export function readPersisted<T>(key: string, initial: T, ok: (v: T) => boolean = () => true): T {
  let v: unknown = mem.get(full(key))
  if (v === undefined) {
    try { const s = store()?.getItem(full(key)); if (s != null) v = JSON.parse(s) } catch { /* unreadable: use the default */ }
  }
  return v !== undefined && ok(v as T) ? (v as T) : initial
}

export function writePersisted(key: string, value: unknown) {
  mem.set(full(key), value)
  try { store()?.setItem(full(key), JSON.stringify(value)) } catch { /* storage full or blocked: memory still holds it */ }
}

/** Like useState, for a selection that should still be there when you come back. `ok` says whether a saved value is still valid. */
export function usePersisted<T>(key: string, initial: T, ok?: (v: T) => boolean): [T, (v: T) => void] {
  const [value, set] = useState(() => readPersisted(key, initial, ok))
  return [value, (v) => { writePersisted(key, v); set(v) }]
}
