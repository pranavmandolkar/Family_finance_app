// The bank file formats the API can read (api/src/importer/loaders.ts BANKS), and the one call that sends a file.
export const BANKS = [
  { value: 'discover', label: 'Discover' }, { value: 'capital_one', label: 'Capital One' }, { value: 'saver_one', label: 'Saver One' },
  { value: 'best_buy', label: 'Best Buy' }, { value: 'bilt', label: 'Bilt' }, { value: 'old_bilt', label: 'Bilt (old export)' },
] as const
export type BankKind = (typeof BANKS)[number]['value']

export type Result = { added: number; replaced: number; duplicates: number; skipped: { line: number; reason: string }[] }
export const MAX_BYTES = 5_000_000 // the API's limit

export async function uploadFile(bank: BankKind, file: File): Promise<{ ok: true; result: Result } | { ok: false; error: string }> {
  if (file.size > MAX_BYTES) return { ok: false, error: 'The file is too large (limit 5 MB).' }
  try {
    const res = await fetch('/api/upload', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ bank, fileName: file.name, text: await file.text() }) })
    const j: (Partial<Result> & { error?: string }) | null = await res.json().catch(() => null)
    if (res.ok && j && typeof j.added === 'number') return { ok: true, result: j as Result }
    return { ok: false, error: j?.error ?? `The upload failed (${res.status}).` }
  } catch {
    return { ok: false, error: 'Could not reach the API.' }
  }
}

/** One line per file for the results list. */
export function summary(r: Result) {
  const parts = [`${r.added} added`]
  if (r.replaced) parts.push(`${r.replaced} replaced`)
  if (r.duplicates) parts.push(`${r.duplicates} already there`)
  if (r.skipped.length) parts.push(`${r.skipped.length} skipped`)
  return parts.join(', ')
}
