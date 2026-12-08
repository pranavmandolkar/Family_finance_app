// What /api/rules returns, and the one call the Category Management tab uses. The API validates (blank or invalid pattern, duplicates).
export type Rule = { id: number; pattern: string; category: string | null; subcategory: string | null }
export type Mapping = { description: string; category: string | null; subcategory: string | null }
export type RuleData = { rules: Rule[]; mappings: Mapping[] }
export type TestResult = {
  original: string; category: string | null; subcategory: string | null; source: 'mapping' | 'rule' | null; rule: string | null
  similar: { date: string; description: string; category: string | null; sub_category: string | null; amount: number }[]
}

export async function api<T = unknown>(method: 'GET' | 'POST' | 'PUT' | 'DELETE', path: string, body?: unknown): Promise<{ ok: true; data: T } | { ok: false; error: string }> {
  try {
    const res = await fetch(path, { method, headers: body === undefined ? undefined : { 'Content-Type': 'application/json' }, body: body === undefined ? undefined : JSON.stringify(body) })
    const j = await res.json().catch(() => null)
    return res.ok ? { ok: true, data: j as T } : { ok: false, error: (j as { error?: string } | null)?.error ?? `The request failed (${res.status}).` }
  } catch {
    return { ok: false, error: 'Could not reach the API.' }
  }
}

/** "Re-categorized 3 transactions." for the message after a save. */
export const recategorized = (n: number) => (n ? ` ${n} transaction${n === 1 ? ' was' : 's were'} re-categorized.` : ' No existing transactions changed.')

export type InboxGroup = { pattern: string; count: number; total: number; sample: string[] }
export type Preview = { willChange: number; alreadyHandled: number; matched: number; total: number; sample: string[] }

/** The one-line effect of saving a rule. Matches an earlier rule already handles are named, since first-match-wins is what surprises people. */
export function previewText(p: Preview): string {
  if (!p.matched) return 'This pattern matches no transactions.'
  const n = (k: number) => `${k} transaction${k === 1 ? '' : 's'}`
  const head = p.willChange ? `${n(p.willChange)} will change${p.sample.length ? ` (e.g. ${p.sample.slice(0, 3).join(', ')})` : ''}.` : 'No transaction will change.'
  return p.alreadyHandled ? `${head} ${p.alreadyHandled} more ${p.alreadyHandled === 1 ? 'transaction matches but is' : 'transactions match but are'} already handled by an earlier rule or a manual category.` : head
}
/** A pattern that matches over half of everything is probably too short ("A"). Still allowed. */
export const tooBroad = (p: Preview) => p.total > 0 && p.matched / p.total > 0.5
