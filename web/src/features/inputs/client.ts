// What GET /api/inputs returns, and the one function that sends changes. Rules (amount > 0, required names, defaults) are enforced by the API.
export type Route = 'income' | 'payments' | 'budget' | 'adjustments'
export type Item = {
  id: string; description: string | null; person: string | null; income_source: string | null; amount: number; frequency: string
  category: string | null; sub_category: string | null; payment_type: string | null; start_month: string | null; end_month: string | null
}
export type Categories = { recurring: string[]; budget: string[]; subcategories: Record<string, string[]> }
export type Data = Record<Route, Item[]> & { categories: Categories }

/** null = it worked; otherwise the message to show. */
export async function send(method: 'POST' | 'PUT' | 'DELETE', path: string, body?: unknown): Promise<string | null> {
  try {
    const res = await fetch(path, { method, headers: body === undefined ? undefined : { 'Content-Type': 'application/json' }, body: body === undefined ? undefined : JSON.stringify(body) })
    if (res.ok) return null
    const j: { error?: string } | null = await res.json().catch(() => null)
    return j?.error ?? `The request failed (${res.status}).`
  } catch {
    return 'Could not reach the API.'
  }
}

export async function reload(): Promise<Data | null> {
  try {
    const res = await fetch('/api/inputs', { headers: { Accept: 'application/json' } })
    return res.ok ? ((await res.json()) as Data) : null
  } catch {
    return null
  }
}
