// Port of find_possible_duplicate_transactions (Expense_app.py): the same description and the same size of amount, posted within a few days.
// Verified against importer_find_possible_duplicates by duplicates.test.ts.

export type Tx = { id: string; date: string; description: string; amountCents: number; bank: string | null; account: string | null }

const day = (d: string) => Date.parse(`${d}T00:00:00Z`) / 86_400_000

/**
 * Rows are grouped by description and |amount| (to the cent, so +4.50 and -4.50 are one group: a wrong-sign copy or a purchase and its refund).
 * Within a group, by date, each row is paired with the NEXT one if they are at most `windowDays` apart. Three in a row give two pairs, never
 * three. Groups come out in description order, then amount. Rows with the same date keep the order they were stored in (the app's order there
 * was unspecified).
 */
export function findPairs(rows: Tx[], windowDays: number): [Tx, Tx][] {
  const groups = new Map<string, Tx[]>()
  for (const r of rows) {
    const key = JSON.stringify([r.description, Math.abs(r.amountCents)])
    ;(groups.get(key) ?? groups.set(key, []).get(key)!).push(r)
  }
  const out: [Tx, Tx][] = []
  const keys = [...groups.keys()].map((k) => JSON.parse(k) as [string, number])
  keys.sort((a, b) => (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : a[1] - b[1])) // code-point order, like pandas' sorted group keys
  for (const [d, c] of keys) {
    const g = [...groups.get(JSON.stringify([d, c]))!].sort((p, q) => day(p.date) - day(q.date)) // a stable sort, so same-day rows stay in stored order
    for (let i = 0; i + 1 < g.length; i++) if (day(g[i + 1]!.date) - day(g[i]!.date) <= windowDays) out.push([g[i]!, g[i + 1]!])
  }
  return out
}
