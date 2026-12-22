// What GET /api/duplicates returns, and the default choice for a pair.
export type Row = { id: string; date: string; description: string; amount: number; bank: string | null; account: string | null }
export type Pair = { a: Row; b: Row }
export type Choice = 'keep' | 'a' | 'b'
export const PAGE = 20

/**
 * Same description and size of amount but opposite signs is the signature of a wrong-sign row next to its corrected twin (or a purchase and
 * its refund), so the negative row is pre-selected for deletion and flagged. Otherwise: keep both until you choose.
 */
export const defaultChoice = (p: Pair): Choice => (p.a.amount < 0 && p.b.amount > 0 ? 'a' : p.b.amount < 0 && p.a.amount > 0 ? 'b' : 'keep')

/** The row ids to delete for the choices made on one page. */
export const idsToDelete = (pairs: Pair[], choices: Record<string, Choice>) =>
  pairs.flatMap((p) => { const c = choices[p.a.id + p.b.id] ?? defaultChoice(p); return c === 'a' ? [p.a.id] : c === 'b' ? [p.b.id] : [] })

export const rowLabel = (r: Row) => `${r.date}, ${r.amount.toFixed(2)}${r.amount < 0 ? ' (negative)' : ''}, ${r.bank ?? '—'}/${r.account ?? '—'}`
