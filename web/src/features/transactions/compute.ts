// Port of the Streamlit "Transaction Details" sub-tab (Expense_app.py, `with tab7a`), verified by compute.test.ts.

export type TxRow = {
  id?: string // the row's id when it comes from the API (the demo rows have none, so they cannot be deleted)
  Date: string; Description: string; Category: string | null; Enhanced_Category: string | null; Sub_Category: string | null; Amount: number; Bank: string | null
  Share?: number | null // the household's part of a shared bill; 0 = a settlement, not spending; null = the full amount
  Prepaid?: { start: string; end: string; cancelled: string | null; refund: number } | null // paid up front: reports count it month by month
}
export type Filters = { banks: (string | null)[]; categories: (string | null)[]; min: number; max: number; search: string }

/** Distinct values in order of first appearance, with a missing value as one of them (pandas unique() keeps NaN). */
export const options = (rows: TxRow[], key: 'Bank' | 'Enhanced_Category') => [...new Set(rows.map((r) => r[key]))]

export const amountBounds = (rows: TxRow[]) => ({ min: Math.min(...rows.map((r) => r.Amount)), max: Math.max(...rows.map((r) => r.Amount)) })

/**
 * Banks, categories and amount range (both ends inclusive), then the search. A row with no bank or category stays while "all" is selected
 * and drops once you pick a subset (app quirk). The search is a regular expression, as in the app, tried on the description and on the
 * bank's own category, ignoring case ("netflix|shell" works, and so does "." for everything). An invalid pattern returns an error
 * instead of the app's crash.
 */
export function filterTransactions(rows: TxRow[], f: Filters): { rows: TxRow[]; error?: string } {
  const banks = new Set(f.banks), cats = new Set(f.categories)
  let out = rows.filter((r) => banks.has(r.Bank) && cats.has(r.Enhanced_Category) && r.Amount >= f.min && r.Amount <= f.max)
  if (f.search) {
    let re: RegExp
    try { re = new RegExp(f.search, 'i') } catch { return { rows: out, error: 'That is not a valid search pattern.' } }
    out = out.filter((r) => re.test(r.Description) || (r.Category != null && re.test(r.Category)))
  }
  return { rows: out }
}

/** The newest row of each bank, newest first. A date tie keeps the row that comes first. Rows with no bank are left out (groupby drops them). */
export function lastByBank(rows: TxRow[]): TxRow[] {
  const day = (r: TxRow) => r.Date.slice(0, 10)
  const best = new Map<string, number>()
  rows.forEach((r, i) => {
    if (r.Bank == null) return
    const j = best.get(r.Bank)
    if (j === undefined || day(r) > day(rows[j])) best.set(r.Bank, i)
  })
  return [...best.values()].sort((i, j) => (day(rows[i]) < day(rows[j]) ? 1 : day(rows[i]) > day(rows[j]) ? -1 : i - j)).map((i) => rows[i])
}

const cell = (v: string | number | null) => {
  const s = v == null ? '' : String(v)
  return /[",\n]/.test(s) ? `"${s.replaceAll('"', '""')}"` : s
}
/** The download: the seven columns the table shows (the app's file also carried internal columns). */
export const toCsv = (rows: TxRow[]) =>
  ['Date,Description,Category,Enhanced_Category,Sub_Category,Amount,Bank',
    ...rows.map((r) => [r.Date.slice(0, 10), r.Description, r.Category, r.Enhanced_Category, r.Sub_Category, r.Amount.toFixed(2), r.Bank].map(cell).join(','))].join('\n') + '\n'
