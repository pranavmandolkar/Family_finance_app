// What GET /api/shared returns, and the small sums the Shared Expenses screen shows.
export type Payment = { id: string; date: string; description: string; account: string; household: boolean; incoming: boolean; amount: number; left: number }
export type Repay = { payment_id: string | null; date: string; description: string; amount: number }
export type Bill = { id: string; date: string; description: string; category: string | null; sub_category: string | null; amount: number; share: number; repayments: Repay[]; trip?: string | null }
export type Friend = { id: string; date: string; description: string; category: string; sub_category: string; amount: number; total: number | null; paid_by: string | null; repayments: Repay[]; trip?: string | null } // trip = the group trip it is settled with
export type SharedData = { payments: Payment[]; bills: Bill[]; friends: Friend[] }

const round = (n: number) => Math.round(n * 100) / 100
export const paid = (list: { amount: number | string }[]) => round(list.reduce((t, r) => t + (Number(r.amount) || 0), 0))
/** What is still to be paid back: positive = open, zero = settled, negative = paid too much. */
export const open = (owed: number, list: { amount: number | string }[]) => round(owed - paid(list))
type Amount = { amount: number | string }
type Pick = { id: string; date: string; amount: number; typed: string | null }
/**
 * Each bill's share as text. Typed wins; then the bill divided by `people`; then the payments: what the typed bills don't need is taken off the rest in
 * proportion to their size, so no category is wiped out while another stays whole. '' = nothing to go on yet.
 */
export function shares(bills: Pick[], list: Amount[], people: number): string[] {
  const c = (n: number) => Math.round(n * 100), money = (n: number) => (n / 100).toFixed(2)
  if (people >= 1) return bills.map((b) => b.typed ?? money(Math.round(c(b.amount) / people)))
  const rest = bills.filter((b) => b.typed === null).reduce((t, b) => t + c(b.amount), 0)
  const got = c(paid(list)) - bills.reduce((t, b) => t + (b.typed === null ? 0 : c(b.amount) - c(Number(b.typed) || 0)), 0)
  if (got <= 0) return bills.map((b) => b.typed ?? '')
  let sum = 0, off = 0 // running totals, so the rounded parts add up to the cent
  return bills.map((b) => {
    if (b.typed !== null) return b.typed
    sum += c(b.amount)
    const upTo = Math.round((Math.min(got, rest) * sum) / rest), part = upTo - off
    off = upTo
    return money(c(b.amount) - part)
  })
}

/** Spreads the payments over the bills, oldest first, up to what friends owe on each. A found payment's extra stays unused; a manual entry's stays on the last bill. */
export function allocate(bills: { id: string; date: string; owed: number }[], list: Repay[]): Map<string, Repay[]> {
  const order = [...bills].sort((a, b) => (a.date < b.date ? -1 : a.date > b.date ? 1 : 0)), out = new Map(order.map((b) => [b.id, [] as Repay[]]))
  const room = new Map(order.map((b) => [b.id, b.owed]))
  for (const r of list) {
    let left = r.amount
    for (const b of order) {
      const take = round(Math.min(left, room.get(b.id)!))
      if (take <= 0) continue
      out.get(b.id)!.push({ ...r, amount: take }); room.set(b.id, round(room.get(b.id)! - take)); left = round(left - take)
    }
    if (left > 0 && r.payment_id === null && order.length) {
      const last = out.get(order.at(-1)!.id)!, i = last.findIndex((x) => x.date === r.date && x.description === r.description && x.payment_id === null)
      if (i >= 0) last[i] = { ...last[i]!, amount: round(last[i]!.amount + left) }; else last.push({ ...r, amount: left })
    }
  }
  return out
}

/** Add (sign 1) or take away (-1) a saved bill's payments when it joins or leaves the group; parts of one payment become one line. */
export function mergeLines<T extends { payment_id: string | null; date: string; description: string; amount: string }>(list: T[], saved: Repay[], sign: 1 | -1): T[] {
  const same = (a: T, b: Repay) => (b.payment_id === null ? a.payment_id === null && a.date === b.date && a.description === b.description : a.payment_id === b.payment_id)
  return saved.reduce((l, r) => (l.some((x) => same(x, r)) ? l.map((x) => (same(x, r) ? { ...x, amount: String(round(Number(x.amount) + sign * r.amount)) } : x)).filter((x) => sign === 1 || Number(x.amount) > 0)
    : sign === 1 ? [...l, { ...r, amount: String(r.amount) } as unknown as T] : l), list)
}

/** Every word typed must be in the row: its text, its date or its amount. */
export function matches(query: string, r: { date: string; description: string; amount: number; category?: string | null; sub_category?: string | null }) {
  const text = `${r.date} ${r.description} ${r.amount.toFixed(2)} ${r.category ?? ''} ${r.sub_category ?? ''}`.toLowerCase()
  return query.toLowerCase().replace(/[$,]/g, '').split(/\s+/).every((w) => text.includes(w))
}

// Styles used by the Shared and Prepaid screens.
export const input = 'mt-1 block min-h-11 w-full rounded-lg border border-input bg-card px-3'
export const primary = 'min-h-11 rounded-lg bg-primary px-4 text-sm font-semibold text-primary-foreground hover:bg-primary-press disabled:opacity-50'
export const button = 'inline-flex min-h-11 items-center gap-1.5 rounded-lg border border-input bg-card px-3 text-sm font-semibold hover:bg-primary-soft disabled:opacity-50'
