// What GET /api/shared returns, and the small sums the Shared Expenses screen shows.
export type Payment = { id: string; date: string; description: string; account: string; incoming: boolean; amount: number; left: number }
export type Repay = { payment_id: string | null; date: string; description: string; amount: number }
export type Bill = { id: string; date: string; description: string; category: string | null; sub_category: string | null; amount: number; share: number; repayments: Repay[] }
export type Friend = { id: string; date: string; description: string; category: string; sub_category: string; amount: number; repayments: Repay[] }
export type SharedData = { payments: Payment[]; bills: Bill[]; friends: Friend[] }

const round = (n: number) => Math.round(n * 100) / 100
export const paid = (list: { amount: number | string }[]) => round(list.reduce((t, r) => t + (Number(r.amount) || 0), 0))
/** What is still to be paid back: positive = open, zero = settled, negative = paid too much. */
export const open = (owed: number, list: { amount: number | string }[]) => round(owed - paid(list))
/** The share to suggest while none is typed: what is left of the bill after the payments received. */
export const suggestedShare = (bill: number, list: { amount: number | string }[]) => (paid(list) > 0 ? Math.max(0, round(bill - paid(list))).toFixed(2) : '')

/** Every word typed must be in the row: its text, its date or its amount. */
export function matches(query: string, r: { date: string; description: string; amount: number }) {
  const text = `${r.date} ${r.description} ${r.amount.toFixed(2)}`.toLowerCase()
  return query.toLowerCase().replace(/[$,]/g, '').split(/\s+/).every((w) => text.includes(w))
}
