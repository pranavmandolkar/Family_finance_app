import type { Repay } from '../transactions/shared'

export type Trip = {
  id: string; name: string; start: string; end: string
  family: number | null; people: number | null // who went, the household and everyone; null = not a group trip
  payments: (Repay & { incoming: boolean })[] // what settled the trip as a whole
}
export type TripExpense = {
  id: string; date: string; description: string; category: string | null; sub_category: string | null; amount: number; friend: boolean; trip_id: string | null
  kind: string | null // what it was for, if picked by hand (see kinds.ts)
  full: number | null; shared: boolean; paid_by: string | null; repaid: number // the whole bill (null = not known), whether it was split, and what was paid back on it alone
  exact: boolean // the bank said when it happened; otherwise `date` is the day it posted
}
export type TripData = { trips: Trip[]; expenses: TripExpense[] }

export const LATE_DAYS = 3 // a card charge can post this long after the purchase
const DAY = 86_400_000

/** Charged on the trip's dates, or posted just after when only the posted day is known. */
export const during = (e: TripExpense, start: string, end: string) =>
  e.date >= start && e.date <= (e.exact ? end : new Date(Date.parse(end) + LATE_DAYS * DAY).toISOString().slice(0, 10))

export const EARLY_DAYS = 180
/** Travel paid for in the months before the trip: flights and stays, whatever the vendor calls itself ("AIRBNB * HM..."). */
export const bookedEarlier = (e: TripExpense, start: string) =>
  e.category?.toLowerCase() === 'travel' && e.date < start && e.date >= new Date(Date.parse(start) - EARLY_DAYS * DAY).toISOString().slice(0, 10)

/** `by` names the group an expense counts under. */
export function totals(list: TripExpense[], start: string, end: string, by: (e: TripExpense) => string) {
  const cents = (n: number) => Math.round(n * 100), sums = new Map<string, number>()
  for (const e of list) sums.set(by(e), (sums.get(by(e)) ?? 0) + cents(e.amount))
  const total = [...sums.values()].reduce((a, b) => a + b, 0), days = Math.round((Date.parse(end) - Date.parse(start)) / DAY) + 1
  return {
    total: total / 100, days, perDay: total / 100 / days,
    groups: [...sums].map(([name, c]) => ({ name, amount: c / 100, share: total ? (c / total) * 100 : 0 })).sort((a, b) => b.amount - a.amount || (a.name < b.name ? -1 : 1)),
  }
}
