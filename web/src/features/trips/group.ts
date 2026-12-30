import type { Kind } from './kinds'
import type { Trip, TripExpense } from './trips'

const c = (n: number) => Math.round(n * 100)
/** The household's part of a bill split evenly over everyone on the trip. */
export const evenShare = (full: number, family: number, people: number) => Math.round((c(full) * family) / people) / 100

/** The whole group's side of a trip. Only bills marked for the group count here; the household's own purchases are nobody else's business. */
export function groupSums(trip: Trip, list: TripExpense[]) {
  let full = 0, balance = 0, unknown = 0
  for (const e of list) {
    if (e.friend) { balance -= c(e.amount) - c(e.repaid); if (e.full === null) unknown++; else full += c(e.full) }
    else if (e.shared) { balance += c(e.full ?? e.amount) - c(e.amount) - c(e.repaid); full += c(e.full ?? e.amount) }
  }
  for (const p of trip.payments) balance += p.incoming ? -c(p.amount) : c(p.amount)
  return { full: full / 100, unknown, balance: balance / 100 } // balance above zero: friends owe the household
}

/** The category reports use for a bill a friend paid, from its type. The names are the ones the vendor rules already use. */
export const CATEGORY_FOR: Record<Kind, [category: string, sub: string]> = {
  Accommodation: ['Travel', 'Accommodations'], Flights: ['Travel', 'Airfare'], 'Car rental': ['Travel', 'Car'], 'Gas & charging': ['Transportation', 'Gas/Automotive'], 'Local transport': ['Transportation', 'Rideshare'],
  'Food & drinks': ['Dining', 'Restaurant'], Groceries: ['Shopping', 'Grocery'], Activities: ['Entertainment', 'Recreational'], Shopping: ['Shopping', 'General'], Other: ['Other', 'General'],
}

/** What each person paid up front for the group's bills, biggest first. Bills with no full amount are left out. */
export function payers(list: TripExpense[]): { name: string; total: number }[] {
  const by = new Map<string, number>()
  for (const e of list) if (e.shared && e.full !== null) { const n = paidBy(e); by.set(n, (by.get(n) ?? 0) + c(e.full)) }
  return [...by].map(([name, t]) => ({ name, total: t / 100 })).sort((a, b) => b.total - a.total || (a.name < b.name ? -1 : 1))
}
export const paidBy = (e: TripExpense) => (e.friend ? e.paid_by ?? 'A friend' : 'You')
export const friendNames = (list: TripExpense[]) => [...new Set(list.flatMap((e) => e.paid_by ?? []))].sort()
