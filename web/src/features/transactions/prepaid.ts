import type { TxRow } from './compute'

export type Plan = NonNullable<TxRow['Prepaid']>

const iso = (d: Date) => d.toISOString().slice(0, 10)
/** The same day `n` months later, or that month's last day when it is shorter (Jan 31 -> Feb 28). */
export function addMonths(day: string, n: number): string {
  const [y, m, d] = day.split('-').map(Number) as [number, number, number]
  return iso(new Date(Date.UTC(y, m - 1 + n, Math.min(d, new Date(Date.UTC(y, m + n, 0)).getUTCDate()))))
}
/** The last day covered by `months` months from `start`. */
export const endAfter = (start: string, months: number) => iso(new Date(Date.parse(addMonths(start, months)) - 86_400_000))

/** The day each part counts: one for every month that begins while covered. The same rule as the `spending` view (api/migrations/0010_prepaid.sql). */
export function partDays(start: string, last: string): string[] {
  const out: string[] = []
  for (let n = 0; n < 120 && addMonths(start, n) <= last; n++) out.push(addMonths(start, n))
  return out
}
/** What the unused months are worth: the refund to expect when it stops on `last`. */
export const unusedPart = (cost: number, start: string, end: string, last: string) => Math.round(cost * 100 * (1 - partDays(start, last).length / partDays(start, end).length)) / 100

/** What a plan means today: the net cost, its months, and how much reports have counted so far. */
export function summary(cost: number, p: Plan, today: string) {
  const days = partDays(p.start, p.cancelled ?? p.end), net = Math.max(0, cost - p.refund), last = p.cancelled ?? p.end
  const done = days.filter((d) => d <= today).length
  return {
    months: days.length, net, monthly: net / days.length, counted: Math.floor((Math.round(net * 100) * done) / days.length) / 100, from: days[0]!, to: days.at(-1)!,
    status: p.cancelled ? `Cancelled, covered to ${last}` : today < p.start ? `Starts ${p.start}` : today > last ? 'Ended' : `Covered to ${last}`,
  }
}
