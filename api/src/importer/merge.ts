import type { Categorized } from './categorize'
import type { Incoming } from './loaders'

// Port of merge_transactions_into_all (Expense_app.py): what to add and what to delete when a new batch of rows arrives, for a manual
// upload or a SimpleFIN sync. Pure: the caller reads the stored rows, applies the result in one transaction and gives new rows their ids.
// Verified against the importer_merge_* sections of golden/expected.json by merge.test.ts.

export type Stored = { id: string; date: string; description: string | null; amountCents: number; bank: string; account: string; simplefinId: string }
/** `account`, `simplefinId` and `transactedOn` are only set by SimpleFIN syncs. */
export type Batch = Incoming & { account?: string; simplefinId?: string; transactedOn?: string | null }
export type Added = Batch & Categorized & { account: string; simplefinId: string }

const cents = (n: number) => Math.round(n * 100)
const day = (d: string) => Date.parse(`${d}T00:00:00Z`) / 86_400_000

/** Rule 2 below: the same charge under a new id. */
export const replaces = (r: Added, s: Stored) => r.account !== '' && s.account === r.account && s.description !== null && s.description === r.description
  && s.amountCents === cents(r.amount) && Math.abs(day(s.date) - day(r.date)) <= 2

/**
 * `aliases` maps an old bank label to the one to keep ("Venture X" -> "Capital One"). `categorize` is categorizer(rules, mappings).
 * 1. A stored row whose SimpleFIN id comes back is replaced (a pending charge posting, a fixed sign).
 * 2. A stored row of the same account with the same description, the same amount and a date within 2 days of an incoming one is replaced
 *    (some banks reissue the id when a charge posts). Only for incoming rows that have an account.
 * 3. An incoming row identical (date, description, amount, bank, account) to a stored one of this bank on a date in the batch is dropped.
 *    Two identical rows inside the batch are both kept: a real same-day repeat.
 * Amounts are compared as whole cents; the app compared floats within 0.01, which is the same except at float noise.
 */
export function merge(
  stored: Stored[], batch: Batch[], bankName: string | null, aliases: Record<string, string>,
  categorize: (description: string | null, bankCategory: string | null) => Categorized,
): { add: Added[]; remove: string[] } {
  const bankOf = (b: string) => aliases[b] ?? b
  const rows: Added[] = batch.map((r) => ({ ...r, bank: bankOf(r.bank), account: r.account ?? '', simplefinId: r.simplefinId ?? '', ...categorize(r.description, r.category) }))
  const target = bankName === null ? null : bankOf(bankName)

  let kept = stored
  const ids = new Set(rows.map((r) => r.simplefinId).filter(Boolean))
  if (ids.size) kept = kept.filter((s) => !ids.has(s.simplefinId))
  for (const r of rows) {
    kept = kept.filter((s) => !replaces(r, s))
  }

  const dates = new Set(rows.map((r) => r.date))
  const key = (date: string, d: string | null, c: number, bank: string, account: string) => JSON.stringify([date, d, c, bank, account])
  const have = new Set(target === null ? [] : kept.filter((s) => s.bank === target && dates.has(s.date)).map((s) => key(s.date, s.description, s.amountCents, s.bank, s.account)))
  const add = rows.filter((r) => !have.has(key(r.date, r.description, cents(r.amount), r.bank, r.account)))

  const keptIds = new Set(kept.map((s) => s.id))
  return { add, remove: stored.filter((s) => !keptIds.has(s.id)).map((s) => s.id) }
}
