import { Hono } from 'hono'
import type { Env } from './env'
import { fetchPayload, SimpleFINError, type SfAccount } from './simplefin'

// Income from the paychecks that land in synced accounts. A completed month uses a person's real deposits, but only when none looks missing;
// otherwise, and for the current month, the manual income entry stands.

export type Rule = { id: number; person: string; simplefin_account_id: string; pattern: string; shift_days: number }
export type Deposit = { rule_id: number; date: string; amount_cents: number }

const BACKFILL_DAYS = 89 // for a new rule; the bridge serves about 90 days
const LATE_DAYS = 4 // holidays and weekends move a payday this much
const DAY = 86_400_000
const plus = (d: string, n: number) => new Date(Date.parse(d) + n * DAY).toISOString().slice(0, 10)
const between = (a: string, b: string) => (Date.parse(b) - Date.parse(a)) / DAY

/** One rule's paydays (shifted, distinct, in order) and the usual days between them, or null with fewer than two. */
function paydays(rule: Rule, deposits: Deposit[]) {
  const days = [...new Set(deposits.filter((d) => d.rule_id === rule.id).map((d) => plus(d.date, rule.shift_days)))].sort()
  const gaps = days.slice(1).map((d, i) => between(days[i]!, d)).sort((a, b) => a - b)
  return { days, gap: gaps.length ? gaps[Math.floor(gaps.length / 2)]! : null }
}

/** True when no payday of the month looks missing: no hole wider than the usual gap, and no room for one before the first or after the last deposit known. */
function complete(rule: Rule, deposits: Deposit[], month: string): boolean {
  const { days, gap } = paydays(rule, deposits)
  const start = `${month}-01`, end = plus(`${plus(start, 31).slice(0, 7)}-01`, -1)
  const inside = days.filter((d) => d >= start && d <= end)
  if (gap === null || !inside.length) return false
  const before = days.filter((d) => d < start).at(-1), after = days.find((d) => d > end)
  const run = [...(before ? [before] : []), ...inside, ...(after ? [after] : [])]
  return run.every((d, i) => i === 0 || between(run[i - 1]!, d) <= gap + LATE_DAYS)
    && (before !== undefined || plus(inside[0]!, -gap) < start) && (after !== undefined || plus(inside.at(-1)!, gap) > end)
}

/** { person, month: 'YYYY-MM', amount } for each completed month where every one of the person's rules is complete. `persons`: those with a manual entry. */
export function actualIncome(rules: Rule[], deposits: Deposit[], persons: string[], today: string) {
  const out: { person: string; month: string; amount: number }[] = []
  for (const person of new Set(persons)) {
    const mine = rules.filter((r) => r.person === person)
    const byMonth = new Map<string, number>()
    for (const r of mine) for (const d of deposits) if (d.rule_id === r.id) {
      const m = plus(d.date, r.shift_days).slice(0, 7)
      byMonth.set(m, (byMonth.get(m) ?? 0) + d.amount_cents)
    }
    for (const [month, cents] of [...byMonth].sort()) if (month < today.slice(0, 7) && mine.every((r) => complete(r, deposits, month))) out.push({ person, month, amount: cents / 100 })
  }
  return out
}

/** What is wrong with a rule, in words, or null. */
export function problem(rule: Rule, deposits: Deposit[], persons: string[], today: string): string | null {
  if (!persons.includes(rule.person)) return `There is no manual income source for ${rule.person}, so these deposits are not counted.`
  const { days, gap } = paydays(rule, deposits)
  if (!days.length) return 'No matching deposit yet.'
  if (gap !== null && plus(days.at(-1)!, gap + LATE_DAYS) < today) return `A paycheck was expected around ${plus(days.at(-1)!, gap)} but none matched. If the deposit's description changed, delete this rule and add a new one.`
  return null
}

export async function loadIncome(db: D1Database) {
  const [rules, deposits, persons] = await db.batch([
    db.prepare('SELECT id, person, simplefin_account_id, pattern, shift_days FROM income_rules ORDER BY id'),
    db.prepare('SELECT rule_id, date, description, amount_cents FROM income_deposits ORDER BY date DESC, id'),
    db.prepare("SELECT DISTINCT person FROM recurring_items WHERE kind = 'income' AND person IS NOT NULL"),
  ])
  return { rules: rules!.results as Rule[], deposits: deposits!.results as (Deposit & { description: string })[], persons: (persons!.results as { person: string }[]).map((p) => p.person) }
}

/** The deposits in a payload that a rule claims. The first rule that matches wins, so no deposit counts twice. */
export function matchDeposits(rules: Rule[], accounts: SfAccount[]) {
  return accounts.flatMap((a) => (a.transactions ?? []).flatMap((t) => {
    const cents = Math.round(Number(t.amount) * 100)
    if (!(cents > 0) || !t.id || !t.posted || t.pending) return []
    const description = t.description ?? ''
    const rule = rules.find((r) => r.simplefin_account_id === a.id && description.toLowerCase().includes(r.pattern.toLowerCase()))
    return rule ? [{ id: `${a.id}:${t.id}`, rule_id: rule.id, date: new Date(t.posted * 1000).toISOString().slice(0, 10), description, amount_cents: cents }] : []
  }))
}

/** Deletes come first: some banks reissue a transaction's id, so a stored copy (same rule and amount, within 2 days) gives way to the incoming one. */
export function storeDeposits(db: D1Database, found: ReturnType<typeof matchDeposits>): D1PreparedStatement[] {
  return [
    ...found.map((d) => db.prepare('DELETE FROM income_deposits WHERE rule_id = ? AND amount_cents = ? AND ABS(julianday(date) - julianday(?)) <= 2').bind(d.rule_id, d.amount_cents, d.date)),
    ...found.map((d) => db.prepare('INSERT OR REPLACE INTO income_deposits(id, rule_id, date, description, amount_cents) VALUES (?, ?, ?, ?, ?)').bind(d.id, d.rule_id, d.date, d.description, d.amount_cents)),
  ]
}

export const income = new Hono<{ Bindings: Env }>()

income.get('/api/income-rules', async (c) => {
  const { rules, deposits, persons } = await loadIncome(c.env.DB)
  const today = new Date().toISOString().slice(0, 10)
  return c.json(rules.map((r) => ({
    ...r, problem: problem(r, deposits, persons, today),
    deposits: deposits.filter((d) => d.rule_id === r.id).map((d) => ({ date: d.date, description: d.description, amount: d.amount_cents / 100 })),
  })))
})

// { person, simplefin_account_id, pattern, shift_days } -> { id, matched }. Reads the bank feed first and saves nothing unless a deposit matches, so a typo cannot be saved.
income.post('/api/income-rules', async (c) => {
  const b = (await c.req.json().catch(() => null)) as Record<string, unknown> | null
  const pattern = typeof b?.pattern === 'string' ? b.pattern.trim() : ''
  const { person, simplefin_account_id: account, shift_days: shift = 0 } = b ?? {}
  if (pattern.length < 3 || pattern.length > 200) return c.json({ error: 'Description text must be 3 to 200 characters.' }, 400)
  if (typeof shift !== 'number' || !Number.isInteger(shift) || shift < 0 || shift > 7) return c.json({ error: 'Days before payday must be a whole number from 0 to 7.' }, 400)
  if (typeof account !== 'string' || !account) return c.json({ error: 'Choose an account.' }, 400)
  const db = c.env.DB
  const { rules, persons } = await loadIncome(db)
  if (typeof person !== 'string' || !persons.includes(person)) return c.json({ error: 'Choose a person who has a manual income source. It is the fallback for months without deposits.' }, 400)
  if (!c.env.SIMPLEFIN_ACCESS_URL) return c.json({ error: 'SimpleFIN is not linked.' }, 400)

  let accounts: SfAccount[]
  try { accounts = (await fetchPayload(c.env.SIMPLEFIN_ACCESS_URL, new Date(), undefined, BACKFILL_DAYS, account)).accounts ?? [] } catch (e) {
    if (e instanceof SimpleFINError) return c.json({ error: e.message }, 502)
    throw e
  }
  const draft: Rule = { id: 0, person, simplefin_account_id: account, pattern, shift_days: shift }
  if (!matchDeposits([...rules, draft], accounts).some((d) => d.rule_id === 0)) return c.json({ error: `No deposit in that account in the last ${BACKFILL_DAYS} days contains "${pattern}", or another rule already counts it.` }, 400)
  const row = await db.prepare('INSERT INTO income_rules(person, simplefin_account_id, pattern, shift_days) VALUES (?, ?, ?, ?)').bind(person, account, pattern, shift).run()
  const id = Number(row.meta.last_row_id)
  const found = matchDeposits([...rules, { ...draft, id }], accounts).filter((d) => d.rule_id === id)
  await db.batch(storeDeposits(db, found))
  return c.json({ id, matched: found.length }, 201)
})

income.delete('/api/income-rules/:id', async (c) => {
  const [, r] = await c.env.DB.batch([
    c.env.DB.prepare('DELETE FROM income_deposits WHERE rule_id = ?').bind(c.req.param('id')),
    c.env.DB.prepare('DELETE FROM income_rules WHERE id = ?').bind(c.req.param('id')),
  ])
  return r!.meta.changes ? c.json({ ok: true }) : c.json({ error: 'not found' }, 404)
})
