import { Hono } from 'hono'
import type { Context } from 'hono'
import type { Env } from './env'
import { isDay, refuse, repaymentStmts } from './shared'

export const trips = new Hono<{ Bindings: Env }>()

type Row = { id: string; date: string; exact: number; description: string; category: string | null; sub_category: string | null; cents: number; friend: number; trip_id: string | null; kind: string | null
  full_cents: number | null; shared: number; paid_by: string | null; repaid_cents: number }
// `exact`: only when the purchase day differs from the posted day. Some banks repeat the posted day as the purchase day, which says nothing about a late charge.
// Every expense a trip can hold, at the household's share. Not the `spending` view: a trip shows a prepaid charge whole (less its refund), not by month.
const expenses = async (db: D1Database) => (await db.prepare(`SELECT e.*, x.trip_id, x.kind FROM (
    SELECT t.id, COALESCE(t.transacted_on, t.date) AS date, t.transacted_on < t.date AS exact, t.description, t.enhanced_category AS category, t.sub_category,
        MAX(0, MIN(COALESCE(s.share_cents, t.amount_cents), t.amount_cents) - COALESCE(p.refund_cents, 0)) AS cents, 0 AS friend,
        MAX(0, t.amount_cents - COALESCE(p.refund_cents, 0)) AS full_cents, s.share_cents IS NOT NULL AS shared, NULL AS paid_by, (SELECT COALESCE(SUM(amount_cents), 0) FROM repayments WHERE transaction_id = t.id) AS repaid_cents
      FROM transactions t LEFT JOIN shares s ON s.transaction_id = t.id LEFT JOIN prepaid p ON p.transaction_id = t.id
     WHERE t.is_expense = 1 AND (COALESCE(s.share_cents, 1) > 0 OR t.id IN (SELECT transaction_id FROM trip_expenses)) -- on a trip, a bill paid wholly for others still counts in who owes whom
    UNION ALL SELECT id, date, 1, description, category, sub_category, amount_cents, 1,
        MAX(total_cents, amount_cents), 1, paid_by, (SELECT COALESCE(SUM(amount_cents), 0) FROM repayments WHERE friend_expense_id = friend_expenses.id) FROM friend_expenses
  ) e LEFT JOIN trip_expenses x ON x.transaction_id = e.id ORDER BY e.date DESC, e.id`).all<Row>()).results

trips.get('/api/trips', async (c) => {
  const [t, e, p] = await Promise.all([c.env.DB.prepare('SELECT id, name, start_date AS start, end_date AS "end", family, people FROM trips ORDER BY start_date DESC, name').all<{ id: string }>(), expenses(c.env.DB),
    c.env.DB.prepare('SELECT trip_id, incoming, payment_id, date, description, amount_cents FROM repayments WHERE trip_id IS NOT NULL ORDER BY date, id').all<{ trip_id: string; incoming: number; amount_cents: number }>()])
  return c.json({ trips: t.results.map((x) => ({ ...x, payments: p.results.filter((y) => y.trip_id === x.id).map(({ trip_id: _, incoming, amount_cents, ...y }) => ({ ...y, incoming: !!incoming, amount: amount_cents / 100 })) })),
    expenses: e.map(({ cents, exact, friend, shared, full_cents, repaid_cents, ...x }) => ({ ...x, amount: cents / 100, exact: !!exact, friend: !!friend, shared: !!shared, full: full_cents === null ? null : full_cents / 100, repaid: repaid_cents / 100 })) })
})

// { name, start, end, family?, people?, expenses: ids } -> { id }. The list replaces the trip's expenses; all or none. Those that stay keep the kind picked for them.
async function save(c: Context<{ Bindings: Env }>, id: string) {
  const db = c.env.DB, b = ((await c.req.json().catch(() => null)) ?? {}) as Record<string, unknown>
  const name = typeof b.name === 'string' ? b.name.trim().slice(0, 100) : ''
  if (!name) return c.json({ error: 'Give the trip a name.' }, 400)
  if (typeof b.start !== 'string' || typeof b.end !== 'string' || !isDay(b.start) || !isDay(b.end) || b.end < b.start) return c.json({ error: 'Enter a start date, and an end date on or after it.' }, 400)
  const family = b.family ?? null, people = b.people ?? null, count = (n: unknown): n is number => Number.isInteger(n) && (n as number) >= 1 && (n as number) <= 100
  if ((family === null) !== (people === null) || (family !== null && !(count(family) && count(people) && family <= people))) return c.json({ error: 'Enter how many went from your family, and how many in all.' }, 400)
  if (!Array.isArray(b.expenses) || b.expenses.length > 1000 || !b.expenses.every((x) => typeof x === 'string')) return c.json({ error: 'Choose up to 1000 expenses.' }, 400)
  const ids = [...new Set(b.expenses as string[])], known = new Map((await expenses(db)).map((e) => [e.id, e]))
  for (const x of ids) {
    const e = known.get(x)
    if (!e) return c.json({ error: 'An expense is no longer there. Reload and try again.' }, 404)
    if (e.trip_id && e.trip_id !== id) return c.json({ error: `${e.description} is already in another trip.` }, 409)
  }
  await db.batch([
    db.prepare('INSERT INTO trips(id, name, start_date, end_date, family, people) VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(id) DO UPDATE SET name = excluded.name, start_date = excluded.start_date, end_date = excluded.end_date, family = excluded.family, people = excluded.people').bind(id, name, b.start, b.end, family, people),
    db.prepare('DELETE FROM trip_expenses WHERE trip_id = ? AND transaction_id NOT IN (SELECT value FROM json_each(?))').bind(id, JSON.stringify(ids)),
    db.prepare('INSERT INTO trip_expenses(trip_id, transaction_id) SELECT ?, value FROM json_each(?) WHERE value NOT IN (SELECT transaction_id FROM trip_expenses WHERE trip_id = ?)').bind(id, JSON.stringify(ids), id),
  ])
  return c.json({ id })
}
trips.post('/api/trips', (c) => save(c, crypto.randomUUID()))
trips.put('/api/trips/:id', async (c) => {
  const id = c.req.param('id')
  return (await c.env.DB.prepare('SELECT 1 FROM trips WHERE id = ?').bind(id).first()) ? save(c, id) : c.json({ error: 'That trip is no longer there.' }, 404)
})
// { expense, kind } -> { ok }. What this expense was for, when the screen's own guess is wrong.
trips.put('/api/trips/:id/kind', async (c) => {
  const b = ((await c.req.json().catch(() => null)) ?? {}) as Record<string, unknown>
  if (typeof b.expense !== 'string' || typeof b.kind !== 'string' || !b.kind.trim() || b.kind.length > 40) return c.json({ error: 'Choose a type.' }, 400)
  const r = await c.env.DB.prepare('UPDATE trip_expenses SET kind = ? WHERE trip_id = ? AND transaction_id = ?').bind(b.kind.trim(), c.req.param('id'), b.expense).run()
  return r.meta.changes ? c.json({ ok: true }) : c.json({ error: 'That expense is no longer in this trip. Reload and try again.' }, 404)
})
// { incoming, outgoing } -> { ok }. Payments that settle the trip as a whole. Each list replaces what was there; both or neither.
trips.put('/api/trips/:id/payments', async (c) => {
  const id = c.req.param('id'), db = c.env.DB, b = ((await c.req.json().catch(() => null)) ?? {}) as Record<string, unknown>
  if (!(await db.prepare('SELECT 1 FROM trips WHERE id = ?').bind(id).first())) return c.json({ error: 'That trip is no longer there.' }, 404)
  try {
    await db.batch([...(await repaymentStmts(db, [{ owner: { trip_id: id, incoming: true }, list: b.incoming }])), ...(await repaymentStmts(db, [{ owner: { trip_id: id, incoming: false }, list: b.outgoing }]))])
    return c.json({ ok: true })
  } catch (e) { return refuse(c)(e) }
})
trips.delete('/api/trips/:id', async (c) => {
  await c.env.DB.prepare('DELETE FROM trips WHERE id = ?').bind(c.req.param('id')).run()
  return c.json({ ok: true })
})
