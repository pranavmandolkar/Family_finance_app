import { Hono } from 'hono'
import type { Context } from 'hono'
import { chunked } from './banks'
import type { Env } from './env'
import { isDay } from './shared'

export const trips = new Hono<{ Bindings: Env }>()

type Row = { id: string; date: string; exact: number; description: string; category: string | null; sub_category: string | null; cents: number; friend: number; trip_id: string | null }
// Every expense a trip can hold, at the household's share. Not the `spending` view: a trip shows a prepaid charge whole (less its refund), not by month.
const expenses = async (db: D1Database) => (await db.prepare(`SELECT e.*, x.trip_id FROM (
    SELECT t.id, COALESCE(t.transacted_on, t.date) AS date, t.transacted_on IS NOT NULL AS exact, t.description, t.enhanced_category AS category, t.sub_category,
        MAX(0, MIN(COALESCE(s.share_cents, t.amount_cents), t.amount_cents) - COALESCE(p.refund_cents, 0)) AS cents, 0 AS friend
      FROM transactions t LEFT JOIN shares s ON s.transaction_id = t.id LEFT JOIN prepaid p ON p.transaction_id = t.id
     WHERE t.is_expense = 1 AND COALESCE(s.share_cents, 1) > 0
    UNION ALL SELECT id, date, 1, description, category, sub_category, amount_cents, 1 FROM friend_expenses
  ) e LEFT JOIN trip_expenses x ON x.transaction_id = e.id ORDER BY e.date DESC, e.id`).all<Row>()).results

trips.get('/api/trips', async (c) => {
  const [t, e] = await Promise.all([c.env.DB.prepare('SELECT id, name, start_date AS start, end_date AS "end" FROM trips ORDER BY start_date DESC, name').all(), expenses(c.env.DB)])
  return c.json({ trips: t.results, expenses: e.map(({ cents, exact, friend, ...x }) => ({ ...x, amount: cents / 100, exact: !!exact, friend: !!friend })) })
})

// { name, start, end, expenses: ids } -> { id }. The list replaces the trip's expenses; all or none.
async function save(c: Context<{ Bindings: Env }>, id: string) {
  const db = c.env.DB, b = ((await c.req.json().catch(() => null)) ?? {}) as Record<string, unknown>
  const name = typeof b.name === 'string' ? b.name.trim().slice(0, 100) : ''
  if (!name) return c.json({ error: 'Give the trip a name.' }, 400)
  if (typeof b.start !== 'string' || typeof b.end !== 'string' || !isDay(b.start) || !isDay(b.end) || b.end < b.start) return c.json({ error: 'Enter a start date, and an end date on or after it.' }, 400)
  if (!Array.isArray(b.expenses) || b.expenses.length > 1000 || !b.expenses.every((x) => typeof x === 'string')) return c.json({ error: 'Choose up to 1000 expenses.' }, 400)
  const ids = [...new Set(b.expenses as string[])], known = new Map((await expenses(db)).map((e) => [e.id, e]))
  for (const x of ids) {
    const e = known.get(x)
    if (!e) return c.json({ error: 'An expense is no longer there. Reload and try again.' }, 404)
    if (e.trip_id && e.trip_id !== id) return c.json({ error: `${e.description} is already in another trip.` }, 409)
  }
  await db.batch([
    db.prepare('INSERT INTO trips(id, name, start_date, end_date) VALUES (?, ?, ?, ?) ON CONFLICT(id) DO UPDATE SET name = excluded.name, start_date = excluded.start_date, end_date = excluded.end_date').bind(id, name, b.start, b.end),
    db.prepare('DELETE FROM trip_expenses WHERE trip_id = ?').bind(id),
    ...chunked(db, ids, (q) => `INSERT INTO trip_expenses(trip_id, transaction_id) SELECT ?, value FROM json_each(json_array(${q}))`, id),
  ])
  return c.json({ id })
}
trips.post('/api/trips', (c) => save(c, crypto.randomUUID()))
trips.put('/api/trips/:id', async (c) => {
  const id = c.req.param('id')
  return (await c.env.DB.prepare('SELECT 1 FROM trips WHERE id = ?').bind(id).first()) ? save(c, id) : c.json({ error: 'That trip is no longer there.' }, 404)
})
trips.delete('/api/trips/:id', async (c) => {
  await c.env.DB.prepare('DELETE FROM trips WHERE id = ?').bind(c.req.param('id')).run()
  return c.json({ ok: true })
})
