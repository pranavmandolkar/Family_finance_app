import { Hono } from 'hono'
import { chunked } from './banks'
import type { Env } from './env'

// Bills shared with other people: the household's own share of a transaction, and expenses a friend paid for. Reports read both through the
// `spending` view. Money coming back is never matched to a bill: friends settle a running balance, and incoming money is not spending anyway.

export const shared = new Hono<{ Bindings: Env }>()

const cents = (v: unknown) => (typeof v === 'number' && Number.isFinite(v) && v >= 0 && v < 1e9 ? Math.round(v * 100) : null)

// { ids, share } -> { updated }. `share` is in dollars; 0 = not spending (a settlement), null = back to the full amount. All rows or none.
shared.put('/api/shares', async (c) => {
  const b = (await c.req.json().catch(() => null)) as { ids?: unknown; share?: unknown } | null
  if (!b || !Array.isArray(b.ids) || !b.ids.length || b.ids.length > 500 || !b.ids.every((i) => typeof i === 'string' && i)) return c.json({ error: 'Choose 1 to 500 transactions.' }, 400)
  const ids = [...new Set(b.ids as string[])], db = c.env.DB
  if (b.share === null) {
    await db.batch(chunked(db, ids, (q) => `DELETE FROM shares WHERE transaction_id IN (${q})`))
    return c.json({ updated: ids.length })
  }
  const share = cents(b.share)
  if (share === null) return c.json({ error: 'Your share must be zero or more.' }, 400)
  const found = await db.batch<{ amount_cents: number; is_expense: number }>(chunked(db, ids, (q) => `SELECT amount_cents, is_expense FROM transactions WHERE id IN (${q})`))
  const rows = found.flatMap((r) => r.results)
  if (rows.length !== ids.length) return c.json({ error: 'A transaction is no longer there. Reload and try again.' }, 404)
  if (rows.some((r) => !r.is_expense)) return c.json({ error: 'Money coming in, refunds and card payments are not counted as spending, so they have no share to set.' }, 400)
  if (rows.some((r) => share > r.amount_cents)) return c.json({ error: 'Your share cannot be more than the transaction.' }, 400)
  const put = db.prepare('INSERT INTO shares(transaction_id, share_cents) VALUES (?, ?) ON CONFLICT(transaction_id) DO UPDATE SET share_cents = excluded.share_cents')
  await db.batch(ids.map((id) => put.bind(id, share)))
  return c.json({ updated: ids.length })
})

shared.get('/api/friend-expenses', async (c) => {
  const { results } = await c.env.DB.prepare('SELECT id, date, description, amount_cents, category, sub_category FROM friend_expenses ORDER BY date DESC, rowid DESC')
    .all<{ id: string; date: string; description: string; amount_cents: number; category: string; sub_category: string }>()
  return c.json(results.map(({ amount_cents, ...r }) => ({ ...r, amount: amount_cents / 100 })))
})

const text = (v: unknown) => (typeof v === 'string' ? v.trim() : '')
const isDay = (d: string) => /^\d{4}-\d{2}-\d{2}$/.test(d) && !Number.isNaN(Date.parse(d)) && new Date(d).toISOString().slice(0, 10) === d

// { date, description, amount, category, sub_category? } -> { id }
shared.post('/api/friend-expenses', async (c) => {
  const b = ((await c.req.json().catch(() => null)) ?? {}) as Record<string, unknown>
  const date = text(b.date), description = text(b.description), category = text(b.category), amount = cents(b.amount)
  if (!isDay(date)) return c.json({ error: 'Choose the date it happened.' }, 400)
  if (!description || description.length > 200) return c.json({ error: 'Description must be 1 to 200 characters.' }, 400)
  if (!amount) return c.json({ error: 'Your share must be more than zero.' }, 400)
  if (!category || category.length > 100) return c.json({ error: 'Category is required.' }, 400)
  const id = crypto.randomUUID()
  await c.env.DB.prepare('INSERT INTO friend_expenses(id, date, description, amount_cents, category, sub_category) VALUES (?, ?, ?, ?, ?, ?)')
    .bind(id, date, description, amount, category, text(b.sub_category).slice(0, 100) || 'General').run()
  return c.json({ id }, 201)
})

shared.delete('/api/friend-expenses/:id', async (c) => {
  const r = await c.env.DB.prepare('DELETE FROM friend_expenses WHERE id = ?').bind(c.req.param('id')).run()
  return r.meta.changes ? c.json({ ok: true }) : c.json({ error: 'not found' }, 404)
})
