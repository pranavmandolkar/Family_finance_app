import { Hono } from 'hono'
import type { Env } from './env'
import { findPairs, type Tx } from './importer/duplicates'

export const transactions = new Hono<{ Bindings: Env }>()

// Every transaction, with its row id (what a delete names), including returns, credits and transfers (the Transaction Details screen shows them all; the other screens read
// /api/transactions, which is expenses only). Order is the app's: by date, ties in the order they were added.
transactions.get('/api/transaction-details', async (c) => {
  const { results } = await c.env.DB.prepare(
    'SELECT t.id, date, description, category, enhanced_category, sub_category, amount_cents, bank, share_cents, start_date, end_date, cancelled_on, refund_cents FROM transactions t LEFT JOIN shares s ON s.transaction_id = t.id LEFT JOIN prepaid p ON p.transaction_id = t.id ORDER BY date, t.rowid',
  ).all<{ id: string; date: string; description: string; category: string | null; enhanced_category: string | null; sub_category: string | null; amount_cents: number; bank: string | null; share_cents: number | null; start_date: string | null; end_date: string | null; cancelled_on: string | null; refund_cents: number | null }>()
  return c.json(results.map((r) => ({
    id: r.id, Date: r.date, Description: r.description, Category: r.category, Enhanced_Category: r.enhanced_category,
    Sub_Category: r.sub_category, Amount: r.amount_cents / 100, Bank: r.bank, Share: r.share_cents === null ? null : r.share_cents / 100,
    Prepaid: r.start_date === null ? null : { start: r.start_date, end: r.end_date, cancelled: r.cancelled_on, refund: r.refund_cents! / 100 },
  })))
})

// Possible duplicates: pairs with the same description and size of amount within `window` days (1-14, default 2). Nothing is changed here.
transactions.get('/api/duplicates', async (c) => {
  const window = c.req.query('window') === undefined ? 2 : Number(c.req.query('window'))
  if (!Number.isInteger(window) || window < 1 || window > 14) return c.json({ error: 'Window must be a whole number of days from 1 to 14.' }, 400)
  const { results } = await c.env.DB.prepare('SELECT id, date, description, amount_cents, bank, account FROM transactions ORDER BY date, rowid')
    .all<{ id: string; date: string; description: string; amount_cents: number; bank: string | null; account: string | null }>()
  const row = (t: Tx) => ({ id: t.id, date: t.date, description: t.description, amount: t.amountCents / 100, bank: t.bank, account: t.account })
  return c.json(findPairs(results.map((r) => ({ id: r.id, date: r.date, description: r.description, amountCents: r.amount_cents, bank: r.bank, account: r.account })), window)
    .map(([a, b]) => ({ a: row(a), b: row(b) })))
})

// Delete exactly these rows by id ({ ids: string[] }). Unlike the app (first row matching date/description/amount/bank/account), the id picks
// the very row you saw, so two identical rows can be told apart. Unknown ids are ignored; the reply says how many were deleted.
transactions.post('/api/transactions/delete', async (c) => {
  const b = (await c.req.json().catch(() => null)) as { ids?: unknown } | null
  if (!b || !Array.isArray(b.ids) || b.ids.length > 500 || !b.ids.every((i) => typeof i === 'string' && i)) return c.json({ error: 'ids must be a list of up to 500 row ids.' }, 400)
  const ids = b.ids as string[]
  const stmts = []
  for (let i = 0; i < ids.length; i += 90) { // D1 allows 100 bound values per statement
    const chunk = ids.slice(i, i + 90)
    stmts.push(c.env.DB.prepare(`DELETE FROM transactions WHERE id IN (${chunk.map(() => '?').join(',')})`).bind(...chunk))
  }
  const res = stmts.length ? await c.env.DB.batch(stmts) : []
  return c.json({ deleted: res.reduce((n, r) => n + (r.meta?.changes ?? 0), 0) })
})
