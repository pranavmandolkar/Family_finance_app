import { Hono } from 'hono'
import { chunked } from './banks'
import type { Env } from './env'
import { fetchPayload, SimpleFINError, type SfAccount } from './simplefin'

// Bills shared with other people: the household's own share of a transaction, and expenses a friend paid for. Reports read both through the
// `spending` view. The share alone decides what counts. Payments between friends are only a tally against a bill, because one can cover several bills or
// come weeks later.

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

const text = (v: unknown) => (typeof v === 'string' ? v.trim() : '')
const isDay = (d: string) => /^\d{4}-\d{2}-\d{2}$/.test(d) && !Number.isNaN(Date.parse(d)) && new Date(d).toISOString().slice(0, 10) === d
class Bad extends Error {}
const json = async (c: { req: { json: () => Promise<unknown> } }) => ((await c.req.json().catch(() => null)) ?? {}) as Record<string, unknown>

type Owner = { transaction_id: string } | { friend_expense_id: string }
/**
 * The statements that make `list` the bill's repayments. Each is { payment_id | null, date, description, amount }; a payment must go the right way
 * and cannot be used for more than it was, counting what other bills already took from it. Throws Bad.
 */
async function repaymentStmts(db: D1Database, list: unknown, owner: Owner): Promise<D1PreparedStatement[]> {
  if (!Array.isArray(list) || list.length > 50) throw new Bad('Up to 50 payments per bill.')
  const rows = list.map((x: Record<string, unknown> | null) => {
    const r = { payment: x?.payment_id == null ? null : text(x.payment_id), date: text(x?.date), description: text(x?.description).slice(0, 200), amount: cents(x?.amount) }
    if (!isDay(r.date) || !r.description || !r.amount) throw new Bad('Each payment needs a date, a description and an amount above zero.')
    return { ...r, amount: r.amount }
  })
  const incoming = 'transaction_id' in owner, [tx, friend] = incoming ? [owner.transaction_id, null] : [null, owner.friend_expense_id]
  const ids = rows.flatMap((r) => (r.payment === null ? [] : [r.payment]))
  if (new Set(ids).size !== ids.length) throw new Bad('The same payment is listed twice.')
  if (ids.length) {
    const { results } = await db.prepare(`SELECT p.id, p.amount_cents, (SELECT COALESCE(SUM(r.amount_cents), 0) FROM repayments r WHERE r.payment_id = p.id AND r.transaction_id IS NOT ? AND r.friend_expense_id IS NULL)
      + (SELECT COALESCE(SUM(r.amount_cents), 0) FROM repayments r WHERE r.payment_id = p.id AND r.friend_expense_id IS NOT ? AND r.transaction_id IS NULL) AS used FROM p2p_payments p WHERE p.id IN (${ids.map(() => '?').join(',')})`)
      .bind(tx, friend, ...ids).all<{ id: string; amount_cents: number; used: number }>()
    for (const r of rows) if (r.payment !== null) {
      const p = results.find((x) => x.id === r.payment)
      if (!p || p.amount_cents > 0 !== incoming) throw new Bad('A payment is no longer there. Reload and try again.')
      if (r.amount > Math.abs(p.amount_cents) - p.used) throw new Bad(`Only $${((Math.abs(p.amount_cents) - p.used) / 100).toFixed(2)} of "${r.description}" is left to use.`)
    }
  }
  const put = db.prepare('INSERT INTO repayments(transaction_id, friend_expense_id, payment_id, date, description, amount_cents) VALUES (?, ?, ?, ?, ?, ?)')
  return [
    incoming ? db.prepare('DELETE FROM repayments WHERE transaction_id = ?').bind(tx) : db.prepare('DELETE FROM repayments WHERE friend_expense_id = ?').bind(friend),
    ...rows.map((r) => put.bind(tx, friend, r.payment, r.date, r.description, r.amount)),
  ]
}

// Everything the Shared Expenses screen shows. `left` is the part of a payment no bill uses yet.
shared.get('/api/shared', async (c) => {
  const [p, b, f, r] = await c.env.DB.batch([
    c.env.DB.prepare('SELECT id, date, description, account, amount_cents, ABS(amount_cents) - (SELECT COALESCE(SUM(r.amount_cents), 0) FROM repayments r WHERE r.payment_id = p.id) AS left_cents FROM p2p_payments p ORDER BY date DESC, id'),
    c.env.DB.prepare('SELECT t.id, t.date, t.description, t.enhanced_category AS category, t.sub_category, t.amount_cents, s.share_cents FROM shares s JOIN transactions t ON t.id = s.transaction_id ORDER BY t.date DESC, t.id'),
    c.env.DB.prepare('SELECT id, date, description, category, sub_category, amount_cents FROM friend_expenses ORDER BY date DESC, rowid DESC'),
    c.env.DB.prepare('SELECT transaction_id, friend_expense_id, payment_id, date, description, amount_cents FROM repayments ORDER BY date, id'),
  ]) as unknown as { results: any[] }[]
  const paid = (k: 'transaction_id' | 'friend_expense_id', id: string) => r!.results.filter((x) => x[k] === id).map((x) => ({ payment_id: x.payment_id, date: x.date, description: x.description, amount: x.amount_cents / 100 }))
  return c.json({
    payments: p!.results.map(({ amount_cents, left_cents, ...x }) => ({ ...x, incoming: amount_cents > 0, amount: Math.abs(amount_cents) / 100, left: left_cents / 100 })),
    bills: b!.results.map(({ amount_cents, share_cents, ...x }) => ({ ...x, amount: amount_cents / 100, share: Math.min(share_cents, amount_cents) / 100, repayments: paid('transaction_id', x.id) })),
    friends: f!.results.map(({ amount_cents, ...x }) => ({ ...x, amount: amount_cents / 100, repayments: paid('friend_expense_id', x.id) })),
  })
})

const refuse = (c: { json: (b: unknown, s: 400) => Response }) => (e: unknown) => { if (e instanceof Bad) return c.json({ error: e.message }, 400); throw e }

// { id, share, repayments } -> { ok }. A bill the household paid: its share and what friends paid back, saved together. Replaces what was there.
shared.put('/api/shared/bill', async (c) => {
  const b = await json(c), db = c.env.DB, id = text(b.id), share = cents(b.share)
  if (share === null) return c.json({ error: 'Your share must be zero or more.' }, 400)
  const t = await db.prepare('SELECT amount_cents, is_expense FROM transactions WHERE id = ?').bind(id).first<{ amount_cents: number; is_expense: number }>()
  if (!t) return c.json({ error: 'That transaction is no longer there. Reload and try again.' }, 404)
  if (!t.is_expense) return c.json({ error: 'That transaction is not counted as spending, so it has no share to set.' }, 400)
  if (share > t.amount_cents) return c.json({ error: 'Your share cannot be more than the transaction.' }, 400)
  try {
    const pay = await repaymentStmts(db, b.repayments ?? [], { transaction_id: id })
    await db.batch([db.prepare('INSERT INTO shares(transaction_id, share_cents) VALUES (?, ?) ON CONFLICT(transaction_id) DO UPDATE SET share_cents = excluded.share_cents').bind(id, share), ...pay])
    return c.json({ ok: true })
  } catch (e) { return refuse(c)(e) }
})

// { date, description, amount, category, sub_category?, repayments? } -> { id }. `amount` is the household's part of something a friend paid for.
async function saveFriend(c: any, id: string) {
  const b = await json(c), db = c.env.DB as D1Database
  const date = text(b.date), description = text(b.description), category = text(b.category), amount = cents(b.amount)
  if (!isDay(date)) return c.json({ error: 'Choose the date it happened.' }, 400)
  if (!description || description.length > 200) return c.json({ error: 'Description must be 1 to 200 characters.' }, 400)
  if (!amount) return c.json({ error: 'Your share must be more than zero.' }, 400)
  if (!category || category.length > 100) return c.json({ error: 'Category is required.' }, 400)
  try {
    const pay = await repaymentStmts(db, b.repayments ?? [], { friend_expense_id: id })
    await db.batch([db.prepare(`INSERT INTO friend_expenses(id, date, description, amount_cents, category, sub_category) VALUES (?, ?, ?, ?, ?, ?)
      ON CONFLICT(id) DO UPDATE SET date = excluded.date, description = excluded.description, amount_cents = excluded.amount_cents, category = excluded.category, sub_category = excluded.sub_category`)
      .bind(id, date, description, amount, category, text(b.sub_category).slice(0, 100) || 'General'), ...pay])
    return c.json({ id }, c.req.method === 'POST' ? 201 : 200)
  } catch (e) { return refuse(c)(e) }
}
shared.post('/api/friend-expenses', (c) => saveFriend(c, crypto.randomUUID()))
shared.put('/api/friend-expenses/:id', async (c) => {
  const id = c.req.param('id')
  return (await c.env.DB.prepare('SELECT 1 FROM friend_expenses WHERE id = ?').bind(id).first()) ? saveFriend(c, id) : c.json({ error: 'not found' }, 404)
})

shared.delete('/api/friend-expenses/:id', async (c) => {
  const r = await c.env.DB.prepare('DELETE FROM friend_expenses WHERE id = ?').bind(c.req.param('id')).run()
  return r.meta.changes ? c.json({ ok: true }) : c.json({ error: 'not found' }, 404)
})

const P2P = /zelle|venmo|cash ?app/i
const DAY = 86_400_000
/**
 * Save the person-to-person lines of these accounts. A stored line keeps its id, since bills point at it: a line the bank sends again under a new id
 * (same account, description and amount, within 2 days) is recognised, one for one, and not added twice. Returns how many are new.
 */
export async function storePayments(db: D1Database, accounts: SfAccount[]): Promise<number> {
  const rows = accounts.flatMap((a) => (a.transactions ?? []).flatMap((t) => {
    const amount = Math.round(Number(t.amount) * 100), description = t.description ?? ''
    return t.id && t.posted && !t.pending && amount && P2P.test(description) ? [{ id: `${a.id}:${t.id}`, date: new Date(t.posted * 1000).toISOString().slice(0, 10), description, account: a.name ?? a.id ?? '', amount }] : []
  }))
  if (!rows.length) return 0
  const ids = new Set(rows.map((r) => r.id))
  const { results } = await db.prepare('SELECT id, date, description, account, amount_cents FROM p2p_payments').all<{ id: string; date: string; description: string; account: string; amount_cents: number }>()
  const have = new Set(results.map((s) => s.id)), old = results.filter((s) => !ids.has(s.id))
  const fresh = rows.filter((r) => {
    if (have.has(r.id)) return false
    const i = old.findIndex((s) => s.account === r.account && s.description === r.description && s.amount_cents === r.amount && Math.abs(Date.parse(s.date) - Date.parse(r.date)) <= 2 * DAY)
    if (i >= 0) old.splice(i, 1)
    return i < 0
  })
  if (fresh.length) await db.batch(fresh.map((r) => db.prepare('INSERT OR IGNORE INTO p2p_payments(id, date, description, account, amount_cents) VALUES (?, ?, ?, ?, ?)').bind(r.id, r.date, r.description, r.account, r.amount)))
  return fresh.length
}

// Look back as far as the bank feed goes (the sync itself reads 40 days). -> { added }
shared.post('/api/shared/payments/refresh', async (c) => {
  if (!c.env.SIMPLEFIN_ACCESS_URL) return c.json({ error: 'SimpleFIN is not linked, so add payments by hand.' }, 400)
  try {
    const { accounts = [] } = await fetchPayload(c.env.SIMPLEFIN_ACCESS_URL, new Date(), undefined, 89)
    const s = await c.env.DB.prepare("SELECT value FROM settings WHERE key = 'simplefin_accounts'").first<{ value: string }>()
    return c.json({ added: await storePayments(c.env.DB, transactionsOff(accounts, s ? JSON.parse(s.value) : {})) })
  } catch (e) {
    if (e instanceof SimpleFINError) return c.json({ error: e.message }, 502)
    throw e
  }
})
/** The accounts whose Transactions switch is off. The others' payments are already in `transactions`. */
export const transactionsOff = (accounts: SfAccount[], settings: Record<string, { transactions?: boolean }>) => accounts.filter((a) => a.id && settings[a.id]?.transactions === false)
