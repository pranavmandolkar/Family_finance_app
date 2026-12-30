import { Hono } from 'hono'
import { chunked } from './banks'
import type { Env } from './env'
import { fetchPayload, SimpleFINError, type SfAccount } from './simplefin'

// Bills shared with other people: the household's own share of a transaction, and expenses a friend paid for. Reports read both through the
// `spending` view. The share alone decides what counts. Payments between friends are only a tally against a bill, because one can cover several bills or
// come weeks later.

export const shared = new Hono<{ Bindings: Env }>()

export const cents = (v: unknown) => (typeof v === 'number' && Number.isFinite(v) && v >= 0 && v < 1e9 ? Math.round(v * 100) : null)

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
export const isDay = (d: string) => /^\d{4}-\d{2}-\d{2}$/.test(d) && !Number.isNaN(Date.parse(d)) && new Date(d).toISOString().slice(0, 10) === d
export class Bad extends Error {}
const json = async (c: { req: { json: () => Promise<unknown> } }) => ((await c.req.json().catch(() => null)) ?? {}) as Record<string, unknown>

type Owner = { transaction_id: string } | { friend_expense_id: string } | { trip_id: string; incoming: boolean } // a trip settles both ways
const ownerId = (o: Owner) => ('transaction_id' in o ? o.transaction_id : 'trip_id' in o ? o.trip_id : o.friend_expense_id)
/**
 * The statements that make each `list` its bill's repayments. A line is { payment_id | null, date, description, amount }; a payment must go the right
 * way and cannot be used for more than it was, over these bills together and any others that already took from it. Throws Bad. All owners are one kind.
 */
export async function repaymentStmts(db: D1Database, bills: { owner: Owner; list: unknown }[]): Promise<D1PreparedStatement[]> {
  const parsed = bills.map(({ owner, list }) => {
    if (!Array.isArray(list) || list.length > 50) throw new Bad('Up to 50 payments per bill.')
    const rows = list.map((x: Record<string, unknown> | null) => {
      const r = { payment: x?.payment_id == null ? null : text(x.payment_id), date: text(x?.date), description: text(x?.description).slice(0, 200), amount: cents(x?.amount) }
      if (!isDay(r.date) || !r.description || !r.amount) throw new Bad('Each payment needs a date, a description and an amount above zero.')
      return { ...r, amount: r.amount }
    })
    const ids = rows.flatMap((r) => r.payment ?? [])
    if (new Set(ids).size !== ids.length) throw new Bad('The same payment is listed twice.')
    return { owner, rows }
  })
  const first = bills[0]!.owner, trip = 'trip_id' in first, incoming = 'trip_id' in first ? first.incoming : 'transaction_id' in first
  const want = new Map<string, { amount: number; description: string }>()
  for (const r of parsed.flatMap((b) => b.rows)) if (r.payment !== null) want.set(r.payment, { amount: (want.get(r.payment)?.amount ?? 0) + r.amount, description: r.description })
  if (want.size > 50) throw new Bad('Up to 50 payments at a time.')
  if (want.size) {
    const q = (n: number) => Array(n).fill('?').join(',')
    const { results } = await db.prepare(`SELECT p.id, p.amount_cents, (SELECT COALESCE(SUM(r.amount_cents), 0) FROM repayments r WHERE r.payment_id = p.id AND COALESCE(r.transaction_id, r.friend_expense_id, r.trip_id) NOT IN (${q(bills.length)})) AS used
      FROM p2p_payments p WHERE p.id IN (${q(want.size)})`).bind(...bills.map((b) => ownerId(b.owner)), ...want.keys()).all<{ id: string; amount_cents: number; used: number }>()
    for (const [id, w] of want) {
      const p = results.find((x) => x.id === id)
      if (!p || p.amount_cents > 0 !== incoming) throw new Bad('A payment is no longer there. Reload and try again.')
      if (w.amount > Math.abs(p.amount_cents) - p.used) throw new Bad(`Only $${((Math.abs(p.amount_cents) - p.used) / 100).toFixed(2)} of "${w.description}" is left to use.`)
    }
  }
  const col = trip ? 'trip_id' : incoming ? 'transaction_id' : 'friend_expense_id', way = trip ? Number(incoming) : null
  const put = db.prepare(`INSERT INTO repayments(${col}, incoming, payment_id, date, description, amount_cents) VALUES (?, ?, ?, ?, ?, ?)`)
  return parsed.flatMap(({ owner, rows }) => [
    db.prepare(`DELETE FROM repayments WHERE ${col} = ? AND incoming IS ?`).bind(ownerId(owner), way),
    ...rows.map((r) => put.bind(ownerId(owner), way, r.payment, r.date, r.description, r.amount)),
  ])
}

/** Tests a payment's text for a household member's first name as a whole word, any case: a transfer between two of your own accounts, not a friend. */
export function householdTest(persons: string[]): (description: string) => boolean {
  const names = persons.flatMap((p) => p.trim().split(/\s+/)[0] || []).map((n) => n.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'))
  if (!names.length) return () => false
  const re = new RegExp(`(?<![\\p{L}\\p{N}])(${names.join('|')})(?![\\p{L}\\p{N}])`, 'iu')
  return (d) => re.test(d)
}

// `household` payments are to or from someone named in the Inputs tab's income sources; the screen hides them, since a friend can share the name.
// The group trip a bill is on, if any: such a bill is settled with the trip as a whole.
const TRIP = (id: string) => `(SELECT g.name FROM trip_expenses x JOIN trips g ON g.id = x.trip_id WHERE x.transaction_id = ${id} AND g.people IS NOT NULL) AS trip`
// Everything the Shared Expenses screen shows. `left` is the part of a payment no bill uses yet.
shared.get('/api/shared', async (c) => {
  const [p, b, f, r, h] = await c.env.DB.batch([
    c.env.DB.prepare('SELECT id, date, description, account, amount_cents, ABS(amount_cents) - (SELECT COALESCE(SUM(r.amount_cents), 0) FROM repayments r WHERE r.payment_id = p.id) AS left_cents FROM p2p_payments p ORDER BY date DESC, id'),
    c.env.DB.prepare(`SELECT t.id, t.date, t.description, t.enhanced_category AS category, t.sub_category, t.amount_cents, s.share_cents, ${TRIP('t.id')} FROM shares s JOIN transactions t ON t.id = s.transaction_id ORDER BY t.date DESC, t.id`),
    c.env.DB.prepare(`SELECT id, date, description, category, sub_category, amount_cents, MAX(total_cents, amount_cents) AS total_cents, paid_by, ${TRIP('friend_expenses.id')} FROM friend_expenses ORDER BY date DESC, rowid DESC`),
    c.env.DB.prepare('SELECT transaction_id, friend_expense_id, payment_id, date, description, amount_cents FROM repayments ORDER BY date, id'),
    c.env.DB.prepare("SELECT DISTINCT person FROM recurring_items WHERE kind = 'income' AND person IS NOT NULL"),
  ]) as unknown as { results: any[] }[]
  const household = householdTest(h!.results.map((x) => x.person))
  const paid = (k: 'transaction_id' | 'friend_expense_id', id: string) => r!.results.filter((x) => x[k] === id).map((x) => ({ payment_id: x.payment_id, date: x.date, description: x.description, amount: x.amount_cents / 100 }))
  return c.json({
    payments: p!.results.map(({ amount_cents, left_cents, ...x }) => ({ ...x, household: household(x.description), incoming: amount_cents > 0, amount: Math.abs(amount_cents) / 100, left: left_cents / 100 })),
    bills: b!.results.map(({ amount_cents, share_cents, ...x }) => ({ ...x, amount: amount_cents / 100, share: Math.min(share_cents, amount_cents) / 100, repayments: paid('transaction_id', x.id) })),
    friends: f!.results.map(({ amount_cents, total_cents, ...x }) => ({ ...x, amount: amount_cents / 100, total: total_cents === null ? null : total_cents / 100, repayments: paid('friend_expense_id', x.id) })),
  })
})

export const refuse = (c: { json: (b: unknown, s: 400) => Response }) => (e: unknown) => { if (e instanceof Bad) return c.json({ error: e.message }, 400); throw e }

// { bills: [{ id, share, repayments }] } -> { ok }. Bills the household paid: each one's share and what friends paid back. Replaces what was there; all or none.
shared.put('/api/shared/bills', async (c) => {
  const db = c.env.DB, list = (await json(c)).bills
  if (!Array.isArray(list) || !list.length || list.length > 40) return c.json({ error: 'Choose 1 to 40 bills.' }, 400)
  const bills = list.map((b: Record<string, unknown> | null) => ({ id: text(b?.id), share: cents(b?.share), repayments: b?.repayments ?? [] }))
  if (new Set(bills.map((b) => b.id)).size !== bills.length) return c.json({ error: 'The same bill is listed twice.' }, 400)
  const { results } = await db.prepare(`SELECT id, description, amount_cents, is_expense FROM transactions WHERE id IN (${bills.map(() => '?').join(',')})`).bind(...bills.map((b) => b.id))
    .all<{ id: string; description: string; amount_cents: number; is_expense: number }>()
  const stmts: D1PreparedStatement[] = []
  for (const { id, share } of bills) {
    const t = results.find((x) => x.id === id)
    if (!t) return c.json({ error: 'A transaction is no longer there. Reload and try again.' }, 404)
    if (!t.is_expense) return c.json({ error: `${t.description} is not counted as spending, so it has no share to set.` }, 400)
    if (share === null) return c.json({ error: `Your share of ${t.description} must be zero or more.` }, 400)
    if (share > t.amount_cents) return c.json({ error: `Your share of ${t.description} cannot be more than the transaction.` }, 400)
    stmts.push(db.prepare('INSERT INTO shares(transaction_id, share_cents) VALUES (?, ?) ON CONFLICT(transaction_id) DO UPDATE SET share_cents = excluded.share_cents').bind(id, share))
  }
  try {
    await db.batch([...stmts, ...(await repaymentStmts(db, bills.map((b) => ({ owner: { transaction_id: b.id }, list: b.repayments }))))])
    return c.json({ ok: true })
  } catch (e) { return refuse(c)(e) }
})

// { date, description, amount, category, sub_category?, repayments?, total?, paid_by?, trip_id?, kind? } -> { id }. `amount` is the household's part of something a friend
// paid for, `total` the whole bill. trip_id puts it on that trip. What is left out of an edit (repayments, total, paid_by) stays as it was.
async function saveFriend(c: any, id: string) {
  const b = await json(c), db = c.env.DB as D1Database
  const date = text(b.date), description = text(b.description), category = text(b.category), amount = cents(b.amount)
  if (!isDay(date)) return c.json({ error: 'Choose the date it happened.' }, 400)
  if (!description || description.length > 200) return c.json({ error: 'Description must be 1 to 200 characters.' }, 400)
  if (!amount) return c.json({ error: 'Your share must be more than zero.' }, 400)
  if (!category || category.length > 100) return c.json({ error: 'Category is required.' }, 400)
  const total = b.total == null ? null : cents(b.total), trip = b.trip_id === undefined ? null : text(b.trip_id)
  if (b.total != null && (total === null || total < amount)) return c.json({ error: 'The full bill cannot be less than your share.' }, 400)
  if (trip !== null) {
    if (!(await db.prepare('SELECT 1 FROM trips WHERE id = ?').bind(trip).first())) return c.json({ error: 'That trip is no longer there.' }, 404)
    if (await db.prepare('SELECT 1 FROM trip_expenses WHERE transaction_id = ? AND trip_id <> ?').bind(id, trip).first()) return c.json({ error: 'That bill is already in another trip.' }, 409)
  }
  try {
    const pay = b.repayments === undefined ? [] : await repaymentStmts(db, [{ owner: { friend_expense_id: id }, list: b.repayments }])
    await db.batch([db.prepare(`INSERT INTO friend_expenses(id, date, description, amount_cents, category, sub_category, total_cents, paid_by) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
      ON CONFLICT(id) DO UPDATE SET date = excluded.date, description = excluded.description, amount_cents = excluded.amount_cents, category = excluded.category, sub_category = excluded.sub_category
        ${b.total === undefined ? '' : ', total_cents = excluded.total_cents'}${b.paid_by === undefined ? '' : ', paid_by = excluded.paid_by'}`)
      .bind(id, date, description, amount, category, text(b.sub_category).slice(0, 100) || 'General', total, text(b.paid_by).slice(0, 100) || null), ...pay,
      ...(trip === null ? [] : [db.prepare('INSERT INTO trip_expenses(transaction_id, trip_id, kind) VALUES (?, ?, ?) ON CONFLICT(transaction_id) DO UPDATE SET kind = COALESCE(excluded.kind, kind)').bind(id, trip, text(b.kind).slice(0, 40) || null)])])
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

const P2P = /zelle|\bzel\b|venmo|cash ?app/i // some banks shorten it: "ZEL TO SAM"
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
