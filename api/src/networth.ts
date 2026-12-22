import { Hono } from 'hono'
import { renameStmts } from './banks'
import type { Env } from './env'

// Net Worth writes: the dropdown lists, accounts, monthly balances and merging two accounts. Ports of the app's "Manage Inputs" tab and
// merge_net_worth_accounts (Expense_app.py). Money is whole cents, like everywhere else.

const FIELDS = { bank_names: 'bank_name', account_types: 'account_type', owners: 'owner' } as const // list -> the accounts column it fills
type Field = keyof typeof FIELDS
type Lists = Record<Field, string[]>
const DEFAULTS: Lists = { bank_names: [], account_types: ['Savings', '401k', '529', 'Brokerage', 'Real Estate', 'Other'], owners: ['Me', 'Partner'] }

const upsert = (db: D1Database, k: string, v: unknown) =>
  db.prepare('INSERT INTO settings(key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value').bind(k, JSON.stringify(v))
async function readLists(db: D1Database): Promise<Lists> {
  const r = await db.prepare("SELECT value FROM settings WHERE key = 'net_worth_fields'").first<{ value: string }>()
  return { ...DEFAULTS, ...(r ? (JSON.parse(r.value) as Partial<Lists>) : {}) } // first run: the built-in lists, as ordinary editable entries
}

const text = (v: unknown) => (typeof v === 'string' && v.trim() && v.length <= 200 ? v.trim() : null)
const body = async (c: { req: { json: () => Promise<unknown> } }) => ((await c.req.json().catch(() => null)) ?? {}) as Record<string, unknown>
/** 'YYYY-MM' or 'YYYY-MM-01' -> 'YYYY-MM-01'; balances are monthly. */
const month = (v: unknown) => { const m = typeof v === 'string' ? /^(\d{4}-(?:0[1-9]|1[0-2]))(?:-01)?$/.exec(v) : null; return m ? `${m[1]}-01` : null }

export const networth = new Hono<{ Bindings: Env }>()

// Everything the Manage screen shows: the three lists, each account with its latest balance, and every balance.
networth.get('/api/net-worth/manage', async (c) => {
  const [accounts, balances] = await c.env.DB.batch([
    c.env.DB.prepare(`SELECT a.id, a.bank_name, a.account_type, a.account_name, a.owner, a.source, a.simplefin_account_id,
      (SELECT month FROM balances WHERE account_id = a.id ORDER BY month DESC, rowid DESC LIMIT 1) AS last_month,
      (SELECT balance_cents FROM balances WHERE account_id = a.id ORDER BY month DESC, rowid DESC LIMIT 1) AS last_cents
      FROM accounts a ORDER BY a.bank_name, a.account_name, a.id`),
    c.env.DB.prepare('SELECT id, account_id, month, balance_cents FROM balances ORDER BY month, id'),
  ])
  return c.json({
    fields: await readLists(c.env.DB),
    accounts: (accounts.results as { last_cents: number | null }[]).map(({ last_cents, ...a }) => ({ ...a, last_balance: last_cents === null ? null : last_cents / 100 })),
    balances: (balances.results as { id: string; account_id: string; month: string; balance_cents: number }[]).map((b) => ({ id: b.id, account_id: b.account_id, month: b.month, balance: b.balance_cents / 100 })),
  })
})

// ---- the dropdown lists ----
const fieldOf = (v: unknown): Field | null => (typeof v === 'string' && v in FIELDS ? (v as Field) : null)

// { field, value } -> the list. Add.
networth.post('/api/net-worth/fields', async (c) => {
  const b = await body(c), field = fieldOf(b.field), value = text(b.value)
  if (!field || !value) return c.json({ error: 'Name the list and the value to add.' }, 400)
  const lists = await readLists(c.env.DB)
  if (lists[field].includes(value)) return c.json({ error: `"${value}" already exists.` }, 409)
  lists[field].push(value)
  await upsert(c.env.DB, 'net_worth_fields', lists).run()
  return c.json(lists[field])
})

// { field, from, to } -> the list. Rename; accounts using the old value follow it.
networth.put('/api/net-worth/fields', async (c) => {
  const b = await body(c), field = fieldOf(b.field), from = text(b.from), to = text(b.to)
  if (!field || !from || !to) return c.json({ error: 'Name the list, the value and its new name.' }, 400)
  const lists = await readLists(c.env.DB)
  if (!lists[field].includes(from)) return c.json({ error: `"${from}" is not in the list.` }, 404)
  if (to !== from && lists[field].includes(to)) return c.json({ error: `"${to}" already exists.` }, 409)
  lists[field] = lists[field].map((v) => (v === from ? to : v))
  await c.env.DB.batch([c.env.DB.prepare(`UPDATE accounts SET ${FIELDS[field]} = ? WHERE ${FIELDS[field]} = ?`).bind(to, from), upsert(c.env.DB, 'net_worth_fields', lists)])
  return c.json(lists[field])
})

// ?field=&value= -> the list. Removes the choice only; accounts that already have it keep it (as in the app).
networth.delete('/api/net-worth/fields', async (c) => {
  const field = fieldOf(c.req.query('field')), value = c.req.query('value')
  if (!field || !value) return c.json({ error: 'Name the list and the value to remove.' }, 400)
  const lists = await readLists(c.env.DB)
  if (!lists[field].includes(value)) return c.json({ error: `"${value}" is not in the list.` }, 404)
  lists[field] = lists[field].filter((v) => v !== value)
  await upsert(c.env.DB, 'net_worth_fields', lists).run()
  return c.json(lists[field])
})

// ---- accounts ----
// { bank_name, account_type?, account_name, owner }: the bank, name and owner are required, as in the app.
function accountFields(b: Record<string, unknown>) {
  const bank = text(b.bank_name), name = text(b.account_name), owner = text(b.owner)
  const type = b.account_type === undefined || b.account_type === '' ? '' : text(b.account_type)
  return bank && name && owner && type !== null ? { bank, name, owner, type } : null
}
const BAD = { error: 'A bank name, an account name and an owner are needed.' }

networth.post('/api/net-worth/accounts', async (c) => {
  const f = accountFields(await body(c))
  if (!f) return c.json(BAD, 400)
  const id = `acct_${crypto.randomUUID().slice(0, 8)}`
  await c.env.DB.prepare("INSERT INTO accounts(id, bank_name, account_type, owner, account_name, source) VALUES (?, ?, ?, ?, ?, 'manual')").bind(id, f.bank, f.type, f.owner, f.name).run()
  return c.json({ id })
})

networth.put('/api/net-worth/accounts/:id', async (c) => {
  const f = accountFields(await body(c))
  if (!f) return c.json(BAD, 400)
  const r = await c.env.DB.prepare('UPDATE accounts SET bank_name = ?, account_type = ?, owner = ?, account_name = ? WHERE id = ?').bind(f.bank, f.type, f.owner, f.name, c.req.param('id')).run()
  return r.meta.changes ? c.json({ ok: true }) : c.json({ error: 'That account no longer exists.' }, 404)
})

// The account and all its balances. (A SimpleFIN account whose routing is still on comes back at the next sync; turn its Net Worth switch off instead.)
networth.delete('/api/net-worth/accounts/:id', async (c) => {
  const id = c.req.param('id')
  const [, r] = await c.env.DB.batch([c.env.DB.prepare('DELETE FROM balances WHERE account_id = ?').bind(id), c.env.DB.prepare('DELETE FROM accounts WHERE id = ?').bind(id)])
  return r!.meta.changes ? c.json({ ok: true }) : c.json({ error: 'That account no longer exists.' }, 404)
})

type Acct = { id: string; bank_name: string | null; source: string | null; simplefin_account_id: string | null }
type Bal = { id: string; account_id: string; month: string; balance_cents: number; source: string | null }

/**
 * { keep, remove }: one real account that showed up twice (a manual entry and its synced twin). Balance history moves to `keep`; for a month on
 * both sides the SimpleFIN value wins if only the removed account is synced, otherwise the kept account's value stays. The removed account's
 * SimpleFIN id moves to `keep` if it has none, so later syncs update it. If the two banks are labelled differently, the removed bank's
 * transactions are renamed to the kept one (the whole bank, as the app did) and deduped, in the same batch.
 */
networth.post('/api/net-worth/accounts/merge', async (c) => {
  const b = await body(c), keepId = text(b.keep), removeId = text(b.remove)
  if (!keepId || !removeId || keepId === removeId) return c.json({ error: 'Choose two different accounts.' }, 400)
  const db = c.env.DB
  const get = (id: string) => db.prepare('SELECT id, bank_name, source, simplefin_account_id FROM accounts WHERE id = ?').bind(id).first<Acct>()
  const [keep, remove, { results: bals }] = await Promise.all([get(keepId), get(removeId),
    db.prepare('SELECT id, account_id, month, balance_cents, source FROM balances WHERE account_id IN (?, ?) ORDER BY month, rowid').bind(keepId, removeId).all<Bal>()])
  if (!keep || !remove) return c.json({ error: 'One or both accounts to merge no longer exist.' }, 404)

  const removeWins = remove.source === 'simplefin' && keep.source !== 'simplefin'
  const byMonth = new Map<string, Bal>()
  for (const x of bals) {
    const have = byMonth.get(x.month)
    if (!have || (x.account_id === removeId) === removeWins) byMonth.set(x.month, x) // the winner's row, for a month both have
  }
  const stmts = [
    db.prepare('DELETE FROM balances WHERE account_id IN (?, ?)').bind(keepId, removeId),
    ...[...byMonth.values()].map((x) => db.prepare('INSERT INTO balances(id, account_id, month, balance_cents, source) VALUES (?, ?, ?, ?, ?)').bind(`bal_${crypto.randomUUID().slice(0, 8)}`, keepId, x.month, x.balance_cents, x.source)),
    db.prepare('DELETE FROM accounts WHERE id = ?').bind(removeId),
  ]
  if (remove.simplefin_account_id && !keep.simplefin_account_id)
    stmts.push(db.prepare("UPDATE accounts SET simplefin_account_id = ?, source = 'simplefin' WHERE id = ?").bind(remove.simplefin_account_id, keepId))
  const rename = remove.bank_name && keep.bank_name && remove.bank_name !== keep.bank_name
    ? await renameStmts(db, { bank: remove.bank_name, account: '', into: keep.bank_name }, true) : null
  await db.batch([...stmts, ...(rename?.stmts ?? [])])
  return c.json({ duplicates: rename?.duplicates ?? 0 })
})

// ---- balances ----
// { account_id, month: 'YYYY-MM', balance } -> saves the month's balance (replacing the one there). Negative is allowed: a loan or a card owes.
networth.put('/api/net-worth/balances', async (c) => {
  const b = await body(c), id = text(b.account_id), m = month(b.month), n = typeof b.balance === 'number' ? b.balance : NaN
  if (!id || !m || !Number.isFinite(n) || Math.abs(n) > 1e11) return c.json({ error: 'Choose an account and a month, and give the balance as a number.' }, 400)
  if (!(await c.env.DB.prepare('SELECT 1 AS x FROM accounts WHERE id = ?').bind(id).first())) return c.json({ error: 'That account no longer exists.' }, 404)
  await c.env.DB.batch([
    c.env.DB.prepare('DELETE FROM balances WHERE account_id = ? AND month = ?').bind(id, m),
    c.env.DB.prepare("INSERT INTO balances(id, account_id, month, balance_cents, source) VALUES (?, ?, ?, ?, 'manual')").bind(`bal_${crypto.randomUUID().slice(0, 8)}`, id, m, Math.round(n * 100)),
  ])
  return c.json({ ok: true })
})
