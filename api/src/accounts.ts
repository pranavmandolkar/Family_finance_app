import { Hono } from 'hono'
import { chunked, key, moveStmts, redundant, type Row } from './banks'
import type { Env } from './env'
import { isExpense, TRANSFER_CATEGORIES } from './importer/categorize'
import { sharedDb } from './profiles'
import { loadCategorizer } from './rules'
import { runSync, staleIds, type Status } from './simplefin'

// Ports of relabel_account_transactions, flip_simplefin_account_signs and simplefin_account_sign_stats (Expense_app.py). Accounts are matched by
// Account name alone, never by Bank: the bank the bridge reports for the same account drifts between syncs, the account name does not.

const SELECT = 'SELECT id, date, description, amount_cents, bank, account FROM transactions WHERE account = ? ORDER BY date, rowid'
type SfAccounts = Record<string, { name?: string; org?: string; custom_bank?: string; net_worth?: boolean; transactions?: boolean; last_seen?: string }>
const upsert = (db: D1Database, k: string, v: unknown) =>
  db.prepare('INSERT INTO settings(key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value').bind(k, JSON.stringify(v))

/** The statements for a relabel; sets custom_bank on the linked settings entries but leaves saving `settings` to the caller. */
export async function relabelStmts(db: D1Database, account: string, bank: string, settings: SfAccounts) {
  const { results: rows } = await db.prepare(SELECT).bind(account).all<Row>()
  const linked = Object.entries(settings).filter(([, v]) => v.name === account)
  const into = bank || linked[0]?.[1].org
  if (!into) return 'unlinked' as const
  const { stmts, renamed, duplicates } = moveStmts(db, rows.filter((t) => t.bank === into), rows.filter((t) => t.bank !== into), into)
  for (const [id, v] of linked) {
    v.custom_bank = bank
    stmts.push(db.prepare('UPDATE accounts SET bank_name = ? WHERE simplefin_account_id = ?').bind(into, id))
  }
  return { stmts, renamed, duplicates, rows: rows.length, linked: linked.length }
}

/**
 * Moves every row of this account to `bank`. Blank `bank` goes back to the account's own bank name from SimpleFIN. Also records the label where
 * the sync reads it (settings.simplefin_accounts custom_bank) and on its Net Worth account, otherwise the next sync would put it back.
 * A moved row that duplicates a row already under `bank` is dropped, one for one; the app dropped every exact duplicate in the whole table.
 * Returns null when no transaction has this account, or 'unlinked' when a blank label has nothing to go back to.
 */
export async function relabelAccount(db: D1Database, account: string, bank: string): Promise<{ renamed: number; duplicates: number } | null | 'unlinked'> {
  const row = await db.prepare("SELECT value FROM settings WHERE key = 'simplefin_accounts'").first<{ value: string }>()
  const settings: SfAccounts = row ? JSON.parse(row.value) : {}
  const p = await relabelStmts(db, account, bank, settings)
  if (p === 'unlinked') return p
  if (!p.rows) return null
  if (p.linked) p.stmts.push(upsert(db, 'simplefin_accounts', settings))
  if (p.stmts.length) await db.batch(p.stmts)
  return { renamed: p.renamed, duplicates: p.duplicates }
}

type Tx = Row & { category: string | null; enhanced_category: string | null; is_return: number }

/** Spending-shaped rows of an account: everything except payments and credits between your own accounts (those are legitimately negative). */
async function nonTransfers(db: D1Database, account: string | null, rulesDb = db) {
  const categorize = await loadCategorizer(db, rulesDb)
  const { results } = await db.prepare(`SELECT id, date, description, amount_cents, bank, account, category, enhanced_category, is_return FROM transactions WHERE ${account === null ? "account <> ''" : 'account = ?'} ORDER BY date, rowid`)
    .bind(...(account === null ? [] : [account])).all<Tx>()
  const isTransfer = (t: Tx) => TRANSFER_CATEGORIES.has(t.enhanced_category ?? '') || TRANSFER_CATEGORIES.has(categorize(t.description, t.category).categoryGroup)
  return { categorize, all: results, spending: results.filter((t) => !isTransfer(t)) }
}

/**
 * Flips only the negative spending rows of one account to positive: a one-time repair for rows synced before the sign was fixed (the bridge
 * signs purchases negative, this app wants them positive). Per row, never the whole account, because a half-fixed account is common and a
 * blanket flip would turn the good rows bad. A flipped row that now duplicates a row already there is dropped, one for one.
 */
export async function flipSigns(db: D1Database, account: string, rulesDb = db): Promise<{ flipped: number; duplicates: number } | null> {
  const { categorize, all, spending } = await nonTransfers(db, account, rulesDb)
  const flip = spending.filter((t) => t.amount_cents < 0)
  if (!flip.length) return all.length ? { flipped: 0, duplicates: 0 } : null
  const dup = redundant(all.map((t) => key(t.date, t.description, t.amount_cents, t.bank ?? '', t.account)),
    flip.map((t) => ({ id: t.id, key: key(t.date, t.description, -t.amount_cents, t.bank ?? '', t.account) })))
  const keep = flip.filter((t) => !dup.has(t.id))
  const flag = (on: boolean) => keep.filter((t) => isExpense(-t.amount_cents, t.is_return === 1, categorize(t.description, t.category)) === on).map((t) => t.id)
  // the flag follows the new sign, by the same rule the importer uses
  await db.batch([
    ...chunked(db, [...dup], (q) => `DELETE FROM transactions WHERE id IN (${q})`),
    ...chunked(db, flag(true), (q) => `UPDATE transactions SET amount_cents = -amount_cents, is_expense = ? WHERE id IN (${q})`, 1),
    ...chunked(db, flag(false), (q) => `UPDATE transactions SET amount_cents = -amount_cents, is_expense = ? WHERE id IN (${q})`, 0),
  ])
  return { flipped: keep.length, duplicates: dup.size }
}

export const accounts = new Hono<{ Bindings: Env }>()

// { account, negative, positive } for each named account: spending rows only. Mostly negative means pre-fix SimpleFIN data. Nothing is changed.
accounts.get('/api/accounts/signs', async (c) => {
  const { spending } = await nonTransfers(c.env.DB, null, sharedDb(c.env))
  const by = new Map<string, { account: string; negative: number; positive: number }>()
  for (const t of spending) {
    const a = by.get(t.account!) ?? { account: t.account!, negative: 0, positive: 0 }
    if (t.amount_cents < 0) a.negative++; else if (t.amount_cents > 0) a.positive++
    by.set(t.account!, a)
  }
  return c.json([...by.values()].sort((x, y) => x.account.localeCompare(y.account)))
})

const text = (v: unknown) => (typeof v === 'string' && v.length <= 200 ? v.trim() : null)
const stale = { error: 'No transactions have that account any more. Reload and try again.' }

// { account, bank } -> { renamed, duplicates }
accounts.post('/api/accounts/relabel', async (c) => {
  const b = (await c.req.json().catch(() => null)) as Record<string, unknown> | null
  const account = text(b?.account), bank = text(b?.bank)
  if (!account || bank === null) return c.json({ error: 'Choose an account and the bank label to give it.' }, 400)
  const r = await relabelAccount(c.env.DB, account, bank)
  if (r === 'unlinked') return c.json({ error: 'This account is not linked to SimpleFIN, so there is no original bank name to go back to. Type a label.' }, 400)
  return r ? c.json(r) : c.json(stale, 404)
})

// { account } -> { flipped, duplicates }
accounts.post('/api/accounts/flip-signs', async (c) => {
  const b = (await c.req.json().catch(() => null)) as Record<string, unknown> | null
  const account = text(b?.account)
  if (!account) return c.json({ error: 'Choose an account.' }, 400)
  const r = await flipSigns(c.env.DB, account, sharedDb(c.env))
  return r ? c.json(r) : c.json(stale, 404)
})

const readSettings = async (db: D1Database): Promise<SfAccounts> => {
  const row = await db.prepare("SELECT value FROM settings WHERE key = 'simplefin_accounts'").first<{ value: string }>()
  return row ? JSON.parse(row.value) : {}
}

// Every SimpleFIN account the sync knows, with where it shows up. Missing flags mean on, as in the app.
accounts.get('/api/simplefin/accounts', async (c) => {
  const settings = await readSettings(c.env.DB)
  const stale = new Set(staleIds(settings as never))
  return c.json(Object.entries(settings).map(([id, v]) => ({
    id, name: v.name ?? id, org: v.org ?? '', custom_bank: v.custom_bank ?? '', net_worth: v.net_worth ?? true, transactions: v.transactions ?? true, stale: stale.has(id),
  })).sort((a, b) => a.org.localeCompare(b.org) || a.name.localeCompare(b.name)))
})

type Change = { id: string; net_worth?: boolean; transactions?: boolean; custom_bank?: string }

/**
 * { changes: [{ id, net_worth?, transactions?, custom_bank? }] } -> { sync }. As the app's Save Changes, in one batch:
 * a new bank label relabels that account's history (and its Net Worth entry); turning Net Worth off removes the account and its balances now;
 * turning Transactions off removes its transactions now. Turning either on needs a fetch, so a sync is run straight after (its result is
 * returned; a failed sync does not undo the save).
 */
accounts.put('/api/simplefin/routing', async (c) => {
  const b = (await c.req.json().catch(() => null)) as { changes?: unknown } | null
  const settings = await readSettings(c.env.DB)
  const ok = (x: unknown): x is Change => {
    const ch = x as Change
    return typeof ch === 'object' && ch !== null && typeof ch.id === 'string' && ch.id in settings
      && (ch.net_worth === undefined || typeof ch.net_worth === 'boolean') && (ch.transactions === undefined || typeof ch.transactions === 'boolean')
      && (ch.custom_bank === undefined || (typeof ch.custom_bank === 'string' && ch.custom_bank.length <= 200))
  }
  if (!b || !Array.isArray(b.changes) || b.changes.length > 200 || !b.changes.every(ok)) return c.json({ error: 'Changes must name accounts the sync knows, with on/off values and a label.' }, 400)

  const db = c.env.DB, stmts: D1PreparedStatement[] = []
  for (const ch of b.changes as Change[]) {
    const e = settings[ch.id]!, name = e.name ?? ch.id
    if (ch.custom_bank !== undefined && ch.custom_bank.trim() !== (e.custom_bank ?? '')) {
      const p = await relabelStmts(db, name, ch.custom_bank.trim(), settings)
      if (p === 'unlinked') return c.json({ error: `"${name}" has no bank name from SimpleFIN to go back to. Type a label.` }, 400)
      stmts.push(...p.stmts)
    }
    const nw = ch.net_worth ?? e.net_worth ?? true, tx = ch.transactions ?? e.transactions ?? true
    if ((e.net_worth ?? true) && !nw) stmts.push(
      db.prepare('DELETE FROM balances WHERE account_id IN (SELECT id FROM accounts WHERE simplefin_account_id = ?)').bind(ch.id),
      db.prepare('DELETE FROM accounts WHERE simplefin_account_id = ?').bind(ch.id))
    if ((e.transactions ?? true) && !tx) stmts.push(db.prepare('DELETE FROM transactions WHERE account = ?').bind(name))
    e.net_worth = nw; e.transactions = tx
  }
  if (b.changes.length) await db.batch([...stmts, upsert(db, 'simplefin_accounts', settings)]) // saved even when nothing is deleted: turning a switch on only changes the flag
  const sync: Status = await runSync(c.env)
  return c.json({ sync })
})
