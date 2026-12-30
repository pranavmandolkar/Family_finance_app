import { Hono } from 'hono'
import type { Env } from './env'
import { bankAliases } from './upload'

// Port of rename_bank_in_transactions (Expense_app.py) and the Bank/Card table above its Merge/Rename form.
// One batch, so a rename lands whole or not at all.

const CHUNK = 90 // D1 allows 100 bound values per statement
export type Row = { id: string; date: string; description: string | null; amount_cents: number; bank: string | null; account: string | null }
export const key = (date: string, d: string | null, cents: number, bank: string, account: string | null) => JSON.stringify([date, d ?? '', cents, bank, account ?? ''])

/** Ids of changed rows that now duplicate one that was already there, one for one: `existing` keys are used up as they match. */
export function redundant(existing: string[], changed: { id: string; key: string }[]): Set<string> {
  const have = new Map<string, number>()
  for (const k of existing) have.set(k, (have.get(k) ?? 0) + 1)
  const out = new Set<string>()
  for (const t of changed) { const n = have.get(t.key) ?? 0; if (n > 0) { have.set(t.key, n - 1); out.add(t.id) } }
  return out
}

/** One statement per CHUNK ids: `sql(placeholders)` with `bound` first. */
export function chunked(db: D1Database, ids: string[], sql: (placeholders: string) => string, ...bound: unknown[]) {
  const out: D1PreparedStatement[] = []
  for (let i = 0; i < ids.length; i += CHUNK) { const c = ids.slice(i, i + CHUNK); out.push(db.prepare(sql(c.map(() => '?').join(','))).bind(...bound, ...c)) }
  return out
}

/** Delete the redundant moved rows and point the rest at `into` (and `intoAccount`, if given). `dest` is what is already under `into`. */
export function moveStmts(db: D1Database, dest: Row[], moved: Row[], into: string, intoAccount?: string) {
  const dup = redundant(dest.map((t) => key(t.date, t.description, t.amount_cents, into, t.account)),
    moved.map((t) => ({ id: t.id, key: key(t.date, t.description, t.amount_cents, into, intoAccount ?? t.account) })))
  const keep = moved.filter((t) => !dup.has(t.id)).map((t) => t.id)
  return {
    renamed: keep.length, duplicates: dup.size,
    stmts: [
      // a dropped row's share, prepaid plan and trip (see shared.ts, prepaid.ts, trips.ts) go to an identical row that stays; with none free, OR IGNORE leaves it
      ...['shares', 'prepaid', 'trip_expenses'].flatMap((tbl) => chunked(db, [...dup], (q) => `UPDATE OR IGNORE ${tbl} SET transaction_id = (SELECT s.id FROM transactions s JOIN transactions d ON d.id = ${tbl}.transaction_id
        WHERE s.bank = ? AND s.id <> d.id AND s.date = d.date AND s.description = d.description AND s.amount_cents = d.amount_cents AND COALESCE(s.account, '') = COALESCE(?, d.account, '')
          AND s.id NOT IN (SELECT transaction_id FROM ${tbl}) LIMIT 1) WHERE transaction_id IN (${q})`, into, intoAccount ?? null)),
      ...chunked(db, [...dup], (q) => `DELETE FROM transactions WHERE id IN (${q})`),
      ...chunked(db, keep, (q) => `UPDATE transactions SET bank = ?${intoAccount === undefined ? '' : ', account = ?'} WHERE id IN (${q})`, ...(intoAccount === undefined ? [into] : [into, intoAccount])),
    ],
  }
}

export type Rename = { bank: string; account: string; into: string; intoAccount?: string }

/**
 * Moves rows labelled `bank` + `account` to `into` (and `intoAccount`, if given). If no other account shares the `bank` label it is a whole-bank
 * rename: every row moves, and the rename is remembered as an alias so later uploads and syncs land under the new name too.
 * Dedup: a moved row that is now identical (date, description, amount, bank, account) to one already under `into` is dropped, one for one.
 * The app dropped every exact duplicate in the whole table, which also deleted real same-day repeats (two identical coffees) that had nothing
 * to do with the rename; here only rows the rename itself made redundant go, as the upload merge already does.
 */
export async function renameStmts(db: D1Database, r: Rename, forceWhole = false) {
  const { results } = await db.prepare('SELECT id, date, description, amount_cents, bank, account FROM transactions WHERE bank IN (?, ?) ORDER BY date, rowid').bind(r.bank, r.into).all<Row>()
  const from = results.filter((t) => t.bank === r.bank)
  const whole = forceWhole || from.every((t) => (t.account ?? '') === r.account)
  const moved = from.filter((t) => whole || (t.account ?? '') === r.account)
  if (!moved.length) return null

  const { stmts, renamed, duplicates } = moveStmts(db, results.filter((t) => t.bank === r.into), moved, r.into, r.intoAccount)
  if (whole) {
    const aliases = await bankAliases(db)
    for (const [k, v] of Object.entries(aliases)) if (v === r.bank) aliases[k] = r.into // earlier renames into the old name follow it
    delete aliases[r.into] // the new name is the one to keep, so it must not point back at something else
    aliases[r.bank] = r.into
    stmts.push(db.prepare("INSERT INTO settings(key, value) VALUES ('bank_aliases', ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value").bind(JSON.stringify(aliases)))
  }
  return { stmts, renamed, duplicates }
}

export async function renameBank(db: D1Database, r: Rename): Promise<{ renamed: number; duplicates: number } | null> {
  const p = await renameStmts(db, r)
  if (!p) return null
  if (p.stmts.length) await db.batch(p.stmts)
  return { renamed: p.renamed, duplicates: p.duplicates }
}

export const banks = new Hono<{ Bindings: Env }>()

// One row per Bank + Account label in use, for the table and the rename form. `simplefin` is true when a linked SimpleFIN account uses the bank name.
banks.get('/api/banks', async (c) => {
  const [rows, settings] = await c.env.DB.batch([
    c.env.DB.prepare("SELECT COALESCE(bank, '') AS bank, COALESCE(account, '') AS account, COUNT(*) AS count, MAX(date) AS last FROM transactions GROUP BY 1, 2 ORDER BY 1, 2"),
    c.env.DB.prepare("SELECT value FROM settings WHERE key = 'simplefin_accounts'"),
  ])
  const linked = new Set(Object.values(settings.results[0] ? (JSON.parse((settings.results[0] as { value: string }).value) as Record<string, { org?: string; custom_bank?: string }>) : {})
    .map((a) => (a.custom_bank || a.org || '').toLowerCase()))
  return c.json((rows.results as { bank: string; account: string; count: number; last: string }[]).map((r) => ({ ...r, simplefin: linked.has(r.bank.toLowerCase()) })))
})

// { bank, account, into, intoAccount? } -> { renamed, duplicates }
banks.post('/api/banks/rename', async (c) => {
  const b = (await c.req.json().catch(() => null)) as Record<string, unknown> | null
  const text = (v: unknown, max = 200) => (typeof v === 'string' && v.length <= max ? v.trim() : null)
  const bank = text(b?.bank), account = text(b?.account), into = text(b?.into)
  const intoAccount = b?.intoAccount === undefined ? undefined : text(b.intoAccount)
  if (!bank || account === null || !into || intoAccount === null || intoAccount === '') return c.json({ error: 'Choose the bank and account to rename and the name to rename it to.' }, 400)
  if (into === bank) return c.json({ error: 'That is already its name.' }, 400)
  const r = await renameBank(c.env.DB, { bank, account, into, intoAccount })
  return r ? c.json(r) : c.json({ error: 'No transactions have that bank and account any more. Reload and try again.' }, 404)
})
