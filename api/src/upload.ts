import { Hono } from 'hono'
import type { Env } from './env'
import { isExpense, RuleError } from './importer/categorize'
import { CsvError } from './importer/csv'
import { BANKS, LoadError, loadBankFile, type BankKind } from './importer/loaders'
import { merge, replaces, type Batch, type Stored } from './importer/merge'
import { sharedDb } from './profiles'
import { loadCategorizer } from './rules'

// Manual CSV upload: read the file with the bank's loader, categorize, merge with what is stored (see importer/merge.ts for the dedup rules)
// and apply the result in one batch, so an upload either lands whole or not at all.

export async function bankAliases(db: D1Database): Promise<Record<string, string>> {
  const r = await db.prepare("SELECT value FROM settings WHERE key = 'bank_aliases'").first<{ value: string }>()
  return r ? (JSON.parse(r.value) as Record<string, string>) : {}
}

const CHUNK = 90 // D1 allows 100 bound values per statement

/** Merge a batch into the stored transactions. Throws RuleError (a stored rule is unreadable) before anything is written. */
/** `since` (YYYY-MM-DD) limits what is compared against to stored rows on or after it: a sync only touches recent rows, so it need not read them all. */
export async function storeBatch(db: D1Database, batch: Batch[], bankName: string | null, since = '', rulesDb = db) {
  const [aliases, categorize, rows] = await Promise.all([
    bankAliases(db), loadCategorizer(db, rulesDb),
    db.prepare('SELECT id, date, description, amount_cents, bank, account, simplefin_id FROM transactions WHERE date >= ?').bind(since).all<{
      id: string; date: string; description: string; amount_cents: number; bank: string | null; account: string | null; simplefin_id: string | null }>(),
  ])
  const stored: Stored[] = rows.results.map((r) => ({ id: r.id, date: r.date, description: r.description, amountCents: r.amount_cents, bank: r.bank ?? '', account: r.account ?? '', simplefinId: r.simplefin_id ?? '' }))
  const { add, remove } = merge(stored, batch, bankName, aliases, categorize)

  const stmts: D1PreparedStatement[] = []
  const added = add.map((r) => ({ r, id: r.simplefinId || crypto.randomUUID() }))
  if (remove.length) { // a replaced row whose id changed (the bank reissued it) hands its share, prepaid plan and trip (see shared.ts, prepaid.ts, trips.ts) to the row that replaces it
    const taken = new Set((await db.prepare('SELECT transaction_id AS id FROM shares UNION SELECT transaction_id FROM prepaid UNION SELECT transaction_id FROM trip_expenses').all<{ id: string }>()).results.map((s) => s.id))
    const gone = new Set(remove), fresh = new Set(added.map((a) => a.id))
    for (const s of stored) {
      if (!gone.has(s.id) || fresh.has(s.id) || !taken.has(s.id)) continue
      const to = added.find(({ r, id }) => !taken.has(id) && replaces(r, s))
      if (to) { taken.add(to.id); for (const t of ['shares', 'prepaid', 'trip_expenses']) stmts.push(db.prepare(`UPDATE ${t} SET transaction_id = ? WHERE transaction_id = ?`).bind(to.id, s.id)) }
    }
  }
  for (let i = 0; i < remove.length; i += CHUNK) {
    const ids = remove.slice(i, i + CHUNK)
    stmts.push(db.prepare(`DELETE FROM transactions WHERE id IN (${ids.map(() => '?').join(',')})`).bind(...ids))
  }
  const insert = db.prepare('INSERT INTO transactions(id, date, description, amount_cents, category, enhanced_category, sub_category, bank, account, is_return, is_expense, simplefin_id, transacted_on) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)')
  for (const { r, id } of added) {
    const cents = Math.round(r.amount * 100)
    stmts.push(insert.bind(id, r.date, r.description ?? '', cents, r.category, r.enhancedCategory, r.subCategory, r.bank, r.account || null,
      r.isReturn ? 1 : 0, isExpense(cents, r.isReturn, r) ? 1 : 0, r.simplefinId || null, r.transactedOn ?? null))
  }
  if (stmts.length) await db.batch(stmts)
  return { added: add.length, replaced: remove.length, duplicates: batch.length - add.length }
}

export const upload = new Hono<{ Bindings: Env }>()

const MAX_CHARS = 5_000_000 // a few years of one card's history is well under 1 MB

// { bank: BankKind, fileName, text } -> { added, replaced, duplicates, skipped: [{ line, reason }] }
upload.post('/api/upload', async (c) => {
  const b = (await c.req.json().catch(() => null)) as { bank?: unknown; fileName?: unknown; text?: unknown } | null
  const bank = BANKS.find((x) => x.kind === b?.bank)
  if (!b || !bank) return c.json({ error: `Bank must be one of: ${BANKS.map((x) => x.kind).join(', ')}.` }, 400)
  if (typeof b.text !== 'string' || !b.text.trim()) return c.json({ error: 'The file is empty.' }, 400)
  if (b.text.length > MAX_CHARS) return c.json({ error: 'The file is too large (limit 5 MB).' }, 400)
  const fileName = typeof b.fileName === 'string' && b.fileName ? b.fileName.slice(0, 200) : 'upload.csv'
  try {
    const { rows, skipped } = loadBankFile(bank.kind as BankKind, b.text, fileName)
    return c.json({ ...(await storeBatch(c.env.DB, rows, bank.label, '', sharedDb(c.env))), skipped })
  } catch (e) {
    if (e instanceof LoadError || e instanceof CsvError || e instanceof RuleError) return c.json({ error: e.message }, 400)
    throw e
  }
})
