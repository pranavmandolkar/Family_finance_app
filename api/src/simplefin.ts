import { Hono } from 'hono'
import type { Env } from './env'
import type { Batch } from './importer/merge'
import { loadIncome, matchDeposits, problem, storeDeposits } from './income'
import { loadBills, matchBills, outgoing, saveCandidates, storeBills, type BillRule } from './housing'
import { storePayments, transactionsOff } from './shared'
import { storeBatch } from './upload'

// Port of run_simplefin_sync (Expense_app.py) and simplefin_client.py. The access URL is a bank-grade secret, so it lives in a Worker secret
// (SIMPLEFIN_ACCESS_URL), never in D1 and never in a response. Per-account routing lives in settings 'simplefin_accounts', same shape as the
// old simplefin_account_settings.json; with no UI for it yet, edit it with `wrangler d1 execute`.

const LOOKBACK_DAYS = 40 // the bridge's own default window is short; dedup makes re-fetching harmless (see the old app's note)
export class SimpleFINError extends Error {}

type SfTx = { id?: string; posted?: number; description?: string; amount?: string | number; pending?: boolean; transacted_at?: number }
export type SfAccount = { id?: string; name?: string; org?: { name?: string }; balance?: string | number; transactions?: SfTx[]; errors?: string[] }
type Payload = { accounts?: SfAccount[]; errors?: string[] }
type Routing = { name: string; org: string; custom_bank: string; net_worth: boolean; transactions: boolean; last_seen: string }
export type Status = { at: string; ok: boolean; error?: string; accounts?: number; added?: number; replaced?: number; warnings?: string[] }

/** Leading = + - @ get a quote, as the old app did for CSV safety. Kept so descriptions match rows imported from its files. */
const safe = (v: unknown) => { const s = String(v ?? ''); return '=+-@'.includes(s[0] ?? 'x') ? `'${s}` : s }
const norm = (v: unknown) => String(v ?? '').trim().toLowerCase()

/** `account`: ask for that one only. Someone is waiting for the answer then, so it also gives up after 45 seconds. */
export async function fetchPayload(accessUrl: string, now: Date, fetchFn: typeof fetch = fetch, days = LOOKBACK_DAYS, account?: string): Promise<Payload> {
  let u: URL
  try { u = new URL(accessUrl) } catch { throw new SimpleFINError('The stored SimpleFIN access URL is not a valid URL.') }
  if (!u.username || !u.password) throw new SimpleFINError('The stored SimpleFIN access URL is missing credentials.')
  const auth = btoa(`${decodeURIComponent(u.username)}:${decodeURIComponent(u.password)}`) // fetch refuses credentials inside the URL
  const where = `${u.origin}${u.pathname.replace(/\/$/, '')}/accounts` // no credentials: safe in messages
  const signal = account ? AbortSignal.timeout(45_000) : undefined
  const slow = () => new SimpleFINError('SimpleFIN took too long to answer. Nothing was changed. Try again in a few minutes.')
  let res: Response
  try {
    res = await fetchFn(`${where}?start-date=${Math.floor(now.getTime() / 1000) - days * 86400}${account ? `&account=${encodeURIComponent(account)}` : ''}`, { headers: { Authorization: `Basic ${auth}` }, signal })
  } catch { if (signal?.aborted) throw slow(); throw new SimpleFINError(`Could not reach the SimpleFIN bridge at ${u.origin}.`) }
  if (!res.ok) throw new SimpleFINError(`SimpleFIN returned an error (HTTP ${res.status}) from ${u.origin}.`)
  try { return (await res.json()) as Payload } catch { if (signal?.aborted) throw slow(); throw new SimpleFINError('The SimpleFIN response was not valid JSON.') }
}

/** {new id: old id} for accounts that came back under a new id after the token was re-claimed. Only unambiguous matches (name, then org to break ties). */
export function reconnected(accounts: SfAccount[], settings: Record<string, Routing>): Record<string, string> {
  const live = new Set(accounts.map((a) => a.id))
  const orphans = Object.entries(settings).filter(([k]) => !live.has(k))
  const out: Record<string, string> = {}
  for (const a of accounts) {
    if (!a.id || a.id in settings) continue
    const name = norm(safe(a.name ?? a.id)), org = norm(safe(a.org?.name))
    let c = orphans.filter(([k, v]) => !Object.values(out).includes(k) && norm(v.name) === name)
    if (c.length > 1) c = c.filter(([, v]) => norm(v.org) === org)
    if (c.length === 1) out[a.id] = c[0]![0]
  }
  return out
}

async function readJson<T>(db: D1Database, key: string, fallback: T): Promise<T> {
  const r = await db.prepare('SELECT value FROM settings WHERE key = ?').bind(key).first<{ value: string }>()
  return r ? (JSON.parse(r.value) as T) : fallback
}
const writeJson = (db: D1Database, key: string, v: unknown) =>
  db.prepare('INSERT INTO settings(key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value').bind(key, JSON.stringify(v))

export async function syncSimplefin(db: D1Database, accessUrl: string, now = new Date(), fetchFn: typeof fetch = fetch): Promise<Status> {
  const payload = await fetchPayload(accessUrl, now, fetchFn)
  const accounts = (payload.accounts ?? []).filter((a) => a.id)
  const settings = await readJson<Record<string, Routing>>(db, 'simplefin_accounts', {})
  const month = `${now.toISOString().slice(0, 7)}-01`
  const stmts: D1PreparedStatement[] = []

  // The bridge reports problems per connection (e.g. an account this token was not granted): surface them verbatim.
  const warnings = [...(payload.errors ?? []), ...accounts.flatMap((a) => a.errors ?? [])]

  const known = new Map((await db.prepare('SELECT id, simplefin_account_id FROM accounts WHERE simplefin_account_id IS NOT NULL').all<{ id: string; simplefin_account_id: string }>())
    .results.map((r) => [r.simplefin_account_id, r.id]))
  for (const [id, old] of Object.entries(reconnected(accounts, settings))) {
    settings[id] = settings[old]!; delete settings[old]
    if (known.has(old)) { known.set(id, known.get(old)!); known.delete(old) }
    stmts.push(db.prepare('UPDATE accounts SET simplefin_account_id = ? WHERE simplefin_account_id = ?').bind(id, old),
      db.prepare('UPDATE income_rules SET simplefin_account_id = ? WHERE simplefin_account_id = ?').bind(id, old),
      db.prepare('UPDATE bill_rules SET simplefin_account_id = ? WHERE simplefin_account_id = ?').bind(id, old))
  }

  const batches = new Map<string, Batch[]>() // by bank: a merge only dedups against its own bank
  const dropTx: string[] = []
  let since = '9999-12-31'
  for (const a of accounts) {
    const sf = a.id!
    const name = safe(a.name ?? sf), org = safe(a.org?.name ?? 'SimpleFIN')
    const prev = settings[sf]
    const r: Routing = { name, org: prev?.org || org, custom_bank: prev?.custom_bank ?? '', net_worth: prev?.net_worth ?? true, transactions: prev?.transactions ?? true, last_seen: now.toISOString() }
    settings[sf] = r // org is sticky: the bridge changes it between syncs, which would split one account's history in two
    const bank = r.custom_bank || r.org
    const acct = known.get(sf) ?? `acct_sf_${sf}`

    if (r.net_worth) {
      const cents = Math.round(Number(a.balance) * 100)
      if (!known.has(sf)) stmts.push(db.prepare("INSERT OR IGNORE INTO accounts(id, bank_name, account_type, owner, account_name, source, simplefin_account_id) VALUES (?, ?, 'Other', '', ?, 'simplefin', ?)").bind(acct, bank, name, sf))
      if (Number.isFinite(cents)) stmts.push(
        db.prepare('DELETE FROM balances WHERE account_id = ? AND month = ?').bind(acct, month),
        db.prepare("INSERT OR REPLACE INTO balances(id, account_id, month, balance_cents, source) VALUES (?, ?, ?, ?, 'simplefin')").bind(`bal_sf_${sf}_${month}`, acct, month, cents))
    } else if (known.has(sf)) { // routing was turned off: drop what an earlier sync left behind
      stmts.push(db.prepare('DELETE FROM balances WHERE account_id = ?').bind(known.get(sf)), db.prepare('DELETE FROM accounts WHERE id = ?').bind(known.get(sf)))
    }

    if (!r.transactions) { dropTx.push(name); continue }
    for (const t of a.transactions ?? []) {
      const amount = 0 - Number(t.amount), posted = Number(t.posted)
      if (!Number.isFinite(amount) || !Number.isFinite(posted) || t.posted == null) continue
      const date = new Date(posted * 1000).toISOString().slice(0, 10)
      if (date < since) since = date
      const happened = Number(t.transacted_at) > 0 ? new Date(Number(t.transacted_at) * 1000).toISOString().slice(0, 10) : null
      // SimpleFIN signs a purchase negative; every loader here (and the expense filter) wants it positive.
      batches.set(bank, [...(batches.get(bank) ?? []), { date, description: safe(t.description), category: null, amount, bank, isReturn: false, account: name, simplefinId: safe(t.id), transactedOn: happened !== null && happened <= date ? happened : null }])
    }
  }
  for (const name of dropTx) stmts.push(db.prepare('DELETE FROM transactions WHERE account = ?').bind(name))
  stmts.push(writeJson(db, 'simplefin_accounts', settings))
  await db.batch(stmts)

  let added = 0, replaced = 0
  const from = since === '9999-12-31' ? '' : new Date(Date.parse(`${since}T00:00:00Z`) - 7 * 86400_000).toISOString().slice(0, 10)
  for (const [bank, rows] of batches) { const r = await storeBatch(db, rows, bank, from); added += r.added; replaced += r.replaced }

  const off = transactionsOff(accounts, settings), paid = outgoing(off), today = now.toISOString().slice(0, 10)
  await storePayments(db, off)
  await saveCandidates(db, paid, new Set(Object.keys(settings).filter((k) => !settings[k]!.transactions)), today)

  // Rent and mortgage. Read after the batch above, like the paychecks below, so a rule already follows an account that came back under a new id.
  const bills = (await db.prepare('SELECT id, simplefin_account_id, pattern, category, sub_category FROM bill_rules ORDER BY id').all<BillRule>()).results
  if (bills.length) {
    const found = storeBills(db, matchBills(bills, paid))
    if (found.length) await db.batch(found)
    for (const r of await loadBills(db, today)) if (r.problem) warnings.unshift(`${r.category} "${r.pattern}": ${r.problem}`)
  }

  // Paychecks, whatever the account's Transactions switch says. After the batch above, so a rule already follows an account that came back under a new id.
  const { rules } = await loadIncome(db)
  if (rules.length) {
    const found = storeDeposits(db, matchDeposits(rules, accounts))
    if (found.length) await db.batch(found)
    const inc = await loadIncome(db)
    for (const r of rules) { const p = problem(r, inc.deposits, inc.persons, now.toISOString().slice(0, 10)); if (p) warnings.unshift(`Income "${r.pattern}" (${r.person}): ${p}`) } // first: the banner shows only one
  }
  return { at: now.toISOString(), ok: true, accounts: accounts.length, added, replaced, ...(warnings.length ? { warnings } : {}) }
}

/** Runs a sync and records how it went, so a failing cron shows up in the app instead of silently leaving data stale. */
export async function runSync(env: Pick<Env, 'DB' | 'SIMPLEFIN_ACCESS_URL'>, now = new Date(), fetchFn: typeof fetch = fetch): Promise<Status> {
  if (!env.SIMPLEFIN_ACCESS_URL) return { at: now.toISOString(), ok: false, error: 'SimpleFIN is not linked.' }
  let status: Status
  try {
    status = await syncSimplefin(env.DB, env.SIMPLEFIN_ACCESS_URL, now, fetchFn)
  } catch (e) {
    console.error('SimpleFIN sync failed:', e instanceof Error ? e.message : e)
    status = { at: now.toISOString(), ok: false, error: e instanceof SimpleFINError ? e.message : 'The sync failed unexpectedly; see the Worker logs.' }
  }
  await writeJson(env.DB, 'simplefin_status', status).run()
  return status
}

/** Ids the latest sync did not report (their last_seen is older than the newest). Empty until a sync has stamped an entry, so nothing is flagged by accident. */
export function staleIds(settings: Record<string, Pick<Routing, 'last_seen'>>): string[] {
  const latest = Object.values(settings).reduce((m, v) => (v.last_seen > m ? v.last_seen : m), '')
  return Object.entries(settings).filter(([, v]) => latest && v.last_seen !== latest).map(([k]) => k)
}

export const simplefin = new Hono<{ Bindings: Env }>()
// `stale` lists accounts SimpleFIN no longer reports (usually left over from an earlier connection), which can be removed.
simplefin.get('/api/simplefin/status', async (c) => {
  const settings = await readJson<Record<string, Routing>>(c.env.DB, 'simplefin_accounts', {})
  return c.json({
    linked: Boolean(c.env.SIMPLEFIN_ACCESS_URL), status: await readJson<Status | null>(c.env.DB, 'simplefin_status', null),
    stale: staleIds(settings).map((id) => ({ id, name: settings[id]!.name, org: settings[id]!.org })),
  })
})
simplefin.post('/api/simplefin/sync', async (c) => c.json(await runSync(c.env)))

// { id } -> { removed: true }. Drops the account's Net Worth entry and balances and its sync settings; its transactions stay (as in the app).
// Only an account the last sync did not report: a live one would just come back at the next sync, so it is refused here, not left to the screen.
simplefin.post('/api/simplefin/accounts/remove', async (c) => {
  const b = (await c.req.json().catch(() => null)) as { id?: unknown } | null
  if (!b || typeof b.id !== 'string' || !b.id) return c.json({ error: 'Choose an account.' }, 400)
  const settings = await readJson<Record<string, Routing>>(c.env.DB, 'simplefin_accounts', {})
  if (!staleIds(settings).includes(b.id)) return c.json({ error: 'That account is still reported by SimpleFIN, or is already gone.' }, 409)
  delete settings[b.id]
  await c.env.DB.batch([
    c.env.DB.prepare('DELETE FROM balances WHERE account_id IN (SELECT id FROM accounts WHERE simplefin_account_id = ?)').bind(b.id),
    c.env.DB.prepare('DELETE FROM accounts WHERE simplefin_account_id = ?').bind(b.id),
    writeJson(c.env.DB, 'simplefin_accounts', settings),
  ])
  return c.json({ removed: true })
})
