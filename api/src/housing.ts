import { Hono } from 'hono'
import type { Env } from './env'
import type { SfAccount } from './simplefin'

// Rent and mortgage payments that leave a checking account whose Transactions switch is off. The `housing` view decides which of them count.

export type BillRule = { id: number; simplefin_account_id: string; pattern: string; category: string; sub_category: string }
const KINDS: Record<string, [category: string, sub: string]> = { Rent: ['Rent', 'Apartment Rent'], Mortgage: ['Mortgage', 'Home Loan'] }
const LIKELY = /\brent\b|rental pay|mortgage|\bmtg\b|\bbilt\b|housing|apartment|\bapts?\b|property m|landlord|home ?loan|\blease\b/i
const BIG = 30_000 // cents: a payment this large is kept for the search even if its wording says nothing about housing
const KEEP_DAYS = 100
const LATE_DAYS = 40 // a monthly payment, plus some slack
const DAY = 86_400_000

type Line = { id: string; account: string; name: string; date: string; description: string; cents: number }
/** Money leaving these accounts, as positive cents. */
export const outgoing = (accounts: SfAccount[]): Line[] => accounts.flatMap((a) => (a.transactions ?? []).flatMap((t) => {
  const cents = -Math.round(Number(t.amount) * 100)
  return a.id && t.id && t.posted && !t.pending && cents > 0 ? [{ id: `${a.id}:${t.id}`, account: a.id, name: a.name ?? a.id, date: new Date(t.posted * 1000).toISOString().slice(0, 10), description: t.description ?? '', cents }] : []
}))
const has = (text: string, part: string) => text.toLowerCase().includes(part.toLowerCase())

/** The payments the rules claim; the first rule that matches wins, so none counts twice. */
export const matchBills = (rules: BillRule[], lines: Line[]) => lines.flatMap((l) => {
  const rule = rules.find((r) => r.simplefin_account_id === l.account && has(l.description, r.pattern))
  return rule ? [{ ...l, rule_id: rule.id }] : []
})
/** Deletes come first: some banks reissue a transaction's id, so a stored copy (same rule and amount, within 2 days) gives way to the incoming one. */
export const storeBills = (db: D1Database, found: ReturnType<typeof matchBills>): D1PreparedStatement[] => [
  ...found.map((p) => db.prepare('DELETE FROM bill_payments WHERE rule_id = ? AND amount_cents = ? AND ABS(julianday(date) - julianday(?)) <= 2').bind(p.rule_id, p.cents, p.date)),
  ...found.map((p) => db.prepare('INSERT OR REPLACE INTO bill_payments(id, rule_id, date, description, amount_cents) VALUES (?, ?, ?, ?, ?)').bind(p.id, p.rule_id, p.date, p.description, p.cents)),
]

/** Every rule with its payments, newest first, and what is wrong with it in words, or null. */
export async function loadBills(db: D1Database, today: string) {
  const [rules, payments, recurring] = await db.batch([
    db.prepare('SELECT id, simplefin_account_id, pattern, category, sub_category FROM bill_rules ORDER BY id'),
    db.prepare('SELECT rule_id, date, description, amount_cents, counted FROM housing ORDER BY date DESC, id'),
    db.prepare("SELECT description, category, sub_category FROM recurring_items WHERE kind = 'payment' AND (end_month IS NULL OR end_month >= ?)").bind(today),
  ])
  const paid = payments!.results as { rule_id: number; date: string; description: string; amount_cents: number; counted: number }[]
  return (rules!.results as BillRule[]).map((r) => {
    const mine = paid.filter((p) => p.rule_id === r.id), last = mine[0]?.date
    const twice = (recurring!.results as Record<string, string | null>[]).find((x) => Object.values(x).some((v) => v && new RegExp(`\\b${r.category}\\b`, 'i').test(v)))
    return {
      ...r, payments: mine.map((p) => ({ date: p.date, description: p.description, amount: p.amount_cents / 100, counted: !!p.counted })),
      problem: twice ? `"${twice.description || r.category}" is also a recurring payment, so the Overview counts it twice. End or delete it below.`
        : !last || Date.parse(today) - Date.parse(last) > LATE_DAYS * DAY ? `No payment has matched since ${last ?? 'the rule was added'}. If the bank changed its wording, delete this rule and add it again.` : null,
    }
  })
}

export const housing = new Hono<{ Bindings: Env }>()
const today = () => new Date().toISOString().slice(0, 10)

housing.get('/api/bill-rules', async (c) => c.json(await loadBills(c.env.DB, today())))

/** The payments the search can offer, or null before the first sync. Each sync saves them, because waiting for SimpleFIN on the page took too long. */
async function saved(db: D1Database): Promise<Line[] | null> {
  const r = await db.prepare("SELECT value FROM settings WHERE key = 'bill_candidates'").first<{ value: string }>()
  return r ? JSON.parse(r.value) : null
}
/** `off`: the accounts whose own transactions are not kept. Older lines stay until KEEP_DAYS, unless the account is gone or the bank reissued the line under a new id. */
export async function saveCandidates(db: D1Database, lines: Line[], off: Set<string>, today: string) {
  const fresh = lines.filter((l) => l.cents >= BIG || LIKELY.test(l.description)), ago = (d: string) => (Date.parse(today) - Date.parse(d)) / DAY
  const old = (await saved(db) ?? []).filter((o) => off.has(o.account) && ago(o.date) <= KEEP_DAYS && !fresh.some((l) => l.id === o.id || (l.account === o.account && l.cents === o.cents && l.description === o.description && Math.abs(Date.parse(l.date) - Date.parse(o.date)) <= 2 * DAY)))
  await db.prepare("INSERT INTO settings(key, value) VALUES ('bill_candidates', ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value").bind(JSON.stringify([...fresh, ...old])).run()
}
const NOT_YET = 'No payments have been collected yet. Open Transactions, press Sync now, then try again.'

// { search? } -> [{ account, name, pattern, payments }]: payments that look like housing, or contain the search text, grouped by wording. Nothing is saved.
housing.post('/api/bill-rules/find', async (c) => {
  const b = (await c.req.json().catch(() => null)) as { search?: unknown } | null, search = typeof b?.search === 'string' ? b.search.trim() : ''
  const lines = await saved(c.env.DB)
  if (!lines) return c.json({ error: NOT_YET }, 409)
  const groups = new Map<string, { account: string; name: string; pattern: string; payments: { date: string; description: string; amount: number }[] }>()
  for (const l of lines.sort((x, y) => (x.date < y.date ? 1 : -1))) {
    if (search ? !has(l.description, search) : !LIKELY.test(l.description)) continue
    const words = l.description.split(/\s+/), n = words.findIndex((w) => /\d/.test(w)), stem = words.slice(0, n < 0 ? undefined : n).join(' ') // reference numbers change every month
    const pattern = stem.length >= 5 && has(l.description, stem) ? stem.slice(0, 200) : l.description.slice(0, 200), key = `${l.account} ${pattern.toLowerCase()}`
    if (!groups.has(key)) groups.set(key, { account: l.account, name: l.name, pattern, payments: [] })
    groups.get(key)!.payments.push({ date: l.date, description: l.description, amount: l.cents / 100 })
  }
  return c.json([...groups.values()].slice(0, 30))
})

// { simplefin_account_id, pattern, kind: 'Rent' | 'Mortgage' } -> { id, matched }. Saves nothing unless a payment matches, so a typo cannot be saved.
housing.post('/api/bill-rules', async (c) => {
  const b = ((await c.req.json().catch(() => null)) ?? {}) as Record<string, unknown>, db = c.env.DB
  const pattern = typeof b.pattern === 'string' ? b.pattern.trim() : '', account = b.simplefin_account_id, kind = typeof b.kind === 'string' && Object.hasOwn(KINDS, b.kind) ? KINDS[b.kind]! : null
  if (pattern.length < 3 || pattern.length > 200) return c.json({ error: 'Description text must be 3 to 200 characters.' }, 400)
  if (typeof account !== 'string' || !account) return c.json({ error: 'Choose an account.' }, 400)
  if (!kind) return c.json({ error: 'Choose Rent or Mortgage.' }, 400)
  const lines = await saved(db)
  if (!lines) return c.json({ error: NOT_YET }, 409)
  const rules = (await db.prepare('SELECT id, simplefin_account_id, pattern, category, sub_category FROM bill_rules ORDER BY id').all<BillRule>()).results
  const draft = { id: 0, simplefin_account_id: account, pattern, category: kind[0], sub_category: kind[1] }
  const found = matchBills([...rules, draft], lines).filter((p) => p.rule_id === 0)
  if (!found.length) return c.json({ error: `No collected payment from that account contains "${pattern}", or another rule already counts it.` }, 400)
  const id = Number((await db.prepare('INSERT INTO bill_rules(simplefin_account_id, pattern, category, sub_category) VALUES (?, ?, ?, ?)').bind(account, pattern, ...kind).run()).meta.last_row_id)
  await db.batch(storeBills(db, found.map((p) => ({ ...p, rule_id: id }))))
  return c.json({ id, matched: found.length }, 201)
})

housing.delete('/api/bill-rules/:id', async (c) => {
  const [, r] = await c.env.DB.batch(['DELETE FROM bill_payments WHERE rule_id = ?', 'DELETE FROM bill_rules WHERE id = ?'].map((q) => c.env.DB.prepare(q).bind(c.req.param('id'))))
  return r!.meta.changes ? c.json({ ok: true }) : c.json({ error: 'not found' }, 404)
})
