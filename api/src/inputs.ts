import { Hono } from 'hono'
import type { Env } from './env'

// The Inputs screen's API: income sources, recurring payments, monthly budget, one-time adjustments (all rows of recurring_items), and the
// custom category lists. Rules are the Streamlit forms' own: positive amount, a required name, "General" when no sub-category is given.

const KINDS = { income: 'income', payments: 'payment', budget: 'budget', adjustments: 'adjustment' } as const
type Route = keyof typeof KINDS
const FREQ: Record<Route, string[]> = {
  income: ['Monthly', 'Bi-weekly', 'Weekly', 'Yearly'], // no Quarterly for income, as in the app
  payments: ['Monthly', 'Bi-weekly', 'Weekly', 'Yearly', 'Quarterly'],
  budget: ['Monthly', 'Bi-weekly', 'Weekly', 'Yearly', 'Quarterly'],
  adjustments: ['One-Time', 'Monthly', 'Bi-weekly', 'Weekly', 'Yearly', 'Quarterly'],
}
export const RECURRING_DEFAULT = ['Day care', 'India', 'Loan', 'Mortgage', 'Savings', 'Utilities']
export const BUDGET_DEFAULT = ['Day care', 'Dining', 'Entertainment', 'Healthcare', 'India', 'Loan', 'Rent', 'Shopping', 'Transportation', 'Utilities']
type Custom = { recurring_categories: string[]; budget_categories: string[]; subcategories: Record<string, string[]> }

const text = (v: unknown) => (typeof v === 'string' ? v.trim() : '')
const isDay = (v: unknown): v is string => typeof v === 'string' && /^\d{4}-\d{2}-\d{2}$/.test(v) && new Date(`${v}T00:00:00Z`).toISOString().slice(0, 10) === v

type Row = { description: string | null; person: string | null; income_source: string | null; amount_cents: number; frequency: string; category: string | null; sub_category: string | null; payment_type: string | null; start_month: string; end_month: string | null }

/** Returns the row to store, or the message to send back with a 400. */
export function parseItem(route: Route, b: Record<string, unknown>): Row | string {
  const amount = b.amount
  if (typeof amount !== 'number' || !Number.isFinite(amount) || amount <= 0 || amount > 1e9) return 'Amount must be a number greater than 0.'
  if (typeof b.frequency !== 'string' || !FREQ[route].includes(b.frequency)) return `Frequency must be one of: ${FREQ[route].join(', ')}.`
  if (!isDay(b.start_month)) return 'Start month must be a date (YYYY-MM-DD).'
  if (b.end_month != null && !isDay(b.end_month)) return 'End month must be a date (YYYY-MM-DD), or empty for no end.'
  const row: Row = { description: null, person: null, income_source: null, amount_cents: Math.round(amount * 100), frequency: b.frequency, category: null, sub_category: null, payment_type: null, start_month: b.start_month, end_month: (b.end_month as string | null | undefined) ?? null }
  if (route === 'income') {
    row.person = text(b.person)
    if (!row.person) return 'Person is required.'
    row.income_source = text(b.income_source) || row.person // the app's default
    return row
  }
  row.description = text(b.description)
  if (!row.description) return 'Description is required.'
  row.category = text(b.category) || null
  if (route !== 'adjustments' && !row.category) return 'Category is required.'
  row.sub_category = text(b.sub_category) || 'General'
  if (route !== 'adjustments') {
    const type = b.payment_type ?? 'Fixed'
    if (type !== 'Fixed' && type !== 'Variable') return 'Payment type must be Fixed or Variable.'
    row.payment_type = type
  }
  return row
}

const COLS = 'description, person, income_source, amount_cents, frequency, category, sub_category, payment_type, start_month, end_month'
const vals = (r: Row) => [r.description, r.person, r.income_source, r.amount_cents, r.frequency, r.category, r.sub_category, r.payment_type, r.start_month, r.end_month]

async function customCategories(db: D1Database): Promise<Custom> {
  const r = await db.prepare("SELECT value FROM settings WHERE key = 'custom_categories'").first<{ value: string }>()
  const c = r ? (JSON.parse(r.value) as Partial<Custom>) : {}
  return { recurring_categories: c.recurring_categories ?? [], budget_categories: c.budget_categories ?? [], subcategories: c.subcategories ?? (r ? {} : { 'Day care': ['Day care'] }) }
}
const sorted = (xs: string[]) => [...new Set(xs)].sort() // code-point order, like Python's sorted()
const lists = (c: Custom) => ({ recurring: sorted([...RECURRING_DEFAULT, ...c.recurring_categories]), budget: sorted([...BUDGET_DEFAULT, ...c.budget_categories]) })

export const inputs = new Hono<{ Bindings: Env }>()

inputs.get('/api/inputs', async (c) => {
  const { results } = await c.env.DB.prepare(`SELECT kind, id, ${COLS} FROM recurring_items ORDER BY rowid`).all<Row & { kind: string; id: string }>()
  const out: Record<string, unknown[]> = { income: [], payments: [], budget: [], adjustments: [] }
  for (const r of results) {
    const route = (Object.keys(KINDS) as Route[]).find((k) => KINDS[k] === r.kind)!
    const { kind: _kind, amount_cents, ...rest } = r
    out[route].push({ ...rest, amount: amount_cents / 100 })
  }
  const custom = await customCategories(c.env.DB)
  return c.json({ ...out, categories: { ...lists(custom), subcategories: custom.subcategories } })
})

const routeOf = (s: string): Route | null => (s in KINDS ? (s as Route) : null)
const body = async (c: { req: { json: () => Promise<unknown> } }) => {
  const b = await c.req.json().catch(() => null)
  return b && typeof b === 'object' && !Array.isArray(b) ? (b as Record<string, unknown>) : null
}

inputs.post('/api/inputs/:route', async (c) => {
  const route = routeOf(c.req.param('route'))
  const b = await body(c)
  if (!route || !b) return c.json({ error: 'bad request' }, 400)
  const row = parseItem(route, b)
  if (typeof row === 'string') return c.json({ error: row }, 400)
  const id = `${KINDS[route]}_${crypto.randomUUID().slice(0, 8)}` // the app's index-based ids can repeat after a delete
  await c.env.DB.prepare(`INSERT INTO recurring_items(kind, id, ${COLS}) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`).bind(KINDS[route], id, ...vals(row)).run()
  return c.json({ id }, 201)
})

inputs.put('/api/inputs/:route/:id', async (c) => {
  const route = routeOf(c.req.param('route'))
  const b = await body(c)
  if (!route || !b) return c.json({ error: 'bad request' }, 400)
  const row = parseItem(route, b)
  if (typeof row === 'string') return c.json({ error: row }, 400)
  const r = await c.env.DB.prepare(
    'UPDATE recurring_items SET description=?, person=?, income_source=?, amount_cents=?, frequency=?, category=?, sub_category=?, payment_type=?, start_month=?, end_month=? WHERE kind=? AND id=?',
  ).bind(...vals(row), KINDS[route], c.req.param('id')).run()
  return r.meta.changes ? c.json({ ok: true }) : c.json({ error: 'not found' }, 404)
})

inputs.delete('/api/inputs/:route/:id', async (c) => {
  const route = routeOf(c.req.param('route'))
  if (!route) return c.json({ error: 'bad request' }, 400)
  const r = await c.env.DB.prepare('DELETE FROM recurring_items WHERE kind=? AND id=?').bind(KINDS[route], c.req.param('id')).run()
  return r.meta.changes ? c.json({ ok: true }) : c.json({ error: 'not found' }, 404)
})

// Add a custom category ({ type: 'recurring' | 'budget', name }) or sub-category ({ type: 'sub', category, name }). Existing names: 409, as the app warns.
inputs.post('/api/categories', async (c) => {
  const b = await body(c)
  const name = text(b?.name)
  if (!b || !name) return c.json({ error: 'Name is required.' }, 400)
  const custom = await customCategories(c.env.DB)
  const all = lists(custom)
  if (b.type === 'recurring' || b.type === 'budget') {
    if (all[b.type].includes(name)) return c.json({ error: `'${name}' already exists.` }, 409)
    custom[b.type === 'recurring' ? 'recurring_categories' : 'budget_categories'].push(name)
  } else if (b.type === 'sub') {
    const category = text(b.category)
    if (![...all.recurring, ...all.budget].includes(category)) return c.json({ error: 'Pick an existing category.' }, 400)
    const subs = (custom.subcategories[category] ??= [])
    if (subs.includes(name)) return c.json({ error: `'${name}' already exists under '${category}'.` }, 409)
    subs.push(name)
  } else return c.json({ error: 'bad request' }, 400)
  await c.env.DB.prepare("INSERT INTO settings(key, value) VALUES ('custom_categories', ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value").bind(JSON.stringify(custom)).run()
  return c.json({ ok: true }, 201)
})
