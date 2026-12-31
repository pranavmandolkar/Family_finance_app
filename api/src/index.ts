import { Hono } from 'hono'
import { verifyWithJwks } from 'hono/jwt'
import type { Env } from './env'
import { accounts } from './accounts'
import { banks } from './banks'
import { actualIncome, income, loadIncome } from './income'
import { inputs } from './inputs'
import { networth } from './networth'
import { profile } from './profiles'
import { rules } from './rules'
import { runSync, simplefin } from './simplefin'
import { transactions } from './transactions'
import { upload } from './upload'
import { shared } from './shared'
import { prepaid } from './prepaid'
import { trips } from './trips'
import { housing } from './housing'

export const app = new Hono<{ Bindings: Env; Variables: { email: string } }>()

app.get('/api/health', (c) => c.json({ ok: true }))

// Access signs people in with a cookie, so a page on another site could make the browser send writes. Refuse them: writes must be JSON
// (which a cross-site page cannot send without a CORS preflight we never allow) and, if the browser says where they came from, from this host
// or from an origin listed in ALLOWED_ORIGINS (comma-separated, exact match: the dev server, or a separate Pages site).
app.use('/api/*', async (c, next) => {
  if (c.req.method !== 'GET' && c.req.method !== 'HEAD') {
    const origin = c.req.header('Origin')
    const allowed = (c.env.ALLOWED_ORIGINS ?? '').split(',').map((o) => o.trim()).filter(Boolean)
    const host = (() => { try { return new URL(origin!).host } catch { return null } })() // "null" and malformed origins are foreign
    if (origin && !allowed.includes(origin) && host !== c.req.header('Host')) return c.json({ error: 'cross-site request refused' }, 403)
    if (c.req.method !== 'DELETE' && !c.req.header('Content-Type')?.startsWith('application/json')) return c.json({ error: 'JSON required' }, 415)
  }
  return next()
})

// Cloudflare Access puts a signed JWT in Cf-Access-Jwt-Assertion. Check it here too: the workers.dev URL must not be a way around Access.
app.use('/api/*', async (c, next) => {
  const { ACCESS_TEAM_DOMAIN: team, ACCESS_AUD: aud, DEV_BYPASS_AUTH } = c.env
  if (DEV_BYPASS_AUTH === '1') { c.set('email', c.req.header('X-Dev-Email') ?? ''); return next() } // only ever set in the untracked .dev.vars
  if (!team || !aud) return c.json({ error: 'auth not configured' }, 500) // fail closed
  const iss = `https://${team}`
  const token = c.req.header('Cf-Access-Jwt-Assertion') // the bare JWT: hono/jwk would insist on "Bearer <jwt>", which Access does not send
  if (!token) return c.json({ error: 'unauthorized' }, 401)
  try {
    const claims = await verifyWithJwks(token, { jwks_uri: `${iss}/cdn-cgi/access/certs`, verification: { iss, aud }, allowedAlgorithms: ['RS256'] })
    c.set('email', typeof claims.email === 'string' ? claims.email : '') // a service token has none, and gets no profile
  } catch {
    return c.json({ error: 'unauthorized' }, 401)
  }
  return next()
})

app.route('/', profile) // picks the profile's database from the email; every route below then runs against it

// Rows in the shape the web screens already use, from the `spending` view: rows the importer flagged as expenses (using the app's own filter), at the
// household's share of a shared bill and one part a month of a prepaid one, plus what friends paid for and rent or mortgage paid from checking.
app.get('/api/transactions', async (c) => {
  const { results } = await c.env.DB.prepare(
    'SELECT date, description, amount_cents, enhanced_category, sub_category FROM spending ORDER BY date, id',
  ).all<{ date: string; description: string; amount_cents: number; enhanced_category: string | null; sub_category: string | null }>()
  return c.json(results.map((r) => ({
    Date: r.date, Description: r.description, Amount: r.amount_cents / 100,
    Enhanced_Category: r.enhanced_category, Sub_Category: r.sub_category,
  })))
})

app.get('/api/net-worth', async (c) => {
  const [accounts, balances] = await c.env.DB.batch([
    c.env.DB.prepare('SELECT id, bank_name, account_type, owner FROM accounts ORDER BY id'),
    c.env.DB.prepare('SELECT account_id, month, balance_cents FROM balances ORDER BY month, id'),
  ])
  return c.json({
    accounts: accounts.results,
    balances: (balances.results as { account_id: string; month: string; balance_cents: number }[])
      .map((b) => ({ account_id: b.account_id, month: b.month, balance: b.balance_cents / 100 })),
  })
})

// Everything the Overview needs in one response, so the page can never show live inputs next to demo expenses.
app.get('/api/overview', async (c) => {
  const inc = await loadIncome(c.env.DB)
  const [items, expenses] = await c.env.DB.batch([
    c.env.DB.prepare('SELECT kind, person, amount_cents, frequency, category, payment_type, start_month, end_month FROM recurring_items ORDER BY kind, rowid'),
    c.env.DB.prepare('SELECT date, description, amount_cents, enhanced_category, prepaid FROM spending ORDER BY date, id'),
  ])
  const inputs: Record<'income' | 'payments' | 'adjustments' | 'budget', unknown[]> = { income: [], payments: [], adjustments: [], budget: [] }
  const list = { income: 'income', payment: 'payments', adjustment: 'adjustments', budget: 'budget' } as const
  for (const r of items.results as { kind: keyof typeof list; person: string | null; amount_cents: number; frequency: string | null; category: string | null; payment_type: string | null; start_month: string | null; end_month: string | null }[])
    inputs[list[r.kind]].push({ amount: r.amount_cents / 100, frequency: r.frequency ?? '', category: r.category, payment_type: r.payment_type, start_month: r.start_month, end_month: r.end_month, ...(r.kind === 'income' ? { person: r.person } : {}) })
  return c.json({
    inputs: { ...inputs, actual_income: actualIncome(inc.rules, inc.deposits, inc.persons, new Date().toISOString().slice(0, 10)) },
    expenses: (expenses.results as { date: string; description: string; amount_cents: number; enhanced_category: string | null; prepaid: number }[])
      .map((r) => ({ Date: r.date, Description: r.description, Amount: r.amount_cents / 100, Enhanced_Category: r.enhanced_category, ...(r.prepaid ? { Prepaid: true } : {}) })),
  })
})

app.route('/', inputs)
app.route('/', income)
app.route('/', transactions)
app.route('/', prepaid)
app.route('/', trips)
app.route('/', housing)
app.route('/', rules)
app.route('/', upload)
app.route('/', simplefin)
app.route('/', banks)
app.route('/', accounts)
app.route('/', networth)
app.route('/', shared)

// Cron Trigger (wrangler.jsonc). Throwing on a failed sync marks the run failed in the Cloudflare dashboard; the reason is also stored for the app.
export default {
  fetch: app.fetch,
  scheduled: (_event: ScheduledController, env: Env, ctx: ExecutionContext) =>
    ctx.waitUntil(runSync(env).then((s) => { if (!s.ok) throw new Error(s.error) })),
}
