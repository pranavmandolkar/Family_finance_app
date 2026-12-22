import { Hono } from 'hono'
import type { Env } from './env'
import { sharedDb } from './profiles'
import { categorizer, isExpense, RuleError, type Mapping, type Rule } from './importer/categorize'

// The Category Management screen's API: vendor rules and manual mappings, and the categorizer built from them for uploads and syncs.

const text = (v: unknown) => (typeof v === 'string' ? v.trim() : '')
const orNull = (v: unknown) => text(v) || null

/** Vendor rules come from `rulesDb` (the shared one), manual mappings from this profile's own `db`. */
export async function loadCategorizer(db: D1Database, rulesDb = db, candidate?: Rule) {
  const [rules, maps] = await Promise.all([
    rulesDb.prepare('SELECT pattern, category, subcategory FROM vendor_rules ORDER BY id').all<Rule>(),
    db.prepare('SELECT description, category, subcategory FROM manual_mappings').all<Mapping>(),
  ])
  return categorizer(candidate ? [...rules.results, candidate] : rules.results, maps.results) // a new rule is appended last, as POST /api/rules stores it
}

/** The rule to store, or the message for a 400. A pattern that is not a valid regex would stop every later upload, so it is refused here. */
function parseRule(b: Record<string, unknown>): Rule | string {
  const pattern = text(b.pattern)
  if (!pattern) return 'Pattern is required.'
  try { new RegExp(pattern, 'i') } catch { return `"${pattern}" is not a valid pattern.` }
  return { pattern, category: orNull(b.category), subcategory: orNull(b.subcategory) }
}
/**
 * Re-run the categorizer over every stored transaction, as the old app did after each saved rule or mapping. Only rows that change are
 * written, in one batch. Returns how many changed.
 */
type Stored = { id: string; description: string; category: string | null; amount_cents: number; is_return: number; enhanced_category: string | null; sub_category: string | null; is_expense: number }
const STORED = 'SELECT id, description, category, amount_cents, is_return, enhanced_category, sub_category, is_expense FROM transactions'
/** The rows whose stored category, sub-category or expense flag differ from what `run` gives them, with the new values. */
function changes(run: ReturnType<typeof categorizer>, rows: Stored[]) {
  return rows.flatMap((t) => {
    const c = run(t.description, t.category)
    const expense = isExpense(t.amount_cents, !!t.is_return, c) ? 1 : 0
    return c.enhancedCategory === t.enhanced_category && c.subCategory === t.sub_category && expense === t.is_expense ? [] : [{ t, c, expense }]
  })
}
export async function recategorize(db: D1Database, rulesDb = db): Promise<number> {
  const [run, all] = await Promise.all([loadCategorizer(db, rulesDb), db.prepare(STORED).all<Stored>()])
  const update = db.prepare('UPDATE transactions SET enhanced_category=?, sub_category=?, is_expense=? WHERE id=?')
  const stmts = changes(run, all.results).map(({ t, c, expense }) => update.bind(c.enhancedCategory, c.subCategory, expense, t.id))
  if (stmts.length) await db.batch(stmts)
  return stmts.length
}
/** Run a change, then recategorize. A stored rule that is no longer a valid pattern (RuleError) is reported, not a 500. */
const after = async (c: { json: (b: unknown, s?: 400) => Response; env: Env }, ok: Record<string, unknown>, status: 200 | 201 = 200) => {
  try { return c.json({ ...ok, recategorized: await recategorize(c.env.DB, sharedDb(c.env)) }, status as never) } catch (e) {
    if (e instanceof RuleError) return c.json({ error: `Saved, but ${e.message} Transactions were not re-categorized.` }, 400)
    throw e
  }
}

const body = async (c: { req: { json: () => Promise<unknown> } }) => {
  const b = await c.req.json().catch(() => null)
  return b && typeof b === 'object' && !Array.isArray(b) ? (b as Record<string, unknown>) : null
}

export const rules = new Hono<{ Bindings: Env }>()

rules.get('/api/rules', async (c) => {
  const [r, m] = await Promise.all([
    sharedDb(c.env).prepare('SELECT id, pattern, category, subcategory FROM vendor_rules ORDER BY id').all(),
    c.env.DB.prepare('SELECT description, category, subcategory FROM manual_mappings ORDER BY description').all(),
  ])
  return c.json({ rules: r.results, mappings: m.results })
})

// A pattern that matches an existing one ignoring case is refused (409), as the app warns.
async function dupe(db: D1Database, pattern: string, exceptId = -1) {
  const { results } = await db.prepare('SELECT id, pattern FROM vendor_rules').all<{ id: number; pattern: string }>()
  return results.some((r) => r.id !== exceptId && r.pattern.toUpperCase() === pattern.toUpperCase())
}

rules.post('/api/rules', async (c) => {
  const b = await body(c)
  const rule = b ? parseRule(b) : 'bad request'
  if (typeof rule === 'string') return c.json({ error: rule }, 400)
  if (await dupe(sharedDb(c.env), rule.pattern)) return c.json({ error: `A rule for "${rule.pattern}" already exists.` }, 409)
  const r = await sharedDb(c.env).prepare('INSERT INTO vendor_rules(pattern, category, subcategory) VALUES (?, ?, ?)').bind(rule.pattern, rule.category, rule.subcategory).run()
  return after(c, { id: r.meta.last_row_id }, 201)
})

rules.put('/api/rules/:id', async (c) => {
  const id = Number(c.req.param('id'))
  const b = await body(c)
  const rule = b ? parseRule(b) : 'bad request'
  if (typeof rule === 'string') return c.json({ error: rule }, 400)
  if (await dupe(sharedDb(c.env), rule.pattern, id)) return c.json({ error: `A rule for "${rule.pattern}" already exists.` }, 409)
  const r = await sharedDb(c.env).prepare('UPDATE vendor_rules SET pattern=?, category=?, subcategory=? WHERE id=?').bind(rule.pattern, rule.category, rule.subcategory, id).run()
  return r.meta.changes ? after(c, { ok: true }) : c.json({ error: 'not found' }, 404)
})

rules.delete('/api/rules/:id', async (c) => {
  const r = await sharedDb(c.env).prepare('DELETE FROM vendor_rules WHERE id=?').bind(Number(c.req.param('id'))).run()
  return r.meta.changes ? after(c, { ok: true }) : c.json({ error: 'not found' }, 404)
})

// Set the category of one exact description. Saving again replaces it (the old file's last duplicate won).
rules.put('/api/mappings', async (c) => {
  const b = await body(c)
  const description = text(b?.description)
  if (!b || !description) return c.json({ error: 'Description is required.' }, 400)
  await c.env.DB.prepare(
    'INSERT INTO manual_mappings(description, category, subcategory) VALUES (?, ?, ?) ON CONFLICT(description) DO UPDATE SET category = excluded.category, subcategory = excluded.subcategory',
  ).bind(description, orNull(b.category), orNull(b.subcategory)).run()
  return after(c, { ok: true })
})

rules.delete('/api/mappings', async (c) => {
  const r = await c.env.DB.prepare('DELETE FROM manual_mappings WHERE description=?').bind(c.req.query('description') ?? '').run()
  return r.meta.changes ? after(c, { ok: true }) : c.json({ error: 'not found' }, 404)
})

const firstWord = (d: string) => d.split(/[^A-Za-z0-9]/).find(Boolean)

// Test Categorization: what a description would get, and from what. `source` is the mapping, or the first rule that matches (the pattern),
// and is only given when something was assigned. `similar` = up to 5 stored transactions that contain the description's first word.
rules.get('/api/rules/test', async (c) => {
  const description = c.req.query('description') ?? ''
  if (!description.trim()) return c.json({ error: 'Enter a description.' }, 400)
  try {
    const [run, rs, ms] = await Promise.all([
      loadCategorizer(c.env.DB, sharedDb(c.env)),
      sharedDb(c.env).prepare('SELECT pattern FROM vendor_rules ORDER BY id').all<{ pattern: string }>(),
      c.env.DB.prepare('SELECT 1 AS x FROM manual_mappings WHERE description = ?').bind(description).first(),
    ])
    const got = run(description, 'Uncategorized') // the app tests with a bank category of "Uncategorized"
    const rule = rs.results.find((r) => new RegExp(r.pattern, 'i').test(description))?.pattern ?? null
    const word = firstWord(description)
    const similar = word
      ? (await c.env.DB.prepare('SELECT date, description, enhanced_category, sub_category, amount_cents FROM transactions ORDER BY date DESC, rowid DESC').all<{
        date: string; description: string; enhanced_category: string | null; sub_category: string | null; amount_cents: number }>())
        .results.filter((t) => t.description.toLowerCase().includes(word.toLowerCase())).slice(0, 5)
        .map((t) => ({ date: t.date, description: t.description, category: t.enhanced_category, sub_category: t.sub_category, amount: t.amount_cents / 100 }))
      : []
    return c.json({ original: got.categoryGroup, category: got.ruleCategory, subcategory: got.ruleSubCategory, source: got.ruleCategory === null ? null : ms ? 'mapping' : rule ? 'rule' : null, rule: ms ? null : rule, similar })
  } catch (e) {
    if (e instanceof RuleError) return c.json({ error: e.message }, 400)
    throw e
  }
})

// The inbox: expenses no rule or mapping categorizes, grouped by the first word of the description (the suggested pattern), biggest total first.
rules.get('/api/rules/inbox', async (c) => {
  try {
    const [run, all] = await Promise.all([loadCategorizer(c.env.DB, sharedDb(c.env)), c.env.DB.prepare(`${STORED} WHERE is_expense = 1 ORDER BY date DESC, rowid DESC`).all<Stored>()])
    const groups = new Map<string, { pattern: string; count: number; total: number; sample: string[] }>()
    let rows = 0
    for (const t of all.results) {
      if (run(t.description, t.category).ruleCategory !== null) continue
      rows++
      const w = firstWord(t.description)
      if (!w) continue
      const g = groups.get(w.toUpperCase()) ?? groups.set(w.toUpperCase(), { pattern: w.toUpperCase(), count: 0, total: 0, sample: [] }).get(w.toUpperCase())!
      g.count++; g.total += t.amount_cents / 100
      if (g.sample.length < 3 && !g.sample.includes(t.description)) g.sample.push(t.description)
    }
    return c.json({ rows, groups: [...groups.values()].sort((a, b) => b.total - a.total || (a.pattern < b.pattern ? -1 : 1)).slice(0, 50) })
  } catch (e) {
    if (e instanceof RuleError) return c.json({ error: e.message }, 400)
    throw e
  }
})

// { pattern, category, subcategory } -> what saving this rule would do, without saving it. The rule is appended last and the same diff that
// recategorize() writes is counted, so `willChange` is exactly the number POST /api/rules would report. `alreadyHandled` = matches that stay as they are.
rules.post('/api/rules/preview', async (c) => {
  const b = await body(c)
  const rule = b ? parseRule(b) : 'bad request'
  if (typeof rule === 'string') return c.json({ error: rule }, 400)
  try {
    const [run, all] = await Promise.all([loadCategorizer(c.env.DB, sharedDb(c.env), rule), c.env.DB.prepare(`${STORED} ORDER BY date DESC, rowid DESC`).all<Stored>()])
    const re = new RegExp(rule.pattern, 'i')
    const changed = changes(run, all.results), ids = new Set(changed.map((x) => x.t.id))
    const matched = all.results.filter((t) => re.test(t.description))
    return c.json({
      willChange: changed.length, alreadyHandled: matched.filter((t) => !ids.has(t.id)).length, matched: matched.length, total: all.results.length,
      sample: [...new Set(changed.map((x) => x.t.description))].slice(0, 5),
    })
  } catch (e) {
    if (e instanceof RuleError) return c.json({ error: e.message }, 400)
    throw e
  }
})
