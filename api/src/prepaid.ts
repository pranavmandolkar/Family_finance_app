import { Hono } from 'hono'
import type { Env } from './env'
import { cents, isDay } from './shared'

// Charges paid up front for several months. The `spending` view does the spreading (migration 0010); this only stores the plan.
export const prepaid = new Hono<{ Bindings: Env }>()

// { id, start, end, cancelled: day | null, refund } -> { ok }. `cancelled` is the last day covered; `refund` is the household's part, in dollars.
prepaid.put('/api/prepaid', async (c) => {
  const b = ((await c.req.json().catch(() => null)) ?? {}) as Record<string, unknown>
  const day = (v: unknown) => (typeof v === 'string' && isDay(v) ? v : null)
  const start = day(b.start), end = day(b.end), cancelled = b.cancelled == null ? null : day(b.cancelled), refund = cents(b.refund ?? 0)
  if (typeof b.id !== 'string' || !start || !end || end < start) return c.json({ error: 'Enter a start date, and an end date on or after it.' }, 400)
  if (end >= `${Number(start.slice(0, 4)) + 10}${start.slice(4)}`) return c.json({ error: 'A payment can be spread over at most 10 years.' }, 400)
  if (b.cancelled != null && (!cancelled || cancelled < start || cancelled > end)) return c.json({ error: 'The last day covered must be between the start and end dates.' }, 400)
  if (refund === null) return c.json({ error: 'The refund must be zero or more.' }, 400)
  if (refund && !cancelled) return c.json({ error: 'A refund needs the last day covered.' }, 400)
  const t = await c.env.DB.prepare('SELECT t.is_expense, MIN(COALESCE(s.share_cents, t.amount_cents), t.amount_cents) AS cost FROM transactions t LEFT JOIN shares s ON s.transaction_id = t.id WHERE t.id = ?')
    .bind(b.id).first<{ is_expense: number; cost: number }>()
  if (!t) return c.json({ error: 'That transaction is no longer there. Reload and try again.' }, 404)
  if (!t.is_expense || t.cost <= 0) return c.json({ error: 'That transaction is not counted as spending, so there is nothing to spread.' }, 400)
  if (refund > t.cost) return c.json({ error: 'The refund cannot be more than what you paid.' }, 400)
  await c.env.DB.prepare(`INSERT INTO prepaid(transaction_id, start_date, end_date, cancelled_on, refund_cents) VALUES (?, ?, ?, ?, ?)
    ON CONFLICT(transaction_id) DO UPDATE SET start_date = excluded.start_date, end_date = excluded.end_date, cancelled_on = excluded.cancelled_on, refund_cents = excluded.refund_cents`)
    .bind(b.id, start, end, cancelled, refund).run()
  return c.json({ ok: true })
})

prepaid.delete('/api/prepaid/:id', async (c) => {
  await c.env.DB.prepare('DELETE FROM prepaid WHERE transaction_id = ?').bind(c.req.param('id')).run()
  return c.json({ ok: true })
})
