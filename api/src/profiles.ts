import { Hono } from 'hono'
import type { Env } from './env'

// One household = one profile = one D1 database. The login's email picks the database, and every route then runs against it unchanged
// (c.env.DB is swapped), so a profile cannot read another's rows: they are in a different database, not behind a filter that could be forgotten.
// The profiles and members tables live in the primary database (binding DB). Vendor rules are shared: they are read from the primary (env.SHARED).

const BINDING = /^DB(_[A-Z0-9]+)?$/ // only database bindings, never a secret or another env entry

/** The rules database: the primary one, shared by every profile. */
export const sharedDb = (e: { DB: D1Database; SHARED?: D1Database }) => e.SHARED ?? e.DB

export type Profile = { id: string; name: string; binding: string }

export async function profileFor(primary: D1Database, email: string): Promise<Profile | null> {
  return primary.prepare('SELECT p.id, p.name, p.binding FROM members m JOIN profiles p ON p.id = m.profile_id WHERE m.email = ?').bind(email).first<Profile>()
}

export const profile = new Hono<{ Bindings: Env; Variables: { profile: Profile | null; email: string } }>()

// After the Access check. No email on the token (a service token) or no profile for it: no data. Dev bypass: X-Dev-Email picks a profile, none means the primary database.
profile.use('/api/*', async (c, next) => {
  const email = c.get('email')
  if (c.env.DEV_BYPASS_AUTH === '1' && !email) { c.set('profile', null); return next() }
  const p = email ? await profileFor(c.env.DB, email) : null
  const db = p && BINDING.test(p.binding) ? (p.binding === 'DB' ? c.env.DB : c.env[p.binding as `DB_${string}`]) : undefined
  if (!p || !db) return c.json({ error: 'no profile for this login' }, 403)
  c.set('profile', p)
  c.env = { ...c.env, DB: db, SHARED: c.env.DB, ...(p.binding === 'DB' ? {} : { SIMPLEFIN_ACCESS_URL: undefined }) } // the SimpleFIN secret belongs to the primary profile only
  return next()
})

// Who the app is showing, for the header.
profile.get('/api/me', (c) => c.json({ email: c.get('email') || null, profile: c.get('profile')?.name ?? null }))
