// Test helper: a D1-shaped wrapper over Node's built-in SQLite, with the real migrations applied, so tests run the real SQL.
import { readdirSync, readFileSync } from 'node:fs'
import { DatabaseSync } from 'node:sqlite'

export function sqliteD1(): D1Database {
  const db = new DatabaseSync(':memory:')
  const dir = new URL('../migrations/', import.meta.url)
  for (const f of readdirSync(dir).sort()) db.exec(readFileSync(new URL(f, dir), 'utf8'))
  const stmt = (sql: string, args: unknown[] = []) => ({
    sql,
    bind: (...a: unknown[]) => stmt(sql, a),
    all: async () => ({ results: db.prepare(sql).all(...(args as never[])) }),
    first: async () => db.prepare(sql).get(...(args as never[])) ?? null,
    run: async () => {
      const r = db.prepare(sql).run(...(args as never[]))
      return { meta: { changes: Number(r.changes), last_row_id: Number(r.lastInsertRowid) } } // like D1's meta
    },
  })
  return { prepare: (sql: string) => stmt(sql), exec: async (sql: string) => { db.exec(sql); return { count: 0, duration: 0 } }, batch: async (qs: ReturnType<typeof stmt>[]) => { // all or nothing, like D1's batch
    db.exec('BEGIN')
    try { const out = []; for (const q of qs) out.push(await (/^\s*select/i.test(q.sql) ? q.all() : q.run())); db.exec('COMMIT'); return out } catch (e) { db.exec('ROLLBACK'); throw e }
  } } as unknown as D1Database
}
