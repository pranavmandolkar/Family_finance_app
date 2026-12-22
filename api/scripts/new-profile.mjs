// Create a household profile: its own D1 database, its binding in wrangler.jsonc, and the emails allowed in.
//   node scripts/new-profile.mjs <slug> "<Display name>" email [email...]
// Then add the same emails to the Access policy, and `npm run deploy` (a new binding needs a deploy; adding emails later does not).
import { execFileSync } from 'node:child_process'
import { readFileSync, writeFileSync } from 'node:fs'

const [slug, name, ...emails] = process.argv.slice(2)
if (!/^[a-z0-9]{1,20}$/.test(slug ?? '') || !name || !emails.length || !emails.every((e) => /^[^\s@'"]+@[^\s@'"]+\.[^\s@'"]+$/.test(e)))
  { console.error('usage: node scripts/new-profile.mjs <slug a-z0-9> "<Display name>" email [email...]'); process.exit(1) }
const binding = `DB_${slug.toUpperCase()}`, dbName = `family-finance-${slug}`
const wr = (...a) => execFileSync('npx', ['wrangler', ...a], { encoding: 'utf8' })
const cfg = readFileSync('wrangler.jsonc', 'utf8')
const MARK = '// new-profile.mjs adds bindings above this line'
if (cfg.includes(`"${binding}"`)) { console.error(`${binding} already exists`); process.exit(1) }
if (!cfg.includes(MARK)) { console.error(`marker "${MARK}" is missing from wrangler.jsonc`); process.exit(1) }

const id = /"database_id":\s*"([0-9a-f-]{36})"/.exec(wr('d1', 'create', dbName))?.[1]
if (!id) { console.error('could not read the new database id'); process.exit(1) }
writeFileSync('wrangler.jsonc', cfg.replace(MARK, `{ "binding": "${binding}", "database_name": "${dbName}", "database_id": "${id}", "migrations_dir": "migrations" },\n    ${MARK}`))
wr('d1', 'migrations', 'apply', dbName, '--remote')
const q = (s) => `'${s.replaceAll("'", "''")}'`
wr('d1', 'execute', 'family-finance', '--remote', '-y', '--command',
  `INSERT INTO profiles(id, name, binding) VALUES (${q(slug)}, ${q(name)}, ${q(binding)}); ` + emails.map((e) => `INSERT INTO members(email, profile_id) VALUES (${q(e)}, ${q(slug)});`).join(' '))
console.log(`Profile "${name}" ready: database ${dbName}, binding ${binding}.\nNext: add ${emails.join(', ')} to the Access policy, then npm run deploy.`)
