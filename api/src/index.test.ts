import { afterEach, expect, test, vi } from 'vitest'
import { app } from './index'

const TEAM = 'acme.cloudflareaccess.com', AUD = 'aud-123'
const b64 = (x: ArrayBuffer | string) => Buffer.from(typeof x === 'string' ? x : new Uint8Array(x)).toString('base64url')
const TXN = { date: '2026-01-02', description: 'X', amount_cents: 1234, enhanced_category: 'Food', sub_category: null }
const ITEM = { kind: 'payment', amount_cents: 180000, frequency: null, category: 'Housing', start_month: null, end_month: '2026-12-31' }
// answers by what the query selects from, so each endpoint gets its own rows
const run = (sql: string) => ({ results: sql.includes('FROM recurring_items') ? [ITEM] : sql.includes('FROM transactions') ? [TXN] : [] })
const fakeDB = { prepare: (sql: string) => ({ all: async () => run(sql), sql, bind: () => ({ first: async () => ({ id: 'home', name: 'Home', binding: 'DB' }) }) }), batch: async (qs: { sql: string }[]) => qs.map((q) => run(q.sql)) }
const env = (o: object = {}) => ({ DB: fakeDB, ACCESS_TEAM_DOMAIN: TEAM, ACCESS_AUD: AUD, ...o })
afterEach(() => vi.unstubAllGlobals())

async function token(claims: object) {
  const pair = (await crypto.subtle.generateKey({ name: 'RSASSA-PKCS1-v1_5', modulusLength: 2048, publicExponent: new Uint8Array([1, 0, 1]), hash: 'SHA-256' }, true, ['sign', 'verify'])) as CryptoKeyPair
  const jwkPub = { ...(await crypto.subtle.exportKey('jwk', pair.publicKey)), kid: 'k1', alg: 'RS256', use: 'sig' }
  const head = b64(JSON.stringify({ alg: 'RS256', typ: 'JWT', kid: 'k1' })), body = b64(JSON.stringify(claims))
  const sig = await crypto.subtle.sign('RSASSA-PKCS1-v1_5', pair.privateKey, new TextEncoder().encode(`${head}.${body}`))
  vi.stubGlobal('fetch', async () => new Response(JSON.stringify({ keys: [jwkPub] })))
  return `${head}.${body}.${b64(sig)}`
}
const call = (e: object, jwt?: string) => app.request('/api/transactions', { headers: jwt ? { 'Cf-Access-Jwt-Assertion': jwt } : {} }, e)
const good = { iss: `https://${TEAM}`, aud: AUD, exp: Math.floor(Date.now() / 1000) + 600, email: 'a@example.com' }

test('no token: 401', async () => expect((await call(env())).status).toBe(401))
test('auth not configured: fails closed with 500', async () => expect((await call(env({ ACCESS_AUD: '' }))).status).toBe(500))
test('valid Access token: rows come back in the web screens shape, in dollars', async () => {
  const res = await call(env(), await token(good))
  expect(res.status).toBe(200)
  expect(await res.json()).toEqual([{ Date: '2026-01-02', Description: 'X', Amount: 12.34, Enhanced_Category: 'Food', Sub_Category: null }])
})
test('overview: inputs grouped by kind and the expense rows, in dollars, in one response', async () => {
  const res = await app.request('/api/overview', {}, env({ DEV_BYPASS_AUTH: '1' }))
  expect(await res.json()).toEqual({
    inputs: { income: [], payments: [{ amount: 1800, frequency: '', category: 'Housing', start_month: null, end_month: '2026-12-31' }], adjustments: [], budget: [], actual_income: [] },
    expenses: [{ Date: '2026-01-02', Description: 'X', Amount: 12.34, Enhanced_Category: 'Food' }],
  })
})
test('token for another Access app (wrong aud): 401', async () => expect((await call(env(), await token({ ...good, aud: 'other' }))).status).toBe(401))
test('wrong issuer: 401', async () => expect((await call(env(), await token({ ...good, iss: 'https://evil.example' }))).status).toBe(401))
test('expired token: 401', async () => expect((await call(env(), await token({ ...good, exp: 1 }))).status).toBe(401))
test('dev bypass works only when explicitly set', async () => {
  expect((await call(env({ ACCESS_TEAM_DOMAIN: '', DEV_BYPASS_AUTH: '1' }))).status).toBe(200)
  expect((await call(env({ DEV_BYPASS_AUTH: '0' }))).status).toBe(401)
})
