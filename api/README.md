# Family Finance API (Cloudflare Worker + D1)

Hono Worker, one shared household dataset in D1, every `/api/*` route behind Cloudflare Access (the Worker also checks the Access token itself).

## Local
```
npm install
npm run db:local                  # applies migrations/ to a local D1
printf 'DEV_BYPASS_AUTH=1\nALLOWED_ORIGINS=http://localhost:5173\n' > .dev.vars   # local only, gitignored. Without the first line the API refuses (fails closed); without the second, edits from the UI get "cross-site request refused".
npm run dev                       # http://localhost:8787/api/transactions, /api/net-worth
npm test
```
On this machine prefix npm/npx with `NODE_EXTRA_CA_CERTS=$HOME/.certs/ca-bundle.pem`.

## Run the whole app locally on your own data
```
# once: import (see golden/import_real.py), then load it into the local D1
cd api && npm run db:local
npx wrangler d1 execute family-finance --local --file ../golden/real/import.sql
# two terminals
cd api && npm run dev            # API on :8787 (needs .dev.vars as above)
cd web && npm run dev            # UI; /api is proxied to :8787
```
The page header says **Your data** when it came from the API and **Demo data** when the API was not reachable. A reachable API that
refuses (for example auth not configured) shows an error instead, never demo data.

The import also loads income, recurring payments, monthly budget and one-time adjustments (the Overview's inputs). After pulling a
new version, run `npm run db:local` again: it applies only the new migrations and keeps your data, then re-run the import.

If the API says `no such column`, the local D1 predates a schema change: `rm -rf api/.wrangler/state` and run the steps above again.

## Deploy (needs your Cloudflare account; free plan is enough)
1. `npx wrangler login`
2. `npx wrangler d1 create family-finance` and paste the `database_id` into `wrangler.jsonc`.
3. `npx wrangler d1 migrations apply family-finance --remote`
4. Zero Trust dashboard, Access > Applications > Add > Self-hosted. Point it at the Worker's hostname with an Allow policy for the household emails only. Copy the **AUD tag**; your **team domain** is `<team>.cloudflareaccess.com`.
5. Put both into `vars` in `wrangler.jsonc` (`ACCESS_TEAM_DOMAIN`, `ACCESS_AUD`). Neither is a secret.
6. `npx wrangler deploy`
7. Check: open the hostname logged out, you should get the Access login; `curl` it with no token, you should get 401, never data.

Do not set `DEV_BYPASS_AUTH` in `vars` or as a deployed secret.

## SimpleFIN sync (every 6 hours, `triggers.crons` in `wrangler.jsonc`)
The access URL is a bank-grade secret: it goes in a Worker secret, never in D1, git or a response.
1. In SimpleFIN Bridge, create a setup token. Claim it once (the token is single use, so do not claim it twice):
   `curl -s -X POST "$(echo '<setup token>' | base64 -d)"` prints the access URL (`https://user:pass@.../simplefin`).
2. `npx wrangler secret put SIMPLEFIN_ACCESS_URL` and paste it. Locally, put `SIMPLEFIN_ACCESS_URL=...` in the untracked `.dev.vars`.
3. `npx wrangler deploy`. Locally, `npx wrangler dev --test-scheduled` then `curl "http://localhost:8787/__scheduled"` runs one sync.
Transactions tab > Upload shows the last result and has Sync now. A failed run is stored there and also fails in the Cloudflare dashboard.
Per-account routing (Net Worth, Transactions, bank label) is on the same panel, "Where each account shows up". Turning something off deletes that data at once; the settings are `settings.simplefin_accounts`.

## Not built yet
Serving the web app.
