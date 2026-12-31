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
One Worker serves both the API and the built web app (`assets` in `wrangler.jsonc`), so there is one deploy, one hostname and one Access app, and the page and API share an origin (no `ALLOWED_ORIGINS` needed in production). A separate Pages project would add a proxy or CORS and a second Access app for no gain.
1. `npx wrangler login`
2. `npx wrangler d1 create family-finance` and paste the `database_id` into `wrangler.jsonc`.
3. `npx wrangler d1 migrations apply family-finance --remote`
4. Zero Trust dashboard, Access > Applications > Add > Self-hosted. Point it at the Worker's hostname (all paths, so the page is behind the login too, not just `/api`) with an Allow policy for the household emails only. If you use the `workers.dev` address, turn Access on for it as well (Worker > Settings > Domains & Routes), or that address stays open. Copy the **AUD tag**; your **team domain** is `<team>.cloudflareaccess.com`.
5. Put both into `vars` in `wrangler.jsonc` (`ACCESS_TEAM_DOMAIN`, `ACCESS_AUD`). Neither is a secret.
6. `npm run deploy` (builds `web/` and runs `wrangler deploy`).
7. Check: logged out, every path (the page and `/api/*`, health included) should 302 to your `cloudflareaccess.com` login, and a `curl` must never return data. Logged in, the app should say "Your data." under each title, not "demo". The Worker also verifies the Access JWT itself (a bad token gets 401 and empty Access vars get 500), but from outside Access answers first, so that layer is covered by the tests.

Do not set `DEV_BYPASS_AUTH` in `vars` or as a deployed secret.

## Profiles (one household = one database)
The login's email picks the profile, and the Worker then runs every route against that profile's own D1 database, so one household cannot read or change another's rows (they are in a different database, not behind a filter). Vendor rules are shared: every profile reads and edits the primary database's rules. Manual mappings, accounts, budgets and transactions are each profile's own.
- The `profiles` and `members` tables live in the primary database (binding `DB`). An email with no row gets 403 and no data. One profile per email; two emails can share a profile.
- New household: `node scripts/new-profile.mjs <slug> "<Display name>" email [email...]` creates the database (named `family-finance-<slug>`), adds its binding to `wrangler.jsonc`, migrates it and registers the emails. Then add the same emails to the Access policy and `npm run deploy` (a new binding needs a deploy). Adding or removing an email later is just a row in `members` (`wrangler d1 execute family-finance --remote --command "INSERT INTO members ..."`) plus the Access policy; no deploy.
- Free plan: D1 allows a limited number of databases per account (10 when this was written; check Cloudflare's current limits), so this is for a handful of households, not a public service.
- SimpleFIN: the Worker secret `SIMPLEFIN_ACCESS_URL` and the cron belong to the primary profile only; other profiles are shown as not linked. Per-profile SimpleFIN would need each access URL stored encrypted.
- Local dev: with `DEV_BYPASS_AUTH=1`, no email means the primary database; send `X-Dev-Email` to act as someone else.

## SimpleFIN sync (every 6 hours, `triggers.crons` in `wrangler.jsonc`)
The access URL is a bank-grade secret: it goes in a Worker secret, never in D1, git or a response.
1. In SimpleFIN Bridge, create a setup token. Claim it once (the token is single use, so do not claim it twice):
   `curl -s -X POST "$(echo '<setup token>' | base64 -d)"` prints the access URL (`https://user:pass@.../simplefin`).
2. `npx wrangler secret put SIMPLEFIN_ACCESS_URL` and paste it. Locally, put `SIMPLEFIN_ACCESS_URL=...` in the untracked `.dev.vars`.
3. `npx wrangler deploy`. Locally, `npx wrangler dev --test-scheduled` then `curl "http://localhost:8787/__scheduled"` runs one sync.
Transactions tab > Upload shows the last result and has Sync now. A failed run is stored there and also fails in the Cloudflare dashboard.
Per-account routing (Net Worth, Transactions, bank label) is on the same panel, "Where each account shows up". Turning something off deletes that data at once; the settings are `settings.simplefin_accounts`.

## Income from bank deposits (Inputs & Budget page)
A rule names a person, a synced account and a piece of the deposit's description. Matching paychecks go to `income_deposits`, never to `transactions`, so leave the checking account's Transactions switch off. Adding a rule reads 89 days back; the sync then keeps it current.
The Overview uses real deposits for a completed month, per person, only when none looks missing; the current month and every other month use the manual entry, so keep those entries. A late paycheck shows in the sync banner. Changing jobs: delete the rule (its months go back to the manual entry) and add the new one.
Deploy order: apply migrations (`0007`) to every profile's database before `npm run deploy`, or the Overview fails with "no such table".

## Rent and mortgage from checking (Inputs & Budget page)
A rule names a synced account whose Transactions switch is off and a piece of the bank's description. Matching payments go to `bill_payments`, never to `transactions`. The `housing` view leaves out a payment when `transactions` has an expense within 10 days with the same category or amount, and `spending` counts the rest. Each sync also saves likely payments from those accounts (housing words, or $300 and up, kept 100 days) in the setting `bill_candidates`; the search and new rules read that, so nobody waits for SimpleFIN.

## Shared expenses (Transactions page)
`transactions` keeps the bank's full charge; `shares` holds the household's part of it (0 = a settlement, not spending) and `friend_expenses` holds what friends paid for. Reports read the `spending` view, which combines them. The share alone decides what counts.
Each sync also keeps the Zelle, Venmo and Cash App lines of accounts whose Transactions switch is **off** in `p2p_payments` (never spending, never income). `repayments` tallies them, or manual entries, against a bill; one payment can be spread over several. Payments that name someone from the income sources (Inputs & Budget) are treated as transfers inside the household and hidden behind a Show link.
A share follows its row when a sync or a bank rename replaces it. Deleting a transaction that has a share (for example the wrong half of a duplicate pair) does not move the share to the other copy.
## Prepaid expenses (Transactions page)
`prepaid` holds the coverage of a charge paid up front, plus the last day covered and the refund if it was cancelled. The `spending` view counts the cost less the refund in equal parts, one for each month that begins while covered, up to today. The bank's own refund row is never counted, so the refund is entered on the plan. A plan follows its row the way a share does.

## Trips
A group trip has a head count (`trips.family`, `trips.people`). Bills the household paid are split through `shares`; bills others paid are `friend_expenses` with the whole bill in `total_cents`. `repayments` rows with a `trip_id` settle the trip as a whole.
`trips` holds a name and dates, `trip_expenses` the expenses picked for it: transactions or friend-paid expenses, each in one trip at most. Reports do not read either. A trip shows the household's share, and a prepaid charge whole. SimpleFIN sends no location, so the screen offers what was charged on the trip's dates; `trip_expenses.kind` holds a type (Food & drinks, Activities, ...) only when someone picked it; otherwise the screen works it out (`web/src/features/trips/kinds.ts`). `transactions.transacted_on` keeps the day a purchase happened when the bank sends it.

Deploy order: apply migrations `0008` to `0014` to every profile's database before `npm run deploy`, or every report fails with "no such table".

## Net Worth (Net Worth page > Manage Accounts)
Add, edit and delete accounts, enter monthly balances (a loan or card you owe can be negative), merge two duplicate accounts, and manage the Bank / Account type / Owner choices. Merging also reconciles the two banks' transactions (and remembers the rename), all in one batch.
Left out on purpose: the old app's free-text **Account Number** (display only, and sensitive). Say so if you want it back.

## Not built yet
- Connecting or disconnecting SimpleFIN from the screen (use `wrangler secret put/delete SIMPLEFIN_ACCESS_URL`).
