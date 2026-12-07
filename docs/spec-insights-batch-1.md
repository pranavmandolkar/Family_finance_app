# Spec: insights batch 1

Four small features that make the app tell you what is happening instead of waiting to be searched. No new services, no cost, **no migrations**: every one reads data the app already holds. Build order is the PR order (each stacked on the last).

| PR | Feature | Touches |
|---|---|---|
| A | Stale-data banner | web only |
| B | Month-end projection vs budget | web only (Overview) |
| C | "What changed" panel | web only (Overview) |
| D | Uncategorized inbox with rule preview | api + web (Transactions → Categories) |

Out of scope for this batch: email/push alerts, dark mode, mobile layout, ask-your-data, per-profile SimpleFIN, a shared period filter.

---

## A. Stale-data banner

**Why.** The SimpleFIN cron can fail or a bank connection can need re-authentication, and today that is only visible if you open Transactions → SimpleFIN. Numbers then quietly go stale.

**Behaviour.** A slim banner under the page header on every page, shown when `GET /api/simplefin/status` says `linked: true` and any of:
1. `status.ok === false` (last sync failed) → "Last bank sync failed: *error*."
2. `status.at` is older than 24 h (the cron runs every 6 h, so 24 h means several misses) → "Bank data was last updated *N days/hours ago*."
3. `status.warnings` is non-empty (the bridge reports a connection needing re-auth, e.g. Best Buy Citi, Apple Card) → "SimpleFIN needs attention: *first warning*."

The banner links to the Transactions page's SimpleFIN tab. Priority when several apply: 1, then 3, then 2; show one line, not three.

**Hidden when:** demo mode (the status fetch fails), `linked: false` (every non-primary profile), `status` is null (never synced; nothing to be stale).

**Data.** No API change. One fetch at app load, re-fetched after the Sync now button succeeds (the SimpleFIN panel already knows when; lift it with a window event or a shared fetch, whichever is smaller).

**Edge cases.** Clock skew: compare against `Date.now()`, treat a future `status.at` as fresh. Not dismissible: it should go away only by fixing the cause.

**Acceptance.**
- Each of the three triggers shows its own text; a healthy sync shows nothing.
- Unlinked profile and demo mode show nothing.
- Unit-tested pure function `bannerFor(status, now)`; mutants: flip the 24 h threshold, drop the warnings case, swap priority.

---

## B. Month-end projection vs budget

**Why.** The Overview shows what was spent. The useful question mid-month is "where will this month land?".

**Behaviour.** On Overview, when the selected month is the current month, a card shows:
- **Spent so far**, **Projected month-end**, **Budget**, and the gap (over/under, in the status colours with an icon and text, not colour alone).
- Per-category rows for categories that have a budget line: spent, projected, budget, a progress bar. Only categories projected to exceed budget are expanded by default; the rest collapse into "N on track".

**Projection rule (the simple version).**
`projected = fixed-so-far-and-scheduled + variable_so_far / days_elapsed × days_in_month`
- *Fixed* = the recurring payments the Overview already models (they land on schedule, so a linear pace would mis-project rent on the 1st).
- *Variable* = everything else, extrapolated at the daily pace.
- Hidden before day 5 of the month (too noisy) and for past/future months (a past month just shows actual vs budget with no projection).

**Budget source.** `recurring_items` rows of kind `budget`, converted to a monthly amount by the same frequency logic `overview/compute.ts` already uses. Categories with no budget line are included in the totals but get no row.

**Data.** None new; `/api/overview` already ships `inputs.budget` and all expenses. New pure function in `overview/compute.ts`: `projection(expenses, inputs, today)`.

**Edge cases.** No budget lines → show spent and projected only, no gap. Refunds/returns are already excluded (`is_expense`). Month with zero spend so far → projection is the fixed amount only.

**Acceptance.**
- Hand-computed example in a unit test (e.g. day 10 of a 30-day month, $900 variable so far → $2,700 variable projected).
- Hidden on day 4, shown on day 5; hidden for non-current months.
- Mutants: use days_elapsed−1, drop the fixed part, extrapolate fixed too.
- Verified in headless Chrome on demo data with a pinned "today".

---

## C. "What changed" panel

**Why.** Surfaces what moved without opening five pages.

**Behaviour.** A panel on Overview with two lists, each capped at 5:

1. **Categories that moved.** Last *complete* month vs the average of the 3 months before it, per category. Listed when the change is at least **$50 and 25%**, ordered by absolute dollars, with an arrow, the amount and the percentage ("Dining ↑ $180, +42% vs your 3-month average").
2. **Unusual transactions.** Expenses in the last 35 days that are at least **2×** the median of that vendor's earlier amounts (needs ≥ 3 earlier ones) and at least **$100**. Vendor = the first word of the description, the same key the rules screen uses, so "Amazon" groups together. Each row links to Transactions filtered to that text.

Empty state: "Nothing unusual this month." Fewer than 4 months of history: show only list 2.

**Data.** None new; computed client-side from the expenses `/api/overview` already returns. Pure functions `categoryMoves()` and `unusualTransactions()` in a new `overview/changes.ts`.

**Edge cases.** A category that did not exist 3 months ago (average 0) is reported as "new" without a percentage. Vendor key collisions are accepted noise; thresholds are constants at the top of the file so they can be tuned.

**Acceptance.**
- Unit tests with small fixtures for each threshold edge ($49/$50, 24%/25%, 1.9×/2×, 2 vs 3 prior samples).
- Mutants: swap `>=` for `>`, use mean instead of median, include the current partial month in the baseline.
- Run once against a copy of real data (private, not committed) to check that the lists are neither empty nor noisy; adjust thresholds from that.

---

## D. Uncategorized inbox with rule preview

**Why.** Rules are first-match-wins and a rule edit re-categorizes everything. The ENTERPRISE and SIXT cases showed that people cannot tell in advance what a rule will change. This closes the loop: see what has no category, and see the effect before saving.

**Behaviour (Transactions → Categories tab, new section "Needs a category").**
1. A list of expenses no rule or manual mapping categorizes, newest first, grouped by suggested pattern (the escaped first word of the description), with a count and total per group.
2. Choosing a group and a category/sub-category shows a live **preview**: "N transactions will change (e.g. *SIXT PARIS*, *SIXT NICE*…). M more match but are already handled by an earlier rule." This is the first-match-wins explanation in one line.
3. **Save rule** calls the existing `POST /api/rules`, then the list refreshes. The pattern is editable before saving (it is a regex, case-insensitive), and the preview updates as it changes.

**API.**
- `GET /api/rules/inbox` → `{ groups: [{ pattern, count, total, sample: string[] }], rows: number }`, up to 50 groups. Built with `loadCategorizer`, the same logic as `/api/rules/uncategorized`; the old endpoint (first-word top 10) can be replaced by this one once the UI moves over.
- `POST /api/rules/preview` `{ pattern, category, subcategory }` → `{ willChange: number, alreadyHandled: number, sample: string[] }`. Runs the categorizer with the candidate rule **appended last**, exactly as `POST /api/rules` would, and diffs against the current result. Invalid regex → 400 with the same message as `parseRule`. Read-only, so a preview can never change data.
- Vendor rules are shared across profiles, but the preview and inbox run against the caller's own transactions, as `recategorize` does.

**Edge cases.** Duplicate pattern → the existing 409 message, shown inline. A pattern matching nothing → "matches no transactions". A very broad pattern (matches > 50% of all rows) → warning, still allowed. Manual mappings still beat rules and are not shown in the inbox.

**Acceptance.**
- API tests: preview counts equal what saving the rule then calls `recategorize` actually changes (the key invariant, tested against the same fixture); preview writes nothing; bad regex 400; both profiles isolated.
- Mutants: preview with the rule *prepended* instead of appended; count rows already categorized as changed; make preview write.
- Browser check on demo data: pick group → preview → save → the group leaves the list and the Category page totals move.

---

## Decisions for you (defaults in bold)
1. Banner staleness limit: **24 h**. (6 h would flag a single missed cron.)
2. Moved-category threshold: **$50 and 25%**; unusual transactions **2× and $100**.
3. Projection hidden before day **5**.
4. Show the inbox on the shared vendor rules only (**yes**: rules stay shared across profiles).

## Rollout
Four PRs stacked on #28, one per feature, each with tests and the mutants listed above, deployed after each merge-ready PR. Estimated size: A and B small, C small to medium, D medium.
