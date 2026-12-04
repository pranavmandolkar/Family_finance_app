# Parity run on real data (local only)

Goal: prove the new app computes the same numbers as the Streamlit app on YOUR data.
The synthetic goldens prove the logic; this proves it on your real quirks (odd merchants, old CSVs, reconnects).

`golden/real/` is gitignored. Nothing in it may ever be committed, pasted into a PR, or uploaded anywhere.

## 1. Pull your data (read-only)

    mkdir -p golden/real/data
    aws s3 sync s3://familyfinanace-app-data/<username>/user_transactions_data/ golden/real/data/ \
        --exclude "simplefin_setup.json" --exclude "*.placeholder"

`simplefin_setup.json` holds your encrypted bank access URL; it is excluded on purpose. Use read-only AWS credentials.
Check what landed: `git status` must show nothing under golden/real.

## 2. Reference numbers from the Streamlit code

    python3 golden/golden.py --real golden/real/data

Writes `golden/real/summary.json`: expense totals per month per category, row counts, and total net worth per month,
all computed by the real app functions. (Run it with the same pandas as production; the app's requirements.txt leaves it unpinned.)

## 3. Sanity-check against the live app (5 minutes, by eye)

Open the Streamlit app for the same user and compare three things with summary.json:
1. Monthly Expense Summary total for the most recent full month vs `expenses_by_month_category[<month>]` summed.
2. One category's all-time total on the Expense by Category tab.
3. Latest total on the Net Worth tab vs the last `net_worth_total_by_month`.

If they differ, the harness is wrong or the data changed between steps 1 and 3, so fix that before trusting anything else.
Known causes: manual mappings (Spend_categories.csv) missing in the live deployment, and rows synced after the download.

## 4. Port check (from Phase 2 on)

The new app's side runs the real API routes on your data, loaded the way the importer loads it:

    python3 golden/import_real.py golden/real/data golden/real/import.sql
    cd api && PARITY_SQL=../golden/real/import.sql npx vitest run src/parity.test.ts
    cd .. && python3 golden/compare_summary.py golden/real/summary.json golden/real/summary.ts.json

This writes two files under `golden/real/`:
- `summary.ts.json`: same shape as `summary.json`. `compare_summary.py` compares numbers (22.0 = 22, within half a cent) and prints each difference as `where: old -> new`.
- `categorizer.ts.json`: the TypeScript categorizer re-run over every row, listing where it disagrees with the category the Python app stored (`mismatches` should be 0). It holds real descriptions, so it stays in `golden/real/`.

What this does and does not prove: the import and the API give the same expense and net worth totals as the old app, and the TypeScript categorizer reproduces the old app's categories on your descriptions. It does not re-read your raw bank CSVs (the old app's stored file is the input), and it does not render the screens (those were checked against the synthetic goldens).

Every difference is either a port bug or an intended fix. Intended fixes (the bugs listed in the earlier findings) must be
written down here with the month/category affected, so a diff is never waved off as "probably the fix":

| Month / category | Old | New | Why (intended fix) |
|---|---|---|---|

## 5. Cutover gate

Move off Streamlit only when the diff is empty or fully explained by the table above, for every month and the net worth series.
Keep the Streamlit app and S3 bucket untouched until then; the migration imports from a copy.
