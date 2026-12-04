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

The TS importer reads the same `golden/real/data/`, writes `golden/real/summary.ts.json` in the same shape, then:

    diff <(jq -S . golden/real/summary.json) <(jq -S . golden/real/summary.ts.json)

Every difference is either a port bug or an intended fix. Intended fixes (the bugs listed in the earlier findings) must be
written down here with the month/category affected, so a diff is never waved off as "probably the fix":

| Month / category | Old | New | Why (intended fix) |
|---|---|---|---|

## 5. Cutover gate

Move off Streamlit only when the diff is empty or fully explained by the table above, for every month and the net worth series.
Keep the Streamlit app and S3 bucket untouched until then; the migration imports from a copy.
