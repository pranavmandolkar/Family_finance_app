"""Turn a synced copy of your S3 data into SQL for the D1 database. Reads local files only; makes no network calls.

    aws s3 sync s3://<bucket>/<user>/user_transactions_data/ golden/real/data/ --exclude simplefin_setup.json --exclude "*.placeholder"
    python3 golden/import_real.py golden/real/data golden/real/import.sql
    cd api && npx wrangler d1 execute family-finance --local --file ../golden/real/import.sql     # or --remote

Categorising and the expense filter are the Streamlit app's own functions (via golden.py), so rows land exactly as the old app shows them.
Safe to re-run: it deletes and re-inserts. Output stays under golden/real/ (gitignored): it is your real data.
"""
import csv, hashlib, io, json, sys
from collections import Counter
from decimal import ROUND_HALF_EVEN, Decimal

import pandas as pd

import golden


def q(v):
    if v is None or v == "" or (isinstance(v, float) and v != v):
        return "NULL"
    return "'" + str(v).replace("'", "''") + "'"


def cents(v):
    return int((Decimal(str(v)) * 100).to_integral_value(ROUND_HALF_EVEN))


def row_key(date, desc, amount, bank, account):
    clean = lambda v: "" if v is None or v != v else str(v)
    return (date, clean(desc), cents(amount), clean(bank), clean(account))


def sf_ids(raw_csv):
    """The app's loader drops SimpleFIN_ID, so read it from the raw file: {row key: [ids]}. Identical rows are interchangeable, so pair them in order."""
    ids = {}
    for r in csv.DictReader(io.StringIO(raw_csv)):
        if r.get("SimpleFIN_ID"):
            d = pd.to_datetime(r["Date"], format="mixed").strftime("%Y-%m-%d")
            ids.setdefault(row_key(d, r["Description"], r["Amount"], r.get("Bank"), r.get("Account")), []).append(r["SimpleFIN_ID"])
    return ids


def txn_id(key, sf, seen):  # returns (row id, SimpleFIN id or None)
    """SimpleFIN's id when the row has one (so the later sync does not insert it again); else a hash of the row plus its occurrence number
    (two identical purchases are both real)."""
    if sf.get(key):
        sid = sf[key].pop(0)
        return sid, sid
    seen[key] += 1
    return "h" + hashlib.sha1(f"{key}|{seen[key]}".encode()).hexdigest()[:20], None


# kind -> (file the app reads, prefix for ids it invents). "one_time_adjustmenta.csv" is spelled that way in the app; so is it here.
ITEM_FILES = {"income": ("income_data.csv", "income"), "payment": ("recurring_payments.csv", "payment"),
              "budget": ("monthly_budget.csv", "budget"), "adjustment": ("one_time_adjustmenta.csv", "one_time_adj")}


def day(v):
    """The app's pd.to_datetime(errors='coerce').dt.date: blank or unreadable becomes no date."""
    t = pd.to_datetime(v if v not in ("", None) else None, errors="coerce")
    return None if pd.isna(t) else t.strftime("%Y-%m-%d")


def item_sql(kind, text):
    out, seen = [], set()
    prefix = ITEM_FILES[kind][1]
    for i, r in enumerate(csv.DictReader(io.StringIO(text))):
        try:
            amount = cents(r.get("amount"))
        except Exception:
            print(f"skipped a {kind} row with no usable amount: {dict(r)}", file=sys.stderr)
            continue
        if Decimal(str(r["amount"])) * 100 != amount:
            print(f"note: {kind} amount {r['amount']} has fractions of a cent; rounded to {amount / 100}", file=sys.stderr)
        rid = r.get("id") or f"{prefix}_{i}"
        while rid in seen:  # a duplicated id would fail the whole import
            print(f"note: {kind} id {rid} appears twice; renamed", file=sys.stderr)
            rid += "_dup"
        seen.add(rid)
        out.append("INSERT INTO recurring_items(kind,id,description,person,income_source,amount_cents,frequency,category,sub_category,payment_type,start_month,end_month) VALUES("
                   + ",".join([q(kind), q(rid), q(r.get("description")), q(r.get("person")), q(r.get("income_source")), str(amount), q(r.get("frequency")),
                               q(r.get("category")), q(r.get("sub_category")), q(r.get("payment_type")), q(day(r.get("start_month"))), q(day(r.get("end_month")))]) + ");")
    return out


def build_sql(folder):
    f = golden.load_real(folder)
    allx = f["enhanced_categorize_transactions"](f["load_all_transaction_data"]("u"))
    expense_ix = set(f["filter_expenses_only"](allx).index)
    out = ["DELETE FROM balances;", "DELETE FROM accounts;", "DELETE FROM transactions;", "DELETE FROM recurring_items;", "DELETE FROM vendor_rules;", "DELETE FROM manual_mappings;", "DELETE FROM settings WHERE key IN ('custom_categories', 'net_worth_fields', 'bank_aliases', 'simplefin_accounts', 'simplefin_status');"]
    seen, sf = Counter(), sf_ids(golden.S3.get("all_processed_transactions.csv", ""))
    for ix, r in allx.iterrows():
        date = r["Date"].strftime("%Y-%m-%d")
        tid, sid = txn_id(row_key(date, r["Description"], r["Amount"], r.get("Bank"), r.get("Account")), sf, seen)
        out.append(
            "INSERT INTO transactions(id,date,description,amount_cents,category,enhanced_category,sub_category,bank,account,is_return,is_expense,simplefin_id) VALUES("
            + ",".join([q(tid), q(date), q(r["Description"]), str(cents(r["Amount"])), q(r.get("Category")),
                        q(r.get("Enhanced_Category")), q(r.get("Sub_Category")), q(r.get("Bank")), q(r.get("Account")),
                        "1" if r["Is_Return"] else "0", "1" if ix in expense_ix else "0", q(sid)]) + ");")
    n_acct = n_bal = 0
    nw = golden.S3
    if "net_worth_accounts.csv" in nw:
        for r in csv.DictReader(io.StringIO(nw["net_worth_accounts.csv"])):
            n_acct += 1
            out.append("INSERT INTO accounts(id,bank_name,account_type,owner,account_name,source,simplefin_account_id) VALUES("
                       + ",".join(q(r.get(c)) for c in ("id", "bank_name", "account_type", "owner", "account_name", "source", "simplefin_account_id")) + ");")
    if "net_worth_balances.csv" in nw:
        seen = set()
        for r in csv.DictReader(io.StringIO(nw["net_worth_balances.csv"])):
            n_bal += 1
            while r["id"] in seen: r["id"] += "_dup"  # the old app's ids are not unique (two real rows shared one); keep both
            seen.add(r["id"])
            out.append("INSERT INTO balances(id,account_id,month,balance_cents,source) VALUES("
                       + ",".join([q(r["id"]), q(r["account_id"]), q(r["month"]), str(cents(r["balance"])), q(r.get("source"))]) + ");")
    n_items = {}
    for kind, (name, _) in ITEM_FILES.items():
        rows = item_sql(kind, nw[name]) if name in nw else []
        n_items[kind] = len(rows)
        out += rows
    # The same rule files the categorising above used (S3 copy if synced, else the committed ones), so D1 reproduces these categories.
    # Rule order is kept: the first rule with a category wins. A mapping repeated for a description: the last one wins, as in the app.
    rules = golden.read_csv_or("core_app_data/vendor_rules.csv", "vendor_rules.csv")
    rules = rules[rules["vendor_pattern"].notna() & (rules["vendor_pattern"].astype(str).str.strip() != "")]
    for _, r in rules.iterrows():
        out.append(f"INSERT INTO vendor_rules(pattern,category,subcategory) VALUES({q(str(r['vendor_pattern']).strip())},{q(r.get('category'))},{q(r.get('subcategory'))});")
    maps = {str(r["Description"]): r for _, r in golden.read_csv_or("Spend_categories.csv", "Spend_categories.csv").iterrows() if pd.notna(r["Description"])}
    for d, r in maps.items():
        out.append(f"INSERT INTO manual_mappings(description,category,subcategory) VALUES({q(d)},{q(r.get('Changed_Category'))},{q(r.get('Changed_Sub-Category'))});")
    # Small JSON files kept as settings. A damaged file fails here, not in the database. The bank aliases are what make an old bank rename
    # keep applying to later uploads and syncs; the net worth lists are the Bank / Account type / Owner choices.
    kept = {}
    for name, key in (("custom_categories.json", "custom_categories"), ("net_worth_fields.json", "net_worth_fields"), ("bank_label_aliases.json", "bank_aliases"),
                      ("simplefin_account_settings.json", "simplefin_accounts")): # which synced accounts feed Net Worth / Transactions; without it a first sync would pull in every account
        if name in nw:
            json.loads(nw[name])
            out.append(f"INSERT INTO settings(key,value) VALUES('{key}',{q(nw[name])});")
        kept[key] = int(name in nw)
    return out, {"transactions": len(allx), "expenses": len(expense_ix), "accounts": n_acct, "balances": n_bal, **n_items, "vendor_rules": len(rules), "manual_mappings": len(maps), **kept}


if __name__ == "__main__":
    sql, counts = build_sql(sys.argv[1])
    open(sys.argv[2], "w").write("\n".join(sql) + "\n")
    print(f"wrote {sys.argv[2]}: {counts}")
