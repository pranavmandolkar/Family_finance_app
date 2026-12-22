"""Check the importer end to end on a tiny fake folder: python3 golden/test_import.py"""
import csv, os, sqlite3, tempfile
import import_real

HERE = os.path.dirname(os.path.abspath(__file__))
with tempfile.TemporaryDirectory() as d:
    open(f"{d}/all_processed_transactions.csv", "w").write(
        "Date,Description,Category,Amount,Bank,Account,Is_Return,SimpleFIN_ID\n"
        "2026-01-10,UBER *TRIP,Services,18.40,Capital One,,False,\n"
        "2026-01-10,UBER *TRIP,Services,18.40,Capital One,,False,\n"          # a second, identical purchase: both are real
        "2026-01-11,O'REILLY AUTO,Shopping,25.10,Chase,,False,\n"             # apostrophe must survive
        "2026-01-12,SOME REFUND,Shopping,-30.00,Chase,,True,\n"               # a return: stored, not an expense
        "2026-01-13,CAPITAL ONE MOBILE PYMT,Payment/Credit,100.00,Chase,,False,\n"  # a transfer: stored, not an expense
        "2026-01-14,SYNCED CAFE,Dining,7.05,Chase,Checking,False,sf_1\n")
    open(f"{d}/net_worth_accounts.csv", "w").write("id,bank_name,account_type,account_name,source,simplefin_account_id\na1,Chase,Checking,Joint,manual,\n")
    open(f"{d}/net_worth_balances.csv", "w").write("id,account_id,month,balance,source\nb1,a1,2026-01-01,1000.10,manual\nb1,a1,2026-02-01,5,manual\n")
    open(f"{d}/income_data.csv", "w").write(
        "person,income_source,amount,frequency,start_month,end_month,id\n"
        "Pranav,Salary,4000,Bi-weekly,2025-01-01,,inc1\n"
        "Spouse,Side gig,500.50,Monthly,2026-02-01,2026-12-31,\n")                # no id: invented; blank end = no end
    open(f"{d}/recurring_payments.csv", "w").write(
        "description,amount,frequency,category,start_month,end_month,sub_category,id\n"
        "Rent,1800,Monthly,Housing,,,,p1\n"
        "Water,300,Quarterly,Utilities,not a date,,,p1\n"                        # duplicate id (renamed) and an unreadable date (= no date)
        "Broken,,Monthly,Misc,,,,p3\n")                                          # no amount: skipped
    open(f"{d}/monthly_budget.csv", "w").write("description,amount,frequency,category,id\nFood,600,Monthly,Food & Dining,b1\n")  # older file, fewer columns
    open(f"{d}/one_time_adjustmenta.csv", "w").write("description,amount,frequency,start_month,end_month\nRefund,-200,Monthly,2026-02-01,2026-02-28\n")
    open(f"{d}/custom_categories.json", "w").write('{"recurring_categories": ["Pets"], "budget_categories": [], "subcategories": {"Pets": ["Vet\'s"]}}')
    open(f"{d}/net_worth_fields.json", "w").write('{"bank_names": ["Chase"], "account_types": ["Checking", "401k"], "owners": ["Pat"]}')
    open(f"{d}/bank_label_aliases.json", "w").write('{"Chase Bank": "Chase"}')
    open(f"{d}/simplefin_account_settings.json", "w").write('{"ACT-1": {"name": "Brokerage", "org": "Fidelity", "net_worth": true, "transactions": false}}')
    sql, counts = import_real.build_sql(d)

db = sqlite3.connect(":memory:")
for m in sorted(os.listdir(f"{HERE}/../api/migrations")):
    db.executescript(open(f"{HERE}/../api/migrations/{m}").read())
for _ in range(2):  # re-running must give the same result
    db.executescript("\n".join(sql))
    assert counts == {"transactions": 6, "expenses": 4, "accounts": 1, "balances": 2, "income": 2, "payment": 2, "budget": 1, "adjustment": 1, "vendor_rules": 110, "manual_mappings": 257, "custom_categories": 1, "net_worth_fields": 1, "bank_aliases": 1, "simplefin_accounts": 1}, counts
    assert db.execute("SELECT COUNT(*), COUNT(DISTINCT id) FROM transactions").fetchone() == (6, 6)
    assert db.execute("SELECT COUNT(*) FROM transactions WHERE is_expense=1").fetchone() == (4,)
    assert db.execute("SELECT amount_cents FROM transactions WHERE description LIKE 'UBER%'").fetchall() == [(1840,), (1840,)]
    assert db.execute("SELECT amount_cents FROM transactions WHERE description=\"O'REILLY AUTO\"").fetchone() == (2510,)
    assert db.execute("SELECT id FROM transactions WHERE description='SYNCED CAFE'").fetchone() == ("sf_1",)
    assert db.execute("SELECT simplefin_id FROM transactions WHERE description='SYNCED CAFE'").fetchone() == ("sf_1",)
    assert db.execute("SELECT COUNT(*) FROM transactions WHERE simplefin_id IS NOT NULL").fetchone() == (1,)  # hashed rows have none
    assert db.execute("SELECT is_expense FROM transactions WHERE description='SOME REFUND'").fetchone() == (0,)
    assert db.execute("SELECT is_expense FROM transactions WHERE description LIKE 'CAPITAL ONE%'").fetchone() == (0,)
    assert db.execute("SELECT balance_cents FROM balances ORDER BY month").fetchall() == [(100010,), (500,)]
    q = lambda sql: db.execute(sql).fetchall()
    assert q("SELECT id,amount_cents,end_month FROM recurring_items WHERE kind='income' ORDER BY id") == [("inc1", 400000, None), ("income_1", 50050, "2026-12-31")]
    assert q("SELECT id,start_month FROM recurring_items WHERE kind='payment' ORDER BY id") == [("p1", None), ("p1_dup", None)]
    assert q("SELECT amount_cents,payment_type,category FROM recurring_items WHERE kind='budget'") == [(60000, None, "Food & Dining")]
    assert q("SELECT amount_cents,category,start_month FROM recurring_items WHERE kind='adjustment'") == [(-20000, None, "2026-02-01")]
    committed = list(csv.DictReader(open(f"{HERE}/../Budget_101/core_app_data/vendor_rules.csv")))
    assert q("SELECT pattern,category,subcategory FROM vendor_rules ORDER BY id") == [(r["vendor_pattern"].strip(), r["category"] or None, r["subcategory"] or None) for r in committed]  # order kept
    last = {r["Description"]: r for r in csv.DictReader(open(f"{HERE}/../Budget_101/core_app_data/Spend_categories.csv"))}  # the last duplicate wins
    assert q("SELECT description,category,subcategory FROM manual_mappings ORDER BY description") == sorted(
        (d, r["Changed_Category"] or None, r["Changed_Sub-Category"] or None) for d, r in last.items())
    import json
    assert json.loads(q("SELECT value FROM settings WHERE key='custom_categories'")[0][0])["subcategories"] == {"Pets": ["Vet's"]}  # quote survives
    assert json.loads(q("SELECT value FROM settings WHERE key='net_worth_fields'")[0][0])["owners"] == ["Pat"]
    assert json.loads(q("SELECT value FROM settings WHERE key='simplefin_accounts'")[0][0])["ACT-1"]["transactions"] is False
    assert json.loads(q("SELECT value FROM settings WHERE key='bank_aliases'")[0][0]) == {"Chase Bank": "Chase"}
print("OK: import_real")
