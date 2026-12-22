"""Phase 0 golden-output harness for the Streamlit -> new-stack migration.

Pulls the pure business-logic functions out of Budget_101/Expense_app.py (via ast,
so the Streamlit UI never runs), feeds them a synthetic fixture, and compares the
results with golden/expected.json. The new TypeScript port must reproduce these.

  python3 golden/golden.py           # check (exit 1 on any diff)
  python3 golden/golden.py --update  # regenerate expected.json (only after an intended change)

Synthetic data only: real financial data never goes in git.
# ponytail: covers the function-level logic only; inline tab aggregations
# (Overview/Trends/Net Worth) need extracting in Phase 3 and get added here then.
"""
import ast
import calendar
import contextlib
import datetime
import io
import json
import os
import re
import shutil
import sys
import tempfile
import types
from unittest.mock import MagicMock

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
APP = os.path.join(ROOT, "Budget_101", "Expense_app.py")
EXPECTED = os.path.join(os.path.dirname(os.path.abspath(__file__)), "expected.json")
DATA = os.path.join(ROOT, "Budget_101", "core_app_data")

WANTED = {
    "identify_related_refunds", "categorize_transactions", "filter_expenses_only",
    "apply_vendor_rules", "apply_manual_categories", "enhanced_categorize_transactions",
    "calculate_monthly_income", "calculate_active_monthly_income",
    "calculate_monthly_payment", "calculate_active_monthly_payments",
    # importer / merge layer (S3 is faked in-memory, see S3 below)
    "load_csv_from_s3", "load_discover_data", "load_old_bilt_data", "load_capital_one_data",
    "load_saver_one_data", "load_best_buy_data", "load_bilt_data", "load_all_transaction_data",
    "load_bank_aliases", "save_bank_aliases", "merge_transactions_into_all",
    "remove_account_transactions", "find_possible_duplicate_transactions", "delete_transaction_rows",
    "relabel_account_transactions", "_non_transfer_mask", "simplefin_account_sign_stats",
    "flip_simplefin_account_signs", "rename_bank_in_transactions",
    "load_vendor_rules", "load_category_mapping",
    # SimpleFIN sync + net-worth account merge (the sync's network/store pieces are stubbed in run_simplefin)
    "run_simplefin_sync", "merge_net_worth_accounts", "load_net_worth_accounts", "save_net_worth_accounts",
    "load_net_worth_balances", "save_net_worth_balances",
}
CONSTS = {"TRANSFER_CATEGORIES", "NET_WORTH_ACCOUNT_COLUMNS", "SIMPLEFIN_SYNC_STALENESS", "SIMPLEFIN_TRANSACTION_LOOKBACK"}

S3 = {}  # fake per-user bucket: key (relative to user_transactions_data/) -> text


def _key(path):
    return path.split("user_transactions_data/", 1)[-1]


def load_app_functions():
    tree = ast.parse(open(APP).read())
    keep = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in WANTED:
            node.decorator_list = []
            keep.append(node)
        elif isinstance(node, ast.Assign) and any(
                getattr(t, "id", "") in CONSTS for t in node.targets):
            keep.append(node)
    ns = {"pd": pd, "np": np, "os": os, "json": json, "StringIO": io.StringIO,
          "datetime": datetime.datetime, "timedelta": datetime.timedelta, "timezone": datetime.timezone}  # app does `from datetime import datetime`
    ns["read_file_from_s3"] = lambda user, path: S3.get(_key(path))
    fake = types.ModuleType("s3_utils")  # merge/rename functions `from s3_utils import write_file_to_s3` at call time
    fake.write_file_to_s3 = lambda user, name, content: S3.__setitem__(_key(name), content)
    sys.modules["s3_utils"] = fake
    exec(compile(ast.Module(body=keep, type_ignores=[]), APP, "exec"), ns)
    for n in ("load_all_transaction_data", "load_net_worth_accounts", "load_net_worth_balances"):
        ns[n].clear = lambda: None  # st.cache_data's .clear(), stripped with the decorator
    # Rule files come from S3/local in the app; use the committed copies instead.
    # The app reads vendor rules from S3 (shared/core_app_data) else a cwd-relative file, and manual
    # mappings ONLY from cwd-relative user_transactions_data/Spend_categories.csv (which isn't in the
    # repo). Keep the real ones for the parity scenarios; day-to-day, assume the intended setup: an
    # S3 copy if a form wrote one, else the committed files. (See category_mapping_env_* sections.)
    ns["real_load_vendor_rules"], ns["real_load_category_mapping"] = ns["load_vendor_rules"], ns["load_category_mapping"]
    ns["load_vendor_rules"] = lambda: pd.read_csv(io.StringIO(S3["core_app_data/vendor_rules.csv"])) \
        if "core_app_data/vendor_rules.csv" in S3 else pd.read_csv(os.path.join(DATA, "vendor_rules.csv"))
    ns["load_category_mapping"] = lambda: pd.read_csv(io.StringIO(S3["Spend_categories.csv"])) \
        if "Spend_categories.csv" in S3 else pd.read_csv(os.path.join(DATA, "Spend_categories.csv"))
    return ns


def fixture_transactions():
    rows = [  # Date, Description, Category, Amount, Bank
        ("2026-01-03", "SOUTHWES AIR 5262", "Airlines", 301.50, "Discover"),
        ("2026-01-05", "SOUTHWES AIR 7711", "Airlines", 120.00, "Discover"),
        ("2026-01-06", "UNITED AIRLINES", "Airlines", 450.00, "Capital One"),
        ("2026-02-10", "UNITED AIRLINES", "Airlines", 450.00, "Capital One"),
        ("2026-01-08", "AMAZON MKTPLACE PMTS", "Merchandise", 42.17, "Discover"),
        ("2026-01-09", "REFUND AMAZON MKTPLACE", "Merchandise", -42.17, "Discover"),
        ("2026-01-10", "UBER *TRIP", "Services", 18.40, "Capital One"),
        ("2026-01-11", "LYFT RIDE", "Services", 22.00, "Capital One"),
        ("2026-01-12", "NETFLIX.COM", "Services", 15.49, "Discover"),
        ("2026-01-15", "WM SUPERCENTER #1216", "Merchandise", 88.31, "Capital One"),
        ("2026-01-16", "COT*FLT", "Other Travel", 230.00, "Capital One"),
        ("2026-01-20", "CAPITAL ONE AUTOPAY PYMT", "Payment/Credit", -500.00, "Capital One"),
        ("2026-01-21", "CAPITAL ONE MOBILE PYMT", "Payment/Credit", 500.00, "Capital One"),
        ("2026-02-02", "SOME LOCAL DINER", "Restaurants", 31.25, "Bilt"),
        ("2026-02-03", "SHELL OIL 1234", "Gas/Automotive", 47.80, "Bilt"),
        ("2026-02-04", "MYSTERY VENDOR", None, 9.99, "Bilt"),
        ("2026-02-05", "STATEMENT CREDIT", "Awards and Rebate Credits", -25.00, "Bilt"),
        ("2026-02-06", "RETURN TO STORE", "Shopping", 60.00, "Bilt"),
        ("2026-02-07", "ZERO AMOUNT TEST", "Shopping", 0.00, "Bilt"),
    ]
    df = pd.DataFrame(rows, columns=["Date", "Description", "Category", "Amount", "Bank"])
    df["Date"] = pd.to_datetime(df["Date"])
    df["Account"] = ""
    df["Is_Return"] = False
    return df


def fixture_recurring():
    return pd.DataFrame([
        {"amount": 1000.0, "frequency": "Monthly", "start_month": "2025-01-01", "end_month": None},
        {"amount": 500.0, "frequency": "Bi-weekly", "start_month": "2025-06-01", "end_month": "2026-03-31"},
        {"amount": 100.0, "frequency": "Weekly", "start_month": None, "end_month": None},
        {"amount": 1200.0, "frequency": "Yearly", "start_month": "2026-02-01", "end_month": None},
        {"amount": 300.0, "frequency": "Quarterly", "start_month": "2024-01-01", "end_month": "2025-12-31"},
        {"amount": 75.0, "frequency": "Whatever", "start_month": None, "end_month": None},
    ])


def jsonable(df):
    return json.loads(df.to_json(orient="records", date_format="iso", double_precision=9))


def fixture_net_worth():
    accts = pd.DataFrame([
        ("a1", "Fidelity", "401k", "Pranav"), ("a2", "Fidelity", "Roth IRA", "Pranav"),
        ("a3", "Vanguard", "Brokerage", "Spouse"), ("a4", "Chase", "Savings", "Spouse"),
        ("a5", "Chase", "529", "Joint"), ("a6", "Ally", "Savings", "Pranav"),
    ], columns=["id", "bank_name", "account_type", "owner"])
    rows = []  # distinct months per account (ties would make the app's own sort order undefined)
    for i, (aid, base) in enumerate([("a1", 100000), ("a2", 30000), ("a3", 50000),
                                      ("a4", 12000), ("a5", 8000)]):
        for m, month in enumerate(["2025-11-01", "2025-12-01", "2026-01-01", "2026-02-01"]):
            rows.append((aid, month, base + m * 1000 * (i + 1), "manual"))
    rows += [("a6", "2026-01-01", 5000.0, "simplefin"), ("a6", "2026-02-01", 5200.0, "simplefin")]
    bals = pd.DataFrame(rows, columns=["account_id", "month", "balance", "source"])
    bals.insert(0, "id", [f"b{i}" for i in range(len(bals))])
    return accts, bals.sample(frac=1, random_state=1).reset_index(drop=True)  # unsorted on purpose


class Rerun(BaseException):  # like Streamlit's: `except Exception` in the app must not swallow a rerun
    pass


def _raise_rerun(*a, **k):
    raise Rerun


def run_block(with_var, ns_extra, special=None):
    """Execute the REAL `with <with_var>:` tab block from Expense_app.py against stubbed
    Streamlit/Plotly, recording every metric, table and chart input it produces."""
    tree = ast.parse(open(APP).read())
    block = next(n for n in ast.walk(tree) if isinstance(n, ast.With)
                 and getattr(n.items[0].context_expr, "id", "") == with_var)
    log = []

    def clean(v):
        if isinstance(v, pd.DataFrame):
            return jsonable(v)
        if isinstance(v, (np.ndarray, pd.Series)):
            return v.tolist()
        return v if isinstance(v, (int, float, str, bool, type(None), list, dict)) else "<obj>"

    class Rec:
        def __init__(self, prefix, special=None):
            self.prefix, self.special = prefix, special or {}

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def __getattr__(self, name):
            def call(*a, **k):
                if name in self.special:
                    return self.special[name](*a, **k)
                log.append([self.prefix + name, [clean(x) for x in a], {kk: clean(vv) for kk, vv in k.items()}])
                return Rec("fig.") if self.prefix in ("px.", "go.") else MagicMock()
            return call

    n_of = lambda spec: spec if isinstance(spec, int) else len(spec)
    st = Rec("st.", {
        "tabs": lambda labels: [MagicMock() for _ in labels],
        "rerun": _raise_rerun,
        "columns": lambda spec, **k: [MagicMock() for _ in range(n_of(spec))],
        **(special or {}),
    })
    st.session_state = type("S", (), {"username": "u"})()
    ns = {"pd": pd, "np": np, "st": st, "px": Rec("px."), "go": Rec("go."), "calendar": calendar,
          "datetime": datetime.datetime,
          "render_colored_amount": lambda label, amount: log.append(
              ["render_colored_amount", [label, round(float(amount), 6)], {}]),
          **ns_extra}
    try:
        exec(compile(ast.Module(body=block.body, type_ignores=[]), APP, "exec"), ns)
    except Rerun:  # st.rerun() ends the script run
        log.append(["st.rerun", [], {}])
    return log


def fixture_net_worth_edge():
    """Edge cases the base fixture lacks. Blanks are None (-> NaN) like a CSV round-trip gives the real app."""
    accts = pd.DataFrame([
        ("x1", "Fidelity", "401k", "Pranav"), ("x2", "Vanguard", "Admiral Fund", "Spouse"),  # 'ira' inside 'admiral'
        ("x3", "Chase", None, None), ("x4", "Capital One", "Credit Card", "Joint"),
        ("x5", "Ally", "Savings", "Pranav"),  # no balances at all
        ("x6", None, "Savings", "Joint"),
    ], columns=["id", "bank_name", "account_type", "owner"])
    rows = [("x1", "2025-12-01", 10000.0), ("x1", "2026-01-01", 11000.0), ("x1", "2026-02-01", 12000.0),
            ("x2", "2026-01-01", 4000.0), ("x2", "2026-02-01", 5000.5),   # .5 totals: Python rounds half-to-even
            ("x3", "2026-02-01", 2500.0), ("x4", "2026-01-01", -800.0), ("x4", "2026-02-01", -1200.0),
            ("x6", "2026-02-01", 300.0), ("ghost", "2026-02-01", 99999.0)]  # balance for a deleted account
    bals = pd.DataFrame(rows, columns=["account_id", "month", "balance"])
    bals["source"] = "manual"
    bals.insert(0, "id", [f"e{i}" for i in range(len(bals))])
    return accts, bals


def fixture_net_worth_zero():
    accts = pd.DataFrame([("z1", "Fidelity", "401k", "Pranav"), ("z2", "Chase", "Credit Card", "Pranav")],
                         columns=["id", "bank_name", "account_type", "owner"])
    bals = pd.DataFrame([("b0", "z1", "2026-02-01", 100.0, "manual"), ("b1", "z2", "2026-02-01", -100.0, "manual")],
                        columns=["id", "account_id", "month", "balance", "source"])
    return accts, bals


def run_net_worth(freq, data=None):
    accts, bals = data or fixture_net_worth()
    return run_block("nw_overview_tab", {"load_net_worth_accounts": lambda u: accts.copy(),
                                         "load_net_worth_balances": lambda u: bals.copy()},
                     {"radio": lambda *a, **k: freq})


def fixture_overview_inputs():
    day = lambda **k: {"start_month": None, "end_month": None, **k}
    income = pd.DataFrame([
        day(amount=4000.0, frequency="Bi-weekly", start_month="2025-01-01"),
        day(amount=500.0, frequency="Monthly", start_month="2026-02-01", end_month="2026-12-31"),
    ])
    payments = pd.DataFrame([
        day(amount=1800.0, frequency="Monthly", category="Housing"),
        day(amount=300.0, frequency="Quarterly", category="Utilities", start_month="2025-06-01"),
        day(amount=250.0, frequency="Monthly", category="Savings"),
        day(amount=120.0, frequency="Monthly", category="Food & Dining", end_month="2026-01-31"),
    ])
    adj = pd.DataFrame([day(amount=-200.0, frequency="Monthly", start_month="2026-02-01", end_month="2026-02-28")])
    budget = pd.DataFrame([
        day(amount=600.0, frequency="Monthly", category="Food & Dining"),
        day(amount=150.0, frequency="Monthly", category="Transportation"),
        day(amount=900.0, frequency="Yearly", category="Travel"),
        day(amount=50.0, frequency="Weekly", category="Entertainment"),
    ])
    return income, payments, adj, budget


def run_monthly_summary(expenses_only, start=None, end=None):
    pick = {"Start Date": start, "End Date": end}  # None = keep the app's default (data min/max)
    return run_block("tab3", {"expenses_only": expenses_only.copy()},
                     {"date_input": lambda label, default=None, **k: pick[label] or default})


def fixture_summary_edge():
    """Gap months (Feb, Apr), a same-day repeat, a row with no category, boundary dates."""
    rows = [("2026-01-31", 100.0, "Food & Dining"), ("2026-01-31", 50.0, "Food & Dining"),
            ("2026-03-01", 200.0, "Travel"), ("2026-03-01", 25.0, None),   # no category: in the totals, not in the chart
            ("2026-03-31", 10.0, "Other"), ("2026-05-15", 5.0, "Food & Dining")]
    df = pd.DataFrame(rows, columns=["Date", "Amount", "Enhanced_Category"])
    df["Date"] = pd.to_datetime(df["Date"])
    return df


def scrub(o):
    """JSON-safe, NaN-free copy (NaN != NaN would make every check fail)."""
    if isinstance(o, dict):
        return {str(k): scrub(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [scrub(v) for v in o]
    if isinstance(o, pd.DataFrame):
        return jsonable(o)
    if isinstance(o, float) and o != o:
        return None
    if isinstance(o, (str, int, float, bool, type(None))):
        return o
    return str(o)


CSV_FIXTURES = {
    "discover/d.csv": "Trans. Date,Post Date,Description,Amount,Category\n"
                      "01/05/2026,01/06/2026,AMAZON MKTPLACE PMTS,42.17,Merchandise\n"
                      "01/09/2026,01/10/2026,REFUND AMAZON,-42.17,Merchandise\n"
                      "01/12/2026,01/13/2026,NETFLIX.COM,15.49,Services\n",
    "old_bilt/o.csv": "Transaction Date,Description,Debit/Credit\n"
                      "01/03/2026,SHELL OIL,-40.00\n01/04/2026,PAYMENT THANK YOU,500.00\n",
    "Venture_X/c_debitcredit.csv": "Transaction Date,Posted Date,Card No.,Description,Category,Debit,Credit\n"
                                   "2026-01-10,2026-01-11,4688,UBER *TRIP,Services,18.40,\n"
                                   "2026-01-11,2026-01-12,4688,LYFT RIDE,Services,22.00,\n"
                                   "2026-01-20,2026-01-21,4688,CAPITAL ONE AUTOPAY PYMT,Payment/Credit,,500.00\n"
                                   "2026-01-22,2026-01-23,4688,PRICE ADJUSTMENT,Merchandise,12.00,12.00\n",
    "Venture_X/c_single.csv": "Date,Merchant,Amount\n2026-01-15,WM SUPERCENTER,88.31\n",
    "Venture_X/c_empty.csv": "Transaction Date,Description,Debit,Credit\n",
    "Saver_one/s.csv": "Transaction Date,Posted Date,Card No.,Description,Category,Debit,Credit\n"
                       "2026-01-08,2026-01-09,1111,SAVOR DINING,Dining,55.00,\n"
                       "2026-01-09,2026-01-10,1111,CASH BACK,Awards and Rebate Credits,,5.00\n",
    "BestBuy/b.csv": "Transaction Date\tDescription\tDebit/Credit\n"
                     "01/07/2026\tBEST BUY 0123\t$1,234.56\n01/08/2026\tBEST BUY RETURN\t-$200.00\n",
    "Venture_X/c_variants.csv": "Trans Date,Merchant Name,Debit Amount,Payment,Transaction Category\n"
                                "2026-01-10,UBER *TRIP,18.40,,Services\n"
                                "not a date,LOST DATE ROW,5.00,,Services\n"
                                "2026-01-12,\"COMMA, INC\",,,Services\n"
                                "2026-01-13,AUTOPAY,,500.00,Payment/Credit\n",
    "Venture_X/c_credit_only.csv": "Date,Description,Credit\n2026-01-14,STATEMENT CREDIT,25.00\n",
    "Venture_X/c_noamount.csv": "Transaction Date,Description,Card No.\n2026-01-15,CARD NUMBER AS AMOUNT,4688\n",
    "old_bilt/o_bad.csv": "Transaction Date,Description,Debit/Credit\n01/03/2026,GOOD ROW,-40.00\n01/04/2026,GARBAGE AMOUNT,abc\n01/05/2026,BLANK AMOUNT,\n",
    "old_bilt/o_isodate.csv": "Transaction Date,Description,Debit/Credit\n2026-01-03,ISO DATE,-40.00\n",
    "BestBuy/b_bad.csv": "Transaction Date\tDescription\tDebit/Credit\n01/07/2026\tNOT AVAILABLE\tN/A\n01/08/2026\tCENTS\t$12.5\n",
    "Saver_one/s_blank.csv": "Transaction Date,Posted Date,Card No.,Description,Category,Debit,Credit\n2026-01-08,2026-01-09,1111,BOTH BLANK,Dining,,\n",
    "Saver_one/s_nocat.csv": "Transaction Date,Description,Debit,Credit\n2026-01-08,NO CATEGORY COLUMN,10.00,\n",
    "Bilt/bl_nocat.csv": "Transaction Date,Description,Amount\n2026-02-02,NO CATEGORY,31.25\n2026-02-03,BLANK AMOUNT,\n",
    "discover/d_commas.csv": "Trans. Date,Post Date,Description,Amount,Category\n01/05/2026,01/06/2026,BIG PURCHASE,\"1,234.56\",Merchandise\n",
    "discover/d_baddate.csv": "Trans. Date,Post Date,Description,Amount,Category\n2026-01-05,01/06/2026,ISO IN A US FILE,10.00,Merchandise\n",
    "discover/d_padless.csv": "Trans. Date,Post Date,Description,Amount,Category\n1/5/2026,1/6/2026,NO ZERO PADDING,10.00,\n",
    "discover/d_bom.csv": "\ufeffTrans. Date,Post Date,Description,Amount,Category\n01/05/2026,01/06/2026,BOM FILE,10.00,Merchandise\n",
    "Bilt/bl.csv": "Transaction Date,Description,Amount,Category\n"
                   "2026-02-02,SOME LOCAL DINER,31.25,Restaurants\n2026-02-05,STATEMENT CREDIT,-25.00,\n",
}
EXTRA_LOADERS = [("load_capital_one_data", "c_variants.csv"), ("load_capital_one_data", "c_credit_only.csv"), ("load_capital_one_data", "c_noamount.csv"), ("load_old_bilt_data", "o_bad.csv"), ("load_old_bilt_data", "o_isodate.csv"),
                 ("load_best_buy_data", "b_bad.csv"), ("load_saver_one_data", "s_blank.csv"), ("load_saver_one_data", "s_nocat.csv"),
                 ("load_bilt_data", "bl_nocat.csv"), ("load_discover_data", "d_commas.csv"), ("load_discover_data", "d_baddate.csv"),
                 ("load_discover_data", "d_padless.csv"), ("load_discover_data", "d_bom.csv")]
LOADERS = [("load_discover_data", "d.csv"), ("load_old_bilt_data", "o.csv"),
           ("load_capital_one_data", "c_debitcredit.csv"), ("load_capital_one_data", "c_single.csv"),
           ("load_capital_one_data", "c_empty.csv"), ("load_saver_one_data", "s.csv"),
           ("load_best_buy_data", "b.csv"), ("load_bilt_data", "bl.csv"),
           ("load_discover_data", "missing.csv")]


def read_csv_or(s3_key, committed):
    """A rule file from the synced S3 copy if it is there, else the committed one (the same fallback the harness gives the app)."""
    return pd.read_csv(io.StringIO(S3[s3_key])) if s3_key in S3 else pd.read_csv(os.path.join(DATA, committed))


def seed_all(rows, f):
    """Seed like merge_transactions_into_all stores it: categorized, with the Category Group / Enhanced_Category columns."""
    cols = ["Date", "Description", "Category", "Amount", "Bank", "Account", "Is_Return", "SimpleFIN_ID"]
    df = pd.DataFrame(rows, columns=cols)
    df["Date"] = pd.to_datetime(df["Date"]).dt.date
    S3["all_processed_transactions.csv"] = f["enhanced_categorize_transactions"](df).to_csv(index=False)


def sf_df(rows):
    """Rows shaped like run_simplefin_sync builds them: Date is a date object, Amount already sign-flipped."""
    df = pd.DataFrame(rows, columns=["Date", "Description", "Amount", "Bank", "Account", "SimpleFIN_ID"])
    df["Date"] = [datetime.date.fromisoformat(d) for d in df["Date"]]
    df["Category"], df["Is_Return"] = None, False
    return df


def run_importer(f):
    out = {}

    def attempt(label, fn):
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                res = fn()
            out[label] = {"ok": scrub(res), "csv": S3.get("all_processed_transactions.csv"),
                          "aliases": S3.get("bank_label_aliases.json")}
        except Exception as e:  # the app's behavior on bad input is part of the spec
            out[label] = {"error": f"{type(e).__name__}: {e}"}

    for fn_name, fname in LOADERS + EXTRA_LOADERS:
        S3.clear()
        S3.update(CSV_FIXTURES)
        attempt(f"loader_{fn_name}_{fname}", lambda: f[fn_name]("u", fname))
        out[f"loader_{fn_name}_{fname}"].pop("csv", None), out[f"loader_{fn_name}_{fname}"].pop("aliases", None)

    out["fixtures"] = dict(CSV_FIXTURES)  # the loaders' input files, so other ports can replay them

    def merge(df, bank):
        return lambda: f["merge_transactions_into_all"]("u", df, bank)

    S3.clear(); S3.update(CSV_FIXTURES)
    up = f["load_discover_data"]("u", "d.csv")
    S3.clear()
    attempt("merge_upload_first", merge(up, "Discover"))
    attempt("merge_upload_again_same_file", merge(up, "Discover"))

    S3.clear()
    sf1 = [("2026-01-10", "UBER *TRIP", 18.40, "Capital One", "Venture X (4688)", "s1"),
           ("2026-01-10", "UBER *TRIP", 18.40, "Capital One", "Venture X (4688)", "s2"),
           ("2026-01-11", "COFFEE", 4.50, "Capital One", "Venture X (4688)", "s3")]
    attempt("merge_sf_first_sync", merge(sf_df(sf1), "Capital One"))
    sf2 = [("2026-01-10", "UBER *TRIP", 19.00, "Capital One", "Venture X (4688)", "s1"),   # same id, amount revised
           ("2026-01-12", "COFFEE", 4.50, "Capital One", "Venture X (4688)", "s9"),        # pending re-issued under a new id
           ("2026-01-15", "BOOKSTORE", 30.00, "Capital One", "Venture X (4688)", "s4")]
    attempt("merge_sf_second_sync_upsert_and_reissue", merge(sf_df(sf2), "Capital One"))

    S3.clear()
    seed_all([("2026-01-10", "UBER *TRIP", "Services", 18.40, "Capital One", "", False, "")], f)
    attempt("merge_sf_after_manual_upload_same_charge", merge(sf_df(sf1[:1]), "Capital One"))

    S3.clear()
    S3["bank_label_aliases.json"] = json.dumps({"Venture X": "Capital One"})
    attempt("merge_with_bank_alias", merge(sf_df([("2026-01-10", "UBER *TRIP", 18.40, "Venture X", "Venture X (4688)", "s1")]), "Venture X"))

    seed = [("2026-01-03", "SOUTHWES AIR 5262", "Airlines", 301.50, "Discover", "", False, ""),
            ("2026-01-10", "UBER *TRIP", "Services", 18.40, "Capital One", "Venture X (4688)", False, "s1"),
            ("2026-01-11", "UBER *TRIP", "Services", 18.40, "Capital One", "", False, ""),   # dup pair, 1 day apart
            ("2026-01-12", "COFFEE", "Services", -4.50, "Capital One", "Venture X (4688)", False, "s3"),  # pre-fix wrong sign
            ("2026-01-13", "COFFEE", "Services", 4.50, "Capital One", "Venture X (4688)", False, "s9"),
            ("2026-01-14", "BOOKSTORE", "Shopping", -30.00, "Capital One", "Venture X (4688)", False, "s4"),
            ("2026-01-20", "CAPITAL ONE AUTOPAY PYMT", "Payment/Credit", -500.00, "Capital One", "Venture X (4688)", False, "s5"),
            ("2026-01-21", "NETFLIX.COM", "Services", 15.49, "Discover", "", False, ""),
            ("2026-01-21", "NETFLIX.COM", "Services", 15.49, "Discover", "", False, "")]  # genuine same-day repeat
    S3.clear(); seed_all(seed, f)
    attempt("load_all_transaction_data", lambda: f["load_all_transaction_data"]("u"))
    attempt("find_possible_duplicates", lambda: f["find_possible_duplicate_transactions"]("u"))
    attempt("sign_stats", lambda: f["simplefin_account_sign_stats"]("u", "Venture X (4688)"))
    for label, fn in [
        ("remove_account", lambda: f["remove_account_transactions"]("u", "Venture X (4688)")),
        ("delete_rows_first_match_only", lambda: f["delete_transaction_rows"](
            "u", [("2026-01-21", "NETFLIX.COM", 15.49, "Discover", "")])),
        ("relabel_account", lambda: f["relabel_account_transactions"]("u", "Venture X (4688)", "Capital One Venture X")),
        ("flip_signs", lambda: f["flip_simplefin_account_signs"]("u", "Venture X (4688)")),
        ("rename_bank_whole", lambda: f["rename_bank_in_transactions"]("u", "Discover", "Discover It")),
        ("rename_bank_one_account", lambda: f["rename_bank_in_transactions"](
            "u", "Capital One", "Venture X", new_account="Venture X (4688)", source_account="")),
    ]:
        S3.clear(); seed_all(seed, f)
        attempt(label, fn)
    return out


CAT_SEED = [("2026-01-11", "COFFEE", "Services", 4.50, "Capital One", "Venture X (4688)", False, "s3"),
            ("2026-01-10", "UBER *TRIP", "Services", 18.40, "Capital One", "", False, ""),
            ("2026-01-11", "LYFT RIDE", "Services", 22.00, "Capital One", "", False, ""),
            ("2026-01-16", "COT*FLT", "Other Travel", 230.00, "Capital One", "", False, ""),
            ("2026-01-17", "ZZZ UNKNOWN 1", "Misc", 9.00, "Bilt", "", False, ""),
            ("2026-01-18", "ZZZ UNKNOWN 1", "Misc", 11.00, "Bilt", "", False, "")]
FAKE_OS = types.SimpleNamespace(path=types.SimpleNamespace(  # keep the forms' "also write a local file" branch off disk
    join=os.path.join, dirname=os.path.dirname, exists=lambda p: False))


def run_category_mgmt(f, enhanced):
    out = {}
    keep = ["core_app_data/vendor_rules.csv", "Spend_categories.csv", "all_processed_transactions.csv"]

    def scenario(label, var, choice):
        S3.clear(); seed_all(CAT_SEED, f)
        log = run_block(var, {
            "enhanced_transactions": enhanced.copy(), "os": FAKE_OS, "re": re, "datetime": FrozenDT,
            **{k: f[k] for k in ("load_vendor_rules", "load_category_mapping", "load_csv_from_s3",
                                 "enhanced_categorize_transactions", "categorize_transactions",
                                 "apply_vendor_rules", "apply_manual_categories")},
        }, widgets(choice))
        out[label] = {"log": scrub(log), "s3": {k: S3.get(k) for k in keep if k in S3}}

    add = "Vendor Pattern (e.g., LYFT)"
    scenario("add_vendor_rule", "cat_tab1", {add: "COFFEE", "Category": "Dining", "Subcategory": ""})
    scenario("add_vendor_rule_duplicate_case_insensitive", "cat_tab1", {add: "lyft", "Category": "Rides"})
    scenario("add_vendor_rule_missing_category", "cat_tab1", {add: "COFFEE", "Category": ""})
    scenario("analyze_common_vendors", "cat_tab1", {add: "", "Analyze Transactions for Common Vendors": True})
    desc = "Select transaction description:"
    scenario("add_manual_mapping", "cat_tab2", {desc: "COFFEE", "Category:": "Dining & Coffee", "Subcategory:": ""})
    scenario("add_manual_mapping_duplicate", "cat_tab2", {desc: "COT*FLT", "Category:": "Trips"})
    for name, text in [("vendor_rule", "LYFT *1 RIDE 03-25"), ("manual_mapping", "COT*FLT"),
                       ("no_match", "ZZZ UNKNOWN 1"), ("literal_star_in_rule", "UBER *TRIP")]:
        scenario(f"test_categorization_{name}", "cat_tab3",
                 {"Enter a transaction description:": text, "Test Categorization": True})

    # Rule semantics: patterns are regexes (str.contains default), first rule wins per column.
    texts = ["UBER *TRIP", "UBERTRIP", "AMZN*MKTP US", "AMZNNMKTP", "AMAZON.COM", "AMAZONXCOM", "LYFT RIDE", "SHELL"]
    rules = [("UBER *TRIP", "Cat1", "Sub1"), ("AMZN*MKTP", "Cat2", "Sub2"), ("AMAZON.COM", "Cat3", "Sub3"),
             ("LYFT", "Cat4", None), ("LYFT RIDE", "Cat5", "Sub5"), ("SHELL", None, "OnlySub")]
    S3.clear()
    S3["core_app_data/vendor_rules.csv"] = pd.DataFrame(rules, columns=["vendor_pattern", "category", "subcategory"]).to_csv(index=False)
    df = pd.DataFrame({"Description": texts})
    out["rule_semantics"] = scrub(f["apply_vendor_rules"](df))

    # The whole pipeline on a few rows: bank-category group, vendor rules, then manual mappings (exact description, last row wins, blanks override).
    S3["core_app_data/vendor_rules.csv"] = pd.DataFrame(
        [("LYFT", "Transportation", "Rideshare"), ("UBER", "Transportation", None), ("COFFEE", "Dining", "Cafes"), ("AMAZON", "Shopping", "Online")],
        columns=["vendor_pattern", "category", "subcategory"]).to_csv(index=False)
    S3["Spend_categories.csv"] = pd.DataFrame(
        [("Lyft ride", "x", "Rides", "Transit"),              # exact text only: "LYFT RIDE" below does not match it
         ("AMAZON MKTP", "x", "Gadgets", "Shopping"),         # overrides the vendor rule's category and sub-category
         ("UBER EATS", "x", None, None),                      # blank fields override too: the vendor rule's category is lost
         ("COFFEE", "x", "Beans", "Groceries"), ("COFFEE", "x", "Latte", "Cafes & Bars")],  # duplicate: the last row wins
        columns=["Description", "Category", "Changed_Sub-Category", "Changed_Category"]).to_csv(index=False)
    texts = ["LYFT RIDE", "Lyft ride", "UBER TRIP", "UBER EATS", "AMAZON MKTP", "COFFEE", "SOME RESTAURANT", "ZZZ"]
    cats = ["Services", "Services", None, "Restaurants", "Merchandise", "Dining", "Restaurants", "Airlines"]
    enh = f["enhanced_categorize_transactions"](pd.DataFrame({"Description": texts, "Category": cats}))
    out["enhanced_semantics"] = scrub(enh[["Description", "Category", "Category Group", "New_Category", "Sub_Category", "Enhanced_Category"]])
    S3.pop("Spend_categories.csv")
    S3["core_app_data/vendor_rules.csv"] = "vendor_pattern,category,subcategory\n(,Bad,Regex\n"
    try:
        f["apply_vendor_rules"](df)
        out["rule_invalid_regex"] = "no error"
    except Exception as e:
        out["rule_invalid_regex"] = f"{type(e).__name__}: {e}"

    # Where does the manual-mapping file actually come from? Real loaders, cwd without / with the file.
    probe = "HALF PRICE BOOKS #002"  # in Spend_categories.csv, matched by no vendor rule
    base_rows = pd.concat([fixture_transactions(), pd.DataFrame([{
        "Date": pd.Timestamp("2026-02-08"), "Description": probe, "Category": "Merchandise",
        "Amount": 25.0, "Bank": "Bilt", "Account": "", "Is_Return": False}])], ignore_index=True)
    for label, with_file in [("env_missing", False), ("env_present", True)]:
        S3.clear()
        with tempfile.TemporaryDirectory() as tmp:
            if with_file:
                os.makedirs(os.path.join(tmp, "user_transactions_data"))
                shutil.copy(os.path.join(DATA, "Spend_categories.csv"), os.path.join(tmp, "user_transactions_data"))
            prev = os.getcwd(); os.chdir(tmp)
            saved = f["load_category_mapping"]
            f["load_category_mapping"] = f["real_load_category_mapping"]
            try:
                res = f["enhanced_categorize_transactions"](f["identify_related_refunds"](base_rows))
                out[f"category_mapping_{label}"] = {
                    "mapping_rows": len(f["real_load_category_mapping"]()),
                    "probe": res.loc[res["Description"] == probe, ["Enhanced_Category", "Sub_Category"]].iloc[0].to_dict()}
            finally:
                f["load_category_mapping"] = saved
                os.chdir(prev)
    S3.clear()
    return out


class FrozenDT(datetime.datetime):
    """The app's `datetime.now()` pinned so 'Last 30 Days' etc. stay reproducible."""
    @classmethod
    def now(cls, tz=None):
        return cls(2026, 2, 20, 12)


def widgets(choice):
    """Stub widgets: `choice` maps label -> value; unlisted widgets keep the app's own default."""
    return {
        "radio": lambda label, options, **k: choice.get(label, options[0]),
        "selectbox": lambda label, options=None, **k: choice.get(label, list(options)[k.get("index", 0)]),
        "date_input": lambda label, value=None, **k: choice.get(label, value),
        "checkbox": lambda label, value=False, **k: choice.get(label, value),
        "multiselect": lambda label, options=None, default=None, **k: choice.get(label, list(default)),
        "text_input": lambda label, value="", **k: choice.get(label, value),
        "slider": lambda label, min_value=None, max_value=None, value=None, **k: choice.get(label, value),
        "button": lambda label, **k: choice.get(label, False),
        "form_submit_button": lambda label, **k: choice.get(label, True),
    }


def run_category(expenses_only, **choice):
    return run_block("tab4", {"expenses_only": expenses_only.copy(), "datetime": FrozenDT}, widgets(choice))


def fixture_category_edge():
    """Edge cases for the Expense by Category tab (the app's 'now' is pinned to 2026-02-20 12:00)."""
    rows = [("2026-01-21", "BOUNDARY30", 10.0, "Food & Dining", "Groceries"),  # exactly 30 days before 'today': excluded from Last 30 Days
            ("2026-01-22", "INSIDE30", 20.0, "Food & Dining", "Groceries"),
            ("2026-02-20", "END DAY", 3.0, "Food & Dining", "Restaurants"),   # on the custom range's last day: inclusive
            ("2026-02-25", "FUTURE ROW", 5.0, "Food & Dining", "Restaurants")]  # after today: presets have no upper bound
    rows += [(f"2026-02-{d:02d}", f"SHOP {chr(65 + i)}", float(a), "Shopping", "General")  # 12 merchants: only the top 10 show
             for i, (d, a) in enumerate(zip(range(1, 13), [100, 90, 80, 70, 60, 55, 50, 45, 40, 35, 30, 25]))]
    rows += [("2026-02-03", "Uber", 15.0, "Transportation", "Rideshare"), ("2026-02-04", "UBER", 25.0, "Transportation", "Rideshare"),
             ("2026-02-05", "SHELL", 40.0, "Transportation", "Gas"),   # merchants group by the exact text: Uber and UBER are two bars
             ("2026-02-06", "NETFLIX", 12.0, "Entertainment", None),   # no subcategory: dropped from the subcategory view
             ("2026-02-07", "SPOTIFY", 9.0, "Entertainment", "Streaming"),
             ("2026-02-08", "MYSTERY", 7.0, None, "General")]          # no category: in the totals, not in the category views
    df = pd.DataFrame(rows, columns=["Date", "Description", "Amount", "Enhanced_Category", "Sub_Category"])
    df["Date"] = pd.to_datetime(df["Date"])
    return df


def fixture_trends_edge():
    """Gap months (Feb 2025, 2025-04..2025-12), a one-month year (2024), Mondays and Tuesdays only."""
    rows = [("2024-12-31", 10.0), ("2025-01-06", 20.0), ("2025-03-10", 30.0), ("2025-03-11", 5.0),
            ("2026-01-05", 40.0), ("2026-01-06", 1.0)]
    df = pd.DataFrame(rows, columns=["Date", "Amount"])
    df["Date"] = pd.to_datetime(df["Date"])
    return df


def run_trends(expenses_only):
    return run_block("tab5", {"expenses_only": expenses_only.copy()})


def run_comparison(expenses_only, **choice):
    return run_block("tab6", {"expenses_only": expenses_only.copy()}, widgets(choice))


def run_tx_details(enhanced, **choice):
    """The Transactions > Transaction Details sub-tab, run as the app wrote it."""
    return run_block("tab7a", {"enhanced_transactions": enhanced.copy()}, widgets(choice))


def fixture_tx_edge():
    """Transaction Details edge cases: a missing bank, a missing bank category, a return and a refund, a date tie within a bank, regex-looking text."""
    rows = [("2026-01-05", "UBER *TRIP", "Services", "Transportation", "Rideshare", 18.40, "Chase"),
            ("2026-01-09", "Uber Eats", "Restaurants", "Food & Dining", "Delivery", 31.00, "Chase"),
            ("2026-01-09", "SHELL OIL", "Gas", "Transportation", "Gas", 40.00, "Chase"),            # same date as Uber Eats: which is "last"?
            ("2026-01-12", "NETFLIX.COM", "Entertainment", "Entertainment", "Streaming", 15.49, "Amex"),
            ("2026-01-15", "AMAZON REFUND", "Merchandise", "Shopping", "General", -35.00, "Amex"),  # a negative amount
            ("2026-01-20", "ODD MERCHANT", None, "Shopping", "General", 12.00, "Amex"),              # no bank category
            ("2026-01-22", "NO BANK ROW", "Dining", "Food & Dining", "General", 9.00, None),         # no bank
            ("2026-01-25", "C++ CAFE", "Dining", "Food & Dining", "General", 6.50, "Amex"),
            ("2026-02-01", "SAME DAY A", "Dining", "Food & Dining", "General", 5.00, "Discover"),
            ("2026-02-01", "SAME DAY B", "Dining", "Food & Dining", "General", 7.00, "Discover"),
            ("2026-02-01", "OTHER BANK SAME DAY", "Dining", "Food & Dining", "General", 3.00, "Amex")]  # two banks share the newest date
    df = pd.DataFrame(rows, columns=["Date", "Description", "Category", "Enhanced_Category", "Sub_Category", "Amount", "Bank"])
    df["Date"] = pd.to_datetime(df["Date"])
    df["Account"], df["Is_Return"] = "", False
    return df


def fixture_comparison_edge():
    """Edge cases for Category Comparison: case-mismatched merchants, new merchants, >3 movers each way, a tie, a new category."""
    rows = [  # Date, Description, Amount, Category
        ("2026-03-02", "Chipotle", 10.0, "Food"), ("2026-03-03", "NETFLIX", 15.0, "Fun"), ("2026-03-04", "SHELL", 100.0, "Gas"),
        ("2026-03-05", "P1", 5.0, "Pets"), ("2026-03-06", "G1", 30.0, "Gifts"), ("2026-03-01", "RENT", 500.0, "Rent"),
        ("2026-03-07", "M1", 90.0, "Misc"), ("2026-03-08", "T1", 80.0, "Travel"), ("2026-03-08", "T2", 5.0, "Travel"),
        ("2026-03-09", "B1", 40.0, "Books"), ("2026-03-10", "MYSTERY", 7.0, None),
        ("2026-04-02", "CHIPOTLE", 70.0, "Food"),  # same merchant, different case
        ("2026-04-03", "NETFLIX", 15.0, "Fun"), ("2026-04-04", "HULU", 12.0, "Fun"),    # HULU is new
        ("2026-04-04", "SHELL", 140.0, "Gas"),
        ("2026-04-05", "P1", 5.0, "Pets"), ("2026-04-06", "P2", 20.0, "Pets"), ("2026-04-07", "P3", 12.0, "Pets"),
        ("2026-04-08", "P4", 9.0, "Pets"), ("2026-04-09", "P5", 4.0, "Pets"),           # 4 new merchants, only 3 listed
        ("2026-04-06", "G1", 50.0, "Gifts"), ("2026-04-10", "H1", 10.0, "Hobby"),         # Hobby: no March spending
        ("2026-04-01", "RENT", 450.0, "Rent"), ("2026-04-07", "M1", 50.0, "Misc"),
        ("2026-04-08", "T1", 50.0, "Travel"), ("2026-04-09", "B1", 20.0, "Books"), ("2026-04-10", "MYSTERY", 7.0, None),
        ("2026-05-04", "SHELL", 10.0, "Gas"), ("2026-05-01", "RENT", 500.0, "Rent")]
    df = pd.DataFrame(rows, columns=["Date", "Description", "Amount", "Enhanced_Category"])
    df["Date"] = pd.to_datetime(df["Date"])
    return df


def fixture_history(f, base):
    """Base fixture plus Nov/Dec 2025 rows (multi-year, repeat/new/vanished merchants), run through the real pipeline."""
    rows = [("2025-11-15", "WM SUPERCENTER #1216", "Merchandise", 70.00),
            ("2025-12-02", "UBER *TRIP", "Services", 10.00),
            ("2025-12-03", "NETFLIX.COM", "Services", 15.49),
            ("2025-12-04", "SOME LOCAL DINER", "Restaurants", 60.00),
            ("2025-12-05", "AMAZON MKTPLACE PMTS", "Merchandise", 200.00),
            ("2025-12-06", "SHELL OIL 1234", "Gas/Automotive", 30.00)]
    extra = pd.DataFrame(rows, columns=["Date", "Description", "Category", "Amount"])
    extra["Date"] = pd.to_datetime(extra["Date"])
    extra["Bank"], extra["Account"], extra["Is_Return"] = "Discover", "", False
    df = pd.concat([base, extra], ignore_index=True).sort_values("Date", kind="stable")
    return f["filter_expenses_only"](f["enhanced_categorize_transactions"](f["identify_related_refunds"](df)))


OV_COLS = ["amount", "frequency", "start_month", "end_month"]


def fixture_overview_edge():
    """Edge cases the base inputs lack: mid-month starts/ends, Quarterly income, case/NaN categories, Yearly adjustment."""
    day = lambda **k: {"start_month": None, "end_month": None, **k}
    income = pd.DataFrame([
        day(amount=4000.0, frequency="Bi-weekly", start_month="2026-02-01"),
        day(amount=3000.0, frequency="Quarterly", start_month="2026-02-01"),   # income has no Quarterly rule: counts as monthly
        day(amount=1000.0, frequency="Monthly", start_month="2026-02-15"),     # starts mid-month: NOT active in February
        day(amount=700.0, frequency="Monthly", start_month="2026-02-01", end_month="2026-02-15"),  # ends mid-month: still active
    ])
    payments = pd.DataFrame([
        day(amount=1800.0, frequency="Monthly", category="Housing"),
        day(amount=250.0, frequency="Monthly", category="savings"),   # headline test is case-sensitive, chart's is not
        day(amount=80.0, frequency="Monthly", category=None),         # counted in the headline; blank-named row in the chart
        day(amount=100.0, frequency="Monthly", category="Savings"),
        day(amount=300.0, frequency="Quarterly", category="Utilities", start_month="2026-02-15"),
    ])
    adj = pd.DataFrame([day(amount=-1200.0, frequency="Yearly", start_month="2026-02-01")])  # a "Yearly" adjustment is /12
    budget = pd.DataFrame([
        day(amount=900.0, frequency="Yearly", category="Travel"), day(amount=400.0, frequency="Monthly", category="Savings"),
        day(amount=55.0, frequency="Monthly", category=None), day(amount=600.0, frequency="Monthly", category="Food & Dining"),
    ])
    return income, payments, adj, budget


def fixture_overview_empty():
    mk = lambda extra=(): pd.DataFrame(columns=OV_COLS + list(extra))
    return mk(), mk(["category"]), mk(), mk(["category"])


def run_overview(year, month, expenses_only, f, inputs=None):
    income, payments, adj, budget = inputs or fixture_overview_inputs()
    return run_block("tab2", {
        "income_data": income, "recurring_payments": payments, "one_time_adjustment": adj,
        "monthly_budget_df": budget, "expenses_only": expenses_only,
        **{k: f[k] for k in ("calculate_active_monthly_income", "calculate_active_monthly_payments",
                             "calculate_monthly_payment")},
    }, {"selectbox": lambda label, **k: {"Select Year": year, "Select Month": month}[label]})


def run_simplefin(f):
    """Real run_simplefin_sync / merge_net_worth_accounts with the network, clock, encryption and
    Streamlit stubbed. Everything the sync writes (net-worth CSVs, routing settings, transactions) is captured."""
    sys.path.insert(0, os.path.join(ROOT, "Budget_101"))
    import simplefin_client as sc
    UTC = datetime.timezone.utc

    class Clock(datetime.datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 2, 20, 12, tzinfo=tz)

    class State(dict):
        __getattr__ = dict.get

    ev = {"warnings": [], "fetches": [], "last_sync": None, "payload": None}
    f.update(datetime=Clock, st=types.SimpleNamespace(session_state=State(username="u"),
             warning=lambda m: ev["warnings"].append(m)),
             sanitize_csv_field=sc.sanitize_csv_field, SimpleFINError=sc.SimpleFINError,
             match_reconnected_accounts=sc.match_reconnected_accounts, stale_account_ids=sc.stale_account_ids,
             load_simplefin_link=lambda u: "https://user:pw@bridge.example/simplefin",
             get_last_sync=lambda u: ev["last_sync"],
             set_last_sync=lambda u, when: ev.__setitem__("last_sync", when),
             load_simplefin_account_settings=lambda u: json.loads(S3.get("simplefin_account_settings.json", "{}")),
             save_simplefin_account_settings=lambda u, s: S3.__setitem__("simplefin_account_settings.json", json.dumps(s, indent=1, sort_keys=True)))

    def fetch(url, start_date=None):
        ev["fetches"].append(start_date.isoformat())
        if isinstance(ev["payload"], Exception):
            raise ev["payload"]
        return ev["payload"]
    f["fetch_accounts"] = fetch

    ts = lambda d: int(datetime.datetime.fromisoformat(d).replace(tzinfo=UTC).timestamp())
    tx = lambda i, d, amt, desc: {"id": i, "posted": ts(d), "amount": amt, "description": desc}
    acct = lambda i, org, name, bal, txs=(), **k: {"id": i, "org": {"name": org}, "name": name, "balance": bal,
                                                     "transactions": list(txs), **k}
    CHK = acct("sf_chk", "Chase", "Total Checking", "1500.25", [
        tx("t1", "2026-02-10", "-42.10", "AMAZON MKTPLACE"), tx("t2", "2026-02-11", "2500.00", "PAYROLL"),
        tx("t3", "2026-02-12", "-18.40", "=EVIL()")])  # purchases negative, payment/income positive; formula injection
    CARD = acct("sf_card", "Capital One", "Venture X (4688)", "-320.00", [
        tx("c1", "2026-02-09", "-60.00", "UBER *TRIP"), tx("c2", "2026-02-15", "500.00", "AUTOPAY PYMT")])
    BAD = acct("sf_bad", "Fidelity", "401k", "n/a", [], errors=["acct needs reauth"])  # unparseable balance
    NOID = {"name": "no id", "balance": "1"}

    out = {}

    def snap(label, res=None):
        out[label] = {"ret": scrub(res), "warnings": list(ev["warnings"]), "fetches": list(ev["fetches"]),
                      "last_sync": ev["last_sync"] and ev["last_sync"].isoformat(),
                      "state": dict(f["st"].session_state),
                      **{k: S3.get(k) for k in ["net_worth_accounts.csv", "net_worth_balances.csv",
                                                "simplefin_account_settings.json", "all_processed_transactions.csv"]}}
        ev["warnings"].clear(); ev["fetches"].clear()

    def sync(label, payload, force=True, fresh=False):
        if fresh:
            S3.clear(); f["st"].session_state.clear(); f["st"].session_state["username"] = "u"; ev["last_sync"] = None
        ev["payload"] = payload
        f["run_simplefin_sync"]("u", force=force)
        snap(label)

    sync("sync_first", {"accounts": [CHK, CARD, BAD, NOID], "errors": ["top-level notice"]}, fresh=True)
    # same month again: balance replaced (not appended), revised tx updated in place, new tx added
    CHK2 = acct("sf_chk", "Chase (Joint)", "Total Checking", "1600.00", [
        tx("t1", "2026-02-10", "-45.00", "AMAZON MKTPLACE"), tx("t4", "2026-02-18", "-9.99", "NETFLIX.COM")])
    sync("sync_second_org_drift_and_revision", {"accounts": [CHK2, CARD]})
    # a user-chosen label on one account
    st_ = json.loads(S3["simplefin_account_settings.json"]); st_["sf_card"]["custom_bank"] = "Venture X"
    S3["simplefin_account_settings.json"] = json.dumps(st_)
    sync("sync_custom_bank_label", {"accounts": [CHK2, CARD]})
    # routing off: NW off for checking, transactions off for card -> self-heal removes rows
    st_ = json.loads(S3["simplefin_account_settings.json"])
    st_["sf_chk"]["net_worth"], st_["sf_card"]["transactions"] = False, False
    S3["simplefin_account_settings.json"] = json.dumps(st_)
    sync("sync_routing_off_selfheal", {"accounts": [CHK2, CARD]})
    # reconnect: ids re-issued -> re-pointed, no duplicate accounts
    sync("sync_reconnect_new_ids", {"accounts": [dict(CARD, id="sf_card_NEW"), dict(CHK2, id="sf_chk_NEW")]})
    # a connection error leaves data alone
    before = dict(S3)
    sync("sync_fetch_error", sc.SimpleFINError("HTTP 403"))
    out["sync_fetch_error"]["data_unchanged"] = before == S3
    # staleness gate (not forced)
    ev["last_sync"] = datetime.datetime(2026, 2, 20, 9, tzinfo=UTC)
    f["st"].session_state.clear(); f["st"].session_state["username"] = "u"
    sync("auto_fresh_skips", {"accounts": [CARD]}, force=False)
    ev["last_sync"] = datetime.datetime(2026, 2, 20, 7, tzinfo=UTC)
    f["st"].session_state.clear(); f["st"].session_state["username"] = "u"
    sync("auto_stale_syncs", {"accounts": [CARD]}, force=False)
    sync("auto_second_call_same_session_skips", {"accounts": [CHK2]}, force=False)
    sync("no_accounts", {"accounts": []}, fresh=True)

    # merge_net_worth_accounts
    def seed_nw(accts, bals):
        S3.clear()
        S3["net_worth_accounts.csv"] = pd.DataFrame(accts, columns=["id", "bank_name", "account_type", "account_name", "source", "simplefin_account_id"]).to_csv(index=False)
        S3["net_worth_balances.csv"] = pd.DataFrame(bals, columns=["id", "account_id", "month", "balance", "source"]).to_csv(index=False)

    manual = ("m1", "Chase", "Checking", "Joint Checking", "manual", "")
    synced = ("s1", "Chase Bank", "Other", "Total Checking", "simplefin", "sf_chk")
    jan, feb, mar = "2026-01-01", "2026-02-01", "2026-03-01"
    mb = [("b1", "m1", jan, 100.0, "manual"), ("b2", "m1", feb, 200.0, "manual")]
    sb = [("b3", "s1", feb, 250.0, "simplefin"), ("b4", "s1", mar, 300.0, "simplefin")]

    def merge(label, accts, bals, keep, remove, txs=None):
        seed_nw(accts, bals)
        if txs:
            seed_all(txs, f)
        try:
            ret = f["merge_net_worth_accounts"]("u", keep, remove)
            out[label] = {"ret": ret, "accounts": S3["net_worth_accounts.csv"], "balances": S3["net_worth_balances.csv"],
                          "txs": S3.get("all_processed_transactions.csv"), "aliases": S3.get("bank_label_aliases.json")}
        except Exception as e:
            out[label] = {"error": f"{type(e).__name__}: {e}"}

    merge("merge_manual_keeps_simplefin_removed", [manual, synced], mb + sb, "m1", "s1")
    merge("merge_simplefin_kept_manual_removed", [manual, synced], mb + sb, "s1", "m1")
    merge("merge_with_tx_bank_relabel", [manual, synced], mb + sb, "m1", "s1",
          [("2026-02-10", "COFFEE", "Services", 4.5, "Chase Bank", "Total Checking", False, "x1"),
           ("2026-02-10", "COFFEE", "Services", 4.5, "Chase", "", False, "")])
    merge("merge_missing_account", [manual], mb, "m1", "nope")
    merge("merge_same_account", [manual], mb, "m1", "m1")
    return out


def compute():
    f = load_app_functions()
    base = fixture_transactions()
    refunds = f["identify_related_refunds"](base)
    enhanced = f["enhanced_categorize_transactions"](refunds)
    expenses = f["filter_expenses_only"](enhanced)
    hist = fixture_history(f, base)
    rec = fixture_recurring()
    refs = ["2025-02-15", "2026-01-15", "2026-03-31", "2026-04-01"]
    return {
        "after_refund_detection": jsonable(refunds),
        "after_categorization": jsonable(enhanced),
        "expenses_only": jsonable(expenses),
        "expense_totals_by_category": {
            k: round(float(v), 6) for k, v in expenses.groupby("Enhanced_Category")["Amount"].sum().sort_index().items()
        },
        "monthly_amounts": {fr: round(float(f["calculate_monthly_payment"](1200.0, fr)), 6)
                            for fr in ["Monthly", "Bi-weekly", "Weekly", "Yearly", "Quarterly", "Other"]},
        "income_active_by_date": {d: round(float(f["calculate_active_monthly_income"](rec, d)), 6) for d in refs},
        "payments_active_by_date": {d: round(float(f["calculate_active_monthly_payments"](rec, d)), 6) for d in refs},
        "net_worth_monthly": run_net_worth("Monthly"),
        "net_worth_yearly": run_net_worth("Yearly"),
        "net_worth_edge_monthly": run_net_worth("Monthly", fixture_net_worth_edge()),
        "net_worth_edge_yearly": run_net_worth("Yearly", fixture_net_worth_edge()),
        "net_worth_zero_total": run_net_worth("Monthly", fixture_net_worth_zero()),
        "net_worth_empty": run_net_worth("Monthly", (pd.DataFrame(columns=["id", "bank_name", "account_type", "owner"]),
                                                     pd.DataFrame(columns=["id", "account_id", "month", "balance", "source"]))),
        # inputs, so the TypeScript port is tested on exactly the data the Python app saw
        "net_worth_inputs": {k: {"accounts": jsonable(a), "balances": jsonable(b)} for k, (a, b) in {
            "base": fixture_net_worth(), "edge": fixture_net_worth_edge(), "zero": fixture_net_worth_zero()}.items()},
        "monthly_summary_full": run_monthly_summary(expenses),
        "monthly_summary_feb": run_monthly_summary(expenses, "2026-02-01", "2026-02-28"),
        "monthly_summary_empty": run_monthly_summary(expenses, "2027-01-01", "2027-12-31"),
        "monthly_summary_edge_full": run_monthly_summary(fixture_summary_edge()),
        "monthly_summary_edge_one_day": run_monthly_summary(fixture_summary_edge(), datetime.date(2026, 3, 1), datetime.date(2026, 3, 1)),
        "monthly_summary_edge_last_day_inclusive": run_monthly_summary(fixture_summary_edge(), datetime.date(2026, 1, 31), datetime.date(2026, 1, 31)),
        "monthly_summary_edge_reversed": run_monthly_summary(fixture_summary_edge(), datetime.date(2026, 5, 1), datetime.date(2026, 1, 1)),
        "summary_inputs": {"edge": jsonable(fixture_summary_edge())},
        **{f"category_{name}": run_category(expenses, **c) for name, c in {
            "all_time": {},
            "last30_subcats": {"Select Time Period": "Last 30 Days", "Select View": "Categories with Subcategories"},
            "last3m": {"Select Time Period": "Last 3 Months"},
            "all_time_transport_rideshare": {"Select Category": "Transportation", "Select Subcategory": "Rideshare"},
            "custom_jan": {"Select Time Filter Type": "Custom Date Range",
                           "Start Date": datetime.date(2026, 1, 1), "End Date": datetime.date(2026, 1, 31)},
            "custom_empty": {"Select Time Filter Type": "Custom Date Range",
                             "Start Date": datetime.date(2025, 1, 1), "End Date": datetime.date(2025, 1, 31)},
            "month_2026_01": {"Select Time Filter Type": "Specific Month/Year", "Select Year": 2026, "Select Month": 1},
            "month_2026_02": {"Select Time Filter Type": "Specific Month/Year", "Select Year": 2026, "Select Month": 2},
        }.items()},
        **{f"category_edge_{name}": run_category(fixture_category_edge(), **c) for name, c in {
            "last30": {"Select Time Period": "Last 30 Days"},
            "last30_subcats": {"Select Time Period": "Last 30 Days", "Select View": "Categories with Subcategories"},
            "custom": {"Select Time Filter Type": "Custom Date Range",
                       "Start Date": datetime.date(2026, 1, 21), "End Date": datetime.date(2026, 2, 20)},
            "all_time_subcats": {"Select View": "Categories with Subcategories"},
            "shopping_top10": {"Select Category": "Shopping"},
            "transport_all": {"Select Category": "Transportation"},
            "transport_gas": {"Select Category": "Transportation", "Select Subcategory": "Gas"},
            "entertainment": {"Select Category": "Entertainment"},
        }.items()},
        "category_inputs": {"edge": jsonable(fixture_category_edge())},
        **{f"importer_{k}": v for k, v in run_importer(f).items()},
        **{f"catmgmt_{k}": v for k, v in run_category_mgmt(f, enhanced).items()},
        **{f"simplefin_{k}": v for k, v in run_simplefin(f).items()},
        "trends_single_year": run_trends(expenses),
        "trends_multi_year": run_trends(hist),
        "trends_edge": run_trends(fixture_trends_edge()),
        "trends_empty": run_trends(pd.DataFrame({"Date": pd.to_datetime([]), "Amount": []})),
        "trends_inputs": {"multi": jsonable(hist[["Date", "Amount"]]), "edge": jsonable(fixture_trends_edge())},
        **{f"comparison_{name}": run_comparison(src, **c) for name, src, c in [
            ("jan_vs_feb", hist, {}),
            ("dec_vs_jan", hist, {"Select First Month": "2025-12", "Select Second Month": "2026-01"}),
            ("first3_categories", hist, {"Show All Categories": False}),
            ("shopping_trend", hist, {"Select a Category to View Trend": "Shopping"}),
            ("one_month_only", expenses[expenses["Date"] >= "2026-02-01"], {}),
            ("edge_mar_vs_apr", fixture_comparison_edge(), {"Select First Month": "2026-03", "Select Second Month": "2026-04"}),
            ("edge_default_months", fixture_comparison_edge(), {}),
            ("edge_subset", fixture_comparison_edge(), {"Select First Month": "2026-03", "Select Second Month": "2026-04",
                                                        "Show All Categories": False, "Select Categories to Compare": ["Gas", "Rent", "Food"]}),
            ("edge_trend_gas", fixture_comparison_edge(), {"Select First Month": "2026-03", "Select Second Month": "2026-04",
                                                           "Select a Category to View Trend": "Gas"}),
        ]},
        **{f"txdetails_{name}": run_tx_details(fixture_tx_edge(), **c) for name, c in [
            ("all", {}),
            ("bank_chase", {"Filter by Bank": ["Chase"]}),
            ("categories_drop_missing", {"Filter by Category": ["Food & Dining", "Shopping"]}),
            ("amount_range", {"Amount Range": (6.0, 31.0)}),
            ("search_description_case_insensitive", {"Search Transactions": "uber"}),
            ("search_bank_category", {"Search Transactions": "dining"}),
            ("search_regex_alternation", {"Search Transactions": "netflix|shell"}),
            ("search_dot_matches_all", {"Search Transactions": "."}),
            ("search_missing_category_description_matches", {"Search Transactions": "odd"}),
            ("search_no_match", {"Search Transactions": "zzz"}),
            ("search_star_is_regex", {"Search Transactions": "AMAZON*"}),
        ]},
        "txdetails_inputs": jsonable(fixture_tx_edge()),
        "comparison_inputs": {"hist": jsonable(hist[["Date", "Description", "Amount", "Enhanced_Category"]]),
                              "edge": jsonable(fixture_comparison_edge())},
        # Feb: all sections; Jan: recurring item ends; Jun: no expenses (empty branch); Dec 2025: year rollover
        **{f"overview_{y}_{m:02d}": run_overview(y, m, expenses, f)
           for y, m in [(2026, 2), (2026, 1), (2026, 6), (2025, 12)]},
        "overview_edge_2026_02": run_overview(2026, 2, expenses, f, fixture_overview_edge()),
        "overview_edge_2026_01_zero_income": run_overview(2026, 1, expenses, f, fixture_overview_edge()),
        "overview_empty_inputs_2026_02": run_overview(2026, 2, expenses, f, fixture_overview_empty()),
        "overview_no_expenses_2026_02": run_overview(
            2026, 2, pd.DataFrame({"Date": pd.to_datetime([]), "Amount": [], "Enhanced_Category": []}), f),
        # inputs, so the TypeScript port is tested on exactly the data the Python app saw
        "overview_inputs": {k: dict(zip(["income", "payments", "adjustments", "budget"], map(jsonable, v)))
                            for k, v in {"base": fixture_overview_inputs(), "edge": fixture_overview_edge(),
                                         "empty": fixture_overview_empty()}.items()},
        "recurring_inputs": jsonable(fixture_recurring()),
    }


def load_real(folder):
    """Load a synced copy of the S3 folder into the harness's fake S3 and return the app's functions."""
    f = load_app_functions()
    for root, _, names in os.walk(folder):
        for n in names:
            if not n.startswith("."):
                p = os.path.join(root, n)
                S3[os.path.relpath(p, folder).replace(os.sep, "/")] = open(p, encoding="utf-8").read()
    return f


def real_summary(folder):
    """Same app code, YOUR data: golden/real/data/ mirrors s3://<bucket>/<user>/user_transactions_data/.
    Writes golden/real/summary.json (gitignored). The TS port must reproduce it from the same files."""
    f = load_real(folder)
    allx = f["enhanced_categorize_transactions"](f["load_all_transaction_data"]("u"))
    exp = f["filter_expenses_only"](allx).assign(Month=lambda d: d["Date"].dt.strftime("%Y-%m"))
    out = {"rows": len(allx), "expense_rows": len(exp),
           "expenses_by_month_category": {m: {c: round(float(v), 2) for c, v in g.groupby("Enhanced_Category")["Amount"].sum().sort_index().items()}
                                          for m, g in exp.groupby("Month")}}
    if "net_worth_balances.csv" in S3:
        b = pd.read_csv(io.StringIO(S3["net_worth_balances.csv"]))
        out["net_worth_total_by_month"] = {m: round(float(v), 2) for m, v in b.groupby("month")["balance"].sum().sort_index().items()}
    dest = os.path.join(os.path.dirname(folder.rstrip("/")), "summary.json")
    json.dump(out, open(dest, "w"), indent=1, sort_keys=True)
    print(f"wrote {dest}: {out['rows']} rows, {len(out['expenses_by_month_category'])} months")


def main():
    if "--real" in sys.argv:
        return real_summary(sys.argv[sys.argv.index("--real") + 1])
    got = json.loads(json.dumps(compute(), sort_keys=True))
    if "--update" in sys.argv:
        json.dump(got, open(EXPECTED, "w"), indent=1, sort_keys=True)
        print(f"wrote {EXPECTED}")
        return
    want = json.load(open(EXPECTED))
    bad = [k for k in want.keys() | got.keys() if want.get(k) != got.get(k)]
    assert not bad, f"golden mismatch in: {bad} (run with --update only if the change is intended)"
    print(f"OK: {len(want)} golden sections match")


if __name__ == "__main__":
    main()
