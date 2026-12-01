from collections import defaultdict
from itertools import combinations

import streamlit as st
from streamlit_free_text_select import st_free_text_select

# Import login functionality
from login import login_page
# Import S3 utilities
from s3_utils import read_file_from_s3, list_files_in_user_folder

# Check if user wants to see the main app
if "show_main_app" not in st.session_state:
    st.session_state.show_main_app = False

# Check if user is authenticated
if "authenticated" not in st.session_state:
    st.session_state.authenticated = False

# If not authenticated or not continuing to main app, show login page
if not st.session_state.authenticated or not st.session_state.show_main_app:
    login_page()
    st.stop()  # Stop execution here if showing login page

# Continue with main app if authenticated
from simplefin_client import exchange_setup_token, fetch_accounts, sanitize_csv_field, SimpleFINError, match_reconnected_accounts, stale_account_ids
from simplefin_store import (
    save_simplefin_link, load_simplefin_link, delete_simplefin_link,
    get_last_sync, set_last_sync,
    load_simplefin_account_settings, save_simplefin_account_settings,
)

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
from datetime import datetime, timedelta, timezone
import glob
import plotly.express as px
import plotly.graph_objects as go
import calendar
import difflib
from PIL import Image
import numpy as np
import re
import json
from io import StringIO

# Set page configuration
st.set_page_config(
    page_title="Family Expense Tracker",
    page_icon="💰",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Helper function to load data from S3
def load_csv_from_s3(username, subfolder, filename, **kwargs):
    """Load a CSV file from S3 and return as pandas DataFrame."""
    file_path = f"{subfolder}/{filename}"
    file_content = read_file_from_s3(username, file_path)

    if file_content is None:
        return None

    if kwargs.get("separator") == "tab":
        return pd.read_csv(StringIO(file_content), sep="\t")

    # Convert string content to DataFrame using StringIO
    return pd.read_csv(StringIO(file_content), dtype=kwargs.get("dtype"))

# Utility functions for data processing
def load_discover_data(username, file_name):
    """Load and process Discover card transaction data from S3."""
    df = load_csv_from_s3(username, "user_transactions_data/discover", file_name)
    if df is None:
        return pd.DataFrame()

    # Convert date columns to datetime
    df['Trans. Date'] = pd.to_datetime(df['Trans. Date'], format='%m/%d/%Y')
    # Ensure amount is treated correctly (positive for expenses, negative for payments/credits)
    df['Amount'] = pd.to_numeric(df['Amount'])

    # Flag returns - for Discover, returns are typically indicated by negative amounts
    # Also check for cases where a merchant might have a matching debit and credit pair
    df['Is_Return'] = False

    # Add a 'Bank' column
    df['Bank'] = 'Discover'
    # Standardize column names
    df = df.rename(columns={
        'Trans. Date': 'Date',
        'Post Date': 'Posted Date',
        'Amount': 'Amount',
        'Category': 'Category'
    })
    return df

def load_old_bilt_data(username, file_name):
    """Load and process old_bilt transaction data from S3.
    Note: For old_bilt, credit and debit are reversed from the standard convention.
    Negative values in the 'Debit/Credit' column represent expenses (debits).
    Positive values in the 'Debit/Credit' column represent payments/credits."""
    df = load_csv_from_s3(username, "user_transactions_data/old_bilt", file_name)
    if df is None:
        return pd.DataFrame()

    # Convert date column to datetime
    df['Transaction Date'] = pd.to_datetime(df['Transaction Date'], format='%m/%d/%Y')

    # Convert Debit/Credit to numeric
    df['Debit/Credit'] = pd.to_numeric(df['Debit/Credit'], errors='coerce')

    # For old_bilt: Negative values are expenses (debits), positive values are payments (credits)
    # This is the opposite of our standard convention, so we'll multiply by -1
    df['Amount'] = df['Debit/Credit'] * -1

    # Flag returns - for old_bilt, returns would typically be indicated by positive values
    df['Is_Return'] = df['Debit/Credit'] > 0

    # Add a 'Bank' column
    df['Bank'] = 'old_bilt'

    # Standardize column names
    df = df.rename(columns={
        'Transaction Date': 'Date',
        'Description': 'Description',
    })

    # If we need a Category column but it doesn't exist
    if 'Category' not in df.columns:
        df['Category'] = None

    return df

def load_capital_one_data(username, file_name):
    """Load and process Capital One transaction data from S3."""
    df = load_csv_from_s3(username, "user_transactions_data/Venture_X", file_name)
    if df is None:
        return pd.DataFrame()

    # Print columns for debugging
    print(f"Capital One file columns: {list(df.columns)}")

    # Check if dataframe has content
    if df.empty:
        print(f"CSV file is empty: {file_name}")
        return pd.DataFrame()

    try:
        # Common variations of date column names
        date_col_options = ['Transaction Date', 'Trans Date', 'Date', 'Posted Date', 'Transaction_Date']
        date_col = None

        # Find the first matching date column
        for col in date_col_options:
            if col in df.columns:
                date_col = col
                break

        # If no date column found, create a default one with today's date
        if date_col is None:
            print(f"No date column found in {file_name}. Using today's date.")
            df['Date'] = pd.to_datetime('today')
        else:
            # Convert date column to datetime
            df['Date'] = pd.to_datetime(df[date_col], errors='coerce')

        # Common variations of debit/credit column names
        debit_col_options = ['Debit', 'Debit Amount', 'Amount']
        credit_col_options = ['Credit', 'Credit Amount', 'Payment']

        # Find matching debit column
        debit_col = None
        for col in debit_col_options:
            if col in df.columns:
                debit_col = col
                break

        # Find matching credit column
        credit_col = None
        for col in credit_col_options:
            if col in df.columns:
                credit_col = col
                break

        # If we have both debit and credit columns
        if debit_col and credit_col:
            df['Debit'] = pd.to_numeric(df[debit_col], errors='coerce').fillna(0)
            df['Credit'] = pd.to_numeric(df[credit_col], errors='coerce').fillna(0)
            df['Is_Return'] = (df['Debit'] > 0) & (df['Credit'] > 0) & (df['Debit'] == df['Credit'])
            df['Amount'] = df['Debit'] - df['Credit']
        # If we only have one amount column
        elif debit_col:
            df['Amount'] = pd.to_numeric(df[debit_col], errors='coerce').fillna(0)
            df['Is_Return'] = False
        elif credit_col:
            df['Amount'] = pd.to_numeric(df[credit_col], errors='coerce').fillna(0)
            df['Is_Return'] = False
        else:
            # If no amount column found, look for a column with numeric values
            amount_col = None
            for col in df.columns:
                if pd.api.types.is_numeric_dtype(df[col]):
                    amount_col = col
                    break

            if amount_col:
                df['Amount'] = pd.to_numeric(df[amount_col], errors='coerce').fillna(0)
            else:
                print(f"No amount column found in {file_name}. Using zeros.")
                df['Amount'] = 0

            df['Is_Return'] = False

        # Check for description column
        desc_col_options = ['Description', 'Desc', 'Transaction Description', 'Merchant', 'Merchant Name']
        desc_col = None

        for col in desc_col_options:
            if col in df.columns:
                desc_col = col
                break

        if desc_col:
            df['Description'] = df[desc_col]
        else:
            df['Description'] = f"Transaction from {file_name}"

        # Check for category column
        cat_col_options = ['Category', 'Transaction Category', 'Type']
        cat_col = None

        for col in cat_col_options:
            if col in df.columns:
                cat_col = col
                break

        if cat_col:
            df['Category'] = df[cat_col]
        else:
            df['Category'] = 'Uncategorized'

        # Add bank column
        df['Bank'] = 'Capital One'

        # Return only the columns we need
        required_cols = ['Date', 'Description', 'Category', 'Amount', 'Bank', 'Is_Return']
        missing_cols = set(required_cols) - set(df.columns)

        # Add any missing columns
        for col in missing_cols:
            if col == 'Is_Return':
                df[col] = False
            else:
                df[col] = None

        return df[required_cols]

    except Exception as e:
        print(f"Error processing Capital One data from {file_name}: {str(e)}")
        # Return empty DataFrame with the expected columns
        return pd.DataFrame(columns=['Date', 'Description', 'Category', 'Amount', 'Bank', 'Is_Return'])

def load_saver_one_data(username, file_name):
    """Load and process Saver One transaction data from S3."""
    df = load_csv_from_s3(username, "user_transactions_data/Saver_one", file_name)
    if df is None:
        return pd.DataFrame()

    # Convert date columns to datetime
    df['Transaction Date'] = pd.to_datetime(df['Transaction Date'])
    # Calculate amount (credit is negative, debit is positive for consistency)
    df['Debit'] = pd.to_numeric(df['Debit'], errors='coerce').fillna(0)
    df['Credit'] = pd.to_numeric(df['Credit'], errors='coerce').fillna(0)

    # Handle returns: if credit exists, mark as return/payment
    df['Is_Return'] = df['Credit'] > 0

    # For regular transactions: debit is positive, credit is negative (for consistency)
    df['Amount'] = df['Debit'] - df['Credit']

    # Add a 'Bank' column
    df['Bank'] = 'Saver One'
    # Standardize column names
    df = df.rename(columns={
        'Transaction Date': 'Date',
        'Category': 'Category'
    })

    return df

def load_best_buy_data(username, file_name):

    df = load_csv_from_s3(username=username, subfolder="user_transactions_data/BestBuy", filename=file_name, separator='tab')
    if df is None:
        return pd.DataFrame()

    # Convert date column to datetime
    df['Transaction Date'] = pd.to_datetime(df['Transaction Date'], format='%m/%d/%Y')

    # Convert Debit/Credit to numeric
    # Strip currency symbols and thousands separators like '$' and ',' before conversion
    df['Debit/Credit'] = pd.to_numeric(
        df['Debit/Credit'].astype(str).str.replace(r'[$,]', '', regex=True),
        errors='coerce'
    )

    #
    df['Amount'] = df['Debit/Credit']

    # Flag returns - for Best Buy, returns would typically be indicated by negative values
    df['Is_Return'] = df['Debit/Credit'] < 0

    # Add a 'Bank' column
    df['Bank'] = 'Best Buy'

    # Standardize column names
    df = df.rename(columns={
        'Transaction Date': 'Date',
        'Description': 'Description',
    })

    # If we need a Category column but it doesn't exist
    if 'Category' not in df.columns:
        df['Category'] = None

    return df


def load_bilt_data(username, file_name):
    """Load and process Bilt card transaction data from S3."""
    df = load_csv_from_s3(username, "user_transactions_data/Bilt", file_name)
    if df is None:
        return pd.DataFrame()

    # Convert date column to datetime (ISO format YYYY-MM-DD)
    df['Transaction Date'] = pd.to_datetime(df['Transaction Date'])

    # Convert Amount to numeric
    df['Amount'] = pd.to_numeric(df['Amount'], errors='coerce').fillna(0)

    # Flag returns/payments - negative amounts are payments or credits
    df['Is_Return'] = df['Amount'] < 0

    # Add a 'Bank' column
    df['Bank'] = 'Bilt'

    # Standardize column names
    df = df.rename(columns={'Transaction Date': 'Date'})

    # If no Category column exists, add one
    if 'Category' not in df.columns:
        df['Category'] = None

    return df


@st.cache_data(ttl=300, show_spinner=False)
def load_all_transaction_data(username):
    """Load all transaction data from the aggregated S3 CSV for the user."""
    try:
        # Attempt to read the combined processed transactions file from S3
        combined_df = load_csv_from_s3(username, "user_transactions_data", "all_processed_transactions.csv")
        if combined_df is None or combined_df.empty:
            return pd.DataFrame(columns=['Date', 'Description', 'Category', 'Amount', 'Bank', 'Account', 'Is_Return'])

        # Ensure proper dtypes and columns
        columns_to_keep = ['Date', 'Description', 'Category', 'Amount', 'Bank', 'Account', 'Is_Return']
        # Some banks may not have Category/Account/Is_Return; enforce presence
        for col in columns_to_keep:
            if col not in combined_df.columns:
                combined_df[col] = None if col not in ['Amount', 'Is_Return'] else (0 if col == 'Amount' else False)
        combined_df['Account'] = combined_df['Account'].fillna('')

        # Normalize/convert types
        combined_df['Date'] = pd.to_datetime(combined_df['Date'], format='mixed', errors='coerce')
        combined_df['Amount'] = pd.to_numeric(combined_df['Amount'], errors='coerce')
        combined_df['Is_Return'] = combined_df['Is_Return'].fillna(False).astype(bool)

        combined_df = combined_df[columns_to_keep]
        combined_df = identify_related_refunds(combined_df)
        combined_df = combined_df.sort_values('Date')
        return combined_df
    except Exception as e:
        print(f"Error loading aggregated transactions: {e}")
        return pd.DataFrame(columns=['Date', 'Description', 'Category', 'Amount', 'Bank', 'Account', 'Is_Return'])


def load_bank_aliases(username):
    """Persistent {old_bank_label: new_bank_label} map, so a rename made via
    rename_bank_in_transactions sticks for transactions synced/uploaded later —
    not just the historical rows that already existed at rename time."""
    try:
        content = read_file_from_s3(username, 'bank_label_aliases.json')
        if content:
            return json.loads(content)
    except Exception as e:
        print(f"Error loading bank label aliases from S3: {e}")
    return {}


def save_bank_aliases(username, aliases):
    from s3_utils import write_file_to_s3
    try:
        write_file_to_s3(username, 'bank_label_aliases.json', json.dumps(aliases, indent=2))
    except Exception as e:
        print(f"Error saving bank label aliases to S3: {e}")


def merge_transactions_into_all(username, new_df, bank_name):
    """Categorize, dedupe, and merge new_df into the user's aggregated
    all_processed_transactions.csv. Shared by manual CSV upload and SimpleFIN
    sync so both sources use one dedup implementation.

    new_df columns: ['Date', 'Description', 'Category', 'Amount', 'Bank', 'Is_Return'],
    plus an optional 'Account' (specific account name, e.g. distinguishing two
    SimpleFIN accounts at the same bank_name/org) — defaults to '' if absent.
    """
    from s3_utils import write_file_to_s3
    if 'Account' not in new_df.columns:
        new_df = new_df.copy()
        new_df['Account'] = ''

    aliases = load_bank_aliases(username)
    if aliases:
        new_df = new_df.copy()
        new_df['Bank'] = new_df['Bank'].replace(aliases)
        bank_name = aliases.get(bank_name, bank_name)

    processed_df = enhanced_categorize_transactions(new_df)

    existing_df = load_csv_from_s3(username, "user_transactions_data", "all_processed_transactions.csv", dtype={'SimpleFIN_ID': str})
    if existing_df is None or existing_df.empty:
        existing_df = pd.DataFrame(columns=['Date', 'Description', 'Category', 'Amount', 'Bank', 'Account', 'Is_Return'])

    if 'Date' in existing_df.columns and not existing_df.empty:
        existing_df['Date'] = pd.to_datetime(existing_df['Date'], errors='coerce').dt.date

    dedup_keys = ['Date', 'Description', 'Amount', 'Bank', 'Account']
    for m in dedup_keys:
        missing_default = '' if m == 'Account' else None
        if m not in processed_df.columns:
            processed_df[m] = missing_default
        if m not in existing_df.columns:
            existing_df[m] = missing_default
    existing_df['Account'] = existing_df['Account'].fillna('').astype(str)
    processed_df['Account'] = processed_df['Account'].fillna('').astype(str)

    # SimpleFIN transactions carry their own stable id (see run_simplefin_sync).
    # Upsert on it first: if a transaction we've seen before comes back with a
    # different Date/Amount/Bank (a pending charge posting, or a sign/label
    # fixed by a later app fix), replace its old row instead of leaving both
    # versions around as a false "duplicate". Manual-upload rows have no id and
    # are untouched by this — they fall through to the exact-match dedup below.
    if 'SimpleFIN_ID' not in existing_df.columns:
        existing_df['SimpleFIN_ID'] = ''
    if 'SimpleFIN_ID' not in processed_df.columns:
        processed_df['SimpleFIN_ID'] = ''
    existing_df['SimpleFIN_ID'] = existing_df['SimpleFIN_ID'].fillna('').astype(str)
    processed_df['SimpleFIN_ID'] = processed_df['SimpleFIN_ID'].fillna('').astype(str)
    incoming_ids = set(processed_df.loc[processed_df['SimpleFIN_ID'] != '', 'SimpleFIN_ID'])
    if incoming_ids:
        existing_df = existing_df[~existing_df['SimpleFIN_ID'].isin(incoming_ids)]

    # SimpleFIN doesn't always keep an id stable when a pending charge posts —
    # some banks (observed with Capital One) reissue a new id, so the ID upsert
    # above misses it and both rows would stick around. Fall back to the same
    # (Description, |Amount|, within window_days) heuristic find_possible_duplicate_transactions
    # uses for manual review, scoped to this account so it can't collide with an
    # unrelated transaction elsewhere: replace the old row instead of stacking a
    # second one every sync.
    incoming_accounts = processed_df.loc[processed_df['Account'] != '', ['Account', 'Description', 'Amount', 'Date']]
    for _, acct_row in incoming_accounts.iterrows():
        near = existing_df[
            (existing_df['Account'] == acct_row['Account']) &
            (existing_df['Description'] == acct_row['Description']) &
            ((existing_df['Amount'] - acct_row['Amount']).abs() < 0.01) &
            ((pd.to_datetime(existing_df['Date']) - pd.to_datetime(acct_row['Date'])).abs().dt.days <= 2)
        ]
        if not near.empty:
            existing_df = existing_df.drop(index=near.index)

    new_dates = set(processed_df['Date'].dropna().tolist())
    if bank_name is not None and len(new_dates) > 0:
        existing_subset = existing_df[(existing_df['Bank'] == bank_name) & (existing_df['Date'].isin(new_dates))]
    else:
        existing_subset = pd.DataFrame(columns=existing_df.columns)

    if not existing_subset.empty:
        existing_keys = existing_subset[dedup_keys].drop_duplicates()
        merged = processed_df.merge(existing_keys, on=dedup_keys, how='left', indicator=True)
        unique_processed_df = merged[merged['_merge'] == 'left_only'].drop(columns=['_merge'])
    else:
        unique_processed_df = processed_df

    concat_df = pd.concat([existing_df, unique_processed_df], ignore_index=True)
    concat_df = concat_df.sort_values(by=['Date', 'Bank', 'Amount', 'Description']).reset_index(drop=True)

    csv_out = concat_df.to_csv(index=False)
    write_file_to_s3(username, 'all_processed_transactions.csv', csv_out)
    load_all_transaction_data.clear()


def remove_account_transactions(username, account):
    """Delete rows for this exact Account name — used when a SimpleFIN account's
    Transactions routing is turned off, so it disappears from the Transactions
    tables the same way disabling Net Worth already removes an account/balance
    row, instead of leftover history sticking around forever regardless of the
    toggle. Matches on Account alone (not Bank) since org.name can drift between
    syncs (see relabel_account_transactions) — matching on the old Bank value
    would silently miss rows synced under a since-changed org name."""
    from s3_utils import write_file_to_s3
    df = load_csv_from_s3(username, "user_transactions_data", "all_processed_transactions.csv")
    if df is None or df.empty or 'Account' not in df.columns:
        return 0
    mask = df['Account'] == account
    removed = int(mask.sum())
    if removed == 0:
        return 0
    df = df[~mask]
    write_file_to_s3(username, 'all_processed_transactions.csv', df.to_csv(index=False))
    load_all_transaction_data.clear()
    return removed


def find_possible_duplicate_transactions(username, window_days=2):
    """Find pairs of transactions with the same Description and |Amount| posted
    within window_days of each other — e.g. the same real charge double-counted
    by a manual CSV upload and a SimpleFIN sync covering overlapping dates, or a
    transaction re-synced under both its pre-fix (wrong-sign) and corrected form.
    These never share an exact Date, so the normal exact-match dedup in
    merge_transactions_into_all/rename_bank_in_transactions can't catch them.
    Returns a list of (row_a, row_b) dicts for manual review — nothing is deleted
    here."""
    df = load_csv_from_s3(username, "user_transactions_data", "all_processed_transactions.csv")
    if df is None or df.empty:
        return []
    df = df.copy()
    df['Amount'] = pd.to_numeric(df['Amount'], errors='coerce')
    df['_Date'] = pd.to_datetime(df['Date'], errors='coerce')
    df = df.dropna(subset=['Amount', '_Date'])
    df['_AbsAmt'] = df['Amount'].abs().round(2)

    pairs = []
    for (_, _), group in df.groupby(['Description', '_AbsAmt']):
        if len(group) < 2:
            continue
        rows = group.sort_values('_Date').to_dict('records')
        for i in range(len(rows) - 1):
            if (rows[i + 1]['_Date'] - rows[i]['_Date']).days <= window_days:
                pairs.append((rows[i], rows[i + 1]))
    return pairs


def delete_transaction_rows(username, keys):
    """Delete one row per (Date, Description, Amount, Bank, Account) tuple in keys —
    used to resolve one or more sides of candidate pairs from
    find_possible_duplicate_transactions in a single S3 read/write, so reviewing a
    page of duplicates doesn't cost one round-trip (and one page reload) per row.
    For each key, deletes only the first matching row (not every row matching that
    tuple), so a genuine same-day repeat charge isn't wiped out."""
    from s3_utils import write_file_to_s3
    df = load_csv_from_s3(username, "user_transactions_data", "all_processed_transactions.csv")
    if df is None or df.empty or not keys:
        return 0
    dates = pd.to_datetime(df['Date'], errors='coerce')
    amounts = pd.to_numeric(df['Amount'], errors='coerce').round(2)
    accounts = df['Account'].fillna('')
    to_drop = []
    for date, description, amount, bank, account in keys:
        account = '' if pd.isna(account) else account
        mask = (
            (dates == pd.to_datetime(date)) &
            (df['Description'] == description) &
            (amounts == round(float(amount), 2)) &
            (df['Bank'] == bank) &
            (accounts == account)
        )
        match_idx = df.index[mask].difference(to_drop)
        if len(match_idx):
            to_drop.append(match_idx[0])
    if not to_drop:
        return 0
    df = df.drop(index=to_drop)
    write_file_to_s3(username, 'all_processed_transactions.csv', df.to_csv(index=False))
    load_all_transaction_data.clear()
    return len(to_drop)


def relabel_account_transactions(username, account_name, new_bank):
    """Relabel one SimpleFIN account's transactions (matched by exact Account
    name alone — NOT Bank) to new_bank. Unlike rename_bank_in_transactions,
    this doesn't touch other accounts/cards, and unlike matching on (Bank,
    Account), it isn't fooled by SimpleFIN's org.name drifting between syncs
    (observed in practice: the same account's rows split across an old and a
    new org string) — Account name (e.g. "Venture X (4688)") is the stable
    part, so rows land under new_bank regardless of what Bank they currently
    carry. Manual-upload rows always have a blank Account, so they're never
    matched here."""
    from s3_utils import write_file_to_s3
    df = load_csv_from_s3(username, "user_transactions_data", "all_processed_transactions.csv")
    if df is None or df.empty or 'Bank' not in df.columns or 'Account' not in df.columns:
        return 0
    mask = df['Account'] == account_name
    if not mask.any():
        return 0
    df.loc[mask, 'Bank'] = new_bank
    dedup_keys = [c for c in ['Date', 'Description', 'Amount', 'Bank', 'Account'] if c in df.columns]
    before = len(df)
    df = df.drop_duplicates(subset=dedup_keys, keep='first')
    dropped = before - len(df)
    write_file_to_s3(username, 'all_processed_transactions.csv', df.to_csv(index=False))
    load_all_transaction_data.clear()
    return dropped


def _non_transfer_mask(df):
    """Rows that aren't a Payments/Payment-Credit transfer — genuine payments/credits
    are legitimately negative under this app's convention, so sign-fix logic must
    leave them alone and only ever touch expense-shaped rows."""
    is_transfer = pd.Series(False, index=df.index)
    if 'Enhanced_Category' in df.columns:
        is_transfer |= df['Enhanced_Category'].isin(TRANSFER_CATEGORIES)
    if 'Category Group' in df.columns:
        is_transfer |= df['Category Group'].isin(TRANSFER_CATEGORIES)
    return ~is_transfer


def simplefin_account_sign_stats(username, account_name):
    """Count negative vs. positive Amount rows for one SimpleFIN account's existing,
    non-transfer (expense-shaped) transactions, matched by Account name alone (see
    relabel_account_transactions for why Bank isn't used). Every manual-upload row
    in this app is normalized so a purchase/expense is positive; if an account's
    expense-shaped history skews negative instead, that's the signature of pre-fix
    SimpleFIN data (which signs expenses negative) and is a candidate for
    flip_simplefin_account_signs — never flipped automatically, since a
    manually-merged account could legitimately have been positive all along."""
    df = load_csv_from_s3(username, "user_transactions_data", "all_processed_transactions.csv")
    if df is None or df.empty or 'Account' not in df.columns:
        return 0, 0
    sub = df[(df['Account'] == account_name) & _non_transfer_mask(df)]
    if sub.empty:
        return 0, 0
    amounts = pd.to_numeric(sub['Amount'], errors='coerce')
    return int((amounts < 0).sum()), int((amounts > 0).sum())


def flip_simplefin_account_signs(username, account_name):
    """Flip only the NEGATIVE, non-transfer rows of one SimpleFIN account (matched
    by Account name alone) from negative to positive — a one-time, user-confirmed
    repair for historical rows synced before the sign fix in run_simplefin_sync, so
    real expenses (previously negative) become positive and are picked up by
    filter_expenses_only. Deliberately per-row rather than a blanket *-1 on the
    whole account: a partially-fixed account (some rows already correct from a
    prior sync/fix, some still wrong) is common — blanket-flipping would just
    invert the already-correct rows back to wrong. Payments/credits are left
    untouched (see _non_transfer_mask), and any exact duplicate created against an
    already-corrected row (e.g. the same charge re-synced after the fix landed) is
    dropped."""
    from s3_utils import write_file_to_s3
    df = load_csv_from_s3(username, "user_transactions_data", "all_processed_transactions.csv")
    if df is None or df.empty or 'Account' not in df.columns:
        return 0, 0
    amounts = pd.to_numeric(df['Amount'], errors='coerce')
    mask = (df['Account'] == account_name) & (amounts < 0) & _non_transfer_mask(df)
    if not mask.any():
        return 0, 0
    df.loc[mask, 'Amount'] = amounts[mask] * -1
    flipped = int(mask.sum())
    dedup_keys = [c for c in ['Date', 'Description', 'Amount', 'Bank', 'Account'] if c in df.columns]
    before = len(df)
    df = df.drop_duplicates(subset=dedup_keys, keep='first')
    dropped = before - len(df)
    write_file_to_s3(username, 'all_processed_transactions.csv', df.to_csv(index=False))
    load_all_transaction_data.clear()
    return flipped, dropped


def rename_bank_in_transactions(username, old_bank, new_bank, new_account=None, source_account=None):
    """Relabel transactions tagged old_bank as new_bank, then drop exact
    duplicates this creates (e.g. old CSV history vs. a SimpleFIN import of the
    same card under a different Bank label). Returns the number of duplicate
    rows dropped.

    If new_account is given, the matched rows' Account is also set to it —
    use this when old_bank was itself a whole card (e.g. legacy manual entries
    tagged Bank="Savor One", Account blank) that should land under one specific
    Account of the destination bank, not as an unlabeled extra row next to it.

    If source_account is given, only rows where Account also equals it are
    matched (pass '' to mean blank/unset) — a single raw Bank string is often
    shared by several real accounts (e.g. "Capital One" covering a manual
    upload folder, one card's SimpleFIN sync, and another card's leaked rows
    all at once), so renaming the whole Bank would incorrectly relabel every
    one of them. Left as None (the default), the whole Bank is renamed as
    before — only use this when old_bank alone doesn't uniquely identify one
    account. A standing old_bank -> new_bank alias is persisted only in that
    whole-Bank case; it's skipped when source_account is set, since a Bank-wide
    alias would be too broad for a merge that was only ever meant to cover one
    Account within it.
    """
    from s3_utils import write_file_to_s3
    if source_account is None:
        aliases = load_bank_aliases(username)
        aliases[old_bank] = new_bank
        save_bank_aliases(username, aliases)

    df = load_csv_from_s3(username, "user_transactions_data", "all_processed_transactions.csv")
    if df is None or df.empty or 'Bank' not in df.columns:
        return 0

    mask = df['Bank'] == old_bank
    if source_account is not None and 'Account' in df.columns:
        mask = mask & (df['Account'].fillna('') == source_account)
    if not mask.any():
        return 0
    df.loc[mask, 'Bank'] = new_bank
    if new_account is not None and 'Account' in df.columns:
        df.loc[mask, 'Account'] = new_account

    # Account is part of the dedup key: two different cards/accounts can
    # legitimately share the same Date/Description/Amount, and must not be
    # collapsed into one just because their Bank label was merged.
    dedup_keys = [c for c in ['Date', 'Description', 'Amount', 'Bank', 'Account'] if c in df.columns]
    before = len(df)
    df = df.drop_duplicates(subset=dedup_keys, keep='first')
    dropped = before - len(df)

    df = df.sort_values(by=['Date', 'Bank', 'Amount', 'Description']).reset_index(drop=True)
    write_file_to_s3(username, 'all_processed_transactions.csv', df.to_csv(index=False))
    load_all_transaction_data.clear()
    return dropped


def identify_related_refunds(df):
    """
    Identify transactions that are likely refunds or have associated credits,
    like airline tickets that might be refunded or credited separately.
    """
    # Create a working copy
    processed_df = df.copy()

    # Flag known patterns for airline credits and other special cases
    # Southwest Airlines pattern
    southwest_mask = processed_df['Description'].str.contains('SOUTHWES', case=False, na=False)
    if southwest_mask.any():
        # Mark the Southwest transactions with the exact amount of $301.50
        southwest_301_mask = southwest_mask & (processed_df['Amount'] == 301.50)
        if southwest_301_mask.any():
            processed_df.loc[southwest_301_mask, 'Is_Return'] = True

    # Look for other common airline patterns where we know there are credits
    airline_patterns = ['AIRLINE', 'AIRWAYS', 'AIR TICKET', 'FLIGHT']
    for pattern in airline_patterns:
        pattern_mask = processed_df['Description'].str.contains(pattern, case=False, na=False)

        # If we find matches, check for transactions with the same amount
        if pattern_mask.any():
            # Group by amount and find amounts that appear multiple times (potential refund pairs)
            amount_counts = processed_df[pattern_mask].groupby('Amount').size()
            duplicate_amounts = amount_counts[amount_counts > 1].index.tolist()

            # Mark one of each duplicate amount as a return/credit
            for amount in duplicate_amounts:
                matches = processed_df[(pattern_mask) & (processed_df['Amount'] == amount)]
                if len(matches) >= 2:
                    # Find latest transaction with this amount and mark it
                    latest_index = matches.index[-1]
                    processed_df.loc[latest_index, 'Is_Return'] = True

    # Additional logic for general credit detection
    # Look for descriptions containing common refund/credit terms
    refund_terms = ['REFUND', 'CREDIT', 'RETURN', 'REVERSAL']
    for term in refund_terms:
        processed_df.loc[processed_df['Description'].str.contains(term, case=False, na=False), 'Is_Return'] = True

    return processed_df

def categorize_transactions(df):
    """Group similar categories together for better analysis."""
    # Create a copy to avoid modifying the original
    categorized_df = df.copy()

    # Define category mappings to standardize across banks
    category_map = {
        # Food related
        'Restaurants': 'Food & Dining',
        'Dining': 'Food & Dining',
        'Supermarkets': 'Groceries',
        'Grocery': 'Groceries',

        # Shopping
        'Merchandise': 'Shopping',
        'Shopping': 'Shopping',

        # Utilities and services
        'Utilities': 'Utilities',
        'Services': 'Services',
        'Phone/Cable': 'Utilities',

        # Transportation
        'Gas/Automotive': 'Transportation',
        'Automotive': 'Transportation',
        'Gas': 'Transportation',

        # Housing
        'Lodging': 'Housing',
        'Rent': 'Housing',

        # Insurance
        'Insurance': 'Insurance',

        # Payments and credits (typically not expenses)
        'Payments and Credits': 'Payments',
        'Payment/Credit': 'Payments',
        'Awards and Rebate Credits': 'Payments'
    }

    # Apply the category mapping
    categorized_df['Category Group'] = categorized_df['Category'].map(category_map)

    # Handle unmapped categories
    categorized_df['Category Group'] = categorized_df['Category Group'].fillna('Other')

    return categorized_df


# Categories that represent transfers between the user's own accounts (e.g. a
# credit card autopay debited from checking) rather than real spending. These
# show up once SimpleFIN pulls every linked account's raw transactions, and
# would otherwise double as a fake expense category.
TRANSFER_CATEGORIES = {'Payments', 'Payment/Credit'}

def filter_expenses_only(df):
    """Filter to include only expenses (positive amounts) and exclude returns/credits/transfers."""
    # Filter out returns, zero/negative amounts, and inter-account transfers
    is_transfer = pd.Series(False, index=df.index)
    if 'Enhanced_Category' in df.columns:
        is_transfer |= df['Enhanced_Category'].isin(TRANSFER_CATEGORIES)
    if 'Category Group' in df.columns:
        is_transfer |= df['Category Group'].isin(TRANSFER_CATEGORIES)
    return df[(df['Amount'] > 0) & (~df['Is_Return']) & (~is_transfer)].copy()

def load_vendor_rules():
    """Load vendor pattern rules for automatic categorization from the shared core_app_data folder."""
    try:
        # Since vendor_rules.csv is shared across all users, we'll use a special function to read it
        # or fall back to local file if needed

        # Try to load from S3 first (using a dummy username as this is a shared file)
        file_content = read_file_from_s3("shared", "core_app_data/vendor_rules.csv")

        if file_content is not None:
            # Convert string content to DataFrame using StringIO
            from io import StringIO
            return pd.read_csv(StringIO(file_content))

        # Fallback to local file if S3 retrieval fails
        local_rules_file = os.path.join('core_app_data', 'vendor_rules.csv')
        if os.path.exists(local_rules_file):
            return pd.read_csv(local_rules_file)

    except Exception as e:
        print(f"Error loading vendor rules: {str(e)}")

    # Return empty DataFrame with expected columns if file doesn't exist or error occurs
    return pd.DataFrame(columns=['vendor_pattern', 'category', 'subcategory'])

def load_category_mapping():
    """Load manual category mappings from Spend_categories.csv file."""
    categories_file = os.path.join('user_transactions_data', 'Spend_categories.csv')
    if os.path.exists(categories_file):
        return pd.read_csv(categories_file)
    return pd.DataFrame(columns=['Description', 'Category', 'Changed_Sub-Category', 'Changed_Category'])

def apply_vendor_rules(df):
    """Apply vendor pattern rules to categorize transactions."""
    # Create copy to avoid modifying original
    categorized_df = df.copy()

    # Initialize new columns if they don't exist
    if 'New_Category' not in categorized_df.columns:
        categorized_df['New_Category'] = None
    if 'Sub_Category' not in categorized_df.columns:
        categorized_df['Sub_Category'] = None

    # Load vendor rules
    vendor_rules = load_vendor_rules()

    # If rules exist, apply them
    if not vendor_rules.empty:
        # For each rule, check if description contains the pattern
        for _, rule in vendor_rules.iterrows():
            pattern = rule['vendor_pattern']
            # Apply rule if pattern is found in description
            mask = categorized_df['Description'].str.contains(pattern, case=False, na=False)
            # Only update if not already set by a more specific rule
            categorized_df.loc[mask & categorized_df['New_Category'].isna(), 'New_Category'] = rule['category']
            categorized_df.loc[mask & categorized_df['Sub_Category'].isna(), 'Sub_Category'] = rule['subcategory']

    return categorized_df

def apply_manual_categories(df):
    """Apply manual category mappings from Spend_categories.csv."""
    categorized_df = df.copy()

    # Load manual categories
    manual_categories = load_category_mapping()

    # If manual mappings exist, apply them
    if not manual_categories.empty:
        # Create a mapping dictionary for exact description matches
        category_map = dict(zip(manual_categories['Description'],
                               zip(manual_categories['Changed_Category'],
                                   manual_categories['Changed_Sub-Category'])))

        # Apply exact matches
        for desc, (category, subcategory) in category_map.items():
            mask = categorized_df['Description'] == desc
            categorized_df.loc[mask, 'New_Category'] = category
            categorized_df.loc[mask, 'Sub_Category'] = subcategory

    return categorized_df

def enhanced_categorize_transactions(df):
    """Enhanced categorization function with vendor rules and subcategories."""
    # First apply existing categorization for backward compatibility
    categorized_df = categorize_transactions(df)

    # Apply vendor pattern rules
    categorized_df = apply_vendor_rules(categorized_df)

    # Apply manual categories (these will override pattern-based rules)
    categorized_df = apply_manual_categories(categorized_df)

    # Use New_Category as the main category if it exists, otherwise fall back to Category Group
    categorized_df['Enhanced_Category'] = categorized_df['New_Category'].fillna(categorized_df['Category Group'])

    # Ensure Sub_Category is populated for display
    categorized_df['Sub_Category'] = categorized_df['Sub_Category'].fillna('General')

    return categorized_df

# Function to load income data
@st.cache_data(ttl=300, show_spinner=False)
def load_income_data(username):
    income_file_path = 'income_data.csv'

    # Try to load from S3 using the username
    try:
        file_content = read_file_from_s3(username, income_file_path)
        if file_content is not None:
            # Convert string content to DataFrame using StringIO
            from io import StringIO
            df = pd.read_csv(StringIO(file_content))

            # Convert date columns to datetime if they exist
            if 'start_month' in df.columns and not df['start_month'].empty:
                df['start_month'] = pd.to_datetime(df['start_month'], errors='coerce').dt.date
            if 'end_month' in df.columns and not df['end_month'].empty:
                df['end_month'] = pd.to_datetime(df['end_month'], errors='coerce').dt.date

            # Add a unique ID if not present
            if 'id' not in df.columns:
                df['id'] = [f"income_{i}" for i in range(len(df))]
                save_income_data(df)
            return df
    except Exception as e:
        print(f"Error loading income data from S3: {str(e)}")

    # If we reach here, either the file doesn't exist or there was an error
    return pd.DataFrame(columns=['person', 'income_source', 'amount', 'frequency', 'start_month', 'end_month', 'id'])

# Function to load recurring payment data
@st.cache_data(ttl=300, show_spinner=False)
def load_recurring_payments(username):
    payments_file_path = 'recurring_payments.csv'

    # Try to load from S3 using the username
    try:
        file_content = read_file_from_s3(username, payments_file_path)
        if file_content is not None:
            # Convert string content to DataFrame using StringIO
            from io import StringIO
            df = pd.read_csv(StringIO(file_content))

            # Convert date columns to datetime if they exist
            if 'start_month' in df.columns and not df.empty and not df['start_month'].empty:
                df['start_month'] = pd.to_datetime(df['start_month'], errors='coerce').dt.date
            if 'end_month' in df.columns and not df.empty and not df['end_month'].empty:
                df['end_month'] = pd.to_datetime(df['end_month'], errors='coerce').dt.date

            # Add a unique ID if not present
            if 'id' not in df.columns:
                df['id'] = [f"payment_{i}" for i in range(len(df))]
                save_recurring_payments(df)
            return df
    except Exception as e:
        print(f"Error loading recurring payments data from S3: {str(e)}")

    # If we reach here, either the file doesn't exist or there was an error
    return pd.DataFrame(columns=['description', 'amount', 'frequency', 'category', 'start_month', 'end_month', 'sub_category', 'id'])


# Function to save income data
def save_income_data(df):
    # Get username from session state
    username = st.session_state.username
    income_file_path = 'income_data.csv'

    # Create a copy of the dataframe to avoid modifying the original
    save_df = df.copy()

    # Convert date columns to string format without time component
    if 'start_month' in save_df.columns:
        save_df['start_month'] = save_df['start_month'].astype(str).str.split(' ').str[0]
    if 'end_month' in save_df.columns:
        save_df['end_month'] = save_df['end_month'].astype(str).str.split(' ').str[0]
        # Replace 'NaT' with empty string
        save_df['end_month'] = save_df['end_month'].replace('NaT', '')

    try:
        # Convert dataframe to CSV string
        csv_content = save_df.to_csv(index=False)

        # Save to S3
        from s3_utils import write_file_to_s3
        write_file_to_s3(username, income_file_path, csv_content)
        load_income_data.clear()
    except Exception as e:
        print(f"Error saving income data to S3: {str(e)}")
        # Fallback to local save if S3 fails
        income_file = os.path.join('user_transactions_data', 'income_data.csv')
        save_df.to_csv(income_file, index=False)

# Function to save recurring payment data
def save_recurring_payments(df):
    # Get username from session state
    username = st.session_state.username
    payments_file_path = 'recurring_payments.csv'

    # Create a copy of the dataframe to avoid modifying the original
    save_df = df.copy()

    # Make sure the sub_category column exists
    if 'sub_category' not in save_df.columns and 'Sub_Category' in save_df.columns:
        # Rename from Sub_Category to sub_category for consistency in storage
        save_df['sub_category'] = save_df['Sub_Category']
        save_df = save_df.drop('Sub_Category', axis=1)
    elif 'sub_category' not in save_df.columns:
        # Create the column if it doesn't exist
        save_df['sub_category'] = 'General'

    # Convert date columns to string format without time component if they exist
    if 'start_month' in save_df.columns:
        save_df['start_month'] = save_df['start_month'].astype(str).str.split(' ').str[0]
    if 'end_month' in save_df.columns:
        save_df['end_month'] = save_df['end_month'].astype(str).str.split(' ').str[0]
        # Replace 'NaT' with empty string
        save_df['end_month'] = save_df['end_month'].replace('NaT', '')

    try:
        # Convert dataframe to CSV string
        csv_content = save_df.to_csv(index=False)

        # Save to S3
        from s3_utils import write_file_to_s3
        write_file_to_s3(username, payments_file_path, csv_content)
        load_recurring_payments.clear()
    except Exception as e:
        print(f"Error saving recurring payments data to S3: {str(e)}")
        # Fallback to local save if S3 fails
        payments_file = os.path.join('user_transactions_data', 'recurring_payments.csv')
        save_df.to_csv(payments_file, index=False)

RECURRING_CATEGORIES_DEFAULT = ["Day care", "India", "Loan", "Mortgage", "Savings", "Utilities"]
BUDGET_CATEGORIES_DEFAULT = ["Day care", "Dining", "Entertainment", "Healthcare", "India", "Loan", "Rent", "Shopping", "Transportation", "Utilities"]
NET_WORTH_ACCOUNT_TYPES_DEFAULT = ["Savings", "401k", "529", "Brokerage", "Real Estate", "Other"]
NET_WORTH_OWNERS_DEFAULT = ["Me", "Partner"]
NET_WORTH_BANKS_DEFAULT = []
NET_WORTH_ACCOUNT_COLUMNS = ['id', 'bank_name', 'account_type', 'account_name', 'account_number', 'owner',
                             'source', 'simplefin_account_id']
SIMPLEFIN_SYNC_STALENESS = timedelta(hours=4)
# Without an explicit start-date, SimpleFIN Bridge servers fall back to their own
# (often short, e.g. a few days) default transaction lookback — so real older
# history can silently come back empty. Always ask for a wide window explicitly;
# dedup makes re-fetching the same range on every sync harmless. 40 days stays
# under the tightest recommended range we've seen from a provider so far (45
# days) — if a provider warns of a lower cap than this, drop it further.
SIMPLEFIN_TRANSACTION_LOOKBACK = timedelta(days=40)

# Function to load the managed dropdown values (bank names, account types, owners) used
# when adding a net worth account, so the list of choices stays consistent over time.
@st.cache_data(ttl=300, show_spinner=False)
def load_net_worth_fields(username):
    try:
        file_content = read_file_from_s3(username, 'net_worth_fields.json')
        if file_content is not None:
            fields = json.loads(file_content)
            # ponytail: saved lists predate "529"; re-added if the user deletes it.
            if "529" not in fields.get("account_types", []):
                fields.setdefault("account_types", []).append("529")
            return fields
    except Exception as e:
        print(f"Error loading net worth fields from S3: {str(e)}")
    # First run: seed with the built-in defaults so they show up as regular,
    # editable/deletable entries instead of being permanently hardcoded.
    return {
        "bank_names": list(NET_WORTH_BANKS_DEFAULT),
        "account_types": list(NET_WORTH_ACCOUNT_TYPES_DEFAULT),
        "owners": list(NET_WORTH_OWNERS_DEFAULT),
    }

def save_net_worth_fields(fields):
    username = st.session_state.username
    try:
        from s3_utils import write_file_to_s3
        write_file_to_s3(username, 'net_worth_fields.json', json.dumps(fields, indent=2))
        load_net_worth_fields.clear()
    except Exception as e:
        print(f"Error saving net worth fields to S3: {str(e)}")

def render_net_worth_field_manager(plural_label, field_key, account_col, nw_fields, nw_accounts):
    """Add/rename/delete UI for one managed dropdown list (bank names, account types, or owners).

    Renaming cascades to existing accounts using that value; deleting only removes it
    from the dropdown going forward (existing accounts keep whatever value they had).
    """
    values = sorted(nw_fields.get(field_key, []))
    st.write(f"**{plural_label}**")
    st.write(", ".join(values) if values else "_None yet_")

    new_val = st.text_input(f"New {plural_label[:-1].lower()}", key=f"new_nw_{field_key}_input")
    if st.button("Add", key=f"add_nw_{field_key}_btn"):
        if new_val and new_val not in values:
            nw_fields.setdefault(field_key, []).append(new_val)
            save_net_worth_fields(nw_fields)
            st.success(f"Added: {new_val}")
            st.rerun()
        elif new_val:
            st.warning(f"'{new_val}' already exists.")

    if values:
        selected = st.selectbox("Edit/delete existing", options=values, key=f"edit_nw_{field_key}_select")
        renamed = st.text_input("Rename to", value=selected, key=f"rename_nw_{field_key}_input")
        col_rename, col_delete = st.columns(2)
        with col_rename:
            if st.button("Rename", key=f"rename_nw_{field_key}_btn"):
                if renamed and renamed != selected:
                    nw_fields[field_key] = [renamed if v == selected else v for v in values]
                    save_net_worth_fields(nw_fields)
                    if not nw_accounts.empty:
                        matches = nw_accounts[account_col] == selected
                        if matches.any():
                            nw_accounts.loc[matches, account_col] = renamed
                            save_net_worth_accounts(nw_accounts)
                    st.success(f"Renamed '{selected}' to '{renamed}'")
                    st.rerun()
        with col_delete:
            if st.button("Delete", key=f"delete_nw_{field_key}_btn"):
                nw_fields[field_key] = [v for v in values if v != selected]
                save_net_worth_fields(nw_fields)
                st.success(f"Deleted: {selected}")
                st.rerun()

# Function to load net worth accounts (registry of accounts, one row per account)
@st.cache_data(ttl=300, show_spinner=False)
def load_net_worth_accounts(username):
    try:
        file_content = read_file_from_s3(username, 'net_worth_accounts.csv')
        if file_content is not None:
            df = pd.read_csv(StringIO(file_content), dtype={'account_number': str})
            if 'id' not in df.columns:
                df['id'] = [f"acct_{i}" for i in range(len(df))]
                save_net_worth_accounts(df)
            for col in NET_WORTH_ACCOUNT_COLUMNS:
                if col not in df.columns:
                    df[col] = 'manual' if col == 'source' else ''
            # Empty cells round-trip through CSV as NaN, not '' - normalize so
            # truthiness checks (e.g. "does this account have a simplefin_account_id")
            # behave consistently regardless of whether the column was just-added
            # or read back from an existing file.
            df['simplefin_account_id'] = df['simplefin_account_id'].fillna('').astype(str)
            df['source'] = df['source'].fillna('manual').replace('', 'manual')
            return df
    except Exception as e:
        print(f"Error loading net worth accounts from S3: {str(e)}")
    return pd.DataFrame(columns=NET_WORTH_ACCOUNT_COLUMNS)

def save_net_worth_accounts(df):
    username = st.session_state.username
    try:
        csv_content = df.to_csv(index=False)
        from s3_utils import write_file_to_s3
        write_file_to_s3(username, 'net_worth_accounts.csv', csv_content)
        load_net_worth_accounts.clear()
    except Exception as e:
        print(f"Error saving net worth accounts to S3: {str(e)}")

# Function to load net worth balances (one row per account per month)
@st.cache_data(ttl=300, show_spinner=False)
def load_net_worth_balances(username):
    try:
        file_content = read_file_from_s3(username, 'net_worth_balances.csv')
        if file_content is not None:
            df = pd.read_csv(StringIO(file_content))
            if 'id' not in df.columns:
                df['id'] = [f"bal_{i}" for i in range(len(df))]
                save_net_worth_balances(df)
            if 'source' not in df.columns:
                df['source'] = 'manual'
            return df
    except Exception as e:
        print(f"Error loading net worth balances from S3: {str(e)}")
    return pd.DataFrame(columns=['id', 'account_id', 'month', 'balance', 'source'])

def save_net_worth_balances(df):
    username = st.session_state.username
    try:
        csv_content = df.to_csv(index=False)
        from s3_utils import write_file_to_s3
        write_file_to_s3(username, 'net_worth_balances.csv', csv_content)
        load_net_worth_balances.clear()
    except Exception as e:
        print(f"Error saving net worth balances to S3: {str(e)}")


def run_simplefin_sync(username, force=False):
    """Pull latest balances/transactions from SimpleFIN if linked and due for a sync.

    Never raises: a sync failure degrades to a warning, leaving existing data and
    manual entry untouched and usable.
    """
    try:
        access_url = load_simplefin_link(username)
        if access_url is None:
            return  # not linked - manual entry is the only path, nothing to do

        if not force:
            if st.session_state.get("simplefin_synced_this_session"):
                return
            last_sync = get_last_sync(username)
            if last_sync is not None and datetime.now(timezone.utc) - last_sync < SIMPLEFIN_SYNC_STALENESS:
                st.session_state["simplefin_synced_this_session"] = True
                return

        try:
            payload = fetch_accounts(access_url, start_date=datetime.now(timezone.utc) - SIMPLEFIN_TRANSACTION_LOOKBACK)
        except SimpleFINError as e:
            st.warning(f"SimpleFIN sync failed — showing last known data. You can still enter data manually. ({e})")
            print(f"SimpleFIN sync error for {username}: {e}")
            return

        # SimpleFIN reports per-connection issues here (e.g. a newly-added account at your
        # institution that this access token hasn't been granted yet) — surface verbatim
        # rather than silently dropping the affected account.
        sync_errors = list(payload.get("errors") or [])
        for account in payload.get("accounts", []):
            sync_errors.extend(account.get("errors") or [])
        st.session_state["simplefin_last_sync_errors"] = sync_errors

        nw_accounts = load_net_worth_accounts(username)
        nw_balances = load_net_worth_balances(username)
        account_settings = load_simplefin_account_settings(username)
        month_str = datetime.now().strftime('%Y-%m-01')

        # Reconnecting (new setup token) re-issues account ids: re-point the existing
        # account + routing settings to the new id instead of creating duplicates.
        sync_ts = datetime.now(timezone.utc).isoformat()
        for new_id, old_id in match_reconnected_accounts(payload.get("accounts", []), account_settings).items():
            account_settings[new_id] = account_settings.pop(old_id)
            nw_accounts.loc[nw_accounts['simplefin_account_id'] == old_id, 'simplefin_account_id'] = new_id

        for account in payload.get("accounts", []):
            sf_id = account.get("id")
            if not sf_id:
                continue
            org_name = sanitize_csv_field((account.get("org") or {}).get("name") or "SimpleFIN")
            account_name = sanitize_csv_field(account.get("name") or sf_id)

            # Per-account routing, user-editable in the SimpleFIN panel; defaults to
            # both on (this account's original all-or-nothing behavior) until set.
            routing = account_settings.get(sf_id, {})
            net_worth_enabled = routing.get('net_worth', True)
            transactions_enabled = routing.get('transactions', True)
            # A user-set override for org_name (e.g. two cards at the same institution
            # that SimpleFIN reports under confusingly similar/generic org names) —
            # set via the SimpleFIN panel, kept stable across syncs until changed there.
            custom_bank = routing.get('custom_bank', '')
            # org_name isn't a stable identifier — SimpleFIN can (and in practice does)
            # change it for the same account between syncs (e.g. gaining a account-holder
            # suffix). Sticking to whatever org we first stored keeps every sync tagging
            # this account's transactions with the same Bank label, instead of splitting
            # its history in two the moment org_name drifts.
            sticky_org = routing.get('org') or org_name
            bank_name = custom_bank or sticky_org
            account_settings[sf_id] = {
                'name': account_name, 'org': sticky_org, 'custom_bank': custom_bank,
                'net_worth': net_worth_enabled, 'transactions': transactions_enabled,
                'last_seen': sync_ts,
            }

            if net_worth_enabled:
                existing = nw_accounts[nw_accounts['simplefin_account_id'] == sf_id]
                if existing.empty:
                    new_id = f"acct_sf_{sf_id}"
                    new_row = pd.DataFrame({
                        'id': [new_id], 'bank_name': [bank_name], 'account_type': ['Other'],
                        'account_name': [account_name], 'account_number': [''], 'owner': [''],
                        'source': ['simplefin'], 'simplefin_account_id': [sf_id],
                    })
                    nw_accounts = pd.concat([nw_accounts, new_row], ignore_index=True)
                    acct_id = new_id
                else:
                    acct_id = existing.iloc[0]['id']

                try:
                    balance = float(account.get("balance"))
                except (TypeError, ValueError):
                    balance = None
                if balance is not None:
                    nw_balances = nw_balances[~((nw_balances['account_id'] == acct_id) & (nw_balances['month'] == month_str))]
                    new_bal_row = pd.DataFrame({
                        'id': [f"bal_sf_{sf_id}_{month_str}"], 'account_id': [acct_id],
                        'month': [month_str], 'balance': [balance], 'source': ['simplefin'],
                    })
                    nw_balances = pd.concat([nw_balances, new_bal_row], ignore_index=True)
            else:
                # Self-heal: drop any account/balance rows left over from before
                # Net Worth was turned off for this account (e.g. toggled off in
                # an earlier session before this cleanup existed).
                stale = nw_accounts[nw_accounts['simplefin_account_id'] == sf_id]['id']
                if not stale.empty:
                    nw_accounts = nw_accounts[nw_accounts['simplefin_account_id'] != sf_id]
                    nw_balances = nw_balances[~nw_balances['account_id'].isin(stale)]

            if transactions_enabled:
                transactions = account.get("transactions") or []
                account_settings[sf_id]['last_tx_count'] = len(transactions)
                if transactions:
                    tx_df = pd.DataFrame({
                        'Date': [pd.to_datetime(t.get("posted"), unit='s', errors='coerce') for t in transactions],
                        'Description': [sanitize_csv_field(t.get("description") or "") for t in transactions],
                        'Category': [None] * len(transactions),
                        'Amount': [t.get("amount") for t in transactions],
                        'Bank': [bank_name] * len(transactions),
                        'Account': [account_name] * len(transactions),
                        'Is_Return': [False] * len(transactions),
                        # SimpleFIN's own stable transaction id. A pending transaction later
                        # posting (or amount/date being revised) keeps the same id, so
                        # merge_transactions_into_all can update that one row in place
                        # instead of ending up with two rows for one real charge.
                        'SimpleFIN_ID': [sanitize_csv_field(t.get("id") or "") for t in transactions],
                    })
                    # SimpleFIN signs amount as a balance delta (purchases negative, payments/
                    # credits positive) — the opposite of every manual-CSV loader in this app,
                    # which normalizes so a purchase/expense is positive (see e.g. the Discover
                    # loader's "positive for expenses, negative for payments/credits" comment).
                    # Flip here so filter_expenses_only's `Amount > 0` check actually sees these.
                    tx_df['Amount'] = pd.to_numeric(tx_df['Amount'], errors='coerce') * -1
                    tx_df = tx_df.dropna(subset=['Date'])
                    tx_df['Date'] = tx_df['Date'].dt.date
                    if not tx_df.empty:
                        merge_transactions_into_all(username, tx_df, bank_name)
            else:
                account_settings[sf_id].pop('last_tx_count', None)
                # Self-heal, mirroring the Net Worth side: drop any transaction rows a
                # prior sync already merged in for this account before Transactions was
                # turned off.
                remove_account_transactions(username, account_name)

        save_net_worth_accounts(nw_accounts)
        save_net_worth_balances(nw_balances)
        save_simplefin_account_settings(username, account_settings)
        set_last_sync(username, datetime.now(timezone.utc))
        st.session_state["simplefin_synced_this_session"] = True
    except Exception as e:
        # Belt-and-suspenders: never let a sync bug break the page.
        st.warning("SimpleFIN sync failed — showing last known data. You can still enter data manually.")
        print(f"Unexpected error during SimpleFIN sync for {username}: {e}")


def render_simplefin_panel(username, label="SimpleFIN Bridge (automatic balances & transactions)", show_routing=True):
    """Shared connect/status/Sync Now/Disconnect panel, reused on any tab that
    cares whether this user's balances/transactions come from SimpleFIN.

    Per-account Net Worth/Transactions routing is only editable where show_routing=True
    (Net Worth tab) — it lives in one place so a checkbox change can't drift out of sync
    with a duplicate control elsewhere.
    """
    with st.expander(label):
        sf_link = load_simplefin_link(username)
        if sf_link is None:
            st.write(
                "Connect a bank via [SimpleFIN Bridge](https://www.simplefin.org/) to automatically "
                "sync balances and transactions. Manual entry/upload elsewhere always keeps working, "
                "with or without a SimpleFIN connection."
            )
            setup_token = st.text_input("Setup Token", type="password", key=f"sf_setup_token_input_{label}")
            if st.button("Connect", key=f"sf_connect_btn_{label}") and setup_token:
                try:
                    access_url = exchange_setup_token(setup_token)
                    save_simplefin_link(username, access_url)
                    st.session_state["simplefin_synced_this_session"] = False
                    run_simplefin_sync(username, force=True)
                    st.success("SimpleFIN connected and synced.")
                    st.rerun()
                except SimpleFINError as e:
                    st.error(f"Could not connect: {e}")
        else:
            last_sync = get_last_sync(username)
            last_sync_label = last_sync.strftime('%Y-%m-%d %H:%M UTC') if last_sync else "never"
            st.success(f"Connected ✅ — last synced: {last_sync_label}")
            col_sync, col_disconnect = st.columns(2)
            with col_sync:
                if st.button("Sync Now", key=f"sf_sync_now_btn_{label}"):
                    run_simplefin_sync(username, force=True)
                    st.success("Sync complete.")
                    st.rerun()
            with col_disconnect:
                if st.button("Disconnect", key=f"sf_disconnect_btn_{label}"):
                    delete_simplefin_link(username)
                    st.session_state["simplefin_synced_this_session"] = False
                    st.success("SimpleFIN disconnected. Linked accounts remain, editable manually.")
                    st.rerun()

            sync_errors = st.session_state.get("simplefin_last_sync_errors") or []
            if sync_errors:
                st.warning(
                    "SimpleFIN reported the following on the last sync. Most are informational "
                    "(e.g. a date-range cap); if an account is missing above, it usually means it "
                    "needs to be authorized for this connection at simplefin.org or your provider's "
                    "bridge settings — reauthorize there, then Sync Now again:\n\n"
                    + "\n".join(f"- {e}" for e in sync_errors)
                )

            account_settings = load_simplefin_account_settings(username)
            if account_settings and show_routing:
                st.caption(
                    "One bank connection can include several accounts (checking, savings, credit "
                    "card, 401k...). Choose where each one shows up — e.g. turn off Transactions "
                    "for a 401k, or off Net Worth for a card you track by spending only."
                )

                # Suggest merging a SimpleFIN account's Bank label with a similarly-named
                # existing label (usually an old manual-upload folder) instead of making
                # the user notice the duplicate and go find the merge tool themselves.
                known_orgs = {info.get('custom_bank') or info.get('org', '') for info in account_settings.values()}
                other_labels = sorted(
                    b for b in load_all_transaction_data(username)['Bank'].dropna().unique().tolist()
                    if b and b not in known_orgs
                )
                aliases = load_bank_aliases(username)

                stale_ids = set(stale_account_ids(account_settings))
                pending = {}
                for sf_id, info in sorted(account_settings.items(), key=lambda kv: (kv[1].get('org', ''), kv[1].get('name', ''))):
                    col_name, col_label, col_nw, col_tx = st.columns([2, 2, 1, 1])
                    with col_name:
                        tx_count = info.get('last_tx_count')
                        tx_note = f" _({tx_count} transactions from last sync)_" if tx_count is not None else ""
                        st.write(f"**{info.get('org', 'SimpleFIN')}** — {info.get('name', sf_id)}{tx_note}")
                    with col_label:
                        custom_bank = st.text_input(
                            "Bank label", value=info.get('custom_bank', ''),
                            placeholder=info.get('org', ''), key=f"sf_custom_bank_{sf_id}",
                            help="Optional. Overrides the name SimpleFIN reports for this account "
                                 "specifically — use it to keep two cards at the same institution "
                                 "(e.g. two different Capital One cards) as distinct, stable entries.",
                        )
                    with col_nw:
                        nw_on = st.checkbox("Net Worth", value=info.get('net_worth', True), key=f"sf_route_nw_{sf_id}")
                    with col_tx:
                        tx_on = st.checkbox("Transactions", value=info.get('transactions', True), key=f"sf_route_tx_{sf_id}")
                    pending[sf_id] = (nw_on, tx_on, custom_bank.strip())

                    if sf_id in stale_ids:
                        col_stale, col_remove_btn = st.columns([3, 1])
                        with col_stale:
                            st.caption("↳ SimpleFIN no longer reports this account (likely left over from an earlier "
                                       "connection). Removing it also deletes its Net Worth row and balances, "
                                       "but not transactions.")
                        with col_remove_btn:
                            if st.button("Remove", key=f"sf_remove_stale_{sf_id}"):
                                nw_accts = load_net_worth_accounts(username)
                                gone = nw_accts[nw_accts['simplefin_account_id'] == sf_id]['id']
                                save_net_worth_accounts(nw_accts[nw_accts['simplefin_account_id'] != sf_id])
                                nw_bals = load_net_worth_balances(username)
                                save_net_worth_balances(nw_bals[~nw_bals['account_id'].isin(gone)])
                                account_settings.pop(sf_id)
                                save_simplefin_account_settings(username, account_settings)
                                st.rerun()

                    effective_bank = info.get('custom_bank') or info.get('org', '')
                    match = next(iter(difflib.get_close_matches(effective_bank, other_labels, n=1, cutoff=0.6)), None)
                    if match and aliases.get(match) != effective_bank:
                        col_suggest, col_merge_btn = st.columns([3, 1])
                        with col_suggest:
                            st.caption(f"↳ This looks like it might be the same account as your existing \"{match}\" entries.")
                        with col_merge_btn:
                            if st.button(f"Merge \"{match}\" in", key=f"sf_suggest_merge_{sf_id}"):
                                dropped = rename_bank_in_transactions(username, match, effective_bank)
                                st.success(f"Merged \"{match}\" into \"{effective_bank}\" — {dropped} duplicate(s) removed.")
                                st.rerun()

                    # Transactions synced before the Amount sign fix were stored negative
                    # for real expenses (SimpleFIN's own convention) instead of this app's
                    # positive-for-expense convention, so they were silently excluded from
                    # Monthly Expense Summary. Only flag it — never auto-flip — since an
                    # account whose history is genuinely mostly negative (e.g. it was
                    # merged in from a source that already used this app's convention)
                    # would be corrupted by a blind flip.
                    neg_n, pos_n = simplefin_account_sign_stats(username, info.get('name', ''))
                    if neg_n > pos_n and neg_n > 0:
                        col_sign_warn, col_sign_btn = st.columns([3, 1])
                        with col_sign_warn:
                            st.caption(
                                f"↳ {neg_n} of {neg_n + pos_n} transactions here are negative — looks like "
                                "pre-fix SimpleFIN data, which would hide real expenses from Monthly Expense Summary."
                            )
                        with col_sign_btn:
                            if st.button("Fix Sign", key=f"sf_fix_sign_{sf_id}"):
                                flipped, dupes_dropped = flip_simplefin_account_signs(username, info.get('name', ''))
                                st.success(
                                    f"Flipped the sign on {flipped} transaction(s) for \"{effective_bank}\" — "
                                    f"{info.get('name', '')}"
                                    + (f", removed {dupes_dropped} duplicate(s) it created." if dupes_dropped else ".")
                                )
                                st.rerun()

                dirty = any(
                    pending[sf_id] != (info.get('net_worth', True), info.get('transactions', True), info.get('custom_bank', ''))
                    for sf_id, info in account_settings.items()
                )
                if st.button("Save Changes", key="sf_save_routing_btn", disabled=not dirty):
                    nw_accounts = load_net_worth_accounts(username)
                    nw_balances = load_net_worth_balances(username)
                    for sf_id, (nw_on, tx_on, custom_bank) in pending.items():
                        was_nw_on = account_settings[sf_id].get('net_worth', True)
                        was_tx_on = account_settings[sf_id].get('transactions', True)
                        old_bank = account_settings[sf_id].get('custom_bank') or account_settings[sf_id].get('org', '')
                        new_bank = custom_bank or account_settings[sf_id].get('org', '')
                        account_settings[sf_id]['net_worth'] = nw_on
                        account_settings[sf_id]['transactions'] = tx_on
                        account_settings[sf_id]['custom_bank'] = custom_bank
                        if new_bank != old_bank:
                            # Relabel only this account's own history (matched by its Account
                            # name, which stays stable even if SimpleFIN's org.name has drifted
                            # across past syncs), so giving it a custom label can't relabel a
                            # sibling account that still shares an old raw org name.
                            relabel_account_transactions(username, account_settings[sf_id].get('name', ''), new_bank)
                            nw_accounts.loc[nw_accounts['simplefin_account_id'] == sf_id, 'bank_name'] = new_bank
                        if was_nw_on and not nw_on:
                            # Turning Net Worth off removes the account/balance rows a prior
                            # sync created, so it actually disappears from the Accounts table
                            # instead of just freezing in place.
                            dropped = nw_accounts[nw_accounts['simplefin_account_id'] == sf_id]['id']
                            nw_accounts = nw_accounts[nw_accounts['simplefin_account_id'] != sf_id]
                            nw_balances = nw_balances[~nw_balances['account_id'].isin(dropped)]
                        if was_tx_on and not tx_on:
                            # Same idea for Transactions: remove this account's rows now,
                            # not just skip future updates. Done here (not only inside the
                            # forced sync below) so it still happens even if that sync's
                            # network fetch fails.
                            info = account_settings[sf_id]
                            remove_account_transactions(username, info.get('name', ''))
                    save_net_worth_accounts(nw_accounts)
                    save_net_worth_balances(nw_balances)
                    save_simplefin_account_settings(username, account_settings)
                    # A newly-enabled Transactions account has no data yet — only an
                    # actual fetch pulls it in, so force one now instead of waiting
                    # for the next auto-sync.
                    st.session_state["simplefin_synced_this_session"] = False
                    run_simplefin_sync(username, force=True)
                    st.success("Routing saved and synced — tables refreshed.")
                    st.rerun()
            elif account_settings and not show_routing:
                st.caption("Per-account Net Worth/Transactions routing is managed in the Net Worth tab.")


def merge_net_worth_accounts(username, keep_id, remove_id):
    """Merge two account rows that represent the same real-world account
    (e.g. a manual entry and its SimpleFIN-synced duplicate) into one.

    - Balance history from remove_id is reassigned to keep_id. For months
      present on both sides, the SimpleFIN-sourced balance wins (it's synced
      automatically going forward; the manual one was a point-in-time guess).
    - If remove_id carries a simplefin_account_id, it's transferred onto
      keep_id so future syncs update the kept row instead of recreating a
      duplicate.
    - remove_id's account row is deleted.
    - If the two accounts have different Bank labels in the transactions store,
      those are merged/deduped too (via rename_bank_in_transactions) so this one
      merge action reconciles both balances and transaction history at once.

    Returns the number of duplicate transaction rows dropped by the transactions
    merge (0 if both accounts already shared the same Bank label, so there was
    nothing to reconcile there).
    """
    nw_accounts = load_net_worth_accounts(username)
    nw_balances = load_net_worth_balances(username)

    keep_row = nw_accounts[nw_accounts['id'] == keep_id]
    remove_row = nw_accounts[nw_accounts['id'] == remove_id]
    if keep_row.empty or remove_row.empty:
        raise ValueError("One or both accounts to merge no longer exist.")

    keep_balances = nw_balances[nw_balances['account_id'] == keep_id].set_index('month')
    remove_balances = nw_balances[nw_balances['account_id'] == remove_id].set_index('month')
    keep_source = keep_row.iloc[0]['source']
    remove_source = remove_row.iloc[0]['source']
    # Prefer whichever side is SimpleFIN-sourced for overlapping months.
    if remove_source == 'simplefin' and keep_source != 'simplefin':
        combined = keep_balances.combine_first(remove_balances)
        combined.update(remove_balances)
    else:
        combined = remove_balances.combine_first(keep_balances)
        combined.update(keep_balances)
    combined = combined.reset_index()
    combined['account_id'] = keep_id
    combined['id'] = [f"bal_{keep_id}_{i}" for i in range(len(combined))]

    other_balances = nw_balances[~nw_balances['account_id'].isin([keep_id, remove_id])]
    nw_balances = pd.concat([other_balances, combined], ignore_index=True)
    save_net_worth_balances(nw_balances)

    def _is_blank(v):
        return pd.isna(v) or str(v).strip() == ''

    remove_sf_id = remove_row.iloc[0]['simplefin_account_id']
    keep_sf_id = keep_row.iloc[0]['simplefin_account_id']
    if not _is_blank(remove_sf_id) and _is_blank(keep_sf_id):
        nw_accounts.loc[nw_accounts['id'] == keep_id, 'simplefin_account_id'] = remove_sf_id
        nw_accounts.loc[nw_accounts['id'] == keep_id, 'source'] = 'simplefin'
    nw_accounts = nw_accounts[nw_accounts['id'] != remove_id]
    save_net_worth_accounts(nw_accounts)

    keep_bank_name = keep_row.iloc[0]['bank_name']
    remove_bank_name = remove_row.iloc[0]['bank_name']
    tx_dropped = 0
    if not _is_blank(remove_bank_name) and not _is_blank(keep_bank_name) and remove_bank_name != keep_bank_name:
        tx_dropped = rename_bank_in_transactions(username, remove_bank_name, keep_bank_name)
    return tx_dropped


@st.cache_data(ttl=300, show_spinner=False)
def load_custom_categories(username):
    try:
        file_content = read_file_from_s3(username, 'custom_categories.json')
        if file_content is not None:
            data = json.loads(file_content)
            return data
    except Exception:
        pass
    return {"recurring_categories": [], "budget_categories": [], "subcategories": {"Day care": ["Day care"]}}


def save_custom_categories(data):
    username = st.session_state.username
    st.session_state.custom_categories_cache = data
    try:
        from s3_utils import write_file_to_s3
        write_file_to_s3(username, 'custom_categories.json', json.dumps(data, indent=2))
        load_custom_categories.clear()
    except Exception as e:
        print(f"Error saving custom categories: {str(e)}")


# Calculate monthly income based on frequency
def calculate_monthly_income(amount, frequency):
    if frequency == 'Monthly':
        return amount
    elif frequency == 'Bi-weekly':
        return amount * 26 / 12
    elif frequency == 'Weekly':
        return amount * 52 / 12
    elif frequency == 'Yearly':
        return amount / 12
    else:
        return amount  # Default to monthly

# Calculate monthly income based on frequency and date range
def calculate_active_monthly_income(income_data, reference_date=None):
    """
    Calculate monthly income considering start and end dates.
    Only includes income sources that are active at the reference_date.

    Args:
        income_data: DataFrame containing income sources
        reference_date: Date to check if income is active (defaults to current date)

    Returns:
        Total monthly income from active sources
    """
    if income_data.empty:
        return 0.0

    # Default to current date if no reference date is provided
    if reference_date is None:
        reference_date = pd.Timestamp(datetime.now().date())
    # Handle Python's datetime.date type
    elif hasattr(reference_date, 'year') and hasattr(reference_date, 'month') and hasattr(reference_date, 'day'):
        # Convert Python date to pandas Timestamp for consistent comparison
        reference_date = pd.Timestamp(reference_date)
    elif isinstance(reference_date, str):
        reference_date = pd.Timestamp(reference_date)

    # Create a copy to avoid modifying the original
    data = income_data.copy()

    # Convert date columns to pandas Timestamp if they aren't already
    if 'start_month' in data.columns:
        data['start_month'] = pd.to_datetime(data['start_month'])

    if 'end_month' in data.columns:
        data['end_month'] = pd.to_datetime(data['end_month'])

    # Filter active income sources based on start_month and end_month
    # For each row, check if:
    # 1. The start_month is before or equal to the reference date
    # 2. The end_month is either NaN/None (meaning no end date) or after the reference date
    active_income = data[
        ((pd.isna(data['start_month'])) | (data['start_month'] <= reference_date)) &
        ((pd.isna(data['end_month'])) | (data['end_month'] >= reference_date))
    ]

    # Calculate monthly income based on frequency
    if not active_income.empty:
        monthly_income = active_income.apply(
            lambda row: calculate_monthly_income(row['amount'], row['frequency']), axis=1
        ).sum()
        return monthly_income

    return 0.0

# Calculate monthly payment based on frequency
def calculate_monthly_payment(amount, frequency):
    if frequency == 'Monthly':
        return amount
    elif frequency == 'Bi-weekly':
        return amount * 26 / 12
    elif frequency == 'Weekly':
        return amount * 52 / 12
    elif frequency == 'Yearly':
        return amount / 12
    elif frequency == 'Quarterly':
        return amount * 4 / 12
    else:
        return amount  # Default to monthly

# Calculate monthly payments considering start and end dates
def calculate_active_monthly_payments(payment_data, reference_date=None):
    """
    Calculate monthly payments considering start and end dates.
    Only includes payment sources that are active at the reference_date.

    Args:
        payment_data: DataFrame containing recurring payments
        reference_date: Date to check if payment is active (defaults to current date)

    Returns:
        Total monthly payment from active sources
    """
    if payment_data.empty:
        return 0.0

    # Default to current date if no reference date is provided
    if reference_date is None:
        reference_date = pd.Timestamp(datetime.now().date())
    # Handle Python's datetime.date type
    elif hasattr(reference_date, 'year') and hasattr(reference_date, 'month') and hasattr(reference_date, 'day'):
        # Convert Python date to pandas Timestamp for consistent comparison
        reference_date = pd.Timestamp(reference_date)
    elif isinstance(reference_date, str):
        reference_date = pd.Timestamp(reference_date)

    # Create a copy to avoid modifying the original
    data = payment_data.copy()

    # If start_month and end_month columns exist, convert to pandas Timestamp
    if 'start_month' in data.columns:
        data['start_month'] = pd.to_datetime(data['start_month'])
    else:
        # If columns don't exist, assume all payments are active (no date restrictions)
        return data.apply(
            lambda row: calculate_monthly_payment(row['amount'], row['frequency']), axis=1
        ).sum()

    if 'end_month' in data.columns:
        data['end_month'] = pd.to_datetime(data['end_month'])

    # Filter active payments based on start_month and end_month
    active_payments = data[
        ((pd.isna(data['start_month'])) | (data['start_month'] <= reference_date)) &
        ((pd.isna(data['end_month'])) | (data['end_month'] >= reference_date))
    ]

    # Calculate monthly payment based on frequency
    if not active_payments.empty:
        monthly_payment = active_payments.apply(
            lambda row: calculate_monthly_payment(row['amount'], row['frequency']), axis=1
        ).sum()
        return monthly_payment

    return 0.0

# Function to load monthly budget data (similar structure to recurring payments)
@st.cache_data(ttl=300, show_spinner=False)
def load_monthly_budget(username):
    budget_file_path = 'monthly_budget.csv'
    try:
        file_content = read_file_from_s3(username, budget_file_path)
        if file_content is not None:
            from io import StringIO
            df = pd.read_csv(StringIO(file_content))
            # Ensure required columns exist
            required_cols = ['description','amount','frequency','category','sub_category','start_month','end_month','payment_type','id']
            for col in required_cols:
                if col not in df.columns:
                    if col == 'payment_type':
                        df[col] = 'Fixed'
                    elif col == 'id':
                        df[col] = [f"budget_{i}" for i in range(len(df))]
                    else:
                        df[col] = None
            # Parse dates
            if 'start_month' in df.columns:
                df['start_month'] = pd.to_datetime(df['start_month'], errors='coerce').dt.date
            if 'end_month' in df.columns:
                df['end_month'] = pd.to_datetime(df['end_month'], errors='coerce').dt.date
            # Guarantee ids
            if 'id' in df.columns and df['id'].isna().any():
                df.loc[df['id'].isna(),'id'] = [f"budget_{i}" for i in range(len(df[df['id'].isna()]))]
            return df[required_cols]
    except Exception as e:
        print(f"Error loading monthly budget from S3: {e}")
    return pd.DataFrame(columns=['description','amount','frequency','category','sub_category','start_month','end_month','payment_type','id'])

@st.cache_data(ttl=300, show_spinner=False)
def load_one_time_adjustments(username):
    one_time_adj_file_path = 'one_time_adjustmenta.csv'
    try:
        file_content = read_file_from_s3(username, one_time_adj_file_path)
        if file_content is not None:
            from io import StringIO
            df = pd.read_csv(StringIO(file_content))
            # Ensure required columns exist
            required_cols = ['description','amount','frequency','category','sub_category','start_month','end_month','id']
            for col in required_cols:
                if col not in df.columns:
                    if col == 'payment_type':
                        df[col] = 'Fixed'
                    elif col == 'id':
                        df[col] = [f"budget_{i}" for i in range(len(df))]
                    else:
                        df[col] = None
            # Parse dates
            if 'start_month' in df.columns:
                df['start_month'] = pd.to_datetime(df['start_month'], errors='coerce').dt.date
            if 'end_month' in df.columns:
                df['end_month'] = pd.to_datetime(df['end_month'], errors='coerce').dt.date
            # Guarantee ids
            if 'id' in df.columns and df['id'].isna().any():
                df.loc[df['id'].isna(),'id'] = [f"one_time_adj_{i}" for i in range(len(df[df['id'].isna()]))]
            return df[required_cols]
    except Exception as e:
        print(f"Error loading one time adjustment from S3: {e}")
    return pd.DataFrame(columns=['description','amount','frequency','category','sub_category','start_month','end_month','payment_type','id'])

# Function to save one time adjustment data
def save_one_time_adj(df):
    username = st.session_state.username
    budget_file_path = 'one_time_adjustmenta.csv'
    save_df = df.copy()
    # Normalize date columns
    for col in ['start_month','end_month']:
        if col in save_df.columns:
            save_df[col] = save_df[col].apply(lambda x: pd.to_datetime(x).strftime('%Y-%m-%d') if pd.notna(x) else '')
    try:
        from s3_utils import write_file_to_s3
        csv_content = save_df.to_csv(index=False)
        write_file_to_s3(username, budget_file_path, csv_content)
    except Exception as e:
        print(f"Error saving one time adjustment to S3: {e}")

# Function to save monthly budget data
def save_monthly_budget(df):
    username = st.session_state.username
    budget_file_path = 'monthly_budget.csv'
    save_df = df.copy()
    # Normalize date columns
    for col in ['start_month','end_month']:
        if col in save_df.columns:
            save_df[col] = save_df[col].apply(lambda x: pd.to_datetime(x).strftime('%Y-%m-%d') if pd.notna(x) else '')
    try:
        from s3_utils import write_file_to_s3
        csv_content = save_df.to_csv(index=False)
        write_file_to_s3(username, budget_file_path, csv_content)
        load_monthly_budget.clear()
    except Exception as e:
        print(f"Error saving monthly budget to S3: {e}")

# Helper to render a labeled currency amount with color based on sign (positive green, negative red)
def render_colored_amount(label: str, amount: float):
    color = 'green' if amount >= 0 else 'red'
    st.markdown(
        f"<div style='font-size:20px;font-weight:600;margin-bottom:4px;'>{label}: "
        f"</div>",
        unsafe_allow_html=True
    )
    st.markdown(
        f"<div style='font-size:25px;font-weight:600;margin-bottom:4px;'>"
        f"<span style='color:{color};font-size:35px;'>${amount:,.2f}</span></div>",
        unsafe_allow_html=True
    )

# Application title and description
st.title("💰 Family Expense Tracker")
st.markdown("""
    Track, visualize, and analyze your family expenses across different bank accounts.
    Upload your transaction files in the user_transactions_data directory organized by bank name.
""")

st.markdown("""
<style>
/* ── Metric cards ── */
[data-testid="metric-container"] {
    background: rgba(128,128,128,.08);
    border: 1px solid rgba(128,128,128,.3);
    border-radius: 12px;
    padding: 16px 20px;
    box-shadow: 0 1px 4px rgba(0,0,0,.06);
}
[data-testid="stMetricValue"] { font-size: 1.5rem !important; font-weight: 700; }
[data-testid="stMetricLabel"] { font-size: .82rem !important; opacity: .75; font-weight: 500; }
[data-testid="stSidebar"] [data-testid="stMetricLabel"] { font-size: 1rem !important; opacity: 1; font-weight: 600; }

/* ── Buttons ── */
.stButton > button {
    border-radius: 20px;
    font-weight: 600;
    letter-spacing: .02em;
    transition: box-shadow .15s, transform .1s;
    padding: 6px 20px;
}
.stButton > button:hover { box-shadow: 0 4px 12px rgba(0,0,0,.15); transform: translateY(-1px); }
.stButton > button[kind="primary"] { background: #4361ee; border-color: #4361ee; color: white; }
.stButton > button[kind="primary"]:hover { background: #3550d3; }

/* ── Sidebar ── */
/* Lightens the sidebar a touch relative to whatever the active theme's
   background is, via a translucent white overlay, instead of a hardcoded
   hex color that only looked right in light mode. */
[data-testid="stSidebar"] { box-shadow: inset 0 0 0 2000px rgba(255,255,255,.06); border-right: 1px solid rgba(128,128,128,.3); }
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 { font-weight: 700 !important; }

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] { gap: 4px; border-bottom: 2px solid rgba(128,128,128,.3); }
.stTabs [data-baseweb="tab"] {
    border-radius: 8px 8px 0 0;
    padding: 8px 18px;
    font-weight: 500;
    opacity: .75;
    background: transparent;
}
.stTabs [aria-selected="true"] {
    background: #4361ee !important;
    color: white !important;
    font-weight: 600;
    opacity: 1;
}

/* ── Dataframe ── */
[data-testid="stDataFrame"] { border-radius: 10px; overflow: hidden; border: 1px solid rgba(128,128,128,.3); }

/* ── Expander ── */
.streamlit-expanderHeader {
    font-weight: 600;
    font-size: .95rem;
    background: rgba(128,128,128,.08);
    border-radius: 8px;
}

/* ── Forms ── */
[data-testid="stForm"] {
    background: rgba(128,128,128,.08);
    border-radius: 12px;
    padding: 16px;
    border: 1px solid rgba(128,128,128,.3);
}

/* ── Section headers ── */
h3 { font-size: 1.05rem !important; letter-spacing: .01em; }

/* ── Progress bar ── */
.stProgress > div > div { background-color: #4361ee; border-radius: 6px; }
</style>
""", unsafe_allow_html=True)

# Load all transaction data first, so it's available for the sidebar
with st.spinner("Loading transaction data..."):
    all_transactions = load_all_transaction_data(st.session_state.username)

# Process transaction data if available
if not all_transactions.empty:
    enhanced_transactions = enhanced_categorize_transactions(all_transactions)
    expenses_only = filter_expenses_only(enhanced_transactions)

# Sidebar for quick access to income and recurring payments
with st.sidebar:
    if load_simplefin_link(st.session_state.username) is not None:
        if st.button("🔄 Sync Data Now", key="sf_sidebar_sync_btn"):
            run_simplefin_sync(st.session_state.username, force=True)
            st.success("Sync complete.")
            st.rerun()

    st.header("Quick Overview")

    # Load income and payment data for sidebar display
    income_data = load_income_data(st.session_state.username)
    recurring_payments = load_recurring_payments(st.session_state.username)
    monthly_budget = load_monthly_budget(st.session_state.username)
    one_time_adjustment = load_one_time_adjustments(st.session_state.username)

    c1 = st.container(border=True)
    with c1:
        # Calculate total monthly income from active sources only
        if not income_data.empty:
            # Use calculate_active_monthly_income which filters based on current date
            current_date = pd.Timestamp(datetime.now().date())
            total_monthly_income = calculate_active_monthly_income(income_data, current_date)
            st.metric("Total Monthly Income", f"${total_monthly_income:.2f}")

            # Show count of active income sources - fix the comparison issue here
            # Convert dates to proper timestamps for comparison
            income_data_copy = income_data.copy()
            if 'start_month' in income_data_copy.columns:
                income_data_copy['start_month'] = pd.to_datetime(income_data_copy['start_month'])
            if 'end_month' in income_data_copy.columns:
                income_data_copy['end_month'] = pd.to_datetime(income_data_copy['end_month'])

            # Now do the comparison with consistent types
            active_sources = len(income_data_copy[
                ((pd.isna(income_data_copy['start_month'])) | (income_data_copy['start_month'] <= current_date)) &
                ((pd.isna(income_data_copy['end_month'])) | (income_data_copy['end_month'] >= current_date))
            ])
            st.caption(f"Based on {active_sources} active income sources")

        # Calculate total monthly recurring payments
        if not monthly_budget.empty:
            # Use calculate_active_monthly_payments which filters based on current date
            total_monthly_budget = calculate_active_monthly_payments(monthly_budget, current_date)
            st.metric("Total Monthly Budget", f"${total_monthly_budget:.2f}")

            # Show count of active payments
            if 'start_month' in monthly_budget.columns and 'end_month' in monthly_budget.columns:
                payments_copy = monthly_budget.copy()
                payments_copy['start_month'] = pd.to_datetime(payments_copy['start_month'])
                payments_copy['end_month'] = pd.to_datetime(payments_copy['end_month'])

                active_budget_items = len(payments_copy[
                                          ((pd.isna(payments_copy['start_month'])) | (
                                                      payments_copy['start_month'] <= current_date)) &
                                          ((pd.isna(payments_copy['end_month'])) | (
                                                      payments_copy['end_month'] >= current_date))
                                          ])
                st.caption(f"Based on {active_budget_items} active recurring budget items")

        if not one_time_adjustment.empty:
            # Use calculate_active_monthly_payments which filters based on current date
            total_one_time_adj = calculate_active_monthly_payments(one_time_adjustment, current_date)
            st.metric("Total one time adjustment ", f"${total_one_time_adj:.2f}")

            # Show count of active payments
            if 'start_month' in one_time_adjustment.columns and 'end_month' in one_time_adjustment.columns:
                one_time_adj_copy = one_time_adjustment.copy()
                one_time_adj_copy['start_month'] = pd.to_datetime(one_time_adj_copy['start_month'])
                one_time_adj_copy['end_month'] = pd.to_datetime(one_time_adj_copy['end_month'])

                active_one_time_adj_items = len(one_time_adj_copy[
                                          ((pd.isna(one_time_adj_copy['start_month'])) | (
                                                      one_time_adj_copy['start_month'] <= current_date)) &
                                          ((pd.isna(one_time_adj_copy['end_month'])) | (
                                                      one_time_adj_copy['end_month'] >= current_date))
                                          ])
                st.caption(f"Based on {active_one_time_adj_items} active recurring budget items")
        # Calculate total monthly recurring payments
        if not recurring_payments.empty:
            # Use calculate_active_monthly_payments which filters based on current date
            recurring_payments_wo_savings = recurring_payments[recurring_payments["category"] != "Savings"]
            total_monthly_payments = calculate_active_monthly_payments(recurring_payments_wo_savings, current_date)
            st.metric("Total Monthly Fixed Expenses", f"${total_monthly_payments:.2f}")

            # Show count of active payments
            if 'start_month' in recurring_payments_wo_savings.columns and 'end_month' in recurring_payments_wo_savings.columns:
                payments_copy = recurring_payments_wo_savings.copy()
                payments_copy['start_month'] = pd.to_datetime(payments_copy['start_month'])
                payments_copy['end_month'] = pd.to_datetime(payments_copy['end_month'])

                active_payments = len(payments_copy[
                    ((pd.isna(payments_copy['start_month'])) | (payments_copy['start_month'] <= current_date)) &
                    ((pd.isna(payments_copy['end_month'])) | (payments_copy['end_month'] >= current_date))
                ])
                st.caption(f"Based on {active_payments} active recurring payments")

        # Get current month's variable expenses
        current_month_start = pd.Timestamp(datetime.now().year, datetime.now().month, 1)
        if datetime.now().month == 12:
            current_month_end = pd.Timestamp(datetime.now().year + 1, 1, 1) - pd.Timedelta(days=1)
        else:
            current_month_end = pd.Timestamp(datetime.now().year, datetime.now().month + 1, 1) - pd.Timedelta(days=1)

        # Initialize with zero in case there's no transaction data
        total_variable_expenses = 0.0

        # Only calculate if we have transaction data loaded
        if 'expenses_only' in locals() and not expenses_only.empty:
            # Filter to current month
            current_month_expenses = expenses_only[
                (expenses_only['Date'] >= current_month_start) &
                (expenses_only['Date'] <= current_month_end)
            ]

            # Sum up the variable expenses for current month
            if not current_month_expenses.empty:
                total_variable_expenses = current_month_expenses['Amount'].sum()

        # Show variable expenses in the sidebar
        st.metric("Current Month Variable Expenses", f"${total_variable_expenses:.2f}")

    c2 = st.container(border=True)
    with c2:
        # Show estimated remaining budget if both income and payments exist
        if not monthly_budget.empty:
            # Calculate actual remaining budget including variable expenses
            remaining_budget = total_monthly_budget - total_monthly_payments - total_variable_expenses + total_one_time_adj

            # Colored display replacing st.metric
            render_colored_amount("Remaining Budget (after all expenses)", remaining_budget)

            # Show percent of income spent
            if total_monthly_budget > 0:
                spending_percent = ((total_monthly_payments + total_variable_expenses) / total_monthly_budget) * 100
                savings_percent = 100 - spending_percent
                st.caption(f"You've spent {spending_percent:.1f}% of your budget this month")

                # Add a simple progress bar
                st.progress(min(spending_percent/100, 1.0), f"Saving {savings_percent:.1f}%")
            # Show estimated remaining budget if both income and payments exist

        if not income_data.empty:
            # Calculate actual remaining income including variable expenses
            remaining_income = total_monthly_income - total_monthly_payments - total_variable_expenses + total_one_time_adj
            render_colored_amount("Remaining Income (after all expenses)", remaining_income)

            # Show percent of income spent
            if total_monthly_income > 0:
                spending_percent = ((total_monthly_payments + total_variable_expenses) / total_monthly_income) * 100
                savings_percent = 100 - spending_percent
                st.caption(f"You've spent {spending_percent:.1f}% of your income this month")

                # Add a simple progress bar
                st.progress(min(spending_percent / 100, 1.0), f"Saving {savings_percent:.1f}%")

    # Add some spacing
    st.write("---")

    # Add logout button at the bottom of the sidebar
    if st.button("Log Out"):
        st.session_state.authenticated = False
        st.session_state.show_main_app = False
        st.session_state.username = None
        if "is_admin" in st.session_state:
            st.session_state.is_admin = False
        st.rerun()  # Rerun the app to return to login page

# Auto-sync SimpleFIN (no-op if not linked, or if synced recently this session)
run_simplefin_sync(st.session_state.username)

# Load all transaction data
with st.spinner("Loading transaction data..."):
    all_transactions = load_all_transaction_data(st.session_state.username)

if all_transactions.empty:
    st.warning("No transaction data found. Please make sure CSV files are available in the user_transactions_data directory.")
else:
    # Use the enhanced categorization system
    enhanced_transactions = enhanced_categorize_transactions(all_transactions)
    expenses_only = filter_expenses_only(enhanced_transactions)

    # Create a tab for category management
    tab_networth, tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
        "Net Worth",
        "Inputs",
        "Financial Overview",
        "Monthly Expense Summary",
        "Expense by Category",
        "Spending Trends",
        "Category Comparison",
        "App Data"
    ])

    with tab_networth:
        st.header("Net Worth")

        nw_overview_tab, nw_manage_tab = st.tabs(["Net Worth", "Manage Inputs"])

        with nw_overview_tab:
            nw_accounts = load_net_worth_accounts(st.session_state.username)
            nw_balances = load_net_worth_balances(st.session_state.username)

            if nw_accounts.empty or nw_balances.empty:
                st.info("Add accounts and balances in the 'Manage Inputs' tab to see your net worth over time.")
            else:
                merged = nw_balances.merge(nw_accounts, left_on='account_id', right_on='id', suffixes=('', '_acct'))
                merged['month'] = pd.to_datetime(merged['month'])
                merged = merged.sort_values('month')

                # Fixed-order categorical palette (colorblind-validated) - assigned by
                # entity name so a given bank/type/owner keeps the same color everywhere.
                NW_PALETTE = ["#2a78d6", "#008300", "#e87ba4", "#eda100",
                              "#1baf7a", "#eb6834", "#4a3aa7", "#e34948"]

                def nw_color_map(categories):
                    cats = sorted({str(c) for c in categories})
                    return {c: NW_PALETTE[i] if i < len(NW_PALETTE) else "#898781"
                            for i, c in enumerate(cats)}

                def nw_bucket(account_type):
                    t = str(account_type).lower()
                    return "Retirement (401k / Roth)" if ('401k' in t or 'ira' in t or 'roth' in t) \
                        else "Investments & Savings"

                # Each account's most recent recorded balance, regardless of month -
                # this is "as of today", not scoped to a chart period.
                latest_snapshot = merged.groupby('account_id', as_index=False).last()
                latest_snapshot['bucket'] = latest_snapshot['account_type'].apply(nw_bucket)

                total_nw = latest_snapshot['balance'].sum()
                retirement_total = latest_snapshot.loc[
                    latest_snapshot['bucket'] == "Retirement (401k / Roth)", 'balance'].sum()
                invest_total = total_nw - retirement_total

                st.markdown("#### Total Net Worth")
                kpi_cols = st.columns(3)
                with kpi_cols[0]:
                    with st.container(border=True):
                        st.metric("Total Net Worth", f"${total_nw:,.0f}")
                with kpi_cols[1]:
                    with st.container(border=True):
                        st.metric("Investments & Savings", f"${invest_total:,.0f}")
                        st.caption(f"{invest_total / total_nw * 100:.0f}% of total" if total_nw else "")
                with kpi_cols[2]:
                    with st.container(border=True):
                        st.metric("Retirement (401k / Roth)", f"${retirement_total:,.0f}")
                        st.caption(f"{retirement_total / total_nw * 100:.0f}% of total" if total_nw else "")

                st.divider()
                st.markdown("#### Breakdown")
                bank_tab, type_tab, owner_tab = st.tabs(["By Bank", "By Account Type", "By Owner"])
                for tab, dim_col, dim_label in [(bank_tab, 'bank_name', 'Bank'),
                                                 (type_tab, 'account_type', 'Account Type'),
                                                 (owner_tab, 'owner', 'Owner')]:
                    with tab:
                        grouped = latest_snapshot.groupby(dim_col, as_index=False)['balance'].sum() \
                            .sort_values('balance', ascending=False)
                        cmap = nw_color_map(grouped[dim_col])
                        chart_col, table_col = st.columns([2, 1])
                        with chart_col:
                            fig_pie = px.pie(grouped, names=dim_col, values='balance', hole=0.55,
                                              color=dim_col, color_discrete_map=cmap)
                            fig_pie.update_traces(textinfo='percent+label', textposition='outside')
                            fig_pie.update_layout(showlegend=True, margin=dict(t=10, b=10))
                            st.plotly_chart(fig_pie, width="stretch")
                        with table_col:
                            table = grouped.rename(columns={dim_col: dim_label, 'balance': 'Balance'})
                            table['Balance'] = table['Balance'].map(lambda v: f"${v:,.0f}")
                            st.dataframe(table, hide_index=True, width="stretch")

                st.divider()
                st.markdown("#### Trend")
                view_freq = st.radio("View", ["Monthly", "Yearly"], horizontal=True, key="nw_view_freq")
                merged['period'] = merged['month'].dt.to_period('M' if view_freq == "Monthly" else 'Y').dt.to_timestamp()

                # Net worth is a snapshot, not a flow: take each account's last known balance
                # within a period rather than summing every balance entry recorded in it
                # (summing would double-count an account across the months of a year).
                per_account_period = merged.groupby(['account_id', 'period'], as_index=False).agg(
                    balance=('balance', 'last'), owner=('owner', 'last'), account_type=('account_type', 'last'))

                totals_by_owner = per_account_period.groupby(['period', 'owner'])['balance'].sum().reset_index()
                totals_overall = per_account_period.groupby('period')['balance'].sum().reset_index()
                totals_overall['owner'] = 'Total'
                combined = pd.concat([totals_overall, totals_by_owner], ignore_index=True)

                owner_cmap = nw_color_map(per_account_period['owner'])
                owner_cmap['Total'] = "#FFB000"
                fig = px.line(combined, x='period', y='balance', color='owner', markers=True,
                              color_discrete_map=owner_cmap, title=f"Net Worth Over Time ({view_freq})")
                fig.update_traces(line=dict(width=4), selector=dict(name='Total'))
                st.plotly_chart(fig, width="stretch")

                type_cmap = nw_color_map(per_account_period['account_type'])
                by_type = per_account_period.groupby(['period', 'account_type'])['balance'].sum().reset_index()
                fig_type = px.bar(by_type, x='period', y='balance', color='account_type',
                                 color_discrete_map=type_cmap,
                                 title=f"Net Worth by Account Type ({view_freq})", barmode='stack')
                st.plotly_chart(fig_type, width="stretch")

        with nw_manage_tab:
            nw_fields = load_net_worth_fields(st.session_state.username)
            nw_accounts = load_net_worth_accounts(st.session_state.username)
            nw_balances = load_net_worth_balances(st.session_state.username)

            render_simplefin_panel(st.session_state.username)

            with st.expander("Manage Dropdown Values"):
                col_bank, col_type, col_owner = st.columns(3)

                with col_bank:
                    render_net_worth_field_manager("Bank Names", "bank_names", "bank_name", nw_fields, nw_accounts)

                with col_type:
                    render_net_worth_field_manager("Account Types", "account_types", "account_type", nw_fields, nw_accounts)

                with col_owner:
                    render_net_worth_field_manager("Owners", "owners", "owner", nw_fields, nw_accounts)

            st.subheader("Accounts")

            if not nw_accounts.empty:
                # Latest month each account has a balance for, so it's obvious at a
                # glance which accounts are overdue for a new entry.
                if not nw_balances.empty:
                    last_bal = nw_balances.sort_values('month').groupby('account_id', as_index=False).agg(
                        last_month=('month', 'last'), last_balance=('balance', 'last'))
                else:
                    last_bal = pd.DataFrame(columns=['account_id', 'last_month', 'last_balance'])

                accounts_display = nw_accounts.merge(last_bal, left_on='id', right_on='account_id', how='left')
                accounts_display['Last Balance Entered'] = accounts_display['last_month'].apply(
                    lambda m: pd.to_datetime(m).strftime('%b %Y') if pd.notna(m) else 'No entries yet')
                accounts_display['Last Balance Amount'] = accounts_display['last_balance'].apply(
                    lambda v: f"${v:,.0f}" if pd.notna(v) else '—')
                accounts_display['Source'] = accounts_display['source'].apply(
                    lambda s: "🔗 SimpleFIN" if s == 'simplefin' else "Manual")
                accounts_display = accounts_display.rename(columns={
                    'bank_name': 'Bank Name', 'account_type': 'Account Type', 'account_name': 'Account Name',
                    'account_number': 'Account Number', 'owner': 'Owner'})
                st.dataframe(accounts_display[['Bank Name', 'Account Type', 'Account Name', 'Account Number',
                                                'Owner', 'Source', 'Last Balance Entered', 'Last Balance Amount']],
                             hide_index=True, width="stretch")
                manage_options = [f"{row['bank_name']} - {row['account_name']} ({row['owner']}) [{row['id']}]"
                                  for _, row in nw_accounts.iterrows()]
                manage_selected = st.selectbox("Select account to edit or delete", options=manage_options,
                                                key="nw_acct_manage_select")
                manage_id = manage_selected.split('[')[-1].strip(']')
                selected_row = nw_accounts[nw_accounts['id'] == manage_id].iloc[0]

                with st.expander("Edit Account"):
                    bank_options = sorted(nw_fields.get("bank_names", []))
                    type_options = sorted(nw_fields.get("account_types", []))
                    owner_options = sorted(nw_fields.get("owners", []))
                    with st.form(f"nw_edit_account_form_{manage_id}"):
                        edit_bank_name = st_free_text_select(
                            "Bank Name", bank_options,
                            index=bank_options.index(selected_row['bank_name']) if selected_row['bank_name'] in bank_options else None,
                            key=f"nw_edit_bank_select_{manage_id}")
                        edit_account_type = st_free_text_select(
                            "Account Type", type_options,
                            index=type_options.index(selected_row['account_type']) if selected_row['account_type'] in type_options else None,
                            key=f"nw_edit_type_select_{manage_id}")
                        edit_account_name = st.text_input("Account Name", value=selected_row['account_name'],
                                                           key=f"nw_edit_account_name_{manage_id}")
                        edit_account_number = st.text_input("Account Number", value=selected_row['account_number'],
                                                             key=f"nw_edit_account_number_{manage_id}")
                        edit_owner = st_free_text_select(
                            "Owner", owner_options,
                            index=owner_options.index(selected_row['owner']) if selected_row['owner'] in owner_options else None,
                            key=f"nw_edit_owner_select_{manage_id}")
                        if st.form_submit_button("Save Changes") and edit_account_name and edit_bank_name and edit_owner:
                            nw_accounts.loc[nw_accounts['id'] == manage_id,
                                             ['bank_name', 'account_type', 'account_name', 'account_number', 'owner']] = \
                                [edit_bank_name, edit_account_type, edit_account_name, edit_account_number, edit_owner]
                            save_net_worth_accounts(nw_accounts)
                            st.success(f"Updated account: {edit_account_name}")
                            st.rerun()

                if st.button("Delete Account", key="nw_acct_delete_btn"):
                    nw_accounts = nw_accounts[nw_accounts['id'] != manage_id]
                    save_net_worth_accounts(nw_accounts)
                    remaining_balances = load_net_worth_balances(st.session_state.username)
                    remaining_balances = remaining_balances[remaining_balances['account_id'] != manage_id]
                    save_net_worth_balances(remaining_balances)
                    st.success("Account deleted")
                    st.rerun()

                if len(nw_accounts) >= 2:
                    with st.expander("Merge Duplicate Account"):
                        st.caption(
                            "Use this when the same real-world account shows up twice (e.g. a manual "
                            "entry and its SimpleFIN-synced counterpart). Balance history moves to the "
                            "account you keep; for months recorded on both sides, the SimpleFIN value wins. "
                            "If the two accounts also have transactions under different Bank labels, those "
                            "get merged and deduped too."
                        )
                        keep_choice = st.selectbox("Keep this account", options=manage_options,
                                                    key="nw_merge_keep_select")
                        remove_options = [o for o in manage_options if o != keep_choice]
                        remove_choice = st.selectbox("Merge away this duplicate", options=remove_options,
                                                      key="nw_merge_remove_select")
                        if st.button("Merge Accounts", key="nw_merge_btn"):
                            keep_id = keep_choice.split('[')[-1].strip(']')
                            remove_id = remove_choice.split('[')[-1].strip(']')
                            try:
                                tx_dropped = merge_net_worth_accounts(st.session_state.username, keep_id, remove_id)
                                tx_note = f" {tx_dropped} duplicate transaction(s) also removed." if tx_dropped else ""
                                st.success(f"Accounts merged.{tx_note}")
                                st.rerun()
                            except ValueError as e:
                                st.error(str(e))

            with st.form("nw_add_account_form"):
                st.write("Add Account")
                bank_name = st_free_text_select("Bank Name", sorted(nw_fields.get("bank_names", [])), key="nw_bank_select")
                account_type = st_free_text_select("Account Type", sorted(nw_fields.get("account_types", [])),
                                                     key="nw_type_select")
                account_name = st.text_input("Account Name")
                account_number = st.text_input("Account Number")
                owner = st_free_text_select("Owner", sorted(nw_fields.get("owners", [])), key="nw_owner_select")
                if st.form_submit_button("Add Account") and account_name and bank_name and owner:
                    new_id = f"acct_{len(nw_accounts) + 1}" if not nw_accounts.empty else "acct_0"
                    new_account = pd.DataFrame({
                        'id': [new_id], 'bank_name': [bank_name], 'account_type': [account_type],
                        'account_name': [account_name], 'account_number': [account_number], 'owner': [owner],
                        'source': ['manual'], 'simplefin_account_id': ['']
                    })
                    nw_accounts = pd.concat([nw_accounts, new_account], ignore_index=True)
                    save_net_worth_accounts(nw_accounts)
                    st.success(f"Added account: {account_name}")
                    st.rerun()

            st.divider()
            st.subheader("Monthly Balances")
            if nw_accounts.empty:
                st.info("Add an account above before entering balances.")
            else:
                nw_accounts = nw_accounts.copy()
                nw_accounts['display_label'] = nw_accounts['bank_name'] + " - " + nw_accounts['account_name']

                bal_month = st.date_input("Month", value=datetime.now().replace(day=1), key="nw_balance_month")
                month_str = bal_month.strftime('%Y-%m-01')
                acct_choice = st.selectbox("Account", options=nw_accounts['display_label'].tolist(), key="nw_balance_account")
                acct_id = nw_accounts.loc[nw_accounts['display_label'] == acct_choice, 'id'].iloc[0]
                existing = nw_balances[(nw_balances['account_id'] == acct_id) & (nw_balances['month'] == month_str)]
                default_balance = float(existing['balance'].iloc[0]) if not existing.empty else 0.0
                new_balance = st.number_input("Balance", min_value=0.0, format="%.2f", value=default_balance, key="nw_balance_input")
                if st.button("Save Balance", key="nw_balance_save_btn"):
                    nw_balances = nw_balances[~((nw_balances['account_id'] == acct_id) & (nw_balances['month'] == month_str))]
                    new_id = f"bal_{len(nw_balances) + 1}"
                    new_balance_row = pd.DataFrame({'id': [new_id], 'account_id': [acct_id], 'month': [month_str],
                                                     'balance': [new_balance], 'source': ['manual']})
                    nw_balances = pd.concat([nw_balances, new_balance_row], ignore_index=True)
                    save_net_worth_balances(nw_balances)
                    st.success(f"Saved balance for {acct_choice} - {month_str}")
                    st.rerun()

                if not nw_balances.empty:
                    st.write("### All Balances")
                    display_bal = nw_balances.merge(nw_accounts[['id', 'display_label']], left_on='account_id', right_on='id')
                    display_bal = display_bal.rename(columns={'display_label': 'account'})
                    st.dataframe(display_bal[['month', 'account', 'balance']].sort_values('month'), hide_index=True, width="stretch")

    with tab1:
        st.header("Inputs")

        # Income data management
        st.subheader("Manage Income Sources")
        income_data = load_income_data(st.session_state.username)

        # Display current income sources with edit/delete buttons
        if not income_data.empty:
            st.write("### Current Income Sources")

            # Create columns for the data display and action buttons
            col1, col2 = st.columns([4, 1])

            with col1:
                st.dataframe(income_data, width="stretch", hide_index=True)

            with col2:
                st.write("### Actions")
                # Get list of income sources for selection
                income_options = []
                for _, row in income_data.iterrows():
                    income_options.append(f"{row['person']} - {row['income_source']} (${row['amount']}) [{row['id']}]")

                selected_income = st.selectbox("Select to edit/delete", options=income_options, key="income_select")

                # Extract ID from the selected option
                selected_income_id = selected_income.split('[')[-1].strip(']') if selected_income else None

                # Delete button
                if st.button("Delete Source", key="income_delete_button", type="primary"):
                    income_data = income_data[income_data['id'] != selected_income_id]
                    save_income_data(income_data)
                    st.success(f"Deleted income source: {selected_income}")
                    st.rerun()

                # Edit button
                if st.button("Edit Source", key="income_edit_button"):
                    # Find the selected income data to pre-fill the form
                    if selected_income_id:
                        selected_income_data = income_data[income_data['id'] == selected_income_id].iloc[0]

                        # Store the values in session state to pre-fill the form
                        st.session_state['edit_income'] = True
                        st.session_state['edit_income_id'] = selected_income_id
                        st.session_state['edit_person'] = selected_income_data['person']
                        st.session_state['edit_income_source'] = selected_income_data['income_source']
                        st.session_state['edit_amount'] = selected_income_data['amount']
                        st.session_state['edit_frequency'] = selected_income_data['frequency']

                        # Handle start_month and end_month
                        if pd.notna(selected_income_data['start_month']):
                            if isinstance(selected_income_data['start_month'], str):
                                st.session_state['edit_start_month'] = pd.to_datetime(selected_income_data['start_month']).date()
                            else:
                                st.session_state['edit_start_month'] = selected_income_data['start_month']

                        # Check if end_month exists and is not NaN/None
                        has_end_date = pd.notna(selected_income_data['end_month']) and selected_income_data['end_month'] not in ['None', '']
                        st.session_state.end_date_enabled = has_end_date

                        if has_end_date:
                            if isinstance(selected_income_data['end_month'], str):
                                st.session_state['edit_end_month'] = pd.to_datetime(selected_income_data['end_month']).date()
                            else:
                                st.session_state['edit_end_month'] = selected_income_data['end_month']

                        # Force a rerun to update the form with these values
                        st.rerun()

        with st.expander('➕ Add or Edit Income Source', expanded=st.session_state.get('edit_income', False)):
            # Income source form

            # Initialize session state for the end date checkbox if it doesn't exist
            if 'end_date_enabled' not in st.session_state:
                st.session_state.end_date_enabled = False

            # Initialize edit mode flag if it doesn't exist
            if 'edit_income' not in st.session_state:
                st.session_state.edit_income = False

            # End date checkbox OUTSIDE the form
            end_month_provided = st.checkbox("This income source has an end date",
                                             value=st.session_state.end_date_enabled,
                                             key="end_date_checkbox")

            # Store the checkbox value in session state
            st.session_state.end_date_enabled = end_month_provided

            with st.form("income_form"):
                # Pre-fill form values if in edit mode
                person = st.text_input("Person", value=st.session_state.get('edit_person', ''))
                income_source = st.text_input("Source", value=st.session_state.get('edit_income_source', ''))
                amount = st.number_input("Amount", min_value=0.0, format="%.2f", value=st.session_state.get('edit_amount', 0.0))
                frequency = st.selectbox("Frequency", ["Monthly", "Bi-weekly", "Weekly", "Yearly"],
                                        index=["Monthly", "Bi-weekly", "Weekly", "Yearly"].index(
                                            st.session_state.get('edit_frequency', "Monthly")
                                        ))

                # Add date field for start month
                start_month_default = st.session_state.get('edit_start_month', datetime.now().replace(day=1))
                start_month = st.date_input("Start Month", value=start_month_default)

                # Show the end date input field based on the checkbox outside the form
                end_month = None
                if end_month_provided:
                    end_month_default = st.session_state.get('edit_end_month', datetime.now().replace(day=1))
                    end_month = st.date_input("End Month", value=end_month_default)

                # Add clear form button
                clear_income_form = st.form_submit_button("Clear Form")
                if clear_income_form:
                    st.session_state['edit_person'] = ''
                    st.session_state['edit_income_source'] = ''
                    st.session_state['edit_amount'] = 0.0
                    st.session_state['edit_frequency'] = 'Monthly'
                    st.session_state['edit_start_month'] = datetime.now().replace(day=1)
                    st.session_state['edit_end_month'] = datetime.now().replace(day=1)
                    st.session_state['edit_income'] = False
                    st.rerun()

                submit_income = st.form_submit_button("Save Income Source")

                if submit_income and person and amount > 0:
                    # If source is not provided, use person name as default
                    if not income_source:
                        income_source = person

                    # Convert dates to appropriate format
                    start_month_str = start_month.strftime('%Y-%m-%d') if start_month else None
                    end_month_str = end_month.strftime('%Y-%m-%d') if end_month_provided and end_month else None

                    # Check if we're editing or adding new
                    if st.session_state.get('edit_income', False):
                        # Update the existing record
                        mask = income_data['id'] == st.session_state['edit_income_id']
                        income_data.loc[mask, 'person'] = person
                        income_data.loc[mask, 'income_source'] = income_source
                        income_data.loc[mask, 'amount'] = amount
                        income_data.loc[mask, 'frequency'] = frequency
                        income_data.loc[mask, 'start_month'] = start_month_str
                        income_data.loc[mask, 'end_month'] = end_month_str

                        st.success(f"Updated income source: {income_source} for {person}")

                        # Reset edit mode
                        st.session_state.edit_income = False
                        st.session_state.pop('edit_income_id', None)
                        st.session_state.pop('edit_person', None)
                        st.session_state.pop('edit_income_source', None)
                        st.session_state.pop('edit_amount', None)
                        st.session_state.pop('edit_frequency', None)
                        st.session_state.pop('edit_start_month', None)
                        st.session_state.pop('edit_end_month', None)
                    else:
                        # Create new income source entry with a unique ID
                        new_id = f"income_{len(income_data) + 1}" if not income_data.empty else "income_0"

                        new_income = pd.DataFrame({
                            'person': [person],
                            'income_source': [income_source],
                            'amount': [amount],
                            'frequency': [frequency],
                            'start_month': [start_month_str],
                            'end_month': [end_month_str],
                            'id': [new_id]
                        })

                        # Add as a new record
                        income_data = pd.concat([income_data, new_income], ignore_index=True)
                        st.success(f"Added new income source: {income_source} for {person}")

                    # Save updated income data
                    save_income_data(income_data)
                    st.rerun()  # Refresh the page to show updated data

        # Category management
        with st.expander("Manage Categories"):
            _mgmt_cats = load_custom_categories(st.session_state.username)

            col_r, col_b = st.columns(2)
            with col_r:
                st.write("**Recurring Payment Categories**")
                _all_rec_display = sorted(set(RECURRING_CATEGORIES_DEFAULT + _mgmt_cats.get("recurring_categories", [])))
                st.write(", ".join(_all_rec_display))
                _new_rec = st.text_input("New recurring category", key="new_rec_cat_input")
                if st.button("Add Recurring Category", key="add_rec_cat_btn"):
                    if _new_rec and _new_rec not in _all_rec_display:
                        _mgmt_cats.setdefault("recurring_categories", []).append(_new_rec)
                        save_custom_categories(_mgmt_cats)
                        st.success(f"Added: {_new_rec}")
                        st.rerun()
                    elif _new_rec:
                        st.warning(f"'{_new_rec}' already exists.")

            with col_b:
                st.write("**Budget Categories**")
                _all_bud_display = sorted(set(BUDGET_CATEGORIES_DEFAULT + _mgmt_cats.get("budget_categories", [])))
                st.write(", ".join(_all_bud_display))
                _new_bud = st.text_input("New budget category", key="new_bud_cat_input")
                if st.button("Add Budget Category", key="add_bud_cat_btn"):
                    if _new_bud and _new_bud not in _all_bud_display:
                        _mgmt_cats.setdefault("budget_categories", []).append(_new_bud)
                        save_custom_categories(_mgmt_cats)
                        st.success(f"Added: {_new_bud}")
                        st.rerun()
                    elif _new_bud:
                        st.warning(f"'{_new_bud}' already exists.")

            st.divider()
            st.write("**Sub-categories**")
            _all_cats_combined = sorted(set(_all_rec_display + _all_bud_display))
            _sel_cat_for_sub = st.selectbox("Category", _all_cats_combined, key="sub_cat_mgmt_selector")
            _existing_subs = _mgmt_cats.get("subcategories", {}).get(_sel_cat_for_sub, [])
            if _existing_subs:
                st.write(f"Current: {', '.join(_existing_subs)}")
            _new_sub = st.text_input("New sub-category", key="new_sub_input")
            if st.button("Add Sub-category", key="add_sub_btn"):
                if _new_sub and _new_sub not in _existing_subs:
                    _mgmt_cats.setdefault("subcategories", {}).setdefault(_sel_cat_for_sub, []).append(_new_sub)
                    save_custom_categories(_mgmt_cats)
                    st.success(f"Added '{_new_sub}' to '{_sel_cat_for_sub}'")
                    st.rerun()
                elif _new_sub:
                    st.warning(f"'{_new_sub}' already exists under '{_sel_cat_for_sub}'.")

        # Recurring payments management
        st.subheader("Manage Recurring Payments")
        recurring_payments = load_recurring_payments(st.session_state.username)

        # Display current recurring payments with delete/edit options
        if not recurring_payments.empty:
            st.write("### Current Recurring Payments")

            # Create columns for the data display and action buttons
            col1, col2 = st.columns([4, 1])

            with col1:
                st.dataframe(recurring_payments, width="stretch", hide_index=True)

            with col2:
                st.write("### Actions")
                # Get list of payments for selection
                payment_options = []
                for _, row in recurring_payments.iterrows():
                    payment_options.append(f"{row['description']} (${row['amount']}) [{row['id']}]")

                selected_payment = st.selectbox("Select to edit/delete", options=payment_options, key="payment_select")

                # Extract ID from the selected option
                selected_payment_id = selected_payment.split('[')[-1].strip(']') if selected_payment else None

                # Delete button
                if st.button("Delete Payment", key="payment_delete_button", type="primary"):
                    recurring_payments = recurring_payments[recurring_payments['id'] != selected_payment_id]
                    save_recurring_payments(recurring_payments)
                    st.success(f"Deleted recurring payment: {selected_payment}")
                    st.rerun()

                # Edit button
                if st.button("Edit Payment", key="payment_edit_button"):
                    # Find the selected payment data to pre-fill the form
                    if selected_payment_id:
                        selected_payment_data = recurring_payments[recurring_payments['id'] == selected_payment_id].iloc[0]

                        # Store the values in session state to pre-fill the form
                        st.session_state['edit_payment'] = True
                        st.session_state['edit_payment_id'] = selected_payment_id
                        st.session_state['edit_description'] = selected_payment_data['description']
                        st.session_state['edit_amount'] = selected_payment_data['amount']
                        st.session_state['edit_frequency'] = selected_payment_data['frequency']
                        st.session_state['edit_category'] = selected_payment_data['category']
                        st.session_state['edit_sub_category'] = selected_payment_data['sub_category']

                        # Handle start_month and end_month
                        if pd.notna(selected_payment_data['start_month']):
                            try:
                                # Convert to datetime first
                                date_val = pd.to_datetime(selected_payment_data['start_month'])

                                # Then convert to date
                                st.session_state['edit_start_month'] = date_val.date()

                            except Exception as e:
                                st.error(f"Error converting date: {e}")
                                # Use a default date if conversion fails
                                st.session_state['edit_start_month'] = datetime.now().replace(day=1).date()

                        # Check if end_month exists and is not NaN/None
                        has_end_date = pd.notna(selected_payment_data['end_month']) and selected_payment_data['end_month'] not in ['None', '']
                        st.session_state.payment_end_date_enabled = has_end_date

                        if has_end_date:
                            try:
                                # Convert end date the same way
                                date_val = pd.to_datetime(selected_payment_data['end_month'])
                                st.session_state['edit_end_month'] = date_val.date()
                            except Exception as e:
                                st.error(f"Error converting end date: {e}")
                                st.session_state['edit_end_month'] = None

                        # Force a rerun to update the form with these values
                        st.rerun()

        with st.expander('➕ Add or Edit Recurring Payment', expanded=st.session_state.get('edit_payment', False)):
            # Recurring payment form

            # Initialize session state for the payment end date checkbox if it doesn't exist
            if 'payment_end_date_enabled' not in st.session_state:
                st.session_state.payment_end_date_enabled = False

            # Initialize edit mode flag if it doesn't exist
            if 'edit_payment' not in st.session_state:
                st.session_state.edit_payment = False

            # End date checkbox OUTSIDE the form
            payment_end_month_provided = st.checkbox("This recurring payment has an end date",
                                            value=st.session_state.payment_end_date_enabled,
                                            key="payment_end_date_checkbox")

            # Store the checkbox value in session state
            st.session_state.payment_end_date_enabled = payment_end_month_provided

            with st.form("payment_form"):
                # Pre-fill form values if in edit mode
                description = st.text_input("Description", value=st.session_state.get('edit_description', ''))
                amount = st.number_input("Amount", min_value=0.0, format="%.2f", value=st.session_state.get('edit_amount', 0.0))

                frequency_options = ["Monthly", "Bi-weekly", "Weekly", "Yearly", "Quarterly"]
                frequency = st.selectbox("Frequency", frequency_options,
                                        index=frequency_options.index(st.session_state.get('edit_frequency', "Monthly"))
                                        if st.session_state.get('edit_frequency') in frequency_options else 0,
                                         key=f"frequency_{st.session_state.get('edit_payment_id', 'new')}")

                _custom_cats_rec = load_custom_categories(st.session_state.username)
                _all_rec_cats = sorted(set(RECURRING_CATEGORIES_DEFAULT + _custom_cats_rec.get("recurring_categories", [])))
                _edit_cat_rec = st.session_state.get('edit_category', _all_rec_cats[0])
                category = st_free_text_select("Category", _all_rec_cats,
                                        index=_all_rec_cats.index(_edit_cat_rec) if _edit_cat_rec in _all_rec_cats else 0,
                                        key=f"rec_payment_category_{_edit_cat_rec}")
                _all_subcats_rec = sorted(set(s for subs in _custom_cats_rec.get("subcategories", {}).values() for s in subs))
                _edit_subcat_rec = st.session_state.get('edit_sub_category', '')
                if _all_subcats_rec:
                    sub_category = st_free_text_select("Sub-category", _all_subcats_rec,
                                        index=_all_subcats_rec.index(_edit_subcat_rec) if _edit_subcat_rec in _all_subcats_rec else 0,
                                        key=f"rec_payment_subcategory_{_edit_subcat_rec}")
                else:
                    sub_category = st.text_input("Sub-category", value=_edit_subcat_rec)

                # Add payment type dropdown
                payment_type = st.selectbox("Payment Type", ["Fixed", "Variable"],
                                          index=["Fixed", "Variable"].index(st.session_state.get('edit_payment_type', 'Fixed')),
                                            key=f"payment_type_{st.session_state.get('edit_payment_id', 'new')}")

                # Add clear form button
                clear_payment_form = st.form_submit_button("Clear Form")
                if clear_payment_form:
                    st.session_state['edit_description'] = ''
                    st.session_state['edit_amount'] = 0.0
                    st.session_state['edit_frequency'] = 'Monthly'
                    st.session_state['edit_category'] = 'Savings'
                    st.session_state['edit_sub_category'] = ''
                    st.session_state['edit_start_month'] = datetime.now().replace(day=1).date()
                    st.session_state['edit_end_month'] = datetime.now().replace(day=1).date()
                    st.session_state['edit_payment_type'] = 'Fixed'
                    st.session_state['edit_payment'] = False
                    st.rerun()

                # Check if we're in edit mode
                is_edit_mode = st.session_state.get('edit_payment', False)

                # Get stored date from session state
                session_date = st.session_state.get('edit_start_month')

                if is_edit_mode and session_date is not None:
                    # Use the stored date when editing
                    start_date_value = session_date
                else:
                    # Use current month's first day as default for new entries
                    start_date_value = datetime.now().replace(day=1).date()

                # Create the date input with explicit min and max dates
                min_date = datetime(2020, 1, 1).date()  # Reasonable minimum date
                max_date = datetime(2030, 12, 31).date()  # Reasonable maximum date
                payment_start_month = st.date_input(
                    "Start Month",
                    value=start_date_value,
                    min_value=min_date,
                    max_value=max_date,
                    key=f"payment_start_{st.session_state.get('edit_payment_id', 'new')}"  # Unique key for each edit
                )

                # Show the end date input field based on the checkbox outside the form
                payment_end_month = None
                if payment_end_month_provided:
                    end_month_default = st.session_state.get('edit_end_month', datetime.now().replace(day=1) + pd.DateOffset(months=12))
                    payment_end_month = st.date_input("End Month", value=end_month_default, key="payment_end")

                submit_payment = st.form_submit_button("Save Recurring Payment")

                if submit_payment and description and amount > 0:
                    # Convert dates to appropriate format
                    start_month_str = payment_start_month.strftime('%Y-%m-%d') if payment_start_month else None
                    end_month_str = payment_end_month.strftime('%Y-%m-%d') if payment_end_month_provided and payment_end_month else None

                    # Check if we're editing or adding new
                    if st.session_state.get('edit_payment', False):
                        # Update the existing record
                        mask = recurring_payments['id'] == st.session_state['edit_payment_id']
                        recurring_payments.loc[mask, 'description'] = description
                        recurring_payments.loc[mask, 'amount'] = amount
                        recurring_payments.loc[mask, 'frequency'] = frequency
                        recurring_payments.loc[mask, 'category'] = category
                        recurring_payments.loc[mask, 'sub_category'] = sub_category if sub_category else 'General'
                        recurring_payments.loc[mask, 'start_month'] = start_month_str
                        recurring_payments.loc[mask, 'end_month'] = end_month_str
                        recurring_payments.loc[mask, 'payment_type'] = payment_type

                        st.success(f"Updated recurring payment: {description}")

                        # Reset edit mode
                        st.session_state.edit_payment = False
                        st.session_state.pop('edit_payment_id', None)
                        st.session_state.pop('edit_description', None)
                        st.session_state.pop('edit_amount', None)
                        st.session_state.pop('edit_frequency', None)
                        st.session_state.pop('edit_category', None)
                        st.session_state.pop('edit_sub_category', None)
                        st.session_state.pop('edit_start_month', None)
                        st.session_state.pop('edit_end_month', None)
                        st.session_state.pop('edit_payment_type', None)
                    else:
                        # Create new payment with a unique ID
                        new_id = f"payment_{len(recurring_payments) + 1}" if not recurring_payments.empty else "payment_0"

                        # Create the new recurring payment
                        new_payment = pd.DataFrame({
                            'description': [description],
                            'amount': [amount],
                            'frequency': [frequency],
                            'category': [category],
                            'sub_category': [sub_category if sub_category else 'General'],
                            'start_month': [start_month_str],
                            'end_month': [end_month_str],
                            'payment_type': [payment_type],
                            'id': [new_id]
                        })

                        # Add as a new record
                        recurring_payments = pd.concat([recurring_payments, new_payment], ignore_index=True)
                        st.success(f"Added new recurring payment: {description}")

                    # Save updated recurring payments data
                    save_recurring_payments(recurring_payments)
                    st.rerun()  # Refresh the page to show updated data
        # ------------------ Monthly Budget Management (new section) ------------------
        st.subheader("Monthly Budget")
        monthly_budget_df = load_monthly_budget(st.session_state.username)

        if not monthly_budget_df.empty:
            st.write("### Current Monthly Budget Items")
            colb1, colb2 = st.columns([4,1])
            with colb1:
                st.dataframe(monthly_budget_df, width="stretch", hide_index=True)
            with colb2:
                st.write("### Actions")
                budget_options = [f"{row['description']} (${row['amount']}) [{row['id']}]" for _, row in monthly_budget_df.iterrows()]
                selected_budget_item = st.selectbox("Select to edit/delete", options=budget_options, key="budget_select")
                selected_budget_id = selected_budget_item.split('[')[-1].strip(']') if selected_budget_item else None
                if st.button("Delete Budget Item", key="budget_delete_button", type="primary") and selected_budget_id:
                    monthly_budget_df = monthly_budget_df[monthly_budget_df['id'] != selected_budget_id]
                    save_monthly_budget(monthly_budget_df)
                    st.success(f"Deleted budget item: {selected_budget_item}")
                    st.rerun()
                if st.button("Edit Budget Item", key="budget_edit_button") and selected_budget_id:
                    selected_budget_row = monthly_budget_df[monthly_budget_df['id'] == selected_budget_id].iloc[0]
                    st.session_state.edit_budget = True
                    st.session_state.edit_budget_id = selected_budget_id
                    st.session_state.edit_budget_description = selected_budget_row['description']
                    st.session_state.edit_budget_amount = selected_budget_row['amount']
                    st.session_state.edit_budget_frequency = selected_budget_row['frequency']
                    st.session_state.edit_budget_category = selected_budget_row['category']
                    st.session_state.edit_budget_sub_category = selected_budget_row['sub_category']
                    st.session_state.edit_budget_payment_type = selected_budget_row['payment_type']
                    if pd.notna(selected_budget_row['start_month']):
                        st.session_state.edit_budget_start_month = pd.to_datetime(selected_budget_row['start_month']).date()
                    if pd.notna(selected_budget_row['end_month']) and selected_budget_row['end_month'] not in ['', 'None']:
                        st.session_state.budget_end_date_enabled = True
                        st.session_state.edit_budget_end_month = pd.to_datetime(selected_budget_row['end_month']).date()
                    else:
                        st.session_state.budget_end_date_enabled = False
                    st.rerun()
        else:
            st.info("No budget items defined yet.")

        with st.expander('➕ Add or Edit Budget Item', expanded=st.session_state.get('edit_budget', False)):
            # Initialize session state flags
            if 'edit_budget' not in st.session_state:
                st.session_state.edit_budget = False
            if 'budget_end_date_enabled' not in st.session_state:
                st.session_state.budget_end_date_enabled = False

            budget_end_month_toggle = st.checkbox("This budget item has an end date", value=st.session_state.budget_end_date_enabled, key="budget_end_date_checkbox")
            st.session_state.budget_end_date_enabled = budget_end_month_toggle

            with st.form("monthly_budget_form"):
                description_b = st.text_input("Description", value=st.session_state.get('edit_budget_description',''))
                amount_b = st.number_input("Amount", min_value=0.0, format='%.2f', value=float(st.session_state.get('edit_budget_amount', 0.0)), key=f"budget_amount_{st.session_state.get('edit_budget_id', 'new')}")
                freq_opts = ["Monthly","Bi-weekly","Weekly","Yearly","Quarterly"]
                frequency_b = st.selectbox("Frequency", freq_opts, index=freq_opts.index(st.session_state.get('edit_budget_frequency','Monthly')) if st.session_state.get('edit_budget_frequency','Monthly') in freq_opts else 0,
                                           key=f"budget_frequency_{st.session_state.get('edit_budget_id', 'new')}")
                _custom_cats_bud = load_custom_categories(st.session_state.username)
                _all_bud_cats = sorted(set(BUDGET_CATEGORIES_DEFAULT + _custom_cats_bud.get("budget_categories", [])))
                _edit_cat_bud = st.session_state.get('edit_budget_category', _all_bud_cats[0])
                category_b = st_free_text_select("Category", _all_bud_cats,
                                               index=_all_bud_cats.index(_edit_cat_bud) if _edit_cat_bud in _all_bud_cats else 0,
                                               key=f"budget_category_{_edit_cat_bud}")
                _all_subcats_bud = sorted(set(s for subs in _custom_cats_bud.get("subcategories", {}).values() for s in subs))
                _edit_subcat_bud = st.session_state.get('edit_budget_sub_category', '')
                if _all_subcats_bud:
                    sub_category_b = st_free_text_select("Sub-category", _all_subcats_bud,
                                        index=_all_subcats_bud.index(_edit_subcat_bud) if _edit_subcat_bud in _all_subcats_bud else 0,
                                        key=f"budget_subcategory_{_edit_subcat_bud}")
                else:
                    sub_category_b = st.text_input("Sub-category", value=_edit_subcat_bud)
                payment_type_b = st.selectbox("Payment Type", ["Fixed","Variable"], index=["Fixed","Variable"].index(st.session_state.get('edit_budget_payment_type','Fixed')),
                                              key=f"budget_payment_type_{st.session_state.get('edit_budget_id', 'new')}")
                # Dates
                start_default_b = st.session_state.get('edit_budget_start_month', datetime.now().replace(day=1).date())
                start_month_b = st.date_input("Start Month", value=start_default_b,
                                              key=f"budget_start_{st.session_state.get('edit_budget_id', 'new')}" )
                end_month_b = None
                if budget_end_month_toggle:
                    end_default_b = st.session_state.get('edit_budget_end_month', datetime.now().replace(day=1).date())
                    end_month_b = st.date_input("End Month", value=end_default_b, key=f"budget_end_{st.session_state.get('edit_budget_id', 'new')}")
                clear_budget = st.form_submit_button("Clear Form")
                if clear_budget:
                    for k in ['edit_budget','edit_budget_id','edit_budget_description','edit_budget_amount','edit_budget_frequency','edit_budget_category','edit_budget_sub_category','edit_budget_payment_type','edit_budget_start_month','edit_budget_end_month']:
                        if k in st.session_state:
                            st.session_state.pop(k)
                    keys_tuple = tuple([
                        'budget_description', 'budget_amount', 'budget_frequency', 'budget_category',
                        'budget_sub_category', 'budget_payment_type', 'budget_start_month', 'budget_end_month',
                        'budget_end_date_enabled'
                    ])
                    keys_to_delete = [key for key in st.session_state.keys() if key.startswith(keys_tuple)]
                    st.write("keys_to_delete", keys_to_delete)
                    for k in keys_to_delete:
                        st.session_state.pop(k, None)
                    st.session_state.budget_end_date_enabled = False
                    st.write("key: ", st.session_state.get('budget_amount_new', 0.0))
                    st.rerun()
                submit_budget = st.form_submit_button("Save Budget Item")
                if submit_budget and description_b and amount_b > 0:
                    st.write("in here")
                    start_str_b = start_month_b.strftime('%Y-%m-%d') if start_month_b else None
                    end_str_b = end_month_b.strftime('%Y-%m-%d') if budget_end_month_toggle and end_month_b else None
                    if st.session_state.get('edit_budget', False):
                        mask = monthly_budget_df['id'] == st.session_state.edit_budget_id
                        monthly_budget_df.loc[mask,'description'] = description_b
                        monthly_budget_df.loc[mask,'amount'] = amount_b
                        monthly_budget_df.loc[mask,'frequency'] = frequency_b
                        monthly_budget_df.loc[mask,'category'] = category_b
                        monthly_budget_df.loc[mask,'sub_category'] = sub_category_b if sub_category_b else 'General'
                        monthly_budget_df.loc[mask,'start_month'] = start_str_b
                        monthly_budget_df.loc[mask,'end_month'] = end_str_b
                        monthly_budget_df.loc[mask,'payment_type'] = payment_type_b
                        st.success(f"Updated budget item: {description_b}")
                        # reset
                        for k in ['edit_budget','edit_budget_id','edit_budget_description','edit_budget_amount','edit_budget_frequency','edit_budget_category','edit_budget_sub_category','edit_budget_payment_type','edit_budget_start_month','edit_budget_end_month']:
                            if k in st.session_state:
                                st.session_state.pop(k)
                    else:
                        new_id_b = f"budget_{len(monthly_budget_df)+1}" if not monthly_budget_df.empty else "budget_0"
                        new_row_b = pd.DataFrame({
                            'description':[description_b],
                            'amount':[amount_b],
                            'frequency':[frequency_b],
                            'category':[category_b],
                            'sub_category':[sub_category_b if sub_category_b else 'General'],
                            'start_month':[start_str_b],
                            'end_month':[end_str_b],
                            'payment_type':[payment_type_b],
                            'id':[new_id_b]
                        })
                        monthly_budget_df = pd.concat([monthly_budget_df, new_row_b], ignore_index=True)
                        st.success(f"Added new budget item: {description_b}")
                        keys_tuple = tuple([
                            'budget_description', 'budget_amount', 'budget_frequency', 'budget_category',
                            'budget_sub_category', 'budget_payment_type', 'budget_start_month', 'budget_end_month',
                            'budget_end_date_enabled'
                        ])
                        for k in [key for key in st.session_state.keys() if key.startswith(keys_tuple)]:
                            st.session_state.pop(k, None)
                        # Edit prefill keys (safe to remove if present)
                        for k in [
                            'edit_budget', 'edit_budget_id', 'edit_budget_description', 'edit_budget_amount',
                            'edit_budget_frequency', 'edit_budget_category', 'edit_budget_sub_category',
                            'edit_budget_payment_type', 'edit_budget_start_month', 'edit_budget_end_month'
                        ]:
                            st.session_state.pop(k, None)
                    save_monthly_budget(monthly_budget_df)
                    st.rerun()

        # ------------------ One time Adjustments Management (new section) ------------------
        st.subheader("One time Adjustments")
        one_time_adj_df = load_one_time_adjustments(st.session_state.username)

        if not one_time_adj_df.empty:
            st.write("### One time adjustments Items")
            colb1, colb2 = st.columns([4, 1])
            with colb1:
                st.dataframe(one_time_adj_df, width="stretch", hide_index=True)
            with colb2:
                st.write("### Actions")
                one_time_adj_options = [f"{row['description']} (${row['amount']}) [{row['id']}]" for _, row in
                                  one_time_adj_df.iterrows()]
                selected_one_time_adj_item = st.selectbox("Select to edit/delete", options=one_time_adj_options,
                                                    key="one_time_adj_select")
                selected_one_time_adj_id = selected_one_time_adj_item.split('[')[-1].strip(
                    ']') if selected_one_time_adj_item else None
                if st.button("Delete One Time adjustment Item", key="one_time_adj_delete_button",
                             type="primary") and selected_one_time_adj_id:
                    on_time_adj_df = one_time_adj_df[one_time_adj_df['id'] != selected_one_time_adj_id]
                    save_one_time_adj(on_time_adj_df)
                    st.success(f"Deleted one time adjustment item: {selected_one_time_adj_item}")
                    st.rerun()
                if st.button("Edit one time adjustment Item", key="one_time_adj_edit_button") and selected_one_time_adj_id:
                    selected_one_time_adj_row = on_time_adj_df[on_time_adj_df['id'] == selected_one_time_adj_id].iloc[
                        0]
                    st.session_state.edit_one_time_adj = True
                    st.session_state.edit_one_time_adj_id = selected_one_time_adj_id
                    st.session_state.edit_one_time_adj_description = selected_one_time_adj_row['description']
                    st.session_state.edit_one_time_adj_amount = selected_one_time_adj_row['amount']
                    st.session_state.edit_one_time_adj_frequency = selected_one_time_adj_row['frequency']
                    st.session_state.edit_one_time_adj_category = selected_one_time_adj_row['category']
                    st.session_state.edit_one_time_adj_sub_category = selected_one_time_adj_row['sub_category']
                    if pd.notna(selected_one_time_adj_row['start_month']):
                        st.session_state.edit_one_time_adj_start_month = pd.to_datetime(
                            selected_one_time_adj_row['start_month']).date()
                    if pd.notna(selected_one_time_adj_row['end_month']) and selected_one_time_adj_row['end_month'] not in [
                        '', 'None']:
                        st.session_state.one_time_adj_end_date_enabled = True
                        st.session_state.edit_one_time_adj_end_month = pd.to_datetime(
                            selected_one_time_adj_row['end_month']).date()
                    else:
                        st.session_state.one_time_adj_end_date_enabled = False
                    st.rerun()
        else:
            st.info("No one time adjustment items defined yet.")

        with st.expander('➕ Add or Edit One-Time Adjustment', expanded=st.session_state.get('edit_one_time_adj', False)):
            # Initialize session state flags
            if 'edit_one_time_adj' not in st.session_state:
                st.session_state.edit_one_time_adj = False
            if 'one_time_adj_end_date_enabled' not in st.session_state:
                st.session_state.one_time_adj_end_date_enabled = False

            one_time_adj_end_month_toggle = st.checkbox("This one time adjustment item has an end date",
                                                  value=st.session_state.one_time_adj_end_date_enabled,
                                                  key="one_time_adj_end_date_checkbox")
            st.session_state.one_time_adj_end_date_enabled = one_time_adj_end_month_toggle

            with st.form("monthly_one_time_adj_form"):
                description_ot = st.text_input("Description",
                                              value=st.session_state.get('edit_one_time_adj_description', ''))
                amount_ot = st.number_input("Amount", min_value=0.0, format='%.2f',
                                           value=float(st.session_state.get('edit_one_time_adj_amount', 0.0)),
                                           key=f"one_time_adj_amount_{st.session_state.get('edit_one_time_adj_id', 'new')}")
                freq_opts = ["One-Time", "Monthly", "Bi-weekly", "Weekly", "Yearly", "Quarterly"]
                frequency_ot = st.selectbox("Frequency", freq_opts, index=freq_opts.index(
                    st.session_state.get('edit_one_time_adj_frequency', 'Monthly')) if st.session_state.get(
                    'edit_one_time_adj_frequency', 'One-Time') in freq_opts else 0,
                                           key=f"one_time_adj_frequency_{st.session_state.get('edit_one_time_adj_id', 'new')}")
                category_ot = st.text_input("Category", value=st.session_state.get('edit_one_time_adj_category', ''))
                sub_category_ot = st.text_input("Sub-category",
                                               value=st.session_state.get('edit_one_time_adj_sub_category', ''))
                # Dates
                start_default_ot = st.session_state.get('edit_one_time_adj_start_month',
                                                       datetime.now().replace(day=1).date())
                start_month_ot = st.date_input("Start Month", value=start_default_ot,
                                              key=f"one_time_adj_start_{st.session_state.get('edit_one_time_adj_id', 'new')}")
                end_month_ot = None
                if one_time_adj_end_month_toggle:
                    end_default_ot = st.session_state.get('edit_one_time_adj_end_month',
                                                         datetime.now().replace(day=1).date())
                    end_month_ot = st.date_input("End Month", value=end_default_ot,
                                                key=f"one_time_adj_end_{st.session_state.get('edit_one_time_adj_id', 'new')}")
                clear_one_time_adj = st.form_submit_button("Clear Form")
                if clear_one_time_adj:
                    for k in ['edit_one_time_adj', 'edit_one_time_adj_id', 'edit_one_time_adj_description', 'edit_one_time_adj_amount',
                              'edit_one_time_adj_frequency', 'edit_one_time_adj_category', 'edit_one_time_adj_sub_category',
                              'edit_one_time_adj_payment_type', 'edit_one_time_adj_start_month', 'edit_one_time_adj_end_month']:
                        if k in st.session_state:
                            st.session_state.pop(k)
                    keys_tuple_ot = tuple([
                        'one_time_adj_description', 'one_time_adj_amount', 'one_time_adj_frequency', 'one_time_adj_category',
                        'one_time_adj_sub_category', 'one_time_adj_start_month', 'one_time_adj_end_month',
                        'one_time_adj_end_date_enabled'
                    ])
                    keys_to_delete_ot = [key for key in st.session_state.keys() if key.startswith(keys_tuple_ot)]
                    for k in keys_to_delete_ot:
                        st.session_state.pop(k, None)
                    st.session_state.one_time_adj_end_date_enabled = False
                    st.rerun()
                submit_one_time_adj = st.form_submit_button("Save One Time Adjustment Item")
                if submit_one_time_adj and description_ot and amount_ot > 0:
                    start_str_ot = start_month_ot.strftime('%Y-%m-%d') if start_month_ot else None
                    end_str_ot = end_month_ot.strftime(
                        '%Y-%m-%d') if one_time_adj_end_month_toggle and end_month_ot else None
                    if st.session_state.get('edit_one_time_adj', False):
                        mask = one_time_adj_df['id'] == st.session_state.edit_one_time_adj_id
                        one_time_adj_df.loc[mask, 'description'] = description_ot
                        one_time_adj_df.loc[mask, 'amount'] = amount_ot
                        one_time_adj_df.loc[mask, 'frequency'] = frequency_ot
                        one_time_adj_df.loc[mask, 'category'] = category_ot
                        one_time_adj_df.loc[mask, 'sub_category'] = sub_category_ot if sub_category_ot else 'General'
                        one_time_adj_df.loc[mask, 'start_month'] = start_str_ot
                        one_time_adj_df.loc[mask, 'end_month'] = end_str_ot
                        st.success(f"Updated One Time Adjustment item: {description_ot}")
                        # reset
                        for k in ['edit_one_time_adj', 'edit_one_time_adj_id', 'edit_one_time_adj_description', 'edit_one_time_adj_amount',
                                  'edit_one_time_adj_frequency', 'edit_one_time_adj_category', 'edit_one_time_adj_sub_category',
                                  'edit_one_time_adj_payment_type', 'edit_one_time_adj_start_month', 'edit_one_time_adj_end_month']:
                            if k in st.session_state:
                                st.session_state.pop(k)
                    else:
                        new_id_ot = f"one_time_adj_{len(one_time_adj_df) + 1}" if not one_time_adj_df.empty else "one_time_adj_0"
                        new_row_ot = pd.DataFrame({
                            'description': [description_ot],
                            'amount': [amount_ot],
                            'frequency': [frequency_ot],
                            'category': [category_ot],
                            'sub_category': [sub_category_ot if sub_category_ot else 'General'],
                            'start_month': [start_str_ot],
                            'end_month': [end_str_ot],
                            'id': [new_id_ot]
                        })
                        one_time_adj_df = pd.concat([one_time_adj_df, new_row_ot], ignore_index=True)
                        st.success(f"Added new one time adjustment item: {description_ot}")
                        keys_tuple_ot = tuple([
                            'one_time_adj_description', 'one_time_adj_amount', 'one_time_adj_frequency', 'one_time_adj_category',
                            'one_time_adj_sub_category', 'one_time_adj_payment_type', 'one_time_adj_start_month', 'one_time_adj_end_month',
                            'one_time_adj_end_date_enabled'
                        ])
                        for k in [key for key in st.session_state.keys() if key.startswith(keys_tuple_ot)]:
                            st.session_state.pop(k, None)
                        # Edit prefill keys (safe to remove if present)
                        for k in [
                            'edit_one_time_adj', 'edit_one_time_adj_id', 'edit_one_time_adj_description', 'edit_one_time_adj_amount',
                            'edit_one_time_adj_frequency', 'edit_one_time_adj_category', 'edit_one_time_adj_sub_category',
                            'edit_one_time_adj_payment_type', 'edit_one_time_adj_start_month', 'edit_one_time_adj_end_month'
                        ]:
                            st.session_state.pop(k, None)
                    save_one_time_adj(one_time_adj_df)
                    st.rerun()

    with tab2:
        st.header("Financial Overview")

        # Date selection for financial calculations - change to month/year selection
        col1, col2 = st.columns(2)

        with col1:
            # Get available years from the data
            current_year = datetime.now().year
            available_years = list(range(current_year-2, current_year+2))
            selected_year = st.selectbox("Select Year", options=available_years, index=2)  # Default to current year

        with col2:
            # Month selection
            selected_month = st.selectbox(
                "Select Month",
                options=list(range(1, 13)),
                format_func=lambda x: calendar.month_name[x],
                index=datetime.now().month-1  # Default to current month
            )

        # Create a timestamp for the selected month (first day of month)
        selected_date_ts = pd.Timestamp(year=selected_year, month=selected_month, day=1)

        # Get the last day of the selected month for date range filtering
        if selected_month == 12:
            last_day_ts = pd.Timestamp(year=selected_year+1, month=1, day=1) - pd.Timedelta(days=1)
        else:
            last_day_ts = pd.Timestamp(year=selected_year, month=selected_month+1, day=1) - pd.Timedelta(days=1)

        # Calculate active monthly income considering start and end dates
        active_monthly_income = calculate_active_monthly_income(income_data, selected_date_ts)

        # Calculate total monthly recurring payments for the selected month
        recurring_payments_wo_savings = recurring_payments[recurring_payments["category"] != "Savings"]
        active_monthly_payments = calculate_active_monthly_payments(recurring_payments_wo_savings, selected_date_ts)

        active_total_one_time_adj = calculate_active_monthly_payments(one_time_adjustment, selected_date_ts)

        # calculate
        active_monthly_budget = calculate_active_monthly_payments(monthly_budget_df, selected_date_ts)

        # Get actual expenses for the selected month from the transaction data
        if not expenses_only.empty:
            monthly_expenses = expenses_only[
                (expenses_only['Date'] >= selected_date_ts) &
                (expenses_only['Date'] <= last_day_ts)
            ]['Amount'].sum()
        else:
            monthly_expenses = 0.0

        # Calculate remaining budget after actual expenses
        remaining_income = active_monthly_income - active_monthly_payments - monthly_expenses + active_total_one_time_adj
        remaining_budget = active_monthly_budget - active_monthly_payments - monthly_expenses + active_total_one_time_adj

        # Display financial metrics
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Monthly Income", f"${active_monthly_income:.2f}")

            # Create a copy and convert dates to proper timestamps for comparison
            income_data_copy = income_data.copy()
            if 'start_month' in income_data_copy.columns:
                income_data_copy['start_month'] = pd.to_datetime(income_data_copy['start_month'])
            if 'end_month' in income_data_copy.columns:
                income_data_copy['end_month'] = pd.to_datetime(income_data_copy['end_month'])

            # Now do the comparison with consistent types
            active_sources = len(income_data_copy[
                ((pd.isna(income_data_copy['start_month'])) | (income_data_copy['start_month'] <= selected_date_ts)) &
                ((pd.isna(income_data_copy['end_month'])) | (income_data_copy['end_month'] >= selected_date_ts))
            ])
            st.caption(f"Based on {active_sources} active income sources")
        with col2:
            st.metric("Fixed Expenses", f"${active_monthly_payments:.2f}")

            # Show variable expenses pulled from Monthly Expense Summary
            st.metric("Variable Expenses", f"${monthly_expenses:.2f}")

            if not one_time_adjustment.empty:
                st.metric("One time adjustments", f"${active_total_one_time_adj:.2f}")

        with col3:
            # Colored remaining budget instead of st.metric
            render_colored_amount("Remaining Budget", remaining_budget)

            # Colored remaining budget instead of st.metric
            render_colored_amount("Remaining Income", remaining_income)
            st.caption(f"For {calendar.month_name[selected_month]} {selected_year}")

        # Monthly income, expense, and savings breakdown
        st.subheader("Monthly Financial Breakdown")

        # Prepare data for plotting by month
        months_to_display = 12  # Show 12 months of data

        # Create a range of months centered on selected month
        start_range_month = selected_date_ts - pd.DateOffset(months=months_to_display-1)
        month_range = [start_range_month + pd.DateOffset(months=i) for i in range(months_to_display)]

        # Initialize data arrays for the chart
        month_labels = [d.strftime('%b %Y') for d in month_range]
        income_values = []
        budget_values = []
        fixed_expense_values = []
        variable_expense_values = []
        one_time_adjustment_values = []
        savings_values = []

        # Calculate values for each month in the range
        for month_date in month_range:
            # Last day of current month for filtering
            if month_date.month == 12:
                month_end = pd.Timestamp(year=month_date.year+1, month=1, day=1) - pd.Timedelta(days=1)
            else:
                month_end = pd.Timestamp(year=month_date.year, month=month_date.month+1, day=1) - pd.Timedelta(days=1)

            # Calculate income for this month
            month_income = calculate_active_monthly_income(income_data, month_date)
            income_values.append(month_income)

            # Calculate fixed expenses for this month
            recurring_payments_wo_savings = recurring_payments[recurring_payments["category"] != "Savings"]
            month_fixed_expenses = calculate_active_monthly_payments(recurring_payments_wo_savings, month_date)
            fixed_expense_values.append(month_fixed_expenses)

            month_total_one_time_adj = calculate_active_monthly_payments(one_time_adjustment, month_date)
            one_time_adjustment_values.append(month_total_one_time_adj)

            # Calculate fixed budget for this month
            month_budget = calculate_active_monthly_payments(monthly_budget_df, month_date)
            budget_values.append(month_budget)

            # Calculate variable expenses from transaction data
            if not expenses_only.empty:
                month_variable_expenses = expenses_only[
                    (expenses_only['Date'] >= month_date) &
                    (expenses_only['Date'] <= month_end)
                ]['Amount'].sum()
            else:
                month_variable_expenses = 0.0
            variable_expense_values.append(month_variable_expenses)

            # Calculate savings
            month_savings = month_income - month_fixed_expenses - month_variable_expenses + month_total_one_time_adj
            savings_values.append(month_savings)

        # Create data for the stacked bar chart
        fig = go.Figure()

        # Add fixed expenses (bottom bar)
        fig.add_trace(go.Bar(
            x=month_labels,
            y=fixed_expense_values,
            name='Fixed Expenses',
            marker_color='#ff7f0e'
        ))

        # Add variable expenses (stacked on fixed)
        fig.add_trace(go.Bar(
            x=month_labels,
            y=variable_expense_values,
            name='Variable Expenses',
            marker_color='#d62728'
        ))

        # Add income line
        fig.add_trace(go.Scatter(
            x=month_labels,
            y=income_values,
            name='Income',
            line=dict(color='#2ca02c', width=3)
        ))

        # Add Budget line
        fig.add_trace(go.Scatter(
            x=month_labels,
            y=budget_values,
            name='Budget',
            line=dict(color='#4C00B0', width=3)
        ))

        # Add savings line
        fig.add_trace(go.Scatter(
            x=month_labels,
            y=savings_values,
            name='Savings',
            line=dict(color='#1f77b4', width=2, dash='dash')
        ))

        # Update layout
        fig.update_layout(
            title='Monthly Financial Summary',
            xaxis_title='Month',
            yaxis_title='Amount ($)',
            barmode='stack',
            hovermode='x unified',
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="center",
                x=0.5
            ),
            plot_bgcolor='rgba(0,0,0,0)'
        )

        st.plotly_chart(fig, width="stretch")

        # Income vs Expense Ratio Analysis
        st.subheader("Income vs Expense Ratio Analysis")

        # Calculate ratios
        fixed_ratio = (active_monthly_payments / active_monthly_income * 100) if active_monthly_income > 0 else 0
        variable_ratio = (monthly_expenses / active_monthly_income * 100) if active_monthly_income > 0 else 0
        savings_ratio = 100 - fixed_ratio - variable_ratio

        # Create a pie chart
        labels = ['Fixed Expenses', 'Variable Expenses', 'Savings']
        values = [fixed_ratio, variable_ratio, savings_ratio]

        fig_pie = px.pie(
            names=labels,
            values=values,
            title=f'Income Distribution for {calendar.month_name[selected_month]} {selected_year}',
            color_discrete_sequence=['#ff7f0e', '#d62728', '#1f77b4'],
            hole=0.4
        )

        fig_pie.update_traces(textposition='inside', textinfo='percent+label')

        st.plotly_chart(fig_pie, width="stretch")

        # Expense Breakdown by Category for the selected month
        if not expenses_only.empty:
            st.subheader("Expense Breakdown by Category")

            # Filter expenses for the selected month
            month_expenses = expenses_only[
                (expenses_only['Date'] >= selected_date_ts) &
                (expenses_only['Date'] <= last_day_ts)
            ]

            if not month_expenses.empty:
                # ---------------- New logic: Compute Budget vs Actual by Category ----------------
                # Group actual (variable) expenses by Enhanced_Category
                category_expenses = month_expenses.groupby('Enhanced_Category')['Amount'].sum().reset_index()
                category_expenses.rename(columns={'Enhanced_Category': 'Category', 'Amount': 'Expenses'}, inplace=True)

                # Merge in active recurring payments (frequency-normalized) excluding category 'Savings'
                if 'recurring_payments' in locals() and not recurring_payments.empty and 'category' in recurring_payments.columns:
                    rp_active = recurring_payments.copy()
                    # Date parsing (coerce invalid to NaT)
                    if 'start_month' in rp_active.columns:
                        rp_active['start_month'] = pd.to_datetime(rp_active['start_month'], errors='coerce')
                    if 'end_month' in rp_active.columns:
                        rp_active['end_month'] = pd.to_datetime(rp_active['end_month'], errors='coerce')

                    # Filter to payments active for selected month
                    rp_active = rp_active[
                        ((rp_active['start_month'].isna()) | (rp_active['start_month'] <= selected_date_ts)) &
                        ((rp_active['end_month'].isna()) | (rp_active['end_month'] >= selected_date_ts))
                    ]

                    if not rp_active.empty:
                        # Exclude Savings (case-insensitive, handle NaNs)
                        rp_active['category'] = rp_active['category'].fillna('')
                        rp_active = rp_active[rp_active['category'].str.lower() != 'savings']

                        if not rp_active.empty:
                            # Normalize amount per month using existing helper
                            rp_active['Monthly_Amount'] = rp_active.apply(lambda r: calculate_monthly_payment(r['amount'], r['frequency']), axis=1)
                            rp_by_cat = rp_active.groupby('category')['Monthly_Amount'].sum().reset_index()
                            rp_by_cat.rename(columns={'category': 'Category', 'Monthly_Amount': 'Recurring'}, inplace=True)

                            # Outer merge to include categories that only have recurring payments
                            category_expenses = category_expenses.merge(rp_by_cat, on='Category', how='outer')
                            category_expenses['Expenses'] = category_expenses['Expenses'].fillna(0.0) + category_expenses['Recurring'].fillna(0.0)
                            category_expenses.drop(columns=['Recurring'], inplace=True)
                # ---------------- End merge of recurring payments ----------------

                # Prepare monthly budget by category for the selected month
                category_budgets = pd.DataFrame(columns=['Category', 'Budget'])
                if 'category' in monthly_budget_df.columns and not monthly_budget_df.empty:
                    budget_active = monthly_budget_df.copy()
                    # Convert dates to datetime for comparison
                    if 'start_month' in budget_active.columns:
                        budget_active['start_month'] = pd.to_datetime(budget_active['start_month'], errors='coerce')
                    if 'end_month' in budget_active.columns:
                        budget_active['end_month'] = pd.to_datetime(budget_active['end_month'], errors='coerce')

                    # Filter active budget items for the selected month
                    budget_active = budget_active[
                        ((budget_active['start_month'].isna()) | (budget_active['start_month'] <= selected_date_ts)) &
                        ((budget_active['end_month'].isna()) | (budget_active['end_month'] >= selected_date_ts))
                    ]

                    if not budget_active.empty:
                        # Calculate the effective monthly amount for each budget line using existing helper
                        budget_active['Monthly_Amount'] = budget_active.apply(
                            lambda row: calculate_monthly_payment(row['amount'], row['frequency']), axis=1
                        )
                        category_budgets = budget_active.groupby('category')['Monthly_Amount'].sum().reset_index()
                        category_budgets.rename(columns={'category': 'Category', 'Monthly_Amount': 'Budget'}, inplace=True)

                # Merge budgets and expenses (union of categories)
                combined = pd.merge(category_budgets, category_expenses, on='Category', how='outer')
                combined['Budget'] = combined['Budget'].fillna(0.0)
                combined['Expenses'] = combined['Expenses'].fillna(0.0)
                combined['Variance'] = combined['Budget'] - combined['Expenses']  # Positive = Under budget

                # Sort categories by highest Expenses (fallback to Budget if equal)
                combined.sort_values(['Expenses', 'Budget'], ascending=[False, False], inplace=True)

                # Build grouped bar chart Budget vs Expenses
                fig_bar = go.Figure()
                fig_bar.add_trace(go.Bar(
                    x=combined['Category'],
                    y=combined['Budget'],
                    name='Budget',
                    marker_color='#1f77b4',
                    hovertemplate='<b>%{x}</b><br>Budget: $%{y:.2f}<extra></extra>'
                ))
                fig_bar.add_trace(go.Bar(
                    x=combined['Category'],
                    y=combined['Expenses'],
                    name='Expenses',
                    marker_color='#d62728',
                    hovertemplate='<b>%{x}</b><br>Expenses: $%{y:.2f}<extra></extra>'
                ))

                # Add variance annotations (optional small text above bars)
                annotations = []
                for idx, row in combined.iterrows():
                    variance_text = f"Δ ${(row['Variance']):.0f}" if row['Variance'] != 0 else ""
                    if variance_text:
                        annotations.append(dict(
                            x=row['Category'],
                            y=max(row['Budget'], row['Expenses']) * 1.02,
                            text=variance_text,
                            showarrow=False,
                            font=dict(size=20, color='#ff7f0e')
                        ))

                fig_bar.update_layout(
                    title=f'Budget vs Actual Expenses by Category - {calendar.month_name[selected_month]} {selected_year}',
                    xaxis_title='Category',
                    yaxis_title='Amount ($)',
                    barmode='group',
                    xaxis_tickangle=-45,
                    plot_bgcolor='rgba(0,0,0,0)',
                    legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='center', x=0.5),
                    annotations=annotations,
                    margin=dict(t=80)
                )

                # Add variance hover info via customdata
                fig_bar.update_traces(
                    selector=dict(name='Expenses'),
                    hovertemplate='<b>%{x}</b><br>Expenses: $%{y:.2f}<br>' +
                                  'Budget: $%{customdata[0]:.2f}<br>Variance: $%{customdata[1]:.2f}<extra></extra>',
                    customdata=np.stack((combined['Budget'], combined['Variance']), axis=-1)
                )
                fig_bar.update_traces(
                    selector=dict(name='Budget'),
                    hovertemplate='<b>%{x}</b><br>Budget: $%{y:.2f}<br>' +
                                  'Expenses: $%{customdata[0]:.2f}<br>Variance: $%{customdata[1]:.2f}<extra></extra>',
                    customdata=np.stack((combined['Expenses'], combined['Variance']), axis=-1)
                )

                st.plotly_chart(fig_bar, width="stretch")
                st.caption('Variance = Budget - Expenses (positive means under budget)')
                # ------------------------------------------------------------------------------
            else:
                st.info(f"No expense data available for {calendar.month_name[selected_month]} {selected_year}")
        else:
            st.info("No expense data available for analysis")

    with tab3:
        st.header("Monthly Expense Summary")

        # Date range filter
        min_date = expenses_only['Date'].min()
        max_date = expenses_only['Date'].max()

        col1, col2 = st.columns(2)
        with col1:
            start_date = st.date_input("Start Date", min_date)
        with col2:
            end_date = st.date_input("End Date", max_date)

        # Convert to datetime for comparison
        start_date = pd.to_datetime(start_date)
        end_date = pd.to_datetime(end_date)

        # Filter data based on selected date range
        filtered_data = expenses_only[
            (expenses_only['Date'] >= start_date) &
            (expenses_only['Date'] <= end_date)
        ]

        # Group by month and enhanced category
        filtered_data['Month'] = filtered_data['Date'].dt.to_period('M')
        monthly_category_expenses = filtered_data.groupby(['Month', 'Enhanced_Category'])['Amount'].sum().reset_index()
        monthly_category_expenses['Month'] = monthly_category_expenses['Month'].astype(str)

        # Create a pivot table for visualization
        pivot_data = monthly_category_expenses.pivot(index='Month', columns='Enhanced_Category', values='Amount').fillna(0)

        # Plot the data using Plotly
        fig = px.bar(
            monthly_category_expenses,
            x='Month',
            y='Amount',
            color='Enhanced_Category',
            title='Monthly Expenses by Category',
            barmode='stack',
            height=500
        )

        # Customize the layout
        fig.update_layout(
            xaxis_title='Month',
            yaxis_title='Amount ($)',
            legend_title='Category',
            plot_bgcolor='rgba(0,0,0,0)'
        )

        st.plotly_chart(fig, width="stretch")

        # Summary statistics
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Expenses", f"${filtered_data['Amount'].sum():.2f}")
        with col2:
            st.metric("Average Monthly Expense", f"${filtered_data.groupby('Month')['Amount'].sum().mean():.2f}")
        with col3:
            st.metric("Number of Transactions", f"{len(filtered_data)}")

    with tab4:
        st.header("Expense by Category")

        # Time period selection options
        time_filter_option = st.radio(
            "Select Time Filter Type",
            ["Preset Periods", "Custom Date Range", "Specific Month/Year"],
            key="tab4_time_filter_option"
        )

        # Filter based on selected time filter option
        today = pd.to_datetime(datetime.now())

        if time_filter_option == "Preset Periods":
            # Original preset time periods
            time_period = st.selectbox(
                "Select Time Period",
                ["All Time", "Last 30 Days", "Last 3 Months", "Last 6 Months", "Last Year"],
                key="tab4_time_period_select"
            )

            # Apply preset filters
            if time_period == "Last 30 Days":
                category_data = expenses_only[expenses_only['Date'] >= (today - pd.Timedelta(days=30))]
            elif time_period == "Last 3 Months":
                category_data = expenses_only[expenses_only['Date'] >= (today - pd.Timedelta(days=90))]
            elif time_period == "Last 6 Months":
                category_data = expenses_only[expenses_only['Date'] >= (today - pd.Timedelta(days=180))]
            elif time_period == "Last Year":
                category_data = expenses_only[expenses_only['Date'] >= (today - pd.Timedelta(days=365))]
            else:
                category_data = expenses_only

            filter_description = time_period

        elif time_filter_option == "Custom Date Range":
            # Custom date range selection
            col1, col2 = st.columns(2)
            with col1:
                custom_start_date = st.date_input(
                    "Start Date",
                    value=pd.to_datetime(today - pd.Timedelta(days=30)).date(),
                    min_value=expenses_only['Date'].min().date(),
                    max_value=today.date(),
                    key="tab4_custom_start_date"
                )
            with col2:
                custom_end_date = st.date_input(
                    "End Date",
                    value=today.date(),
                    min_value=expenses_only['Date'].min().date(),
                    max_value=today.date(),
                    key="tab4_custom_end_date"
                )

            # Convert to datetime for filtering
            custom_start = pd.to_datetime(custom_start_date)
            custom_end = pd.to_datetime(custom_end_date)

            # Apply custom date range filter
            category_data = expenses_only[
                (expenses_only['Date'] >= custom_start) &
                (expenses_only['Date'] <= custom_end)
            ]

            filter_description = f"{custom_start_date.strftime('%b %d, %Y')} - {custom_end_date.strftime('%b %d, %Y')}"

        else:  # Specific Month/Year
            # Get available months and years from the data
            expenses_only['Year'] = expenses_only['Date'].dt.year
            expenses_only['Month'] = expenses_only['Date'].dt.month

            available_years = sorted(expenses_only['Year'].unique())

            # Year and month selection
            col1, col2 = st.columns(2)
            with col1:
                selected_year = st.selectbox("Select Year", options=available_years, index=len(available_years)-1, key="tab4_selected_year")

            # Filter months available for the selected year
            available_months = sorted(expenses_only[expenses_only['Year'] == selected_year]['Month'].unique())

            with col2:
                selected_month = st.selectbox(
                    "Select Month",
                    options=available_months,
                    format_func=lambda x: calendar.month_name[x],
                    index=min(len(available_months)-1, max(0, datetime.now().month-1) if selected_year == datetime.now().year else 0),
                    key="tab4_selected_month"
                )

            # Apply month/year filter
            category_data = expenses_only[
                (expenses_only['Year'] == selected_year) &
                (expenses_only['Month'] == selected_month)
            ]

            filter_description = f"{calendar.month_name[selected_month]} {selected_year}"

        # Group by category group
        if len(category_data) > 0:
            # View selector for category breakdown
            view_type = st.radio(
                "Select View",
                ["Categories Only", "Categories with Subcategories"],
                horizontal=True,
                key="tab4_view_type"
            )

            if view_type == "Categories Only":
                # Group by main category
                category_summary = category_data.groupby('Enhanced_Category')['Amount'].sum().sort_values(ascending=False).reset_index()

                col1, col2 = st.columns([3, 2])

                with col1:
                    # Pie chart for category breakdown
                    fig_pie = px.pie(
                        category_summary,
                        values='Amount',
                        names='Enhanced_Category',
                        title=f'Expense Distribution by Category ({filter_description})',
                        hole=0.4
                    )
                    fig_pie.update_traces(textposition='inside', textinfo='percent+label')
                    st.plotly_chart(fig_pie, width="stretch")

                with col2:
                    # Table showing category totals
                    st.subheader("Category Totals")
                    category_summary['Percentage'] = (category_summary['Amount'] / category_summary['Amount'].sum() * 100)
                    category_summary_display = category_summary.copy()
                    category_summary_display['Amount'] = category_summary_display['Amount'].map('${:,.2f}'.format)
                    category_summary_display['Percentage'] = category_summary_display['Percentage'].map('{:.1f}%'.format)
                    st.table(category_summary_display)

                    # Total for the period
                    st.metric("Total Expenses", f"${category_data['Amount'].sum():.2f}")
                    st.metric("Number of Transactions", f"{len(category_data)}")
            else:
                # Group by main category and subcategory
                subcategory_summary = category_data.groupby(['Enhanced_Category', 'Sub_Category'])['Amount'].sum().reset_index()

                # Create a combined name for the display
                subcategory_summary['Category_SubCategory'] = subcategory_summary['Enhanced_Category'] + ' > ' + subcategory_summary['Sub_Category']
                subcategory_summary = subcategory_summary.sort_values('Amount', ascending=False)

                # Main visualization
                fig_sunburst = px.sunburst(
                    subcategory_summary,
                    path=['Enhanced_Category', 'Sub_Category'],
                    values='Amount',
                    title=f'Expense Distribution by Category and Subcategory ({filter_description})',
                    height=600
                )

                fig_sunburst.update_layout(margin=dict(t=30, b=0, l=0, r=0))
                st.plotly_chart(fig_sunburst, width="stretch")

                # Table with details
                st.subheader("Category and Subcategory Details")

                # Calculate total amount and percentages
                total_amount = subcategory_summary['Amount'].sum()
                subcategory_summary['Percentage'] = subcategory_summary['Amount'] / total_amount * 100

                # Format for display
                display_df = subcategory_summary.copy()
                display_df['Amount'] = display_df['Amount'].map('${:,.2f}'.format)
                display_df['Percentage'] = display_df['Percentage'].map('{:.1f}%'.format)

                # Show the table
                st.dataframe(
                    display_df[['Enhanced_Category', 'Sub_Category', 'Amount', 'Percentage']],
                    width="stretch",
                    hide_index=True
                )

                # Total for the period
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Total Expenses", f"${category_data['Amount'].sum():.2f}")
                with col2:
                    st.metric("Number of Transactions", f"{len(category_data)}")

            # Top merchants by category
            st.subheader("Top Merchants by Selected Category")
            selected_category = st.selectbox("Select Category", category_data['Enhanced_Category'].unique())

            # Show sub-categories if available for this category
            selected_data = category_data[category_data['Enhanced_Category'] == selected_category]
            subcats = selected_data['Sub_Category'].unique()

            if len(subcats) > 1:  # Only show if there are multiple subcategories
                selected_subcat = st.selectbox(
                    "Select Subcategory",
                    options=['All Subcategories'] + list(subcats)
                )

                if selected_subcat != 'All Subcategories':
                    selected_data = selected_data[selected_data['Sub_Category'] == selected_subcat]

            # Group by description
            top_merchants = selected_data.groupby('Description')['Amount'].sum().sort_values(ascending=False).head(10).reset_index()

            fig_merchants = px.bar(
                top_merchants,
                x='Amount',
                y='Description',
                orientation='h',
                title=f'Top 10 Merchants in {selected_category}',
                height=500
            )

            fig_merchants.update_layout(yaxis={'categoryorder':'total ascending'})
            st.plotly_chart(fig_merchants, width="stretch")
        else:
            st.info("No transactions found for the selected time period.")

    with tab5:
        st.header("Spending Trends")

        # Spending over time
        expenses_only['Month'] = expenses_only['Date'].dt.to_period('M')
        monthly_expenses = expenses_only.groupby('Month')['Amount'].sum().reset_index()
        monthly_expenses['Month'] = monthly_expenses['Month'].astype(str)

        # Line chart of monthly spending
        fig_trend = px.line(
            monthly_expenses,
            x='Month',
            y='Amount',
            markers=True,
            title='Monthly Spending Trend',
            height=400
        )

        fig_trend.update_layout(
            xaxis_title='Month',
            yaxis_title='Total Expenses ($)',
            plot_bgcolor='rgba(0,0,0,0)'
        )

        st.plotly_chart(fig_trend, width="stretch")

        # Year-over-year comparison if enough data is available
        expenses_only['Year'] = expenses_only['Date'].dt.year
        expenses_only['Month_Num'] = expenses_only['Date'].dt.month

        # Check if we have data for multiple years
        years = expenses_only['Year'].unique()
        if len(years) > 1:
            st.subheader("Year-over-Year Comparison")

            yearly_monthly_expenses = expenses_only.groupby(['Year', 'Month_Num'])['Amount'].sum().reset_index()
            yearly_monthly_expenses['Month_Name'] = yearly_monthly_expenses['Month_Num'].apply(lambda x: calendar.month_abbr[x])

            fig_yoy = px.line(
                yearly_monthly_expenses,
                x='Month_Num',
                y='Amount',
                color='Year',
                markers=True,
                labels={'Month_Num': 'Month', 'Amount': 'Expenses ($)'},
                title='Year-over-Year Monthly Expenses',
                height=400
            )

            fig_yoy.update_layout(
                xaxis=dict(
                    tickmode='array',
                    tickvals=list(range(1, 13)),
                    ticktext=[calendar.month_abbr[i] for i in range(1, 13)]
                ),
                plot_bgcolor='rgba(0,0,0,0)'
            )

            st.plotly_chart(fig_yoy, width="stretch")

        # Day of week analysis
        st.subheader("Spending by Day of Week")
        expenses_only['Day_of_Week'] = expenses_only['Date'].dt.day_name()

        # Order days properly
        day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        dow_expenses = expenses_only.groupby('Day_of_Week')['Amount'].sum().reindex(day_order).reset_index()

        fig_dow = px.bar(
            dow_expenses,
            x='Day_of_Week',
            y='Amount',
            title='Total Spending by Day of Week',
            height=400,
            color='Day_of_Week'
        )

        st.plotly_chart(fig_dow, width="stretch")

    with tab6:
        st.header("Category Comparison")

        # Add description of this tab's purpose
        st.markdown("""
        This tab helps you understand month-by-month category changes and identifies what's causing increases in your spending.
        Select categories and months to analyze spending patterns and get insights on significant changes.
        """)

        # Month selection
        expenses_only['Month'] = expenses_only['Date'].dt.to_period('M')
        all_months = sorted(expenses_only['Month'].unique())

        if len(all_months) >= 2:
            # Convert to strings for display
            month_strings = [str(m) for m in all_months]

            col1, col2 = st.columns(2)
            with col1:
                compare_month1 = st.selectbox(
                    "Select First Month",
                    options=month_strings,
                    index=len(month_strings)-2  # Default to second-to-last month
                )
            with col2:
                compare_month2 = st.selectbox(
                    "Select Second Month",
                    options=month_strings,
                    index=len(month_strings)-1  # Default to most recent month
                )

            # Category selection (multi-select or show all)
            show_all_categories = st.checkbox("Show All Categories", value=True)

            if not show_all_categories:
                compare_categories = st.multiselect(
                    "Select Categories to Compare",
                    options=expenses_only['Enhanced_Category'].unique(),
                    default=expenses_only['Enhanced_Category'].unique()[:3]  # Default to first three categories
                )
            else:
                compare_categories = expenses_only['Enhanced_Category'].unique()

            # Filter data for the selected months
            month1_data = expenses_only[expenses_only['Month'].astype(str) == compare_month1]
            month2_data = expenses_only[expenses_only['Month'].astype(str) == compare_month2]

            # Group by category
            month1_by_category = month1_data[month1_data['Enhanced_Category'].isin(compare_categories)].groupby('Enhanced_Category')['Amount'].sum()
            month2_by_category = month2_data[month2_data['Enhanced_Category'].isin(compare_categories)].groupby('Enhanced_Category')['Amount'].sum()

            # Combine into a DataFrame for comparison
            comparison_df = pd.DataFrame({
                compare_month1: month1_by_category,
                compare_month2: month2_by_category
            }).fillna(0)

            # Calculate the difference and percentage change
            comparison_df['Difference'] = comparison_df[compare_month2] - comparison_df[compare_month1]
            comparison_df['% Change'] = ((comparison_df[compare_month2] - comparison_df[compare_month1]) / comparison_df[compare_month1] * 100).replace([np.inf, -np.inf], np.nan).fillna(0)

            # Sort by absolute difference for better visualization
            comparison_df = comparison_df.sort_values('Difference', key=abs, ascending=False)

            # Display the comparison table
            st.subheader(f"Category Comparison: {compare_month1} vs {compare_month2}")

            # Format for display
            display_df = comparison_df.copy()
            display_df[compare_month1] = display_df[compare_month1].map('${:,.2f}'.format)
            display_df[compare_month2] = display_df[compare_month2].map('${:,.2f}'.format)
            display_df['Difference'] = display_df['Difference'].map('${:,.2f}'.format)
            display_df['% Change'] = display_df['% Change'].map('{:+.1f}%'.format)

            st.dataframe(display_df, width="stretch")

            # Prepare data for visualization with color coding
            plot_data = comparison_df.reset_index()
            # Add a color column to explicitly set colors based on difference
            plot_data['Color'] = plot_data['Difference'].apply(lambda x: '#FF9B99' if x > 0 else '#96D6B0')

            # Visualize the comparison with color-coded bars
            fig_bar_compare = px.bar(
                plot_data,
                x='Enhanced_Category',
                y='Difference',
                title=f'Change in Spending by Category ({compare_month1} to {compare_month2})',
                color='Color',  # Use the color column for coloring
                color_discrete_map="identity",  # Use the exact colors provided
                height=400,
                labels={'Difference': 'Change in Amount ($)', 'Enhanced_Category': 'Category'}
            )

            # Improve the appearance by hiding the color legend which is redundant
            fig_bar_compare.update_layout(
                showlegend=False,
                plot_bgcolor='rgba(0,0,0,0)'
            )

            st.plotly_chart(fig_bar_compare, width="stretch")

            # Significant changes analysis
            st.subheader("What Caused The Changes?")

            # Find categories with significant changes
            significant_increases = comparison_df[comparison_df['Difference'] > 0].sort_values('Difference', ascending=False)
            significant_decreases = comparison_df[comparison_df['Difference'] < 0].sort_values('Difference', ascending=True)

            # Show insights for top increases
            if not significant_increases.empty:
                st.markdown("### 📈 Notable Spending Increases")

                for category, row in significant_increases.head(3).iterrows():
                    st.markdown(f"#### {category}: ${row['Difference']:.2f} increase ({row['% Change']:.1f}%)")

                    # Get transactions for this category in the two months
                    category_month2 = month2_data[month2_data['Enhanced_Category'] == category].sort_values('Amount', ascending=False)
                    category_month1 = month1_data[month1_data['Enhanced_Category'] == category].sort_values('Amount', ascending=False)

                    # Find new merchants that weren't in the previous month
                    month1_merchants = set(category_month1['Description'].str.lower())
                    month2_merchants = set(category_month2['Description'].str.lower())
                    new_merchants = month2_merchants - month1_merchants

                    # Find merchants with increased spending
                    common_merchants = month1_merchants.intersection(month2_merchants)

                    # Group by merchant and compare
                    if len(common_merchants) > 0:
                        m1_by_merchant = category_month1.groupby('Description')['Amount'].sum()
                        m2_by_merchant = category_month2.groupby('Description')['Amount'].sum()

                        # Combine and calculate differences
                        merchant_comparison = pd.DataFrame({
                            'Month1': m1_by_merchant,
                            'Month2': m2_by_merchant
                        }).fillna(0)
                        merchant_comparison['Difference'] = merchant_comparison['Month2'] - merchant_comparison['Month1']
                        merchant_comparison = merchant_comparison.sort_values('Difference', ascending=False)

                        # Show top merchants with increased spending
                        increased_merchants = merchant_comparison[merchant_comparison['Difference'] > 0]
                        if not increased_merchants.empty:
                            st.markdown("**Merchants with increased spending:**")
                            for merchant, values in increased_merchants.head(3).iterrows():
                                st.markdown(f"- **{merchant}**: ${values['Month1']:.2f} → ${values['Month2']:.2f} " +
                                          f"(+${values['Difference']:.2f})")

                    # Show new merchants
                    if new_merchants:
                        st.markdown("**New spending at:**")
                        new_merchants_df = category_month2[category_month2['Description'].str.lower().isin(new_merchants)]
                        new_merchants_grouped = new_merchants_df.groupby('Description')['Amount'].sum().sort_values(ascending=False)

                        for merchant, amount in new_merchants_grouped.head(3).items():
                            st.markdown(f"- **{merchant}**: ${amount:.2f}")

                    # Show transaction frequency
                    m1_count = len(category_month1)
                    m2_count = len(category_month2)
                    st.markdown(f"**Transaction frequency**: {m1_count} → {m2_count} transactions")

            # Show insights for top decreases
            if not significant_decreases.empty:
                st.markdown("### 📉 Notable Spending Decreases")

                for category, row in significant_decreases.head(3).iterrows():
                    st.markdown(f"#### {category}: ${-row['Difference']:.2f} decrease ({row['% Change']:.1f}%)")

                    # Get transactions for this category in the two months
                    category_month2 = month2_data[month2_data['Enhanced_Category'] == category].sort_values('Amount', ascending=False)
                    category_month1 = month1_data[month1_data['Enhanced_Category'] == category].sort_values('Amount', ascending=False)

                    # Find merchants that disappeared
                    month1_merchants = set(category_month1['Description'].str.lower())
                    month2_merchants = set(category_month2['Description'].str.lower())
                    disappeared_merchants = month1_merchants - month2_merchants

                    # Find merchants with decreased spending
                    common_merchants = month1_merchants.intersection(month2_merchants)

                    # Group by merchant and compare
                    if len(common_merchants) > 0:
                        m1_by_merchant = category_month1.groupby('Description')['Amount'].sum()
                        m2_by_merchant = category_month2.groupby('Description')['Amount'].sum()

                        # Combine and calculate differences
                        merchant_comparison = pd.DataFrame({
                            'Month1': m1_by_merchant,
                            'Month2': m2_by_merchant
                        }).fillna(0)
                        merchant_comparison['Difference'] = merchant_comparison['Month2'] - merchant_comparison['Month1']
                        merchant_comparison = merchant_comparison.sort_values('Difference', ascending=True)

                        # Show top merchants with decreased spending
                        decreased_merchants = merchant_comparison[merchant_comparison['Difference'] < 0]
                        if not decreased_merchants.empty:
                            st.markdown("**Merchants with decreased spending:**")
                            for merchant, values in decreased_merchants.head(3).iterrows():
                                st.markdown(f"- **{merchant}**: ${values['Month1']:.2f} → ${values['Month2']:.2f} " +
                                          f"(${values['Difference']:.2f})")

                    # Show disappeared merchants
                    if disappeared_merchants:
                        st.markdown("**No longer spending at:**")
                        disappeared_merchants_df = category_month1[category_month1['Description'].str.lower().isin(disappeared_merchants)]
                        disappeared_merchants_grouped = disappeared_merchants_df.groupby('Description')['Amount'].sum().sort_values(ascending=False)

                        for merchant, amount in disappeared_merchants_grouped.head(3).items():
                            st.markdown(f"- **{merchant}**: ${amount:.2f} in {compare_month1}")

                    # Show transaction frequency
                    m1_count = len(category_month1)
                    m2_count = len(category_month2)
                    st.markdown(f"**Transaction frequency**: {m1_count} → {m2_count} transactions")

            # Monthly category trends
            st.subheader("Category Spending Trends")

            # Allow selecting a specific category to see its trend
            selected_trend_category = st.selectbox(
                "Select a Category to View Trend",
                options=compare_categories
            )

            # Create a monthly trend for the selected category
            category_trend_data = expenses_only[expenses_only['Enhanced_Category'] == selected_trend_category]
            monthly_category_trend = category_trend_data.groupby('Month')['Amount'].sum().reset_index()
            monthly_category_trend['Month'] = monthly_category_trend['Month'].astype(str)

            fig_trend = px.line(
                monthly_category_trend,
                x='Month',
                y='Amount',
                markers=True,
                title=f'Monthly Spending Trend: {selected_trend_category}',
                height=400
            )

            fig_trend.update_layout(
                xaxis_title='Month',
                yaxis_title='Amount ($)',
                plot_bgcolor='rgba(0,0,0,0)'
            )

            st.plotly_chart(fig_trend, width="stretch")

        else:
            st.info("You need at least two months of transaction data for comparison. Please add more transaction data.")
    with tab7:
        tab7a, tab7b, tab7c = st.tabs([
            "Transaction Details",
            "Category Management",
            "Transactions Files Upload"
        ])

        with tab7a:
            st.header("Transaction Details")

            # Filters for the transaction table
            col1, col2, col3 = st.columns(3)

            with col1:
                filter_bank = st.multiselect(
                    "Filter by Bank",
                    options=enhanced_transactions['Bank'].unique(),
                    default=enhanced_transactions['Bank'].unique()
                )

            with col2:
                filter_category = st.multiselect(
                    "Filter by Category",
                    options=enhanced_transactions['Enhanced_Category'].unique(),
                    default=enhanced_transactions['Enhanced_Category'].unique()
                )

            with col3:
                filter_amount = st.slider(
                    "Amount Range",
                    min_value=float(enhanced_transactions['Amount'].min()),
                    max_value=float(enhanced_transactions['Amount'].max()),
                    value=(float(enhanced_transactions['Amount'].min()), float(enhanced_transactions['Amount'].max()))
                )

            # Apply filters
            filtered_transactions = enhanced_transactions[
                (enhanced_transactions['Bank'].isin(filter_bank)) &
                (enhanced_transactions['Enhanced_Category'].isin(filter_category)) &
                (enhanced_transactions['Amount'] >= filter_amount[0]) &
                (enhanced_transactions['Amount'] <= filter_amount[1])
            ]

            # Search field
            search_term = st.text_input("Search Transactions", "")
            if search_term:
                filtered_transactions = filtered_transactions[
                    filtered_transactions['Description'].str.contains(search_term, case=False) |
                    filtered_transactions['Category'].str.contains(search_term, case=False)
                ]

            # Display the filtered transactions
            st.dataframe(
                filtered_transactions[['Date', 'Description', 'Category', 'Enhanced_Category', 'Sub_Category', 'Amount', 'Bank']],
                width="stretch",
                hide_index=True
            )

            # Export functionality
            if not filtered_transactions.empty:
                csv = filtered_transactions.to_csv(index=False)
                st.download_button(
                    label="Download Filtered Transactions as CSV",
                    data=csv,
                    file_name="filtered_transactions.csv",
                    mime="text/csv",
                )

            st.subheader("Last Transaction by Bank")
            st.dataframe(
                filtered_transactions.sort_values('Date', ascending=False).groupby('Bank', as_index=False).head(1)[['Date', 'Description', 'Category', 'Enhanced_Category', 'Sub_Category', 'Amount', 'Bank']]
            )


        with tab7b:
            st.header("Category Management")

            st.markdown("""
            This tab allows you to manage how transactions are categorized, including:
            - Creating pattern-based rules for automatic categorization
            - Managing your transaction categories and subcategories
            - Viewing which rules are applied to your transactions
            """)

            # Show tabs for different management functions
            cat_tab1, cat_tab2, cat_tab3 = st.tabs([
                "Vendor Rules",
                "Manual Categories",
                "Test Categorization"
            ])

            with cat_tab1:
                st.subheader("Vendor Pattern Rules")
                st.markdown("""
                These rules automatically categorize transactions based on patterns in the description.
                For example, all transactions containing "LYFT" can be categorized as Transportation > Rideshare.
                """)

                # Load existing rules
                vendor_rules = load_vendor_rules()

                # Display existing rules
                if not vendor_rules.empty:
                    st.dataframe(
                        vendor_rules,
                        width="stretch",
                        hide_index=True
                    )

                # Form to add new rule
                st.subheader("Add New Vendor Rule")

                with st.form("add_vendor_rule"):
                    pattern = st.text_input("Vendor Pattern (e.g., LYFT)", "")
                    cat_col1, cat_col2 = st.columns(2)

                    with cat_col1:
                        category = st.text_input("Category", "")

                    with cat_col2:
                        subcategory = st.text_input("Subcategory", "")

                    submitted = st.form_submit_button("Add Rule")

                    if submitted and pattern and category:
                        # Create new rule dataframe
                        new_rule = pd.DataFrame({
                            'vendor_pattern': [pattern],
                            'category': [category],
                            'subcategory': [subcategory if subcategory else 'General']
                        })

                        # Combine with existing rules
                        if vendor_rules.empty:
                            updated_rules = new_rule
                        else:
                            # Check for duplicates
                            if pattern.upper() in vendor_rules['vendor_pattern'].str.upper().values:
                                st.error(f"A rule for '{pattern}' already exists!")
                            else:
                                updated_rules = pd.concat([vendor_rules, new_rule], ignore_index=True)

                        # Save updated rules
                        try:
                            # Convert dataframe to CSV string for S3 storage
                            csv_content = updated_rules.to_csv(index=False)

                            # Save to S3 in shared core_app_data folder
                            from s3_utils import write_file_to_s3
                            write_file_to_s3("shared", "core_app_data/vendor_rules.csv", csv_content)

                            # Also update local file for fallback
                            rules_file = os.path.join('core_app_data', 'vendor_rules.csv')
                            if os.path.exists(os.path.dirname(rules_file)):  # Make sure directory exists
                                updated_rules.to_csv(rules_file, index=False)

                            # Reprocess existing aggregated transactions with the new rules and write back to S3
                            try:
                                # Load existing aggregated transactions
                                existing_df = load_csv_from_s3(st.session_state.username, "user_transactions_data", "all_processed_transactions.csv")
                                if existing_df is not None and not existing_df.empty:
                                    # Ensure expected columns and types
                                    columns_to_keep = ['Date', 'Description', 'Category', 'Amount', 'Bank', 'Is_Return']
                                    for col in columns_to_keep:
                                        if col not in existing_df.columns:
                                            existing_df[col] = None if col not in ['Amount', 'Is_Return'] else (0 if col == 'Amount' else False)
                                    # Normalize types
                                    existing_df['Date'] = pd.to_datetime(existing_df['Date'], errors='coerce')
                                    existing_df['Amount'] = pd.to_numeric(existing_df['Amount'], errors='coerce')
                                    existing_df['Is_Return'] = existing_df['Is_Return'].fillna(False).astype(bool)

                                    # Apply categorization pipeline to include new vendor rules
                                    categorized = enhanced_categorize_transactions(existing_df)

                                    # Persist back to S3 under the same aggregated file name
                                    # Keep original base columns plus enhanced fields for downstream usage
                                    output_df = categorized.copy()
                                    # For consistency, write Date as date without time
                                    output_df['Date'] = pd.to_datetime(output_df['Date'], errors='coerce').dt.date
                                    from s3_utils import write_file_to_s3

                                    csv_out = output_df.to_csv(index=False)
                                    write_file_to_s3(st.session_state.username, 'all_processed_transactions.csv', csv_out)
                                else:
                                    # Nothing to reprocess
                                    pass
                            except Exception as re_err:
                                st.warning(f"Vendor rule saved, but reprocessing transactions failed: {re_err}")

                            st.success(f"Added rule for '{pattern}'")
                            st.rerun()  # Refresh to show the new rule
                        except Exception as e:
                            st.error(f"Error saving rule: {e}")

                # Feature to find common patterns in uncategorized transactions
                st.subheader("Find Common Patterns in Uncategorized Transactions")

                if st.button("Analyze Transactions for Common Vendors"):
                    # Get transactions that don't have custom categories
                    uncategorized = enhanced_transactions[
                        enhanced_transactions['New_Category'].isna()
                    ]

                    if not uncategorized.empty:
                        # Extract vendor names from descriptions using common patterns
                        vendors = []
                        for desc in uncategorized['Description']:
                            # Try to extract vendor name - usually the first word or first few characters
                            parts = re.split(r'[^A-Za-z0-9]', desc)
                            parts = [p for p in parts if p]  # Remove empty strings
                            if parts:
                                vendors.append(parts[0])

                        # Count vendors
                        vendor_counts = pd.Series(vendors).value_counts()
                        top_vendors = vendor_counts.head(10)

                        # Show top uncategorized vendors
                        st.write("Top 10 vendors without specific rules:")

                        for vendor, count in top_vendors.items():
                            st.write(f"- **{vendor}**: {count} transactions")

                        st.info("You can create rules for these vendors to automatically categorize similar transactions.")
                    else:
                        st.info("All transactions have been categorized!")

            with cat_tab2:
                st.subheader("Manual Category Assignments")
                st.markdown("""
                These are exact matches for specific transaction descriptions.
                They override any pattern-based rules.
                """)

                # Load existing manual categories
                manual_categories = load_category_mapping()

                if not manual_categories.empty:
                    # Display table with manual mappings
                    st.dataframe(
                        manual_categories,
                        width="stretch",
                        hide_index=True
                    )

                # Form to add new manual mapping
                st.subheader("Add New Manual Mapping")

                # First get a list of unique descriptions for selection
                all_descriptions = sorted(enhanced_transactions['Description'].unique())

                with st.form("add_manual_category"):
                    selected_desc = st.selectbox("Select transaction description:", all_descriptions)
                    cat_col1, cat_col2 = st.columns(2)

                    with cat_col1:
                        manual_category = st.text_input("Category:", "")

                    with cat_col2:
                        manual_subcategory = st.text_input("Subcategory:", "")

                    manual_submitted = st.form_submit_button("Add Manual Mapping")

                    if manual_submitted and selected_desc and manual_category:
                        # Create new mapping dataframe
                        new_mapping = pd.DataFrame({
                            'Description': [selected_desc],
                            'Category': [''], # Original category from bank (leave blank)
                            'Changed_Sub-Category': [manual_subcategory if manual_subcategory else "General"],
                            'Changed_Category': [manual_category]
                        })

                        # Combine with existing mappings
                        if manual_categories.empty:
                            updated_mappings = new_mapping
                        else:
                            # Check for duplicates
                            if selected_desc in manual_categories['Description'].values:
                                st.error(f"A mapping for '{selected_desc}' already exists!")
                            else:
                                updated_mappings = pd.concat([manual_categories, new_mapping], ignore_index=True)

                        # Save updated mappings
                        try:
                            # Save to S3 under user's namespace
                            from s3_utils import write_file_to_s3 as write_to_s3
                            csv_content = updated_mappings.to_csv(index=False)
                            write_to_s3(st.session_state.username, 'Spend_categories.csv', csv_content)

                            # Also update local file for fallback
                            categories_file = os.path.join('user_transactions_data', 'Spend_categories.csv')
                            if os.path.exists(os.path.dirname(categories_file)):
                                updated_mappings.to_csv(categories_file, index=False)

                            # Reprocess existing aggregated transactions with the new manual mappings
                            try:
                                existing_df = load_csv_from_s3(st.session_state.username, "user_transactions_data", "all_processed_transactions.csv")
                                if existing_df is not None and not existing_df.empty:
                                    # Ensure required columns
                                    columns_to_keep = ['Date', 'Description', 'Category', 'Amount', 'Bank', 'Is_Return']
                                    for col in columns_to_keep:
                                        if col not in existing_df.columns:
                                            existing_df[col] = None if col not in ['Amount', 'Is_Return'] else (0 if col == 'Amount' else False)
                                    # Normalize types
                                    existing_df['Date'] = pd.to_datetime(existing_df['Date'], errors='coerce')
                                    existing_df['Amount'] = pd.to_numeric(existing_df['Amount'], errors='coerce')
                                    existing_df['Is_Return'] = existing_df['Is_Return'].fillna(False).astype(bool)

                                    # Apply enhanced categorization to reflect manual mappings
                                    categorized = enhanced_categorize_transactions(existing_df)

                                    # Persist back to S3 (date normalized)
                                    output_df = categorized.copy()
                                    output_df['Date'] = pd.to_datetime(output_df['Date'], errors='coerce').dt.date
                                    csv_out = output_df.to_csv(index=False)
                                    write_to_s3(st.session_state.username, 'all_processed_transactions.csv', csv_out)
                                else:
                                    # Nothing to reprocess
                                    pass
                            except Exception as re_err:
                                st.warning(f"Manual mapping saved, but reprocessing transactions failed: {re_err}")

                            st.success(f"Added mapping for '{selected_desc}'")
                            st.rerun()  # Refresh to show the new mapping
                        except Exception as e:
                            st.error(f"Error saving mapping: {e}")

        with cat_tab3:
            st.subheader("Test Categorization")
            st.markdown("""
            This tool helps you test how a transaction would be categorized based on your current rules.
            Enter a transaction description to see which category and subcategory would be assigned.
            """)

            test_desc = st.text_input("Enter a transaction description:", "LYFT *1 RIDE 03-25")

            if st.button("Test Categorization") and test_desc:
                # Create a test dataframe with the single description
                test_df = pd.DataFrame({
                    'Description': [test_desc],
                    'Category': ['Uncategorized'],
                    'Amount': [10.0],
                    'Date': [datetime.now()],
                    'Bank': ['Test'],
                    'Is_Return': [False]
                })

                # Apply our categorization logic
                categorized_test = categorize_transactions(test_df)
                vendor_categorized = apply_vendor_rules(categorized_test)
                final_test = apply_manual_categories(vendor_categorized)

                # Display results
                st.subheader("Results")

                col1, col2, col3 = st.columns(3)

                with col1:
                    st.metric("Original Category", categorized_test['Category Group'].iloc[0])

                with col2:
                    if final_test['New_Category'].iloc[0]:
                        st.metric("Enhanced Category", final_test['New_Category'].iloc[0])
                    else:
                        st.metric("Enhanced Category", "(No rule match)")

                with col3:
                    if final_test['Sub_Category'].iloc[0]:
                        st.metric("Subcategory", final_test['Sub_Category'].iloc[0])
                    else:
                        st.metric("Subcategory", "(None)")

                # Show which rule was applied
                if final_test['New_Category'].iloc[0]:
                    st.success("✅ Transaction was successfully categorized")

                    # Determine if it was a vendor rule or manual category
                    vendor_rules = load_vendor_rules()
                    manual_cats = load_category_mapping()

                    if not manual_cats.empty and test_desc in manual_cats['Description'].values:
                        st.info("✳️ Categorized by: **Manual category mapping**")
                    elif not vendor_rules.empty:
                        matched_rule = None
                        for _, rule in vendor_rules.iterrows():
                            if rule['vendor_pattern'].upper() in test_desc.upper():
                                matched_rule = rule['vendor_pattern']
                                break

                        if matched_rule:
                            st.info(f"✳️ Categorized by: **Vendor rule** matching '{matched_rule}'")
                else:
                    st.warning("⚠️ No specific rule matched this transaction")
                    st.info("This transaction would use the default category from your bank.")

                # Show similar transactions in your data
                st.subheader("Similar Transactions in Your Data")

                # Find transactions with similar descriptions
                if not enhanced_transactions.empty:
                    similar_mask = enhanced_transactions['Description'].str.contains(
                        '|'.join(test_desc.split()[:1]),
                        case=False,
                        na=False
                    )
                    similar_trans = enhanced_transactions[similar_mask].head(5)

                    if not similar_trans.empty:
                        st.write("These existing transactions have similar descriptions:")

                        # Show similar transactions
                        similar_display = similar_trans[['Description', 'Enhanced_Category', 'Sub_Category', 'Amount', 'Date']]
                        similar_display = similar_display.rename(columns={'Enhanced_Category': 'Category'})
                        st.dataframe(similar_display, width="stretch", hide_index=True)
                    else:
                        st.info("No similar transactions found in your data.")


        with tab7c:
            st.header("Transactions Files Upload")
            # Select bank folder for upload context

            username = st.session_state.username
            data_dir = 'user_transactions_data'

            render_simplefin_panel(username, label="SimpleFIN Bridge (skip manual upload for connected banks)",
                                    show_routing=False)
            # From account_settings, not net_worth_accounts: a Transactions-only account
            # (Net Worth routing off) has no net_worth_accounts row at all, but it's still
            # SimpleFIN-sourced and should show as such here.
            simplefin_banks = {
                (info.get('custom_bank') or info.get('org', '')).lower()
                for info in load_simplefin_account_settings(username).values()
                if info.get('org')
            }

            all_tx = load_all_transaction_data(username)
            existing_banks = sorted(all_tx['Bank'].dropna().unique().tolist())

            if existing_banks:
                st.subheader("Current Credit Cards / Banks")
                tx_for_summary = all_tx.copy()
                # Only split a Bank into multiple rows when it genuinely has 2+ distinct
                # named accounts (one SimpleFIN connection, several accounts). Otherwise a
                # blank-Account manual row and its merged single SimpleFIN account would
                # show as two separate lines even though the Bank label was just merged.
                distinct_accounts_per_bank = tx_for_summary[tx_for_summary['Account'] != ''].groupby('Bank')['Account'].nunique()
                multi_account_banks = set(distinct_accounts_per_bank[distinct_accounts_per_bank > 1].index)
                tx_for_summary['Account'] = [
                    acct if (bank in multi_account_banks and acct) else ''
                    for bank, acct in zip(tx_for_summary['Bank'], tx_for_summary['Account'])
                ]
                tx_for_summary['Account'] = tx_for_summary['Account'].replace('', '—')
                bank_summary = tx_for_summary.groupby(['Bank', 'Account']).agg(
                    Transactions=('Bank', 'size'), Last_Transaction=('Date', 'max')
                ).reset_index().rename(columns={'Bank': 'Bank/Card', 'Last_Transaction': 'Last Transaction'})
                bank_summary['Last Transaction'] = pd.to_datetime(bank_summary['Last Transaction']).dt.strftime('%Y-%m-%d')
                bank_summary['Source'] = bank_summary['Bank/Card'].apply(
                    lambda b: "🔗 SimpleFIN" if b.lower() in simplefin_banks else "Manual")
                st.dataframe(bank_summary, hide_index=True, width="stretch")

            if len(existing_banks) >= 2:
                with st.expander("Merge/Rename Bank Label (avoid duplicate transactions)"):
                    st.caption(
                        "A single Bank label (e.g. \"Capital One\") can end up covering several "
                        "real accounts at once — a manual CSV upload folder, one card's SimpleFIN "
                        "sync, another card's rows. Pick the exact Bank/Card + Account combination "
                        "to rename, so only that one account moves — not everything sharing its "
                        "raw Bank label. Renaming drops any resulting exact duplicates, and (for a "
                        "whole-Bank rename with no other account sharing that label) is remembered "
                        "for future syncs/uploads too."
                    )
                    combo_df = all_tx[['Bank', 'Account']].fillna('').drop_duplicates().sort_values(['Bank', 'Account'])
                    combos = list(combo_df.itertuples(index=False, name=None))
                    combo_label = lambda c: f"{c[0]} / {c[1] or '—'}"  # noqa: E731

                    source_combo = st.selectbox(
                        "Rename this Bank/Card + Account", options=combos, format_func=combo_label,
                        key="tx_merge_source_combo",
                    )
                    keep_bank = st_free_text_select(
                        "Into this Bank name (pick existing or type a new one)",
                        existing_banks, key="tx_merge_keep_bank",
                    )
                    # If the destination bank already has more than one card (e.g. a
                    # SimpleFIN connection with Venture X and Savor One), assign the
                    # renamed rows to a specific one instead of landing as an extra
                    # unlabeled "—" row alongside them.
                    keep_bank_accounts = sorted(
                        a for a in all_tx.loc[all_tx['Bank'] == keep_bank, 'Account'].dropna().unique().tolist() if a
                    )
                    target_account = None
                    if keep_bank_accounts:
                        account_choice = st.selectbox(
                            f"Assign to this account on \"{keep_bank}\" (optional)",
                            options=["(none)"] + keep_bank_accounts, key="tx_merge_target_account",
                        )
                        target_account = None if account_choice == "(none)" else account_choice
                    if st.button("Merge/Rename", key="tx_merge_bank_btn"):
                        src_bank, src_account = source_combo
                        # A whole-Bank rename (this Account is the ONLY one under src_bank) is
                        # remembered as a standing alias for future syncs/uploads; a scoped
                        # rename of just one Account sharing a Bank with others is not, since a
                        # Bank-wide alias would then be too broad.
                        is_whole_bank = (all_tx['Bank'] == src_bank).sum() == (
                            (all_tx['Bank'] == src_bank) & (all_tx['Account'].fillna('') == src_account)
                        ).sum()
                        dropped = rename_bank_in_transactions(
                            username, src_bank, keep_bank, new_account=target_account,
                            source_account=None if is_whole_bank else src_account,
                        )
                        st.success(
                            f"Renamed \"{combo_label(source_combo)}\" to \"{keep_bank}\""
                            + (f" / {target_account}" if target_account else "")
                            + f" — {dropped} duplicate transaction(s) removed."
                        )
                        st.rerun()

            with st.expander("Possible Duplicate Transactions (review before deleting)"):
                st.caption(
                    "Same description and amount, posted within a few days of each other — "
                    "often the same real charge double-counted (e.g. a manual CSV upload and "
                    "a SimpleFIN sync covering overlapping dates), or a purchase and its full "
                    "refund a few days later (which nets to zero, so both sides are worth "
                    "removing, not just one). Nothing is deleted until you pick a row below. "
                    "Widen the window below to catch refunds that trail further behind the "
                    "original charge, at the cost of more unrelated repeat-purchase noise."
                )
                dupe_window_days = st.slider(
                    "Look for matches within this many days", min_value=1, max_value=14,
                    value=2, key="dupe_window_days",
                )
                dupe_pairs = find_possible_duplicate_transactions(username, window_days=dupe_window_days)
                if not dupe_pairs:
                    st.write("No likely duplicates found.")
                else:
                    page_size = 20
                    num_pages = (len(dupe_pairs) - 1) // page_size + 1
                    page = st.number_input(
                        f"{len(dupe_pairs)} candidate pair(s) found — page", min_value=1,
                        max_value=num_pages, value=1, key="dupe_page",
                    )
                    start = (page - 1) * page_size
                    page_pairs = dupe_pairs[start:start + page_size]

                    def _row_label(row, warn=False):
                        acct = row['Account'] if pd.notna(row.get('Account')) else '—'
                        flag = " ⚠️ negative" if warn else ""
                        return f"Delete: {row['_Date'].date()} — {row['Amount']:.2f}{flag} — {row['Bank']}/{acct}"

                    # A form + one submit button batches every choice on this page into a
                    # single delete/rerun, instead of one page reload per row. Options are
                    # plain 0/1/2 indices (not row-derived strings) so the submit handler
                    # can't mismatch which row a choice meant, even if both sides of a pair
                    # happen to share the same Bank/Account/date.
                    with st.form(key=f"dupe_review_form_{page}"):
                        choices = {}
                        for i, (row_a, row_b) in enumerate(page_pairs):
                            # Same description/amount but opposite sign is the exact signature
                            # of a pre-fix negative row sitting next to its corrected positive
                            # twin — pre-select deleting the negative one so "which do I keep"
                            # isn't a coin flip (a wrong guess here is what silently hid real
                            # expenses from Monthly Expense Summary before).
                            default_idx, warn_a, warn_b = 0, False, False
                            if row_a['Amount'] < 0 and row_b['Amount'] > 0:
                                default_idx, warn_a = 1, True
                            elif row_b['Amount'] < 0 and row_a['Amount'] > 0:
                                default_idx, warn_b = 2, True
                            choices[i] = st.radio(
                                f"{row_a['Description']} — {abs(row_a['Amount']):.2f}",
                                options=[0, 1, 2], index=default_idx,
                                format_func=lambda opt, a=row_a, b=row_b, wa=warn_a, wb=warn_b: (
                                    "Keep both" if opt == 0 else (_row_label(a, wa) if opt == 1 else _row_label(b, wb))
                                ),
                                key=f"dupe_choice_{start + i}", horizontal=True,
                            )
                        if st.form_submit_button("Apply selected deletions"):
                            keys_to_delete = []
                            for i, (row_a, row_b) in enumerate(page_pairs):
                                chosen_row = {0: None, 1: row_a, 2: row_b}[choices[i]]
                                if chosen_row is not None:
                                    keys_to_delete.append((
                                        chosen_row['Date'], chosen_row['Description'], chosen_row['Amount'],
                                        chosen_row['Bank'], chosen_row.get('Account'),
                                    ))
                            removed = delete_transaction_rows(username, keys_to_delete)
                            st.success(f"Deleted {removed} row(s).")
                            st.rerun()

            # Bank name mapping based on selected folder; also used when saving below.
            FOLDER_BANK_MAP = {
                'discover': 'Discover',
                'old_bilt': 'old_bilt',
                'venture_x': 'Capital One',
                'Venture_X': 'Capital One',
                'saver_one': 'Saver One',
                'Savor_one': 'Saver One',
                'BestBuy': 'Best Buy',
                'bestbuy': 'Best Buy',
            }

            try:
                # List all files (keys) in the user's transaction data directory
                _, all_s3_files = list_files_in_user_folder(data_dir, username)

                # Extract unique folder names from file paths
                folders = set()
                for file_path in all_s3_files:
                    # Expect relative paths like 'discover/file.csv'
                    parts = file_path.split('/')
                    if len(parts) > 1:  # has a subfolder
                        folders.add(parts[0])
                folders = sorted(list(folders))
            except Exception as e:
                st.error(f"Error retrieving folders: {str(e)}")
                folders = []

            # Option to create a new folder
            create_new_folder = st.checkbox("Create a new bank folder")

            if create_new_folder:
                new_folder_name = st.text_input("Enter new bank/folder name:")
                if new_folder_name:
                    if new_folder_name not in folders and new_folder_name.strip() != '':
                        if st.button("Create Folder"):
                            try:
                                # Create placeholder file to realize the folder in S3
                                from s3_utils import write_file_to_s3
                                write_file_to_s3(username, f"{new_folder_name}/.placeholder", "")
                                st.success(f"Successfully created folder: {new_folder_name}")
                                folders.append(new_folder_name)
                                st.rerun()
                            except Exception as e:
                                st.error(f"Error creating folder: {str(e)}")
                    else:
                        st.warning("Folder already exists or invalid name provided.")

            # Folder selection for upload
            if folders:
                selected_folder = st.selectbox(
                    "Select folder for upload:",
                    options=folders,
                    format_func=lambda x: x.capitalize()
                )
            else:
                st.warning("No folders found. Please create a folder first.")
                selected_folder = None

            if selected_folder:
                bank_for_folder = FOLDER_BANK_MAP.get(selected_folder.lower(), selected_folder)
                if bank_for_folder.lower() in simplefin_banks:
                    st.info(
                        f"🔗 {bank_for_folder} is already connected via SimpleFIN — its transactions sync "
                        "automatically. Manual upload here is only needed for banks SimpleFIN doesn't cover."
                    )

            uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"], key="upload_file_input")
            # Check if file exists in S3
            from s3_utils import s3_file_exists, write_file_to_s3

            if uploaded_file:
                s3_key = f"{username}/{data_dir}/{selected_folder}/{uploaded_file.name}"
                file_exists = s3_file_exists(s3_key)

                # Preview
                try:
                    df_preview = pd.read_csv(uploaded_file)
                    if selected_folder.lower() == "old_bilt":
                        df_preview = pd.read_csv(StringIO(uploaded_file.getvalue().decode("utf-8")), header=None,
                                                 names=["Transaction Date",
                                                        "Debit/Credit",
                                                        "Reference Number",
                                                        "Card No.",
                                                        "Description"])
                    elif selected_folder.lower() == "bestbuy":
                        df_preview = pd.read_csv(StringIO(uploaded_file.getvalue().decode("utf-8")), header=None,
                                                     sep="\t",
                                                      names=["Transaction Date",
                                                             "Debit/Credit",
                                                             "Description",
                                                             "Transaction Type"])

                    st.write("Preview of the uploaded file:")
                    st.dataframe(df_preview.head(5), width="stretch")
                except Exception as e:
                    st.error(f"Error reading the CSV file: {str(e)}")
                    st.stop()

                if file_exists:
                    overwrite = st.checkbox("A file with this name already exists. Overwrite?")
                    if not overwrite:
                        st.stop()

            if uploaded_file is not None and st.button("Process & Append", type="primary", key="process_append_button"):

                try:

                    content_str = uploaded_file.getvalue().decode('utf-8')
                    # If old_bilt folder, enforce headers when saving
                    if selected_folder and selected_folder.lower() == "old_bilt":
                        try:
                            # df_preview already has correct headers assigned above
                            content_str = df_preview.to_csv(index=False)
                        except Exception:
                            # Fallback: re-read and assign headers explicitly
                            old_bilt_df = pd.read_csv(StringIO(uploaded_file.getvalue().decode("utf-8")), header=None,
                                                  names=["Transaction Date",
                                                         "Debit/Credit",
                                                         "Reference Number",
                                                         "Card No.",
                                                         "Description"])
                            content_str = old_bilt_df.to_csv(index=False)
                    elif selected_folder and selected_folder.lower() == "bestbuy":
                        try:
                            # df_preview already has correct headers assigned above
                            content_str = df_preview.to_csv(index=False, sep="\t")
                        except Exception:
                            # Fallback: re-read and assign headers explicitly
                            bestbuy_df = pd.read_csv(StringIO(uploaded_file.getvalue().decode("utf-8")), header=None,
                                                     sep="\t",
                                                      names=["Transaction Date",
                                                             "Debit/Credit",
                                                             "Description",
                                                             "Transaction Type"])
                            content_str = bestbuy_df.to_csv(index=False, sep="\t")
                    write_file_to_s3(username, f"{selected_folder}/{uploaded_file.name}", content_str)
                    st.success(f"Successfully saved {uploaded_file.name} to {selected_folder} folder in S3!")

                    # Processing new file
                    columns_to_keep = ['Date', 'Description', 'Category', 'Amount', 'Bank', 'Is_Return']
                    if selected_folder.lower() == "old_bilt":
                        new_df = load_old_bilt_data(username, uploaded_file.name)
                    elif selected_folder.lower() == "discover":
                        new_df = load_discover_data(username, uploaded_file.name)
                    elif selected_folder.lower() == "saver_one":
                        new_df = load_saver_one_data(username, uploaded_file.name)
                    elif selected_folder.lower() == "venture_x":
                        new_df = load_capital_one_data(username, uploaded_file.name)
                    elif selected_folder.lower() == "bestbuy":
                        new_df = load_best_buy_data(username, uploaded_file.name)
                    elif selected_folder.lower() == "bilt":
                        new_df = load_bilt_data(username, uploaded_file.name)
                    else:
                        new_df = pd.DataFrame(columns=['Date', 'Description', 'Category', 'Amount', 'Bank', 'Is_Return'])
                    new_df = new_df[columns_to_keep]
                    new_df['Date'] = new_df['Date'].dt.date
                    new_df['Description'] = new_df['Description'].apply(sanitize_csv_field)

                    bank_for_folder = FOLDER_BANK_MAP.get((selected_folder or '').lower(), selected_folder)

                    merge_transactions_into_all(username, new_df, bank_for_folder)

                    st.success("Aggregated transactions updated without duplicates (same bank & new file dates only).")
                    st.rerun()
                except Exception as e:
                    st.error(f"Failed to process uploaded file: {e}")



            # Display existing files in folders from S3
            st.subheader("Existing Transaction Files")
            if not folders:
                st.info("No folders available.")
            else:
                for folder in folders:
                    with st.expander(f"{folder.capitalize()} Files"):
                        # List files in this specific folder
                        files, rel_paths = list_files_in_user_folder(f"user_transactions_data/{folder}",
                                                                     username)
                        # Filter out placeholder
                        display_files = [f for f in files if f != '.placeholder']
                        if display_files:
                            st.write(display_files)
                        else:
                            st.info(f"No files in {folder} folder.")
