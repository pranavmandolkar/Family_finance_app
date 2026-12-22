-- One shared household dataset (no per-user rows). Money is integer cents so sums never drift.
CREATE TABLE transactions (
  id TEXT PRIMARY KEY,               -- SimpleFIN id when synced, a content hash for CSV uploads
  date TEXT NOT NULL,                -- YYYY-MM-DD
  description TEXT NOT NULL,
  amount_cents INTEGER NOT NULL,
  category TEXT,                     -- bank's category
  enhanced_category TEXT,            -- after vendor rules / manual mapping
  sub_category TEXT,
  bank TEXT,
  account TEXT,
  is_return INTEGER NOT NULL DEFAULT 0,
  is_expense INTEGER NOT NULL DEFAULT 0  -- the app's filter_expenses_only (no returns, credits or transfers); the screens read only these
);
CREATE INDEX transactions_date ON transactions(date);

CREATE TABLE accounts (
  id TEXT PRIMARY KEY,
  bank_name TEXT,
  account_type TEXT,
  owner TEXT,
  account_name TEXT,
  source TEXT,
  simplefin_account_id TEXT
);

CREATE TABLE balances (
  id TEXT PRIMARY KEY,
  account_id TEXT NOT NULL REFERENCES accounts(id) ON DELETE CASCADE,
  month TEXT NOT NULL,               -- YYYY-MM-01
  balance_cents INTEGER NOT NULL,
  source TEXT
);
CREATE INDEX balances_account_month ON balances(account_id, month);
