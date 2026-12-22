-- Paychecks read from the bank feed. A rule names one synced account and a piece of the deposit's description; only matching deposits are kept,
-- here and not in `transactions`, so a checking account can feed income while its Transactions switch stays off.
CREATE TABLE income_rules (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  person TEXT NOT NULL,              -- spelled as in recurring_items (kind 'income'), whose amount is the fallback
  simplefin_account_id TEXT NOT NULL,
  pattern TEXT NOT NULL,             -- plain text, matched anywhere in the description, ignoring case
  shift_days INTEGER NOT NULL DEFAULT 0  -- this part of a split paycheck arrives N days before payday; moves it to the payday's month
);
CREATE TABLE income_deposits (
  id TEXT PRIMARY KEY,               -- <SimpleFIN account id>:<transaction id>
  rule_id INTEGER NOT NULL REFERENCES income_rules(id) ON DELETE CASCADE,
  date TEXT NOT NULL,                -- YYYY-MM-DD, as posted
  description TEXT NOT NULL,
  amount_cents INTEGER NOT NULL
);
CREATE INDEX income_deposits_rule ON income_deposits(rule_id);
