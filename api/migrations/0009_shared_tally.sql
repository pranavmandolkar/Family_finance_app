-- Zelle, Venmo and Cash App lines from synced accounts whose Transactions switch is off (checking accounts). Kept only so a shared bill can be tallied
-- against them; never spending and never income. Positive = money in, as the bank signs it.
CREATE TABLE p2p_payments (
  id TEXT PRIMARY KEY,               -- <SimpleFIN account id>:<transaction id> when first seen
  date TEXT NOT NULL,                -- YYYY-MM-DD
  description TEXT NOT NULL,
  account TEXT NOT NULL,
  amount_cents INTEGER NOT NULL
);
CREATE INDEX p2p_payments_date ON p2p_payments(date);
-- What was paid back on a shared bill: by friends (transaction_id) or by the household (friend_expense_id). payment_id is NULL for a manual entry (cash).
-- One payment can be spread over several bills. This is a tally only: the share decides what counts as spending.
CREATE TABLE repayments (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  transaction_id TEXT REFERENCES shares(transaction_id) ON UPDATE CASCADE ON DELETE CASCADE, -- follows the share when a sync gives the bill a new id
  friend_expense_id TEXT REFERENCES friend_expenses(id) ON DELETE CASCADE,
  payment_id TEXT REFERENCES p2p_payments(id),
  date TEXT NOT NULL,
  description TEXT NOT NULL,
  amount_cents INTEGER NOT NULL CHECK (amount_cents > 0),
  CHECK ((transaction_id IS NULL) <> (friend_expense_id IS NULL))
);
CREATE INDEX repayments_transaction ON repayments(transaction_id);
CREATE INDEX repayments_friend ON repayments(friend_expense_id);
CREATE INDEX repayments_payment ON repayments(payment_id);
