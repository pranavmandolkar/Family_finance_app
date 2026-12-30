-- Trips with friends: who went, what a friend's bill came to in full, and payments that settle the whole trip.
ALTER TABLE trips ADD COLUMN family INTEGER;            -- people in the household who went; NULL = not a group trip
ALTER TABLE trips ADD COLUMN people INTEGER;            -- everyone, the household included
ALTER TABLE friend_expenses ADD COLUMN total_cents INTEGER; -- the whole bill, when known; amount_cents stays the household's part
ALTER TABLE friend_expenses ADD COLUMN paid_by TEXT;
-- `repayments` gets a third kind of owner, a trip, so one payment still cannot be used for more than it was. SQLite cannot change a CHECK in place.
CREATE TABLE repayments_new (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  transaction_id TEXT REFERENCES shares(transaction_id) ON UPDATE CASCADE ON DELETE CASCADE, -- follows the share when a sync gives the bill a new id
  friend_expense_id TEXT REFERENCES friend_expenses(id) ON DELETE CASCADE,
  trip_id TEXT REFERENCES trips(id) ON DELETE CASCADE,
  incoming INTEGER CHECK ((trip_id IS NULL) = (incoming IS NULL)), -- trips only, where money goes both ways: 1 = friends paid the household
  payment_id TEXT REFERENCES p2p_payments(id),
  date TEXT NOT NULL,
  description TEXT NOT NULL,
  amount_cents INTEGER NOT NULL CHECK (amount_cents > 0),
  CHECK ((transaction_id IS NOT NULL) + (friend_expense_id IS NOT NULL) + (trip_id IS NOT NULL) = 1)
);
INSERT INTO repayments_new(id, transaction_id, friend_expense_id, payment_id, date, description, amount_cents)
  SELECT id, transaction_id, friend_expense_id, payment_id, date, description, amount_cents FROM repayments;
DROP TABLE repayments;
ALTER TABLE repayments_new RENAME TO repayments;
CREATE INDEX repayments_transaction ON repayments(transaction_id);
CREATE INDEX repayments_friend ON repayments(friend_expense_id);
CREATE INDEX repayments_trip ON repayments(trip_id);
CREATE INDEX repayments_payment ON repayments(payment_id);
