-- Bills shared with other people. `transactions` keeps the full charge; this is the part that is the household's own spending.
-- 0 = not spending at all: a payment that settles up with a friend, or a bill paid entirely for others.
-- No foreign key on purpose: a sync deletes and re-inserts its rows, and the share must outlive that. The few places that give a row a new id move it.
CREATE TABLE shares (
  transaction_id TEXT NOT NULL PRIMARY KEY,
  share_cents INTEGER NOT NULL CHECK (share_cents >= 0)
);
-- The household's part of something a friend paid for. Not in `transactions`: no bank row backs it, and re-categorizing must not touch it.
CREATE TABLE friend_expenses (
  id TEXT PRIMARY KEY,
  date TEXT NOT NULL,                -- YYYY-MM-DD, when it happened, not when it was paid back
  description TEXT NOT NULL,
  amount_cents INTEGER NOT NULL CHECK (amount_cents > 0),
  category TEXT NOT NULL,
  sub_category TEXT NOT NULL
);
-- What every report reads as spending. MIN: a charge that posts lower than its share counts as the charge.
CREATE VIEW spending AS
  SELECT t.id, t.date, t.description, MIN(COALESCE(s.share_cents, t.amount_cents), t.amount_cents) AS amount_cents, t.enhanced_category, t.sub_category
    FROM transactions t LEFT JOIN shares s ON s.transaction_id = t.id
   WHERE t.is_expense = 1 AND COALESCE(s.share_cents, 1) > 0
  UNION ALL
  SELECT id, date, description, amount_cents, category, sub_category FROM friend_expenses;
