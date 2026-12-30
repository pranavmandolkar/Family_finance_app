-- Trips: a label over expenses picked by hand. Reports are not affected; an expense keeps its category and month.
CREATE TABLE trips (
  id TEXT PRIMARY KEY,
  name TEXT NOT NULL,
  start_date TEXT NOT NULL,          -- YYYY-MM-DD
  end_date TEXT NOT NULL CHECK (end_date >= start_date)
);
-- The primary key is what keeps an expense in one trip only. transaction_id is a transactions.id or a friend_expenses.id; no foreign key, for the same
-- reason as `shares`: a sync deletes and re-inserts its rows. The places that move a share move this too.
CREATE TABLE trip_expenses (
  transaction_id TEXT NOT NULL PRIMARY KEY,
  trip_id TEXT NOT NULL REFERENCES trips(id) ON DELETE CASCADE
);
CREATE INDEX trip_expenses_trip ON trip_expenses(trip_id);
-- The day a purchase happened, when the bank says so (SimpleFIN transacted_at). `date` stays the day it posted, which is what reports use.
ALTER TABLE transactions ADD COLUMN transacted_on TEXT;
