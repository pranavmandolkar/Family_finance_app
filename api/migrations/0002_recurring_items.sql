-- Income sources, recurring payments, monthly budget lines and one-time adjustments: the four small CSVs the Overview and Inputs screens use.
-- One table, `kind` says which. All columns are kept so the Inputs screen can edit them later without another import.
CREATE TABLE recurring_items (
  kind TEXT NOT NULL CHECK (kind IN ('income', 'payment', 'budget', 'adjustment')),
  id TEXT NOT NULL,
  description TEXT,
  person TEXT,              -- income only
  income_source TEXT,       -- income only
  amount_cents INTEGER NOT NULL,
  frequency TEXT,
  category TEXT,
  sub_category TEXT,
  payment_type TEXT,        -- Fixed / Variable
  start_month TEXT,         -- YYYY-MM-DD or NULL (no start)
  end_month TEXT,           -- YYYY-MM-DD or NULL (no end)
  PRIMARY KEY (kind, id)
);
