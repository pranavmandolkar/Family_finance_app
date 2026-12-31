-- Rent and mortgage payments taken straight from a checking account. A rule names one synced account and a piece of the bank's description; only matching
-- payments are kept, here and not in `transactions`, so the account's Transactions switch can stay off.
CREATE TABLE bill_rules (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  simplefin_account_id TEXT NOT NULL,
  pattern TEXT NOT NULL,             -- plain text, matched anywhere in the description, ignoring case
  category TEXT NOT NULL,
  sub_category TEXT NOT NULL
);
CREATE TABLE bill_payments (
  id TEXT PRIMARY KEY,               -- <SimpleFIN account id>:<transaction id>
  rule_id INTEGER NOT NULL REFERENCES bill_rules(id) ON DELETE CASCADE,
  date TEXT NOT NULL,                -- YYYY-MM-DD, as posted
  description TEXT NOT NULL,
  amount_cents INTEGER NOT NULL CHECK (amount_cents > 0)
);
CREATE INDEX bill_payments_rule ON bill_payments(rule_id);
-- counted = 0 when an expense in `transactions` within 10 days is the same payment (same category or same amount), such as rent on an uploaded card file.
CREATE VIEW housing AS
  SELECT p.id, p.rule_id, p.date, p.description, p.amount_cents, r.category, r.sub_category, NOT EXISTS (
    SELECT 1 FROM transactions t WHERE t.is_expense = 1 AND t.date BETWEEN date(p.date, '-10 days') AND date(p.date, '+10 days')
      AND (LOWER(t.enhanced_category) = LOWER(r.category) OR t.amount_cents = p.amount_cents)) AS counted
    FROM bill_payments p JOIN bill_rules r ON r.id = p.rule_id;
DROP VIEW spending;
-- What every report reads as spending. MIN: a charge that posts lower than its share counts as the charge.
-- A prepaid charge is one row per part, up to today. The integer division hands out every cent: the parts add up to the cost.
CREATE VIEW spending AS
  WITH RECURSIVE month(n) AS (SELECT 0 UNION ALL SELECT n + 1 FROM month WHERE n < 119),
  part AS (
    SELECT transaction_id, refund_cents, n, day, COUNT(*) OVER (PARTITION BY transaction_id) AS parts FROM (
      SELECT p.*, n, MIN(date(start_date, '+' || n || ' months'), date(start_date, 'start of month', '+' || (n + 1) || ' months', '-1 day')) AS day -- Jan 31 -> Feb 28
        FROM prepaid p CROSS JOIN month)
     WHERE day <= COALESCE(cancelled_on, end_date)
  ),
  charge AS (
    SELECT t.id, t.date, t.description, MIN(COALESCE(s.share_cents, t.amount_cents), t.amount_cents) AS cost, t.enhanced_category, t.sub_category
      FROM transactions t LEFT JOIN shares s ON s.transaction_id = t.id
     WHERE t.is_expense = 1 AND COALESCE(s.share_cents, 1) > 0
  )
  SELECT id, date, description, cost AS amount_cents, enhanced_category, sub_category, 0 AS prepaid FROM charge WHERE id NOT IN (SELECT transaction_id FROM prepaid)
  UNION ALL
  SELECT c.id, p.day, c.description, (c.cost - p.refund_cents) * (p.n + 1) / p.parts - (c.cost - p.refund_cents) * p.n / p.parts, c.enhanced_category, c.sub_category, 1
    FROM charge c JOIN part p ON p.transaction_id = c.id WHERE c.cost > p.refund_cents AND p.day <= date('now')
  UNION ALL
  SELECT id, date, description, amount_cents, category, sub_category, 0 FROM friend_expenses
  UNION ALL
  SELECT id, date, description, amount_cents, category, sub_category, 1 FROM housing WHERE counted = 1; -- 1: billed once a month, so like a prepaid part it is never a daily pace
