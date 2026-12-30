-- A charge paid up front for several months (car insurance). Reports count it in equal parts, one for each month that begins while it covers.
-- cancelled_on = the last day covered when it was stopped early; refund_cents = what came back (the bank's own refund row is never counted).
-- No foreign key, for the same reason as `shares`: a sync deletes and re-inserts its rows. The places that move a share move this too.
CREATE TABLE prepaid (
  transaction_id TEXT NOT NULL PRIMARY KEY,
  start_date TEXT NOT NULL,          -- YYYY-MM-DD, can be after the payment
  end_date TEXT NOT NULL CHECK (end_date >= start_date),
  cancelled_on TEXT CHECK (cancelled_on BETWEEN start_date AND end_date),
  refund_cents INTEGER NOT NULL DEFAULT 0 CHECK (refund_cents >= 0)
);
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
  SELECT id, date, description, amount_cents, category, sub_category, 0 FROM friend_expenses;
