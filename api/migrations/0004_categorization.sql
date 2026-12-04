-- Vendor rules: a regex matched anywhere in a description, ignoring case. Order matters (the first rule with a category/sub-category wins),
-- so rows are read in rowid order. A blank category or sub-category is NULL and sets nothing.
CREATE TABLE vendor_rules (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  pattern TEXT NOT NULL,
  category TEXT,
  subcategory TEXT
);
-- Manual mappings: an exact description. They override the rules, even with NULLs (as in the old app), so one row per description.
CREATE TABLE manual_mappings (
  description TEXT PRIMARY KEY,
  category TEXT,
  subcategory TEXT
);
