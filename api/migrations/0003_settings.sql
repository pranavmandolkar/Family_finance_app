-- Small key/value settings. 'custom_categories' holds the JSON the old app kept in custom_categories.json:
-- {"recurring_categories": [], "budget_categories": [], "subcategories": {"<category>": ["<sub>", ...]}}
CREATE TABLE settings (
  key TEXT PRIMARY KEY,
  value TEXT NOT NULL
);
