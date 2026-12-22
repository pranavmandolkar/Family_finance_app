-- SimpleFIN's own id, kept apart from the row id so a re-synced charge replaces its old row. Rows imported before this column existed
-- had the SimpleFIN id as their row id; everything but the importer's content hashes ('h' + 20 hex digits) is one.
ALTER TABLE transactions ADD COLUMN simplefin_id TEXT;
UPDATE transactions SET simplefin_id = id
 WHERE NOT (length(id) = 21 AND substr(id, 1, 1) = 'h' AND substr(id, 2) NOT GLOB '*[^0-9a-f]*');
