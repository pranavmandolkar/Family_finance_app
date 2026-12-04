-- Who may use which profile. Every profile has its own D1 database (see profiles.ts); these two tables are only read in the primary one (binding DB),
-- but exist everywhere so all databases share one migration history.
CREATE TABLE profiles (
  id TEXT PRIMARY KEY,
  name TEXT NOT NULL,
  binding TEXT NOT NULL UNIQUE      -- the D1 binding in wrangler.jsonc: DB (the primary) or DB_<NAME>
);
CREATE TABLE members (
  email TEXT PRIMARY KEY COLLATE NOCASE,  -- one profile per email, matched against the Access login
  profile_id TEXT NOT NULL REFERENCES profiles(id) ON DELETE CASCADE
);
