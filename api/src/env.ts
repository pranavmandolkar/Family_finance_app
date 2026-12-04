export type Env = {
  DB: D1Database; SHARED?: D1Database // DB is the primary database until a request is routed to a profile's own; SHARED is then the primary (rules)
  ACCESS_TEAM_DOMAIN: string; ACCESS_AUD: string; DEV_BYPASS_AUTH?: string; ALLOWED_ORIGINS?: string; SIMPLEFIN_ACCESS_URL?: string
} & { [binding in `DB_${string}`]?: D1Database } // a profile's own database
