export type SyncStatus = { at: string; ok: boolean; error?: string; warnings?: string[] }
export const STALE_HOURS = 24 // the cron runs every 6 h, so a day means several misses

/** The one line to show about bank-sync health, or null. Failure first, then a bridge warning (a connection to re-authenticate), then age. */
export function bannerFor(linked: boolean, status: SyncStatus | null, now: number): string | null {
  if (!linked || !status) return null
  if (!status.ok) return `Last bank sync failed${status.error ? `: ${status.error}` : '.'}`
  if (status.warnings?.length) return `SimpleFIN needs attention: ${status.warnings[0]}`
  const hours = (now - Date.parse(status.at)) / 3_600_000 // a future timestamp (clock skew) is negative, so counts as fresh
  if (hours < STALE_HOURS) return null
  return hours < 48 ? `Bank data was last updated ${Math.floor(hours)} hours ago.` : `Bank data was last updated ${Math.floor(hours / 24)} days ago.`
}
