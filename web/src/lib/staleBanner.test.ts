import { describe, expect, it } from 'vitest'
import { bannerFor, type SyncStatus } from './staleBanner'

const now = Date.parse('2026-12-10T12:00:00Z')
const at = (hoursAgo: number) => new Date(now - hoursAgo * 3_600_000).toISOString()
const ok = (h: number, extra: Partial<SyncStatus> = {}): SyncStatus => ({ at: at(h), ok: true, ...extra })

describe('bannerFor', () => {
  it('says nothing when healthy, unlinked or never synced', () => {
    expect(bannerFor(true, ok(1), now)).toBeNull()
    expect(bannerFor(false, ok(100), now)).toBeNull()
    expect(bannerFor(true, null, now)).toBeNull()
  })
  it('flags a failed sync with its reason', () => {
    expect(bannerFor(true, { at: at(1), ok: false, error: 'HTTP 403' }, now)).toBe('Last bank sync failed: HTTP 403')
    expect(bannerFor(true, { at: at(1), ok: false }, now)).toBe('Last bank sync failed.')
  })
  it('flags a bridge warning', () => {
    expect(bannerFor(true, ok(1, { warnings: ['Re-auth Apple Card'] }), now)).toBe('SimpleFIN needs attention: Re-auth Apple Card')
  })
  it('flags age at 24 h, not before', () => {
    expect(bannerFor(true, ok(23.9), now)).toBeNull()
    expect(bannerFor(true, ok(24), now)).toBe('Bank data was last updated 24 hours ago.')
    expect(bannerFor(true, ok(72), now)).toBe('Bank data was last updated 3 days ago.')
  })
  it('treats a future timestamp as fresh', () => {
    expect(bannerFor(true, ok(-5), now)).toBeNull()
  })
  it('puts a failure before a warning before age', () => {
    expect(bannerFor(true, { at: at(100), ok: false, error: 'x', warnings: ['w'] }, now)).toMatch(/failed/)
    expect(bannerFor(true, ok(100, { warnings: ['w'] }), now)).toMatch(/needs attention/)
  })
})
