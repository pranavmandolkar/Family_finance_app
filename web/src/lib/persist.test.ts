import { beforeEach, expect, test } from 'vitest'
import { readPersisted, writePersisted } from './persist'

const fake = () => { const m = new Map<string, string>(); return { getItem: (k: string) => m.get(k) ?? null, setItem: (k: string, v: string) => void m.set(k, v), m } }
beforeEach(() => { (globalThis as Record<string, unknown>).sessionStorage = fake() })

test('nothing saved: the default; a saved choice comes back, including null and arrays', () => {
  expect(readPersisted('t.a', 2026)).toBe(2026)
  writePersisted('t.a', 2025)
  expect(readPersisted('t.a', 2026)).toBe(2025)
  writePersisted('t.b', null)
  expect(readPersisted<string | null>('t.b', 'x')).toBeNull()
  writePersisted('t.c', ['Rent', 'Travel'])
  expect(readPersisted<string[]>('t.c', [])).toEqual(['Rent', 'Travel'])
})

test('a saved value the page says is no longer valid falls back to the default', () => {
  writePersisted('t.month', '2020-01')
  expect(readPersisted('t.month', '2026-11', (m) => ['2026-10', '2026-11'].includes(m))).toBe('2026-11')
  expect(readPersisted('t.month', '2026-11', (m) => m.startsWith('2020'))).toBe('2020-01')
})

test('survives a reload: with memory gone, it is read back from sessionStorage', () => {
  const s = fake()
  ;(globalThis as Record<string, unknown>).sessionStorage = s
  writePersisted('t.reload', { a: 1 })
  expect(JSON.parse(s.m.get('ff:t.reload')!)).toEqual({ a: 1 })
  // a fresh module instance has an empty memory; simulate by reading a key only storage has
  s.m.set('ff:t.only-storage', '"from storage"')
  expect(readPersisted('t.only-storage', 'default')).toBe('from storage')
})

test('damaged storage or no storage never throws', () => {
  const s = fake(); s.m.set('ff:t.bad', '{not json')
  ;(globalThis as Record<string, unknown>).sessionStorage = s
  expect(readPersisted('t.bad', 'fallback')).toBe('fallback')
  delete (globalThis as Record<string, unknown>).sessionStorage
  writePersisted('t.nostore', 5)
  expect(readPersisted('t.nostore', 0)).toBe(5) // memory still holds it
})

test('a default is never written: reading does not save anything', () => {
  const s = fake(); (globalThis as Record<string, unknown>).sessionStorage = s
  readPersisted('t.untouched', 'dflt')
  expect(s.m.size).toBe(0)
})
