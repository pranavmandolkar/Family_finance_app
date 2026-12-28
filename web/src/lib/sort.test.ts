import { expect, test } from 'vitest'
import { nextSort, sortRows } from './sort'

test('numbers sort as numbers, text ignores case, ties keep their order', () => {
  expect(sortRows([10, 9, -35, 100], (x) => x, false)).toEqual([-35, 9, 10, 100])
  expect(sortRows(['b', 'A', 'c'], (x) => x, true)).toEqual(['c', 'b', 'A'])
  const ties = [{ id: 1, v: 5 }, { id: 2, v: 5 }, { id: 3, v: 7 }]
  expect(sortRows(ties, (x) => x.v, true).map((x) => x.id)).toEqual([3, 1, 2])
})

test('missing values go last in both directions and the input is not changed', () => {
  const rows = [null, 2, undefined, 1]
  expect(sortRows(rows, (x) => x, false).slice(0, 2)).toEqual([1, 2])
  expect(sortRows(rows, (x) => x, true).slice(0, 2)).toEqual([2, 1])
  expect(rows).toEqual([null, 2, undefined, 1])
})

test('clicks go ascending, descending, original; another column starts over', () => {
  const up = nextSort(null, 'Amount'), down = nextSort(up, 'Amount')
  expect([up, down, nextSort(down, 'Amount')]).toEqual([{ col: 'Amount', desc: false }, { col: 'Amount', desc: true }, null])
  expect(nextSort(down, 'Date')).toEqual({ col: 'Date', desc: false })
})
