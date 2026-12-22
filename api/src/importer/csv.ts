// A small CSV/TSV reader with the parts of pandas.read_csv the bank files rely on: quoted fields (with commas, doubled quotes and line breaks),
// blank lines skipped, short rows padded, and pandas' list of spellings that mean "missing".

const NA = new Set(['', '#N/A', '#N/A N/A', '#NA', '-1.#IND', '-1.#QNAN', '-NaN', '-nan', '1.#IND', '1.#QNAN', '<NA>', 'N/A', 'NA', 'NULL', 'NaN', 'None', 'n/a', 'nan', 'null'])

export type Table = { headers: string[]; rows: Record<string, string | null>[] }
export class CsvError extends Error {}

export function parseCsv(text: string, sep: ',' | '\t' = ','): Table {
  const src = text.startsWith('﻿') ? text.slice(1) : text // a byte-order mark would otherwise glue itself to the first column name
  const lines: string[][] = []
  let row: string[] = [], field = '', quoted = false, i = 0, sawAny = false
  const endRow = () => { row.push(field); field = ''; if (!(row.length === 1 && row[0] === '' && !sawAny)) lines.push(row); row = []; sawAny = false }
  for (; i < src.length; i++) {
    const c = src[i]
    if (quoted) {
      if (c === '"') { if (src[i + 1] === '"') { field += '"'; i++ } else quoted = false } else field += c
    } else if (c === '"' && field === '') { quoted = true; sawAny = true }
    else if (c === sep) { row.push(field); field = ''; sawAny = true }
    else if (c === '\n' || c === '\r') { if (c === '\r' && src[i + 1] === '\n') i++; endRow() }
    else { field += c; sawAny = true }
  }
  if (quoted) throw new CsvError('The file has an opening quote that is never closed.')
  if (field !== '' || row.length || sawAny) endRow()
  const [headers, ...body] = lines
  if (!headers) return { headers: [], rows: [] }
  const rows = body.map((cells, n) => {
    if (cells.length > headers.length) throw new CsvError(`Line ${n + 2} has ${cells.length} fields but the header has ${headers.length}.`)
    return Object.fromEntries(headers.map((h, k) => [h, cells[k] === undefined || NA.has(cells[k]) ? null : cells[k]]))
  })
  return { headers, rows }
}
