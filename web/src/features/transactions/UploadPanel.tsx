import { useState } from 'react'
import { Select } from '@/components/fields'
import { BANKS, summary, uploadFile, type BankKind, type Result } from './upload'

type Line = { name: string } & ({ result: Result } | { error: string })

export function UploadPanel({ onUploaded }: { onUploaded: () => void }) {
  const [bank, setBank] = useState<BankKind>('discover')
  const [lines, setLines] = useState<Line[]>([])
  const [busy, setBusy] = useState(false)

  async function pick(files: FileList | null) {
    if (!files?.length) return
    setBusy(true)
    const out: Line[] = []
    for (const file of files) { // one at a time, so two files never merge against the same old state
      const r = await uploadFile(bank, file)
      out.push(r.ok ? { name: file.name, result: r.result } : { name: file.name, error: r.error })
    }
    setLines(out)
    setBusy(false)
    if (out.some((l) => 'result' in l && (l.result.added || l.result.replaced))) onUploaded()
  }

  return (
    <section aria-labelledby="up-h" className="space-y-4 rounded-2xl border border-border bg-card p-6 shadow-card">
      <h2 id="up-h" className="text-xl font-semibold">Upload Transaction Files</h2>
      <p className="max-w-prose text-sm">Choose the bank the file came from, then the CSV you downloaded from it. Rows already in your data are skipped, so uploading an overlapping file is safe.</p>
      <div className="max-w-sm"><Select label="Bank" value={bank} options={BANKS.map((b) => ({ value: b.value, label: b.label }))} onChange={setBank} /></div>
      <label className="block max-w-sm text-sm">
        <span className="font-semibold">CSV file(s)</span>
        <input type="file" multiple accept=".csv,.tsv,.txt,text/csv" disabled={busy}
          onChange={(e) => { void pick(e.target.files); e.target.value = '' }}
          className="mt-1 block min-h-11 w-full rounded-sm border border-input bg-card px-3 py-2" />
      </label>
      <div role="status" aria-live="polite" className="text-sm">{busy ? 'Uploading…' : null}</div>
      {lines.length ? (
        <ul className="space-y-3">
          {lines.map((l, i) => (
            <li key={i} className="rounded-sm border border-border p-3 text-sm">
              <b>{l.name}</b>:{' '}
              {'error' in l ? <span role="alert" className="font-semibold text-alert">{l.error} Nothing from this file was saved.</span> : summary(l.result)}
              {'result' in l && l.result.skipped.length ? (
                <details className="mt-2">
                  <summary className="min-h-11 cursor-pointer font-semibold">Rows that were skipped</summary>
                  <ul className="list-disc pl-6">{l.result.skipped.map((s) => <li key={s.line}>Line {s.line}: {s.reason}</li>)}</ul>
                </details>
              ) : null}
            </li>
          ))}
        </ul>
      ) : null}
    </section>
  )
}
