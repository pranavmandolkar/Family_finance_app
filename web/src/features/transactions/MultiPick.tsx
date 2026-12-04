/** A native checkbox group inside <details>: works with a keyboard and a screen reader, and copes with many categories. A missing value is "(none)". */
export function MultiPick({ label, all, selected, onChange }: { label: string; all: (string | null)[]; selected: (string | null)[]; onChange: (v: (string | null)[]) => void }) {
  const on = new Set(selected)
  return (
    <details className="rounded-lg border border-input bg-card">
      <summary className="flex min-h-11 cursor-pointer items-center px-3 text-sm font-semibold">{label} ({selected.length} of {all.length})</summary>
      <fieldset className="px-3 pb-3">
        <legend className="sr-only">{label}</legend>
        <div className="flex gap-3 pb-1">
          <button type="button" className="min-h-11 text-sm text-primary underline" onClick={() => onChange(all)}>Select all</button>
          <button type="button" className="min-h-11 text-sm text-primary underline" onClick={() => onChange([])}>Clear</button>
        </div>
        <div className="max-h-64 overflow-y-auto">
          {all.map((v) => (
            <label key={v ?? '(none)'} className="flex min-h-11 items-center gap-2 text-sm">
              <input type="checkbox" className="size-5 accent-primary" checked={on.has(v)}
                onChange={(e) => onChange(all.filter((x) => (x === v ? e.target.checked : on.has(x))))} />
              {v ?? '(none)'}
            </label>
          ))}
        </div>
      </fieldset>
    </details>
  )
}
