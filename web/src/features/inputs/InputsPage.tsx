import { useState } from 'react'
import { Live } from '@/lib/api'
import { CategoriesManager } from './CategoriesManager'
import { reload, type Data } from './client'
import { DepositRules } from './DepositRules'
import { HousingBills } from './HousingBills'
import { ItemSection } from './ItemSection'

export function InputsView({ initial }: { initial: Data }) {
  const [data, setData] = useState(initial)
  const [stale, setStale] = useState(false)
  async function refresh() {
    const next = await reload()
    if (next) { setData(next); setStale(false) } else setStale(true) // the change was saved; only the refresh failed
  }
  const subs = [...new Set(Object.values(data.categories.subcategories).flat())].sort()
  return (
    <div className="space-y-10">
      <header>
        <h1 className="text-3xl font-bold tracking-tight">Inputs &amp; Budget</h1>
        <p className="mt-1 text-sm text-muted-foreground">Your data. Changes are saved straight away and feed the Financial Overview.</p>
        {stale ? <p role="alert" className="mt-2 text-sm font-semibold text-alert">Saved, but the lists could not be refreshed. Reload the page.</p> : null}
      </header>
      <ItemSection route="income" rows={data.income} categories={[]} subcategories={[]} onChanged={refresh} />
      <DepositRules persons={data.income.flatMap((i) => i.person ?? [])} />
      <HousingBills />
      <ItemSection route="payments" rows={data.payments} categories={data.categories.recurring} subcategories={subs} onChanged={refresh} />
      <ItemSection route="budget" rows={data.budget} categories={data.categories.budget} subcategories={subs} onChanged={refresh} />
      <ItemSection route="adjustments" rows={data.adjustments} categories={[]} subcategories={subs} onChanged={refresh} />
      <CategoriesManager categories={data.categories} onChanged={refresh} />
    </div>
  )
}

export default function InputsPage() {
  // Editing needs the real database, so there is no demo copy of this screen.
  return (
    <Live<Data | null> path="/api/inputs" demo={null}>
      {(d) => d ? <InputsView initial={d} /> : (
        <div className="space-y-6">
          <h1 className="text-3xl font-bold tracking-tight">Inputs &amp; Budget</h1>
          <div className="max-w-xl rounded-2xl border border-warning/30 bg-warning/10 p-6">
            <p role="status" className="text-charcoal"><b className="text-warning">The API is not reachable.</b> These inputs can only be edited on your real data, so there is no demo of this screen. Start it with npm run dev in api/ (see api/README.md).</p>
          </div>
        </div>
      )}
    </Live>
  )
}
