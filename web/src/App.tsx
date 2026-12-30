import { lazy, Suspense, useEffect, useState } from 'react'
import { BrowserRouter, Link, NavLink, Route, Routes } from 'react-router-dom'
import { bannerFor, type SyncStatus } from './lib/staleBanner'
import {
  ArrowLeftRight, BarChart3, CalendarDays, GitCompare, Landmark, LayoutDashboard, PieChart, Plane, SlidersHorizontal, Wallet,
  type LucideIcon,
} from 'lucide-react'

const TripsPage = lazy(() => import('@/features/trips/TripsPage'))
const TransactionsPage = lazy(() => import('@/features/transactions/TransactionsPage'))
const InputsPage = lazy(() => import('@/features/inputs/InputsPage'))
const ComparisonPage = lazy(() => import('@/features/comparison/ComparisonPage'))
const TrendsPage = lazy(() => import('@/features/trends/TrendsPage'))
const CategoryPage = lazy(() => import('@/features/category/CategoryPage'))
const MonthlySummaryPage = lazy(() => import('@/features/monthly/MonthlySummaryPage'))
const OverviewPage = lazy(() => import('@/features/overview/OverviewPage'))
const NetWorthPage = lazy(() => import('@/features/net-worth/NetWorthPage')) // keeps Recharts out of the first load

// One entry per Streamlit tab. `golden` = the golden/expected.json sections the port must reproduce.
const PAGES: { path: string; label: string; icon: LucideIcon; golden: string; group: string }[] = [
  { group: 'Overview', path: '/', label: 'Financial Overview', icon: LayoutDashboard, golden: 'overview_*' },
  { group: 'Overview', path: '/net-worth', label: 'Net Worth', icon: Landmark, golden: 'net_worth_*, simplefin_*' },
  { group: 'Spending', path: '/monthly', label: 'Monthly Expenses', icon: CalendarDays, golden: 'monthly_summary_*' },
  { group: 'Spending', path: '/categories', label: 'Expense by Category', icon: PieChart, golden: 'category_*' },
  { group: 'Spending', path: '/trends', label: 'Trends', icon: BarChart3, golden: 'trends_*' },
  { group: 'Spending', path: '/comparison', label: 'Category Comparison', icon: GitCompare, golden: 'comparison_*' },
  { group: 'Spending', path: '/trips', label: 'Trips', icon: Plane, golden: 'none, new in this app' },
  { group: 'Manage', path: '/transactions', label: 'Transactions', icon: ArrowLeftRight, golden: 'importer_*, catmgmt_*' },
  { group: 'Manage', path: '/inputs', label: 'Inputs & Budget', icon: SlidersHorizontal, golden: 'income_*, payments_*' },
]

/** Whose data this is, from the login (the API picks the profile), with the sign-out link: Cloudflare Access ends the session at this address.
 *  Both hide when the API is unreachable (demo mode), where there is no login to end. */
/** One line under the page edge when bank sync is failing, needs a re-login at the bridge, or is a day old. Silent in demo mode and when not linked. */
function StaleBanner() {
  const [msg, setMsg] = useState<string | null>(null)
  useEffect(() => {
    const check = () => fetch('/api/simplefin/status', { headers: { Accept: 'application/json' } })
      .then((r) => (r.ok && (r.headers.get('content-type') ?? '').includes('json') ? r.json() : null))
      .then((s: { linked: boolean; status: SyncStatus | null } | null) => setMsg(s ? bannerFor(s.linked, s.status, Date.now()) : null)).catch(() => {})
    check()
    window.addEventListener('ff:synced', check)
    return () => window.removeEventListener('ff:synced', check)
  }, [])
  return msg ? (
    <p role="status" className="mb-4 flex flex-wrap items-center gap-x-3 rounded-xl border border-warning/30 bg-warning/10 px-4 py-2 text-sm text-charcoal">
      <b className="text-warning">Heads up:</b> {msg}
      <Link to="/transactions?tab=upload" className="font-semibold underline">Open bank sync</Link>
    </p>
  ) : null
}

const IDLE_MS = 15 * 60_000
function ProfileName() {
  const [me, setMe] = useState<{ profile: string | null; email: string | null } | null>(null)
  useEffect(() => {
    const ac = new AbortController()
    fetch('/api/me', { signal: ac.signal, headers: { Accept: 'application/json' } })
      .then((r) => (r.ok && (r.headers.get('content-type') ?? '').includes('json') ? r.json() : null))
      .then(setMe).catch(() => {})
    return () => ac.abort()
  }, [])
  // Idle sign-out: Access only has an absolute session length, so inactivity is judged here. A timestamp (not one long timeout) so a sleeping laptop still signs out on wake.
  useEffect(() => {
    if (!me?.email) return
    let last = Date.now()
    const seen = () => { last = Date.now() }
    const evs = ['pointerdown', 'keydown', 'scroll'] as const
    evs.forEach((e) => window.addEventListener(e, seen, { passive: true }))
    const t = setInterval(() => {
      if (Date.now() - last < IDLE_MS) return
      sessionStorage.clear() // saved dropdown choices too: the next person on this tab starts clean
      location.href = '/cdn-cgi/access/logout'
    }, 15_000)
    return () => { clearInterval(t); evs.forEach((e) => window.removeEventListener(e, seen)) }
  }, [me?.email])
  return (
    <span className="block text-xs text-sidebar-muted">
      {me?.profile ?? 'Household budget'}
      {me?.email && <> · <a href="/cdn-cgi/access/logout" className="underline hover:text-white" title={`Signed in as ${me.email}`}>Sign out</a></>}
    </span>
  )
}

function Placeholder({ label, golden }: { label: string; golden: string }) {
  return (
    <>
      <h1 className="text-[28px] leading-[1.29] font-semibold">{label}</h1>
      <p className="mt-2 text-muted-foreground">
        Not ported yet. Must match golden sections <code className="tnum">{golden}</code>.
      </p>
    </>
  )
}

export default function App() {
  return (
    <BrowserRouter>
      <a href="#main" className="sr-only focus:not-sr-only focus:absolute focus:z-10 focus:rounded-lg focus:bg-card focus:p-3">
        Skip to content
      </a>
      <div className="min-h-screen md:grid md:grid-cols-[256px_1fr]">
        <nav aria-label="Main" className="bg-sidebar text-sidebar-foreground md:sticky md:top-0 md:h-screen md:overflow-y-auto">
          <div className="flex items-center gap-3 px-5 py-4 md:py-6">
            <span aria-hidden="true" className="grid size-10 place-items-center rounded-xl bg-gradient-to-br from-primary to-secondary text-white shadow-pop"><Wallet className="size-5" /></span>
            <span><span className="block text-base leading-tight font-bold text-white">Family Finance</span><ProfileName /></span>
          </div>
          <div className="flex gap-1 overflow-x-auto px-3 pb-3 md:block md:space-y-6 md:overflow-visible md:px-3 md:pb-6">
            {[...new Set(PAGES.map((p) => p.group))].map((group) => (
              <div key={group} className="flex shrink-0 gap-1 md:block">
                <p className="hidden px-3 pb-1 text-[11px] font-semibold tracking-wider text-sidebar-muted uppercase md:block">{group}</p>
                <ul className="flex gap-1 md:block md:space-y-0.5">
                  {PAGES.filter((p) => p.group === group).map(({ path, label, icon: Icon }) => (
                    <li key={path} className="shrink-0">
                      <NavLink
                        to={path}
                        end
                        className={({ isActive }) =>
                          `flex min-h-11 items-center gap-3 rounded-xl px-3 text-sm whitespace-nowrap transition-colors hover:bg-white/10 hover:text-white ${
                            isActive ? 'bg-white/10 font-semibold text-white shadow-[inset_3px_0_0_var(--color-primary-tint)]' : ''
                          }`
                        }
                      >
                        <Icon aria-hidden="true" className="size-[18px]" />
                        {label}
                      </NavLink>
                    </li>
                  ))}
                </ul>
              </div>
            ))}
          </div>
        </nav>
        <main id="main" className="mx-auto w-full max-w-[1280px] p-5 md:p-10">
          <StaleBanner />
          <Suspense fallback={<p role="status">Loading…</p>}>
          <Routes>
            {PAGES.map(({ path, label, golden }) => (
              <Route key={path} path={path} element={path === '/net-worth' ? <NetWorthPage /> : path === '/' ? <OverviewPage /> : path === '/monthly' ? <MonthlySummaryPage /> : path === '/categories' ? <CategoryPage /> : path === '/trends' ? <TrendsPage /> : path === '/comparison' ? <ComparisonPage /> : path === '/inputs' ? <InputsPage /> : path === '/transactions' ? <TransactionsPage /> : path === '/trips' ? <TripsPage /> : <Placeholder label={label} golden={golden} />} />
            ))}
          </Routes>
          </Suspense>
        </main>
      </div>
    </BrowserRouter>
  )
}
