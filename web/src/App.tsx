import { lazy, Suspense } from 'react'
import { BrowserRouter, NavLink, Route, Routes } from 'react-router-dom'
import {
  ArrowLeftRight, BarChart3, CalendarDays, GitCompare, Landmark, LayoutDashboard, PieChart, SlidersHorizontal,
  type LucideIcon,
} from 'lucide-react'

const TransactionsPage = lazy(() => import('@/features/transactions/TransactionsPage'))
const InputsPage = lazy(() => import('@/features/inputs/InputsPage'))
const ComparisonPage = lazy(() => import('@/features/comparison/ComparisonPage'))
const TrendsPage = lazy(() => import('@/features/trends/TrendsPage'))
const CategoryPage = lazy(() => import('@/features/category/CategoryPage'))
const MonthlySummaryPage = lazy(() => import('@/features/monthly/MonthlySummaryPage'))
const OverviewPage = lazy(() => import('@/features/overview/OverviewPage'))
const NetWorthPage = lazy(() => import('@/features/net-worth/NetWorthPage')) // keeps Recharts out of the first load

// One entry per Streamlit tab. `golden` = the golden/expected.json sections the port must reproduce.
const PAGES: { path: string; label: string; icon: LucideIcon; golden: string }[] = [
  { path: '/', label: 'Financial Overview', icon: LayoutDashboard, golden: 'overview_*' },
  { path: '/net-worth', label: 'Net Worth', icon: Landmark, golden: 'net_worth_*, simplefin_*' },
  { path: '/monthly', label: 'Monthly Expenses', icon: CalendarDays, golden: 'monthly_summary_*' },
  { path: '/categories', label: 'Expense by Category', icon: PieChart, golden: 'category_*' },
  { path: '/trends', label: 'Trends', icon: BarChart3, golden: 'trends_*' },
  { path: '/comparison', label: 'Category Comparison', icon: GitCompare, golden: 'comparison_*' },
  { path: '/transactions', label: 'Transactions', icon: ArrowLeftRight, golden: 'importer_*, catmgmt_*' },
  { path: '/inputs', label: 'Inputs & Budget', icon: SlidersHorizontal, golden: 'income_*, payments_*' },
]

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
      <a href="#main" className="sr-only focus:not-sr-only focus:absolute focus:z-10 focus:bg-card focus:p-3">
        Skip to content
      </a>
      <div className="min-h-screen md:grid md:grid-cols-[240px_1fr]">
        <nav aria-label="Main" className="border-b border-border md:border-r md:border-b-0">
          <div className="px-6 py-3 text-lg font-semibold text-primary md:py-5">Family Finance</div>
          <ul className="flex overflow-x-auto md:block md:overflow-visible">
            {PAGES.map(({ path, label, icon: Icon }) => (
              <li key={path} className="shrink-0">
                <NavLink
                  to={path}
                  end
                  className={({ isActive }) =>
                    `flex min-h-11 items-center gap-3 px-6 text-sm whitespace-nowrap hover:bg-primary/5 md:border-l-4 ${
                      isActive ? 'font-semibold text-primary md:border-primary' : 'text-foreground md:border-transparent'
                    }`
                  }
                >
                  <Icon aria-hidden="true" className="size-4" />
                  {label}
                </NavLink>
              </li>
            ))}
          </ul>
        </nav>
        <main id="main" className="p-6 md:p-8">
          <Suspense fallback={<p role="status">Loading…</p>}>
          <Routes>
            {PAGES.map(({ path, label, golden }) => (
              <Route key={path} path={path} element={path === '/net-worth' ? <NetWorthPage /> : path === '/' ? <OverviewPage /> : path === '/monthly' ? <MonthlySummaryPage /> : path === '/categories' ? <CategoryPage /> : path === '/trends' ? <TrendsPage /> : path === '/comparison' ? <ComparisonPage /> : path === '/inputs' ? <InputsPage /> : path === '/transactions' ? <TransactionsPage /> : <Placeholder label={label} golden={golden} />} />
            ))}
          </Routes>
          </Suspense>
        </main>
      </div>
    </BrowserRouter>
  )
}
