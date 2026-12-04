// Port of enhanced_categorize_transactions (Expense_app.py): the bank's category -> a "Category Group", then vendor rules, then manual mappings.
// Verified against the recorded catmgmt_* sections by categorize.test.ts.

export type Rule = { pattern: string; category: string | null; subcategory: string | null }
/** One row of the manual mapping file (Description, Changed_Category, Changed_Sub-Category). */
export type Mapping = { description: string; category: string | null; subcategory: string | null }
/** `ruleCategory` / `ruleSubCategory` are what the rules and mappings gave (the app's New_Category / Sub_Category before the fallbacks); null = nothing matched. */
export type Categorized = { categoryGroup: string; enhancedCategory: string; subCategory: string; ruleCategory: string | null; ruleSubCategory: string | null }
export class RuleError extends Error {}

const GROUPS: Record<string, string> = {
  Restaurants: 'Food & Dining', Dining: 'Food & Dining', Supermarkets: 'Groceries', Grocery: 'Groceries',
  Merchandise: 'Shopping', Shopping: 'Shopping', Utilities: 'Utilities', Services: 'Services', 'Phone/Cable': 'Utilities',
  'Gas/Automotive': 'Transportation', Automotive: 'Transportation', Gas: 'Transportation', Lodging: 'Housing', Rent: 'Housing', Insurance: 'Insurance',
  'Payments and Credits': 'Payments', 'Payment/Credit': 'Payments', 'Awards and Rebate Credits': 'Payments',
}
/** Rows in these groups are transfers between your own accounts, not spending (TRANSFER_CATEGORIES in the app). */
export const TRANSFER_CATEGORIES = new Set(['Payments', 'Payment/Credit'])

/**
 * Rules are regular expressions matched anywhere in the description, ignoring case, so a "*" or "." in a pattern is a regex symbol
 * ("UBER *TRIP" matches "UBERTRIP" but not "UBER *TRIP"; app behaviour, recorded). The category and the sub-category each take the FIRST rule
 * that has one for it. A manual mapping (exact description, the last one for a description wins) then overrides both, even with blanks.
 * An unreadable pattern raises RuleError: the old app stopped the whole upload there too, and nothing is half-saved.
 */
export function categorizer(rules: Rule[], mappings: Mapping[]) {
  const compiled = rules.map((r) => {
    try { return { re: new RegExp(r.pattern, 'i'), r } } catch { throw new RuleError(`The vendor rule "${r.pattern}" is not a valid pattern.`) }
  })
  const manual = new Map(mappings.map((m) => [m.description, m]))
  return (description: string | null, bankCategory: string | null): Categorized => {
    const categoryGroup = (bankCategory !== null && GROUPS[bankCategory]) || 'Other'
    let category: string | null = null, sub: string | null = null
    if (description !== null)
      for (const { re, r } of compiled)
        if (re.test(description)) { category ??= r.category; sub ??= r.subcategory }
    const m = description === null ? undefined : manual.get(description)
    if (m) { category = m.category; sub = m.subcategory }
    return { categoryGroup, enhancedCategory: category ?? categoryGroup, subCategory: sub ?? 'General', ruleCategory: category, ruleSubCategory: sub }
  }
}

/** The app's filter_expenses_only for one row: a positive amount that is not a return and not a transfer between your own accounts. */
export const isExpense = (cents: number, isReturn: boolean, c: Pick<Categorized, 'categoryGroup' | 'enhancedCategory'>) =>
  cents > 0 && !isReturn && !TRANSFER_CATEGORIES.has(c.enhancedCategory) && !TRANSFER_CATEGORIES.has(c.categoryGroup)
