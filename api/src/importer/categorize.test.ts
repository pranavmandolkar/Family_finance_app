import { readFileSync } from 'node:fs'
import { expect, test } from 'vitest'
import golden from '../../../golden/expected.json'
import { categorizer, RuleError, type Mapping, type Rule } from './categorize'
import { parseCsv } from './csv'

// Replays the Python app's recorded output (golden/expected.json). The rules and mappings below are the ones golden.py feeds the app.
const G = golden as unknown as Record<string, any>
const rule = (pattern: string, category: string | null, subcategory: string | null): Rule => ({ pattern, category, subcategory })

test('rule semantics: patterns are regexes, and category and sub-category each take their own first rule', () => {
  const rules = [rule('UBER *TRIP', 'Cat1', 'Sub1'), rule('AMZN*MKTP', 'Cat2', 'Sub2'), rule('AMAZON.COM', 'Cat3', 'Sub3'),
    rule('LYFT', 'Cat4', null), rule('LYFT RIDE', 'Cat5', 'Sub5'), rule('SHELL', null, 'OnlySub')]
  const run = categorizer(rules, [])
  for (const want of G.catmgmt_rule_semantics as { Description: string; New_Category: string | null; Sub_Category: string | null }[]) {
    const got = run(want.Description, null)
    expect([want.Description, got.enhancedCategory === 'Other' ? null : got.enhancedCategory, got.subCategory === 'General' ? null : got.subCategory])
      .toEqual([want.Description, want.New_Category, want.Sub_Category])
  }
})

test('the whole pipeline: group, vendor rules, manual mappings (exact, last wins, blanks override)', () => {
  const run = categorizer(
    [rule('LYFT', 'Transportation', 'Rideshare'), rule('UBER', 'Transportation', null), rule('COFFEE', 'Dining', 'Cafes'), rule('AMAZON', 'Shopping', 'Online')],
    [{ description: 'Lyft ride', category: 'Transit', subcategory: 'Rides' }, { description: 'AMAZON MKTP', category: 'Shopping', subcategory: 'Gadgets' },
      { description: 'UBER EATS', category: null, subcategory: null }, { description: 'COFFEE', category: 'Groceries', subcategory: 'Beans' },
      { description: 'COFFEE', category: 'Cafes & Bars', subcategory: 'Latte' }] as Mapping[],
  )
  const table = G.catmgmt_enhanced_semantics as { Description: string; Category: string | null; 'Category Group': string; Enhanced_Category: string; Sub_Category: string }[]
  expect(table).toHaveLength(8)
  for (const want of table) {
    const got = run(want.Description, want.Category)
    expect([want.Description, got.categoryGroup, got.enhancedCategory, got.subCategory])
      .toEqual([want.Description, want['Category Group'], want.Enhanced_Category, want.Sub_Category])
  }
})

test('an unreadable rule stops the categorizing instead of being skipped', () => {
  expect(() => categorizer([rule('(', 'Bad', 'Regex')], [])).toThrow(RuleError)
})

test('a missing description matches no rule and no mapping', () => {
  expect(categorizer([rule('.', 'X', 'Y')], [{ description: 'a', category: 'Z', subcategory: 'W' }])(null, 'Dining'))
    .toEqual({ categoryGroup: 'Food & Dining', enhancedCategory: 'Food & Dining', subCategory: 'General', ruleCategory: null, ruleSubCategory: null })
})

test('the committed rule files read cleanly and compile', () => {
  const read = (f: string) => parseCsv(readFileSync(new URL(`../../../Budget_101/core_app_data/${f}`, import.meta.url), 'utf8'))
  const rules = read('vendor_rules.csv').rows.map((r) => rule(r.vendor_pattern!, r.category, r.subcategory))
  expect(rules.length).toBeGreaterThan(50)
  expect(() => categorizer(rules, [])).not.toThrow()
})
