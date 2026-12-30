/** One expense row as the screens use it (a filtered, categorized transaction). `Date` is an ISO string; only its first 10 characters matter. */
export type Expense = { Date: string; Amount: number; Enhanced_Category: string | null; Prepaid?: boolean } // Prepaid: one month's part of a charge paid up front

/** A categorized expense with its merchant text and subcategory (the Expense by Category screen). */
export type Txn = Expense & { Description: string; Sub_Category: string | null }
