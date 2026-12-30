-- What an expense was for on a trip (Food & drinks, Activities, ...), only when someone picked it by hand. NULL = the screen works it out (web/src/features/trips/kinds.ts).
ALTER TABLE trip_expenses ADD COLUMN kind TEXT;
