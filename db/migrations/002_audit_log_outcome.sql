-- 002: record the outcome of each audited action.
--
-- The audit log was created without an outcome column, so a denied access and
-- a granted access were indistinguishable in the log. This adds the column
-- and backfills the existing rows as 'success', which is what they were: the
-- logging code only wrote the row after the action had been permitted.

ALTER TABLE audit_log ADD COLUMN IF NOT EXISTS outcome VARCHAR(20) NOT NULL DEFAULT 'success';

-- Keep the outcome constrained to the values the application writes.
DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint WHERE conname = 'audit_log_outcome_check'
    ) THEN
        ALTER TABLE audit_log
            ADD CONSTRAINT audit_log_outcome_check
            CHECK (outcome IN ('success', 'denied', 'error'));
    END IF;
END $$;
