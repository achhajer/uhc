-- =============================================================
-- Benefits & Coverage Voice Agent â€” Migration 005
-- Add stable, versioned identity fields to plans.
-- Run this in the Supabase SQL editor for existing databases.
-- =============================================================

ALTER TABLE plans ADD COLUMN IF NOT EXISTS plan_code TEXT;
ALTER TABLE plans ADD COLUMN IF NOT EXISTS plan_year INT;
ALTER TABLE plans ADD COLUMN IF NOT EXISTS effective_date DATE;
ALTER TABLE plans ADD COLUMN IF NOT EXISTS termination_date DATE;
ALTER TABLE plans ADD COLUMN IF NOT EXISTS is_active BOOLEAN;

-- The checked-in prototype data represents 2026 Arizona demo plans. Preserve
-- any identity values already supplied by a deployment, and give older rows
-- deterministic codes when they predate this migration.
UPDATE plans
SET plan_code = CASE plan_name
    WHEN 'UHC Choice Plus Bronze' THEN 'UHC-CHOICE-BRONZE-2026-AZ'
    WHEN 'UHC Choice Plus Silver' THEN 'UHC-CHOICE-SILVER-2026-AZ'
    WHEN 'UHC Navigate Gold' THEN 'UHC-NAV-GOLD-2026-AZ'
    WHEN 'UHC Essential HMO' THEN 'UHC-ESSENTIAL-HMO-2026-AZ'
    WHEN 'UHC Choice Plus Platinum' THEN 'UHC-CHOICE-PLATINUM-2026-AZ'
    ELSE 'UHC-PLAN-' || LPAD(plan_id::TEXT, 6, '0')
END
WHERE plan_code IS NULL OR BTRIM(plan_code) = '';

UPDATE plans
SET plan_year = COALESCE(plan_year, 2026),
    effective_date = COALESCE(effective_date, DATE '2026-01-01'),
    is_active = COALESCE(is_active, TRUE);

ALTER TABLE plans ALTER COLUMN plan_code SET NOT NULL;
ALTER TABLE plans ALTER COLUMN plan_year SET NOT NULL;
ALTER TABLE plans ALTER COLUMN effective_date SET NOT NULL;
ALTER TABLE plans ALTER COLUMN is_active SET NOT NULL;
ALTER TABLE plans ALTER COLUMN is_active SET DEFAULT TRUE;

CREATE UNIQUE INDEX IF NOT EXISTS idx_plans_plan_code
    ON plans(plan_code);

CREATE INDEX IF NOT EXISTS idx_plans_active
    ON plans(plan_id, is_active);
