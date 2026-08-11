-- =============================================================
-- Benefits & Coverage Voice Agent — Database Schema
-- Run this in the Supabase SQL editor (or via psql) once.
-- =============================================================

-- ----------------------------------------------------------------
-- 1. plans
-- ----------------------------------------------------------------
CREATE TABLE IF NOT EXISTS plans (
    plan_id               SERIAL PRIMARY KEY,
    plan_name             TEXT        NOT NULL,
    deductible_total      NUMERIC(10,2) NOT NULL,   -- annual deductible ($)
    oop_max               NUMERIC(10,2) NOT NULL,   -- out-of-pocket max ($)
    default_coinsurance_pct NUMERIC(5,2) NOT NULL,  -- e.g. 20.00 = 20 %
    specialist_copay      NUMERIC(10,2) NOT NULL,   -- flat copay after deductible ($)
    pcp_copay             NUMERIC(10,2) NOT NULL
);

-- ----------------------------------------------------------------
-- 2. members
-- ----------------------------------------------------------------
CREATE TABLE IF NOT EXISTS members (
    member_id        SERIAL PRIMARY KEY,
    name             TEXT        NOT NULL,
    email            TEXT        NOT NULL UNIQUE,
    plan_id          INT         NOT NULL REFERENCES plans(plan_id),
    deductible_met   NUMERIC(10,2) NOT NULL DEFAULT 0,  -- amount applied so far ($)
    oop_met          NUMERIC(10,2) NOT NULL DEFAULT 0,  -- OOP spend so far ($)
    preferred_city   TEXT        NOT NULL,
    last4_ssn        VARCHAR(4)  NOT NULL,
    birth_year       INT         NOT NULL
);

-- ----------------------------------------------------------------
-- 3. symptom_specialty_map
-- ----------------------------------------------------------------
CREATE TABLE IF NOT EXISTS symptom_specialty_map (
    id               SERIAL PRIMARY KEY,
    keyword          TEXT        NOT NULL,   -- lower-case phrase to match
    specialty        TEXT        NOT NULL,   -- target specialist type
    is_emergency     BOOLEAN     NOT NULL DEFAULT FALSE
);

CREATE INDEX IF NOT EXISTS idx_ssm_keyword ON symptom_specialty_map(keyword);

-- ----------------------------------------------------------------
-- 4. providers
-- ----------------------------------------------------------------
CREATE TABLE IF NOT EXISTS providers (
    provider_id  SERIAL PRIMARY KEY,
    name         TEXT    NOT NULL,
    specialty    TEXT    NOT NULL,
    city         TEXT    NOT NULL,
    address      TEXT    NOT NULL,
    is_optum     BOOLEAN NOT NULL DEFAULT FALSE,
    in_network   BOOLEAN NOT NULL DEFAULT TRUE
);

-- ----------------------------------------------------------------
-- 5. procedures
-- ----------------------------------------------------------------
CREATE TABLE IF NOT EXISTS procedures (
    procedure_code   TEXT PRIMARY KEY,   -- e.g. 'CPT-99213'
    description      TEXT    NOT NULL,
    category         TEXT    NOT NULL,   -- e.g. 'Office Visit', 'Imaging', 'Surgery'
    requires_preauth BOOLEAN NOT NULL DEFAULT FALSE
);

-- ----------------------------------------------------------------
-- 5b. procedure_aliases
-- ----------------------------------------------------------------
CREATE TABLE IF NOT EXISTS procedure_aliases (
    id              SERIAL PRIMARY KEY,
    alias_text      TEXT NOT NULL,
    procedure_code  TEXT NOT NULL REFERENCES procedures(procedure_code)
        ON DELETE CASCADE
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_procedure_alias_unique
    ON procedure_aliases(LOWER(alias_text));

-- ----------------------------------------------------------------
-- 6. plan_coverage_rules
-- ----------------------------------------------------------------
CREATE TABLE IF NOT EXISTS plan_coverage_rules (
    id                  SERIAL PRIMARY KEY,
    plan_id             INT     NOT NULL REFERENCES plans(plan_id),
    procedure_code      TEXT    NOT NULL REFERENCES procedures(procedure_code),
    is_covered          BOOLEAN NOT NULL DEFAULT TRUE,
    copay_override      NUMERIC(10,2),   -- NULL → use plan default
    coinsurance_override NUMERIC(5,2),  -- NULL → use plan default
    UNIQUE (plan_id, procedure_code)
);

-- ----------------------------------------------------------------
-- 7. appointment_slots
-- ----------------------------------------------------------------
CREATE TABLE IF NOT EXISTS appointment_slots (
    slot_id     SERIAL PRIMARY KEY,
    provider_id INT       NOT NULL REFERENCES providers(provider_id),
    datetime    TIMESTAMPTZ NOT NULL,
    is_booked   BOOLEAN   NOT NULL DEFAULT FALSE
);

CREATE INDEX IF NOT EXISTS idx_slots_provider_dt
    ON appointment_slots(provider_id, datetime);

-- A confirmed booking is claimed through migration_004's database function.

-- ----------------------------------------------------------------
-- 8. appointments
-- ----------------------------------------------------------------
CREATE TABLE IF NOT EXISTS appointments (
    appointment_id SERIAL PRIMARY KEY,
    member_id      INT    NOT NULL REFERENCES members(member_id),
    provider_id    INT    NOT NULL REFERENCES providers(provider_id),
    slot_id        INT    NOT NULL REFERENCES appointment_slots(slot_id),
    procedure_code TEXT   REFERENCES procedures(procedure_code),
    status         TEXT   NOT NULL DEFAULT 'scheduled'
        CHECK (status IN ('scheduled', 'completed', 'cancelled'))
);

-- ----------------------------------------------------------------
-- 9. conversation_sessions
-- ----------------------------------------------------------------
CREATE TABLE IF NOT EXISTS conversation_sessions (
    session_id      SERIAL PRIMARY KEY,
    member_id       INT         REFERENCES members(member_id),  -- nullable until auth
    authenticated   BOOLEAN     NOT NULL DEFAULT FALSE,
    auth_attempts   INT         NOT NULL DEFAULT 0,
    transcript_json JSONB       NOT NULL DEFAULT '[]'::jsonb,
    state_json      JSONB       NOT NULL DEFAULT '{}'::jsonb,
    started_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
