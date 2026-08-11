-- =============================================================
-- Benefits & Coverage Voice Agent — Migration 003
-- Deterministic natural-language procedure aliases.
-- =============================================================

CREATE TABLE IF NOT EXISTS procedure_aliases (
    id SERIAL PRIMARY KEY,
    alias_text TEXT NOT NULL,
    procedure_code TEXT NOT NULL
        REFERENCES procedures(procedure_code)
        ON DELETE CASCADE
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_procedure_alias_unique
ON procedure_aliases(LOWER(alias_text));
