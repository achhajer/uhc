-- =============================================================
-- Benefits & Coverage Voice Agent — Migration 002
-- Persist structured workflow state for existing sessions.
-- =============================================================

ALTER TABLE conversation_sessions
ADD COLUMN IF NOT EXISTS state_json JSONB
NOT NULL DEFAULT '{}'::jsonb;
