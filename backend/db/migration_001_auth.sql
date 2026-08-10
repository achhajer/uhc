-- =============================================================
-- Benefits & Coverage Voice Agent — Migration 001
-- Add conversational authentication fields to members & sessions
-- Run this in the Supabase SQL Editor for existing databases.
-- =============================================================

ALTER TABLE members ADD COLUMN IF NOT EXISTS last4_ssn VARCHAR(4);
ALTER TABLE members ADD COLUMN IF NOT EXISTS birth_year INT;

ALTER TABLE conversation_sessions ALTER COLUMN member_id DROP NOT NULL;
ALTER TABLE conversation_sessions ALTER COLUMN authenticated SET DEFAULT FALSE;
ALTER TABLE conversation_sessions ADD COLUMN IF NOT EXISTS auth_attempts INT NOT NULL DEFAULT 0;
