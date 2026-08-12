-- =============================================================
-- Benefits & Coverage Voice Agent â€” Migration 006
-- Add Supabase/pgvector storage for plan-scoped knowledge.
-- Documents are plan-level data only; member data never belongs here.
-- Run this in the Supabase SQL editor for existing databases.
-- =============================================================

CREATE SCHEMA IF NOT EXISTS extensions;
CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA extensions;

CREATE TABLE IF NOT EXISTS plan_documents (
    document_id       BIGSERIAL PRIMARY KEY,
    plan_id           INT NOT NULL REFERENCES plans(plan_id) ON DELETE CASCADE,
    plan_code         TEXT NOT NULL,
    title             TEXT NOT NULL,
    document_type     TEXT NOT NULL,
    plan_year         INT,
    document_version  TEXT,
    effective_date    DATE,
    termination_date  DATE,
    source_path       TEXT,
    source_hash       TEXT,
    embedding_model   TEXT,
    embedding_dimension INT,
    is_active         BOOLEAN NOT NULL DEFAULT TRUE,
    ingested_at       TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS plan_document_chunks (
    chunk_id          BIGSERIAL PRIMARY KEY,
    document_id       BIGINT NOT NULL REFERENCES plan_documents(document_id) ON DELETE CASCADE,
    plan_id           INT NOT NULL REFERENCES plans(plan_id) ON DELETE CASCADE,
    plan_code         TEXT NOT NULL,
    section_title     TEXT,
    subsection_title  TEXT,
    page_start        INT,
    page_end          INT,
    chunk_index       INT NOT NULL,
    content           TEXT NOT NULL,
    embedding_text    TEXT,
    token_count       INT,
    metadata          JSONB NOT NULL DEFAULT '{}'::jsonb,
    content_hash      TEXT,
    fts               TSVECTOR GENERATED ALWAYS AS (to_tsvector('english', content)) STORED,
    embedding         extensions.vector(768),
    created_at        TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE(document_id, chunk_index)
);

CREATE INDEX IF NOT EXISTS idx_plan_docs_plan
    ON plan_documents(plan_id, is_active);

CREATE INDEX IF NOT EXISTS idx_plan_chunks_plan
    ON plan_document_chunks(plan_id);

CREATE INDEX IF NOT EXISTS idx_plan_chunks_document
    ON plan_document_chunks(document_id);

CREATE INDEX IF NOT EXISTS idx_plan_chunks_fts
    ON plan_document_chunks USING GIN(fts);

-- Exact filtered vector search is sufficient for the small prototype. HNSW
-- is added now so the same schema can scale without changing the API later.
CREATE INDEX IF NOT EXISTS idx_plan_chunks_embedding_hnsw
    ON plan_document_chunks
    USING hnsw (embedding extensions.vector_cosine_ops);
