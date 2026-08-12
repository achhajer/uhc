-- =============================================================
-- Benefits & Coverage Voice Agent — Database Schema
-- Run this in the Supabase SQL editor (or via psql) once.
-- =============================================================

-- ----------------------------------------------------------------
-- 1. plans
-- ----------------------------------------------------------------
CREATE SCHEMA IF NOT EXISTS extensions;
CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA extensions;

CREATE TABLE IF NOT EXISTS plans (
    plan_id               SERIAL PRIMARY KEY,
    plan_code             TEXT        NOT NULL UNIQUE,
    plan_name             TEXT        NOT NULL,
    plan_year             INT         NOT NULL,
    effective_date        DATE        NOT NULL,
    termination_date      DATE,
    is_active             BOOLEAN     NOT NULL DEFAULT TRUE,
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

-- ----------------------------------------------------------------
-- 10. plan_documents
-- ----------------------------------------------------------------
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

CREATE INDEX IF NOT EXISTS idx_plan_docs_plan
    ON plan_documents(plan_id, is_active);

-- ----------------------------------------------------------------
-- 11. plan_document_chunks
-- ----------------------------------------------------------------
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

CREATE INDEX IF NOT EXISTS idx_plan_chunks_plan
    ON plan_document_chunks(plan_id);

CREATE INDEX IF NOT EXISTS idx_plan_chunks_document
    ON plan_document_chunks(document_id);

CREATE INDEX IF NOT EXISTS idx_plan_chunks_fts
    ON plan_document_chunks USING GIN(fts);

CREATE INDEX IF NOT EXISTS idx_plan_chunks_embedding_hnsw
    ON plan_document_chunks
    USING hnsw (embedding extensions.vector_cosine_ops);

-- ----------------------------------------------------------------
-- 12. plan-scoped hybrid retrieval
-- ----------------------------------------------------------------
CREATE OR REPLACE FUNCTION public.hybrid_search_plan_chunks(
    filter_plan_id    INT,
    query_text        TEXT,
    query_embedding   extensions.vector(768),
    match_count       INT DEFAULT 6,
    semantic_weight   REAL DEFAULT 0.70,
    keyword_weight    REAL DEFAULT 0.30
)
RETURNS TABLE (
    chunk_id            BIGINT,
    document_id         BIGINT,
    plan_id             INT,
    plan_code           TEXT,
    section_title       TEXT,
    subsection_title    TEXT,
    page_start          INT,
    page_end            INT,
    chunk_index         INT,
    content             TEXT,
    embedding_text      TEXT,
    token_count         INT,
    metadata            JSONB,
    content_hash        TEXT,
    document_is_active  BOOLEAN,
    semantic_score      REAL,
    keyword_score       REAL,
    fused_score         REAL,
    semantic_rank       BIGINT,
    keyword_rank        BIGINT
)
LANGUAGE SQL
STABLE
AS $$
WITH eligible AS (
    SELECT
        c.chunk_id,
        c.document_id,
        c.plan_id,
        c.plan_code,
        c.section_title,
        c.subsection_title,
        c.page_start,
        c.page_end,
        c.chunk_index,
        c.content,
        c.embedding_text,
        c.token_count,
        c.metadata,
        c.content_hash,
        c.fts,
        c.embedding,
        d.is_active AS document_is_active
    FROM public.plan_document_chunks AS c
    JOIN public.plan_documents AS d
      ON d.document_id = c.document_id
     AND d.plan_id = filter_plan_id
    WHERE c.plan_id = filter_plan_id
      AND d.is_active = TRUE
      AND (d.effective_date IS NULL OR d.effective_date <= CURRENT_DATE)
      AND (d.termination_date IS NULL OR d.termination_date >= CURRENT_DATE)
),
semantic_ranked AS (
    SELECT
        e.chunk_id,
        (1 - (e.embedding <=> query_embedding))::REAL AS semantic_score,
        ROW_NUMBER() OVER (
            ORDER BY e.embedding <=> query_embedding, e.chunk_id
        ) AS semantic_rank
    FROM eligible AS e
    WHERE e.embedding IS NOT NULL
    ORDER BY e.embedding <=> query_embedding, e.chunk_id
    LIMIT GREATEST(match_count, 1)
),
keyword_ranked AS (
    SELECT
        e.chunk_id,
        ts_rank_cd(
            e.fts,
            websearch_to_tsquery('english', COALESCE(query_text, ''))
        )::REAL AS keyword_score,
        ROW_NUMBER() OVER (
            ORDER BY
                ts_rank_cd(
                    e.fts,
                    websearch_to_tsquery('english', COALESCE(query_text, ''))
                ) DESC,
                e.chunk_id
        ) AS keyword_rank
    FROM eligible AS e
    WHERE NULLIF(BTRIM(COALESCE(query_text, '')), '') IS NOT NULL
      AND e.fts @@ websearch_to_tsquery(
          'english',
          COALESCE(query_text, '')
      )
    ORDER BY keyword_score DESC, e.chunk_id
    LIMIT GREATEST(match_count, 1)
),
rank_keys AS (
    SELECT chunk_id FROM semantic_ranked
    UNION
    SELECT chunk_id FROM keyword_ranked
)
SELECT
    e.chunk_id,
    e.document_id,
    e.plan_id,
    e.plan_code,
    e.section_title,
    e.subsection_title,
    e.page_start,
    e.page_end,
    e.chunk_index,
    e.content,
    e.embedding_text,
    e.token_count,
    e.metadata,
    e.content_hash,
    e.document_is_active,
    COALESCE(s.semantic_score, 0)::REAL AS semantic_score,
    COALESCE(k.keyword_score, 0)::REAL AS keyword_score,
    (
        COALESCE(semantic_weight, 0)::DOUBLE PRECISION
            / (60 + COALESCE(s.semantic_rank, 100000))
        + COALESCE(keyword_weight, 0)::DOUBLE PRECISION
            / (60 + COALESCE(k.keyword_rank, 100000))
    )::REAL AS fused_score,
    s.semantic_rank,
    k.keyword_rank
FROM eligible AS e
JOIN rank_keys AS r ON r.chunk_id = e.chunk_id
LEFT JOIN semantic_ranked AS s ON s.chunk_id = e.chunk_id
LEFT JOIN keyword_ranked AS k ON k.chunk_id = e.chunk_id
ORDER BY fused_score DESC, e.chunk_id
LIMIT GREATEST(match_count, 1);
$$;

REVOKE EXECUTE ON FUNCTION public.hybrid_search_plan_chunks(
    INT, TEXT, extensions.vector(768), INT, REAL, REAL
) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION public.hybrid_search_plan_chunks(
    INT, TEXT, extensions.vector(768), INT, REAL, REAL
) TO service_role;
