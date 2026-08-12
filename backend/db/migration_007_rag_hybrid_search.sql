-- =============================================================
-- Benefits & Coverage Voice Agent — Migration 007
-- Plan-filtered vector + full-text retrieval with deterministic RRF.
-- Run this in the Supabase SQL editor after migrations 005 and 006.
-- =============================================================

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
    -- The plan predicate is inherited from eligible and is intentionally
    -- retained in this branch through the filtered source relation.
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

-- Retrieval is server-only. The browser and LLM never receive permission to
-- invoke a plan-id-parameterized RPC directly.
REVOKE EXECUTE ON FUNCTION public.hybrid_search_plan_chunks(
    INT, TEXT, extensions.vector(768), INT, REAL, REAL
) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION public.hybrid_search_plan_chunks(
    INT, TEXT, extensions.vector(768), INT, REAL, REAL
) TO service_role;
