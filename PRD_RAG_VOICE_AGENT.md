# Product Requirements Document
# Plan-Scoped RAG Upgrade for the UnitedHealthcare Benefits Voice Agent

**Repository:** `achhajer/uhc`  
**Product:** AI-powered UnitedHealthcare Benefits & Coverage Voice Agent  
**Primary use case:** Pre-service benefits and cost navigation  
**Primary interaction:** Voice-first, web-based member experience  
**Core technologies:** React/Vite, Browser Speech APIs, FastAPI, LangGraph, Gemini/Groq, Supabase PostgreSQL, pgvector  
**Implementation owner:** OpenAI Codex  
**PRD version:** 2.0 — RAG & Voice-Latency Upgrade  
**Priority:** High  
**Primary engineering constraint:** Accuracy and perceived voice latency are equally important.

---

## 1. Executive Summary

The existing application authenticates a healthcare member, identifies their insurance plan, and uses structured backend tools to answer questions about coverage, deductible, coinsurance, copays, estimated member cost, provider network, available appointment slots, and appointment booking.

The next version must add **Retrieval-Augmented Generation (RAG)** over plan-specific benefit documents.

The RAG system must allow the voice agent to answer questions that cannot be represented efficiently using only structured database columns, including benefit limitations, plan exclusions, prior-authorization requirements and explanations, referral requirements, network rules, site-of-service requirements, visit/frequency limits, rehabilitation limitations, plan definitions, emergency-care rules, benefit-specific conditions, and other detailed plan language.

The system must remain plan-specific, grounded, secure, deterministic for financial facts, and optimized for conversational latency.

The RAG system must **not** become the source of truth for exact member-specific financial or transactional facts.

---

## 2. Core Product Principle

```text
STRUCTURED MEMBER DATA
        +
STRUCTURED BENEFIT RULES
        +
PLAN DOCUMENT RAG
        ↓
LLM EXPLANATION
```

### Structured member data answers
- Who is the member?
- Which plan are they currently enrolled in?
- How much deductible have they met?
- How much OOP maximum have they met?
- What city are they in?

### Structured benefit tools answer
- Is CPT-73721 covered?
- What is the copay?
- What is the coinsurance?
- Does the structured rule mark prior authorization?
- Is this provider in network?
- Which appointment slots are actually available?

### RAG answers
- What limitations apply?
- What does the plan document say about authorization?
- Are there visit limits?
- Are there exceptions?
- Does a referral apply?
- What are the network conditions?
- What does a plan term mean?
- What additional conditions apply to the benefit?

### LLM responsibility
- Understand
- Clarify
- Orchestrate
- Explain
- Summarize

The LLM must never independently determine insurance benefits.

---

## 3. Current Repository Baseline

Codex must inspect the current repository before changing code.

The repository already contains a FastAPI backend, LangGraph agent, Supabase-backed tools, member authentication, plan lookup, specialist routing, coverage checks, cost estimation, provider discovery, appointment slot lookup, appointment booking, React/Vite voice UI, logging, and benchmark code.

The current seeded plans include:
- UHC Choice Plus Bronze
- UHC Choice Plus Silver
- UHC Navigate Gold

The RAG implementation must support these existing plans first.

Do not rebuild the application from scratch.

---

## 4. Product Scope

The primary use case remains:

> A UnitedHealthcare member contacts the AI assistant before obtaining a medical service and wants to understand whether the service is covered, what conditions apply, whether prior authorization or referral requirements exist, what they may pay, and optionally where they can receive the service in network.

RAG is an enhancement to this workflow, not a separate chatbot.

---

## 5. Example Target Conversation

Member:

> Is my knee MRI covered?

System:

```text
Authenticate member
        ↓
Resolve member plan
        ↓
Resolve knee MRI → CPT-73721
        ↓
Structured coverage lookup
        ↓
Covered = true
Coinsurance = 10%
Prior authorization = true
```

Member then asks:

> What exactly are the authorization requirements, and are there any limitations on where I can get it done?

This requires RAG:

```text
Authenticated plan:
UHC Navigate Gold
        ↓
Search ONLY Navigate Gold documents
        ↓
Retrieve:
Diagnostic Imaging
Prior Authorization
Network Rules
Site-of-Service Rules
        ↓
LLM synthesizes concise answer
```

The spoken answer should remain short. The UI may additionally show source sections/pages.

---

## 6. Non-Goals

Do not use this PRD to build:
- real UHC production integration,
- real PHI storage,
- real claims adjudication,
- automated medical diagnosis,
- automatic clinical prior-authorization decisions,
- pre-existing-disease waiting-period logic,
- prescription-drug adjudication,
- full claims appeals,
- a general medical chatbot,
- a general web-search system,
- RAG over provider availability,
- RAG over appointment state.

This remains a prototype.

---

## 7. Critical Rule: Do Not Run RAG on Every Turn

Because this is a voice-first application, unnecessary RAG adds delay.

The following turns should normally **not use RAG**:
- Hi
- Yes
- No
- authentication digits
- birth year
- What is my deductible remaining?
- Find an orthopedic doctor
- Show me appointments
- Use the first doctor
- 9 AM works
- Confirm the appointment
- Cancel

RAG should run only when plan-document knowledge materially improves the answer.

---

## 8. RAG Routing Modes

### Path A — Structured-only fast path
Examples:
- What is my deductible remaining?
- Is knee MRI covered?
- What will an MRI cost me?
- Find an orthopedic doctor.
- Show Dr. Mitchell's appointments.

Flow:
```text
Question
↓
Structured tools
↓
LLM/template response
```

No embedding. No vector search.

### Path B — RAG knowledge path
Examples:
- What limits apply to physical therapy?
- What does my plan say about referrals?
- Are there restrictions on MRI facilities?
- What does prior authorization mean under my plan?
- Are cosmetic procedures excluded?
- Does the plan limit therapy visits?

Flow:
```text
Question
↓
Authenticated plan
↓
Plan-scoped retrieval
↓
LLM explanation
```

### Path C — Mixed structured + RAG path
Examples:
- Is physical therapy covered, how much will I pay, and is there a limit on visits?
- Is an MRI covered, what will it cost, and where am I allowed to get it?

Flow:
```text
Question
↓
Structured tool calls
+
Plan-scoped RAG
↓
Combine evidence
↓
One final response generation
```

Where safe, independent work should run concurrently.

---

## 9. Latency-First Architecture

Do **not** make the common RAG path:

```text
LLM call #1
↓
LLM decides to call RAG
↓
Embedding
↓
Retrieval
↓
LLM call #2
↓
Final response
```

for obvious plan questions.

Preferred architecture:

```text
User speech completed
        ↓
Fast deterministic routing
        ↓
Retrieve required information
        ↓
ONE final generation call
        ↓
Stream response
        ↓
TTS
```

Agentic RAG may remain as a fallback for ambiguous cases.

---

## 10. Target Architecture

```text
                         MEMBER
                           │
                           ▼
                  Browser Speech-to-Text
                           │
                           ▼
                       FastAPI
                           │
                           ▼
                  Session Authentication
                           │
                  member_id + plan_id
                           │
                           ▼
                     Fast Router
                           │
          ┌────────────────┼────────────────┐
          │                │                │
          ▼                ▼                ▼
      Structured        Plan RAG       Transaction
        Tools              │               Tools
          │                │                │
 Coverage            Plan clauses      Providers
 Cost sharing        Exclusions        Slots
 Deductible          Limitations       Booking
 OOP balance         Referrals
                     Prior Auth
                     Network rules
          │                │
          └─────────┬──────┘
                    │
                    ▼
              Evidence Builder
                    │
                    ▼
              Response LLM
                    │
             streamed text
                    │
                    ▼
             Browser TTS
```

---

## 11. Mandatory Plan Isolation

This is a P0 requirement.

The RAG subsystem must never search documents belonging to another member's plan.

The plan identity must come only from:

```text
authenticated session
↓
member_id
↓
member.plan_id
```

Never trust `plan_id` supplied by the browser, user, or LLM tool arguments.

Preferred internal function:

```python
retrieve_member_plan_context(
    session_id: str,
    query: str
)
```

---

## 12. Plan Identity Upgrade

Extend `plans` if the fields do not already exist.

Required logical fields:

```text
plan_id
plan_code
plan_name
plan_year
effective_date
termination_date
is_active
```

Example:

```text
plan_id: 3
plan_code: UHC-NAV-GOLD-2026-AZ
plan_name: UHC Navigate Gold
plan_year: 2026
effective_date: 2026-01-01
is_active: true
```

---

## 13. RAG Storage Migration

Use the next available migration number.

Suggested logical name:

```text
migration_00X_rag_plan_knowledge.sql
```

Enable pgvector if needed.

Create `plan_documents` and `plan_document_chunks`.

### plan_documents

```sql
CREATE TABLE IF NOT EXISTS plan_documents (
    document_id BIGSERIAL PRIMARY KEY,
    plan_id INT NOT NULL REFERENCES plans(plan_id) ON DELETE CASCADE,
    plan_code TEXT NOT NULL,
    title TEXT NOT NULL,
    document_type TEXT NOT NULL,
    plan_year INT,
    document_version TEXT,
    effective_date DATE,
    termination_date DATE,
    source_path TEXT,
    source_hash TEXT,
    embedding_model TEXT,
    embedding_dimension INT,
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    ingested_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
```

### plan_document_chunks

Prototype default embedding dimension: `768`.

```sql
CREATE TABLE IF NOT EXISTS plan_document_chunks (
    chunk_id BIGSERIAL PRIMARY KEY,
    document_id BIGINT NOT NULL REFERENCES plan_documents(document_id) ON DELETE CASCADE,
    plan_id INT NOT NULL REFERENCES plans(plan_id) ON DELETE CASCADE,
    plan_code TEXT NOT NULL,
    section_title TEXT,
    subsection_title TEXT,
    page_start INT,
    page_end INT,
    chunk_index INT NOT NULL,
    content TEXT NOT NULL,
    embedding_text TEXT,
    token_count INT,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    content_hash TEXT,
    fts TSVECTOR GENERATED ALWAYS AS (to_tsvector('english', content)) STORED,
    embedding extensions.vector(768),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE(document_id, chunk_index)
);
```

If another embedding dimension is chosen, update schema/config consistently.

---

## 14. Indexes

```sql
CREATE INDEX IF NOT EXISTS idx_plan_docs_plan
ON plan_documents(plan_id, is_active);

CREATE INDEX IF NOT EXISTS idx_plan_chunks_plan
ON plan_document_chunks(plan_id);

CREATE INDEX IF NOT EXISTS idx_plan_chunks_document
ON plan_document_chunks(document_id);

CREATE INDEX IF NOT EXISTS idx_plan_chunks_fts
ON plan_document_chunks USING GIN(fts);
```

Optional/scalable vector index:

```sql
CREATE INDEX IF NOT EXISTS idx_plan_chunks_embedding_hnsw
ON plan_document_chunks
USING hnsw (embedding vector_cosine_ops);
```

For very small prototype datasets, exact filtered vector search is acceptable.

---

## 15. Synthetic Plan Documents

Create:

```text
backend/plan_docs/
```

Initial files:

```text
choice_plus_bronze_2026.md
choice_plus_silver_2026.md
navigate_gold_2026.md
```

Mark every document clearly as synthetic/demo data.

Required sections:
- Plan Overview
- Deductible
- Out-of-Pocket Maximum
- Primary Care
- Specialist Care
- Diagnostic Imaging
- Laboratory Services
- Emergency Care
- Urgent Care
- Hospitalization
- Outpatient Surgery
- Physical Therapy
- Rehabilitation
- Mental Health
- Preventive Services
- Prior Authorization
- Referral Requirements
- Network Requirements
- Out-of-Network Rules
- Site-of-Service Requirements
- Benefit Limits
- Exclusions
- Claims
- Appeals
- Definitions

---

## 16. Structured Data and Plan Documents Must Match

If structured SQL says:

```text
Navigate Gold MRI coinsurance = 10%
```

the synthetic plan document must not say 20%.

Prefer a shared configuration source, or at minimum create automated consistency tests.

---

## 17. Source-of-Truth Precedence

### Priority 1 — Structured member/tool data
Authoritative for:
- member eligibility,
- deductible progress,
- OOP progress,
- exact coverage boolean,
- copay,
- coinsurance,
- provider network status,
- appointment availability,
- booking state.

### Priority 2 — Active plan document
Authoritative for:
- plan wording,
- limitations,
- exclusions,
- referral rules,
- authorization instructions,
- site-of-service conditions,
- network conditions,
- definitions.

### Priority 3 — LLM
Only synthesizes.

---

## 18. Conflict Handling

If structured data and RAG conflict on exact current values, structured data wins.

Log a conflict event such as:

```text
rag_structured_conflict = true
```

Never allow the LLM to choose an outdated or conflicting financial value from retrieved text.

---

## 19. RAG Package Structure

```text
backend/
├── rag/
│   ├── __init__.py
│   ├── config.py
│   ├── embeddings.py
│   ├── chunker.py
│   ├── ingest.py
│   ├── retriever.py
│   ├── router.py
│   ├── models.py
│   └── evaluation.py
│
├── plan_docs/
│   ├── choice_plus_bronze_2026.md
│   ├── choice_plus_silver_2026.md
│   └── navigate_gold_2026.md
```

---

## 20. Configuration

Centralize in `backend/rag/config.py`.

Suggested environment variables:

```text
RAG_ENABLED=true
RAG_EMBEDDING_PROVIDER=gemini
RAG_EMBEDDING_MODEL=gemini-embedding-2
RAG_EMBEDDING_DIMENSION=768
RAG_TOP_K=6
RAG_FINAL_CHUNKS=4
RAG_MAX_CONTEXT_TOKENS=1800
RAG_ENABLE_HYBRID_SEARCH=true
RAG_ENABLE_RERANKER=false
RAG_ENABLE_QUERY_REWRITE=false
RAG_TOTAL_BUDGET_MS=1500
RAG_EMBEDDING_TIMEOUT_MS=1000
RAG_DB_TIMEOUT_MS=500
```

---

## 21. Embedding Provider Interface

Use a configurable provider interface:

```python
class EmbeddingProvider:
    def embed_query(self, text: str) -> list[float]:
        ...

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        ...
```

Default can use Gemini embeddings, but retrieval logic must not be tightly coupled to Gemini.

---

## 22. Offline vs Online Embeddings

Plan-document embeddings must be generated offline during ingestion.

Never re-embed plan chunks during a live member call.

During a live query, generate only one query embedding when RAG is actually required.

---

## 23. Ingestion Pipeline

```text
Load document
↓
Parse sections
↓
Chunk by section
↓
Create embedding text
↓
Batch embeddings
↓
Bulk insert/update chunks
```

Support:

```bash
python -m rag.ingest --plan-code UHC-NAV-GOLD-2026-AZ --file plan_docs/navigate_gold_2026.md
```

and:

```bash
python -m rag.ingest --all
```

---

## 24. Idempotency

Re-running ingestion must not duplicate chunks.

Compute `source_hash` and `content_hash`.

If unchanged: skip re-embedding.

If changed: replace/update the version and prevent multiple unintended active versions.

---

## 25. Section-Aware Chunking

Do not chunk only by raw character count.

Preferred starting point:

```text
350–700 tokens/chunk
50–100 token overlap
```

Respect headings/subheadings.

Embedding text should include plan and section context.

---

## 26. Tables

Preserve table meaning by converting rows into retrieval-friendly statements.

Example:

```text
Benefit: MRI
Network: In network
Member cost sharing: 10 percent coinsurance
Prior authorization: Required
```

---

## 27. Retrieval API

Create:

```python
def retrieve_plan_context(*, session_id: str, query: str, top_k: int | None = None) -> RagResult:
    ...
```

The function must resolve `plan_id` internally from the authenticated session.

---

## 28. Retrieval Strategy

Combine:

```text
hard plan filter
+
semantic search
+
keyword/full-text search
+
lightweight rank fusion
```

No second LLM required.

Hybrid search is preferred because insurance queries contain both semantic language and exact codes/terms.

---

## 29. Plan-Filtered Hybrid Search RPC

Implement a Supabase/Postgres RPC conceptually like:

```text
hybrid_search_plan_chunks(
    filter_plan_id,
    query_text,
    query_embedding,
    match_count,
    semantic_weight,
    keyword_weight
)
```

Both semantic and keyword branches must filter:

```sql
WHERE plan_id = filter_plan_id
```

Also restrict to active/current document version.

---

## 30. Ranking

Start with reciprocal-rank fusion or deterministic weighted rank fusion.

Suggested:

```text
semantic top 10
+
keyword top 10
↓
rank fusion
↓
deduplicate
↓
top 4
```

Do not add an LLM reranker initially.

---

## 31. Context Budget

Default:

```text
~1,800 tokens maximum RAG context
```

Prefer 3–4 strong chunks over many weak chunks.

---

## 32. RAG Router

Create `backend/rag/router.py`.

```python
def classify_rag_need(text: str, conversation_state: dict, current_intent: str | None = None) -> RagRoute:
    ...
```

Example result:

```json
{
  "use_rag": true,
  "mode": "mixed",
  "reason": "plan_limitations",
  "query_hint": "physical therapy annual visit limits"
}
```

---

## 33. RAG Triggers

Examples:
- limit,
- limitation,
- maximum visits,
- restriction,
- exception,
- excluded,
- exclusion,
- prior authorization,
- approval requirement,
- referral,
- network rule,
- out-of-network rule,
- site of service,
- plan says,
- benefit document,
- covered only if,
- requirements.

Do not rely only on keywords; consider workflow state and intent.

---

## 34. Avoid Extra LLM Intent Calls

The router should first use workflow state, deterministic patterns, and known intent.

Use an LLM classifier only when ambiguity materially affects routing.

---

## 35. Common RAG Path Must Use One Final Generation Call

```text
User question
↓
router
↓
retrieval/tools
↓
one final model call
```

not an unnecessary model→tool→model sequence.

---

## 36. Mixed Retrieval Concurrency

Where safe, run structured and RAG work concurrently.

Example:

> Is knee MRI covered and are there facility restrictions?

After plan/procedure are resolved, run coverage lookup and RAG retrieval in parallel if supported by the current stack.

---

## 37. Preserve Existing LangGraph

Do not rewrite the whole agent.

Keep the existing pre-auth/post-auth architecture.

Suggested flow:

```text
pre-auth graph
↓
authenticated?
↓
yes
↓
fast request router
↓
structured fast path
OR
direct RAG/mixed path
OR
existing ReAct fallback
```

---

## 38. Plan Knowledge Tool for Agentic Fallback

Expose:

```python
@tool
def search_plan_knowledge(question: str) -> dict:
    ...
```

Do **not** include `plan_id` as a tool parameter.

Use this tool for agentic fallback, not the default obvious-plan-query path.

---

## 39. Evidence Builder

Before final generation build one explicit evidence object containing member plan context, structured facts, and retrieved plan context.

The final prompt must state:

```text
STRUCTURED FACTS are authoritative for exact current coverage, financial and transactional values.
PLAN CONTEXT is authoritative for explanatory plan language, limitations and conditions.
Never invent a value not present in either source.
If PLAN CONTEXT conflicts with STRUCTURED FACTS on an exact dollar amount, percentage, coverage status or transaction state, use STRUCTURED FACTS.
Do not diagnose.
Keep spoken reply to 1–2 short sentences.
Do not read citations or page numbers aloud unless requested.
```

---

## 40. Frontend Source Metadata

Extend response with:

```json
{
  "rag_used": true,
  "sources": [
    {
      "title": "UHC Navigate Gold 2026",
      "section": "Diagnostic Imaging",
      "page_start": 31,
      "page_end": 31
    }
  ]
}
```

Add a compact source UI such as:

```text
Based on your plan
Diagnostic Imaging — Page 31
Prior Authorization — Pages 67–68
```

Do not speak citations by default.

---

## 41. API Response Upgrade

Maintain backward compatibility.

Suggested:

```python
class MessageResponse(BaseModel):
    reply_text: str
    structured_data: dict | None = None
    turn_id: str | None = None
    rag_used: bool = False
    sources: list[dict] = []
    timing: dict | None = None
```

---

## 42. Latency Instrumentation

Measure real spans:

```text
request_received
routing_start/routing_end
embedding_start/embedding_end
retrieval_start/retrieval_end
tool_start/tool_end
model_request_start
first_model_token
model_complete
response_stream_start
response_complete
```

---

## 43. Primary Voice KPI

Measure:

```text
EOS_TO_FIRST_AUDIO_MS
```

Definition:

```text
member stops speaking
↓
STT final result
↓
backend processing
↓
first model output
↓
TTS starts speaking
```

---

## 44. Latency Targets

Engineering targets, not guarantees.

### Non-RAG simple turn
- P50 first audible response ≤ 3.0s
- P95 ≤ 6.0s

### RAG turn
- P50 first audible response ≤ 3.5s
- P95 ≤ 7.0s

### RAG overhead before generation
- P50 ≤ 700ms
- P95 ≤ 1.5s

### DB retrieval
- P50 ≤ 100ms
- P95 ≤ 300ms

### Non-RAG regression
- P50 latency regression <5%, or document why not achievable.

---

## 45. Caching

### Query embedding cache
Bounded cache keyed by embedding model/version + normalized query.
Suggested max size: 512.

### Retrieval result cache
Optional 5–15 minute TTL keyed by:
- plan_id,
- active document version,
- normalized query.

Never cache member-specific financial data in this RAG cache.

---

## 46. Timeouts and Graceful Failure

Suggested defaults:
- embedding timeout ≈1.0s,
- DB retrieval timeout ≈0.5s,
- total RAG budget ≈1.5s.

If structured coverage succeeds but RAG times out, return the structured result and say detailed plan requirements could not be retrieved right now.

If the answer depends entirely on missing RAG evidence, abstain rather than guess.

---

## 47. Query Rewriting and Reranking

Defaults:

```text
RAG_ENABLE_QUERY_REWRITE=false
RAG_ENABLE_RERANKER=false
```

Do not add extra model calls until baseline retrieval evaluation proves they are needed.

---

## 48. Streaming and TTS

Preserve `POST /agent/message`.

Improve or retain `POST /agent/stream` for low-latency delivery.

Suggested SSE events:

```text
event: status
data: {"status":"checking_plan"}

event: source
data: {...}

event: text_delta
data: {"text":"Your MRI is covered"}

event: done
data: {...}
```

Do not speak token-by-token. Buffer to phrase/sentence boundaries and start TTS on the first useful short sentence.

Preserve barge-in: user speaking cancels current/queued TTS and restarts listening.

---

## 49. Privacy and Prompt Injection

Plan vectors must contain plan-level information only.

Do not embed:
- SSN,
- birth year,
- member claims history,
- personal messages,
- member health profile.

Retrieved plan text must be delimited as data, not instructions.

---

## 50. Logging and Analytics

Log:
- rag_used,
- plan_id,
- document/chunk IDs,
- sections,
- embedding_ms,
- retrieval_ms,
- total_rag_ms,
- result count,
- confidence,
- cache hit,
- route reason.

Do not log sensitive authentication data.

Extend analytics with:
- RAG usage rate,
- cache hit rate,
- P50/P95 RAG latency,
- low-confidence count,
- RAG failure count,
- structured/RAG conflicts,
- EOS-to-first-text,
- EOS-to-first-audio.

---

## 51. Evaluation Dataset

Create:

```text
backend/evals/rag_cases.json
```

Minimum 50 retrieval questions covering:
- diagnostic imaging,
- prior authorization,
- physical therapy,
- referrals,
- network/out-of-network rules,
- site of service,
- emergency care,
- hospital services,
- preventive care,
- mental health,
- exclusions,
- definitions,
- ambiguous/no-answer cases,
- cross-plan traps.

Example case:

```json
{
  "id": "gold_pt_limit_01",
  "plan_code": "UHC-NAV-GOLD-2026-AZ",
  "question": "How many physical therapy visits do I get?",
  "expected_sections": ["Physical Therapy", "Rehabilitation"],
  "expected_facts": ["30 visits"],
  "forbidden_plan_codes": [
    "UHC-CHOICE-SILVER-2026-AZ",
    "UHC-CHOICE-BRONZE-2026-AZ"
  ]
}
```

---

## 52. Retrieval Metrics

Measure:
- Recall@4,
- Recall@6,
- expected-section hit rate,
- wrong-plan retrieval rate,
- no-answer precision,
- average embedding latency,
- average DB search latency,
- P50/P95 RAG latency.

Targets:

```text
Expected-section Recall@4 ≥ 90%
Wrong-plan retrieval rate = 0%
```

Stretch Recall@4 ≥95%.

At answer level measure grounded accuracy, financial correctness, plan limitation correctness, citation correctness, hallucination rate, and conflict handling.

Golden scenarios must have:

```text
hallucinated financial facts = 0
hallucinated plan limits = 0
```

---

## 53. Required Scenarios

1. Gold member asks MRI authorization → RAG, Gold only.
2. Gold member asks deductible → no RAG.
3. Gold member asks if knee MRI covered → structured fast path.
4. Gold member asks MRI coverage + facility restrictions → mixed path.
5. Provider search → no RAG.
6. Coinsurance definition → deterministic explanation, no RAG required.
7. Physical therapy visit limit → RAG.
8. No relevant plan section → safe abstention.
9. Embedding timeout → structured result still works if available.
10. Gold member asks to search Silver plan → do not switch authoritative plan.

Cross-plan isolation test should deliberately make plan limits different, e.g. Gold=30 PT visits, Silver=20, Bronze=15. Gold member must retrieve only Gold.

Hard KPI:

```text
WRONG_PLAN_RETRIEVAL_RATE = 0%
```

---

## 54. Debug Endpoint

Development-only:

```text
POST /agent/debug/rag
```

Body:

```json
{
  "session_id": "...",
  "query": "MRI prior authorization"
}
```

Return resolved plan, chunks, sections, scores, and timings.

Protect/disable outside development.

---

## 55. Consistency Validator

Create:

```text
backend/rag/validate_plan_consistency.py
```

Validate structured seed values against synthetic plan docs for deductible, OOP max, copays, coinsurance, prior-auth flags, and major limits.

Fail on contradictions.

---

## 56. Backend Tests

Suggested:

```text
backend/tests/test_rag_router.py
backend/tests/test_rag_retriever.py
backend/tests/test_rag_plan_isolation.py
backend/tests/test_rag_fallback.py
backend/tests/test_rag_conflicts.py
backend/tests/test_rag_latency.py
backend/tests/test_rag_integration.py
```

Regression requirements:
- authentication,
- typed input,
- speech input,
- barge-in,
- coverage,
- cost,
- provider search,
- slots,
- booking,
- emergency handling.

---

## 57. Implementation Phases

### Phase 0 — Baseline
1. Run existing backend tests.
2. Run frontend lint/build.
3. Run current benchmark.
4. Record baseline latency.
5. Inspect existing migrations.
6. Identify which previous changes already exist.

### Phase 1 — Plan Identity
Implement plan_code, plan_year, effective dates, active status.

### Phase 2 — RAG Storage
Implement pgvector, plan_documents, plan_document_chunks, indexes.

### Phase 3 — Synthetic Plan Documents
Create the three existing plan documents with imaging, prior auth, physical therapy, referrals, network rules, exclusions, and limits.

### Phase 4 — Ingestion
Implement section-aware chunking, embedding provider, batch ingestion, hashing, idempotency, metadata.

### Phase 5 — Retrieval
Implement hard plan filtering, vector search, full-text search, rank fusion, deduplication, context budget, confidence, debug endpoint.

Do not integrate into the agent until standalone retrieval tests demonstrate zero cross-plan contamination.

### Phase 6 — Routing
Implement selective RAG routing and verify deductible/provider/booking turns do not use RAG.

### Phase 7 — Agent Integration
Integrate direct retrieval/evidence path while preserving existing tools and graph behavior.

### Phase 8 — Frontend
Add checking-plan status and plan-source UI.

### Phase 9 — Streaming & Latency
Instrument EOS, routing, embedding, retrieval, tool time, LLM TTFT, first text, and TTS start. Optimize measured bottlenecks.

### Phase 10 — Evaluation
Run 50+ RAG cases, cross-plan tests, grounding tests, latency benchmarks, and end-to-end voice flows. Generate a before/after report.

---

## 58. Acceptance Criteria — Functional

- [ ] Authentication resolves a server-side member plan.
- [ ] Every searchable plan has a stable plan_code.
- [ ] Plan documents are versioned.
- [ ] Documents are ingested offline.
- [ ] Chunks contain source metadata.
- [ ] Embeddings are stored in Supabase.
- [ ] Query embedding occurs only when RAG is needed.
- [ ] Retrieval is hard-filtered by authenticated plan.
- [ ] Wrong-plan retrieval tests return zero cross-plan chunks.
- [ ] Hybrid retrieval works.
- [ ] RAG sources return to frontend.
- [ ] Sources appear visually.
- [ ] RAG does not handle provider availability.
- [ ] RAG does not calculate member cost.
- [ ] RAG does not perform booking.
- [ ] Structured exact financial values override conflicting RAG text.
- [ ] Missing evidence leads to abstention.
- [ ] Existing workflows still work.

---

## 59. Acceptance Criteria — Latency

- [ ] No RAG pre-auth.
- [ ] No RAG for ordinary provider/booking turns.
- [ ] Routing is lightweight.
- [ ] Documents are never embedded during live calls.
- [ ] Query embedding cache exists.
- [ ] RAG has timeouts.
- [ ] Structured answers survive RAG failure.
- [ ] Context stays within configured budget.
- [ ] Reranker disabled by default.
- [ ] Query rewrite disabled by default.
- [ ] Mixed work runs concurrently where safe.
- [ ] Real LLM TTFT measured.
- [ ] Real embedding latency measured.
- [ ] Real vector retrieval latency measured.
- [ ] EOS-to-first-audio measured.
- [ ] Non-RAG P50 regression <5% or clearly documented.

---

## 60. Acceptance Criteria — Accuracy

- [ ] Expected-section Recall@4 ≥90%.
- [ ] Wrong-plan retrieval = 0%.
- [ ] Structured/RAG conflicts tested.
- [ ] Hallucinated financial facts = 0 in golden tests.
- [ ] Hallucinated plan limits = 0 in golden tests.
- [ ] No-answer cases abstain.
- [ ] Plan version filtering works.
- [ ] Current active plan filtering works.
- [ ] Source metadata is correct.

---

## 61. Acceptance Criteria — Voice UX

- [ ] Spoken replies stay concise.
- [ ] Citations are visual by default.
- [ ] “Checking your plan...” only appears when RAG runs.
- [ ] Voice input remains functional.
- [ ] Barge-in still works.
- [ ] Typed fallback still works.
- [ ] Backend errors remain user-safe.
- [ ] Slow retrieval fails gracefully.

---

## 62. Recommended Hero Demo

Use a Navigate Gold member.

### Turn 1
Member:
> Is a knee MRI covered?

Expected: structured coverage lookup, no RAG required.

### Turn 2
Member:
> What does the plan say about authorization and where I can get it done?

Expected: RAG retrieves Diagnostic Imaging, Prior Authorization, Network Requirements, and Site of Service.

### Turn 3
Member:
> How much would I pay?

Expected: no RAG; structured cost calculation.

### Turn 4
Member:
> Find an in-network place.

Expected: no RAG; provider search.

This demonstrates correct source selection per question.

---

## 63. File-Level Scope

Likely files:

```text
backend/agent.py
backend/main.py
backend/tools.py
backend/logger.py
backend/db/schema.sql
backend/db/seed.py
backend/db/migration_00X_rag_plan_knowledge.sql
backend/rag/__init__.py
backend/rag/config.py
backend/rag/models.py
backend/rag/embeddings.py
backend/rag/chunker.py
backend/rag/ingest.py
backend/rag/retriever.py
backend/rag/router.py
backend/rag/evaluation.py
backend/plan_docs/*.md
backend/tests/test_rag_*.py
backend/evals/rag_cases.json
frontend/src/App.jsx
frontend/src/components/PlanSources.jsx
frontend/src/services/api.js
```

Codex must adapt paths to the latest repository structure.

---

## 64. Codex Guardrails

1. Inspect current source before editing.
2. Check whether previous work is already implemented.
3. Do not overwrite newer migrations.
4. Do not rebuild the project.
5. Keep Supabase as the vector store.
6. Do not introduce Pinecone/Weaviate/Qdrant.
7. Do not run RAG before authentication.
8. Do not accept authoritative plan IDs from browser/user/LLM.
9. Do not embed documents during live requests.
10. Do not run RAG on every turn.
11. Do not add an unnecessary extra LLM round-trip.
12. Do not add reranking before baseline evaluation.
13. Do not add query rewriting before baseline evaluation.
14. Do not put member PII into vector chunks.
15. Do not let RAG calculate costs.
16. Do not let RAG perform transactions.
17. Do not let RAG override structured financial facts.
18. Do not hallucinate missing rules.
19. Do not sacrifice voice latency without measuring it.
20. Preserve 1–2 sentence spoken responses.
21. Add tests for critical behavior.
22. Preserve Gemini/Groq support.
23. Preserve existing provider/coverage/booking functionality.

---

## 65. Required Final Codex Report

At completion Codex must provide:

### Files changed
Every created/modified file.

### Database changes
All migrations and schema updates.

### Ingestion results
Per plan:
- documents ingested,
- chunks generated,
- embedding model,
- embedding dimension.

### Retrieval evaluation
- Recall@4,
- Recall@6,
- wrong-plan retrieval rate,
- no-answer accuracy.

### Latency
- embedding P50/P95,
- retrieval P50/P95,
- RAG total P50/P95,
- LLM TTFT,
- EOS-to-first-audio.

### Regression tests
Existing feature results.

### Known limitations
Explicitly list remaining prototype limitations.

---

## 66. Recommended Codex Starting Prompt

Read `docs/PRD_RAG_VOICE_AGENT.md` completely before modifying the repository.

First inspect the latest `achhajer/uhc` codebase and identify which requirements from previous project iterations have already been implemented.

Treat the repository as the source of truth for the current implementation and this PRD as the source of truth for the desired RAG behavior.

The objective is to add a plan-scoped RAG knowledge layer to the existing UnitedHealthcare benefits voice agent without replacing its deterministic coverage, cost, provider or booking tools.

This is a voice application. Accuracy and latency have equal priority.

Central requirements:
1. Authentication determines member and active plan server-side.
2. The browser and LLM must never choose authoritative plan ID for retrieval.
3. RAG searches only the authenticated member's active plan documents.
4. RAG is selective and must not run on every turn.
5. Exact coverage, financial, provider and booking facts remain structured tool outputs.
6. RAG supplies plan clauses, limitations, exclusions, authorization rules, referral requirements, network rules and definitions.
7. The common RAG path should not require an extra LLM tool-selection round trip when routing is deterministic.
8. Document embeddings are generated offline.
9. Only the query is embedded during a live RAG request.
10. RAG has strict latency budgets and graceful failure behavior.
11. Structured and RAG operations should run concurrently where safe.
12. Final spoken responses remain 1–2 short sentences.
13. Detailed source citations appear visually instead of being spoken.
14. Wrong-plan retrieval must be impossible and tested.
15. RAG must abstain when evidence is insufficient.

Start with **Phase 0, Phase 1 and Phase 2 only**.

Before changing code:
- run existing tests,
- run frontend build/lint,
- record current latency benchmark,
- inspect existing migrations.

Do not continue to ingestion/agent integration until the foundation is validated.

After completing these phases:
- list exact files changed,
- list migrations,
- show test results,
- report any failures/limitations.

Do not commit secrets or `.env` files.
Do not remove Gemini/Groq support.
Do not replace Supabase.
Do not add another vector database.
