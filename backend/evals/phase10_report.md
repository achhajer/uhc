# Phase 10 RAG Evaluation Report

Run date: 2026-08-12

## Offline retrieval evaluation

Command:

```powershell
cd E:\uhc\backend
python evals/run_rag_evals.py --mode offline
```

The quota-safe evaluator ran 60 cases against the three checked-in synthetic
plan documents without Gemini, Groq, Supabase, or appointment side effects.

| Metric | Result | PRD target |
| --- | ---: | ---: |
| Cases | 60/60 passed | 50+ |
| Expected-section Recall@4 | 100% | >=90% |
| Expected-section Recall@6 | 100% | — |
| Wrong-plan retrieval rate | 0% | 0% |
| No-answer precision | 100% | — |
| Grounding proxy | 100% | — |
| Offline retrieval P50 | 0.18 ms | — |
| Offline retrieval P95 | 0.27 ms | — |

The offline latency numbers are lexical-corpus timings only. They are not
provider embedding or Supabase timings and must not be used as production
voice-latency numbers.

## Coverage

The dataset includes diagnostic imaging, prior authorization, physical therapy,
referrals, network and out-of-network rules, site of service, emergency care,
hospital services, preventive care, mental health, exclusions, definitions,
no-answer cases, conflict metadata, and cross-plan traps for Gold, Silver, and
Bronze plans.

## Grounding and safety checks

- Structured facts are asserted as authoritative over conflicting plan text.
- Plan context is delimited as evidence, not instructions.
- No-answer cases require abstention rather than an invented rule.
- Cross-plan cases fail closed if a retrieved hit carries the wrong plan code.
- The dataset contains no SSNs, birth years, member IDs, or member messages.

These are retrieval and prompt-contract checks. Final answer-level grounded
accuracy, citation correctness, and hallucination rate require live model
answers and human or golden-answer review; they are not claimed by the offline
proxy.

## Live evaluation preflight

The live preflight was attempted with a read-only Supabase query and failed
because the configured project reported that `plans.plan_code` does not exist.
This indicates that migrations 005 and 006 (and the hybrid-search migration
007) have not been applied to that project. No seeding, deletion, migration,
or external schema write was performed.

After applying the existing migrations in Supabase and ingesting the three
documents, run:

```powershell
cd E:\uhc\backend
python rag/ingest.py --all
python evals/run_rag_evals.py --mode live `
  --session UHC-NAV-GOLD-2026-AZ=AUTHENTICATED_GOLD_SESSION `
  --session UHC-CHOICE-SILVER-2026-AZ=AUTHENTICATED_SILVER_SESSION `
  --session UHC-CHOICE-BRONZE-2026-AZ=AUTHENTICATED_BRONZE_SESSION
```

The session IDs must already resolve to authenticated members server-side.
Never pass a browser-selected plan ID or use the destructive seed script for
this preflight.

## Voice smoke validation

The safe API smoke test passed against a live local backend:

```powershell
python evals/voice_smoke.py --base-url http://127.0.0.1:8000
```

It verified the emergency voice path, `/agent/message`, `/agent/stream`,
legacy and new SSE events, and client latency telemetry. The local frontend
also rendered the typed fallback emergency flow and assistant-speaking state.
Actual microphone permission and barge-in behavior remain manual browser
checks because the test did not accept a microphone permission prompt.

## Regression status

- Existing custom backend suite: 18 test files passed.
- Existing deterministic evaluator: 40/40 scenarios passed.
- Phase 10 evaluator tests: 4/4 passed.
- Frontend lint: passed.
- Frontend production build: passed.
- Python compilation: passed.

## Remaining limitations

1. Live retrieval metrics, embedding P50/P95, RAG total P50/P95, model TTFT,
   and EOS-to-first-audio are not finalized until the Supabase migrations and
   plan ingestion are applied to the configured project.
2. The frontend still uses `/agent/message`; `/agent/stream` is validated but
   incremental phrase-level TTS is not wired into the main UI.
3. The previous live benchmark showed external LLM and Cloud TTS latency far
   above the PRD engineering targets on some turns. Provider/model tuning is
   required before claiming those targets.
