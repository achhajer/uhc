---
PROJECT: Benefits & Coverage Voice Agent (website-only, no phone channel)
PERSONA: A UnitedHealthcare member logged into a website.
GOAL: Member speaks a health issue out loud in the browser. An agentic
backend (LangGraph + Groq LLM) figures out which specialist to see,
checks plan coverage, calculates copay vs. insurer-paid amount, finds
in-network Optum providers, and books an appointment — all via tool
calls against a Postgres (Supabase) database, never invented numbers.
STACK: React+Vite frontend using the browser's Web Speech API for
STT/TTS, FastAPI backend, LangGraph agent, Groq LLM (Llama 3.3 70B),
Supabase Postgres. Everything free-tier.
NON-NEGOTIABLE RULE: the LLM must never state a dollar figure, coverage
decision, or provider name unless it just got it from a tool call in
that same turn. No login system — the voice agent authenticates the member
conversationally, using last-4 SSN + birth year, before any other tool
may be called for that session.
---
