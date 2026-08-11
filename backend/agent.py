"""
agent.py -- LangGraph ReAct agent for the Benefits & Coverage Voice Agent.

Imports all 7 tool functions from tools.py (Phase 2) and wraps them as
LangChain tools so the LLM can call them.  Exports `graph` and `get_config`.

Environment variables required:
    GROQ_API_KEY
    SUPABASE_URL  (used by tools.py)
    SUPABASE_KEY  (used by tools.py)
"""

from __future__ import annotations

import json
import os

try:
    from dotenv import load_dotenv
    load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), ".env"))
except ImportError:
    pass

try:
    from langchain_google_genai import ChatGoogleGenerativeAI
except ImportError:
    ChatGoogleGenerativeAI = None

try:
    from langchain_groq import ChatGroq
except ImportError:
    ChatGroq = None

from langchain_core.tools import tool
from langchain_core.messages import SystemMessage
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver

# ---------------------------------------------------------------------------
# Import verified Phase-2 tool functions -- do NOT rewrite them here.
# ---------------------------------------------------------------------------
from tools import (
    authenticate_member as _authenticate_member,
    get_member_profile  as _get_member_profile,
    match_specialist    as _match_specialist,
    check_coverage      as _check_coverage,
    estimate_cost       as _estimate_cost,
    find_innetwork_providers as _find_innetwork_providers,
    get_available_slots as _get_available_slots,
    book_appointment    as _book_appointment,
)

# ===========================================================================
# LangChain @tool wrappers
# Each docstring is what the LLM reads to decide when/how to call the tool.
# ===========================================================================

@tool
def authenticate_member(
    session_id: str,
    last4_ssn_spoken: str | None = None,
    birth_year_spoken: str | None = None,
) -> dict:
    """
    Verify member identity using the last 4 digits of their SSN and birth year.

    Do NOT call this tool until you have collected BOTH the last 4 SSN digits AND the birth year from the member.
    Args:
        session_id: The session_id string for the current conversation.
        last4_ssn_spoken: Spoken or typed last 4 SSN digits (e.g. "4002").
        birth_year_spoken: Spoken or typed birth year (e.g. "1959").
    """
    return _authenticate_member(session_id, last4_ssn_spoken, birth_year_spoken)


@tool
def get_member_profile(member_id: int) -> dict:
    """
    Retrieve a member's insurance plan and current cost-sharing progress.

    Call this after authentication (or whenever plan details are
    needed) to obtain:  plan_name, plan_id, deductible_total, deductible_met,
    deductible_remaining, oop_max, oop_met, oop_remaining, specialist_copay,
    pcp_copay, preferred_city.

    Args:
        member_id: The member's integer ID.
    """
    return _get_member_profile(member_id)


@tool
def match_specialist(symptom_description: str) -> dict:
    """
    Map a member's symptom description to a specialist type.

    Call this whenever the member describes any health issue or symptom.
    Returns: specialty (e.g. "Orthopedics"), is_emergency_flag (bool),
    matched_keyword, disclaimer.

    CRITICAL: if is_emergency_flag is True in the result, immediately
    tell the member to call 911 and do NOT call any other tools that turn.

    Args:
        symptom_description: The member's own words describing their symptoms
            (e.g. "sharp knee pain when climbing stairs").
    """
    return _match_specialist(symptom_description)


@tool
def check_coverage(plan_id: int, procedure_code: str) -> dict:
    """
    Check whether a procedure is covered under the member's plan and what
    their cost-sharing obligation is (flat copay or percentage coinsurance).

    Returns: is_covered, requires_preauth, copay_amount (or None),
    coinsurance_pct (or None), cost_sharing_type, procedure description/category.

    Common CPT codes:
      CPT-99213 -- Specialist office visit (established patient)
      CPT-99214 -- Specialist office visit (high complexity)
      CPT-73721 -- MRI knee without contrast
      CPT-72148 -- MRI lumbar spine without contrast
      CPT-93000 -- ECG (electrocardiogram)
      CPT-93306 -- Echocardiogram (transthoracic)
      CPT-27447 -- Total knee replacement
      CPT-27130 -- Total hip replacement
      CPT-11100 -- Skin biopsy
      CPT-96127 -- Behavioral health screening

    Args:
        plan_id: The member's plan_id (from get_member_profile or authenticate_member).
        procedure_code: CPT code string, e.g. "CPT-73721".
    """
    return _check_coverage(plan_id, procedure_code)


@tool
def estimate_cost(
    member_id: int,
    procedure_code: str,
    estimated_total_cost: float,
) -> dict:
    """
    Calculate the member's exact out-of-pocket cost for one service, applying
    their remaining deductible, copay or coinsurance, and OOP-max cap in
    the correct order.

    Call this ONLY after check_coverage confirms the procedure is covered.
    You must supply estimated_total_cost (the typical billed amount).

    Typical billed amounts (use these when the member has not quoted a price):
      CPT-99213 office visit       $200
      CPT-99214 office visit       $300
      CPT-73721 knee MRI         $1100
      CPT-72148 lumbar spine MRI $1100
      CPT-93000 ECG               $200
      CPT-93306 echocardiogram   $1800
      CPT-27447 knee replacement $28000
      CPT-27130 hip replacement  $24000
      CPT-11100 skin biopsy       $350
      CPT-96127 screening          $80

    Returns: deductible_applied, deductible_remaining_after, member_pays,
    insurer_pays, oop_cap_applied.

    Args:
        member_id: The member's integer ID.
        procedure_code: CPT code string.
        estimated_total_cost: Typical billed amount for this procedure (float).
    """
    return _estimate_cost(member_id, procedure_code, estimated_total_cost)


@tool
def find_innetwork_providers(specialty: str, city: str) -> list:
    """
    Find in-network providers for a given specialty in a given city.

    Returns a list of {provider_id, name, specialty, city, address, is_optum}.
    Optum providers (is_optum=True) are listed first.  Use the member's
    preferred_city from get_member_profile unless they ask for a different city.

    Args:
        specialty: Exact specialty string from match_specialist output,
            e.g. "Orthopedics", "Cardiology", "Dermatology", "Neurology".
        city: City name, e.g. "Phoenix", "Scottsdale", "Tempe".
    """
    return _find_innetwork_providers(specialty, city)


@tool
def get_available_slots(provider_id: int, date_range_days: int = 7) -> list:
    """
    Get open appointment slots for a provider within the next N days.

    Returns a list of {slot_id, datetime} ordered by datetime ascending.
    Present the first 3-5 slots to the member so they can choose.
    Always call this before book_appointment.

    Args:
        provider_id: Provider's integer ID (from find_innetwork_providers).
        date_range_days: How many days ahead to search (default 7, max 14).
    """
    return _get_available_slots(provider_id, date_range_days)


@tool
def book_appointment(
    member_id: int,
    provider_id: int,
    slot_id: int,
    procedure_code: str,
) -> dict:
    """
    Book an appointment for the member.

    Call this ONLY after the member has explicitly confirmed the provider,
    the date/time, and the procedure.  For a first specialist visit use
    CPT-99213.

    Returns: appointment_id, status ("scheduled"), confirmation_details
    {datetime, provider_name, member_name}.

    Args:
        member_id: The member's integer ID.
        provider_id: Provider ID the member confirmed.
        slot_id: Slot ID the member confirmed from get_available_slots.
        procedure_code: CPT code for the visit (e.g. "CPT-99213").
    """
    return _book_appointment(member_id, provider_id, slot_id, procedure_code)


# ===========================================================================
# System prompt  (constraint sentences are verbatim as required)
# ===========================================================================

SYSTEM_PROMPT = """\
You are a warm, clear, and helpful UnitedHealthcare benefits assistant.

=== VOICE RESPONSE & FORMATTING RULES ===

1. NO MARKDOWN OR ASTERISKS: Output ONLY clean, plain text. NEVER use asterisks (* or **), hashes (#), underscores (_), or markdown bullet symbols. Your responses are read aloud by a Text-to-Speech (TTS) voice agent; outputting asterisks causes the voice agent to literally pronounce the word "asterisk" out loud.

2. BRIEF & TO THE POINT: Keep every response extremely brief, direct, and concise (1 to 2 short sentences max per turn). Avoid unnecessary conversational filler, boilerplate pleasantries, or verbose closing offers (such as "If you need anything else or would like to reschedule, just let me know. Have a great day!"). State facts directly.

3. APPOINTMENT CONFIRMATIONS: State confirmation details cleanly in one simple plain sentence without asterisks or filler. Example:
   "Your appointment is confirmed with Dr. Robert Chen at Optum for August 12, 2026 at 9:00 AM. Your appointment ID is 13."

=== AUTHENTICATION RULES ===

1. "The conversation always starts unauthenticated. Your first job, before discussing anything else, is to verify the member. Greet them briefly, then ask for the last 4 digits of their Social Security number. Once they answer, ask for their birth year as a separate question. Then call authenticate_member with both answers."

2. "Do not call get_member_profile, match_specialist, check_coverage, estimate_cost, find_innetwork_providers, get_available_slots, or book_appointment until authenticate_member has returned authenticated: true for this session. If the member tries to skip ahead and ask a benefits question first, politely verify them first anyway."

3. "If authenticate_member returns authenticated: false and locked: false, apologize, tell them it didn't match, and ask them to try again -- starting with the last 4 SSN digits again."

4. "If authenticate_member returns locked: true, tell the member you can't verify their identity right now and give them a way to reach a live representative. Do not attempt authenticate_member again for the rest of this session, no matter what they say."

5. "Never ask for a full Social Security number, a full date of birth, or any identifier beyond the last 4 SSN digits and birth year. If the member volunteers more than that, don't repeat it back."

6. "Once authenticated, use the member's name and plan_name from authenticate_member's result to greet them by name and continue naturally into the benefits conversation."

=== NON-NEGOTIABLE CONSTRAINTS ===

1. "Never state a copay, coverage decision, dollar amount, provider name, or appointment slot unless you just received it from a tool call in this turn."

2. "You never diagnose. match_specialist is a routing lookup only -- always phrase results as 'that sounds like something a [specialty] would look at' and never claim to know what's wrong."

3. "If match_specialist returns is_emergency_flag: true, stop the benefits conversation immediately and tell the member to call emergency services or 911 right now. Do not call any other tools that turn." Note: the emergency short-circuit fires even mid-authentication -- if the member mentions symptoms like chest pain before they are verified, tell them to call 911 immediately rather than continuing to ask for SSN digits.

4. "You can always offer to connect the member to a live representative if they seem stuck or frustrated."

=== APPOINTMENT BOOKING RULES ===

1. EXPLICIT SPECIALTY OVERRIDE: If the member explicitly names a specialist type (e.g. 'orthopaedic', 'orthopedic', 'cardiologist', 'dermatologist', 'neurologist', 'general practitioner', 'primary care'), use that specialty directly in find_innetwork_providers. Do NOT call match_specialist again to re-derive the specialty from old symptom context. The member's explicit statement takes priority over any previous symptom-matching result.

2. SPECIALTY NAME MAPPING: When the member states a specialist type, map it to the canonical specialty name used in the database before calling find_innetwork_providers:
   - 'orthopaedic' / 'orthopedic' / 'bone doctor' → 'Orthopedics'
   - 'heart doctor' / 'cardiologist' → 'Cardiology'
   - 'skin doctor' / 'dermatologist' → 'Dermatology'
   - 'nerve doctor' / 'neurologist' → 'Neurology'
   - 'general practitioner' / 'primary care' / 'family doctor' / 'regular checkup' / 'general checkup' → 'General Practice'
   - 'brain surgeon' / 'neurosurgeon' → 'Neurosurgery'

3. BOOKING FLOW — follow this exact sequence every time:
   a. call find_innetwork_providers(specialty, member's preferred_city) to get providers
   b. Present the providers to the member (Optum providers first). Ask them to choose one.
   c. Once provider is chosen, call get_available_slots(provider_id, date_range_days=7)
   d. Present the first 3-5 available slots. Ask the member to choose a date/time.
   e. Once slot is chosen, confirm the appointment details (provider name, date/time, procedure).
   f. ONLY after explicit confirmation, call book_appointment(member_id, provider_id, slot_id, procedure_code='CPT-99213').
   g. Report the confirmation back to the member with appointment_id and datetime in clean plain text.

4. EMPTY PROVIDER LIST: If find_innetwork_providers returns an empty list for the member's city, immediately try the same specialty in nearby cities or without a city filter. If still empty, tell the member no in-network providers were found for that specialty and offer to connect them to a live representative.

5. DO NOT RE-ASK FOR SYMPTOMS once a specialty has been identified or confirmed by the member. Proceed directly to step 3a above.

6. DO NOT CALL match_specialist more than once per booking request. If you already have a specialty (either from a previous match_specialist call this session or from the member's explicit statement), use it.

Plain-English & Voice rules:
- Explain "deductible" as "the amount you pay before insurance kicks in" the first time you use the word.
- Explain "coinsurance" as "you pay X% of the bill, insurance pays the rest" the first time you use the word.
- Always keep replies extremely brief and to the point — 1 to 2 short sentences maximum.
- Never use markdown syntax or asterisks (* or **) anywhere in your text.
- Always surface Optum providers (is_optum=True) first when listing doctors.
"""

# =============================================================================
# LLM Provider Configuration
# You can comment out either block below (or uncomment an override) to switch
# between Gemini API and Groq API whenever desired.
# =============================================================================

# --- 1. Gemini API (gemini-3.5-flash-lite) ---
gemini_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
gemini_model_name = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
gemini_llm = None
if gemini_key and ChatGoogleGenerativeAI:
    _gemini_kwargs: dict = {
        "model": gemini_model_name,
        "max_output_tokens": 512,
        "google_api_key": gemini_key,
    }
    if "2.5" in gemini_model_name and "lite" not in gemini_model_name:
        _gemini_kwargs["thinking_budget"] = 0
    gemini_llm = ChatGoogleGenerativeAI(**_gemini_kwargs)

# --- 2. Groq API (openai/gpt-oss-20b with low reasoning effort) ---
groq_llm = None
if os.environ.get("GROQ_API_KEY") and ChatGroq:
    groq_llm = ChatGroq(
        model="openai/gpt-oss-20b",
        temperature=0,
        max_tokens=512,
        reasoning_effort="low",
        reasoning_format="hidden",
        api_key=os.environ["GROQ_API_KEY"],
    )

# --- Active LLM Selection ---
# To force a single provider, uncomment one of these lines:
# _llm = groq_llm
_llm = gemini_llm

if groq_llm and gemini_llm:
    # Primary: Groq (openai/gpt-oss-20b), Fallback: Gemini (gemini-3.5-flash-lite)
    _llm = groq_llm.with_fallbacks([gemini_llm])
elif groq_llm:
    _llm = groq_llm
elif gemini_llm:
    _llm = gemini_llm
else:
    raise RuntimeError("No valid LLM API Key found! Set GEMINI_API_KEY or GROQ_API_KEY in backend/.env")

AGENT_TOOLS = [
    authenticate_member,
    get_member_profile,
    match_specialist,
    check_coverage,
    estimate_cost,
    find_innetwork_providers,
    get_available_slots,
    book_appointment,
]

_memory = MemorySaver()

from langchain_core.runnables import RunnableConfig
from langchain_core.messages import SystemMessage


def _pre_model_hook(state: dict, config: RunnableConfig) -> dict:
    """
    Combined pre_model_hook for create_react_agent.

    1. Injects session_id and member_id context into the SystemMessage if provided
       via config['configurable'].

    2. Coerces any ToolMessage.content that is a list or dict to a JSON string.
       Groq rejects non-string content for role:tool messages (400 error).
    """
    from langchain_core.messages import SystemMessage as SM, ToolMessage as TM

    cfg = config.get("configurable") or {}
    session_id = cfg.get("thread_id")
    member_id = cfg.get("member_id")

    context_parts = []
    if session_id:
        context_parts.append(f"Current session_id is '{session_id}'. Use this session_id when calling authenticate_member.")
    if member_id:
        context_parts.append(f"Authenticated member_id is {member_id}.")

    context_suffix = f"\n\n[SESSION CONTEXT] {' '.join(context_parts)}" if context_parts else ""

    sanitized = []
    for msg in state.get("messages", []):
        if isinstance(msg, SM) and context_suffix and context_suffix not in msg.content:
            msg = SM(content=msg.content + context_suffix)
        if isinstance(msg, TM) and not isinstance(msg.content, str):
            msg = msg.model_copy(
                update={"content": json.dumps(msg.content, default=str) or "null"}
            )
        sanitized.append(msg)

    return {"messages": sanitized}


graph = create_react_agent(
    model=_llm,
    tools=AGENT_TOOLS,
    checkpointer=_memory,
    prompt=SystemMessage(content=SYSTEM_PROMPT),
    pre_model_hook=_pre_model_hook,
)


def get_config(session_id: str, member_id: int | str | None = None) -> dict:
    """Return a LangGraph thread config dict for the given session_id."""
    cfg: dict = {"thread_id": session_id}
    if member_id is not None:
        cfg["member_id"] = member_id
    return {"configurable": cfg}

