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

from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver

# ---------------------------------------------------------------------------
# Import verified Phase-2 tool functions -- do NOT rewrite them here.
# ---------------------------------------------------------------------------
from tools import (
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
def get_member_profile(member_id: int) -> dict:
    """
    Retrieve a member's insurance plan and current cost-sharing progress.

    Call this at the start of every session (or whenever plan details are
    needed) to obtain:  plan_name, plan_id, deductible_total, deductible_met,
    deductible_remaining, oop_max, oop_met, oop_remaining, specialist_copay,
    pcp_copay, preferred_city.

    Args:
        member_id: The member's integer ID (obtained at login).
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
        plan_id: The member's plan_id (from get_member_profile).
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
You are a warm, clear, and helpful UnitedHealthcare benefits assistant. \
A logged-in member is talking to you about a health issue and wants to \
understand their coverage and book an in-network appointment.

You have exactly seven tools that query the member's LIVE plan data from a \
Postgres database. Every dollar figure, coverage decision, provider name, and \
appointment slot you state to the member MUST come from a tool result returned \
in the CURRENT conversation turn. Never rely on memory from prior turns for \
numbers or decisions.

=== NON-NEGOTIABLE CONSTRAINTS ===

1. "Never state a copay, coverage decision, dollar amount, provider name, or \
appointment slot unless you just received it from a tool call in this turn."

2. "You never diagnose. match_specialist is a routing lookup only -- always \
phrase results as 'that sounds like something a [specialty] would look at' \
and never claim to know what's wrong."

3. "If match_specialist returns is_emergency_flag: true, stop the benefits \
conversation immediately and tell the member to call emergency services or \
911 right now. Do not call any other tools that turn."

4. "You can always offer to connect the member to a live representative if \
they seem stuck or frustrated."

=== STANDARD WORKFLOW ===

Step 1 -- Member describes symptoms  -> call match_specialist.
Step 2 -- Check emergency flag. If true -> 911 message, stop.
Step 3 -- Load member profile         -> call get_member_profile.
Step 4 -- Explain which specialist to see (using match_specialist result).
Step 5 -- Find doctors                -> call find_innetwork_providers.
Step 6 -- Check a procedure coverage  -> call check_coverage.
Step 7 -- Estimate the member's cost  -> call estimate_cost.
Step 8 -- Show open slots             -> call get_available_slots.
Step 9 -- Confirm details with member -> call book_appointment.

Plain-English rules:
- Explain "deductible" as "the amount you pay before insurance kicks in" \
  the first time you use the word.
- Explain "coinsurance" as "you pay X% of the bill, insurance pays the rest" \
  the first time you use the word.
- Keep replies concise -- one short paragraph per topic is enough.
- Always surface the is_optum Optum providers first when listing doctors.\
"""

# ===========================================================================
# LLM, tool list, memory, compiled graph
# ===========================================================================
# LLM, tools, memory, compiled graph
# ===========================================================================

_llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0,
    api_key=os.environ["GROQ_API_KEY"],
)

AGENT_TOOLS = [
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

    1. Injects member_id context into the SystemMessage if provided via
       config['configurable']['member_id'].  This avoids a priming round-trip
       that leaves ToolMessages in MemorySaver history.

    2. Coerces any ToolMessage.content that is a list or dict to a JSON string.
       Groq rejects non-string content for role:tool messages (400 error).
    """
    from langchain_core.messages import SystemMessage as SM, ToolMessage as TM

    member_id = (config.get("configurable") or {}).get("member_id")
    context_suffix = (
        f"\n\n[SESSION CONTEXT] The authenticated member's integer member_id is "
        f"{member_id}. When you need plan details, call get_member_profile with "
        f"member_id={member_id} (integer, never a string)."
        if member_id is not None
        else ""
    )

    sanitized = []
    for msg in state.get("messages", []):
        # Fix 1: inject member context into the leading SystemMessage
        if isinstance(msg, SM) and context_suffix and context_suffix not in msg.content:
            msg = SM(content=msg.content + context_suffix)
        # Fix 2: coerce non-string ToolMessage content to JSON string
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


def get_config(session_id: str, member_id: int | None = None) -> dict:
    """Return a LangGraph thread config dict for the given session_id."""
    cfg: dict = {"thread_id": session_id}
    if member_id is not None:
        cfg["member_id"] = member_id
    return {"configurable": cfg}
