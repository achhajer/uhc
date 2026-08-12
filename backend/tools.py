"""
tools.py — Supabase-backed tool functions for the Benefits & Coverage Voice Agent.

Every function returns a plain dict.  The LangGraph agent will call these
as tool nodes; the LLM must NEVER state a dollar figure, coverage decision,
or provider name that did not come from one of these functions in the same
turn.

Environment variables expected (loaded from backend/.env via dotenv or shell):
    SUPABASE_URL
    SUPABASE_KEY   (service-role key)
"""

from __future__ import annotations

import os
import re
import functools
from datetime import datetime, timedelta, timezone

try:
    from dotenv import load_dotenv
    load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), ".env"))
except ImportError:
    pass

from supabase import create_client, Client
from db_metrics import instrument_supabase_client
from booking_guard import BookingConfirmationRequired, booking_execution_is_authorized
from datetime_format import format_datetime_for_user
from logger import time_tool
from safety import EMERGENCY_PHRASES, detect_emergency
from procedure_resolver import (
    alias_seed_rows,
    resolve_procedure_alias as _resolve_local_procedure_alias,
)

# ---------------------------------------------------------------------------
# Supabase client (module-level singleton)
# ---------------------------------------------------------------------------
_supabase: Client = instrument_supabase_client(
    create_client(
        os.environ["SUPABASE_URL"],
        os.environ["SUPABASE_KEY"],
    )
)

# ---------------------------------------------------------------------------
# Emergency keyword shortlist — checked BEFORE the DB keyword lookup.
# Any symptom description containing one of these phrases triggers the flag,
# even if it doesn't match a DB keyword exactly.
# ---------------------------------------------------------------------------
# Backwards-compatible alias; the vocabulary itself is owned by safety.py.
_EMERGENCY_PHRASES = EMERGENCY_PHRASES

# ---------------------------------------------------------------------------
# In-Memory Cache Helpers for Static DB Tables
# ---------------------------------------------------------------------------
@functools.lru_cache(maxsize=1)
def _get_cached_symptom_keywords() -> list[dict]:
    kw_res = _supabase.table("symptom_specialty_map").select("*").execute()
    return kw_res.data or []


@functools.lru_cache(maxsize=128)
def _get_cached_coverage_rule(plan_id: int, procedure_code: str) -> dict:
    real_plan_id = plan_id
    plan_check = _supabase.table("plans").select("plan_id").eq("plan_id", plan_id).execute()
    if not plan_check.data:
        mem_check = _supabase.table("members").select("plan_id").eq("member_id", plan_id).execute()
        if mem_check.data:
            real_plan_id = mem_check.data[0]["plan_id"]

    res = (
        _supabase.table("plan_coverage_rules")
        .select("*, procedures(description, category, requires_preauth), plans(default_coinsurance_pct, specialist_copay)")
        .eq("plan_id", real_plan_id)
        .eq("procedure_code", procedure_code)
        .execute()
    )
    return res.data[0] if res.data else {}


@functools.lru_cache(maxsize=1)
def _get_cached_procedure_aliases() -> list[dict]:
    """Load aliases from Supabase, falling back to the checked-in catalogue."""
    try:
        result = (
            _supabase.table("procedure_aliases")
            .select("alias_text, procedure_code")
            .execute()
        )
        if result.data:
            return result.data
    except Exception:
        # Migration 003 may not have been applied to an existing prototype
        # deployment yet. The local catalogue preserves deterministic behavior.
        pass
    return alias_seed_rows()


_session_pk_map: dict[str, int] = {}

WORD_TO_DIGIT = {
    "zero": "0", "oh": "0", "one": "1", "two": "2", "three": "3",
    "four": "4", "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9"
}


def _normalize_digits(val: str | int) -> str:
    """Strip non-digits and normalize spelled-out digit words to numbers."""
    if isinstance(val, int):
        return str(val)
    s = str(val or "").lower()
    for word, digit in WORD_TO_DIGIT.items():
        s = re.sub(r'\b' + word + r'\b', digit, s)
    return "".join(c for c in s if c.isdigit())


# ---------------------------------------------------------------------------
# 0. authenticate_member
# ---------------------------------------------------------------------------
@time_tool
def authenticate_member(
    session_id: str | int,
    last4_ssn_spoken: str | None = None,
    birth_year_spoken: str | int | None = None,
) -> dict:
    """
    Verify member identity using spoken last 4 SSN digits and birth year.

    Returns:
        {
          "authenticated": bool,
          "member_id": str | None,
          "name": str | None,
          "plan_id": int | None,
          "plan_code": str | None,
          "plan_name": str | None,
          "plan_year": int | None,
          "effective_date": str | None,
          "termination_date": str | None,
          "is_active": bool | None,
          "preferred_city": str | None,
          "attempts_remaining": int,
          "locked": bool
        }
    """
    if not last4_ssn_spoken or not birth_year_spoken:
        return {
            "authenticated": False,
            "member_id": None,
            "name": None,
            "plan_name": None,
            "preferred_city": None,
            "attempts_remaining": 3,
            "locked": False,
            "message": "Both last4_ssn_spoken and birth_year_spoken are required.",
        }

    clean_ssn = _normalize_digits(last4_ssn_spoken)
    if len(clean_ssn) > 4:
        clean_ssn = clean_ssn[-4:]  # take last 4 digits if extra text included

    clean_by_str = _normalize_digits(birth_year_spoken)
    try:
        clean_birth_year = int(clean_by_str)
    except ValueError:
        clean_birth_year = 0

    # Resolve integer session primary key
    sess_id_int: int | None = None
    if isinstance(session_id, int):
        sess_id_int = session_id
    elif isinstance(session_id, str):
        if session_id.isdigit():
            sess_id_int = int(session_id)
        elif session_id in _session_pk_map:
            sess_id_int = _session_pk_map[session_id]

    session_row = None
    if sess_id_int is not None:
        res = (
            _supabase.table("conversation_sessions")
            .select("*")
            .eq("session_id", sess_id_int)
            .execute()
        )
        if res.data:
            session_row = res.data[0]

    if not session_row:
        insert_data = {
            "authenticated": False,
            "auth_attempts": 0,
            "transcript_json": [],
        }
        if sess_id_int is not None:
            insert_data["session_id"] = sess_id_int
        new_res = _supabase.table("conversation_sessions").insert(insert_data).execute()
        session_row = new_res.data[0]
        sess_id_int = session_row["session_id"]
        if isinstance(session_id, str):
            _session_pk_map[session_id] = sess_id_int

    current_attempts = session_row.get("auth_attempts", 0)

    # Check lock status (>= 3 attempts)
    if current_attempts >= 3:
        return {
            "authenticated": False,
            "member_id": None,
            "name": None,
            "plan_name": None,
            "preferred_city": None,
            "attempts_remaining": 0,
            "locked": True,
        }

    # Query members table for matching SSN + birth year
    member_query = (
        _supabase.table("members")
        .select(
            "*, plans(plan_name, plan_code, plan_year, effective_date, "
            "termination_date, is_active)"
        )
        .eq("last4_ssn", clean_ssn)
        .eq("birth_year", clean_birth_year)
    )
    try:
        mem_res = member_query.execute()
    except Exception as exc:
        # Keep older prototype deployments usable while migration 005 is
        # being applied. Once the migration is present, the enriched query is
        # the only path that supplies authoritative plan identity metadata.
        error_text = str(exc).lower()
        missing_identity_field = any(
            marker in error_text
            for marker in (
                "plan_code",
                "plan_year",
                "effective_date",
                "termination_date",
                "is_active",
                "schema cache",
            )
        )
        if not missing_identity_field:
            raise
        mem_res = (
            _supabase.table("members")
            .select("*, plans(plan_name)")
            .eq("last4_ssn", clean_ssn)
            .eq("birth_year", clean_birth_year)
            .execute()
        )

    if mem_res.data:
        m = mem_res.data[0]
        plan = m.get("plans") or {}
        plan_name = plan.get("plan_name")
        m_id_str = str(m["member_id"])

        _supabase.table("conversation_sessions").update({
            "authenticated": True,
            "member_id": m["member_id"],
        }).eq("session_id", sess_id_int).execute()

        return {
            "authenticated": True,
            "member_id": m_id_str,
            "name": m["name"],
            "plan_id": m["plan_id"],
            "plan_name": plan_name,
            "plan_code": plan.get("plan_code"),
            "plan_year": plan.get("plan_year"),
            "effective_date": plan.get("effective_date"),
            "termination_date": plan.get("termination_date"),
            "is_active": plan.get("is_active"),
            "preferred_city": m["preferred_city"],
            "attempts_remaining": 3 - current_attempts,
            "locked": False,
        }
    else:
        new_attempts = current_attempts + 1
        is_locked = new_attempts >= 3

        _supabase.table("conversation_sessions").update({
            "auth_attempts": new_attempts,
        }).eq("session_id", sess_id_int).execute()

        return {
            "authenticated": False,
            "member_id": None,
            "name": None,
            "plan_name": None,
            "preferred_city": None,
            "attempts_remaining": max(0, 3 - new_attempts),
            "locked": is_locked,
        }


# ---------------------------------------------------------------------------
# 0b. resolve_procedure_alias
# ---------------------------------------------------------------------------
@time_tool
def resolve_procedure_alias(user_text: str) -> dict:
    """Resolve ordinary procedure language to a CPT code without an LLM."""
    return _resolve_local_procedure_alias(
        user_text,
        alias_rows=_get_cached_procedure_aliases(),
    )


# ---------------------------------------------------------------------------
# 1. get_member_profile
# ---------------------------------------------------------------------------
@time_tool
def get_member_profile(member_id: int) -> dict:
    """
    Return the member's plan name and cost-sharing progress.

    Returns:
        {
          member_id, name, email, preferred_city,
          plan_id, plan_code, plan_name, plan_year,
          effective_date, termination_date, is_active,
          deductible_total, deductible_met, deductible_remaining,
          oop_max, oop_met, oop_remaining,
          default_coinsurance_pct, specialist_copay, pcp_copay
        }
    Raises: ValueError if member not found.
    """
    res = (
        _supabase.table("members")
        .select("*, plans(*)")
        .eq("member_id", member_id)
        .execute()
    )
    if not res.data:
        raise ValueError(f"Member {member_id} not found.")
    m = res.data[0]

    plan = m["plans"]
    deductible_total = float(plan["deductible_total"])
    deductible_met   = float(m["deductible_met"])
    oop_max          = float(plan["oop_max"])
    oop_met          = float(m["oop_met"])

    return {
        "member_id":              m["member_id"],
        "name":                   m["name"],
        "preferred_city":         m["preferred_city"],
        "plan_id":                plan["plan_id"],
        "plan_code":              plan.get("plan_code"),
        "plan_name":              plan["plan_name"],
        "plan_year":              plan.get("plan_year"),
        "effective_date":         plan.get("effective_date"),
        "termination_date":       plan.get("termination_date"),
        "is_active":               plan.get("is_active"),
        "deductible_total":       deductible_total,
        "deductible_met":         deductible_met,
        "deductible_remaining":   max(0.0, deductible_total - deductible_met),
        "oop_max":                oop_max,
        "oop_met":                oop_met,
        "oop_remaining":          max(0.0, oop_max - oop_met),
        "default_coinsurance_pct": float(plan["default_coinsurance_pct"]),
        "specialist_copay":       float(plan["specialist_copay"]),
        "pcp_copay":              float(plan["pcp_copay"]),
    }


# ---------------------------------------------------------------------------
# 2. match_specialist
# ---------------------------------------------------------------------------
@time_tool
def match_specialist(symptom_description: str) -> dict:
    """
    Map a free-text symptom description to a specialist type.

    Algorithm:
      1. Check _EMERGENCY_PHRASES first (hardcoded, case-insensitive).
      2. Check exact DB keywords (substring match).
      3. Check token set matching (all words of a multi-word DB keyword present in text).
      4. Check anatomical/symptom word fallback mapping (e.g. knee, shoulder, back -> Orthopedics).
      5. Default to 'General Practice' if no match found.

    Returns:
        {
          specialty,          # e.g. "Orthopedics"
          matched_keyword,    # what triggered the match (or None)
          is_emergency_flag,  # bool
          disclaimer          # standard advisory text
        }
    """
    desc_lower = symptom_description.lower()

    # --- Step 1: emergency pre-check ---
    emergency_triggered = bool(detect_emergency(symptom_description)["is_emergency"])

    # --- Step 2: fetch keywords from cached DB table ---
    keywords = _get_cached_symptom_keywords()

    matched_specialty: str | None = None
    matched_keyword:   str | None = None
    db_emergency_flag: bool        = False

    # Pass 1: Exact substring match
    for row in keywords:
        if row["keyword"] in desc_lower:
            matched_specialty = row["specialty"]
            matched_keyword   = row["keyword"]
            db_emergency_flag = row["is_emergency"]
            break

    # Pass 2: All words of a multi-word DB keyword present anywhere in description
    if not matched_specialty:
        for row in keywords:
            kw_words = [w for w in re.split(r'\W+', row["keyword"].lower()) if w]
            if len(kw_words) > 1 and all(re.search(r'\b' + re.escape(w) + r'\b', desc_lower) for w in kw_words):
                matched_specialty = row["specialty"]
                matched_keyword   = row["keyword"]
                db_emergency_flag = row["is_emergency"]
                break

    # Pass 3: Anatomical / symptom fallback mapping
    if not matched_specialty:
        anatomical_map = {
            "Orthopedics": ["knee", "joint", "elbow", "shoulder", "hip", "ankle", "back", "bone", "spine"],
            "Cardiology": ["heart", "chest", "pulse", "palpitation"],
            "Dermatology": ["skin", "rash", "acne", "mole", "itching"],
            "Neurology": ["brain", "headache", "migraine", "nerve", "numbness"],
            "Ophthalmology": ["eye", "vision", "seeing"],
        }
        for spec, body_words in anatomical_map.items():
            for bw in body_words:
                if re.search(r'\b' + re.escape(bw) + r'\b', desc_lower):
                    matched_specialty = spec
                    matched_keyword   = bw
                    break
            if matched_specialty:
                break

    is_emergency_flag = emergency_triggered or db_emergency_flag

    # Determine final specialty
    if is_emergency_flag and matched_specialty is None:
        # Emergency phrase hit but no DB keyword match — send to Emergency Medicine
        specialty = "Emergency Medicine"
    elif matched_specialty:
        specialty = matched_specialty
    else:
        specialty = "General Practice"

    disclaimer = (
        "⚠️  CALL 911 IMMEDIATELY — do not wait for an appointment."
        if is_emergency_flag
        else (
            "This is an informational recommendation only and does not "
            "constitute medical advice. Please consult a licensed physician."
        )
    )

    return {
        "specialty":          specialty,
        "matched_keyword":    matched_keyword,
        "is_emergency_flag":  is_emergency_flag,
        "disclaimer":         disclaimer,
    }


# ---------------------------------------------------------------------------
# 3. check_coverage
# ---------------------------------------------------------------------------
@time_tool
def check_coverage(plan_id: int, procedure_code: str) -> dict:
    """
    Look up whether a procedure is covered under a plan, and what the
    member's cost-sharing obligation is (copay or coinsurance).

    Returns:
        {
          plan_id, procedure_code, description, category,
          is_covered, requires_preauth,
          copay_amount,       # None if coinsurance applies instead
          coinsurance_pct,    # None if copay applies instead
          cost_sharing_type   # "copay" | "coinsurance"
        }
    Raises: ValueError if plan/procedure combination not found.
    """
    rule = _get_cached_coverage_rule(plan_id, procedure_code)
    if not rule:
        raise ValueError(
            f"No coverage rule found for plan_id={plan_id}, "
            f"procedure_code={procedure_code}."
        )

    proc  = rule["procedures"]
    plan  = rule["plans"]

    # Resolve effective copay / coinsurance
    # copay_override takes priority; if null, fall back to plan's specialist_copay.
    # coinsurance_override takes priority over plan default.
    copay_override        = rule["copay_override"]
    coinsurance_override  = rule["coinsurance_override"]

    if copay_override is not None:
        # This procedure has a flat copay
        copay_amount       = float(copay_override)
        coinsurance_pct    = None
        cost_sharing_type  = "copay"
    elif coinsurance_override is not None:
        # Percentage-based cost sharing
        copay_amount       = None
        coinsurance_pct    = float(coinsurance_override)
        cost_sharing_type  = "coinsurance"
    else:
        # No override — use plan default specialist_copay as fallback
        copay_amount       = float(plan["specialist_copay"])
        coinsurance_pct    = None
        cost_sharing_type  = "copay"

    return {
        "procedure_code":    procedure_code,
        "description":       proc["description"],
        "is_covered":        rule["is_covered"],
        "requires_preauth":  proc["requires_preauth"],
        "copay_amount":      copay_amount,
        "coinsurance_pct":   coinsurance_pct,
        "cost_sharing_type": cost_sharing_type,
    }


# ---------------------------------------------------------------------------
# 4. estimate_cost
# ---------------------------------------------------------------------------
@time_tool
def estimate_cost(
    member_id: int,
    procedure_code: str,
    estimated_total_cost: float,
) -> dict:
    """
    Calculate the member's out-of-pocket responsibility for one service.

    Formula (applied in order):
    ─────────────────────────────────────────────────────────────────────────
    1. deductible_remaining = deductible_total - deductible_met   (≥ 0)
    2. deductible_applied   = min(estimated_total_cost, deductible_remaining)
       cost_after_deductible = estimated_total_cost - deductible_applied

    3a. If coverage rule uses a COPAY:
          member_copay_portion = copay_amount   (fixed, does not scale)
          insurer_pays = cost_after_deductible - member_copay_portion
                         (clamped to ≥ 0)

    3b. If coverage rule uses COINSURANCE:
          member_coinsurance = cost_after_deductible × (coinsurance_pct / 100)
          insurer_pays       = cost_after_deductible - member_coinsurance

    4. member_pays = deductible_applied + member_share_of_post_deductible
       Apply OOP-max cap: if (oop_met + member_pays) > oop_max,
         cap member_pays so total oop_met does not exceed oop_max.
    ─────────────────────────────────────────────────────────────────────────

    Returns:
        {
          estimated_total_cost,
          deductible_applied,
          deductible_remaining_after,
          member_pays,
          insurer_pays,
          oop_cap_applied,           # bool — True if OOP max capped the bill
          cost_sharing_type          # "copay" | "coinsurance"
        }
    """
    # Fetch member profile (includes plan details)
    profile  = get_member_profile(member_id)
    plan_id  = profile["plan_id"]
    coverage = check_coverage(plan_id, procedure_code)

    if not coverage["is_covered"]:
        return {
            "estimated_total_cost":        estimated_total_cost,
            "deductible_remaining_before": profile["deductible_remaining"],
            "deductible_applied":           0.0,
            "deductible_remaining_after":   profile["deductible_remaining"],
            "member_pays":                  estimated_total_cost,
            "insurer_pays":                 0.0,
            "estimated_member_responsibility": estimated_total_cost,
            "estimated_plan_responsibility": 0.0,
            "oop_cap_applied":              False,
            "oop_max_impact":                "No plan payment; service is not covered.",
            "cost_sharing_type":            "not_covered",
            "note":                         "Procedure is not covered under this plan.",
        }

    deductible_remaining = profile["deductible_remaining"]
    oop_remaining        = profile["oop_remaining"]

    # Step 1-2: deductible
    deductible_applied   = min(estimated_total_cost, deductible_remaining)
    cost_after_deductible = estimated_total_cost - deductible_applied

    # Step 3: member's share of post-deductible cost
    cost_sharing_type = coverage["cost_sharing_type"]
    if cost_sharing_type == "copay":
        copay_amount              = coverage["copay_amount"] or 0.0
        member_post_ded_share     = min(copay_amount, cost_after_deductible)
        insurer_pays              = max(0.0, cost_after_deductible - member_post_ded_share)
    else:  # coinsurance
        coinsurance_pct           = coverage["coinsurance_pct"] or 0.0
        member_post_ded_share     = cost_after_deductible * (coinsurance_pct / 100.0)
        insurer_pays              = cost_after_deductible - member_post_ded_share

    # Step 4: gross member total before OOP cap
    member_pays_gross = deductible_applied + member_post_ded_share

    # Apply OOP-max cap
    oop_cap_applied = False
    if member_pays_gross > oop_remaining:
        member_pays_gross = oop_remaining
        # Recalculate insurer share after cap
        insurer_pays      = estimated_total_cost - member_pays_gross
        oop_cap_applied   = True

    member_pays = round(member_pays_gross, 2)
    insurer_pays = round(insurer_pays, 2)

    return {
        "estimated_total_cost":       round(estimated_total_cost, 2),
        "deductible_remaining_before": round(deductible_remaining, 2),
        "deductible_applied":          round(deductible_applied, 2),
        "deductible_remaining_after":  round(max(0.0, deductible_remaining - deductible_applied), 2),
        "member_pays":                 member_pays,
        "insurer_pays":                insurer_pays,
        "estimated_member_responsibility": member_pays,
        "estimated_plan_responsibility": insurer_pays,
        "oop_cap_applied":             oop_cap_applied,
        "oop_max_impact": (
            "This estimate is capped by the remaining out-of-pocket maximum."
            if oop_cap_applied else "This estimate does not reach the out-of-pocket maximum."
        ),
        "cost_sharing_type":           cost_sharing_type,
    }


# ---------------------------------------------------------------------------
# 5. find_innetwork_providers
# ---------------------------------------------------------------------------
@functools.lru_cache(maxsize=256)
def _cached_find_innetwork_providers(specialty: str, city: str) -> tuple:
    """
    Cached inner implementation for find_innetwork_providers.
    Returns a tuple (for hashability with lru_cache) of provider dicts.
    Cache key is (specialty, city) — both lowercased by the caller.
    """
    res = (
        _supabase.table("providers")
        .select("provider_id, name, specialty, city, address, is_optum")
        .ilike("specialty", specialty)
        .ilike("city", city)
        .eq("in_network", True)
        .order("is_optum", desc=True)   # Optum providers listed first
        .execute()
    )
    if res.data:
        return tuple(res.data)

    # Fallback: search specialty across all cities if no exact city match
    fallback_res = (
        _supabase.table("providers")
        .select("provider_id, name, specialty, city, address, is_optum")
        .ilike("specialty", specialty)
        .eq("in_network", True)
        .order("is_optum", desc=True)
        .execute()
    )
    return tuple(fallback_res.data or [])


@time_tool
def find_innetwork_providers(specialty: str, city: str) -> list[dict]:
    """
    Return in-network providers matching the given specialty and city.

    Matching is case-insensitive exact match on both specialty and city.
    Results are cached per (specialty, city) pair — provider lists are static
    and do not change between conversation turns.

    Returns list of:
        { provider_id, name, specialty, city, address, is_optum }
    """
    return list(_cached_find_innetwork_providers(specialty.strip(), city.strip()))


@time_tool
def get_provider(provider_id: int) -> dict:
    """Return one current provider for deterministic UI selection."""
    res = (
        _supabase.table("providers")
        .select("provider_id, name, specialty, city, address, is_optum, in_network")
        .eq("provider_id", int(provider_id))
        .single()
        .execute()
    )
    provider = res.data
    if not provider:
        raise ValueError(f"Provider {provider_id} not found.")
    return provider


# ---------------------------------------------------------------------------
# 6. get_available_slots
# ---------------------------------------------------------------------------
@time_tool
def get_available_slots(provider_id: int, date_range_days: int = 7) -> list[dict]:
    """
    Return open appointment slots for a provider within the next N days.

    Returns list of:
        { slot_id, provider_id, datetime }
    Ordered by datetime ascending.
    """
    now     = datetime.now(timezone.utc)
    cutoff  = now + timedelta(days=date_range_days)

    res = (
        _supabase.table("appointment_slots")
        .select("slot_id, provider_id, datetime")
        .eq("provider_id", provider_id)
        .eq("is_booked", False)
        .gte("datetime", now.isoformat())
        .lte("datetime", cutoff.isoformat())
        .order("datetime")
        .execute()
    )
    slots = res.data or []
    # Add a compact human-readable datetime so the LLM and TTS do not read
    # raw ISO timestamps or zero-valued minutes/seconds aloud.
    for slot in slots:
        slot["datetime_display"] = (
            format_datetime_for_user(slot.get("datetime")) or slot.get("datetime")
        )
        # Drop provider_id per slot — already known from request
        slot.pop("provider_id", None)
    return slots


@time_tool
def get_available_slot(slot_id: int, provider_id: int | None = None) -> dict:
    """Read one fresh, unbooked slot for a deterministic selection action."""
    query = (
        _supabase.table("appointment_slots")
        .select("slot_id, provider_id, datetime, is_booked")
        .eq("slot_id", int(slot_id))
        .eq("is_booked", False)
    )
    if provider_id is not None:
        query = query.eq("provider_id", int(provider_id))
    result = query.single().execute()
    slot = result.data
    if not slot:
        raise ValueError(f"Slot {slot_id} is not available.")
    slot["datetime_display"] = (
        format_datetime_for_user(slot.get("datetime")) or slot.get("datetime")
    )
    return slot


# ---------------------------------------------------------------------------
# 7. book_appointment
# ---------------------------------------------------------------------------
@time_tool
def book_appointment(
    member_id:      int,
    provider_id:    int,
    slot_id:        int,
    procedure_code: str | None = None,
) -> dict:
    """
    Book an appointment:
      1. Verify the slot still exists and is not already booked.
      2. Insert into appointments (status = 'scheduled').
      3. Flip appointment_slots.is_booked = True.

    Returns:
        {
          appointment_id,
          member_id,
          provider_id,
          slot_id,
          procedure_code,
          status,
          confirmation_details: { datetime, provider_name, member_name }
        }
    Raises:
        ValueError — slot already booked or not found.
    """
    # Only the application-level booking guard may authorize this DB write.
    if not booking_execution_is_authorized():
        raise BookingConfirmationRequired(
            "Please explicitly confirm the selected appointment before booking."
        )

    # Prefer the database-side transaction from migration_004. It locks the
    # slot, inserts the appointment, and marks the slot booked atomically. A
    # conditional-update fallback keeps older prototype deployments usable
    # until that migration is applied.
    try:
        rpc_result = _supabase.rpc(
            "book_appointment_transaction",
            {
                "p_member_id": member_id,
                "p_provider_id": provider_id,
                "p_slot_id": slot_id,
                "p_procedure_code": procedure_code,
            },
        ).execute()
    except Exception as exc:
        message = str(exc).lower()
        migration_missing = any(
            marker in message
            for marker in (
                "pgrst202",
                "could not find the function",
                "function public.book_appointment_transaction",
            )
        )
        if not migration_missing:
            raise
    else:
        data = rpc_result.data
        if isinstance(data, list):
            data = data[0] if data else None
        if isinstance(data, dict) and data.get("status"):
            return data
        raise ValueError("Booking transaction returned no confirmation.")

    # --- Guard: verify slot availability atomically-ish ---
    slot_res = (
        _supabase.table("appointment_slots")
        .select("slot_id, provider_id, datetime, is_booked")
        .eq("slot_id", slot_id)
        .single()
        .execute()
    )
    slot = slot_res.data
    if not slot:
        raise ValueError(f"Slot {slot_id} not found.")
    if slot["is_booked"]:
        raise ValueError(f"Slot {slot_id} is already booked. Please choose another slot.")
    if slot["provider_id"] != provider_id:
        raise ValueError(
            f"Slot {slot_id} belongs to provider {slot['provider_id']}, "
            f"not provider {provider_id}."
        )

    # --- Claim the slot with a conditional update for pre-migration deployments ---
    claim_res = (
        _supabase.table("appointment_slots")
        .update({"is_booked": True})
        .eq("slot_id", slot_id)
        .eq("is_booked", False)
        .select("slot_id")
        .execute()
    )
    if not claim_res.data:
        raise ValueError(f"Slot {slot_id} is already booked. Please choose another slot.")

    # --- Insert appointment ---
    try:
        appt_res = (
            _supabase.table("appointments")
            .insert({
                "member_id":      member_id,
                "provider_id":    provider_id,
                "slot_id":        slot_id,
                "procedure_code": procedure_code,
                "status":         "scheduled",
            })
            .execute()
        )
    except Exception:
        # Do not leave an unbookable slot behind if the legacy insert fails.
        _supabase.table("appointment_slots").update({"is_booked": False}).eq(
            "slot_id", slot_id
        ).execute()
        raise
    appt = appt_res.data[0]

    # --- Fetch confirmation details ---
    provider_res = (
        _supabase.table("providers")
        .select("name")
        .eq("provider_id", provider_id)
        .single()
        .execute()
    )
    member_res = (
        _supabase.table("members")
        .select("name")
        .eq("member_id", member_id)
        .single()
        .execute()
    )

    return {
        "appointment_id":   appt["appointment_id"],
        "member_id":        member_id,
        "provider_id":      provider_id,
        "slot_id":          slot_id,
        "procedure_code":   procedure_code,
        "status":           appt["status"],
        "confirmation_details": {
            "datetime":       slot["datetime"],
            "provider_name":  provider_res.data["name"],
            "member_name":    member_res.data["name"],
        },
    }
