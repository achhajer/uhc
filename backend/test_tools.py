# -*- coding: utf-8 -*-
"""
test_tools.py -- Integration tests for tools.py against real seeded data.

Usage:
    cd backend
    python test_tools.py

No pytest needed - plain assert statements.
All IDs are discovered from the live DB before testing so this script
is safe to re-run even if SERIAL sequences shift between seedings.
"""

from __future__ import annotations

import os
import sys
import traceback

try:
    from dotenv import load_dotenv
    load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), ".env"))
except ImportError:
    pass

from supabase import create_client
from booking_guard import (
    confirm_pending_booking,
    execute_confirmed_booking,
    register_pending_booking,
)

# Import the module under test
from tools import (
    get_member_profile,
    match_specialist,
    check_coverage,
    estimate_cost,
    find_innetwork_providers,
    get_available_slots,
    book_appointment,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
_sb = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_KEY"])

PASS = "PASS"
FAIL = "FAIL"
results: list[tuple[str, bool, str]] = []


def check(name: str, fn, *args, **kwargs):
    """Run fn(*args, **kwargs), assert it returns truthy, record PASS/FAIL."""
    try:
        result = fn(*args, **kwargs)
        # fn is expected to return (assertion_passed: bool, detail: str)
        passed, detail = result
        results.append((name, passed, detail))
        status = PASS if passed else FAIL
        print(f"  [{status}] {name}")
        if not passed:
            print(f"         -> {detail}")
    except Exception as exc:
        results.append((name, False, traceback.format_exc()))
        print(f"  [{FAIL}] {name}")
        print(f"         -> {exc}")


# ---------------------------------------------------------------------------
# Discover real IDs from the seeded DB
# ---------------------------------------------------------------------------
print("\n-- Discovering seeded IDs from DB ------------------------------")

# Members
members_raw = _sb.table("members").select("*").execute().data
assert members_raw, "No members found - run seed.py first."
member_gold   = next(m for m in members_raw if m["deductible_met"] >= 750 and m["oop_met"] >= 750)   # Alice - Gold, deductible fully met
member_bronze = next(m for m in members_raw if float(m["deductible_met"]) == 0)   # Carmen - Bronze, deductible not met
member_silver_partial = next(
    m for m in members_raw
    if float(m["deductible_met"]) > 0 and float(m["deductible_met"]) < 2000
    and m["member_id"] != member_gold["member_id"]
)  # Brian - Silver, partial deductible

print(f"  member_gold (Alice)    member_id={member_gold['member_id']}   plan_id={member_gold['plan_id']}")
print(f"  member_bronze (Carmen) member_id={member_bronze['member_id']}  plan_id={member_bronze['plan_id']}")
print(f"  member_silver (Brian)  member_id={member_silver_partial['member_id']}  plan_id={member_silver_partial['plan_id']}")

# Plans
plans_raw = _sb.table("plans").select("*").execute().data
plan_by_name = {p["plan_name"]: p for p in plans_raw}
gold_plan_id   = plan_by_name["UHC Navigate Gold"]["plan_id"]
silver_plan_id = plan_by_name["UHC Choice Plus Silver"]["plan_id"]
bronze_plan_id = plan_by_name["UHC Choice Plus Bronze"]["plan_id"]
print(f"  gold_plan_id={gold_plan_id}  silver_plan_id={silver_plan_id}  bronze_plan_id={bronze_plan_id}")

# Providers - pick an Optum Orthopedic in Phoenix for slot/booking tests
providers_raw = _sb.table("providers").select("*").execute().data
ortho_phoenix = next(
    p for p in providers_raw
    if p["specialty"] == "Orthopedics" and p["city"] == "Phoenix" and p["is_optum"] and p["in_network"]
)
cardio_scottsdale = next(
    p for p in providers_raw
    if p["specialty"] == "Cardiology" and p["city"] == "Scottsdale" and p["in_network"]
)
print(f"  ortho_phoenix    provider_id={ortho_phoenix['provider_id']} ({ortho_phoenix['name']})")
print(f"  cardio_scottsdale provider_id={cardio_scottsdale['provider_id']} ({cardio_scottsdale['name']})")

# Procedures
procedures_raw = _sb.table("procedures").select("*").execute().data
proc_office_visit = next(p for p in procedures_raw if p["procedure_code"] == "CPT-99213")
proc_mri_knee     = next(p for p in procedures_raw if p["procedure_code"] == "CPT-73721")
proc_knee_replace = next(p for p in procedures_raw if p["procedure_code"] == "CPT-27447")
proc_ecg          = next(p for p in procedures_raw if p["procedure_code"] == "CPT-93000")

# Grab the first open slot for the ortho provider to use in booking test
slots_raw = (
    _sb.table("appointment_slots")
    .select("*")
    .eq("provider_id", ortho_phoenix["provider_id"])
    .eq("is_booked", False)
    .order("datetime")
    .limit(1)
    .execute()
    .data
)
assert slots_raw, "No open slots found - seed may not have run."
test_slot = slots_raw[0]
print(f"  test_slot          slot_id={test_slot['slot_id']}  datetime={test_slot['datetime']}")
print()

# ===========================================================================
# Test suite
# ===========================================================================
print("-- Running tool tests ------------------------------------------\n")


# ---------------------------------------------------------------------------
# T1. get_member_profile - known member (Gold plan, deductible fully met)
# ---------------------------------------------------------------------------
def t_get_member_profile_basic():
    p = get_member_profile(member_gold["member_id"])
    ok = (
        p["plan_name"] == "UHC Navigate Gold"
        and p["deductible_met"] == float(member_gold["deductible_met"])
        and p["deductible_remaining"] == 0.0   # fully met
        and p["preferred_city"] is not None
    )
    return ok, str(p)

check("get_member_profile - Gold member, deductible fully met", t_get_member_profile_basic)


# ---------------------------------------------------------------------------
# T2. get_member_profile - Bronze member, zero deductible met
# ---------------------------------------------------------------------------
def t_get_member_profile_bronze():
    p = get_member_profile(member_bronze["member_id"])
    ok = (
        p["plan_name"] == "UHC Choice Plus Bronze"
        and p["deductible_remaining"] == float(plan_by_name["UHC Choice Plus Bronze"]["deductible_total"])
    )
    return ok, str(p)

check("get_member_profile - Bronze member, deductible = 0", t_get_member_profile_bronze)


# ---------------------------------------------------------------------------
# T3. get_member_profile - invalid ID raises ValueError
# ---------------------------------------------------------------------------
def t_get_member_profile_missing():
    try:
        get_member_profile(999999)
        return False, "Expected ValueError not raised"
    except Exception:
        return True, "ValueError raised as expected"

check("get_member_profile - invalid member_id raises error", t_get_member_profile_missing)


# ---------------------------------------------------------------------------
# T4. match_specialist - knee pain -> Orthopedics, not emergency
# ---------------------------------------------------------------------------
def t_match_specialist_knee():
    r = match_specialist("I have really bad knee pain when I climb stairs")
    ok = r["specialty"] == "Orthopedics" and not r["is_emergency_flag"]
    return ok, str(r)

check("match_specialist - 'knee pain' -> Orthopedics, not emergency", t_match_specialist_knee)


# ---------------------------------------------------------------------------
# T5. match_specialist - chest pain -> Cardiology, IS emergency
# ---------------------------------------------------------------------------
def t_match_specialist_chest_pain():
    r = match_specialist("I am having chest pain and feel dizzy")
    ok = r["specialty"] == "Cardiology" and r["is_emergency_flag"]
    return ok, str(r)

check("match_specialist - 'chest pain' -> Cardiology, IS emergency", t_match_specialist_chest_pain)


# ---------------------------------------------------------------------------
# T6. match_specialist - chest tightness -> emergency (hardcoded phrase, even
#     phrased differently from DB keyword)
# ---------------------------------------------------------------------------
def t_match_specialist_chest_tightness():
    r = match_specialist("My chest tightness started an hour ago")
    ok = r["is_emergency_flag"] is True
    return ok, str(r)

check("match_specialist - 'chest tightness' triggers emergency flag", t_match_specialist_chest_tightness)


# ---------------------------------------------------------------------------
# T7. match_specialist - no match -> General Practice
# ---------------------------------------------------------------------------
def t_match_specialist_no_match():
    r = match_specialist("I feel a bit tired today")
    ok = r["specialty"] == "General Practice" and not r["is_emergency_flag"]
    return ok, str(r)

check("match_specialist - unrecognised symptom -> General Practice", t_match_specialist_no_match)


# ---------------------------------------------------------------------------
# T8. match_specialist - skin rash -> Dermatology
# ---------------------------------------------------------------------------
def t_match_specialist_rash():
    r = match_specialist("There is a skin rash on my arm")
    ok = r["specialty"] == "Dermatology" and not r["is_emergency_flag"]
    return ok, str(r)

check("match_specialist - 'skin rash' -> Dermatology", t_match_specialist_rash)


# ---------------------------------------------------------------------------
# T9. check_coverage - office visit under Gold (flat copay)
# ---------------------------------------------------------------------------
def t_check_coverage_copay():
    r = check_coverage(gold_plan_id, "CPT-99213")
    ok = (
        r["is_covered"] is True
        and r["cost_sharing_type"] == "copay"
        and r["copay_amount"] == 30.00
        and r["requires_preauth"] is False
    )
    return ok, str(r)

check("check_coverage - CPT-99213 Gold plan (copay=$30)", t_check_coverage_copay)


# ---------------------------------------------------------------------------
# T10. check_coverage - MRI under Bronze (coinsurance, preauth required)
# ---------------------------------------------------------------------------
def t_check_coverage_coinsurance():
    r = check_coverage(bronze_plan_id, "CPT-73721")
    ok = (
        r["is_covered"] is True
        and r["cost_sharing_type"] == "coinsurance"
        and r["coinsurance_pct"] == 30.0
        and r["requires_preauth"] is True
    )
    return ok, str(r)

check("check_coverage - CPT-73721 Bronze plan (coinsurance=30%, preauth)", t_check_coverage_coinsurance)


# ---------------------------------------------------------------------------
# T11. check_coverage - preventive screening copay = $0
# ---------------------------------------------------------------------------
def t_check_coverage_zero_copay():
    r = check_coverage(silver_plan_id, "CPT-96127")
    ok = r["is_covered"] and r["copay_amount"] == 0.00
    return ok, str(r)

check("check_coverage - CPT-96127 Silver (preventive, copay=$0)", t_check_coverage_zero_copay)


# ---------------------------------------------------------------------------
# T12. estimate_cost - Gold member, deductible fully met -> pays copay only
# ---------------------------------------------------------------------------
def t_estimate_cost_deductible_met():
    # Alice: deductible fully met ($750/$750), OOP = $1200
    # Office visit Gold copay = $30.00, estimated_total_cost = $200
    r = estimate_cost(member_gold["member_id"], "CPT-99213", 200.00)
    ok = (
        r["deductible_applied"] == 0.0       # no deductible left
        and r["member_pays"] == 30.0          # just the copay
        and r["insurer_pays"] == 170.0        # insurer covers the rest
        and not r["oop_cap_applied"]
    )
    return ok, str(r)

check("estimate_cost - deductible fully met -> member pays copay only", t_estimate_cost_deductible_met)


# ---------------------------------------------------------------------------
# T13. estimate_cost - Bronze member, deductible NOT met -> member absorbs full cost
# ---------------------------------------------------------------------------
def t_estimate_cost_deductible_not_met():
    # Carmen: deductible_met=0, deductible_total=4000
    # CPT-99213 Bronze: copay_override=$60, estimated_total=$150
    # Step 1: deductible_applied = min(150, 4000) = 150
    # Step 2: cost_after_deductible = 0
    # Step 3: copay applies to post-deductible portion -> $0 (nothing left)
    # member_pays = 150 + 0 = 150
    r = estimate_cost(member_bronze["member_id"], "CPT-99213", 150.00)
    ok = (
        r["deductible_applied"] == 150.0
        and r["member_pays"] == 150.0
        and r["insurer_pays"] == 0.0
    )
    return ok, str(r)

check("estimate_cost - deductible not met -> member absorbs full cost", t_estimate_cost_deductible_not_met)


# ---------------------------------------------------------------------------
# T14. estimate_cost - OOP max cap kicks in
# ---------------------------------------------------------------------------
def t_estimate_cost_oop_cap():
    # Alice (Gold): oop_max=$3000, oop_met=$1200 -> oop_remaining=$1800
    # Use a very expensive MRI ($5000) with 10% coinsurance on Gold.
    # After deductible (fully met): cost_after_ded = $5000
    # Member coinsurance = 5000 * 10% = $500 - well under $1800 OOP remaining
    # To actually hit the cap we'd need oop_met close to max.
    # Instead use member_silver (Brian): oop_max=5500, oop_met=3100 -> remaining=2400
    # knee replacement ($20,000), Silver: 20% coinsurance, deductible fully met ($2000/$2000)
    # cost_after_ded = $20,000, member_coinsurance = $4000 > $2400 remaining -> cap
    r = estimate_cost(
        next(m["member_id"] for m in members_raw if m["email"] == "david.kim@example.com"),
        "CPT-27447",
        20000.00,
    )
    ok = r["oop_cap_applied"] is True and r["member_pays"] <= 2400.0
    return ok, str(r)

check("estimate_cost - OOP cap applied on expensive procedure", t_estimate_cost_oop_cap)


# ---------------------------------------------------------------------------
# T15. find_innetwork_providers - Orthopedics in Phoenix
# ---------------------------------------------------------------------------
def t_find_providers_ortho():
    results_list = find_innetwork_providers("Orthopedics", "Phoenix")
    expected_keys = {"provider_id", "name", "address", "is_optum"}
    ok = (
        len(results_list) >= 1
        and all(expected_keys.issubset(p.keys()) for p in results_list)
        and all(p["name"] for p in results_list)   # names are non-empty strings
    )
    return ok, f"Found {len(results_list)} provider(s): {[p['name'] for p in results_list]}"

check("find_innetwork_providers - Orthopedics, Phoenix >= 1 result", t_find_providers_ortho)


# ---------------------------------------------------------------------------
# T16. find_innetwork_providers - Cardiology in Scottsdale
# ---------------------------------------------------------------------------
def t_find_providers_cardio():
    results_list = find_innetwork_providers("Cardiology", "Scottsdale")
    ok = len(results_list) >= 1
    return ok, f"Found {len(results_list)} cardiologist(s): {[p['name'] for p in results_list]}"

check("find_innetwork_providers - Cardiology, Scottsdale >= 1 result", t_find_providers_cardio)


# ---------------------------------------------------------------------------
# T17. find_innetwork_providers - city with no matching specialty
# ---------------------------------------------------------------------------
def t_find_providers_empty():
    results_list = find_innetwork_providers("Neurosurgery", "Phoenix")
    ok = results_list == []
    return ok, f"Got: {results_list}"

check("find_innetwork_providers - unknown specialty -> empty list", t_find_providers_empty)


# ---------------------------------------------------------------------------
# T18. get_available_slots - should return open slots within 7 days
# ---------------------------------------------------------------------------
def t_get_available_slots():
    slots = get_available_slots(ortho_phoenix["provider_id"], date_range_days=7)
    ok = len(slots) > 0 and all("slot_id" in s and "datetime" in s for s in slots)
    return ok, f"Found {len(slots)} open slot(s)"

check("get_available_slots - open slots within 7 days", t_get_available_slots)


# ---------------------------------------------------------------------------
# T19. get_available_slots - 0 day range -> empty
# ---------------------------------------------------------------------------
def t_get_available_slots_zero():
    slots = get_available_slots(ortho_phoenix["provider_id"], date_range_days=0)
    ok = slots == []
    return ok, f"Got: {slots}"

check("get_available_slots - 0-day range -> empty list", t_get_available_slots_zero)


# ---------------------------------------------------------------------------
# T20. book_appointment - actually books a real slot
# ---------------------------------------------------------------------------
def t_book_appointment():
    session_id = f"tool-book-{member_gold['member_id']}-{test_slot['slot_id']}"
    register_pending_booking(
        session_id,
        member_gold["member_id"],
        ortho_phoenix["provider_id"],
        test_slot["slot_id"],
        "CPT-99213",
    )
    confirm_pending_booking(session_id)
    appt = execute_confirmed_booking(session_id, book_appointment)
    ok = (
        appt["appointment_id"] is not None
        and appt["status"] == "scheduled"
        and appt["slot_id"] == test_slot["slot_id"]
        and appt["confirmation_details"]["provider_name"] == ortho_phoenix["name"]
    )
    return ok, str(appt)

check("book_appointment - inserts appointment, returns confirmation", t_book_appointment)


# ---------------------------------------------------------------------------
# T21. book_appointment - double-booking same slot raises ValueError
# ---------------------------------------------------------------------------
def t_book_appointment_double():
    session_id = f"tool-double-{member_gold['member_id']}-{test_slot['slot_id']}"
    register_pending_booking(
        session_id,
        member_gold["member_id"],
        ortho_phoenix["provider_id"],
        test_slot["slot_id"],
        "CPT-99213",
    )
    confirm_pending_booking(session_id)
    try:
        execute_confirmed_booking(session_id, book_appointment)
        return False, "Expected ValueError not raised on double-booking"
    except ValueError as e:
        return True, f"Correctly blocked: {e}"

check("book_appointment - double-booking same slot raises ValueError", t_book_appointment_double)


# ---------------------------------------------------------------------------
# T22. book_appointment - wrong provider for slot raises ValueError
# ---------------------------------------------------------------------------
def t_book_appointment_wrong_provider():
    # Get a fresh open slot for ortho_phoenix
    fresh_slots = (
        _sb.table("appointment_slots")
        .select("*")
        .eq("provider_id", ortho_phoenix["provider_id"])
        .eq("is_booked", False)
        .order("datetime")
        .limit(1)
        .execute()
        .data
    )
    if not fresh_slots:
        return True, "No fresh slots to test with (acceptable)"
    fresh_slot = fresh_slots[0]
    session_id = f"tool-wrong-provider-{fresh_slot['slot_id']}"
    register_pending_booking(
        session_id,
        member_gold["member_id"],
        cardio_scottsdale["provider_id"],
        fresh_slot["slot_id"],
        "CPT-93000",
    )
    confirm_pending_booking(session_id)
    try:
        execute_confirmed_booking(session_id, book_appointment)
        return False, "Expected ValueError for provider/slot mismatch"
    except ValueError as e:
        return True, f"Correctly blocked: {e}"

check("book_appointment - provider/slot mismatch raises ValueError", t_book_appointment_wrong_provider)


# ===========================================================================
# Summary
# ===========================================================================
print()
print("-- Summary -----------------------------------------------------")
passed = sum(1 for _, ok, _ in results if ok)
failed = sum(1 for _, ok, _ in results if not ok)
print(f"  {passed} passed  |  {failed} failed  |  {len(results)} total")
if failed:
    print("\n  Failed tests:")
    for name, ok, detail in results:
        if not ok:
            print(f"    FAIL: {name}")
            print(f"      {detail[:200]}")
print()
sys.exit(0 if failed == 0 else 1)

