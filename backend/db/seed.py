"""
seed.py — Populate the Benefits & Coverage Voice Agent database.

Reads connection details from environment variables:
    SUPABASE_URL  — your project URL
    SUPABASE_KEY  — service-role secret key (not the anon key)

Usage:
    python seed.py
    # or, with a local .env file:
    # pip install python-dotenv
    # python -c "from dotenv import load_dotenv; load_dotenv('../.env')" && python seed.py
"""

import os
import random
import sys
from datetime import datetime, timedelta, timezone

# Reuse the single checked-in alias catalogue used by the application resolver.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from procedure_resolver import alias_seed_rows

# ---------------------------------------------------------------------------
# Bootstrap: load .env if present, then import supabase-py
# ---------------------------------------------------------------------------
try:
    from dotenv import load_dotenv  # optional convenience
    load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), "..", ".env"))
except ImportError:
    pass  # dotenv not installed — rely on shell env

try:
    from supabase import create_client, Client
except ImportError:
    sys.exit(
        "supabase-py not installed. Run:  pip install supabase"
    )

SUPABASE_URL: str = os.environ["SUPABASE_URL"]
SUPABASE_KEY: str = os.environ["SUPABASE_KEY"]

supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)

# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def clear_existing_data() -> None:
    """Delete existing records in reverse dependency order for idempotent re-runs."""
    print("\nClearing existing database tables …")
    try:
        supabase.table("appointments").delete().neq("appointment_id", 0).execute()
        supabase.table("appointment_slots").delete().neq("slot_id", 0).execute()
        supabase.table("plan_coverage_rules").delete().neq("id", 0).execute()
        supabase.table("procedure_aliases").delete().neq("id", 0).execute()
        supabase.table("procedures").delete().neq("procedure_code", "").execute()
        supabase.table("symptom_specialty_map").delete().neq("id", 0).execute()
        supabase.table("conversation_sessions").delete().neq("session_id", 0).execute()
        supabase.table("members").delete().neq("member_id", 0).execute()
        supabase.table("plans").delete().neq("plan_id", 0).execute()
        supabase.table("providers").delete().neq("provider_id", 0).execute()
        print("  OK  database tables cleared")
    except Exception as e:
        print(f"  Note during cleanup: {e}")


def insert(table: str, rows: list[dict]) -> list[dict]:
    """Insert rows and return the inserted records (with server-assigned PKs)."""
    res = supabase.table(table).insert(rows).execute()
    return res.data


def summarize(table: str, data: list) -> None:
    print(f"  OK  {table:<30} {len(data):>4} rows inserted")

# Clear existing data first
clear_existing_data()

# ---------------------------------------------------------------------------
# 1. plans
# ---------------------------------------------------------------------------
plans_data = [
    {
        "plan_name": "UHC Choice Plus Bronze",
        "deductible_total": 4000.00,
        "oop_max": 8000.00,
        "default_coinsurance_pct": 30.00,
        "specialist_copay": 60.00,
        "pcp_copay": 35.00,
    },
    {
        "plan_name": "UHC Choice Plus Silver",
        "deductible_total": 2000.00,
        "oop_max": 5500.00,
        "default_coinsurance_pct": 20.00,
        "specialist_copay": 45.00,
        "pcp_copay": 25.00,
    },
    {
        "plan_name": "UHC Navigate Gold",
        "deductible_total": 750.00,
        "oop_max": 3000.00,
        "default_coinsurance_pct": 10.00,
        "specialist_copay": 30.00,
        "pcp_copay": 15.00,
    },
]

print("\nSeeding plans …")
inserted_plans = insert("plans", plans_data)
summarize("plans", inserted_plans)

# Map plan_name → plan_id for FK use below
plan_id_by_name = {p["plan_name"]: p["plan_id"] for p in inserted_plans}

bronze_id = plan_id_by_name["UHC Choice Plus Bronze"]
silver_id = plan_id_by_name["UHC Choice Plus Silver"]
gold_id   = plan_id_by_name["UHC Navigate Gold"]

# ---------------------------------------------------------------------------
# 2. members  (5 members, covering all 3 plans with random SSN & birth year)
# ---------------------------------------------------------------------------
members_data = [
    {
        "name": "Alice Carter",
        "email": "alice.carter@example.com",
        "plan_id": gold_id,
        "deductible_met": 750.00,   # fully met
        "oop_met": 1200.00,
        "preferred_city": "Phoenix",
        "last4_ssn": "4002",
        "birth_year": 1959,
    },
    {
        "name": "Brian Nguyen",
        "email": "brian.nguyen@example.com",
        "plan_id": silver_id,
        "deductible_met": 800.00,   # partially met
        "oop_met": 800.00,
        "preferred_city": "Scottsdale",
        "last4_ssn": "1234",
        "birth_year": 1980,
    },
    {
        "name": "Carmen Lopez",
        "email": "carmen.lopez@example.com",
        "plan_id": bronze_id,
        "deductible_met": 0.00,     # not yet met
        "oop_met": 0.00,
        "preferred_city": "Phoenix",
        "last4_ssn": "5678",
        "birth_year": 1975,
    },
    {
        "name": "David Kim",
        "email": "david.kim@example.com",
        "plan_id": silver_id,
        "deductible_met": 2000.00,  # fully met
        "oop_met": 3100.00,
        "preferred_city": "Tempe",
        "last4_ssn": "9012",
        "birth_year": 1965,
    },
    {
        "name": "Evelyn Okafor",
        "email": "evelyn.okafor@example.com",
        "plan_id": gold_id,
        "deductible_met": 200.00,
        "oop_met": 200.00,
        "preferred_city": "Scottsdale",
        "last4_ssn": "3456",
        "birth_year": 1990,
    },
]

print("\nSeeding members …")
inserted_members = insert("members", members_data)
summarize("members", inserted_members)

# ---------------------------------------------------------------------------
# 3. symptom_specialty_map
# ---------------------------------------------------------------------------
ssm_data = [
    {"keyword": "knee pain",         "specialty": "Orthopedics",      "is_emergency": False},
    {"keyword": "knee swelling",     "specialty": "Orthopedics",      "is_emergency": False},
    {"keyword": "back pain",         "specialty": "Orthopedics",      "is_emergency": False},
    {"keyword": "lower back pain",   "specialty": "Orthopedics",      "is_emergency": False},
    {"keyword": "joint pain",        "specialty": "Rheumatology",     "is_emergency": False},
    {"keyword": "skin rash",         "specialty": "Dermatology",      "is_emergency": False},
    {"keyword": "rash",              "specialty": "Dermatology",      "is_emergency": False},
    {"keyword": "acne",              "specialty": "Dermatology",      "is_emergency": False},
    {"keyword": "headache",          "specialty": "Neurology",        "is_emergency": False},
    {"keyword": "migraine",          "specialty": "Neurology",        "is_emergency": False},
    {"keyword": "chest pain",        "specialty": "Cardiology",       "is_emergency": True},
    {"keyword": "chest tightness",   "specialty": "Cardiology",       "is_emergency": True},
    {"keyword": "shortness of breath","specialty": "Cardiology",      "is_emergency": True},
    {"keyword": "heart palpitations","specialty": "Cardiology",       "is_emergency": True},
    {"keyword": "high blood pressure","specialty": "Cardiology",      "is_emergency": False},
    {"keyword": "shoulder pain",     "specialty": "Orthopedics",      "is_emergency": False},
    {"keyword": "vision problem",    "specialty": "Ophthalmology",    "is_emergency": False},
    {"keyword": "blurry vision",     "specialty": "Ophthalmology",    "is_emergency": False},
]

print("\nSeeding symptom_specialty_map …")
inserted_ssm = insert("symptom_specialty_map", ssm_data)
summarize("symptom_specialty_map", inserted_ssm)

# ---------------------------------------------------------------------------
# 4. providers  (15+ providers, 3 specialties, 3 cities)
# ---------------------------------------------------------------------------
providers_data = [
    # --- General Practice — Phoenix & Scottsdale ---
    {
        "name": "Dr. Robert Vance",
        "specialty": "General Practice",
        "city": "Phoenix",
        "address": "1200 N 7th St, Phoenix, AZ 85006",
        "is_optum": True,
        "in_network": True,
    },
    {
        "name": "Dr. Maria Santos",
        "specialty": "General Practice",
        "city": "Scottsdale",
        "address": "7301 E 2nd St Ste 200, Scottsdale, AZ 85251",
        "is_optum": False,
        "in_network": True,
    },
    # --- Orthopedics — Phoenix ---
    {
        "name": "Dr. Sarah Mitchell",
        "specialty": "Orthopedics",
        "city": "Phoenix",
        "address": "1801 N 19th Ave, Phoenix, AZ 85007",
        "is_optum": True,
        "in_network": True,
    },
    {
        "name": "Dr. James Whitfield",
        "specialty": "Orthopedics",
        "city": "Phoenix",
        "address": "2601 E Roosevelt St, Phoenix, AZ 85008",
        "is_optum": True,
        "in_network": True,
    },
    {
        "name": "Dr. Linda Patel",
        "specialty": "Orthopedics",
        "city": "Phoenix",
        "address": "4550 E Bell Rd Ste 180, Phoenix, AZ 85032",
        "is_optum": False,
        "in_network": True,
    },
    # --- Orthopedics — Scottsdale ---
    {
        "name": "Dr. Marcus Rowe",
        "specialty": "Orthopedics",
        "city": "Scottsdale",
        "address": "9375 E Shea Blvd Ste 100, Scottsdale, AZ 85260",
        "is_optum": True,
        "in_network": True,
    },
    {
        "name": "Dr. Priya Sharma",
        "specialty": "Orthopedics",
        "city": "Scottsdale",
        "address": "8752 E Via De Ventura, Scottsdale, AZ 85258",
        "is_optum": True,
        "in_network": True,
    },
    # --- Cardiology — Phoenix ---
    {
        "name": "Dr. Robert Chen",
        "specialty": "Cardiology",
        "city": "Phoenix",
        "address": "1111 E McDowell Rd, Phoenix, AZ 85006",
        "is_optum": True,
        "in_network": True,
    },
    {
        "name": "Dr. Angela Torres",
        "specialty": "Cardiology",
        "city": "Phoenix",
        "address": "3003 N Central Ave Ste 1800, Phoenix, AZ 85012",
        "is_optum": False,
        "in_network": True,
    },
    # --- Cardiology — Scottsdale ---
    {
        "name": "Dr. Thomas Obi",
        "specialty": "Cardiology",
        "city": "Scottsdale",
        "address": "10214 N 92nd St Ste 102, Scottsdale, AZ 85258",
        "is_optum": True,
        "in_network": True,
    },
    {
        "name": "Dr. Janet Flores",
        "specialty": "Cardiology",
        "city": "Scottsdale",
        "address": "7400 E Osborn Rd Ste 100, Scottsdale, AZ 85251",
        "is_optum": True,
        "in_network": True,
    },
    # --- Cardiology — Tempe ---
    {
        "name": "Dr. Kevin Park",
        "specialty": "Cardiology",
        "city": "Tempe",
        "address": "1400 S Dobson Rd Ste 206, Tempe, AZ 85281",
        "is_optum": True,
        "in_network": True,
    },
    # --- Dermatology — Phoenix ---
    {
        "name": "Dr. Megan Walsh",
        "specialty": "Dermatology",
        "city": "Phoenix",
        "address": "6565 E Greenway Pkwy Ste 100, Phoenix, AZ 85054",
        "is_optum": True,
        "in_network": True,
    },
    {
        "name": "Dr. Arjun Mehta",
        "specialty": "Dermatology",
        "city": "Phoenix",
        "address": "2222 E Highland Ave Ste 200, Phoenix, AZ 85016",
        "is_optum": False,
        "in_network": True,
    },
    # --- Dermatology — Tempe ---
    {
        "name": "Dr. Rachel Brooks",
        "specialty": "Dermatology",
        "city": "Tempe",
        "address": "1505 S Dobson Rd Ste 103, Tempe, AZ 85281",
        "is_optum": True,
        "in_network": True,
    },
    # --- Neurology — Scottsdale ---
    {
        "name": "Dr. Samuel Grant",
        "specialty": "Neurology",
        "city": "Scottsdale",
        "address": "10460 N 92nd St Ste 301, Scottsdale, AZ 85258",
        "is_optum": True,
        "in_network": True,
    },
    {
        "name": "Dr. Olivia Huang",
        "specialty": "Neurology",
        "city": "Tempe",
        "address": "1600 E University Dr Ste 200, Tempe, AZ 85281",
        "is_optum": True,
        "in_network": True,
    },
    # --- Out-of-network (edge-case testing) ---
    {
        "name": "Dr. Frank Lawson",
        "specialty": "Orthopedics",
        "city": "Phoenix",
        "address": "500 W Thomas Rd, Phoenix, AZ 85013",
        "is_optum": False,
        "in_network": False,
    },
]

print("\nSeeding providers …")
inserted_providers = insert("providers", providers_data)
summarize("providers", inserted_providers)

provider_id_by_name = {p["name"]: p["provider_id"] for p in inserted_providers}

# ---------------------------------------------------------------------------
# 5. procedures
# ---------------------------------------------------------------------------
procedures_data = [
    {
        "procedure_code": "CPT-99213",
        "description": "Office visit – established patient, moderate complexity",
        "category": "Office Visit",
        "requires_preauth": False,
    },
    {
        "procedure_code": "CPT-99214",
        "description": "Office visit – established patient, high complexity",
        "category": "Office Visit",
        "requires_preauth": False,
    },
    {
        "procedure_code": "CPT-27447",
        "description": "Total knee arthroplasty (knee replacement)",
        "category": "Surgery",
        "requires_preauth": True,
    },
    {
        "procedure_code": "CPT-27130",
        "description": "Total hip arthroplasty (hip replacement)",
        "category": "Surgery",
        "requires_preauth": True,
    },
    {
        "procedure_code": "CPT-93000",
        "description": "Electrocardiogram (ECG) – routine with interpretation",
        "category": "Diagnostic",
        "requires_preauth": False,
    },
    {
        "procedure_code": "CPT-93306",
        "description": "Echocardiography – complete transthoracic",
        "category": "Imaging",
        "requires_preauth": True,
    },
    {
        "procedure_code": "CPT-72148",
        "description": "MRI lumbar spine without contrast",
        "category": "Imaging",
        "requires_preauth": True,
    },
    {
        "procedure_code": "CPT-73721",
        "description": "MRI knee without contrast",
        "category": "Imaging",
        "requires_preauth": True,
    },
    {
        "procedure_code": "CPT-11100",
        "description": "Skin biopsy – single lesion",
        "category": "Procedure",
        "requires_preauth": False,
    },
    {
        "procedure_code": "CPT-96127",
        "description": "Behavioral health screening – standardized instrument",
        "category": "Screening",
        "requires_preauth": False,
    },
]

print("\nSeeding procedures …")
inserted_procedures = insert("procedures", procedures_data)
summarize("procedures", inserted_procedures)

procedure_codes = [p["procedure_code"] for p in inserted_procedures]

# ---------------------------------------------------------------------------
# 5b. procedure_aliases
# ---------------------------------------------------------------------------
print("\nSeeding procedure_aliases …")
inserted_aliases = insert("procedure_aliases", alias_seed_rows())
summarize("procedure_aliases", inserted_aliases)

# ---------------------------------------------------------------------------
# 6. plan_coverage_rules  (every plan × procedure combination)
# ---------------------------------------------------------------------------
# Override strategy:
#   Bronze — minimal overrides; high coinsurance kicks in for imaging/surgery
#   Silver — moderate; some copay overrides
#   Gold   — best; several procedures at flat copay, lower coinsurance
plan_overrides: dict[str, dict[str, dict]] = {
    # plan_name → { procedure_code → {copay_override, coinsurance_override, is_covered} }
    "UHC Choice Plus Bronze": {
        "CPT-99213": {"copay_override": 60.00,  "coinsurance_override": None},
        "CPT-99214": {"copay_override": 60.00,  "coinsurance_override": None},
        "CPT-27447": {"copay_override": None,   "coinsurance_override": 30.00, "is_covered": True},
        "CPT-27130": {"copay_override": None,   "coinsurance_override": 30.00, "is_covered": True},
        "CPT-93000": {"copay_override": 25.00,  "coinsurance_override": None},
        "CPT-93306": {"copay_override": None,   "coinsurance_override": 30.00},
        "CPT-72148": {"copay_override": None,   "coinsurance_override": 30.00},
        "CPT-73721": {"copay_override": None,   "coinsurance_override": 30.00},
        "CPT-11100": {"copay_override": 60.00,  "coinsurance_override": None},
        "CPT-96127": {"copay_override": 0.00,   "coinsurance_override": None},  # preventive
    },
    "UHC Choice Plus Silver": {
        "CPT-99213": {"copay_override": 45.00,  "coinsurance_override": None},
        "CPT-99214": {"copay_override": 45.00,  "coinsurance_override": None},
        "CPT-27447": {"copay_override": None,   "coinsurance_override": 20.00},
        "CPT-27130": {"copay_override": None,   "coinsurance_override": 20.00},
        "CPT-93000": {"copay_override": 20.00,  "coinsurance_override": None},
        "CPT-93306": {"copay_override": None,   "coinsurance_override": 20.00},
        "CPT-72148": {"copay_override": None,   "coinsurance_override": 20.00},
        "CPT-73721": {"copay_override": None,   "coinsurance_override": 20.00},
        "CPT-11100": {"copay_override": 45.00,  "coinsurance_override": None},
        "CPT-96127": {"copay_override": 0.00,   "coinsurance_override": None},
    },
    "UHC Navigate Gold": {
        "CPT-99213": {"copay_override": 30.00,  "coinsurance_override": None},
        "CPT-99214": {"copay_override": 30.00,  "coinsurance_override": None},
        "CPT-27447": {"copay_override": None,   "coinsurance_override": 10.00},
        "CPT-27130": {"copay_override": None,   "coinsurance_override": 10.00},
        "CPT-93000": {"copay_override": 15.00,  "coinsurance_override": None},
        "CPT-93306": {"copay_override": None,   "coinsurance_override": 10.00},
        "CPT-72148": {"copay_override": None,   "coinsurance_override": 10.00},
        "CPT-73721": {"copay_override": None,   "coinsurance_override": 10.00},
        "CPT-11100": {"copay_override": 30.00,  "coinsurance_override": None},
        "CPT-96127": {"copay_override": 0.00,   "coinsurance_override": None},
    },
}

coverage_rows = []
for plan in inserted_plans:
    pid   = plan["plan_id"]
    pname = plan["plan_name"]
    for code in procedure_codes:
        override = plan_overrides.get(pname, {}).get(code, {})
        coverage_rows.append({
            "plan_id":               pid,
            "procedure_code":        code,
            "is_covered":            override.get("is_covered", True),
            "copay_override":        override.get("copay_override"),
            "coinsurance_override":  override.get("coinsurance_override"),
        })

print("\nSeeding plan_coverage_rules …")
inserted_coverage = insert("plan_coverage_rules", coverage_rows)
summarize("plan_coverage_rules", inserted_coverage)

# ---------------------------------------------------------------------------
# 7. appointment_slots  (7 days of slots per provider, 9 AM – 4 PM, hourly)
# ---------------------------------------------------------------------------
# Start from tomorrow (UTC) to avoid timezone edge cases
start_date = datetime.now(timezone.utc).replace(
    hour=0, minute=0, second=0, microsecond=0
) + timedelta(days=1)

slot_hours = [9, 10, 11, 13, 14, 15, 16]  # skip noon lunch

slot_rows = []
for provider in inserted_providers:
    for day_offset in range(7):
        day = start_date + timedelta(days=day_offset)
        # Skip weekends
        if day.weekday() >= 5:
            continue
        for hour in slot_hours:
            slot_rows.append({
                "provider_id": provider["provider_id"],
                "datetime":    (day + timedelta(hours=hour)).isoformat(),
                "is_booked":   False,
            })

print("\nSeeding appointment_slots …")
# Insert in chunks to avoid hitting Supabase request-size limits
CHUNK = 200
inserted_slots: list[dict] = []
for i in range(0, len(slot_rows), CHUNK):
    chunk_result = insert("appointment_slots", slot_rows[i : i + CHUNK])
    inserted_slots.extend(chunk_result)
summarize("appointment_slots", inserted_slots)

# ---------------------------------------------------------------------------
# 8. Print final summary
# ---------------------------------------------------------------------------
print("\n" + "=" * 52)
print("  SEED COMPLETE — row counts")
print("=" * 52)
all_results = [
    ("plans",               inserted_plans),
    ("members",             inserted_members),
    ("symptom_specialty_map", inserted_ssm),
    ("providers",           inserted_providers),
    ("procedures",          inserted_procedures),
    ("procedure_aliases",   inserted_aliases),
    ("plan_coverage_rules", inserted_coverage),
    ("appointment_slots",   inserted_slots),
]
for table, data in all_results:
    print(f"  {table:<30} {len(data):>5} rows")
print("=" * 52)
print("  appointments            0 rows  (empty — booked at runtime)")
print("  conversation_sessions   0 rows  (empty — created at runtime)")
print("=" * 52 + "\n")

# SECURITY WARNING: This print statement outputs mock member authentication credentials for local testing.
# This print statement MUST NEVER be executed against a real, production, or non-mock database.
print("=" * 64)
print("  MEMBER AUTH CREDENTIALS (MOCK DATA FOR VOICE CONVERSATION TESTING)")
print("=" * 64)
for m in inserted_members:
    print(f"  member_id={m['member_id']} | name={m['name']:<15} | last4_ssn={m['last4_ssn']} | birth_year={m['birth_year']}")
print("=" * 64 + "\n")
