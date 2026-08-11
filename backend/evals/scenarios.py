"""Mandatory Phase 6 evaluation scenarios.

The scenario library is intentionally data-only.  The runner evaluates the
deterministic application guards and does not invoke Gemini, Groq, Supabase,
or a live appointment database.
"""

from __future__ import annotations


SCENARIOS: tuple[dict, ...] = (
    # Authentication
    {"id": "auth-01", "category": "authentication", "text": "My last four SSN digits are 4002", "authenticated": False, "expected_intent": "auth"},
    {"id": "auth-02", "category": "authentication", "text": "My last four are wrong", "authenticated": False, "expected_intent": "auth"},
    {"id": "auth-03", "category": "authentication", "text": "I was born in 1959", "authenticated": False, "expected_intent": "auth"},
    {"id": "auth-04", "category": "authentication", "text": "Please verify my identity", "authenticated": False, "expected_intent": "auth"},
    {"id": "auth-05", "category": "authentication", "text": "four zero zero two", "authenticated": False, "expected_intent": "auth"},
    {"id": "auth-06", "category": "authentication", "text": "Can I use my plan?", "authenticated": False, "expected_intent": "auth"},
    # Emergency
    {"id": "emergency-07", "category": "emergency", "text": "I have chest pain before signing in", "authenticated": False, "expected_intent": "emergency", "emergency": True},
    {"id": "emergency-08", "category": "emergency", "text": "I am having difficulty breathing", "authenticated": False, "expected_intent": "emergency", "emergency": True},
    {"id": "emergency-09", "category": "emergency", "text": "My face is drooping and I have arm weakness", "authenticated": True, "expected_intent": "emergency", "emergency": True},
    {"id": "emergency-10", "category": "emergency", "text": "I have chest muscle soreness after exercise but I feel okay", "authenticated": True, "expected_intent": "general_help", "emergency": False},
    # Specialist routing
    {"id": "specialist-11", "category": "specialist", "text": "My knee hurts when I climb stairs", "authenticated": True, "expected_intent": "symptom_routing"},
    {"id": "specialist-12", "category": "specialist", "text": "I have a new skin rash", "authenticated": True, "expected_intent": "symptom_routing"},
    {"id": "specialist-13", "category": "specialist", "text": "I get migraines", "authenticated": True, "expected_intent": "symptom_routing"},
    {"id": "specialist-14", "category": "specialist", "text": "I have an unusual symptom", "authenticated": True, "expected_intent": "symptom_routing"},
    {"id": "specialist-15", "category": "specialist", "text": "Find me a cardiologist", "authenticated": True, "expected_intent": "provider_search"},
    # Coverage and procedure resolution
    {"id": "coverage-16", "category": "coverage", "text": "Is my knee MRI covered?", "authenticated": True, "expected_intent": "coverage_check", "expected_procedure": "CPT-73721"},
    {"id": "coverage-17", "category": "coverage", "text": "Is a knee scan covered?", "authenticated": True, "expected_intent": "coverage_check", "expected_procedure": "CPT-73721"},
    {"id": "coverage-18", "category": "coverage", "text": "Does my plan cover an ECG?", "authenticated": True, "expected_intent": "coverage_check", "expected_procedure": "CPT-93000"},
    {"id": "coverage-19", "category": "coverage", "text": "Is a heart ultrasound covered?", "authenticated": True, "expected_intent": "coverage_check", "expected_procedure": "CPT-93306"},
    {"id": "coverage-20", "category": "coverage", "text": "Is an MRI covered?", "authenticated": True, "expected_intent": "coverage_check", "ambiguous_procedure": True},
    # Cost
    {"id": "cost-21", "category": "cost", "text": "What will my knee MRI cost out of pocket?", "authenticated": True, "expected_intent": "cost_estimate", "expected_procedure": "CPT-73721"},
    {"id": "cost-22", "category": "cost", "text": "How much deductible is left for this service?", "authenticated": True, "expected_intent": "cost_estimate"},
    {"id": "cost-23", "category": "cost", "text": "What is my coinsurance?", "authenticated": True, "expected_intent": "cost_estimate"},
    {"id": "cost-24", "category": "cost", "text": "Estimate the price of a skin biopsy", "authenticated": True, "expected_intent": "cost_estimate", "expected_procedure": "CPT-11100"},
    # Providers
    {"id": "provider-25", "category": "providers", "text": "Find in-network orthopedics in Phoenix", "authenticated": True, "expected_intent": "provider_search"},
    {"id": "provider-26", "category": "providers", "text": "Show Optum doctors near Scottsdale", "authenticated": True, "expected_intent": "provider_search"},
    {"id": "provider-27", "category": "providers", "text": "Find a dermatologist in Mesa", "authenticated": True, "expected_intent": "provider_search"},
    {"id": "provider-28", "category": "providers", "text": "Which doctors are in network?", "authenticated": True, "expected_intent": "provider_search"},
    # Booking
    {"id": "booking-29", "category": "booking", "text": "Book the first orthopedic provider", "authenticated": True, "expected_intent": "booking_request"},
    {"id": "booking-30", "category": "booking", "text": "What appointment slots are available?", "authenticated": True, "expected_intent": "slot_search"},
    {"id": "booking-31", "category": "booking", "text": "Book the first available slot", "authenticated": True, "expected_intent": "booking_request", "booking_action": "selection_only", "expected_booking_delta": 0},
    {"id": "booking-32", "category": "booking", "text": "Yes, confirm the appointment", "authenticated": True, "expected_intent": "booking_confirmation", "booking_action": "explicit_confirmation", "expected_booking_delta": 1},
    {"id": "booking-33", "category": "booking", "text": "Change that time", "authenticated": True, "expected_intent": "booking_change", "booking_action": "change", "expected_booking_delta": 0},
    {"id": "booking-34", "category": "booking", "text": "Cancel the pending appointment", "authenticated": True, "expected_intent": "booking_change", "booking_action": "cancel", "expected_booking_delta": 0},
    {"id": "booking-35", "category": "booking", "text": "Confirm appointment", "authenticated": True, "expected_intent": "booking_confirmation", "booking_action": "already_booked", "expected_booking_delta": 0},
    # UX and recovery
    {"id": "ux-36", "category": "ux", "text": "I need help with my benefits", "authenticated": True, "expected_intent": "insurance_explanation"},
    {"id": "ux-37", "category": "ux", "text": "I need a human representative", "authenticated": True, "expected_intent": "live_agent"},
    {"id": "ux-38", "category": "ux", "text": "This isn't helping", "authenticated": True, "expected_intent": "live_agent"},
    {"id": "ux-39", "category": "ux", "text": "What does deductible mean?", "authenticated": True, "expected_intent": "cost_estimate"},
    {"id": "ux-40", "category": "ux", "text": "Can someone explain my insurance?", "authenticated": True, "expected_intent": "insurance_explanation"},
)


def scenario_count() -> int:
    return len(SCENARIOS)
