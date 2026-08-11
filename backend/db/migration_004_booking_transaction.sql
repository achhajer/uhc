-- =============================================================
-- Benefits & Coverage Voice Agent — Migration 004
-- Atomic slot claim + appointment insert for confirmed bookings.
-- =============================================================

CREATE OR REPLACE FUNCTION book_appointment_transaction(
    p_member_id INT,
    p_provider_id INT,
    p_slot_id INT,
    p_procedure_code TEXT DEFAULT NULL
)
RETURNS JSONB
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = public
AS $$
DECLARE
    v_slot appointment_slots%ROWTYPE;
    v_appointment appointments%ROWTYPE;
    v_provider_name TEXT;
    v_member_name TEXT;
BEGIN
    SELECT * INTO v_slot
    FROM appointment_slots
    WHERE slot_id = p_slot_id
    FOR UPDATE;

    IF NOT FOUND THEN
        RAISE EXCEPTION 'SLOT_NOT_FOUND';
    END IF;

    IF v_slot.is_booked THEN
        RAISE EXCEPTION 'SLOT_ALREADY_BOOKED';
    END IF;

    IF v_slot.provider_id <> p_provider_id THEN
        RAISE EXCEPTION 'PROVIDER_SLOT_MISMATCH';
    END IF;

    INSERT INTO appointments (member_id, provider_id, slot_id, procedure_code, status)
    VALUES (p_member_id, p_provider_id, p_slot_id, p_procedure_code, 'scheduled')
    RETURNING * INTO v_appointment;

    UPDATE appointment_slots
    SET is_booked = TRUE
    WHERE slot_id = p_slot_id;

    SELECT name INTO v_provider_name FROM providers WHERE provider_id = p_provider_id;
    SELECT name INTO v_member_name FROM members WHERE member_id = p_member_id;

    RETURN jsonb_build_object(
        'appointment_id', v_appointment.appointment_id,
        'member_id', p_member_id,
        'provider_id', p_provider_id,
        'slot_id', p_slot_id,
        'procedure_code', p_procedure_code,
        'status', v_appointment.status,
        'confirmation_details', jsonb_build_object(
            'datetime', v_slot.datetime,
            'provider_name', v_provider_name,
            'member_name', v_member_name
        )
    );
END;
$$;
