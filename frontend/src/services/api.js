const BACKEND_URL = import.meta.env.VITE_BACKEND_URL || 'http://localhost:8000';

function getClientTimezone() {
  try {
    return Intl.DateTimeFormat().resolvedOptions().timeZone || 'UTC';
  } catch {
    return 'UTC';
  }
}

export class ApiError extends Error {
  constructor(message, code = 'REQUEST_FAILED', status = 0) {
    super(message);
    this.name = 'ApiError';
    this.code = code;
    this.status = status;
  }
}

async function request(path, options = {}) {
  let response;
  try {
    response = await fetch(`${BACKEND_URL}${path}`, {
      headers: { 'Content-Type': 'application/json', ...(options.headers || {}) },
      ...options,
    });
  } catch {
    throw new ApiError('I could not reach the benefits service. Please try again.', 'DATABASE_ERROR');
  }

  let payload = null;
  try {
    payload = await response.json();
  } catch {
    payload = null;
  }

  if (!response.ok) {
    const error = payload?.error || {};
    throw new ApiError(
      error.message || 'The request could not be completed. Please try again.',
      error.code || 'REQUEST_FAILED',
      response.status,
    );
  }
  return payload;
}

export function sendMessage(
  sessionId,
  text,
  signal,
  clientStartedAtMs = Date.now(),
  clientEosAtMs = null,
  clientInputMode = 'typed',
) {
  return request('/agent/message', {
    method: 'POST',
    body: JSON.stringify({
      session_id: sessionId,
      text,
      client_started_at_ms: clientStartedAtMs,
      client_eos_at_ms: clientEosAtMs,
      client_input_mode: clientInputMode,
      client_timezone: getClientTimezone(),
    }),
    signal,
  });
}

export function synthesizeSpeech(text, sessionId = null, turnId = null, signal) {
  return request('/agent/tts', {
    method: 'POST',
    body: JSON.stringify({
      text,
      session_id: sessionId,
      turn_id: turnId,
    }),
    signal,
  });
}

export function reportClientLatency(
  sessionId,
  turnId,
  metric,
  durationMs,
  inputMode = 'typed',
) {
  if (!turnId || !Number.isFinite(durationMs) || durationMs < 0) return;
  const payload = JSON.stringify({
    session_id: sessionId,
    turn_id: turnId,
    metric,
    duration_ms: Math.round(durationMs * 100) / 100,
    input_mode: inputMode,
  });
  const endpoint = `${BACKEND_URL}/agent/analytics/latency`;
  const blob = new Blob([payload], { type: 'application/json' });

  if (typeof navigator !== 'undefined' && navigator.sendBeacon?.(endpoint, blob)) {
    return;
  }
  void fetch(endpoint, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: payload,
    keepalive: true,
  }).catch(() => {});
}

export function selectProvider(sessionId, providerId) {
  return request('/agent/action/select-provider', {
    method: 'POST',
    body: JSON.stringify({
      session_id: sessionId,
      provider_id: providerId,
      client_timezone: getClientTimezone(),
    }),
  });
}

export function selectSlot(sessionId, slotId) {
  return request('/agent/action/select-slot', {
    method: 'POST',
    body: JSON.stringify({
      session_id: sessionId,
      slot_id: slotId,
      client_timezone: getClientTimezone(),
    }),
  });
}

export function confirmBooking(sessionId) {
  return request('/agent/action/confirm-booking', {
    method: 'POST',
    body: JSON.stringify({
      session_id: sessionId,
      client_timezone: getClientTimezone(),
    }),
  });
}

export function changeTime(sessionId) {
  return request('/agent/action/change-time', {
    method: 'POST',
    body: JSON.stringify({
      session_id: sessionId,
      client_timezone: getClientTimezone(),
    }),
  });
}

export function cancelBooking(sessionId) {
  return request('/agent/action/cancel-booking', {
    method: 'POST',
    body: JSON.stringify({
      session_id: sessionId,
      client_timezone: getClientTimezone(),
    }),
  });
}

export { BACKEND_URL };
