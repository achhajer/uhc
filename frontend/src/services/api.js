const BACKEND_URL = import.meta.env.VITE_BACKEND_URL || 'http://localhost:8000';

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

export function sendMessage(sessionId, text, signal, clientStartedAtMs = Date.now()) {
  return request('/agent/message', {
    method: 'POST',
    body: JSON.stringify({ session_id: sessionId, text, client_started_at_ms: clientStartedAtMs }),
    signal,
  });
}

export function selectProvider(sessionId, providerId) {
  return request('/agent/action/select-provider', {
    method: 'POST',
    body: JSON.stringify({ session_id: sessionId, provider_id: providerId }),
  });
}

export function selectSlot(sessionId, slotId) {
  return request('/agent/action/select-slot', {
    method: 'POST',
    body: JSON.stringify({ session_id: sessionId, slot_id: slotId }),
  });
}

export function confirmBooking(sessionId) {
  return request('/agent/action/confirm-booking', {
    method: 'POST',
    body: JSON.stringify({ session_id: sessionId }),
  });
}

export function changeTime(sessionId) {
  return request('/agent/action/change-time', {
    method: 'POST',
    body: JSON.stringify({ session_id: sessionId }),
  });
}

export function cancelBooking(sessionId) {
  return request('/agent/action/cancel-booking', {
    method: 'POST',
    body: JSON.stringify({ session_id: sessionId }),
  });
}

export { BACKEND_URL };
