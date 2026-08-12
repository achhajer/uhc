export const AUDIO_START_BUFFER_PRESETS_MS = Object.freeze([50, 100, 150, 250]);
export const DEFAULT_AUDIO_START_BUFFER_MS = 100;

function configuredStartBufferMs() {
  const configured = import.meta.env?.VITE_AUDIO_START_BUFFER_MS;
  const value = Number(configured);
  return Number.isFinite(value) && value >= 0 ? value : DEFAULT_AUDIO_START_BUFFER_MS;
}

export function getAudioStartBufferMs(value) {
  const configured = value === undefined ? configuredStartBufferMs() : Number(value);
  if (!Number.isFinite(configured)) return DEFAULT_AUDIO_START_BUFFER_MS;
  return Math.max(0, Math.min(configured, 2_000));
}

export function monotonicNow() {
  return typeof performance !== 'undefined' && typeof performance.now === 'function'
    ? performance.now()
    : Date.now();
}

function duration(trace, startKey, endKey) {
  const start = trace[startKey];
  const end = trace[endKey];
  if (!Number.isFinite(start) || !Number.isFinite(end)) return null;
  return Math.max(0, end - start);
}

export function createAudioTrace(startBufferMs = DEFAULT_AUDIO_START_BUFFER_MS) {
  return {
    trace_version: 1,
    audio_start_buffer_ms: startBufferMs,
    audio_transport: 'sse_base64',
    audio_context_state: 'not_used_html_audio',
    t_server_first_audio_created: null,
    t_server_first_audio_created_ms: null,
    t_client_first_audio_chunk_received: null,
    t_client_first_audio_chunk_received_wall_ms: null,
    t_audio_chunk_decode_start: null,
    t_audio_chunk_decode_end: null,
    t_audio_buffer_append_start: null,
    t_audio_buffer_append_end: null,
    t_audio_buffer_enqueued: null,
    t_audio_context_resume_start: null,
    t_audio_context_resume_end: null,
    t_first_audio_scheduled: null,
    t_first_audio_playback_started: null,
    t_first_audio_playback_started_wall_ms: null,
    t_second_audio_chunk_received: null,
    t_stream_done: null,
    audio_chunk_count: 0,
    audio_bytes: 0,
    audio_underrun_count: 0,
    audio_underrun_total_ms: 0,
    barge_in_to_audio_stop_ms: null,
    minimum_queue_depth_ms: null,
    average_queue_depth_ms: null,
    maximum_queue_depth_ms: null,
    _queue_depth_total_ms: 0,
    _queue_depth_samples: 0,
    _waiting_started: null,
  };
}

export function deriveAudioTrace(trace, now = monotonicNow(), wallNow = Date.now()) {
  const finalTrace = { ...trace };
  if (finalTrace.t_stream_done == null) finalTrace.t_stream_done = now;
  if (finalTrace._waiting_started != null) {
    finalTrace.audio_underrun_total_ms += Math.max(0, now - finalTrace._waiting_started);
    finalTrace._waiting_started = null;
  }

  finalTrace.network_first_audio_ms = (
    Number.isFinite(finalTrace.t_client_first_audio_chunk_received_wall_ms)
    && Number.isFinite(finalTrace.t_server_first_audio_created)
  )
    ? Math.max(0, finalTrace.t_client_first_audio_chunk_received_wall_ms - finalTrace.t_server_first_audio_created)
    : null;
  finalTrace.decode_first_chunk_ms = duration(
    finalTrace,
    't_audio_chunk_decode_start',
    't_audio_chunk_decode_end',
  );
  finalTrace.buffer_wait_before_play_ms = duration(
    finalTrace,
    't_audio_buffer_enqueued',
    't_first_audio_scheduled',
  );
  finalTrace.audio_context_resume_ms = duration(
    finalTrace,
    't_audio_context_resume_start',
    't_audio_context_resume_end',
  );
  finalTrace.client_audio_startup_ms = duration(
    finalTrace,
    't_client_first_audio_chunk_received',
    't_first_audio_playback_started',
  );
  finalTrace.server_audio_to_speaker_ms = (
    Number.isFinite(finalTrace.t_first_audio_playback_started_wall_ms)
    && Number.isFinite(finalTrace.t_server_first_audio_created)
  )
    ? Math.max(0, finalTrace.t_first_audio_playback_started_wall_ms - finalTrace.t_server_first_audio_created)
    : null;
  finalTrace.scheduling_wait_ms = duration(
    finalTrace,
    't_first_audio_scheduled',
    't_first_audio_playback_started',
  );
  finalTrace.average_queue_depth_ms = finalTrace._queue_depth_samples
    ? finalTrace._queue_depth_total_ms / finalTrace._queue_depth_samples
    : null;
  delete finalTrace._queue_depth_total_ms;
  delete finalTrace._queue_depth_samples;
  delete finalTrace._waiting_started;
  finalTrace.trace_generated_at_wall_ms = wallNow;
  return finalTrace;
}
