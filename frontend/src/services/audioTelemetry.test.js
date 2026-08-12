import assert from 'node:assert/strict';
import test from 'node:test';
import {
  AUDIO_START_BUFFER_PRESETS_MS,
  DEFAULT_AUDIO_START_BUFFER_MS,
  createAudioTrace,
  deriveAudioTrace,
  getAudioStartBufferMs,
} from './audioTelemetry.js';

test('startup buffer configuration stays within the safe range', () => {
  assert.deepEqual(AUDIO_START_BUFFER_PRESETS_MS, [50, 100, 150, 250]);
  assert.equal(DEFAULT_AUDIO_START_BUFFER_MS, 100);
  assert.equal(getAudioStartBufferMs(50), 50);
  assert.equal(getAudioStartBufferMs(250), 250);
  assert.equal(getAudioStartBufferMs(-20), 0);
  assert.equal(getAudioStartBufferMs(5000), 2000);
});

test('audio trace derives startup stages from monotonic timestamps', () => {
  const trace = createAudioTrace(100);
  trace.t_server_first_audio_created = 1_000;
  trace.t_client_first_audio_chunk_received = 10;
  trace.t_client_first_audio_chunk_received_wall_ms = 1_012;
  trace.t_audio_chunk_decode_start = 11;
  trace.t_audio_chunk_decode_end = 14;
  trace.t_audio_buffer_enqueued = 15;
  trace.t_first_audio_scheduled = 60;
  trace.t_first_audio_playback_started = 70;
  trace.t_first_audio_playback_started_wall_ms = 1_070;
  trace.t_stream_done = 200;

  const derived = deriveAudioTrace(trace, 200, 1_200);
  assert.equal(derived.network_first_audio_ms, 12);
  assert.equal(derived.decode_first_chunk_ms, 3);
  assert.equal(derived.buffer_wait_before_play_ms, 45);
  assert.equal(derived.client_audio_startup_ms, 60);
  assert.equal(derived.server_audio_to_speaker_ms, 70);
  assert.equal(derived.scheduling_wait_ms, 10);
});
