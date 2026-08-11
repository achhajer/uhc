import requests
import base64

# Test 1: happy path — real API key
print("=== Test 1: Live Cloud TTS (real API key) ===")
r = requests.post(
    "http://localhost:8000/agent/message",
    json={"session_id": "tts-smoke-001", "text": "Hi, I need help with my benefits."},
    timeout=30,
)
data = r.json()
print(f"reply_text   : {data.get('reply_text')}")
print(f"turn_id      : {data.get('turn_id')}")
ac = data.get("audio_content")
if ac:
    mp3_bytes = base64.b64decode(ac)
    print(f"audio_content: YES ({len(ac)} chars b64 = {len(mp3_bytes)} bytes MP3)")
else:
    print("audio_content: MISSING — fallback to browser TTS")
