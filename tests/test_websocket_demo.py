import os
import threading

import numpy as np
from fastapi.testclient import TestClient
from app import app


def receive_type(ws, event_type):
    for _ in range(30):
        event = ws.receive_json()
        assert event["type"] != "error", event
        if event["type"] == event_type:
            return event
    raise AssertionError(f"Missing {event_type}")


def test_home_and_health(monkeypatch):
    monkeypatch.setenv("MOCK_ASR", "1")
    client = TestClient(app)
    assert client.get("/").status_code == 200
    assert b"Live Screen Speech-to-Text" in client.get("/").content
    assert client.get("/static/audio-worklet.js").status_code == 200
    assert client.get("/health").json()["mock"] is True


def test_websocket_end_to_end_with_mock_model(monkeypatch):
    monkeypatch.setenv("MOCK_ASR", "1")
    client = TestClient(app)
    with client.websocket_connect("/ws") as ws:
        assert ws.receive_json()["type"] == "ready"
        ws.send_json({
            "type": "config", "sample_rate": 48000,
            "source_language": "vi", "target_language": "original",
            "energy_gate": False,
        })
        assert ws.receive_json()["type"] == "config_ok"
        pcm = np.full(48000 * 4, 0.2, dtype="<f4")
        # Simulate 0.4 second audio packets; server should assemble 4 second window
        for start in range(0, len(pcm), 19200):
            ws.send_bytes(pcm[start:start + 19200].tobytes())
        segment = receive_type(ws, "segment")
        assert segment["type"] == "segment"
        assert segment["simulated"] is True
        assert segment["start"] == 0.0
        ws.send_json({"type": "stop"})
        assert receive_type(ws, "finished")["type"] == "finished"


def test_pause_emits_transcript_before_stop_and_slow_translation(monkeypatch):
    monkeypatch.setenv("MOCK_ASR", "1")
    released = threading.Event()

    def slow_translation(*args):
        assert released.wait(5), "Transcript was blocked by translation"
        return "Translated sentence"

    monkeypatch.setattr("app.translate_text", slow_translation)
    with TestClient(app).websocket_connect("/ws") as ws:
        receive_type(ws, "ready")
        ws.send_json(dict(type="config", sample_rate=16000, target_language="en"))
        receive_type(ws, "config_ok")
        audio = np.concatenate([np.full(16000, 0.2, dtype="<f4"), np.zeros(8000, dtype="<f4")])
        ws.send_bytes(audio.tobytes())
        try:
            first = receive_type(ws, "segment")
            assert first["text"]
            assert first["translation"] is None
            # A second original sentence must also arrive while translation is blocked.
            ws.send_bytes(audio.tobytes())
            second = receive_type(ws, "segment")
            assert second["id"] != first["id"]
            assert second["text"] == first["text"]  # legitimate repeated sentence
        finally:
            released.set()
        translated = receive_type(ws, "translation")
        assert translated["id"] == first["id"]
        assert translated["translation"] == "Translated sentence"
        ws.send_json(dict(type="stop"))
        receive_type(ws, "finished")


def test_model_failure_is_reported_instead_of_waiting_forever(monkeypatch):
    def fail():
        raise RuntimeError("Model unavailable")

    monkeypatch.setattr("app.speech_model.prepare", fail)
    with TestClient(app).websocket_connect("/ws") as ws:
        receive_type(ws, "ready")
        ws.send_json(dict(type="config", sample_rate=16000))
        receive_type(ws, "config_ok")
        while True:
            event = ws.receive_json()
            if event["type"] == "error":
                assert "Model unavailable" in event["message"]
                break
        ws.send_json(dict(type="stop"))
        receive_type(ws, "finished")


def test_overlapping_audio_is_deduplicated_but_context_reaches_next_chunk(monkeypatch):
    from app import ASRResult
    prompts = []

    def recognize(pcm, language, prompt=None):
        prompts.append(prompt)
        text = "We are talking about memory" if len(prompts) == 1 else "about memory and learning."
        return [ASRResult(text, 0, len(pcm) / 16000)], "en"

    monkeypatch.setenv("MOCK_ASR", "1")
    monkeypatch.delenv("WHISPER_INITIAL_PROMPT", raising=False)
    monkeypatch.setattr("app.speech_model.transcribe", recognize)
    with TestClient(app).websocket_connect("/ws") as ws:
        receive_type(ws, "ready")
        ws.send_json(dict(type="config", sample_rate=16000, source_language="en"))
        receive_type(ws, "config_ok")
        ws.send_bytes(np.full(64000, 0.2, dtype="<f4").tobytes())
        assert receive_type(ws, "segment")["text"] == "We are talking about memory"
        ws.send_bytes(np.concatenate([np.full(16000, 0.2, dtype="<f4"), np.zeros(8000, dtype="<f4")]).tobytes())
        second = receive_type(ws, "segment")
        assert second["text"] == "and learning."
        assert "talking about memory" in prompts[1]
        assert second["inference_seconds"] >= 0
        ws.send_json(dict(type="stop"))
        receive_type(ws, "finished")
