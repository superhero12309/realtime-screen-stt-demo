import math
import numpy as np
from app import SentenceChunker, StreamingChunker, dbfs, remove_duplicate_prefix, resample_pcm


def test_resampling_length():
    x = np.sin(2 * np.pi * 440 * np.arange(48000, dtype=np.float32) / 48000)
    y = resample_pcm(x, 48000)
    assert len(y) == 16000
    assert np.isfinite(y).all()


def test_gate_silence():
    assert dbfs(np.zeros(1600, dtype=np.float32)) < -80
    assert -4 < dbfs(np.ones(1600, dtype=np.float32)) < 1


def test_chunk_overlap_clock():
    buffer = StreamingChunker(rate=16000, window_s=4, overlap_s=0.6)
    assert buffer.push(np.zeros(32000, dtype=np.float32)) == []
    chunks = buffer.push(np.zeros(64000, dtype=np.float32))
    assert len(chunks) == 1 and math.isclose(chunks[0][0], 0)
    assert len(chunks[0][1]) == 64000
    more = buffer.push(np.zeros(32000, dtype=np.float32))
    assert len(more) == 1 and math.isclose(more[0][0], 3.4)


def test_dedup():
    assert remove_duplicate_prefix("Xin chào mọi người", "mọi người, hôm nay ta học") == "hôm nay ta học"
    assert remove_duplicate_prefix("Welcome to the talk", "to the talk today") == "today"


def test_sentence_ends_on_pause_before_four_seconds():
    chunker = SentenceChunker()
    assert chunker.push(np.zeros(8000, dtype=np.float32)) == []
    assert chunker.push(np.full(16000, 0.2, dtype=np.float32)) == []
    chunks = chunker.push(np.zeros(8000, dtype=np.float32))
    assert len(chunks) == 1
    assert math.isclose(chunks[0][0], 0.34)  # 160ms of leading context
    assert math.isclose(len(chunks[0][1]) / 16000, 1.66)
    assert chunker.finish() == []


def test_sentence_packet_boundaries_and_stop_flush():
    chunker = SentenceChunker()
    audio = np.concatenate([np.full(12800, 0.2, dtype=np.float32), np.zeros(8000, dtype=np.float32)])
    chunks = []
    for offset in range(0, len(audio), 713):
        chunks.extend(chunker.push(audio[offset:offset + 713]))
    assert len(chunks) == 1
    assert chunker.finish() == []
    assert chunker.push(np.full(5601, 0.2, dtype=np.float32)) == []
    final = chunker.finish()
    assert len(final) == 1
    assert math.isclose(final[0][0], 1.3)
    assert len(final[0][1]) == 5601


def test_sentence_continuous_speech_is_bounded_and_silence_is_ignored():
    chunker = SentenceChunker(max_s=2)
    chunks = chunker.push(np.full(80000, 0.2, dtype=np.float32))
    assert [start for start, _ in chunks] == [0, 2]
    assert chunker.finish()[0][0] == 4
    assert chunker.push(np.zeros(160000, dtype=np.float32)) == []
    assert chunker.finish() == []


def test_sliding_window_finish_preserves_new_audio_after_overlap():
    chunker = StreamingChunker()
    chunker.push(np.ones(64000, dtype=np.float32))
    chunker.push(np.ones(8000, dtype=np.float32))
    assert len(chunker.finish()) == 1


def test_forced_cuts_keep_audio_context_without_losing_samples():
    chunker = SentenceChunker(max_s=2, overlap_s=0.4)
    audio = np.linspace(0.1, 0.2, 80000, dtype=np.float32)
    chunks = chunker.push(audio) + chunker.finish()
    assert [round(start, 2) for start, _ in chunks] == [0, 1.6, 3.2]
    for start, pcm in chunks:
        offset = round(start * 16000)
        np.testing.assert_array_equal(pcm, audio[offset:offset + len(pcm)])
    assert round(chunks[-1][0] * 16000) + len(chunks[-1][1]) == len(audio)


def test_stop_does_not_repeat_an_overlap_only_tail():
    chunker = SentenceChunker(max_s=2, overlap_s=0.4)
    assert len(chunker.push(np.full(32000, 0.2, dtype=np.float32))) == 1
    assert chunker.finish() == []


def test_decode_configuration_and_context_are_passed_to_whisper(monkeypatch):
    from types import SimpleNamespace
    import app

    captured = {}
    class Model:
        def transcribe(self, pcm, **options):
            captured.update(options)
            return iter([SimpleNamespace(text=" A useful sentence. ", start=0, end=1)]), SimpleNamespace(language="en")

    monkeypatch.setenv("MOCK_ASR", "0")
    monkeypatch.setattr(app, "BEAM_SIZE", 3)
    recognizer = app.SpeechModel()
    recognizer.model = Model()
    result, language = recognizer.transcribe(np.zeros(16000, dtype=np.float32), "en", "Previous topic")
    assert result[0].text == "A useful sentence."
    assert captured["beam_size"] == 3
    assert captured["initial_prompt"] == "Previous topic"
    assert captured["condition_on_previous_text"] is False
    assert language == "en"
