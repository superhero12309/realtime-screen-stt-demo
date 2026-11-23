"""Local screen/tab audio -> live transcription and optional translation demo.

Start: uvicorn app:app --host 127.0.0.1 --port 7860
Set MOCK_ASR=1 to test UI without downloading Whisper.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import sysconfig
import threading
import time
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parent
TARGET_SR = 16_000
WINDOW_SECONDS = float(os.getenv("WINDOW_SECONDS", "4.0"))
OVERLAP_SECONDS = float(os.getenv("OVERLAP_SECONDS", "0.6"))
MAX_QUEUE = 10
SILENCE_DBFS = -43.0  # An energy gate, not true speech VAD.
PAUSE_SECONDS = float(os.getenv("PAUSE_SECONDS", "0.5"))
BEAM_SIZE = int(os.getenv("WHISPER_BEAM_SIZE", "1"))
CONTEXT_WORDS = int(os.getenv("WHISPER_CONTEXT_WORDS", "40"))
VAD_FILTER = os.getenv("WHISPER_VAD_FILTER", "1") == "1"
if not 1 <= BEAM_SIZE <= 10 or CONTEXT_WORDS < 0:
    raise ValueError("WHISPER_BEAM_SIZE must be 1..10; WHISPER_CONTEXT_WORDS must be >= 0")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("screen-stt")

app = FastAPI(title="Realtime Screen STT + Translation")
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")


@app.get("/")
async def home() -> FileResponse:
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/health")
async def health() -> dict[str, Any]:
    return {"ok": True, "mock": os.getenv("MOCK_ASR", "0") == "1",
            "model": os.getenv("WHISPER_MODEL", "small"), "sampling_rate": TARGET_SR,
            "device": os.getenv("WHISPER_DEVICE", "cpu"),
            "compute_type": os.getenv("WHISPER_COMPUTE_TYPE", "int8" if os.getenv("WHISPER_DEVICE", "cpu") == "cpu" else "default"),
            "beam_size": BEAM_SIZE, "vad_filter": VAD_FILTER,
            "window_seconds": WINDOW_SECONDS, "pause_seconds": PAUSE_SECONDS}


def resample_pcm(pcm: np.ndarray, source_rate: int) -> np.ndarray:
    """Resample float32 PCM to 16 kHz; polyphase filter suppresses aliasing."""
    if source_rate < 8_000 or source_rate > 192_000:
        raise ValueError("Sampling rate phải nằm trong khoảng 8 kHz đến 192 kHz")
    pcm = np.asarray(pcm, dtype=np.float32).reshape(-1)
    pcm = np.nan_to_num(pcm, nan=0.0, posinf=0.0, neginf=0.0)
    pcm = np.clip(pcm, -1.0, 1.0)
    if source_rate == TARGET_SR:
        return pcm
    ratio = Fraction(TARGET_SR, source_rate)
    return resample_poly(pcm, ratio.numerator, ratio.denominator).astype(np.float32)


def dbfs(pcm: np.ndarray) -> float:
    if len(pcm) == 0:
        return -120.0
    rms = float(np.sqrt(np.mean(np.square(pcm.astype(np.float64)))))
    return 20.0 * np.log10(max(1e-8, rms))


class StreamingChunker:
    """Sliding windows with overlap; timestamps refer to original audio clock."""
    def __init__(self, rate: int = TARGET_SR, window_s: float = WINDOW_SECONDS,
                 overlap_s: float = OVERLAP_SECONDS):
        if not (0 <= overlap_s < window_s):
            raise ValueError("overlap must be less than window")
        self.rate = rate
        self.window = round(window_s * rate)
        self.overlap = round(overlap_s * rate)
        self.step = self.window - self.overlap
        self.buffer = np.empty(0, dtype=np.float32)
        self.processed_samples = 0
        self.has_emitted = False

    def push(self, samples: np.ndarray) -> list[tuple[float, np.ndarray]]:
        self.buffer = np.concatenate([self.buffer, samples])
        chunks = []
        while len(self.buffer) >= self.window:
            chunks.append((self.processed_samples / self.rate,
                           self.buffer[:self.window].copy()))
            self.buffer = self.buffer[self.step:]
            self.processed_samples += self.step
            self.has_emitted = True
        return chunks

    def finish(self) -> list[tuple[float, np.ndarray]]:
        # Do not transcribe a short fragment containing only duplicated overlap.
        min_len = round(0.25 * self.rate) if not self.has_emitted else self.overlap + round(0.25 * self.rate)
        if len(self.buffer) >= min_len:
            result = [(self.processed_samples / self.rate, self.buffer.copy())]
        else:
            result = []
        self.buffer = np.empty(0, dtype=np.float32)
        return result


class SentenceChunker:
    """Endpoint on a pause, with a bounded window for continuous speech.

    Uses 20 ms energy frames (not linguistic sentence detection). Keeps 160 ms
    before speech so quiet consonants at the start are not discarded.
    """
    def __init__(self, rate: int = TARGET_SR, max_s: float = WINDOW_SECONDS,
                 pause_s: float = PAUSE_SECONDS, overlap_s: float = 0.0):
        if max_s < 0.5 or pause_s <= 0:
            raise ValueError("max_s must be >= 0.5 and pause_s must be positive")
        if not 0 <= overlap_s < max_s:
            raise ValueError("overlap_s must be >= 0 and less than max_s")
        self.rate = rate
        self.frame_size = round(rate * 0.02)
        self.max_samples = round(rate * max_s)
        self.pause_samples = round(rate * pause_s)
        self.overlap_samples = round(rate * overlap_s)
        self.pending = np.empty(0, dtype=np.float32)
        self.frames: list[np.ndarray] = []
        self.preroll: list[np.ndarray] = []
        self.clock = 0
        self.start = 0
        self.length = 0
        self.quiet = 0
        self.voiced = 0
        self.silence_dbfs = SILENCE_DBFS

    def _emit(self, continuation: bool = False) -> list[tuple[float, np.ndarray]]:
        chunks = []
        if self.voiced >= round(self.rate * 0.16):
            chunks.append((self.start / self.rate, np.concatenate(self.frames)))
        tail = (np.concatenate(self.frames)[-self.overlap_samples:].copy()
                if continuation and self.overlap_samples and chunks else None)
        self.frames = []
        self.length = self.quiet = self.voiced = 0
        if tail is not None:
            self.frames = [tail]
            self.length = len(tail)
            self.start = self.clock - self.length
        return chunks

    def _frame(self, frame: np.ndarray) -> list[tuple[float, np.ndarray]]:
        speech = dbfs(frame) >= self.silence_dbfs
        if not self.frames:
            if not speech:
                self.preroll.append(frame.copy())
                self.preroll = self.preroll[-8:]
                self.clock += len(frame)
                return []
            self.frames = self.preroll
            self.preroll = []
            self.length = sum(len(f) for f in self.frames)
            self.start = self.clock - self.length
        self.frames.append(frame.copy())
        self.length += len(frame)
        self.clock += len(frame)
        self.voiced += len(frame) if speech else 0
        self.quiet = 0 if speech else self.quiet + len(frame)
        if self.quiet >= self.pause_samples or self.length >= self.max_samples:
            return self._emit(continuation=self.quiet < self.pause_samples)
        return []

    def push(self, samples: np.ndarray) -> list[tuple[float, np.ndarray]]:
        self.pending = np.concatenate([self.pending, samples])
        chunks = []
        count = len(self.pending) // self.frame_size * self.frame_size
        for offset in range(0, count, self.frame_size):
            chunks.extend(self._frame(self.pending[offset:offset + self.frame_size]))
        self.pending = self.pending[count:].copy()
        return chunks

    def finish(self) -> list[tuple[float, np.ndarray]]:
        chunks = self._frame(self.pending) if len(self.pending) else []
        self.pending = np.empty(0, dtype=np.float32)
        chunks.extend(self._emit())
        self.preroll = []
        return chunks


def normalize_word(word: str) -> str:
    return re.sub(r"[^\w]", "", word, flags=re.UNICODE).casefold()


def remove_duplicate_prefix(previous: str, new_text: str) -> str:
    """Remove overlapping words from consecutive ASR windows (simple heuristic)."""
    a, b = previous.split(), new_text.split()
    if not b:
        return ""
    a_norm = [normalize_word(s) for s in a]
    b_norm = [normalize_word(s) for s in b]
    for size in range(min(len(a_norm), len(b_norm), 18), 0, -1):
        if a_norm[-size:] == b_norm[:size]:
            return " ".join(b[size:])
    # Entire short result already appears at the end of history.
    return new_text.strip()


@dataclass
class ASRResult:
    text: str
    start: float
    end: float


class SpeechModel:
    """Lazy-loaded shared ASR model to avoid downloading until first session."""
    def __init__(self) -> None:
        self.model: Any = None
        self.lock = threading.Lock()
        self.warmed = False
        self.dll_handles: list[Any] = []

    def configure_cuda_libraries(self) -> None:
        """Find optional NVIDIA runtime wheels without changing system PATH."""
        if os.name != "nt" or self.dll_handles:
            return
        base = Path(sysconfig.get_paths()["purelib"]) / "nvidia"
        folders = [base / package / folder for package in ("cublas", "cudnn", "cuda_runtime")
                   for folder in ("bin", "lib")]
        existing = [str(folder) for folder in folders if folder.is_dir()]
        for folder in existing:
            self.dll_handles.append(os.add_dll_directory(folder))
        if existing:
            os.environ["PATH"] = os.pathsep.join(existing + [os.environ.get("PATH", "")])
            # Load the dispatch library from the same cuDNN distribution as its
            # component DLLs, before CTranslate2 imports its bundled dispatcher.
            import ctypes
            dispatcher = base / "cudnn" / "bin" / "cudnn64_9.dll"
            if dispatcher.is_file():
                self.dll_handles.append(ctypes.WinDLL(str(dispatcher)))

    def get_model(self) -> Any:
        if self.model is None:
            if os.getenv("WHISPER_DEVICE", "cpu") in {"cuda", "auto"}:
                self.configure_cuda_libraries()
            from faster_whisper import WhisperModel
            from faster_whisper.utils import download_model
            from huggingface_hub.errors import LocalEntryNotFoundError
            name = os.getenv("WHISPER_MODEL", "small")
            device = os.getenv("WHISPER_DEVICE", "cpu")
            compute_type = os.getenv("WHISPER_COMPUTE_TYPE", "int8" if device == "cpu" else "default")
            logger.info("Loading Whisper model=%s device=%s compute=%s", name, device, compute_type)
            # Prefer a complete cached snapshot; avoid an online metadata request
            # on every start when the model is already downloaded.
            model_path = name
            if not Path(name).is_dir():
                try:
                    cached = Path(download_model(name, local_files_only=True))
                    required = ("model.bin", "config.json", "tokenizer.json")
                    if all((cached / f).is_file() for f in required) and list(cached.glob("vocabulary.*")):
                        model_path = str(cached)
                except LocalEntryNotFoundError:
                    pass
            self.model = WhisperModel(model_path, device=device, compute_type=compute_type)
        return self.model

    def prepare(self) -> None:
        if os.getenv("MOCK_ASR", "0") != "1":
            with self.lock:
                model = self.get_model()
                if not self.warmed:
                    # Exercise inference too: missing CUDA DLLs often surface only
                    # when the first audio is encoded, after model construction.
                    segments, _ = model.transcribe(np.zeros(8000, dtype=np.float32),
                                                   language="en", beam_size=1,
                                                   vad_filter=False, without_timestamps=True)
                    list(segments)
                    self.warmed = True

    def transcribe(self, pcm: np.ndarray, language: str | None,
                   prompt: str | None = None) -> tuple[list[ASRResult], str]:
        if os.getenv("MOCK_ASR", "0") == "1":
            return [ASRResult("Đây là phụ đề MÔ PHỎNG để kiểm tra giao diện.", 0, len(pcm) / TARGET_SR)], "vi"
        # One lock protects initial loading and serializes GPU access across browser sessions.
        with self.lock:
            model = self.get_model()
            segments, info = model.transcribe(
                pcm,
                language=language,
                task="transcribe",
                beam_size=BEAM_SIZE,
                temperature=0,
                condition_on_previous_text=False,
                initial_prompt=prompt,
                vad_filter=VAD_FILTER,
                vad_parameters={"min_silence_duration_ms": 300, "speech_pad_ms": 200},
                word_timestamps=False,
            )
            return ([ASRResult(s.text.strip(), float(s.start), float(s.end))
                     for s in segments if s.text.strip()], info.language or "auto")


speech_model = SpeechModel()


def translate_text(text: str, target: str, source_language: str | None) -> str:
    if target == "original" or not text:
        return text
    if source_language == target:
        return text
    # NOTE: Online, unofficial provider. Sends ONLY the recognized text, NOT audio/video.
    from deep_translator import GoogleTranslator
    return GoogleTranslator(source="auto", target=target).translate(text) or text


LANGUAGES = {"auto", "vi", "en", "ja", "ko", "zh", "fr", "es"}
TARGETS = {"original", "vi", "en", "ja", "ko", "zh-CN", "fr", "es"}


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket) -> None:
    await ws.accept()
    outbound_lock = asyncio.Lock()
    settings: dict[str, Any] = {"source_language": None, "target_language": "original", "energy_gate": True}
    chunker = SentenceChunker(overlap_s=OVERLAP_SECONDS)
    queue: asyncio.Queue[tuple[float, np.ndarray] | None] = asyncio.Queue(maxsize=MAX_QUEUE)
    translation_queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue(maxsize=MAX_QUEUE)
    segment_id = 0
    connected = True
    model_task: asyncio.Task | None = None
    history = ""
    history_language: str | None = None
    last_audio_end = -1.0

    async def tell(event_type: str, **extra: Any) -> None:
        nonlocal connected
        async with outbound_lock:
            if connected:
                try:
                    await ws.send_json({"type": event_type, **extra})
                except (WebSocketDisconnect, RuntimeError, OSError):
                    connected = False

    async def with_progress(function: Any, message: str, *args: Any) -> Any:
        started = time.monotonic()
        await tell("status", message=message)
        task = asyncio.create_task(asyncio.to_thread(function, *args))
        while not task.done():
            done, _ = await asyncio.wait({task}, timeout=3)
            if not done:
                await tell("status", message=f"{message} ({time.monotonic() - started:.0f}s)")
        return await task

    async def prepare_model() -> bool:
        try:
            await with_progress(speech_model.prepare,
                                "Đang nạp Whisper (lần đầu có thể cần tải model)...")
            await tell("status", message="Whisper sẵn sàng. Nói hoặc phát video để nhận transcript.")
            return True
        except Exception as exc:
            logger.exception("Model loading failed")
            await tell("error", message=f"Không nạp được Whisper: {type(exc).__name__}: {exc}")
            return False

    async def process_translations() -> None:
        while True:
            item = await translation_queue.get()
            try:
                if item is None:
                    return
                if not connected:
                    continue
                try:
                    translation = await asyncio.wait_for(asyncio.to_thread(
                        translate_text, item["text"], item["target"], item["language"]), timeout=12)
                    await tell("translation", id=item["id"], translation=translation, translation_error=None)
                except Exception as exc:
                    logger.warning("Translation failed: %s", exc)
                    await tell("translation", id=item["id"], translation=None,
                               translation_error=f"Dịch thất bại: {type(exc).__name__}")
            finally:
                translation_queue.task_done()

    async def process_chunks() -> None:
        nonlocal segment_id, history, history_language, last_audio_end
        while True:
            item = await queue.get()
            if item is None:
                queue.task_done()
                break
            start, pcm = item
            try:
                if not connected:
                    continue
                if model_task is not None and not await model_task:
                    continue
                level = dbfs(pcm)
                if settings["energy_gate"] and level < SILENCE_DBFS:
                    await tell("status", message="Bỏ qua đoạn quá nhỏ (energy gate)", rms_dbfs=round(level, 1))
                    continue
                source_language = settings["source_language"]
                overlaps = start < last_audio_end - 0.01
                if (start > last_audio_end + 2 or
                        source_language is not None and source_language != history_language):
                    history = ""
                context = " ".join(history.split()[-CONTEXT_WORDS:]) if CONTEXT_WORDS else ""
                prompt = " ".join(filter(None, [os.getenv("WHISPER_INITIAL_PROMPT", ""), context])) or None
                began = time.monotonic()
                results, detected_lang = await with_progress(
                    speech_model.transcribe,
                    f"Đang nhận diện câu ({len(pcm)/TARGET_SR:.1f}s audio)...",
                    pcm, source_language, prompt)
                inference_seconds = time.monotonic() - began
                audio_seconds = len(pcm) / TARGET_SR
                last_audio_end = start + audio_seconds
                history_language = detected_lang
                remaining_history = history
                logger.info("ASR %.2fs / %.2fs audio; RTF=%.2f; pending=%s",
                            inference_seconds, audio_seconds, inference_seconds / audio_seconds, queue.qsize())
                if not results:
                    await tell("status", message="Chưa nhận ra lời nói. Kiểm tra tiếng video hoặc chọn đúng ngôn ngữ người nói.")
                for result in results:
                    new = result.text.strip()
                    if overlaps:
                        # Compare only against the previous chunk, not against other
                        # results in this chunk. Paused, repeated sentences are kept.
                        new = remove_duplicate_prefix(remaining_history, new)
                        if new:
                            overlaps = False
                    if not new:
                        continue
                    history = (history + " " + new).strip()[-2000:]
                    target = settings["target_language"]
                    segment_id += 1
                    segment_start = min(audio_seconds, max(0.0, result.start))
                    segment_end = min(audio_seconds, max(segment_start, result.end))
                    await tell("segment", id=segment_id, text=new, translation=None,
                               start=round(start + segment_start, 2),
                               end=round(start + segment_end, 2), language=detected_lang,
                               target=target, translation_error=None,
                               simulated=os.getenv("MOCK_ASR", "0") == "1",
                               inference_seconds=round(inference_seconds, 2))
                    if target != "original":
                        if translation_queue.full():
                            await tell("translation", id=segment_id, translation=None,
                                       translation_error="Dịch đang chậm; đã giữ lại câu gốc.")
                        else:
                            translation_queue.put_nowait(dict(id=segment_id, text=new, target=target, language=detected_lang))
                if results:
                    message = f"ASR {inference_seconds:.1f}s / {audio_seconds:.1f}s audio · chờ {queue.qsize()} đoạn"
                    await tell("status", message=message, inference_seconds=round(inference_seconds, 2),
                               audio_seconds=round(audio_seconds, 2), queue_size=queue.qsize())
                    if inference_seconds > audio_seconds:
                        await tell("warning", message="Nhận diện chậm hơn audio: độ trễ sẽ tăng. Dùng GPU hoặc model nhỏ hơn.")
            except Exception as exc:
                logger.exception("Chunk processing failed")
                await tell("error", message=f"Lỗi xử lý: {type(exc).__name__}: {exc}")
            finally:
                queue.task_done()

    worker = asyncio.create_task(process_chunks())
    translator = asyncio.create_task(process_translations())
    received_any = False
    try:
        await tell("ready", message="WebSocket đã kết nối", mock=os.getenv("MOCK_ASR", "0") == "1")
        while True:
            event = await ws.receive()
            if event["type"] == "websocket.disconnect":
                connected = False
                break
            if event.get("text") is not None:
                try:
                    data = json.loads(event["text"])
                except json.JSONDecodeError:
                    await tell("error", message="JSON không hợp lệ")
                    continue
                action = data.get("type")
                if action in {"config", "update"}:
                    rate = int(data.get("sample_rate", settings.get("sample_rate", 48_000)))
                    if not (8_000 <= rate <= 192_000):
                        await tell("error", message="Sample rate không hợp lệ")
                        continue
                    source_language = data.get("source_language", "auto")
                    target_language = data.get("target_language", "original")
                    if source_language not in LANGUAGES or target_language not in TARGETS:
                        await tell("error", message="Ngôn ngữ không hợp lệ")
                        continue
                    if received_any and rate != settings["sample_rate"]:
                        await tell("error", message="Không thể thay đổi sample rate giữa chừng")
                        continue
                    settings.update(sample_rate=rate,
                                    source_language=None if source_language == "auto" else source_language,
                                    target_language=target_language,
                                    energy_gate=bool(data.get("energy_gate", True)))
                    # When the optional gate is disabled, still endpoint on digital
                    # silence but allow very quiet speech into the recognizer.
                    chunker.silence_dbfs = SILENCE_DBFS if settings["energy_gate"] else -80.0
                    await tell("config_ok", message=f"Audio input: {rate} Hz")
                    if model_task is None:
                        model_task = asyncio.create_task(prepare_model())
                elif action == "stop":
                    break
                else:
                    await tell("error", message="Lệnh không được hỗ trợ")
            elif event.get("bytes") is not None:
                if "sample_rate" not in settings:
                    await tell("error", message="Cần gửi config trước audio")
                    continue
                blob = event["bytes"]
                if not blob or len(blob) % 4 != 0 or len(blob) > 1_600_000:
                    await tell("error", message="Audio chunk không hợp lệ")
                    continue
                received_any = True
                float_pcm = np.frombuffer(blob, dtype="<f4")
                pcm = resample_pcm(float_pcm, settings["sample_rate"])
                for item in chunker.push(pcm):
                    if queue.full():
                        queue.get_nowait()
                        queue.task_done()
                        await tell("warning", message="Máy xử lý chậm: bỏ qua 1 audio window để giảm trễ")
                    queue.put_nowait(item)
    except (WebSocketDisconnect, RuntimeError):
        pass
    except Exception as exc:
        logger.exception("Socket error")
        try:
            await tell("error", message=f"Lỗi WebSocket: {exc}")
        except Exception:
            pass
    finally:
        for item in chunker.finish():
            if queue.full():
                queue.get_nowait()
                queue.task_done()
            queue.put_nowait(item)
        await queue.put(None)
        await worker
        await translation_queue.put(None)
        await translator
        if model_task is not None:
            await model_task
        try:
            await tell("finished", message="Đã kết thúc, transcript đã được xử lý")
            await ws.close()
        except Exception:
            pass
