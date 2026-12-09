
import sounddevice as sd
import numpy as np
import webrtcvad
import queue
import threading
import re
import time

from faster_whisper import WhisperModel
from collections import deque
from difflib import SequenceMatcher

# =========================
# Налаштування
# =========================

SAMPLE_RATE = 16000
FRAME_DURATION = 30
FRAME_SIZE = int(SAMPLE_RATE * FRAME_DURATION / 1000)

SILENCE_LIMIT = 250
MIN_AUDIO_LENGTH = 0.4
MAX_AUDIO_LENGTH = 3.0

VAD_MODE = 2

LANGUAGE = "en"
SIMILARITY = 0.3

# =========================
# Спели
# =========================

SPELLS = [
    "fireball",
    "freeze",
    "divine light",
    "lightning",
    "heal",
    "shield",
    "dark blast",
    "diputat",
    "baby baby baby"
]

# Попередня компіляція
SPELL_WORDS = [(s, s.split()) for s in SPELLS]

# =========================
# Модель
# =========================

print("Loading model...")

model = WhisperModel(
    "tiny",
    device="cpu",
    compute_type="int8",
    cpu_threads=4,
    num_workers=1
)

vad = webrtcvad.Vad(VAD_MODE)

print("Start listening!")

audio_queue = queue.Queue(maxsize=1)

# =========================
# Пошук спела
# =========================

def find_spell(text):

    words = re.findall(r"[a-z]+", text.lower())

    best_spell = None
    best_score = 0

    for spell, spell_words in SPELL_WORDS:

        count = len(spell_words)

        for i in range(len(words) - count + 1):

            phrase = " ".join(words[i:i + count])

            score = SequenceMatcher(
                None,
                phrase,
                spell
            ).ratio()

            if score > best_score:
                best_score = score
                best_spell = spell

    if best_score >= SIMILARITY:
        return best_spell

    return None


# =========================
# Розпізнавання
# =========================

def recognize(audio):

    audio = np.concatenate(audio).flatten()

    audio = audio.astype(np.float32)

    segments, info = model.transcribe(
        audio,
        language=LANGUAGE,
        beam_size=1,
        best_of=1,
        vad_filter=False,
        condition_on_previous_text=False,
    )

    text = " ".join(
        segment.text.strip()
        for segment in segments
    ).lower()

    if not text:
        return

    print("Recognised:", text)

    spell = find_spell(text)

    if spell:
        print(f"CAST: {spell}\n")


# =========================
# Потік Whisper
# =========================

def recognition_worker():

    while True:

        audio = audio_queue.get()

        try:
            start = time.perf_counter()

            recognize(audio)

            elapsed = time.perf_counter() - start

            print(f"Recognition time: {elapsed:.2f}s")

        except Exception as e:
            print("Recognition error:", e)

        finally:
            audio_queue.task_done()


threading.Thread(
    target=recognition_worker,
    daemon=True
).start()


# =========================
# Прослуховування
# =========================

audio_buffer = []
pre_buffer = deque(maxlen=5)

is_speaking = False
silence_frames = 0
speech_frames = 0

MAX_FRAMES = int(MAX_AUDIO_LENGTH * 1000 / FRAME_DURATION)


def finish_recording():

    global audio_buffer
    global is_speaking
    global silence_frames
    global speech_frames

    finished_audio = audio_buffer

    audio_buffer = []
    silence_frames = 0
    speech_frames = 0
    is_speaking = False

    duration = len(finished_audio) * FRAME_DURATION / 1000

    if duration < MIN_AUDIO_LENGTH:
        return

    # Не накопичуємо записи, якщо Whisper зайнятий
    if not audio_queue.full():

        audio_queue.put_nowait(finished_audio)

    else:
        print("Skipped: Whisper is busy")


def callback(indata, frames, time_info, status):

    global is_speaking
    global silence_frames
    global speech_frames
    global audio_buffer

    if status:
        pass

    # VAD
    pcm = np.clip(
        indata[:, 0] * 32768,
        -32768,
        32767
    ).astype(np.int16)

    speech = vad.is_speech(
        pcm.tobytes(),
        SAMPLE_RATE
    )

    frame = indata.copy()

    if not is_speaking:

        pre_buffer.append(frame)

    if speech:

        if not is_speaking:

            is_speaking = True

            audio_buffer = list(pre_buffer)

            pre_buffer.clear()

            speech_frames = 0

        silence_frames = 0
        speech_frames += 1

        audio_buffer.append(frame)

    elif is_speaking:

        silence_frames += 1
        audio_buffer.append(frame)

    # Перевірка максимальної тривалості
    if is_speaking:

        if len(audio_buffer) >= MAX_FRAMES:

            finish_recording()
            return

        # Завершення після тиші
        if silence_frames * FRAME_DURATION >= SILENCE_LIMIT:

            finish_recording()


# =========================
# Запуск
# =========================

try:

    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
        blocksize=FRAME_SIZE,
        callback=callback,
    ):

        while True:
            sd.sleep(100)

except KeyboardInterrupt:

    print("\nStopped.")
