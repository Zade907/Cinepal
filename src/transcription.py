from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Optional


def transcribe_audio_bytes(
    audio_bytes: bytes,
    api_key: Optional[str] = None,
    language_code: str = "en-US",
) -> str:
    if not audio_bytes:
        raise ValueError("No audio was provided.")

    return _transcribe_with_speech_recognition(audio_bytes)


def _transcribe_with_speech_recognition(audio_bytes: bytes) -> str:
    try:
        import speech_recognition as sr
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError(
            "SpeechRecognition is not installed. Install the project dependencies first."
        ) from exc

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
        temp_file.write(audio_bytes)
        temp_path = Path(temp_file.name)

    recognizer = sr.Recognizer()
    try:
        with sr.AudioFile(str(temp_path)) as source:
            audio_data = recognizer.record(source)
        return recognizer.recognize_google(audio_data)
    except sr.UnknownValueError as exc:
        raise RuntimeError("Could not understand the audio input.") from exc
    except sr.RequestError as exc:
        raise RuntimeError("Google Speech Recognition is unavailable right now.") from exc
    finally:
        try:
            os.remove(temp_path)
        except OSError:
            pass
