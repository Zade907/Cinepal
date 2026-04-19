from __future__ import annotations

from typing import Optional


def get_voice_input(timeout: Optional[int] = None, phrase_time_limit: Optional[int] = None) -> str:
    try:
        import speech_recognition as sr
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError(
            "SpeechRecognition is not installed. Install dependencies with pip install -r requirements.txt."
        ) from exc

    recognizer = sr.Recognizer()
    with sr.Microphone() as source:
        print("Listening...")
        if timeout is not None:
            audio = recognizer.listen(source, timeout=timeout, phrase_time_limit=phrase_time_limit)
        else:
            audio = recognizer.listen(source, phrase_time_limit=phrase_time_limit)

    try:
        return recognizer.recognize_google(audio)
    except sr.UnknownValueError as exc:
        raise RuntimeError("Could not understand the audio input.") from exc
    except sr.RequestError as exc:
        raise RuntimeError("Google Speech Recognition is unavailable right now.") from exc


def get_text_input(prompt: str = "Describe the movie you want: ") -> str:
    return input(prompt).strip()