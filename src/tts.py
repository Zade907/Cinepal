from __future__ import annotations

import io


def synthesize_speech(text: str, language: str = "en") -> bytes:
    try:
        from gtts import gTTS
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError(
            "gTTS is not installed. Install the project dependencies first."
        ) from exc

    audio_buffer = io.BytesIO()
    speech = gTTS(text=text, lang=language, slow=False)
    speech.write_to_fp(audio_buffer)
    return audio_buffer.getvalue()


def speak(text: str) -> None:
    raise RuntimeError("Browser playback is handled in the Streamlit UI.")