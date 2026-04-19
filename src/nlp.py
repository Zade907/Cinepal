from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


GENRES = [
    "action",
    "adventure",
    "animation",
    "comedy",
    "crime",
    "drama",
    "family",
    "fantasy",
    "historical",
    "horror",
    "music",
    "mystery",
    "romance",
    "sci-fi",
    "science fiction",
    "thriller",
]

MOODS = [
    "funny",
    "sad",
    "thrilling",
    "romantic",
    "emotional",
    "inspirational",
    "dark",
    "light",
    "wholesome",
]

SURPRISE_PHRASES = ["surprise me", "anything works", "anything good", "recommend anything"]


@dataclass
class Preferences:
    raw_text: str
    genres: list[str] = field(default_factory=list)
    mood: Optional[str] = None
    reference_movie: Optional[str] = None
    surprise_me: bool = False


def _normalize_genre(value: str) -> str:
    if value == "science fiction":
        return "sci-fi"
    return value


def extract_preferences(text: str, known_titles: Optional[list[str]] = None) -> Preferences:
    normalized_text = text.lower()
    titles = known_titles or []

    detected_genres: list[str] = []
    for genre in GENRES:
        if genre in normalized_text:
            normalized_genre = _normalize_genre(genre)
            if normalized_genre not in detected_genres:
                detected_genres.append(normalized_genre)

    detected_mood = None
    for mood in MOODS:
        if mood in normalized_text:
            detected_mood = mood
            break

    reference_movie = None
    for title in titles:
        if title.lower() in normalized_text:
            reference_movie = title
            break

    surprise_me = any(phrase in normalized_text for phrase in SURPRISE_PHRASES)

    return Preferences(
        raw_text=text,
        genres=detected_genres,
        mood=detected_mood,
        reference_movie=reference_movie,
        surprise_me=surprise_me,
    )