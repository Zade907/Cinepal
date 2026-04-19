from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Optional
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .nlp import Preferences, extract_preferences


@dataclass
class AgentConfig:
    api_key: Optional[str]
    base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai"
    model: str = "gemini-2.5-flash"


@dataclass
class AgentAnalysis:
    preferences: Preferences
    summary: str
    raw_payload: dict
    used_agent: bool


def analyze_text(
    text: str,
    known_titles: list[str],
    config: Optional[AgentConfig] = None,
) -> AgentAnalysis:
    fallback_preferences = extract_preferences(text, known_titles=known_titles)
    if config is None or not config.api_key:
        return AgentAnalysis(
            preferences=fallback_preferences,
            summary="Using local preference extraction because no agent key was provided.",
            raw_payload={},
            used_agent=False,
        )

    try:
        payload = _chat_completion_payload(text, known_titles, config)
        structured = _parse_structured_payload(payload)
        return AgentAnalysis(
            preferences=structured,
            summary=payload.get("summary", "Agent analysis completed."),
            raw_payload=payload,
            used_agent=True,
        )
    except Exception as exc:
        return AgentAnalysis(
            preferences=fallback_preferences,
            summary=(
                "The agent API was unavailable, so the app used the local recommendation parser. "
                f"Reason: {exc}"
            ),
            raw_payload={},
            used_agent=False,
        )


def _chat_completion_payload(text: str, known_titles: list[str], config: AgentConfig) -> dict:
    titles_preview = ", ".join(known_titles[:20])
    prompt = (
        "You are a movie preference extraction agent. "
        "Return ONLY valid JSON with keys: genres (array of strings), mood (string or null), "
        "reference_movie (string or null), surprise_me (boolean), summary (string). "
        "Use only titles from the provided catalog when selecting a reference movie. "
        f"Catalog titles: {titles_preview}. "
        f'User request: "{text}".'
    )

    request_body = {
        "model": config.model,
        "messages": [
            {"role": "system", "content": "You extract movie preferences and respond strictly as JSON."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.1,
    }

    request = Request(
        f"{config.base_url.rstrip('/')}/chat/completions",
        data=json.dumps(request_body).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {config.api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )

    try:
        with urlopen(request, timeout=45) as response:
            response_payload = json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        body = exc.read().decode("utf-8", errors="ignore")
        raise RuntimeError(f"Agent API request failed: {body or exc.reason}") from exc
    except URLError as exc:
        raise RuntimeError(f"Agent API is unreachable: {exc.reason}") from exc

    choices = response_payload.get("choices", [])
    if not choices:
        raise RuntimeError("The agent API returned no choices.")

    message = choices[0].get("message", {})
    content = message.get("content", "").strip()
    if not content:
        raise RuntimeError("The agent API returned an empty response.")

    try:
        return json.loads(content)
    except json.JSONDecodeError as exc:
        start = content.find("{")
        end = content.rfind("}")
        if start != -1 and end != -1 and end > start:
            return json.loads(content[start : end + 1])
        raise RuntimeError("The agent response was not valid JSON.") from exc


def _parse_structured_payload(payload: dict) -> Preferences:
    genres = payload.get("genres") or []
    if not isinstance(genres, list):
        genres = []

    normalized_genres = []
    for genre in genres:
        if isinstance(genre, str):
            value = genre.strip().lower()
            if value and value not in normalized_genres:
                normalized_genres.append(value)

    mood = payload.get("mood")
    if not isinstance(mood, str):
        mood = None
    else:
        mood = mood.strip().lower() or None

    reference_movie = payload.get("reference_movie")
    if not isinstance(reference_movie, str):
        reference_movie = None
    else:
        reference_movie = reference_movie.strip() or None

    surprise_me = bool(payload.get("surprise_me", False))
    summary = payload.get("summary")
    if not isinstance(summary, str):
        summary = ""

    return Preferences(
        raw_text=summary or "",
        genres=normalized_genres,
        mood=mood,
        reference_movie=reference_movie,
        surprise_me=surprise_me,
    )