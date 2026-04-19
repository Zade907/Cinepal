from __future__ import annotations

import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from src.agent import AgentConfig, analyze_text
from src.nlp import Preferences
from src.recommender import MovieRecommender, recommend_movies_frame, resolve_dataset_path
from src.transcription import transcribe_audio_bytes
from src.tts import synthesize_speech


PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_PATH = resolve_dataset_path()
ENV_PATH = PROJECT_ROOT / ".env"

load_dotenv(ENV_PATH, override=True)


@st.cache_data(show_spinner=False)
def load_recommender() -> MovieRecommender:
    return MovieRecommender.from_csv(DATASET_PATH)


def _read_audio_value(audio_value) -> bytes | None:
    if audio_value is None:
        return None
    if hasattr(audio_value, "getvalue"):
        return audio_value.getvalue()
    if hasattr(audio_value, "read"):
        return audio_value.read()
    if isinstance(audio_value, (bytes, bytearray)):
        return bytes(audio_value)
    return None


def _build_prompt_sources(text_value: str, transcript_value: str) -> str:
    parts = [part.strip() for part in [text_value, transcript_value] if part and part.strip()]
    return " ".join(parts).strip()


def _build_response(movies_frame, user_text: str, analysis_summary: str) -> str:
    titles = movies_frame["title"].tolist()
    if not titles:
        return f'No confident recommendation was found for "{user_text}".'
    recommendation_line = "I recommend " + ", ".join(titles) + "."
    if analysis_summary:
        return f"{recommendation_line} {analysis_summary}"
    return recommendation_line


def _render_movie_cards(movies_frame) -> None:
    if movies_frame.empty:
        st.warning("No recommendations matched the current prompt.")
        return

    card_columns = st.columns(min(3, len(movies_frame)))
    for index, (_, row) in enumerate(movies_frame.iterrows()):
        column = card_columns[index % len(card_columns)]
        with column:
            st.markdown(
                f"""
                <div class=\"movie-card\">
                    <div class=\"movie-title\">{row['title']}</div>
                    <div class=\"movie-meta\">Genre: {row['genre']}</div>
                    <div class=\"movie-meta\">Rating: {row['rating']:.1f}</div>
                    <div class=\"movie-keywords\">{row['keywords']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def main() -> None:
    st.set_page_config(
        page_title="Cinepal",
        page_icon="🎬",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.markdown(
        """
        <style>
        :root {
            --bg: #0d1117;
            --panel: rgba(17, 24, 39, 0.92);
            --panel-border: rgba(255, 255, 255, 0.08);
            --text: #e5eefb;
            --muted: #9fb3c8;
            --accent: #ffb347;
            --accent-2: #6ee7ff;
        }
        .stApp {
            background:
                radial-gradient(circle at top left, rgba(255, 179, 71, 0.18), transparent 28%),
                radial-gradient(circle at top right, rgba(110, 231, 255, 0.14), transparent 24%),
                linear-gradient(180deg, #070b12 0%, #0d1117 55%, #101827 100%);
            color: var(--text);
        }
        .hero {
            padding: 2.2rem 2rem 1.4rem 2rem;
            border: 1px solid var(--panel-border);
            border-radius: 28px;
            background: linear-gradient(145deg, rgba(12, 18, 30, 0.96), rgba(20, 28, 45, 0.85));
            box-shadow: 0 24px 60px rgba(0, 0, 0, 0.35);
            margin-bottom: 1.5rem;
        }
        .hero h1 {
            margin: 0;
            font-size: 3rem;
            line-height: 1;
            letter-spacing: -0.04em;
            color: #ffffff;
        }
        .hero p {
            margin: 0.85rem 0 0;
            color: var(--muted);
            font-size: 1rem;
            max-width: 56rem;
        }
        .glass-panel {
            border: 1px solid var(--panel-border);
            border-radius: 24px;
            background: rgba(10, 15, 24, 0.78);
            box-shadow: 0 18px 44px rgba(0, 0, 0, 0.24);
            padding: 1.2rem 1.2rem 1rem 1.2rem;
        }
        .movie-card {
            height: 100%;
            border: 1px solid var(--panel-border);
            border-radius: 22px;
            padding: 1rem;
            background: linear-gradient(180deg, rgba(16, 24, 38, 0.95), rgba(12, 17, 28, 0.92));
            box-shadow: 0 18px 40px rgba(0, 0, 0, 0.22);
            margin-bottom: 1rem;
        }
        .movie-title {
            font-size: 1.2rem;
            font-weight: 800;
            color: #ffffff;
            margin-bottom: 0.35rem;
        }
        .movie-meta {
            color: var(--muted);
            font-size: 0.92rem;
            margin-bottom: 0.15rem;
        }
        .movie-keywords {
            margin-top: 0.75rem;
            font-size: 0.88rem;
            color: var(--accent-2);
        }
        section[data-testid="stSidebar"] {
            background: rgba(7, 11, 18, 0.96);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    recommender = load_recommender()
    agent_api_key = os.getenv("AI_AGENT_API_KEY", "").strip() or None
    agent_base_url = os.getenv("AI_AGENT_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai").strip()
    agent_model = os.getenv("AI_AGENT_MODEL", "gemini-2.5-flash").strip()

    with st.sidebar:
        st.markdown("## Controls")
        input_mode = st.radio("Input source", ["Text", "Voice", "Both"], index=2)
        output_mode = st.radio("Output mode", ["Text", "Voice", "Both"], index=2)
        use_agent = st.toggle("Use AI agent", value=bool(agent_api_key))
        limit = st.slider("Recommendations", min_value=1, max_value=5, value=3)
        language_code = st.selectbox("Speech language", ["en-US", "en-GB", "en-IN"], index=0)
        st.caption("Speech input uses Python SpeechRecognition with Google recognizer.")
        st.caption(f"AI model: {agent_model}")

    st.markdown(
        """
        <div class="hero">
            <h1>Cinepal</h1>
            <p>A browser-first movie recommender with text and voice input, Google-powered speech transcription, and optional Grok-style AI parsing for richer recommendations.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    left, right = st.columns([1.08, 0.92], gap="large")

    with left:
        st.markdown('<div class="glass-panel">', unsafe_allow_html=True)
        st.subheader("Tell Cinepal what you want")
        typed_prompt = st.text_area(
            "Type your movie request",
            placeholder="Examples: sci-fi like Interstellar, something funny and light, surprise me",
            height=130,
            label_visibility="collapsed",
        )

        voice_audio = None
        if input_mode in {"Voice", "Both"}:
            st.markdown("#### Voice input")
            audio_input_widget = getattr(st, "audio_input", None)
            if audio_input_widget is not None:
                voice_audio = audio_input_widget("Record your request")
            uploaded_audio = st.file_uploader(
                "Or upload an audio clip",
                type=["wav", "mp3", "m4a", "ogg"],
                label_visibility="collapsed",
            )
            if uploaded_audio is not None:
                voice_audio = uploaded_audio
        else:
            st.info("Switch to Voice or Both in the sidebar to record a spoken prompt.")

        submitted = st.button("Generate recommendations", type="primary", use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        st.markdown('<div class="glass-panel">', unsafe_allow_html=True)
        st.subheader("Dataset snapshot")
        st.write(f"{len(recommender.dataframe)} movies loaded from the uploaded CSV dataset.")
        st.dataframe(
            recommender.dataframe[["title", "genre", "rating"]],
            use_container_width=True,
            hide_index=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)

    if submitted:
        transcript_text = ""
        if voice_audio is not None:
            audio_bytes = _read_audio_value(voice_audio)
            if audio_bytes:
                with st.spinner("Transcribing voice input..."):
                    transcript_text = transcribe_audio_bytes(audio_bytes, language_code=language_code)
            else:
                st.warning("The recorded audio could not be read.")

        final_prompt = _build_prompt_sources(typed_prompt, transcript_text)
        if not final_prompt:
            st.warning("Type a prompt or record voice input before generating recommendations.")
            st.stop()

        config = AgentConfig(api_key=agent_api_key, base_url=agent_base_url, model=agent_model) if use_agent else None
        analysis = analyze_text(final_prompt, recommender.titles(), config=config)
        preferences = analysis.preferences
        movies_frame = recommend_movies_frame(preferences, limit=limit, csv_path=DATASET_PATH)
        response_text = _build_response(movies_frame, final_prompt, analysis.summary)

        st.markdown('<div class="glass-panel">', unsafe_allow_html=True)
        st.subheader("Transcript and interpretation")
        st.write(final_prompt)
        st.caption(analysis.summary)
        if analysis.used_agent:
            st.success(f"AI agent active via {agent_model}.")
        else:
            st.info("Local parsing handled the request.")
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="glass-panel" style="margin-top:1rem;">', unsafe_allow_html=True)
        st.subheader("Recommendations")
        _render_movie_cards(movies_frame)
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="glass-panel" style="margin-top:1rem;">', unsafe_allow_html=True)
        st.subheader("Response")
        st.write(response_text)
        if output_mode in {"Voice", "Both"}:
            speech_bytes = synthesize_speech(response_text)
            st.audio(speech_bytes, format="audio/mp3")
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown(
        """
        <div style="margin-top: 1rem; color: rgba(229, 238, 251, 0.7); font-size: 0.9rem;">
            Example prompts: “I want a sci-fi movie like Interstellar”, “something emotional and romantic”, “surprise me”.
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
