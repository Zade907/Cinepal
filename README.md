# Cinepal

Cinepal is a browser-based movie recommender with a modern Streamlit UI, text and voice input, SpeechRecognition-based transcription, optional Gemini AI parsing, and browser audio output.

## Features

- Modern Streamlit interface with a polished card layout
- Type a request or record a voice prompt in the browser
- Speech-to-text using Python SpeechRecognition (Google recognizer)
- Optional AI agent support through Google Gemini API
- Text response and browser audio output
- Local CSV dataset support with content-based recommendation logic; the app auto-detects `dataset/movie_dataset.csv` first and falls back to `dataset/movies.csv`

## Project Structure

```text
Cinepal/
├── app.py
├── main.py
├── dataset/
│   └── movies.csv
├── src/
│   ├── __init__.py
│   ├── agent.py
│   ├── nlp.py
│   ├── recommender.py
│   ├── transcription.py
│   └── tts.py
├── .env
├── .env.example
├── requirements.txt
└── README.md
```

## Setup

1. Create and activate a virtual environment.
2. Install the dependencies:

```bash
pip install -r requirements.txt
```

3. Fill in the API keys in `.env`.

## Environment Variables

- `AI_AGENT_API_KEY`: Your Google Gemini API key.
- `AI_AGENT_BASE_URL`: OpenAI-compatible Gemini endpoint. Use `https://generativelanguage.googleapis.com/v1beta/openai`.
- `AI_AGENT_MODEL`: Gemini model name. Recommended: `gemini-2.5-flash`.

## Run

Launch the browser UI:

```bash
streamlit run app.py
```

or use the wrapper:

```bash
python main.py
```

## Example Inputs

- `I want a sci-fi movie like Interstellar`
- `Recommend something romantic and emotional`
- `Surprise me with something good`

## Notes

- The app uses the uploaded local CSV dataset for stable recommendations.
- If the AI agent key is missing or the request fails, Cinepal falls back to local preference extraction.
- Speech-to-text uses Python SpeechRecognition (Google recognizer route).
- Voice playback happens in the browser through Google Text-to-Speech via `gTTS`.
