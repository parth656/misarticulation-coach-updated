# NeuroSpeech Coach (early Whisper version)

> **Status: early draft, superseded by [speechh](https://github.com/parth656/speechh).** Kept for reference; new work happens there.

A Streamlit app that records or uploads speech, transcribes it with [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (CPU, int8), and lists words worth practising. It works on the **transcript and Whisper's per-word confidence**, not on phonemes, so it cannot prove a mispronunciation.

## How it works

Two analysis modes (`app.py`):

- **Read a reference passage:** you paste the text you plan to read, the app aligns it with the recognised words (word-level edit distance) and flags content words that were missed, added, or recognised as a different word (spelling similarity below 0.88 or confidence below the threshold). Common stop words are skipped.
- **Free speech:** no reference; it only lists content words (not stop words, at least the chosen length) whose recognition confidence is below the threshold. The app itself warns that this "cannot prove pronunciation errors".

Sidebar settings: Whisper model, review threshold (default 0.55), minimum word length, maximum number of focus words. The language is fixed to English.

| Model option | Whisper model | Notes in the UI |
|---|---|---|
| Distil Large V3 (default) | `distil-large-v3` | English; recommended balance |
| Large V3 Turbo | `large-v3-turbo` | multilingual, heavy for free hosting |
| Large V3 | `large-v3` | may exceed free Streamlit Cloud memory |
| Medium / Small / Base English | `medium.en`, `small.en`, `base.en` | lower-memory fallbacks |

Only one model is kept in memory (`st.cache_resource(max_entries=1)`). Audio is written to a temporary file for transcription and deleted afterwards.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The first run downloads the selected model from the Hugging Face Hub, so it needs internet access and disk space.

## Files

- `app.py`: the whole app.
- `speech_analyzer.py`: an earlier `SpeechAnalyzer` class that `app.py` does not import; safe to delete.
- `requirements.txt`: pinned `streamlit`, `audio-recorder-streamlit`, `faster-whisper`, `rapidfuzz` (listed but not imported anywhere).

## Limitations

- Speech-to-text is not phoneme-level assessment; accent, noise and microphone quality all change the confidence scores.
- There are no tests and no measured accuracy.
- It is a practice aid, not a clinical diagnosis or a replacement for a speech-language pathologist.
