# 🎙️ Voice to Text

Convert speech to text from audio files or live microphone recordings using **OpenAI Whisper** (via `faster-whisper`).

## Features
- Upload audio (`mp3, wav, m4a, ogg, flac, webm, mp4`) **or** record from mic
- 90+ languages incl. **Hindi, Telugu, Tamil, Bengali, Marathi...**
- Auto language detection with confidence
- **Translate** any language → English
- Timestamps per sentence
- Export as `.txt` or `.srt` subtitles
- Silence skipping (VAD)
- Runs locally — **no API key required**, no ffmpeg install needed

## Setup
```bash
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac/Linux

pip install -r requirements.txt
streamlit run app.py
```
> Microphone recording works on `localhost` or HTTPS only (browser security rule).

## Model Sizes
| Size | Download | Speed (CPU) | Accuracy |
|------|---------|-------------|----------|
| tiny | ~75 MB | Very fast | Basic |
| base | ~145 MB | Fast | Good (default) |
| small | ~480 MB | Medium | Better — recommended for Indian languages |
| medium | ~1.5 GB | Slow | Best here |

## How It Works
1. Audio is converted to a 16 kHz log-Mel spectrogram (a "picture" of sound).
2. Whisper's **encoder** reads the spectrogram.
3. Whisper's **decoder** generates text token by token (like a language model).
4. `faster-whisper` uses CTranslate2 + int8 quantization → ~4× faster than original Whisper on CPU.

## Tech Stack
| Part | Tool |
|------|------|
| UI | Streamlit (`st.audio_input` for mic) |
| Model | Whisper via faster-whisper |

## Ideas to Extend
- Speaker diarization (who said what) with `pyannote.audio`
- Summarize the transcript (combine with the Text Summarizer project!)
- Live YouTube video transcription
