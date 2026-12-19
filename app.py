import os
import tempfile
import hashlib

import streamlit as st
from faster_whisper import WhisperModel

# ---------------- PAGE CONFIGURATION ----------------
st.set_page_config(
    page_title="Voice to Text",
    page_icon="🎙️",
    layout="centered"
)

# ---------------- LANGUAGES ----------------
LANGUAGES = {
    "Auto detect": None,
    "English": "en",
    "Hindi": "hi",
    "Telugu": "te",
    "Tamil": "ta",
    "Bengali": "bn",
    "Marathi": "mr",
    "Kannada": "kn",
    "Malayalam": "ml",
    "Gujarati": "gu",
    "Urdu": "ur",
    "French": "fr",
    "Spanish": "es",
    "German": "de",
    "Japanese": "ja"
}

# ---------------- SESSION STATE ----------------
if "result" not in st.session_state:
    st.session_state.result = None

if "widget_key" not in st.session_state:
    st.session_state.widget_key = 0


def clear_audio():
    st.session_state.result = None
    st.session_state.widget_key += 1


# ---------------- WHISPER MODEL ----------------
@st.cache_resource
def load_model(model_size):
    return WhisperModel(
        model_size,
        device="cpu",
        compute_type="int8"
    )


# ---------------- SRT TIME FORMAT ----------------
def format_time(seconds):
    milliseconds = int(round(seconds * 1000))

    hours = milliseconds // 3600000
    minutes = (milliseconds % 3600000) // 60000
    secs = (milliseconds % 60000) // 1000
    ms = milliseconds % 1000

    return f"{hours:02}:{minutes:02}:{secs:02},{ms:03}"


# ---------------- CREATE SRT ----------------
def create_srt(segments):
    result = []

    for index, segment in enumerate(segments, 1):
        result.append(
            f"{index}\n"
            f"{format_time(segment['start'])} --> "
            f"{format_time(segment['end'])}\n"
            f"{segment['text']}\n"
        )

    return "\n".join(result)


# ---------------- SIDEBAR ----------------
st.sidebar.title("⚙️ Settings")

model_size = st.sidebar.selectbox(
    "Select Whisper Model",
    ["tiny", "base", "small", "medium"],
    index=0,
    help="Tiny is recommended for computers with limited RAM."
)

language_name = st.sidebar.selectbox(
    "Select Language",
    list(LANGUAGES.keys()),
    index=0
)

task = st.sidebar.radio(
    "Select Task",
    ["Transcribe", "Translate to English"]
)


# ---------------- MAIN PAGE ----------------
st.title("🎙️ Voice to Text")

st.write(
    "Convert your voice into text easily using "
    "AI-powered speech recognition."
)

st.divider()


# ---------------- AUDIO INPUT ----------------
tab1, tab2 = st.tabs(
    ["📁 Upload Audio", "🎤 Record Voice"]
)

audio = None
key = st.session_state.widget_key

with tab1:
    uploaded_file = st.file_uploader(
        "Upload your audio file",
        type=[
            "mp3", "wav", "m4a",
            "ogg", "flac", "webm", "mp4"
        ],
        key=f"upload_{key}"
    )

    if uploaded_file is not None:
        audio = uploaded_file


with tab2:
    recorded_audio = st.audio_input(
        "Click to record your voice",
        key=f"record_{key}"
    )

    if recorded_audio is not None:
        audio = recorded_audio


# ---------------- PROCESS AUDIO ----------------
if audio is not None:

    audio_bytes = audio.getvalue()

    audio_id = hashlib.sha256(audio_bytes).hexdigest()

    st.subheader("🔊 Audio Preview")

    st.audio(audio_bytes)

    st.caption(
        f"Audio size: {len(audio_bytes) / 1024:.2f} KB"
    )

    col1, col2 = st.columns(2)

    convert_button = col1.button(
        "📝 Convert to Text",
        type="primary",
        use_container_width=True
    )

    col2.button(
        "🗑️ Clear Audio",
        on_click=clear_audio,
        use_container_width=True
    )

    if convert_button:

        if not audio_bytes:
            st.error(
                "The audio file is empty. Please record again."
            )

        else:

            temp_path = None

            try:

                # Preserve original audio extension
                original_name = getattr(
                    audio, "name", ""
                )

                suffix = os.path.splitext(original_name)[1]

                if not suffix:
                    suffix = ".wav"

                # Save audio temporarily
                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=suffix
                ) as temp_file:

                    temp_file.write(audio_bytes)
                    temp_path = temp_file.name

                # Load Whisper model
                with st.spinner(
                    "Loading AI speech recognition model..."
                ):

                    model = load_model(model_size)

                # Transcribe audio
                with st.spinner(
                    "🎙️ Converting your voice into text..."
                ):

                    selected_language = LANGUAGES[language_name]

                    segments_iterator, info = model.transcribe(
                        temp_path,
                        language=selected_language,
                        task=(
                            "translate"
                            if task == "Translate to English"
                            else "transcribe"
                        ),
                        beam_size=5,
                        vad_filter=False,
                        condition_on_previous_text=False
                    )

                    segments = []

                    # Read all transcription segments
                    for segment in segments_iterator:

                        segment_text = segment.text.strip()

                        if segment_text:
                            segments.append({
                                "start": segment.start,
                                "end": segment.end,
                                "text": segment_text
                            })

                # Combine text
                transcript = " ".join(
                    segment["text"] for segment in segments
                ).strip()

                # Save results
                st.session_state.result = {
                    "audio_id": audio_id,
                    "text": transcript,
                    "segments": segments,
                    "language": info.language,
                    "confidence": info.language_probability,
                    "duration": info.duration
                }

            except Exception as error:

                st.error(
                    f"Audio conversion failed: {error}"
                )

            finally:

                if temp_path and os.path.exists(temp_path):
                    os.remove(temp_path)

    # ---------------- DISPLAY RESULTS ----------------
    result = st.session_state.result

    if result and result["audio_id"] == audio_id:

        st.divider()

        st.subheader("📊 Conversion Details")

        st.write(
            f"**Detected Language:** {result['language']}"
        )

        st.write(
            f"**Confidence:** "
            f"{result['confidence'] * 100:.1f}%"
        )

        st.write(
            f"**Audio Duration:** "
            f"{result['duration']:.1f} seconds"
        )

        st.divider()

        st.subheader("📝 Your Converted Voice Text")

        if result["text"]:

            st.text_area(
                "Converted Text",
                value=result["text"],
                height=250,
                key=f"transcript_{audio_id[:12]}"
            )

            st.success(
                "Voice successfully converted into text!"
            )

            # ---------------- DOWNLOAD ----------------
            st.subheader("📥 Download Your Text")

            col1, col2 = st.columns(2)

            col1.download_button(
                "⬇️ Download TXT",
                data=result["text"],
                file_name="voice_transcript.txt",
                mime="text/plain",
                use_container_width=True
            )

            col2.download_button(
                "⬇️ Download SRT",
                data=create_srt(result["segments"]),
                file_name="voice_subtitles.srt",
                mime="text/plain",
                use_container_width=True
            )

            # ---------------- TIMESTAMPS ----------------
            with st.expander("⏱️ View Audio Timestamps"):

                for segment in result["segments"]:

                    st.write(
                        f"{segment['start']:.2f}s - "
                        f"{segment['end']:.2f}s: "
                        f"{segment['text']}"
                    )

        else:

            st.warning(
                "No speech was detected. Please record again "
                "and speak clearly, or upload an audio file "
                "that contains audible speech."
            )


else:

    st.info(
        "👆 Upload an audio file or record your voice to begin."
    )


# ---------------- FOOTER ----------------
st.divider()

st.caption(
    "Voice to Text | Built using Python, Streamlit "
    "and Faster-Whisper"
)
