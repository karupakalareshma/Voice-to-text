

import os
import tempfile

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


# ---------------- CREATE SRT FILE ----------------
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
    list(LANGUAGES.keys())
)

task = st.sidebar.radio(
    "Select Task",
    ["Transcribe", "Translate to English"]
)


# ---------------- MAIN PAGE ----------------
st.title("🎙️ Voice to Text")

st.write(
    "Convert your voice into text easily using AI speech recognition."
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
        type=["mp3", "wav", "m4a", "ogg", "flac", "webm", "mp4"],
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

    st.audio(audio)

    audio_id = f"{getattr(audio, 'name', 'recording')}_{audio.size}"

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

        temp_path = None

        try:
            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=".wav"
            ) as temp_file:

                temp_file.write(audio.getvalue())
                temp_path = temp_file.name

            model = load_model(model_size)

            with st.spinner("🎧 Converting your voice into text..."):

                segments_iterator, info = model.transcribe(
                    temp_path,
                    language=LANGUAGES[language_name],
                    task=(
                        "translate"
                        if task == "Translate to English"
                        else "transcribe"
                    ),
                    beam_size=5,
                    vad_filter=True
                )

                segments = []

                for segment in segments_iterator:
                    segments.append({
                        "start": segment.start,
                        "end": segment.end,
                        "text": segment.text.strip()
                    })

            transcript = " ".join(
                segment["text"] for segment in segments
            ).strip()

            st.session_state.result = {
                "audio_id": audio_id,
                "text": transcript,
                "segments": segments,
                "language": info.language,
                "confidence": info.language_probability,
                "duration": info.duration
            }

        except Exception as error:
            st.error(f"Error during conversion: {error}")

        finally:
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)

    # ---------------- DISPLAY CONVERTED TEXT ----------------
    result = st.session_state.result

    if result and result["audio_id"] == audio_id:

        st.divider()

        st.subheader("📊 Conversion Details")

        st.write(f"**Detected Language:** {result['language']}")
        st.write(
            f"**Confidence:** {result['confidence'] * 100:.1f}%"
        )
        st.write(
            f"**Audio Duration:** {result['duration']:.1f} seconds"
        )

        st.divider()

        st.subheader("📝 Your Converted Voice Text")

        if result["text"]:

            st.text_area(
                "Converted Text",
                value=result["text"],
                height=250,
                key="converted_transcript"
            )

            st.success("Voice successfully converted into text!")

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

        else:
            st.warning(
                "No speech was detected. Please record again "
                "or upload a clear audio file."
            )

        # ---------------- TIMESTAMPS ----------------
        if result["segments"]:
            with st.expander("⏱️ View Audio Timestamps"):
                for segment in result["segments"]:
                    st.write(
                        f"{segment['start']:.2f}s - "
                        f"{segment['end']:.2f}s: "
                        f"{segment['text']}"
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
