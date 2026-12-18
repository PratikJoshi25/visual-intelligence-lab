import streamlit as st
from PIL import Image
import tempfile
from pathlib import Path

from src.video import analyze_video
from src.audio import transcribe_audio
from src.vision import classify_image
from src.vsr import VSRStatus

st.set_page_config(page_title="Visual Intelligence Lab", page_icon="🧠", layout="wide")
st.title("🧠 Visual Intelligence Lab")
st.caption("A hands-on exploration of video, facial movement, speech and multimodal AI.")

with st.sidebar:
    st.header("Experiment modules")
    st.markdown("- Video & mouth tracking\n- Audio transcription\n- Image classification\n- Silent VSR research adapter")
    st.warning("Educational prototype. Mouth tracking is not the same as lip-reading.")

video_tab, audio_tab, image_tab, about_tab = st.tabs(
    ["🎥 Video analysis", "🎙️ Audio transcription", "🖼️ Image recognition", "ℹ️ Architecture"]
)

with video_tab:
    st.subheader("Face and mouth-region tracking")
    st.write("Upload a consented video. The prototype detects faces and estimates a mouth region, then extracts sample crops.")
    video_file = st.file_uploader("Choose a video", type=["mp4", "mov", "avi", "mkv"], key="video")
    if video_file and st.button("Analyze video", key="analyze_video"):
        suffix = Path(video_file.name).suffix or ".mp4"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(video_file.getvalue())
            video_path = tmp.name
        with st.spinner("Analyzing video frames..."):
            result = analyze_video(video_path)
        st.metric("Frames inspected", result["frames_inspected"])
        st.metric("Frames with a detected face", result["frames_with_face"])
        st.write(f"Estimated frame rate: {result['fps']:.1f} FPS")
        if result["crops"]:
            cols = st.columns(min(4, len(result["crops"])))
            for i, crop in enumerate(result["crops"]):
                cols[i % len(cols)].image(crop, caption=f"Mouth sample {i+1}")
        else:
            st.info("No face detected. Try a front-facing, well-lit video.")
        st.caption("These are approximate mouth-region crops, not decoded words.")
        st.info(VSRStatus.message())

with audio_tab:
    st.subheader("Speech-to-text")
    st.write("Transcribe an audio recording using Faster-Whisper. This uses audio, not lip-reading.")
    audio_file = st.file_uploader("Choose audio", type=["wav", "mp3", "m4a", "mp4", "webm"], key="audio")
    model_size = st.selectbox("Whisper model size", ["tiny", "base", "small"], index=0)
    if audio_file and st.button("Transcribe audio"):
        suffix = Path(audio_file.name).suffix or ".wav"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(audio_file.getvalue())
            audio_path = tmp.name
        with st.spinner("Loading model and transcribing. First run may download model weights..."):
            try:
                text, segments = transcribe_audio(audio_path, model_size)
                st.success("Transcription complete")
                st.text_area("Transcript", text, height=180)
                if segments:
                    st.dataframe(segments, use_container_width=True)
            except Exception as exc:
                st.error(f"Transcription failed: {exc}")

with image_tab:
    st.subheader("Image classification")
    st.write("Optional image classifier. Install `requirements-vision.txt` to enable it.")
    image_file = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png", "webp"], key="image")
    if image_file:
        image = Image.open(image_file).convert("RGB")
        st.image(image, use_container_width=True)
        if st.button("Classify image"):
            with st.spinner("Loading image model (first run may download weights)..."):
                try:
                    predictions = classify_image(image)
                    st.dataframe(predictions, use_container_width=True)
                except ImportError:
                    st.warning("Optional packages missing. Run: pip install -r requirements-vision.txt")
                except Exception as exc:
                    st.error(f"Classification failed: {exc}")

with about_tab:
    st.subheader("System architecture")
    st.code(
        "Video -> OpenCV -> face/mouth ROI sequence -> future VSR model\n"
        "Audio -> Faster-Whisper -> transcript\n"
        "Image -> optional Vision Transformer classifier -> labels\n"
        "Streamlit -> interactive experiment dashboard",
        language="text",
    )
    st.markdown("**VSR status:** " + VSRStatus.message())
    st.markdown("**Boundary:** No emotion, intent, intelligence, or identity inference is performed.")
