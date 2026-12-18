from faster_whisper import WhisperModel

def transcribe_audio(audio_path: str, model_size: str = "tiny"):
    """Transcribe audio with Faster-Whisper; model weights download on first use."""
    model = WhisperModel(model_size, device="cpu", compute_type="int8")
    segments_iter, info = model.transcribe(audio_path, beam_size=5)
    segments = []
    text_parts = []
    for segment in segments_iter:
        text_parts.append(segment.text.strip())
        segments.append({
            "start_seconds": round(segment.start, 2),
            "end_seconds": round(segment.end, 2),
            "text": segment.text.strip(),
        })
    return " ".join(part for part in text_parts if part), segments
