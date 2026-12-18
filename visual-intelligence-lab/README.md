# Visual Intelligence Lab

A compact educational project exploring how AI processes visual and audio signals:
- Face and mouth-region detection in video
- Lip-motion visualization and frame extraction
- Audio transcription with Faster-Whisper
- Image classification (optional extension)
- A clearly separated adapter point for pretrained visual speech recognition (VSR)

> **Important:** This is an educational prototype, not a reliable silent-speech transcription system. The initial version detects and visualizes mouth motion; actual silent lip-reading requires a suitable pretrained VSR model and evaluation data. Lip movements are inherently ambiguous.

## MVP scope

### Working in the starter version
1. Upload a video and inspect face/mouth regions.
2. Extract a sequence of mouth crops for later VSR inference.
3. Upload audio and transcribe it with Faster-Whisper.
4. Inspect an image and run optional image classification.

### Deliberately not claimed
- Accurate silent lip-reading out of the box.
- Emotion, intent, intelligence, or psychological-state detection.
- Identity recognition.

## Architecture

```text
Video ──> OpenCV ──> Face detection ──> Mouth ROI sequence ──> VSR adapter (future)
Audio ──> Faster-Whisper ──> Transcript
Image ──> Optional image classifier ──> Labels
                         |
                         └──> Streamlit demonstration UI
```

## Setup

Recommended: Python 3.11.

```bash
git clone https://github.com/YOUR_USERNAME/visual-intelligence-lab.git
cd visual-intelligence-lab

python3.11 -m venv .venv
source .venv/bin/activate        # macOS/Linux
# .venv\Scripts\activate         # Windows

python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

Open the local URL shown by Streamlit.

## Audio transcription

The first transcription run downloads the selected Whisper model. Start with `tiny` or `base` for a quicker experiment. Processing speed depends on hardware.

## Optional image classification

Install the optional dependencies:

```bash
pip install -r requirements-vision.txt
```

The first run may download model weights.

## VSR next step

The `src/vsr.py` module defines the integration boundary. Choose a pretrained visual speech recognition model only after checking:
- License and permitted use
- Input frame size and frame rate
- Supported language(s)
- Whether weights are publicly available
- Dataset and evaluation methodology

A sensible research starting point is LipNet and modern visual-speech-recognition work. Do not interpret mouth tracking as decoded speech.

## Suggested 2-day plan

**Day 1:** environment, video upload, face/mouth detection, mouth crop sequence, audio transcription.

**Day 2:** optional image classifier, VSR model investigation/integration, test cases, screenshots, README and GitHub cleanup.

## Privacy

Use videos and recordings only with the subject's informed consent. Process sensitive media locally where possible. Do not upload private recordings to public repositories. This project does not identify people or infer mental states.

## License

MIT for the original project code. Third-party models, datasets and weights retain their own licenses; check them separately before use.
