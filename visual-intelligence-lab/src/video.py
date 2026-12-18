import cv2
import numpy as np

def analyze_video(video_path: str, max_frames: int = 120, sample_every: int = 10):
    """Detect faces and extract approximate lower-face/mouth crops.

    This deliberately uses a lightweight OpenCV Haar detector. It is a teaching
    baseline, not a production face tracker or a visual speech recognizer.
    """
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(cascade_path)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError("Could not open the uploaded video.")

    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    inspected = 0
    face_frames = 0
    crops = []
    frame_index = 0

    while inspected < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_index % sample_every == 0:
            inspected += 1
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(70, 70))
            if len(faces):
                face_frames += 1
                # Use the largest detected face.
                x, y, w, h = max(faces, key=lambda r: r[2] * r[3])
                # Approximate mouth zone: lower central part of the face.
                x1, x2 = max(0, x + int(0.18*w)), min(frame.shape[1], x + int(0.82*w))
                y1, y2 = max(0, y + int(0.58*h)), min(frame.shape[0], y + int(0.92*h))
                crop = frame[y1:y2, x1:x2]
                if crop.size:
                    crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                    crops.append(crop)
        frame_index += 1

    cap.release()
    return {
        "fps": float(fps),
        "frames_inspected": inspected,
        "frames_with_face": face_frames,
        "crops": crops[:8],
    }
