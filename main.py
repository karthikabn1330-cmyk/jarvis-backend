from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import mediapipe as mp
try:
    from mediapipe.python.solutions import hands as mp_hands
except (ImportError, AttributeError):
    try:
        import mediapipe.solutions.hands as mp_hands
    except Exception:
        mp_hands = None
import cv2
import numpy as np
import json
import os
import tempfile
from pathlib import Path
from sklearn.neighbors import KNeighborsClassifier
import pickle
from typing import List

app = FastAPI(title="JARVIS Sign Language API", version="1.0.0")

# ─── CORS ────────────────────────────────────────────────────────────────────
# Allow requests from your Vercel frontend and localhost for testing
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://jarvis-sign-language-assistant.vercel.app",
        "http://localhost:5173",
        "http://localhost:3000",
        "*",   # remove this line after testing if you want stricter security
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── MEDIAPIPE ───────────────────────────────────────────────────────────────
# mp_hands is imported above directly from mediapipe.python.solutions.hands

# ─── PATHS ───────────────────────────────────────────────────────────────────
DATA_FILE  = "data/training_data.json"
MODEL_FILE = "models/knn_model.pkl"
os.makedirs("data",    exist_ok=True)
os.makedirs("models",  exist_ok=True)
os.makedirs("uploads", exist_ok=True)


# ─── HELPERS ─────────────────────────────────────────────────────────────────
def load_training_data() -> dict:
    if os.path.exists(DATA_FILE):
        with open(DATA_FILE, "r") as f:
            return json.load(f)
    return {}

def save_training_data(data: dict):
    with open(DATA_FILE, "w") as f:
        json.dump(data, f, indent=2)

def normalize_landmarks(landmarks) -> list:
    """Normalize 21 hand landmarks relative to wrist + hand scale."""
    pts = np.array([[lm.x, lm.y, lm.z] for lm in landmarks])
    wrist = pts[0].copy()
    pts -= wrist
    scale = np.max(np.abs(pts)) + 1e-7
    pts /= scale
    return pts.flatten().tolist()

def extract_landmarks_from_video(video_path: str) -> list:
    """
    Open a video file and extract hand landmark vectors from every 5th frame.
    Returns a list of 63-element normalized landmark arrays (one per hand per frame).
    """
    if mp_hands is None:
        raise HTTPException(500, "MediaPipe Hands solution is not initialized.")

    cap = cv2.VideoCapture(video_path)
    samples = []
    frame_idx = 0

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as hands:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % 5 == 0:                     # process every 5th frame
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = hands.process(rgb)

                if result.multi_hand_landmarks:
                    for hand_lm in result.multi_hand_landmarks:
                        normalized = normalize_landmarks(hand_lm.landmark)
                        samples.append(normalized)

            frame_idx += 1

    cap.release()
    return samples


# ─── ROUTES ──────────────────────────────────────────────────────────────────

@app.get("/")
def root():
    return {"status": "JARVIS Backend Running ✅", "version": "1.0.0"}

@app.get("/health")
def health():
    return {"status": "ok"}


# ── 1. Upload a sign video and extract landmarks ──────────────────────────────
@app.post("/upload-sign-video")
async def upload_sign_video(
    file: UploadFile = File(...),
    label: str = Form(...),
):
    allowed = {".mp4", ".avi", ".mov", ".webm", ".mkv"}
    ext = Path(file.filename).suffix.lower()
    if ext not in allowed:
        raise HTTPException(400, f"Unsupported file type '{ext}'. Use mp4 / mov / avi / webm.")

    # Save to a temp file
    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    try:
        samples = extract_landmarks_from_video(tmp_path)
    finally:
        os.unlink(tmp_path)

    if not samples:
        raise HTTPException(
            400,
            "No hands detected in the video. "
            "Make sure your hands are clearly visible and well-lit."
        )

    training_data = load_training_data()
    training_data.setdefault(label, []).extend(samples)
    save_training_data(training_data)

    return {
        "success": True,
        "label": label,
        "samples_extracted": len(samples),
        "total_for_label": len(training_data[label]),
        "message": f"Added {len(samples)} samples for sign '{label}'",
    }


# ── 2. Train KNN on collected data ───────────────────────────────────────────
@app.post("/train")
def train_model():
    training_data = load_training_data()

    if len(training_data) < 2:
        raise HTTPException(400, "Need at least 2 different signs before training.")

    X, y = [], []
    for label, samples in training_data.items():
        for sample in samples:
            X.append(sample)
            y.append(label)

    X_arr = np.array(X)
    k = min(5, len(X_arr))
    clf = KNeighborsClassifier(n_neighbors=k, metric="euclidean")
    clf.fit(X_arr, y)

    with open(MODEL_FILE, "wb") as f:
        pickle.dump(clf, f)

    return {
        "success": True,
        "signs": list(training_data.keys()),
        "total_samples": len(X),
        "message": "Model trained successfully ✅",
    }


# ── 3. Predict from landmarks sent by the browser ────────────────────────────
class LandmarkPayload(BaseModel):
    landmarks: List[float]  # 63 floats (21 points × x,y,z)

@app.post("/predict")
def predict_sign(payload: LandmarkPayload):
    if not os.path.exists(MODEL_FILE):
        raise HTTPException(
            400,
            "Model not trained yet. Upload sign videos and click Train first."
        )

    with open(MODEL_FILE, "rb") as f:
        clf = pickle.load(f)

    vec = np.array(payload.landmarks).reshape(1, -1)
    label = clf.predict(vec)[0]
    proba = clf.predict_proba(vec)[0]
    confidence = float(max(proba))

    if confidence < 0.50:
        return {"label": "Unknown Sign", "confidence": round(confidence, 3)}

    return {"label": label, "confidence": round(confidence, 3)}


# ── 4. View training data summary ────────────────────────────────────────────
@app.get("/training-data")
def get_training_data():
    data = load_training_data()
    return {
        "signs": {label: len(samples) for label, samples in data.items()},
        "total_samples": sum(len(s) for s in data.values()),
        "is_trained": os.path.exists(MODEL_FILE),
    }


# ── 5. Delete one sign's data ─────────────────────────────────────────────────
@app.delete("/training-data/{label}")
def delete_sign(label: str):
    data = load_training_data()
    if label not in data:
        raise HTTPException(404, f"Sign '{label}' not found.")
    del data[label]
    save_training_data(data)
    return {"success": True, "message": f"Deleted all data for '{label}'"}


# ── 6. Clear everything ────────────────────────────────────────────────────────
@app.delete("/training-data")
def clear_all():
    save_training_data({})
    if os.path.exists(MODEL_FILE):
        os.remove(MODEL_FILE)
    return {"success": True, "message": "All training data and model cleared."}
