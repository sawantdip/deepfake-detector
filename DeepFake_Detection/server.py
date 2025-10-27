from flask import Flask, render_template, request
from werkzeug.utils import secure_filename
import os
import cv2
import numpy as np
from transformers import pipeline
from PIL import Image
import json
import warnings

warnings.filterwarnings("ignore")

# ------------------- Flask Setup -------------------
UPLOAD_FOLDER = 'Uploaded_Files'
app = Flask(__name__, template_folder="templates")
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)
    print(f"Created directory: {UPLOAD_FOLDER}")

# ------------------- Load Hugging Face Deepfake Model -------------------
print("🔹 Loading Hugging Face Deepfake Detection Model...")
pipe = pipeline("image-classification", model="prithivMLmods/Deep-Fake-Detector-v2-Model")
print("✅ Model loaded successfully!")

# ------------------- Frame Extraction -------------------
def extract_frames(video_path, max_frames=5):
    """Extract up to max_frames frames from the video."""
    vid = cv2.VideoCapture(video_path)
    frames = []
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )

    success, frame = vid.read()
    while success and len(frames) < max_frames:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
        )

        # Crop around first detected face
        if len(faces) > 0:
            x, y, w, h = faces[0]
            padding = 20
            x = max(0, x - padding)
            y = max(0, y - padding)
            w = min(frame.shape[1] - x, w + 2 * padding)
            h = min(frame.shape[0] - y, h + 2 * padding)
            frame = frame[y:y+h, x:x+w]

        frames.append(frame)
        success, frame = vid.read()

    vid.release()
    return frames


# ------------------- Prediction Using Hugging Face Model -------------------
def predict_frame(image):
    """Run the pretrained deepfake model on one frame."""
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(image)

    result = pipe(pil_image)[0]
    label = result["label"].lower()
    confidence = round(result["score"] * 100, 2)

    # Convert labels to match your convention (1=REAL, 0=FAKE)
    prediction = 1 if "real" in label else 0
    return [prediction, confidence]


# ------------------- Detect Deepfake in Video -------------------
def detectFakeVideo(videoPath):
    frames = extract_frames(videoPath, max_frames=5)
    results = []

    for i, frame in enumerate(frames):
        pred = predict_frame(frame)
        label = "REAL" if pred[0] == 1 else "FAKE"
        print(f"Frame {i+1}: {label} ({pred[1]}%)")
        results.append(pred)

    if not results:
        return [0, 0.0]

    avg_conf = np.mean([r[1] for r in results])
    real_count = sum(1 for r in results if r[0] == 1)
    fake_count = len(results) - real_count
    final_label = "REAL" if real_count > fake_count else "FAKE"

    print(f"🧠 Final Prediction: {final_label} ({avg_conf:.2f}%)")
    return [1 if final_label == "REAL" else 0, avg_conf]


# ------------------- Flask Routes -------------------
@app.route('/', methods=['GET', 'POST'])
def homepage():
    if request.method == 'GET':
        return render_template('index.html')
    return render_template('index.html')


@app.route('/Detect', methods=['POST'])
def DetectPage():
    video = request.files.get('video')
    if not video:
        return render_template('index.html', data=json.dumps({'error': 'No file uploaded'}))

    print(f"Received file: {video.filename}")
    video_filename = secure_filename(video.filename)
    video_path = os.path.join(app.config['UPLOAD_FOLDER'], video_filename)
    video.save(video_path)

    # Run detection
    prediction = detectFakeVideo(video_path)
    output = "REAL" if prediction[0] == 1 else "FAKE"
    confidence = prediction[1]
    data = json.dumps({'output': output, 'confidence': confidence})

    # Delete uploaded video after processing
    os.remove(video_path)

    return render_template('index.html', data=data)


# ------------------- Run App -------------------
if __name__ == '__main__':
    app.run(port=3000, debug=True)
