import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
from pathlib import Path
import base64

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import torchvision.transforms as transforms
import cv2
import numpy as np
from PIL import Image
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model_final_crime_best.pth"
INDEX_PATH = BASE_DIR / "index.html"

# -------------------------
# 1. Initialize Model




model = models.mobilenet_v2(weights=None)

# Freeze all layers except last few
for name, param in model.named_parameters():
    if "features.18" in name or "features.17" in name:  # unfreeze last block
        param.requires_grad = True
    else:
        param.requires_grad = False

# Replace classifier with small MLP
model.classifier = nn.Sequential(
    nn.Linear(model.classifier[1].in_features, 512),
    nn.ReLU(),
    nn.Dropout(0.5),
    nn.Linear(512, 2)
)

def _extract_state_dict(checkpoint):
    if not isinstance(checkpoint, dict):
        return checkpoint

    for key in ("state_dict", "model_state_dict", "model"):
        if key in checkpoint and isinstance(checkpoint[key], dict):
            return checkpoint[key]

    if checkpoint and all(torch.is_tensor(v) for v in checkpoint.values()):
        return checkpoint

    raise RuntimeError("Unsupported checkpoint format in model file")


if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")

checkpoint = torch.load(MODEL_PATH, map_location=device)
state_dict = _extract_state_dict(checkpoint)

try:
    model.load_state_dict(state_dict, strict=True)
except RuntimeError:
    stripped_state_dict = {
        (k[7:] if k.startswith("module.") else k): v for k, v in state_dict.items()
    }
    model.load_state_dict(stripped_state_dict, strict=True)

model = model.to(device)
model.eval()

CLASS_NAMES = ["Normal", "Suspicious"]

# Minimum confidence required to raise a Suspicious alert.
# Below this threshold the result defaults to Normal.
SUSPICIOUS_THRESHOLD = float(os.getenv("SUSPICIOUS_THRESHOLD", "0.95"))
# Additional guard to reduce false positives on uncertain frames.
SUSPICIOUS_MARGIN = float(os.getenv("SUSPICIOUS_MARGIN", "0.30"))
# If both classes are uncertain, avoid raising a Suspicious alert.
MIN_CONFIDENCE = float(os.getenv("MIN_CONFIDENCE", "0.60"))

# Class index mapping can be overridden without code changes.
# Useful if training data class_to_idx differs from this app's default assumption.
NORMAL_INDEX = int(os.getenv("NORMAL_INDEX", "0"))
SUSPICIOUS_INDEX = int(os.getenv("SUSPICIOUS_INDEX", "1"))

if NORMAL_INDEX == SUSPICIOUS_INDEX:
    raise ValueError("NORMAL_INDEX and SUSPICIOUS_INDEX must be different")

if min(NORMAL_INDEX, SUSPICIOUS_INDEX) < 0 or max(NORMAL_INDEX, SUSPICIOUS_INDEX) >= len(CLASS_NAMES):
    raise ValueError("Class index mapping is out of range for model outputs")

# -------------------------
# 2. Image Transform
# -------------------------

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor()
])

# -------------------------
# 3. FastAPI App
# -------------------------

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# -------------------------
# 4. Home Page
# -------------------------

@app.get("/", response_class=HTMLResponse)
def home():
    if not INDEX_PATH.exists():
        raise HTTPException(status_code=404, detail=f"Missing file: {INDEX_PATH.name}")

    with open(INDEX_PATH, encoding="utf-8") as f:
        return f.read()

# -------------------------
# 5. Prediction Function
# -------------------------

class ImageData(BaseModel):
    image: str

@app.post("/predict")
def predict(data: ImageData):
    if "," not in data.image:
        raise HTTPException(status_code=400, detail="Invalid image payload")

    image_data = data.image.split(",", 1)[1]
    try:
        image_bytes = base64.b64decode(image_data)
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid base64 image") from exc

    np_arr = np.frombuffer(image_bytes, np.uint8)
    frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="Could not decode image")

    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    pil_image = Image.fromarray(frame)

    input_tensor = transform(pil_image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(input_tensor)
        probs = F.softmax(outputs, dim=1)

    normal_prob     = float(probs[0][NORMAL_INDEX])
    suspicious_prob = float(probs[0][SUSPICIOUS_INDEX])
    predicted_idx   = int(torch.argmax(probs, dim=1).item())
    max_prob        = float(torch.max(probs, dim=1).values.item())

    is_suspicious = (
        predicted_idx == SUSPICIOUS_INDEX
        and suspicious_prob >= SUSPICIOUS_THRESHOLD
        and (suspicious_prob - normal_prob) >= SUSPICIOUS_MARGIN
        and max_prob >= MIN_CONFIDENCE
    )

    if is_suspicious:
        prediction = "Suspicious"
        feedback   = "⚠️ Suspicious activity detected! Please review the camera feed immediately."
        confidence = suspicious_prob
    else:
        prediction = "Normal"
        feedback   = "✅ No suspicious activity detected. Everything looks normal."
        confidence = normal_prob

    return {
        "prediction":             prediction,
        "confidence":             round(confidence, 4),
        "feedback":               feedback,
        "predicted_index":        predicted_idx,
        "normal_index":           NORMAL_INDEX,
        "suspicious_index":       SUSPICIOUS_INDEX,
        "output_index_0_probability": round(float(probs[0][0]), 4),
        "output_index_1_probability": round(float(probs[0][1]), 4),
        "max_probability":        round(max_prob, 4),
        "normal_probability":     round(normal_prob,     4),
        "suspicious_probability": round(suspicious_prob, 4),
        "suspicious_threshold":   SUSPICIOUS_THRESHOLD,
        "suspicious_margin":      SUSPICIOUS_MARGIN,
        "min_confidence":         MIN_CONFIDENCE,
    }
# -------------------------
# 6. Run Server
# -------------------------

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000, reload=False)