AI-Based Crime Detection

This repository contains a real-time AI-based crime/suspicious activity detection system using a fine-tuned MobileNetV2 backbone with a custom MLP classifier, deployed via FastAPI with a simple web interface.

--------------------------------------------------

Features:

- Real-time camera feed monitoring through a webcam.
- MobileNetV2 backbone pretrained on ImageNet:
  - Last convolutional block (features.17 & features.18) unfrozen for fine-tuning.
  - Custom MLP classifier for 2-class output: Normal vs Suspicious.
- Suspicious activity threshold: 95% confidence to reduce false alarms.
- Web-based frontend displaying:
  - Live webcam feed.
  - Real-time predictions with confidence bars and logs.
- Fully containerized using Docker for easy deployment.

--------------------------------------------------

Model Architecture:

- Unfreeze last block:

for name, param in model.named_parameters():
    if "features.18" in name or "features.17" in name:
        param.requires_grad = True
    else:
        param.requires_grad = False

- Replace classifier with small MLP:

model.classifier = nn.Sequential(
    nn.Linear(model.classifier[1].in_features, 512),
    nn.ReLU(),
    nn.Dropout(0.5),
    nn.Linear(512, 2)
)

- Fine-tuning focuses on the last convolutional block of MobileNetV2.
- The MLP classifier outputs probabilities for Normal and Suspicious.

--------------------------------------------------

Web Interface:

- index.html provides:
  - Live webcam display.
  - Status and confidence updates.
  - Logs of suspicious and normal frames.
- Webcam frames are captured, resized to 224x224, and passed to the model for prediction.
- Frontend uses JavaScript to handle webcam streaming, frame capture, and API communication.

--------------------------------------------------

FastAPI Backend:

- API endpoint for predictions:

POST /predict
Content-Type: application/json
{
  "image": "<base64_encoded_image>"
}

- Returns:
  - prediction: Normal or Suspicious
  - confidence: Probability score
  - feedback: Safety alert message
- Suspicious activity detection uses:
  - SUSPICIOUS_THRESHOLD = 0.95
  - SUSPICIOUS_MARGIN and MIN_CONFIDENCE to reduce false positives.
- Frames are processed using OpenCV and PIL, converted to tensors, and fed to the model for inference.

--------------------------------------------------

Requirements:

fastapi
uvicorn
pydantic
torch
torchvision
pillow
numpy
opencv-python-headless

--------------------------------------------------

Docker Setup:

1. Build Docker image:
docker build -t ai-crime-detection .

2. Run Docker container:
docker run -p 8000:8000 ai-crime-detection

3. Open your browser at http://localhost:8000 to view the interface.

--------------------------------------------------

Running Locally (without Docker):

1. Install dependencies:
pip install -r requirements.txt

2. Run FastAPI server:
uvicorn crime:app --reload

3. Open your browser at http://localhost:8000 to access the webcam interface.

--------------------------------------------------

Repository Structure:

AI-based_crime_detection/
- crime.py                      # FastAPI backend
- index.html                    # Web interface for webcam
- mobilenetv2_final_crime_best.pth  # Fine-tuned model state dict
- requirements.txt              # Python dependencies
- Dockerfile                    # Docker setup
- README.txt                    # Project documentation

--------------------------------------------------

Notes:

- Ensure webcam permissions are allowed in your browser.
- Adjust SUSPICIOUS_THRESHOLD and INTERVAL_MS in crime.py for your use case.
- Docker ensures OpenCV and PyTorch dependencies run smoothly even in headless environments.
- Frontend logs last 60 frames only to keep interface responsive.

--------------------------------------------------

References:
- colab notebook used for model training: https://colab.research.google.com/drive/1Qo763LPkJTl20kMez7Xfdi1ahY9hJubQ?usp=sharing
- MobileNetV2: https://pytorch.org/vision/stable/models.html
- FastAPI Documentation: https://fastapi.tiangolo.com

--------------------------------------------------

How it works:

1. The webcam captures frames in real-time.
2. Frames are resized to 224x224 and converted to tensors.
3. The MobileNetV2+MLP model predicts Normal or Suspicious activity.
4. Frontend updates status badges, confidence bars, and logs.
5. Suspicious activity triggers alerts if probability > 95%.

--------------------------------------------------

Quick Demo:

- Run locally:
uvicorn crime:app --reload

- Or run Docker:
docker run -p 8000:8000 ai-crime-detection

Open http://localhost:8000 and watch the system in action.