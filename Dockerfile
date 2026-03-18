# 1️⃣ Base image
FROM python:3.10-slim

# 2️⃣ Environment variables
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# 3️⃣ Working directory
WORKDIR /app

# 4️⃣ System dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# 5️⃣ Copy requirements first (for caching)
COPY requirements.txt .

# 6️⃣ Upgrade pip and install dependencies
RUN pip install --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# 7️⃣ Copy app files
COPY crime.py .
COPY index.html .
COPY mobilenetv2_final_crime_best.pth .

# 8️⃣ Expose FastAPI port
EXPOSE 8000

# 9️⃣ Run the app
CMD ["uvicorn", "crime:app", "--host", "0.0.0.0", "--port", "8000"]