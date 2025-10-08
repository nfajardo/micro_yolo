# Dockerfile
# Usa una imagen base de Vertex AI para PyTorch + GPU (ajusta la versión si quieres otra)
FROM us-docker.pkg.dev/vertex-ai/training/pytorch-gpu.1-13.py310:latest

# Variables (opcional)
ENV PYTHONUNBUFFERED=1
WORKDIR /app

# Copia código
COPY train.py /app/train.py
COPY requirements.txt /app/requirements.txt

# Instala dependencias adicionales (ultralytics incl. YOLO11)
RUN pip install --no-cache-dir -r /app/requirements.txt

# Exponemos puerto si hiciera falta (no obligatorio para training)
# EXPOSE 8080

# Punto de entrada: tu script de entrenamiento
ENTRYPOINT ["python", "-u", "/app/train.py"]
