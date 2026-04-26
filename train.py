from ultralytics import YOLO

# Carrega modelo pré-treinado pequeno
model = YOLO("yolov8n.pt")

# Inicia o treinamento
model.train(
    data="dataset/dataset.yaml",
    epochs=50,
    imgsz=640,
    batch=8,
    name="epi_model"
)