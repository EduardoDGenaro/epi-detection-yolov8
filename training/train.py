import os
from ultralytics import YOLO

def train():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_yaml = os.path.join(base_dir, "../dataset/data.yaml")

    model = YOLO("yolo26n.pt")

    model.train(
        data=data_yaml,
        epochs=50,
        imgsz=640,
        batch=16,
        name="epi_model"
    )

if __name__ == "__main__":
    train()