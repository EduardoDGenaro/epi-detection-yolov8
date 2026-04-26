from ultralytics import YOLO

model = YOLO(r"runs\detect\epi_model\weights\best.pt")

results = model("EDIs", show=True, save=True)