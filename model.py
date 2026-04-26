from label_studio_ml.model import LabelStudioMLBase
from ultralytics import YOLO
import cv2
import os

class EPIModel(LabelStudioMLBase):

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        base_dir = os.path.dirname(os.path.abspath(__file__))
        weights_path = os.path.join(base_dir, "runs", "detect", "epi_model3", "weights", "best.pt")
        self.model = YOLO(weights_path)

    def predict(self, tasks, **kwargs):
        predictions = []

        for task in tasks:
            image_url = task['data']['image']

            image_path = self.get_local_path(image_url)
            image = cv2.imread(image_path)

            if image is None:
                continue

            h, w, _ = image.shape
            results = self.model(image)[0]

            result = []

            for box in results.boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                cls = int(box.cls[0])
                conf = float(box.conf[0])

                result.append({
                    "from_name": "label",
                    "to_name": "image",
                    "type": "rectanglelabels",
                    "value": {
                        "x": (x1 / w) * 100,
                        "y": (y1 / h) * 100,
                        "width": ((x2 - x1) / w) * 100,
                        "height": ((y2 - y1) / h) * 100,
                        "rectanglelabels": [self.model.names[cls]]
                    },
                    "score": conf
                })

            predictions.append({
                "result": result
            })

        return predictions