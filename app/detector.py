import cv2
import numpy as np
from ultralytics import YOLO

class PersonDetector:
    def __init__(self, model_path: str, device: str = "auto", img_size: int = 320,
                 conf: float = 0.35, iou: float = 0.45):
        self.model = YOLO(model_path)
        if device == "auto":
            use_cuda = cv2.cuda.getCudaEnabledDeviceCount() > 0
            self.device = "cuda" if use_cuda else "cpu"
        else:
            self.device = device
        self.model.to(self.device)
        self.img_size = img_size
        self.conf = conf
        self.iou = iou

    def infer(self, frame):
        results = self.model.predict(
            frame,
            imgsz=self.img_size,
            device=self.device,
            conf=self.conf,
            iou=self.iou,
            verbose=False
        )
        if not results:
            return []
        boxes = results[0].boxes.xyxy.cpu().numpy()
        classes = results[0].boxes.cls.cpu().numpy().astype(int)
        out = []
        for (x1, y1, x2, y2), cls in zip(boxes, classes):
            if cls != 0:  # person class only
                continue
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)
            out.append((cx, cy, (int(x1), int(y1), int(x2), int(y2))))
        return out
