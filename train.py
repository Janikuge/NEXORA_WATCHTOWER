"""Fine-tune a pretrained YOLO model on your drone dataset.

Usage:  python train.py            (add --device 0 for a GPU, or run on Colab)
"""
import argparse

from ultralytics import YOLO

p = argparse.ArgumentParser()
p.add_argument("--data", default="datasets/drone_detection/data.yaml")
p.add_argument("--epochs", type=int, default=40)
p.add_argument("--imgsz", type=int, default=640)
p.add_argument("--batch", type=int, default=8)
p.add_argument("--device", default=None)
args = p.parse_args()

model = YOLO("yolov8n.pt")
model.train(
    data=args.data,
    epochs=args.epochs,
    imgsz=args.imgsz,
    batch=args.batch,
    patience=8,
    project="results",
    name="nexora_drone_model",
    device=args.device,
)
# Validation metrics (precision / recall / mAP) on the val split:
metrics = model.val()
print("mAP50:", metrics.box.map50, "mAP50-95:", metrics.box.map)
