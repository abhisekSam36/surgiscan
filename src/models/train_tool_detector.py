from ultralytics import YOLO
import torch

device = 'mps' if torch.backends.mps.is_available() else 'cpu'
print(f"Training on: {device}")

model = YOLO('yolov8s.pt')

results = model.train(
    data='/Users/abhiseksamantray/surgiscan/data/raw/data.yaml',
    epochs=50,
    imgsz=416,
    batch=16,
    device=device,
    project='outputs/yolo_training',
    name='tool_detector_v2',
    patience=10,
    save=True,
    plots=True,
    verbose=True,
    workers=4,
    cache=True,
    nbs=64
)

print("\n✓ Training complete!")
print(f"Best model saved at: {results.save_dir}")