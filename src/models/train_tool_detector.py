from ultralytics import YOLO
import torch

# Check device
device = 'mps' if torch.backends.mps.is_available() else 'cpu'
print(f"Training on: {device}")

# Load pretrained YOLOv8 small model
model = YOLO('yolov8s.pt')

# Train
results = model.train(
    data='/Users/abhiseksamantray/surgiscan/data/raw/data.yaml',
    epochs=50,
    imgsz=640,
    batch=8,          # small batch for M2 Air 8GB
    device=device,
    project='outputs/yolo_training',
    name='tool_detector_v1',
    patience=10,       # stop early if no improvement
    save=True,
    plots=True,        # generates training charts automatically
    verbose=True
)

print("\n✓ Training complete!")
print(f"Best model saved at: {results.save_dir}")