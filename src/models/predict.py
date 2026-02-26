from ultralytics import YOLO

model = YOLO('runs/detect/outputs/yolo_training/tool_detector_v2/weights/best.pt')

# Run prediction on a sample image
results = model.predict(
    source='data/raw/valid/images/',
    conf=0.25,        # confidence threshold
    iou=0.45,         # NMS IoU threshold
    save=True,        # save annotated images
    project='outputs/predictions',
    name='sample_run'
)