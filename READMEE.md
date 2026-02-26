# SurgiScan 🔬

**AI-powered surgical instrument detection and procedure analysis for laparoscopic cholecystectomy.**

SurgiScan uses a fine-tuned YOLOv8 model to detect surgical instruments in real-time from laparoscopic video frames, infers the current surgical phase, and generates AI-powered procedure reports using Llama 3.1 via Groq.

![SurgiScan Main Dashboard](docs/dashboard_preview.png)
![SurgiScan AI Report Dashboard](docs/dashboard_preview1.png)
---

## Features

- **Real-time instrument detection** — YOLOv8s model detects 7 surgical tool classes at ~54ms/frame on Apple M2
- **7 instrument classes** — Grasper, Hook, Clipper, Bipolar, Irrigator, Scissors, Specimen Bag
- **Surgical phase inference** — Rule-based phase classification from detected instruments (Calot Triangle Dissection, Clipping & Cutting, Gallbladder Packaging, etc.)
- **AI procedure reports** — Llama 3.1 via Groq generates structured clinical summaries with risk assessment, flags, and recommendations
- **Streamlit dashboard** — Dark-themed UI with image and video upload modes, live bounding box visualization, and confidence metrics
- **Video mode** — Processes surgical video at 5fps with live frame-by-frame annotation

---

## Tech Stack

| Layer | Technology |
|---|---|
| Object Detection | YOLOv8s (Ultralytics) |
| Training Data | Cholec80 subset via Roboflow (1578 train / 201 val) |
| Report Generation | Llama 3.1 8B via Groq API |
| Dashboard | Streamlit |
| Computer Vision | OpenCV, PIL |
| Hardware | Apple M2 (MPS backend) |

---

## Project Structure

```
surgiscan/
├── src/
│   ├── models/
│   │   ├── train_tool_detector.py    # YOLOv8 training script
│   │   └── predict.py                # Batch inference script
│   └── dashboard/
│       └── dashboard.py              # Streamlit app
├── data/
│   └── raw/
│       ├── train/                    # Training images + labels
│       ├── valid/                    # Validation images + labels
│       └── data.yaml                 # Dataset config
├── runs/
│   └── detect/
│       └── outputs/
│           ├── yolo_training/        # Training checkpoints + logs
│           └── predictions/          # Inference outputs
└── requirements.txt
```

---

## Quick Start

### 1. Clone & setup environment

```bash
git clone https://github.com/yourusername/surgiscan.git
cd surgiscan

conda create -n surgiscan python=3.10
conda activate surgiscan
pip install -r requirements.txt
```

### 2. Download the dataset

Get the Cholec80 surgical tool detection dataset from [Roboflow](https://roboflow.com) and place it in `data/raw/`.

### 3. Train the model

```bash
python src/models/train_tool_detector.py
```

Or use the pre-trained weights in `runs/detect/outputs/yolo_training/tool_detector_v2/weights/best.pt`.

### 4. Run the dashboard

```bash
streamlit run src/dashboard/dashboard.py
```

Add your free [Groq API key](https://console.groq.com) in the sidebar to enable AI report generation.

---

## Model Performance

| Class | Precision | Recall | mAP50 |
|---|---|---|---|
| Grasper | 0.596 | 0.095 | 0.099 |
| Hook | 0.314 | 0.089 | 0.100 |
| Irrigator | 0.215 | 0.161 | 0.098 |
| Clipper | 0.481 | 0.077 | 0.078 |
| Bipolar | 0.292 | 0.080 | 0.068 |
| Scissors | 1.000 | 0.000 | 0.020 |
| Specimen Bag | 0.053 | 0.023 | 0.012 |
| **Overall** | **0.421** | **0.075** | **0.068** |

> mAP50 is suppressed by class imbalance (Scissors: 7 instances vs Grasper: 169). Real-world detection confidence on common tools (Grasper, Hook) is 0.75–0.98 as seen in inference outputs.

---

## Surgical Phase Inference

SurgiScan infers the current surgical phase from detected instruments using clinical rules:

| Detected Instruments | Inferred Phase |
|---|---|
| Clipper | Clipping & Cutting |
| Specimen Bag | Gallbladder Packaging / Retraction |
| Scissors | Gallbladder Dissection |
| Hook + Grasper | Calot Triangle Dissection |
| Irrigator | Cleaning & Coagulation |
| Bipolar | Coagulation / Haemostasis |
| Grasper only | Preparation / Retraction |

---

## AI Report Generation

After detection, click **✦ Generate AI Report** in the AI REPORT tab. SurgiScan sends detection data (tool counts, confidence scores, inferred phase) to Llama 3.1 via Groq and returns a structured report containing:

- Procedure summary
- Instrument usage analysis
- Phase assessment
- Clinical observations
- Flags & alerts
- Recommendations
- Risk level (LOW / MEDIUM / HIGH)

> ⚠️ **Not for clinical use.** SurgiScan is a research and portfolio project. AI-generated reports are not validated for medical decision-making.

---

## Requirements

```
ultralytics
streamlit
opencv-python
pillow
numpy
groq
mlflow
```

---

## Roadmap

- [ ] Phase recognition model (CNN-TCN) with temporal context
- [ ] Anomaly detection layer for unusual tool usage patterns
- [ ] Full Cholec80 dataset integration with official phase labels
- [ ] Retrain with class-balanced loss for rare instruments
- [ ] Real-time webcam / video stream support

---

## Dataset

This project uses a subset of the [Cholec80](http://camma.u-strasbg.fr/datasets) dataset via Roboflow. Cholec80 contains 80 laparoscopic cholecystectomy videos annotated with tool presence and surgical phase labels.

---

## License

MIT License. See [LICENSE](LICENSE) for details.

---

*Built with YOLOv8 · Groq · Streamlit · Cholec80*
