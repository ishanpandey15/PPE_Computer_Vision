# PPE Kit Detection System 🦺

Real-time Personal Protective Equipment (PPE) detection pipeline built with YOLOv11 and OpenCV. Detects construction site safety violations and generates annotated output video with alerts.

## Features
- YOLOv11s trained on construction site PPE dataset (11 classes)
- Real-time violation detection with cooldown-based alert system
- Annotated output video saved automatically
- Dockerized for portable deployment
- Supports video file and webcam input

## Classes Detected
| Class | Type |
|---|---|
| Helmet, Gloves, Vest, Boots, Goggles | Compliant |
| no_helmet, no_gloves, no_boots, no_goggle | Violation |
| Person, none | Neutral |

## Project Structure
ppe-detection/
├── infer.py           # Main inference pipeline
├── Dockerfile         # Container setup
├── requirements.txt   # Dependencies
└── outputs/           # Annotated output videos (auto-created)

## Setup & Run

### Local
``` cmd
pip install -r requirements.txt
python inference_open_cv.py
```

### Docker
```bash
docker build -t ppe-detection .

docker run -e HEADLESS=true \
           -v $(pwd)/models:/app/models \
           -v $(pwd)/outputs:/app/outputs \
           -v $(pwd)/videos:/app/videos \
           ppe-detection
```

## Model
Trained on [PPE Kit Detection Dataset](https://www.kaggle.com/datasets/ketakichalke/ppe-kit-detection-construction-site-workers) using YOLOv11m— 50epochs, imgsz 640.

> Place your trained `best.pt` inside the `models/` folder before running.

## My Model weights
Download `best.pt` from [GitHub Releases](https://github.com/ishanpandey15/PPE_Computer_Vision/releases/tag/v1.0)

Place it in the `models/` folder before running.

## Tech Stack
- YOLOv11 (Ultralytics)
- OpenCV
- Python 3.10
- Docker

## Demo
| Video | Link |
|---|---|
| Training | [Google Drive](https://drive.google.com/file/d/1CkZZDcwhFS0j3LIEgnS9HLGiJn1v79ZK/view?usp=sharing)|
| Inference Output | [Google Drive](https://drive.google.com/file/d/1M7cGgJ3YrbPC-XMFzdergW6BKjyEbDoa/view?usp=sharing)|