# Real-Time Face and Eye Based Facial Expression Recognition (Machine Learning)

Minor project: detects a face and eyes from a webcam and classifies the **visible facial expression** into
Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral using HOG features and an SVM trained on FER-2013.
It estimates visible expressions only. It does not identify real thoughts, feelings or mental states, and eyes are not used alone to decide the expression.

## Features
- Browser dashboard (HTML/CSS/JS, webcam through `getUserMedia`, `fetch` to FastAPI)
- Desktop OpenCV app (press Q to quit)
- Local SVM model, no paid or external AI API
- Manual upload validation (type, size, real file content); images are never saved
- Separate module for each technology (see `docs/`)

## Project structure
`backend/` ML and vision modules, `api/` FastAPI, `frontend/` web UI, `desktop_app/` OpenCV app, `tests/`, `docs/`, `dataset/`, `models/`.

## Installation (Windows, VS Code terminal)
```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```
Optional MediaPipe (older versions only; skip if pip complains): `pip install -r requirements-mediapipe.txt`.
Python 3.10–3.12 recommended.
Copy `.env.example` to `.env` if you want to change settings (not required).

## Dataset
Download FER-2013 from https://www.kaggle.com/datasets/msambare/fer2013 and place it as ONE of:
- `dataset/fer2013.csv` (original CSV: columns `emotion, pixels, Usage`), or
- `dataset/train/<emotion>/*.png` and `dataset/test/<emotion>/*.png` (the Kaggle folder version).

Check it: `python -m backend.dataset_loader`

## Train the model
```
python -m backend.model_training
```
Options: `--model linear` (fast, a few minutes), `--model auto` (default, compares linear and RBF, RBF can take 10–30+ minutes), `--max-train-samples 5000` (quick trial).
It prints validation and test reports and creates `models/emotion_model.pkl` and `models/training_report.json`. Use your own printed numbers in your report.

### Included trained model (real result)
This ZIP already contains the FER-2013 dataset and a model trained with `--model linear` (LinearSVC, C=0.01, 25,838 train images,
10% of train held out for validation, official test folder used once). Measured on 7,178 test images:
**accuracy 41.1%, macro F1 0.35** (Happy is best at F1 0.63, Fear and Disgust are weak). Full numbers: `models/training_report.json`.
The RBF SVM was not trained in this run. For a possibly better model run `python -m backend.model_training` yourself (slow).
If loading the included model gives a scikit-learn version warning, just retrain on your PC.

## Run the web application
```
hypercorn api.main:app --reload
```
Open **http://127.0.0.1:8000/** in Chrome/Edge (not by double-clicking `index.html`; the camera needs `http://127.0.0.1` or `localhost`).
Click Start Camera -> allow permission -> Start Detection. API docs: http://127.0.0.1:8000/docs

## Run the desktop application
```
python -m desktop_app.app
```
Use `--camera 1` for another camera. Press Q to exit.

## Tests
```
python -m pytest
```
Tests use small synthetic images and mocked outputs; no webcam or dataset is needed.

## Common errors
| Problem | Fix |
|---|---|
| `FER-2013 dataset not found` | Put the dataset in `dataset/` as described above |
| API badge says "model NOT trained yet" / `503` | Run `python -m backend.model_training` |
| `hypercorn` not recognized | Activate the venv, then `pip install -r requirements.txt` |
| Camera permission denied | Allow the camera in the browser address bar and reload |
| Desktop: could not open camera | Close Zoom/Teams/browser camera, try `--camera 1` |
| Port 8000 busy | `hypercorn api.main:app -b 127.0.0.1:8001 --reload` and open port 8001 |
| Face not detected | Face the camera, improve front lighting, move closer |

## Note on Pydantic
FastAPI needs Pydantic internally, so it is installed automatically as a dependency of FastAPI. This project never imports or writes Pydantic models; all validation is manual (`api/validation.py`). Uvicorn is not used.
