# Technology Explanation (for viva)

Format for each: **What / Why / File / Input / Output / Connects to**

## Python
- What: general programming language. Why: standard for ML and has all the libraries. File: every `.py` file. Input: source code. Output: running program. Connects: runs all other technologies.

## NumPy
- What: library for fast arrays. Why: images are arrays of numbers. Files: `dataset_loader.py`, `data_preprocessing.py`, `hog_extractor.py`. Input: pixel lists. Output: arrays like (N, 48, 48). Connects: Pandas -> NumPy -> OpenCV/scikit-image/scikit-learn.

## Pandas
- What: table library. Why: reads the FER-2013 CSV and checks columns/missing values. File: `dataset_loader.py`. Input: `fer2013.csv`. Output: DataFrame converted to arrays + report. Connects: feeds NumPy arrays to preprocessing.

## OpenCV
- What: computer vision library. Why: webcam, image decoding, resizing, histogram equalization, Haar face/eye detection, drawing. Files: `backend/data_preprocessing.py`, `backend/face_detection.py`, `backend/eye_detection.py`, `backend/validation.py`, `desktop_app/*`. Input: images/frames. Output: processed images, boxes. Connects: gives face crops to HOG.

## MediaPipe (optional)
- What: Google's ML vision toolkit. Why: an alternative, accurate face detector. File: `face_detection.py` (`FaceDetector._try_create_mediapipe`). Input: RGB frame. Output: face boxes. Connects: replaces Haar when installed and compatible; otherwise the code falls back to OpenCV automatically. It works only with older MediaPipe versions that still have `mediapipe.solutions`.

## HOG (Histogram of Oriented Gradients)
- What: feature that describes edge directions in small cells. Why: expressions change edges (mouth, brows), and HOG is small and fast. File: `hog_extractor.py`. Input: 48x48 preprocessed face. Output: 900 numbers. Connects: scikit-image computes it; output goes to StandardScaler + SVM.

## Scikit-learn
- What: classic ML library. Why: SVM, scaler, pipeline, metrics, splitting. Files: `svm_classifier.py`, `model_training.py`, `data_preprocessing.py`. Input: HOG features + labels. Output: trained pipeline and metrics.

## SVM (Support Vector Machine)
- What: supervised classifier that finds the best boundary between classes. Why: works well on medium-size feature vectors. LinearSVC is fast; RBF SVC can be more accurate; training compares them on validation data. File: `svm_classifier.py`, `model_training.py`. Input: scaled HOG features. Output: one of 7 labels (no probability).

## StandardScaler
- What: makes each feature mean 0, std 1. Why: SVMs are sensitive to feature scale. File: `svm_classifier.py` (first pipeline step). Input: HOG features. Output: scaled features. Connects: fitted on training data only (no leakage), then reused at prediction automatically because it is inside the pipeline.

## Joblib
- What: saves/loads Python objects. Why: train once, reuse later. Files: `svm_classifier.save_model_bundle`, `model_loader.py`. Input: trained pipeline. Output: `models/emotion_model.pkl`. Warning: only load files you created.

## FER-2013
- What: public dataset of about 35,887 48x48 grayscale faces in 7 expressions. Why: labeled data to train the SVM. File: `dataset/` (you add it), `dataset_loader.py`. Input: CSV/folders. Output: images + labels. Note: labels are noisy and accuracy of classic HOG+SVM is modest; report only your real measured numbers.

## FastAPI
- What: Python web framework. Why: provides the standalone REST API (`/api/health`, `/api/emotions`, `/api/predict`, `/api/history`, `/api/stats`) with CORS for the separate frontend. Files: `backend/main.py`, `backend/routes.py`. Input: HTTP requests. Output: JSON. Connects: calls `backend/emotion_prediction.py` and `database/repository.py`. Note: FastAPI itself depends on Pydantic internally; our code does not import or write any Pydantic model and uses `backend/validation.py` for manual checks.

## Hypercorn
- What: ASGI server. Why: runs the standalone FastAPI backend (instead of Uvicorn). Command: `hypercorn backend.main:app --reload` or `python -m backend.server`. Input: network requests. Output: passes them to FastAPI.

## SQLAlchemy (Database Layer)
- What: Python ORM and database toolkit. Why: separates persistence (`database/`) from backend API logic and supports SQLite by default plus MySQL/PostgreSQL via `DATABASE_URL`. Files: `database/config.py`, `database/models.py`, `database/repository.py`, `database/init_db.py`. Input: detection summary metadata. Output: `detection_logs` rows and aggregate stats.

## HTML / CSS / JavaScript (Standalone Frontend)
- What: browser dashboard served separately on port `3000` (`python -m frontend.server`). Files: `frontend/index.html`, `frontend/style.css`, `frontend/config.js`, `frontend/script.js`. Output: webcam view, expression display, and database history/stats.

## Browser Webcam API (WebRTC getUserMedia)
- What: browser API to access the camera after permission. File: `script.js` (`startCamera`). Input: user permission. Output: a video stream shown in `<video>`. Works on `http://127.0.0.1` / `localhost` or HTTPS only.

## Fetch API
- What: browser API for HTTP requests. File: `script.js` (`captureAndSend`, `checkApi`). Input: JPEG frame in FormData. Output: JSON prediction. Only one request at a time is sent.
