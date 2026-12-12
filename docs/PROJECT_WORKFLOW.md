# Project Workflow

## A. Training (one time) — `python -m backend.model_training`
1. `dataset_loader.py` (Pandas/NumPy) reads `dataset/fer2013.csv` (or the Kaggle folder format), checks columns, missing values and pixel strings, converts each row to a 48x48 array, drops invalid rows and prints a report.
2. `data_preprocessing.make_splits` creates splits. CSV: `Training` = train, `PublicTest` = validation, `PrivateTest` = final test. Folder format: validation is cut from the train folder, `test` folder = final test. Test data is never used for training or choosing the model.
3. `preprocess_face_image` makes every image grayscale, 48x48, histogram-equalized, scaled to 0–1.
4. `hog_extractor.py` turns each image into 900 HOG numbers (9 orientations, 8x8 cells, 2x2 blocks, L2-Hys).
5. `svm_classifier.build_pipeline` = `StandardScaler` + SVM (`LinearSVC` and/or RBF `SVC`, class_weight balanced). The scaler and SVM are fitted on training features only.
6. The model with the best validation accuracy is kept, then evaluated once on the test set (accuracy, precision, recall, F1, confusion matrix, classification report).
7. Joblib saves the pipeline to `models/emotion_model.pkl` and the numbers to `models/training_report.json`. All numbers come from the real run.

## B. Prediction (every frame)
1. Browser: `getUserMedia` opens the webcam; `script.js` draws a frame on a canvas, converts it to JPEG and sends it with `fetch` to `POST /api/predict` (one request at a time, every N ms).
   Desktop: `desktop_app/webcam.py` reads frames with OpenCV.
2. API only: `api/validation.py` checks size, type and real file bytes, then OpenCV decodes the image in memory.
3. `face_detection.py` finds faces (MediaPipe if available, else Haar Cascade).
4. `eye_detection.py` finds left/right eye inside each face (for display/status only).
5. `emotion_prediction.py` crops the face, runs the SAME `extract_hog_features`, and the loaded pipeline predicts one of the seven labels.
6. API returns JSON; browser shows text and boxes. Desktop draws rectangles and text with OpenCV.

The classifier input is always the full-face HOG vector, in training and in prediction. Eyes are never an extra feature.
