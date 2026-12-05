AIRFLOW ML INFERENCE PIPELINE

OVERVIEW

This project implements an end-to-end Machine Learning Inference Pipeline orchestrated using Apache Airflow.

The pipeline performs:

• Metadata-driven ingestion using sources.csv
• HTTP image downloads
• Video frame extraction
• Face detection using OpenCV Haar Cascades
• Cat vs Not Cat classification using MobileNetV2
• Evaluation metrics generation
• Threshold-based performance analysis
• Airflow DAG orchestration


ARCHITECTURE

sources.csv

↓ fetch_sources

↓

preprocess (Video Frame Extraction)

↓

infer (Face Detection + Classification)

↓

evaluate_and_persist

↓

Predictions & Metrics

---------------------------------------------------------------------------------------------------------------------------

AIRFLOW DAG

prepare_run_id

↓

fetch_sources

↓

preprocess

↓

infer

↓

evaluate_and_persist

---------------------------------------------------------------------------------------------------------------------------

AIRFLOW TASKS

prepare_run_id Creates a unique run identifier.

fetch_sources Downloads images from URLs defined in sources.csv.

preprocess Extracts deterministic frames from video files.

infer Executes face detection and cat classification.

evaluate_and_persist Computes metrics and stores CSV outputs.


PROJECT STRUCTURE:

airflow-ml-inference-mini

dags/

ml_inference_pipeline.py

src/

downloader.py
face_detection.py
predictor.py
evaluator.py
classifier.py
classifier_predictor.py
video_processor.py
video_predictor.py
threshold_evaluator.py
merge_predictions.py

data/

outputs/
sources.csv
requirements.txt
README.md

---------------------------------------------------------------------------------------------------------------------------

FACE DETECTION

Model Used:
OpenCV Haar Cascade
haarcascade_frontalface_default.xml

Output Example:
face_presence_score = 1
face_count = 1

IMAGE CLASSIFICATION

Model Used:
MobileNetV2 (ImageNet pretrained)

Objective:
Cat vs Not Cat Classification

Supported Cat Classes:

persian_cat
tabby
tiger_cat
siamese_cat
egyptian_cat

VIDEO PROCESSING

The pipeline extracts 5 deterministic frames from each video using NumPy linspace.

Example:

sample.mp4
↓
sample_frame_1.jpg
sample_frame_2.jpg
sample_frame_3.jpg
sample_frame_4.jpg
sample_frame_5.jpg

EVALUATION METRICS

The pipeline computes:

• Accuracy

• Precision

• Recall

• F1 Score

---------------------------------------------------------------------------------------------------------------------------

OUTPUT FILES

predictions.csv
classifier_predictions.csv
video_predictions.csv
metrics.csv
threshold_metrics.csv
final_predictions.csv


AIRFLOW EXECUTION RESULT

The DAG was successfully executed in Apache Airflow running on Ubuntu WSL2.

prepare_run_id SUCCESS
fetch_sources SUCCESS
preprocess SUCCESS
infer SUCCESS
evaluate_and_persist SUCCESS


TECHNOLOGIES USED:

Apache Airflow 3.4
Python
OpenCV
TensorFlow
MobileNetV2
NumPy
Pandas
Scikit-learn
Requests

---------------------------------------------------------------------------------------------------------------------------


Airflow_Dag_Success:

<img width="1919" height="830" alt="image" src="https://github.com/user-attachments/assets/2cc513d4-896f-4f88-869f-6e8710dddda9" />


---------------------------------------------------------------------------------------------------------------------------


GITHUB REPOSITORY
https://github.com/Kotera-R-Priya/airflow-ml-inference-mini

AUTHOR
Kotera R Priya
