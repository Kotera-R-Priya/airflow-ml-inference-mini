 Airflow ML Inference Pipeline
Overview

This project implements an end-to-end Machine Learning Inference Pipeline orchestrated using Apache Airflow 3.4. The pipeline ingests image and video sources from a metadata-driven CSV file, performs preprocessing, executes machine learning inference tasks, evaluates prediction quality, and persists outputs for downstream analysis.

The solution demonstrates:

Metadata-driven data ingestion
HTTP image downloading
Video frame extraction
Face detection using OpenCV Haar Cascades
Cat vs Not-Cat image classification using MobileNetV2
Threshold-based evaluation
Metrics generation
Airflow DAG orchestration

Architecture:
sources.csv
     │
     ▼
fetch_sources
     │
     ▼
preprocess
(Video Frame Extraction)
     │
     ▼
infer
(Face Detection +
 Image Classification)
     │
     ▼
evaluate_and_persist
     │
     ▼
Predictions & Metrics


Airflow DAG:
The pipeline is implemented as an Airflow DAG:

prepare_run_id
      ↓
fetch_sources
      ↓
preprocess
      ↓
infer
      ↓
evaluate_and_persist

Airflow Tasks
1)Task	Descriptionprepare_run_id	Creates unique run identifier for lineage and tracking
2)fetch_sources	Downloads image assets from URLs defined in sources.csv
3)preprocess	Extracts deterministic frames from video sources
4)infer	Executes face detection and image classification
5)evaluate_and_persist	Computes metrics and stores output CSV files

Project Structure
airflow-ml-inference-mini/
│
├── dags/
│   └── ml_inference_pipeline.py
│
├── src/
│   ├── __init__.py
│   ├── downloader.py
│   ├── face_detection.py
│   ├── predictor.py
│   ├── evaluator.py
│   ├── classifier.py
│   ├── classifier_predictor.py
│   ├── video_processor.py
│   ├── video_predictor.py
│   ├── threshold_evaluator.py
│   └── merge_predictions.py
│
├── data/
│   ├── raw/
│   ├── frames/
│   └── processed/
│
├── outputs/
│   ├── predictions.csv
│   ├── classifier_predictions.csv
│   ├── video_predictions.csv
│   ├── metrics.csv
│   ├── threshold_metrics.csv
│   └── final_predictions.csv
│
├── sources.csv
├── requirements.txt
└── README.md

Dataset
sources.csv

A metadata-driven source file containing image and video assets.

Example:

id,url,type,face_label,class_label
1,<image-url>,image,1,0
2,<image-url>,image,1,0
3,<image-url>,image,0,1
4,<image-url>,image,0,1
5,<image-url>,image,0,0
6,<image-url>,image,0,0
9,sample.mp4,video,1,0

Column Description
Column	Descriptionid	Unique item identifier
url	Asset URL or file path
type	image or video
face_label	Ground truth for face detection
class_label	Ground truth for cat classification
Face Detection
Model

OpenCV Haar Cascade

haarcascade_frontalface_default.xml
Output
{
    face_presence_score: 1,
    face_count: 2
}

Prediction Logic
face_presence_score = 1
    if face_count > 0
    else 0

Image Classification
Model
MobileNetV2(weights=imagenet)

Objective

Binary classification:

Cat
vs
Not Cat

Supported Cat Classes
persian_cat
tabby
tiger_cat
siamese_cat
egyptian_cat

Example Output
{
    class_name: persian_cat,
    class_score: 0.0268,
    prediction: 1
}

Video Processing
Frame Extraction

Videos are preprocessed by extracting:

5 deterministic frames


using:

numpy.linspace()


This guarantees:

Reproducibility


across multiple executions.

Example
sample.mp4
    ↓
sample_frame_1.jpg
sample_frame_2.jpg
sample_frame_3.jpg
sample_frame_4.jpg
sample_frame_5.jpg

Evaluation

The pipeline evaluates model performance using:

Accuracy
Precision
Recall
F1 Score
Formulas
Accuracy
(TP + TN) / Total

Precision
TP / (TP + FP)

Recall
TP / (TP + FN)

F1 Score
2 × Precision × Recall
----------------------
 Precision + Recall

Threshold Sweep

Threshold evaluation is performed across:

0.01
0.02
0.03
0.05
0.10
0.20
0.30
0.50
0.90


Generated Output:

threshold_metrics.csv


Example:

threshold,accuracy,precision,recall,f1
0.01,...
0.02,...
0.03,...

Outputs
1. predictions.csv

Face detection results.

id,file_name,actual_face_label,predicted_face_label,face_count

2. classifier_predictions.csv

Image classification results.

id,actual_class_label,class_name,class_score,prediction

3. video_predictions.csv

Video frame inference results.

video_id,frame_name,face_presence_score,class_score,prediction

4. metrics.csv

Face detection metrics.

accuracy,precision,recall,f1

5. threshold_metrics.csv

Threshold sweep evaluation metrics.

threshold,accuracy,precision,recall,f1

6. final_predictions.csv

Merged output containing image and video predictions.

Setup
Create Environment
python -m venv .venv


Activate:

source .venv/bin/activate


or

.\.venv\Scripts\activate

Install Dependencies
pip install -r requirements.txt

Running the Pipeline
Local Execution
python src/downloader.py

python src/video_processor.py

python src/predictor.py

python src/classifier_predictor.py

python src/video_predictor.py

python src/evaluator.py

python src/threshold_evaluator.py

python src/merge_predictions.py

Airflow Execution

Start Airflow:

airflow standalone


Open:

http://localhost:8080


Trigger:

ml_inference_pipeline

Airflow Validation

The DAG was successfully:

Registered in Airflow
Discovered by DAG Processor
Executed through the Airflow UI
Completed with all tasks in Success state

Successful task chain:

prepare_run_id
      ✅
fetch_sources
      ✅
preprocess
      ✅
infer
      ✅
evaluate_and_persist
      ✅

Technologies Used
Apache Airflow 3.4
Python 3.x
OpenCV
TensorFlow
MobileNetV2
NumPy
Pandas
Scikit-learn
Requests
Future Improvements
Dockerized deployment
Model versioning
MLflow integration
Object storage support (Azure Blob/S3)
Multi-class classification
Automated reporting and dashboards

Author
Kotera R Priya


Airflow ML Inference Pipeline Project Capgemini Engineering  
