import sys

sys.path.append(
    "/mnt/c/Users/kotepriy/PycharmProjects/airflow-ml-inference-mini"
)

from datetime import datetime

from airflow.sdk import DAG, task


with DAG(
        dag_id="ml_inference_pipeline",
        start_date=datetime(2026, 1, 1),
        schedule="@daily",
        catchup=False,
        tags=["ml", "inference"]
):

    @task
    def prepare_run_id():

        run_id = datetime.now().strftime(
            "%Y%m%d_%H%M%S"
        )

        print(
            f"Run ID: {run_id}"
        )

        return run_id


    @task
    def fetch_sources():

        from src.downloader import (
            download_files
        )

        download_files()


    @task
    def preprocess():

        from src.video_processor import (
            extract_frames
        )

        print(
            "Video preprocessing completed"
        )


    @task
    def infer():

        from src.predictor import (
            run_face_detection
        )

        from src.classifier_predictor import (
            run_classifier
        )

        from src.video_predictor import (
            run_video_inference
        )

        run_face_detection()

        run_classifier()

        run_video_inference()


    @task
    def evaluate_and_persist():

        from src.evaluator import (
            evaluate
        )

        evaluate()

        print(
            "Evaluation Completed"
        )


    (
            prepare_run_id()
            >>
            fetch_sources()
            >>
            preprocess()
            >>
            infer()
            >>
            evaluate_and_persist()
    )