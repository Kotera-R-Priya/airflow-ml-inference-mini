from airflow.sdk import DAG,task
from datetime import datetime
import airflow

import cv2

print(cv2.__version__)
print("File Started")

with DAG(
    dag_id="demo",
    start_date=datetime(2026,1,1),
    schedule=None,
):
    @task
    def hello():
        print("Hello")

    hello()


print("File Ended")
print(airflow.__version__)