from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.bash import BashOperator

default_args = {
    'owner': 'data_engineering',
    'depends_on_past': False,
    'email_on_failure': False,
    'email_on_retry': False,
    'retries': 1,
    'retry_delay': timedelta(minutes=5),
}

with DAG(
    'recsys_training_pipeline',
    default_args=default_args,
    description='End-to-end RecSys pipeline: Data -> Retrieval -> Ranking -> Eval',
    schedule_interval=timedelta(days=1),
    start_date=datetime(2023, 1, 1),
    catchup=False,
    tags=['recsys', 'mlops'],
) as dag:

    download_data = BashOperator(
        task_id='download_data',
        bash_command='python -m src.data.download',
    )

    build_graph = BashOperator(
        task_id='build_graph',
        bash_command='python -m src.data.splits',
    )

    compute_propensity = BashOperator(
        task_id='compute_propensity',
        bash_command='python -m src.data.propensity',
    )

    train_retrieval = BashOperator(
        task_id='train_retrieval',
        bash_command='python -m src.retrieval.train_retrieval',
    )

    build_index = BashOperator(
        task_id='build_index',
        bash_command='python -m src.indexing.build_index',
    )

    train_ranking = BashOperator(
        task_id='train_ranking',
        bash_command='python -m src.ranking.train_ranking',
    )

    calibrate_scores = BashOperator(
        task_id='calibrate_scores',
        bash_command='python -m src.ranking.calibration',
    )

    evaluate_pipeline = BashOperator(
        task_id='evaluate_pipeline',
        bash_command='python -m src.evaluation.report',
    )

    # Define DAG dependencies
    download_data >> build_graph >> compute_propensity >> train_retrieval
    train_retrieval >> build_index >> train_ranking >> calibrate_scores >> evaluate_pipeline
